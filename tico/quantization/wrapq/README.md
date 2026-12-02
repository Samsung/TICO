# Wrapper-based Quantization (WrapQ)

[Quantization overview](../README.md) · [Documentation index](../../../docs/README.md)

This guide owns wrapper behavior, observer state, calibration, freezing, and
checkpoint contracts. For a first PTQ run, start with
[Simple API usage](#4-simple-api-usage); the shared public API and quantizer
registration rules live in the [quantization overview](../README.md).

## Contents

- [Design philosophy](#1-design-philosophy)
- [Quantization flow](#2-quantization-flow)
- [Observer collection steps](#observer-collection-steps)
- [Observation sources](#observation-sources)
- [Wrapper design](#3-wrapper-design)
- [LLaMA attention and cache](#llama-attention-and-cache)
- [Gemma4 grouped attention boundaries](#gemma4-grouped-attention-boundaries)
- [Simple API usage](#4-simple-api-usage)
- [Extensibility](#5-extensibility)
- [Related guides](#related-guides)

## 1. Design Philosophy

**WrapQ** supplies reusable wrappers and observers between model definition and
export. Configuration selects quantization sites and policies; calibration
collects statistics; freezing validates and commits the state used by quantized
execution.

This design assumes the user understands their model’s computational structure and is willing to decide:

- _What to quantize_ (module or tensor granularity)
- _How to calibrate_ (data, order, and statistics)
- _When to finalize_ (convert/export timing)

---

## 2. Quantization Flow

A typical workflow consists of three conceptual stages:

1. **Prepare:** replace supported modules with wrappers that simulate quantization
   behavior and collect calibration statistics.
2. **Calibrate:** run representative data through the model to estimate activation
   ranges.
3. **Convert:** validate and freeze the collected state for quantized execution.

`EMAObserver` owns independent min/max buffers, including for one-dimensional
per-channel inputs and parameters. Mutating an input after collection does not
change saved statistics; resetting the observer does not modify the observed tensor.

Resetting an affine observer clears both its ranges and its recorded channel
extent. A new calibration cycle may therefore use a different per-channel size;
rank and channel extent must still agree within each cycle. Reset preserves buffer
device and dtype and leaves collection and fake-quantization flags unchanged.
`enable_calibration()` resets observers and explicitly enables collection.

### Observer collection steps

`ObserverBase.collection_steps()` declares an ordered tuple of
`CollectionStep(name, requires_grad=False, required_context=frozenset())` values.
Names must be stable and unique within that observer. There may be one, two,
three, or more steps; names describe local work, without assigning global passes
or a scheduling policy. Requirements are declared metadata rather than inferred
from observer types.

Overriding `collection_steps()` opts into explicit collection, including for a
single step. The caller uses `begin_step(step)`, `observe(observation)`, and
`end_step(step)`, where a boundary accepts either the declared step or its name.
Only one step may be active. The base enforces order and rejects unknown steps,
skipped or repeated transitions, mismatched endings, and observations outside an
active step. A failed hook does not mark its step complete. Reset clears progress
along with the existing observer state; it retains the existing collection and
fake-quantization flag policy.

`Observation(tensor, context)` holds references to the current tensor and a
`Mapping[str, Any]`. Creating or delivering this payload does not copy or retain
calibration tensors automatically. Missing required context reports the observer,
step, and missing keys. Context-aware observers implement `_observe(observation)`;
the default adapter calls the existing `_update_stats(tensor)` exactly once and
may ignore extra, unrequired context. It rejects required context it cannot
consume, rather than silently discarding it. Wrappers can supply available context
through `_fq(x, observer, context=...)` during calibration.

Private `_begin_step(step)` and `_end_step(step)` hooks may initialize or finalize
intermediate statistics. Collection hooks must not install final qparams, freeze
an observer, or switch a wrapper to `Mode.QUANT`. `requires_grad` is metadata for
future execution support: PR1 rejects gradient-dependent collection clearly and
does not provide backward orchestration or gradient capture.

This toy observer demonstrates two ordered collection steps using the existing
MinMax statistics algorithm in both:

```python
import torch

from tico.quantization.wrapq.observers.base import CollectionStep, Observation
from tico.quantization.wrapq.observers.minmax import MinMaxObserver


class TwoStepRange(MinMaxObserver):
    def collection_steps(self):
        return (CollectionStep("initial_range"), CollectionStep("refine_range"))


observer = TwoStepRange(name="activation")
observer.begin_step("initial_range")
observer.observe(Observation(torch.tensor([-1.0, 2.0]), {}))
observer.end_step("initial_range")
observer.begin_step("refine_range")
observer.observe(Observation(torch.tensor([-2.0, 3.0]), {}))
observer.end_step("refine_range")
assert observer.frozen_state is None
# Model conversion later derives and freezes the final candidate.
```

Existing observers inherit a default `statistics` step and retain manual
single-pass calibration: `prepare`, any number of model calls, then `convert`.
Neither `collect(x)` nor the default observation adapter needs explicit step
boundaries; the first batch never closes collection. Existing preparation-time
parameter collection also remains in place. Numerical collection, shape
observation, and fake quantization keep their separate gates: imported locks can
suppress numerical updates while still permitting required channel-shape checks.
Stateless and valid bypass policies retain their existing readiness rules.

Completing a collection plan leaves calibration computation unchanged. Wrappers
skip further numerical delivery to completed observers while other sites collect;
shape-only delivery continues to validate per-channel rank and extent without
requiring the completed step's context. Compatible non-channel dimensions may
still change. Empty inputs and frozen observers retain their existing gates.
`collection_complete` exposes that state without enabling fake quantization. Conversion
checks required explicit plans without advancing them, then uses the existing
pure `derive_candidate()`, validation, and transactional installation path.
An unfinished or active required step blocks conversion with a diagnostic;
optional capabilities and conditional subtrees retain their existing availability
rules. Compatible installed or locked imported qparams retain precedence and
still undergo policy and shape validation.

Unfrozen explicit collection progress is not a calibration checkpoint or resumption
contract. Calling `begin_step()` opts into this contract even for an inherited
default `statistics` plan. Both active and completed-but-unfrozen explicit cycles
require reset/recalibration after state-dict or whole-module checkpoint restoration;
restored statistics alone cannot prove completion. Saving leaves the live cycle
unchanged. Implicit legacy restoration, valid frozen checkpoints, and compatible
locked imports retain their existing rules. In-memory copies used by
`convert(..., inplace=False)` retain the live collection progress.

Automatic execution, replay, scheduling, and a public `calibrate()` API belong to
PR2 and are not available in this protocol foundation. Observers do not iterate
datasets, execute models, or schedule other observers.

### Observation sources

`QuantModuleBase.observation_sources()` may declare local sources, defaulting to
an empty tuple. The descriptors in `wrappers/quant_module_base.py` distinguish
runtime delivery from replayable static tensors explicitly:

| Descriptor | Contract |
|---|---|
| `RuntimeObservationSource(site, observer)` | Identifies observations supplied during model execution. |
| `StaticObservationSource(site, observer, resolve)` | Identifies a static target and a callable returning its current `Observation`, including available context. |

A resolver obtains the live weight, bias, or constant when called; it must not
capture a stale tensor snapshot or copy/register parameters again. Declaring a
source performs no collection and starts or completes no step. A static target
may still require runtime activation context, so its descriptor does not promise
that collection can execute independently of the model. Automatic source traversal,
direct static collection, and replay are deferred. Existing wrappers continue
their preparation-time parameter collection through `_prepare_calibration()`.

### Freezing and checkpoints

The common lifecycle coordinator enumerates active sites once through arbitrary
module containers and aliases. Observers derive validated candidates without
mutation; model hooks check semantic constraints against the complete plan. Only
then does one transaction install the snapshots and switch wrappers to QUANT.
Failure preserves calibration state and the public retry handle.

Required affine sites need finite collected statistics or compatible imported
qparams. Finite zero ranges remain valid. Imported locks take precedence for every
affine subtype, including Percentile. Identity and MX declare stateless policies.
Optional cache/multimodal capabilities remain unavailable as a whole when their
sites were not calibrated; requesting one fails before use. Required activations
are never skipped merely because they were not observed.

Observer state schema version 1 saves exact grids, policy, provenance, lock,
bypass state and observed channel extent. Its optional boolean
`explicit_collection` field records explicit participation without resuming step
progress. Older version-1 metadata without this field retains legacy implicit
semantics; observers declaring explicit plans still require fresh collection.
Invalid field types reject even with `strict=False`.
Wrapper schema version 1 saves mode and
capability readiness. Frozen state dicts and whole-module checkpoints preserve
exact grids; incompatible/corrupt state rejects even with `strict=False`.
Range-only legacy state dicts load as not frozen and require recalibration.
Old whole-module objects lacking the schema require reprepare/recalibrate; Gemma's
old cache-only schema cannot establish whole-model readiness. Percentile frozen
execution needs no reservoir, but mid-calibration reservoir resumption is not
promised.

New wrappers implement `_all_observers`/`local_observer_groups`, optional subtree
capabilities, `_prepare_calibration` for local parameters, and pure
`_validate_freeze` semantic checks. They must not override recursive lifecycle
entrypoints or implement generic grid serialization. Legacy mutating overrides
reject with migration guidance. Exporters read `require_frozen()` snapshots;
profile-generated constants use separate local observers. They never recalibrate
source-model sites.

### Conditional capabilities

Conditional subtree declarations identify owner-relative registration paths, for
example `{"token_embeddings": ("embed_tokens",)}` or
`{"vision": ("stages.0.vision",)}`. A gate applies only when that path's registration
edge is crossed. An ungated alias keeps the child required; distinct optional
aliases are alternative entry routes. Nested optional sites do not become
requirements of an enclosing capability. Each conditional edge has one named
owner; empty declarations, paths through registration cycles and old module-object
declarations reject with migration guidance. Ordinary aliases and registration
cycles remain supported by the once-only inventory.

Quantized module-call dispatch rejects completely unavailable subtrees, including
direct child calls and restored whole-module objects. Detached stages also retain
an `ExportCapabilityGuard` for the named route, outside their registered tensor
tree, and check it before executing a child or building a profile. This keeps the
live readiness owner without copying or registering its unused weights. Stages
with a captured export mode must be rebuilt if the owner changes mode; an explicit
float mode cannot bypass a quantized owner's capability or producer observer.
Plain floating stages require an explicit `Mode.NO_QUANT` contract.

### Imported qparams and execution

An empty imported per-channel tensor can establish rank and channel extent even
though it contributes no numerical statistics. Locked grids are validated against
that shape before it is recorded. Empty uncalibrated tensors still cannot create
qparams or establish calibration readiness.

Affine observers accept external grids through `load_qparams(scale, zp, lock=True)`.
Locked grids survive calibration and conversion without requiring local samples,
including for `PercentileObserver`. The affine base owns this dispatch; range-based
observers customize the pure `_statistics_bounds()` hook to select their calibration
interval only when unlocked. Candidate installation records clipping diagnostics
without changing the observed min/max. Loading with `lock=False` still requires
calibration and recomputes qparams from those statistics.

Frozen-grid validity is independent of the grid's storage device. Per-channel
affine grids retain the existing FP32/BF16 scale policy: valid CPU-resident BF16
scales can be imported, frozen and restored exactly for inspection or later
execution. Import does not cast scales, fabricate statistics or resolve an unknown
channel extent.

Execution compatibility is checked separately by
`AffineObserverBase.validate_execution(device)`. Enabled CPU per-channel fake
quantization with BF16 **scales** rejects before the native operation; BF16
**inputs** with FP32 scales remain supported. Disabled fake quantization bypasses
this execution check and preserves the frozen grid. Per-tensor, Identity and MX
policies do not inherit this per-channel restriction. `fake_quant(x)` always keeps
the lower-level check using `x.device`, including after a model move or direct
observer call. Passing a compatibility check is not proof of CUDA/NPU support.

Per-channel affine observers accept channel axes in `[-rank, rank)` consistently
through calibration, frozen execution and export. The affine observer normalizes
negative axes for the native fake-quantization call; the configured signed axis
remains part of the frozen policy and checkpoint schema. Invalid axes and mismatched
channel extents still reject before execution.

---

## 3. Wrapper Design

Wrappers define how quantization is applied to a specific submodule family.

Each wrapper encapsulates:

- **The module-specific quantization points** (e.g., weights, activations, residuals).
- The **observation** process (what to record during calibration).
- The **conversion** logic (how to replace or re-instantiate with quantized parameters).

All wrappers inherit from `QuantModuleBase`, which allows different model types to share the 
same calibration and conversion routines while maintaining per-family specialization.

Each wrapper is registered automatically and discovered dynamically through the PTQ registry, 
so extending PTQ for a new model family simply requires subclassing and registration.

### Native module semantics and dispatch

`QuantLayerNorm` validates the wrapped module's current `normalized_shape`, input
trailing dimensions, and affine parameter shapes before observation or
normalization in every mode. Broadcastable shape mismatches and an empty
normalized shape reject as in native LayerNorm. Leading dimensions may remain
dynamic during export. The same `normalized_shape` determines the reduction axes.

`QuantConvTranspose2d` preserves the native optional `output_size` argument in
floating, calibration, and quantized modes. The wrapped ConvTranspose2d resolves
spatial or full output sizes, including unbatched inputs, and rejects unreachable
targets. An omitted target retains the module's configured `output_padding`.
Static targets are resolved before Circle export and preserve the requested
output shape in the artifact.

The registered `nn.Conv3d` wrapper decomposes convolution into temporal slices,
Conv2d operations and accumulation while preserving `padding_mode` (`zeros`,
`reflect`, `replicate`, or `circular`), including asymmetric `padding="same"`.
Temporal boundary extension precedes the per-kernel slice observers; spatial
extension follows those observers before Conv2d. Both use the original module's
boundary policy, retaining the existing quantization sites and frozen grids.
Nonzero boundary copies lower through slices and concatenation so Circle export
preserves those activation domains through the padding operations.

For unregistered module types, `strict_wrap` controls whether unsupported wrapping
boundaries raise an error or allow the existing recursive traversal to continue.
Once a registered wrapper is selected, its constructor errors propagate unchanged
in either mode. A wrapper's `NotImplementedError` for an unsupported model variant
therefore fails preparation immediately, including with `strict_wrap=False`.

### LayerNorm arithmetic

`QuantLayerNorm` keeps its input and output observer sites in the input dtype.
For FP16 and BF16 inputs, normalization and affine arithmetic use FP32 in all
modes, including calibration and frozen fake quantization. Intermediate observers
see those FP32 values; the result returns to the input dtype before the output
site, including with FP32 affine parameters. FP32 and FP64 inputs retain their
arithmetic precision. Unsupported affine dtype mixtures reject before observation;
parameters must match the input dtype or uniformly use FP32 for FP16/BF16 inputs.
Fresh calibration benefits from the corrected ranges.

The wrapped native module owns epsilon as a Python scalar. The epsilon observer
receives a tensor in the accumulator dtype and input device, so moving the wrapper
to FP16 cannot underflow epsilon. Checkpoint metadata validates that the receiving
module uses the same configured epsilon. Legacy epsilon buffers are consumed on
load only when they are finite scalars matching that epsilon at their storage
precision, preserving the exact frozen grids. Corrupt, mismatched, or underflowed
legacy epsilon rejects with recalibration guidance, including non-strict loads.

Observer storage precision remains a separate constraint. Preparing an FP16 source
module retains FP32 observer buffers. Calling `.half()` on an entire wrapper also
demotes those buffers; all-zero affine ranges can then underflow their scale floor
and fail freezing. The arithmetic correction does not change that observer policy.

These eager dtype contracts do not extend the Circle serializer's supported
dtypes: FP32 LayerNorm export remains supported; FP16, BF16 and FP64 conversion
still reject explicitly.

### Gemma4 grouped attention boundaries

Gemma4's unrolled attention uses rank-3 QK, Softmax and PV tensors. Only mask
addition keeps the `[B, g, T, S]` head view so that a shared `[B, 1, Tm, S]`
mask broadcasts without being concatenated. `obs_mask_add` retains that rank-4
boundary; its result is flattened before Softmax. Here `g = Hq / Hkv`.

`obs_attn_out` observes and fake-quantizes the grouped PV output `[B, g*T, D]`
once per KV group in both CALIB and QUANT, including `g=1`. Head splitting is
only a layout operation and adds no head-local quantization. EMA therefore
updates once per group, not once per query head. This intentionally changes
fresh calibration statistics; it does not promise legacy head-wise EMA parity.

Axis-based policies at this site refer to `[B, g*T, D]`: the last axis is `D`,
and axis 1 is the grouped row axis. Per-channel row grids have `g*T` entries;
MX policies along that axis may share exponents across former head boundaries.
Reprepare and recalibrate when adopting these statistics or changing an axis
policy; do not reinterpret old head-local row grids as grouped grids. Frozen
scalar affine grids remain pointwise compatible. Eager support for a policy
alone does not establish its Circle or target-backend support.

### LLaMA attention and cache

LLaMA attention, decoder-layer, and model wrappers interpret boolean and integer
(`uint8`, `int8`, `int16`, `int32`, `int64`) attention masks as keep masks: zero
masks a position and nonzero keeps it, subject to causality. Token masks of shape
`(B, K)` and query/key masks of shape `(B, Q, K)` or `(B, 1, Q, K)` share this
behavior. Floating-point masks remain additive biases; callers supply their
causal and padding constraints explicitly.

LLaMA attention keeps persistent KV-cache storage in the `new_k`/`new_v`
quantization domains for prefill outputs, decode inputs, and both delta and full
cache outputs. Attention converts past and current KV tensors independently to
the `present_key`/`present_value` compute domains before concatenation. Current KV
producers branch directly to storage and compute, without routing compute through
storage first. There are no `past_*` observers or independent read grids. Prefill
and decode share the storage ABI, so cache deltas can be appended and reused
without host requantization. Supplied HF `DynamicCache` and `StaticCache`
objects append/update S deltas in both cache return modes: `delta` returns the
new tensors, while `present` returns the updated cache object. Reads use the
occupied prefix and never write compute-grid values into persistent storage.

Calibration must enable cache generation to observe `new_*` storage outputs.
`calibration.decode_steps` optionally collects decode activation statistics; zero
is supported and no decode is needed solely to determine past-cache qparams.
Only active functional observers participate in freezing. Old Llama full-module
recipe checkpoints and state dicts containing removed past-observer state are
rejected, including non-strict state-dict loads: reprepare the original float model and recalibrate with cache generation
enabled. Obsolete past statistics are never reused as storage or compute qparams.

---

## 4. Simple API Usage

Use the public API with `PTQConfig` to quantize supported modules:

```python
from tico.quantization import prepare, convert
from tico.quantization.config import PTQConfig

# Step 1: Prepare the model
model = prepare(model, PTQConfig())

# Step 2: Calibrate
for batch in calibration_dataloader:
    model(batch)

# Step 3: Convert to quantized form
quantized_model = convert(model)
```

The [public API guide](../README.md#overview) defines dispatch, `inplace` behavior,
and conversion-handle ownership. Its
[Python PTQ configuration guide](../README.md#python-ptq-configuration) defines
role defaults, observer overrides, and model-specific builders; start with its
[self-contained CPU example](../README.md#basic-usage) for a complete calibration run.

**Ready-to-run examples** for PTQ and wrapper usage can be found in the [examples/](./examples/) folder,
including quantization flows for nn.Linear, LLaMA MLPs, and full decoder layers.

See the [nested-output comparison API](../recipes/debug/README.md#comparing-nested-outputs)
and [side-by-side CLI workflow](../recipes/debug/README.md#multi-batch-side-by-side-comparison)
for output debugging.

---

## 5. Extensibility

New wrappers follow the [wrapper design](#3-wrapper-design) and
[freezing/checkpoint contracts](#freezing-and-checkpoints) in this guide.
For a new quantizer, follow the
[algorithm contribution guide](../README.md#contributing-adding-a-new-algorithm).
For composing algorithms in a pipeline, use the
[recipe stage guide](../recipes/stages/README.md).

## Related guides

| Task | Guide |
|---|---|
| Configure PTQ stages and observers in a recipe | [YAML configuration reference](../examples/configs/README.md) |
| Select module-specific PTQ policies | [PTQ override policies](../examples/configs/ptq_override_policies.md) |
| Check isolated wrappers and static Circle exports | [Wrapper smoke checks](../recipes/debug/wrapper_smoke/README.md) |
| Quantize and export the Gemma4 MTP draft model | [Gemma4 assistant guide](./wrappers/gemma4_assistant/README.md) |
