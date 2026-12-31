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
- [Calibration runner](#calibration-runner)
- [Dataset MSE calibration](#dataset-mse-calibration)
- [Dataset-wide OCTAV calibration](#dataset-wide-octav-calibration)
- [Experimental gradient-weighted OCTAV](#experimental-gradient-weighted-octav)
- [Matmul-aware calibration](#matmul-aware-calibration)
- [Observation sources](#observation-sources)
- [Wrapper design](#3-wrapper-design)
- [Attention mask observer policy](#attention-mask-observer-policy)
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

The floating-point dtype is part of the model definition and is selected before
`prepare()`: changing it afterwards is unsupported, while device-only transfers
remain supported. When a different floating-point dtype is required, prepare and
calibrate the model again.

`EMAObserver` owns independent min/max buffers, including for one-dimensional
per-channel inputs and parameters. Mutating an input after collection does not
change saved statistics; resetting the observer does not modify the observed tensor.

MinMax, EMA and batch MSE range collection retains the allocated range-buffer
dtype for scalar and per-channel statistics; dataset MSE applies the same rule.
With PyTorch's default FP32 dtype, fresh observers use FP32 ranges even when
source parameters or activations are FP16, BF16 or FP64. Reductions run on the
observation device, then their extrema are converted to the range storage dtype
before merging or EMA arithmetic.
Calibrated grids therefore use FP32 with fresh observers, preserving the scale
floor and supporting per-channel fake quantization on CPU. Explicit observer
dtype moves retain each observer's existing storage policy; imported and already
frozen grids retain their supplied precision and existing execution constraints. This does
not add support for changing a prepared model's floating-point dtype.
Non-finite ranges, including overflow when narrowing to the storage dtype, are not
repaired by later batches: active affine quantization rejects them when freezing.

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
active step. Direct observation after explicit manual completion also rejects;
completing a plan does not itself authorize further direct delivery. A failed hook
does not mark its step complete. Reset clears progress and runner settlement
along with the existing observer state; it retains the existing collection and
fake-quantization flag policy.

`Observation(tensor, context, gradient=None)` holds references to the current tensor,
an optional runner-provided gradient tensor, and a context `Mapping[str, Any]`. Creating or delivering this payload does not copy or retain
calibration tensors automatically. Missing required context reports the observer,
step, and missing keys. Context-aware observers implement `_observe(observation)`;
the default adapter calls the existing `_update_stats(tensor)` exactly once and
may ignore extra, unrequired context. It rejects required context it cannot
consume, rather than silently discarding it. Wrappers can supply available context
through `_fq(x, observer, context=...)` during calibration.

Private `_begin_step(step)` and `_end_step(step)` hooks may initialize or finalize
intermediate statistics. Collection hooks must not install final qparams, freeze
an observer, or switch a wrapper to `Mode.QUANT`. `requires_grad` declares
execution needs for the active step. The runner enables autograd only for passes
that need it and supplies completed, detached activation/
gradient pairs. Begin/end hooks and detached statistics updates may run under
no-grad. Wrappers provide forward context; they do not fabricate gradients.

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
still change. Empty inputs retain their existing no-statistics behavior. Authoritative
per-channel observers, including frozen imports, validate current rank and channel
extent without replacing frozen shape metadata or updating numerical statistics.
`collection_complete` exposes completion without enabling fake quantization. Conversion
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
`convert(..., inplace=False)` retain independent live collection progress. A
`deepcopy()` made inside a runner callback also owns independent statistics and
counters; deliveries to the copy cannot change the original runner report. Copies
do not inherit active runner ownership or scoped diagnostics.

### Calibration runner

The public `calibrate(prepared, *, data_factory, forward_fn, loss_fn=None)` delegates scheduling
to [`calibration.py`](./calibration.py). Observers own local step transitions and
statistics; they do not iterate datasets, execute models, or schedule each other.
The [public guide](../README.md#calibration-runner) specifies callback signatures,
replay responsibilities, report fields, and the runnable synthetic example.
Built-in PTQ recipes provide replayable samples and model-specific execution
through adapters; see the [recipe guide](../recipes/README.md#built-in-ptq-calibration).
Observer scheduling remains here, and qparam finalization remains in `convert()`.

The runner reuses the lifecycle ownership/capability inventory through plain
containers, transparent wrappers and shared registrations. Lifecycle boundaries
run once per observer, while all declared observation sites retain their delivery
multiplicity. Required work, optional groups, conditional subtrees and borrowed
frozen dependencies keep their existing ownership semantics. Unvisited required
work fails; unvisited optional work remains unavailable. Its active step is
abandoned without a successful end hook or an increment to completed-step count.
It remains incomplete and unready, so conversion may exclude its optional
capability. Optional status never suppresses an invalid declaration or a raised
collection error.

The runner records delivery policy explicitly through
`ObserverBase.settle_collection(outcome)`, independently of its scheduling and
report records:

| Outcome | Observer transition |
|---|---|
| `complete` | Requires an actually completed plan and validated readiness; later deliveries are shape-only. |
| `unavailable` | Abandons the current attempt without completing it; later deliveries are shape-only and readiness remains false until reset or a fresh cycle. |
| `skipped` | Preserves validated no-data or disabled-valid state and suppresses numerical delivery, including for enabled bypass, Identity and MX policies. |

Settlement applies to `collect()`, `observe()` and wrapper delivery during later
passes and after the runner returns. These paths perform the applicable shape
checks without changing statistics or observation counts. Authoritative frozen
and locked imports retain their existing state and validation rules rather than
being rewritten as settled ordinary work. Explicit manual completion retains its
direct-observation error; only runner settlement enables this shape-only policy.

Every call preflights plans, execution requirements and reproducible source
coverage before resetting participating unlocked statistics and step progress.
Preflight checks wrapper-specific runner support exactly once per distinct
wrapper, including wrappers with shared registrations. Inventory checks do not
repeat this support hook.
It preserves collection/fake-quantization flags and authoritative frozen/locked
imports. It does not call `enable_calibration()`, rerun all preparation hooks, or
append to prior manual/runner statistics. Unfrozen, explicitly unlocked imports
with collection enabled are freshly estimated; disabled collection is never
reactivated implicitly. A failed attempt leaves required work incomplete; retry restarts the
whole fresh cycle. Failure invalidation takes precedence over settlement,
including for observers that completed before another site failed: shape-only
delivery cannot bypass the failed-cycle checks. A normal observer reset clears
settlement while preserving its collection and fake-quantization flags. If an
incomplete or failed default-plan observer is changed to a no-data bypass policy
before retry, the runner discards its obsolete statistics and collection
lifecycle after preflight, without scheduling collection or changing its enable
flags. This also recovers disabled optional unavailable state that never acquired
a collection-plan snapshot. Already-ready skips, authoritative imports and explicitly
overridden collection plans retain their existing rules. An explicit successful
`enable_calibration()` reset can also restart the legacy manual workflow after
failure. No transactional rollback of
observer or callback side effects is promised, and checkpoint restoration still
follows the rules above.

Nested runs that overlap any owned observer reject before resetting state or
changing failure markers. This includes distinct root containers sharing an
owning wrapper. A callback may catch that rejection and continue the outer run;
ownership is released on every exit so subsequent runs can proceed. This guard
does not provide general concurrent model execution support.

Each round advances compatible next runtime steps together without grouping by
step name. A model with independent one-, two-, and three-step observers needs
three runtime passes. Resolvable static work runs directly once per declared
source per local step. Static-only collection calls neither `data_factory` nor
`forward_fn`. All passes retain `Mode.CALIB` floating computation. Ordinary passes use no-grad;
passes with active gradient steps enable autograd within each callback. Completed
observers receive shape-only checks while other observers continue.
No intermediate step freezes observers, installs qparams, or enables fake quant.
Collection completion and usable statistics are validated separately; merely
beginning and ending an unobserved required step cannot make it ready.

The observer protocol exposes `collection_plan()`, `start_collection_cycle()` and
`step_observations` so scheduling never rewrites private progress counters.
`collection_required` identifies policies that need numerical data independently
of the collection-enable flag. Stateless policies opt out explicitly; affine
bypass policies retain no-data readiness. `validate_statistics_ready()` is a pure
readiness check, separate from final grid derivation; extensions may strengthen
it for their statistical invariants. Disabled collectible sites keep their flags
and must already have validated usable statistics, or required work fails.
Frozen/locked imported channel grids also validate delivered runtime/static
shapes during the runner without replacing their frozen shape metadata.

Factories must provide a fresh iterator per pass and callbacks must reset any
sample-local state, including KV caches, so replay reproduces equivalent data
and execution. The runner checks empty/exhausted replay and yielded-item counts;
it does not compare tensor contents or retain data to replay it. Reports retain
metadata only and count callback invocations, which can each contain multiple
model calls. Failure raises rather than returning a successful report.

Wrapper/observer composition, source declarations, ownership and capability
declarations must remain stable throughout one `calibrate()` invocation. Before
collection starts, the runner records both a full inventory/source signature and
the ordered identities of distinct registered wrappers and observers. After each
successful callback, it traverses the live module tree and compares those
identities, detecting added, removed or replaced objects, including observers
outside the initial ownership declarations. This traversal is cheaper than
rebuilding the full inventory, but still visits the module tree. Since
`root.modules()` deduplicates shared objects, the identity check does not detect
every registration-path or alias change.

Immediately after each runtime iterator finishes normally, even if it yielded no
items, the runner compares the full inventory/source signature with the original
baseline before completing any active step. This detects persistent changes to
the ownership groups, required/optional relationships, conditional capabilities
and semantic source declarations represented by that signature. Source or
ownership declarations that change and revert within the same pass may escape
detection; such mutation remains unsupported. Ordinary activation values,
accumulated statistics and collection progress are expected to change and do not
trigger either check. Inventory-change failures invalidate participating
collection and block conversion; restoring valid declarations permits a fresh
retry.

The initial runner supports the WrapQ/PTQ prepared path, not `GPTQQuantizer`.
PTQ's compatible GPTQ-imported grids remain supported. Changing observer inventories
is unsupported. Gradient steps require audited runtime source capabilities and a
valid loss callback; static or mixed static/runtime gradient sources reject preflight.
For decomposed Conv3d, [initialize each observation profile](#conv3d-observation-profiles)
before calling `calibrate()`. Manual calibration with single-step observers
initializes the profile on the first forward.
Built-in PTQ recipes use the adapter integration
described above. Dataset MSE and dataset-wide OCTAV use this protocol as
described below, as do the supported typed matmul contexts and experimental
gradient-weighted OCTAV. Adaptive alternating search and activation replay caches
remain separate features.

### Dataset MSE calibration

`DatasetMSEObserver` is an opt-in affine observer selected as `dataset_mse` in
recipes. Existing `MSEObserver` and `observer: mse` keep their batch-local search,
defaults and checkpoint contract. The policies differ when observations span
several batches:

| Observer | Search and multi-batch objective |
|---|---|
| `mse` | Searches each batch separately, then takes the interval union of selected clipping bounds. The union is not a dataset-wide MSE optimum. |
| `dataset_mse` | Builds candidates once from the whole calibration range, then selects the candidate with minimum accumulated squared error over all observed elements, independently per channel. |

Dataset MSE declares two collection steps with no context or gradient
requirements:

1. `range` accumulates raw min/max over all observations and creates the fixed
   candidate set only at the end of the step.
2. `candidate_error` evaluates those same candidates over replayed observations.
   It accumulates `SSE[c, k] += sum((x[c] - fake_quant(x[c], k)) ** 2)` and element
   counts per channel. Each element has equal weight, including across uneven
   batches, prefill/decode calls and repeated observations. Summing batch mean
   errors with equal batch weights would optimize a different objective.

Candidate 0 preserves the raw dataset MinMax bounds. The remaining `num_grid`
proposals use the first scale search of `MSEObserver`: zero-anchor the complete
range and shrink its guarded base scale by `j / num_grid` for
`j = 1, ..., num_grid`. Symmetric proposals use zero-point zero; asymmetric
proposals derive and clamp their zero-points from the proposal scale and the
complete range. Bounds are converted to their storage dtype/device before
deriving the effective affine grid, including the affine scale floor and
near-degenerate-range rules. Candidate 0 is kept separately because the
`alpha = 1` proposal need not reproduce MinMax for constant or tiny ranges.

The second step never changes ranges, bounds, grids or candidate order. The
first candidate wins exact ties, preserving MinMax on a tie. Selected bounds
are kept exactly as evaluated; converting a winning scale/zero-point back into
new bounds could change its grid. Collection finishes the winning statistics
without installing qparams. `convert()` derives and validates all required
observers before transactional freezing through the normal affine path.

Supported settings are per-tensor/per-channel and symmetric/asymmetric affine
schemes; wrapper/backend restrictions on activation granularity still apply.
The public search settings are:

| Setting | Meaning |
|---|---|
| `num_grid=80` | Number of scale proposals in addition to MinMax; integer at least 2. No alternating or zero-point-neighborhood refinement is performed. |
| `search_chunk_size=1048576` | Positive integer budget for candidate-error tensor elements. Row, channel and candidate chunks respect it even when channels × candidates exceeds the budget. It changes memory use and reduction order, not the objective. |

The observer retains only range, candidate bounds/grids, SSE, counts and selected
bounds, with state proportional to channels × candidates. It retains no
activation tensors, context, autograd graphs or replay cache. Squared errors and
sums use FP64 accumulation, including for FP16/BF16 inputs, while candidate
evaluation follows the stored affine grid and actual fake-quantization policy.
Batch/chunk splits can introduce small floating-point reduction differences;
bitwise equality is not promised. Non-finite inputs or invalid accumulated error
fail with a diagnostic rather than dropping elements or selecting a default.

At numerical observation entry, range and search buffers follow the observation's
device without changing their storage dtypes. This also supports preparing a model
that is already on CUDA: no second model device move is needed. Fixed grids and
FP64 SSE stay together during scoring, avoiding explicit device transfers inside
the candidate/row loops. A later observation on another device moves the small
state at entry while preserving accumulated statistics.

Dataset MSE observers restore their calibration statistics across a module
dtype move: the original FP32 ranges, candidate grids and bounds, FP64 SSE, and
integer counts and zero points keep their storage precision, and device moves
carry those values to the destination device unchanged. Matmul-aware observers
inherit this protection. It is a defensive property rather than a supported
workflow: changing the floating-point dtype after `prepare()` stays
unsupported, as described in [Quantization flow](#2-quantization-flow).

Use the shared runner so runtime activations receive the two replay passes:

```python
from tico.quantization import prepare, calibrate, convert
from tico.quantization.config import PTQConfig, affine
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.observers.dataset_mse import DatasetMSEObserver

ptq_config = PTQConfig(
    activation=affine(
        DType.int(16),
        observer=DatasetMSEObserver,
        num_grid=80,
        search_chunk_size=1 << 20,
    ),
)
prepared = prepare(model.eval(), ptq_config)
report = calibrate(
    prepared,
    data_factory=make_calibration_data,
    forward_fn=run_calibration_sample,
)
quantized = convert(prepared)
```

The factory and callback must replay equivalent samples and model execution,
including fresh sample-local caches. Built-in recipe adapters already supply
this replay; selecting the observer adds no calibration phase settings. Runtime
activations normally require two passes. Compatible static sources are observed
directly once in each local step without a model forward; a static-only run
does not call the dataset factory or forward callback. Independent single-pass
observers can share the first runtime pass and then stop numerical collection.
Locked imported qparams retain precedence and shape validation.

This search minimizes calibration SSE over its finite candidate set, not over
all possible affine grids. Its error is no worse than candidate 0 on the same
calibration data with the same fake-quantization policy; downstream task quality
requires separate evaluation. Range-only or incomplete error collection cannot
freeze a required observer, and no-data required observers cannot manufacture
valid qparams. Reset clears all algorithm state for a new cycle. Frozen
checkpoints and compatible locked imports retain the existing restore contract.
Active or completed-but-unfrozen explicit checkpoints require reset and full
recalibration; they cannot resume a pass. In-memory deepcopy used by
`convert(..., inplace=False)` preserves live collection state.

For an opt-in YAML example, see the
[recipe observer reference](../examples/configs/README.md#observer-selection-observer).

### Dataset-wide OCTAV calibration

`MSEOCTAVObserver`, selected as `mse_octav`, is an opt-in affine observer. It
uses two declared steps: `range` fixes the dataset-wide histogram edges, then
`histogram` replays the observations into those fixed bins and selects clipping
bounds from the accumulated statistics. Solver iterations use only those small
statistics; they never open a third data pass. Static-only sources use the
ordinary static path and never open the dataset. Single-step observers and
`dataset_mse` may share the same public `calibrate()` call.

```python
from tico.quantization import prepare, calibrate, convert
from tico.quantization.config import PTQConfig, affine
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.observers.mse_octav import MSEOCTAVObserver

config = PTQConfig(
    activation=affine(DType.int(8), observer=MSEOCTAVObserver, num_bins=2048),
)
prepared = prepare(model.eval(), config)
report = calibrate(prepared, data_factory=make_calibration_data,
                   forward_fn=run_calibration_sample)
quantized = convert(prepared)
```

The observer supports symmetric/asymmetric per-tensor affine policies and the
existing per-channel weight policies with an explicit `channel_axis`.
Activation builders still produce per-tensor grids and follow the
[attention mask observer policy](#attention-mask-observer-policy).

Histograms store INT64 counts and actual FP64 sample sums in each bin, plus a
separate count for exactly zero samples. Bins are left inclusive and right
exclusive, with the final right endpoint included. Histograms spanning both
signs have an exact edge at zero and uniform bins within each sign, preventing
opposite signs from cancelling into a zero conditional mean. During numerical solving a
nonempty bin is represented by its conditional sample mean; a threshold inside
a bin therefore classifies that bin's nonzero samples together at their mean.
This is a histogram approximation of the OCTAV clipping/noise objective. It does
not guarantee a global optimum of empirical round/clamp MSE. Exact zero mass is
excluded from symmetric rounding-noise counts.

The scalar iteration follows [Sakr et al., ICML 2022](https://proceedings.mlr.press/v162/sakr22a.html).
The symmetric scalar iteration uses the actual affine step `scale = c / qmax`,
so its uniform rounding-noise coefficient is `1 / (12 * qmax**2)`. The negative
clipping endpoint is `qmin * scale`; signed integer dtypes have one additional
negative code. Assuming a coefficient solely from bit width would miss these
affine-grid details. The asymmetric extension is TICO's generalization of OCTAV,
not the original paper's symmetric algorithm: the two clipping endpoints solve
a coupled 2×2 system with noise coefficient
`1 / (12 * (qmax - qmin)**2)` and enforce zero inclusion.

Persistent memory is proportional to channels × bins and independent of dataset
size. `num_bins` defaults to `2**min(bits + 2, 12)`, and overrides must be
integers from 2 through 65536, including for INT16.
`histogram_chunk_size=65536` is a positive integer limiting temporary observation
blocks. Histogram accumulation and solver arithmetic use FP64 from
the start, and counts use INT64. Small state follows the observation device;
no activation, counterpart tensor, autograd graph, model, or replay cache is
retained. Non-finite data and second-pass values outside the frozen range raise
errors; bins are neither resized nor silently saturated during replay.

`max_iters=100` (positive integer) and `tolerance=1e-6` (finite, strictly
between zero and one) control numerical convergence. Tolerance is relative to
the largest absolute occupied-bin mean after normalization. Scalar fixed-point
steps use a monotone bracket safeguard; the asymmetric solver accepts stable
active-set 2×2 solutions or uses coordinate brackets when the system is singular
or unstable. Exhausted iterations raise a convergence error. Degenerate inputs and
solver safeguards are deterministic, so constant inputs cannot alternate between
zero and nonzero clipping solely because the iteration limit changes parity.
General numerical failures raise diagnostics instead of silently substituting
MinMax. Clipping selection leaves qparam installation to the existing
`_statistics_bounds()` → candidate derivation → transactional `convert()` path.
Repeated derivation does not alter the histogram. Algorithm settings participate
in policy validation; changing them requires reset and recalibration. Incomplete
collection blocks conversion. Frozen checkpoints and locked imports preserve the
normal affine contract; unfrozen explicit checkpoints require reset and a full
new calibration cycle rather than resuming an intermediate step.

### Experimental gradient-weighted OCTAV

`MSEGradOCTAVObserver` (`mse_grad_octav`) requires the literal opt-in
`experimental=True`. It supports per-tensor symmetric/asymmetric affine activation
policies (including UINT8 asymmetric and INT16 symmetric/asymmetric), with the
existing affine signed endpoints, bounds and scale safeguards. It rejects
per-channel policies. The supported delivery path is `QuantLinear.act_in` and
`QuantLinear.act_out` through the shared `_fq` bridge; other wrappers must declare
and implement the same audited differentiable delivery before using it. Static
weight and bias gradient collection is unsupported. Ordinary weight observers
and authoritative imported/locked GPTQ grids keep their existing behavior.

Two steps collect the dataset objective:

1. `range` runs without gradients and fixes edges from the complete raw range.
2. `gradient_histogram` replays the same executions with a caller-supplied scalar
   loss. Each completed event contributes mass `abs(dL/dx)` and first moment
   `abs(dL/dx) * x` to its fixed bin.

Run gradient calibration in evaluation mode, for example by calling
`prepared.eval()` before `calibrate()`. Evaluation mode does not disable autograd.
If stochastic or stateful training behavior is intentional, the caller must
reproduce the RNG and relevant execution state across replay passes.
`calibrate()` preserves module training flags and does not reset that state
automatically. Stochastic replay can produce different activations and may
violate the fixed range established by the first pass. A seed set once at program
startup does not guarantee equivalent stochastic executions across successive
passes.

The proxy is `sum_i abs(dL/dx_i) * quantization_error(x_i)**2`: a gradient-magnitude
weighted OCTAV approximation, not exact task-loss minimization, a Hessian, or a
Fisher objective. Gradients are not squared. Actual weighted sample sums replace
unweighted sums; bin centers are not substituted. Masses and moments accumulate
directly over all observations without per-observation normalization or averaging
clipping thresholds. Loss reduction therefore determines sample weighting. The
[executable example](./examples/calibrate_gradient_synthetic.py) deliberately uses
a sum-reduced squared loss so uneven batch sizes do not reweight elements.

Each runtime observation creates a distinct value-preserving differentiable clone
boundary returned to its downstream computation. Reusing the exact same input in
two branches creates two targets, so `left.sum() + 3 * right.sum()` delivers
individual gradients 1 and 3. Boundaries preserve an existing upstream graph, so
chained observations receive all downstream contributions. Without an existing
floating graph, a local proxy starts one without mutating caller inputs or
parameter flags. The per-occurrence clone isolates the boundary from the original
input's storage: later mutation of the original input does not change the retained
observation. Missing/disconnected gradients are errors, distinct from numerical
zeros.
Events bind observer, active step, site and execution occurrence. They never
match by shape or tensor identity, and no capture/replay gradient cache exists.

During a gradient collection step, the returned boundary and aliases sharing its
storage must not be modified in place while its calibration event is active.
This applies to model operations, forward/loss callbacks, backward hooks and
observer statistics hooks. Use out-of-place downstream operations when an
operation would otherwise overwrite the boundary. `torch.no_grad()` does not
make boundary mutation supported; ordinary in-place writes under `no_grad()` can
still advance the autograd version counter.

The runner compares each retained boundary's autograd version counter before
differentiation, computes all event gradients for that callback, and compares the
counter again immediately before delivering that event's detached observation.
Mutations detected through this counter raise an error before differentiation or
before delivery of the affected event. These checks are not a general
storage-integrity check and do not guarantee detection of every possible write.
Writes through `.data`, raw storage or custom kernels/direct memory access that
do not advance the relevant boundary version counter can bypass detection. Such
writes are unsupported and must not target the boundary or its storage-sharing
aliases. Some forbidden operations can fail earlier with a native PyTorch
autograd error, before TICO's explicit version check runs; mutation failures do
not always produce TICO's custom mutation message.

The activation delivered to the observer is a borrowed detached view of the
retained boundary. A detached tensor is not an immutable copy. Statistics hooks
must not mutate this activation or retain the observation payload/context.
A later-event failure does not roll back observations already delivered earlier
in the sample. Collection is invalidated and requires a complete fresh
calibration cycle before freezing or conversion.

FP64 operands are formed before weighted products/reductions, accumulation is
chunk bounded, and exact-zero activation mass is tracked separately under the
same symmetric/asymmetric solver conventions as ordinary OCTAV. A dtype move
keeps range and FP64 scratch precision defensively, and device moves preserve
accumulated values; changing the floating-point dtype after `prepare()` is
unsupported. Non-finite gradients/activations, shape mismatch, invalid
weighted statistics and solver nonconvergence raise diagnostics. Separate nonzero
mass avoids cancellation against dominant exact-zero weights. Per-bin integer
sample counts supply an FP64 summation roundoff bound for statistic validation;
weighted-product underflow and mass ratios beyond FP64 capacity raise explicitly.
A valid dataset
with zero total gradient mass selects deterministic full-range MinMax bounds and
emits `RuntimeWarning`; this fallback never masks a disconnected event.

Runner state holds only the current callback's graph and events. Parameter values,
`requires_grad`, existing `.grad` buffers, caller input flags/buffers and module
training flags remain untouched. Completion and failure clear session state.
Observer statistics, reports and checkpoints retain no graph or event handles.
Final candidate derivation and transactional freezing stay in `convert()`;
reset, failed-cycle invalidation and frozen/unfrozen checkpoint rules follow
ordinary OCTAV. Direct gradient-step delivery outside the runner rejects rather
than collecting unweighted statistics.

The [public loss contract](../README.md#gradient-calibration) defines callback
validation and unsupported inference, recomputation, distributed, higher-order and
recipe paths. Automatic mask selection uses the centralized
[attention-mask policy](#attention-mask-observer-policy); explicit incompatible
mask overrides reject. Existing presets do not enable this experimental observer.

### Matmul-aware calibration

`MSEMatMulObserver` (`mse_matmul`) and `MSEBatchedMatMulObserver`
(`mse_batched_matmul`) reuse Dataset MSE's fixed, dataset-wide affine candidates.
The `range` step freezes the candidate grids, including the existing MinMax grid.
The second calibration pass, `candidate_error`, sums output reconstruction SSE
for every candidate. The minimum total wins, with the first candidate (MinMax)
retained on exact ties.
They support per-tensor symmetric/asymmetric activation grids. `num_grid` and
`search_chunk_size` have the same validation and defaults as Dataset MSE.

| Wrapper site | Selector | Borrowed counterpart | Reconstruction loss |
|---|---|---|---|
| `QuantLinear.act_in` | `mse_matmul` | Current `module.weight[O,K]` | `sum((E @ W.T)**2)` for `X[...,K]` |
| Attention `present_key` | `mse_batched_matmul` | Corresponding post-RoPE query | Sum of `Q @ E_K.T` SSE over batches, KV heads and their query heads |
| Attention `present_value` | `mse_batched_matmul` | Corresponding attention probabilities | Sum of `P @ E_V` SSE over batches, KV heads and their query heads |

Here `E = X - Q_candidate(X)` uses the actual affine fake-quantization kernel,
including rounding, clamp, zero point and output dtype. The direct matmuls keep
all cross terms, rather than reducing the loss to diagonal element weights.
Key reconstruction measures the local QK product; it does not directly optimize
error through the complete softmax operation. One per-tensor scale/zero point is
selected even though the loss covers multiple heads. A zero or rank-deficient
counterpart remains valid and gives deterministic ties.

The frozen payload classes in [`matmul_context.py`](observers/matmul_context.py)
make operand orientation explicit. `LinearInputContext(weight)` is carried under
`linear_matmul`. `AttentionKeyContext(query, kv_rep)` and
`AttentionValueContext(probabilities, kv_rep)` use `attention_matmul` with
canonical K/V `[B,Hkv,Tkv,D]`, Q `[B,Hkv*kv_rep,Tq,D]`, and
P `[B,Hkv*kv_rep,Tq,Tkv]`. `kv_rep` must be a positive integer; batch and head
mapping must match exactly. Implicit counterpart broadcasting is unsupported.
Decode `Tq=1<Tkv` is supported. Missing or mismatched payloads, ranks,
contraction extents, devices and non-finite operands raise diagnostics. Sources
advertise only the context kinds actually supplied; unsupported sites fail
preflight before reset or replay. `QuantModuleBase` owns both halves of that
declaration: `_runtime_observation_sources(contexts=...)` records the context
keys an observer's delivery path supplies, and `_fq_context_gated()` returns the
operand uncollected while an active step requires context.

Llama, Gemma4 text and Qwen-VL text attention supply these payloads for their
explicit layouts and support prefill and connected decode. The unrolled layout
collects one canonical `[B,1,Tkv,D]` operand per KV head, pairing all of its query
heads at once. K collection uses post-RoPE Q. V collection waits until the actual
P is available with every past-plus-current `Tkv` column. Only an active
context-requiring calibration step changes collection timing. Ordinary observers
keep their collection multiplicity and quantized execution keeps its existing
quantization locations. `new_k/new_v` retain their separate storage grids.
Linear output/weight, storage K/V, RoPE and masks are unsupported matmul sites.
Gemma4 vision attention declares no matmul-aware site because it keeps no
persistent KV operand.

Gemma4 text also supplies these contexts during direct SDPA calibration. The key
counterpart is the post-RoPE query; the value counterpart includes all cached and
current columns, GQA grouping, the causal cache offset, sliding window, and
`key_valid`. Probabilities follow the fused operator's FLOAT32 computation and
zero fully masked rows. They are reconstructed only for an active value-observer
step requiring `attention_matmul`; the eager additive-mask path reuses its actual
weights. QUANT and exported graphs retain the fused core without observer-only
QK, softmax, or PV operations. Selecting only `prefill_layout: sdpa` retains the
configured explicit calibration layout.

Reconstruction arithmetic and accumulated SSE use FP64. Scoring multiplies
matrix tiles containing multiple activation and counterpart rows. When the
contracted width fits `search_chunk_size`, each full-width residual row block is
fake-quantized once per candidate and reused across every output/query tile and
GQA replica. A Linear weight or per-batch/KV-head counterpart group that fits the
budget is converted to FP64 once for the current observation; larger operands
are converted in bounded slices. If even one full-width residual row exceeds
the budget, the bounded fallback tiles the output and contraction axes. This
can substantially increase residual recomputation and the number of small FP64
matmul calls. Partial contraction outputs are always added before squaring,
preserving cross terms. The reconstruction objective is the same at every
budget, with possible differences in FP64 reduction order.

A budget at least as large as the contraction is the minimum for avoiding this
fallback. Scoring time still depends on the operand shapes, number of candidates
and device. For Linear, use each layer's actual input feature count. For example,
`down_proj` takes `intermediate_size` inputs and produces `hidden_size` outputs.
For attention Key, use the head dimension. For Value, use the full present KV
sequence length (past and current tokens). Smaller budgets still use bounded
scoring. Each observer emits a `UserWarning` on the first over-budget contraction
during scoring in a calibration cycle, and `reset()` clears that warning state.

Warnings identify the observer's configuration override address, for example
`model.layers.1.self_attn.q_proj.act_in`. This path is relative to the `PTQConfig`
supplied to `prepare()` or `PTQWrapHelper.wrap_supported()`. A selected subtree
config supplied as a new root starts a new coordinate system; a single root
Linear's input observer is simply `act_in`. Use the address with
`PTQConfig.set_override()` to add or edit the observer policy, including when it
currently inherits defaults. When changing a budget, retain the intended
observer class, dtype, qscheme and other policy options. A `QuantSpec` replaces
the role policy, so supply the complete intended specification when replacing
an existing override. For example:

```python
from tico.quantization.config import affine
from tico.quantization.wrapq.dtypes import INT4
from tico.quantization.wrapq.observers.mse_matmul import MSEMatMulObserver
from tico.quantization.wrapq.qscheme import QScheme

# Retain the intended policy while increasing its scoring budget.
updated_spec = affine(
    INT4,
    observer=MSEMatMulObserver,
    qscheme=QScheme.PER_TENSOR_SYMM,
    num_grid=100,
    search_chunk_size=4096,
)
```

Overrides are read when observers are constructed. Editing a configuration does
not reconfigure existing observers. To apply a policy change made in response
to a warning, prepare an unwrapped model again with the updated configuration
and rerun calibration. Retain the original unwrapped model with
`prepare(..., inplace=False)`, or retain a separate copy or reconstruct it as
appropriate when using `inplace=True`. Set the intended policy before wrapping;
the root configuration view is a shallow copy and can share nested objects.

A reported path belongs to the configuration supplied to that wrapping call.
For a vision subtree supplied as the root, the workflow is:

```python
vision_cfg = cfg.child("vision")
# A warning from wrapping with vision_cfg reports:
# "blocks.0.q_proj.act_in"

vision_cfg.set_override("blocks.0.q_proj.act_in", updated_spec)
# Prepare a fresh unwrapped vision model using this updated vision_cfg.
```

To edit the original parent configuration instead, include its subtree prefix:

```python
cfg.set_override("vision.blocks.0.q_proj.act_in", updated_spec)
vision_cfg = cfg.child("vision")
# Prepare a fresh unwrapped vision model using the newly selected vision_cfg.
```

Child configurations are not write-through views of their parent. After editing
the parent, derive the subtree again. Even an already scoped subtree starts a
new root when passed to a new public wrapping call.

The address belongs to the observer's configuration owner, which can differ
from an observation delivery site or Python module registration path.
Calibration failures retain runtime/source delivery sites alongside a known
override address; report observer/site names and field schemas remain unchanged.
Raw observers and low-level wrappers constructed without a bound configuration
scope use the local observer name instead. This fallback alone does not establish
a known editable address in the caller's root configuration. Diagnostic metadata
is separate from numerical policy, `fp_name`, and runtime cache identity; it is
excluded from effective configuration, policy signatures and state dicts. Loading a state
dict retains the destination observer's configuration address. Older whole-module
objects without the metadata also use the local-name fallback and unknown
configuration ancestry. Whole-object `torch.save()` / `torch.load()` checkpoints
can preserve ordinary attributes such as observer addresses and configuration
scopes; numerical state dicts do not serialize this diagnostic metadata.

`search_chunk_size` limits the element count of each newly allocated scoring
work tensor. Borrowed inputs and existing candidate/statistic buffers are
excluded from this limit. Multiple work tensors can coexist, so peak memory in
bytes depends on the dtypes and sizes of all live tensors.

Persistent statistics are O(candidates), independent of dataset size, and no
Tkv-by-Tkv Gram is constructed. Counterparts and residual reuse are local to the
current observation, with no activation, Q/P, autograd graph, whole model or
Gram cache retained. Context creation is gated by the active step and is skipped
for completed observers, bypass, imported locks and quantized inference.

Use normal baseline observers and apply overrides only to the supported sites;
see the executable [Python and recipe examples](../examples/configs/README.md#matmul-aware-calibration).
Automatic mask roles retain MinMax with the selected dtype/qscheme; direct
matmul mask overrides reject. Conversion, retry, imported qparams, reset and
checkpoint contracts are the same as Dataset MSE: unfinished collection cannot
convert; unfrozen explicit checkpoints require fresh calibration, while frozen
checkpoints and locked GPTQ grids retain their normal affine behavior.

### Observation sources

`QuantModuleBase.observation_sources()` may declare local sources, defaulting to
an empty tuple. The descriptors in `wrappers/quant_module_base.py` distinguish
runtime delivery from replayable static tensors explicitly:

| Descriptor | Contract |
|---|---|
| `RuntimeObservationSource(site, observer, available_context=frozenset(), supports_grad=False)` | Identifies runtime observations, wrapper-provided context keys and whether this audited path consumes its differentiable observation boundary downstream. |
| `StaticObservationSource(site, observer, resolve)` | Identifies a static target and a callable returning its current `Observation`, including available context. |

A resolver obtains the live weight, bias, or constant when called; it must not
capture a stale tensor snapshot or copy/register parameters again. Declaring a
source performs no collection and starts or completes no step. Source kind is
explicit and is never inferred from names such as `weight`, `bias`, or `act`.
Every participating observer must have reproducible declared coverage before its
statistics can be reset. Missing coverage rejects instead of erasing
preparation-only statistics. Conflicting declarations also reject.

Static resolvers return an `Observation` with the context actually available at
that delivery path. A static target may require runtime activation context, so a
static descriptor alone does not establish that a step can run independently.
A runtime source declares its `available_context` keys and supplies those values
through `_fq(..., context=...)`; merely listing a key does not create its value.
`supports_grad=True` is a separate execution capability: merely declaring a
runtime tensor does not prove it participates in downstream differentiable
computation. Gradient payloads come from the runner after loss evaluation, not
from `available_context` or wrapper forward context. Missing requirements reject
with the site and step; an extra dataset pass cannot supply undeclared context. Independently resolvable sources are replayed once per
applicable local step, preserving the multiplicity of multiple sources sharing
an observer. Resolvers read current parameters, including replacements made after
preparation, without caching observations.

Built-in preparation hooks retain validation and dynamic-profile setup. Legacy
implicit observers still eagerly observe static parameters during preparation;
explicit static plans defer numerical collection until the runner begins their
steps. A runner's fresh cycle resets unlocked preparation-time statistics and
replays their declared sources, so eager preparation is not counted twice.
Runtime-derived constants retain their actual construction semantics: LayerNorm
epsilon, for example, uses the input's accumulator dtype/device and is a runtime
source, not an arbitrary CPU/FP32 constant. Wrappers declaring no sources keep
their manual workflow, but cannot run fresh collection without complete coverage.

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
Zero points must be finite integers within the observer's quantization range.
WrapQ checks integrality at the supplied precision and compares against the
exact limits before storing zero points as INT32. For example, an INT8 tensor
can supply the value 3 for a UINT8 grid, while an FP16 value of 32768 exceeds
the INT16 maximum of 32767. A rejected import leaves the previous grid intact.
GPTQ uses the same check for every matched weight before locking any observer.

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

`QuantEmbedding` and Gemma4's scaled word embedding share effective-weight
handling. Without `max_norm`, the table remains a static observation source.
With `max_norm`, calibration first observes a full normalized copy when the
current weight collection needs numerical values, including unvisited vocabulary
and padding rows, then runs the native lookup on the original parameter. Shape-only
delivery uses the original table without normalizing or copying it; stateless,
disabled, authoritative and settled observers retain lifecycle and shape checks.
Collection remains independent of fake quantization: manually enabled affine
collection still observes normalized values when fake quantization is disabled.
Native access-only mutation and tied-weight behavior are
preserved in floating and calibration modes; preparation never normalizes the
original table. Weight collection is runtime work because even finite-precision
nonzero-norm normalization can drift on repeated access. Weight-only policies
requiring numerical collection still need a calibration forward, and multistep
observers use the runner's normal runtime replay. Compatible locked imported
grids retain their no-recalibration readiness. Preparation records the known
table geometry for imported-grid validation without collecting raw statistics.

Frozen execution with active weight fake quantization normalizes a temporary
table before fake quantization, then gathers without a second normalization. It
leaves the source parameter unchanged and keeps lookup values on the frozen
weight grid. An identity or bypassed weight policy retains native access-only mutation, including when fake
quantization is disabled on an imported affine or MX policy. The shared policy
accepts finite nonnegative `max_norm` and nonzero, non-NaN `norm_type` (including
positive and negative infinity). Zero norms, negative bounds and nonfinite bounds
reject at preparation: the zero-norm contraction and negative-bound sign flips
cannot define this fixed quantized lookup.
`max_norm`/`norm_type` are checkpoint semantics and cannot change after
preparation. Ordinary legacy embeddings without `max_norm` remain compatible;
legacy max-norm grids require reprepare/recalibration because they may have
observed the unnormalized parameter. Circle export folds normalization of the
constant table before integer weight storage; it does not export a runtime
renormalization step. The direct Circle regression uses a per-tensor weight grid.
Independently quantized per-channel embedding rows still have an existing Circle
Gather qparam-domain limitation that can produce incorrect output values; this
change does not legalize that separate export path.

`QuantConvTranspose2d` preserves the native optional `output_size` argument in
floating, calibration, and quantized modes. The wrapped ConvTranspose2d resolves
spatial or full output sizes, including unbatched inputs, and rejects unreachable
targets. An omitted target retains the module's configured `output_padding`.
Static targets are resolved before Circle export and preserve the requested
output shape in the artifact.

For unregistered module types, `strict_wrap` controls whether unsupported wrapping
boundaries raise an error or allow the existing recursive traversal to continue.
Once a registered wrapper is selected, its constructor errors propagate unchanged
in either mode. A wrapper's `NotImplementedError` for an unsupported model variant
therefore fails preparation immediately, including with `strict_wrap=False`.

The canonical registered `nn.Conv3d` wrapper is
[`QuantConv3dDecomposed`](wrappers/nn/quant_conv3d_decomposed.py). It decomposes
convolution before calibration so intermediate Conv2d outputs and accumulators
receive their own quantization parameters; decomposing only at export cannot
calibrate these sites. Its class and module path remain unchanged for supported
imports and checkpoints. The unused native Conv3d wrapper has been removed.

### Conv3d observation profiles

Before using `calibrate()`, call
`initialize_observation_profile(input_shape)` on each prepared
`QuantConv3dDecomposed`. Supply that module's native input shape, either
`[N, C, T, H, W]` or `[C, T, H, W]`. For example:

```python
import torch
from torch import nn
from tico.quantization import prepare, calibrate, convert
from tico.quantization.config import PTQConfig

prepared = prepare(nn.Conv3d(2, 4, (2, 1, 1)).eval(), PTQConfig())
prepared.wrapped.initialize_observation_profile((1, 2, 3, 4, 4))

def make_calibration_data():
    generator = torch.Generator().manual_seed(1)
    for _ in range(4):
        yield torch.randn(1, 2, 3, 4, 4, generator=generator)

report = calibrate(prepared, data_factory=make_calibration_data,
                   forward_fn=lambda model, sample: model(sample))
quantized = convert(prepared)
```

For nested or multiple Conv3d modules, initialize each wrapper using its own
input geometry, for example `prepared.features[0].wrapped.initialize_observation_profile(...)`.
This method only computes geometry and registers owned observers. It executes
no forward, consumes no samples, changes no training state, and collects no
statistics. There is no discovery pass to replay or account for in the report.
The lifecycle is prepare → initialize profiles → plan and collect with
`calibrate()` → freeze with `convert()`. Weight collection remains static; it
does not repeat during runtime passes. Intermediate sites participate in every
step requested by their configured observer, including Dataset MSE replay.

The profile retains `input_slice_k*`, `conv2d_out_k*`, and separate
`accumulator_t*` observers. Temporal output size follows the convolution's stride,
dilation and actual padding, including asymmetric `same` padding. With temporal
kernel size greater than one, inputs must retain the same temporal output extent.
Different temporal input extents within the same stride bucket are allowed. With
temporal kernel size one there are no accumulator sites, so temporal extent may
vary. Batch and spatial dimensions may vary when the convolution and configured
observer rank/channel contracts permit them. Batched and unbatched inputs keep
their native boundary ranks and axes; a per-channel observer bound to one rank
still rejects a different rank.

Full-patch execution has only weight and boundary observers. Changing between
full-patch and general decomposition requires a new calibration cycle, even if
their temporal output extents match. Incompatible profiles fail before boundary
observation; forward never silently replaces an initialized inventory.
Compatible initialization is idempotent and preserves existing grids, including
locked imports. To change inventory, call the lifecycle
`enable_calibration(prepared)` from `tico.quantization.wrapq.lifecycle` (or
`prepared.enable_calibration()` on a wrapper), initialize the new profiles,
and collect fresh calibration data. This explicit reset also resets prior qparams.

The legacy manual workflow still initializes sites on its first forward and
supports single-step observers. It obeys the same subsequent profile checks.
State dicts restore the existing temporal profile before loading intermediate
observer state. Existing frozen and manual full-patch checkpoints with no explicit
marker restore as full-patch-only; the canonical checkpoint/import paths are unchanged.
Restored full-patch identification persists before the runner resets statistics,
so that reset cannot make its observer inventory input-dependent again.
Profile initialization and replacement construct all observers before registering
them. Construction or registration failure retains the previous inventory,
ownership and profile, allowing a corrected initialization to be retried. This
local guarantee does not make a whole-model `load_state_dict()` transactional.

The decomposition uses temporal slices,
Conv2d operations and accumulation while preserving `padding_mode` (`zeros`,
`reflect`, `replicate`, or `circular`), including asymmetric `padding="same"`.
Temporal boundary extension precedes the per-kernel slice observers; spatial
extension follows those observers before Conv2d. Both use the original module's
boundary policy, retaining the existing quantization sites and frozen grids.
Nonzero boundary copies lower through slices and concatenation so Circle export
preserves those activation domains through the padding operations.
It accepts both unbatched `[C, D, H, W]` and batched `[N, C, D, H, W]`
inputs in every mode, including the full-patch optimization. Input and output
observers see the caller-visible rank; the decomposition alone inserts and
removes a singleton batch dimension. Per-channel boundary overrides therefore
use channel axis 0 for unbatched inputs or 1 for batched inputs, while
intermediate observers retain the decomposition's batched shapes and axes.
The wrapper does not remap a configured observer axis when input rank changes.
The existing Circle per-channel activation export limitation still applies.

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

Gemma4 unrolled attention uses rank-3 QK, Softmax and PV tensors. Text
attention keeps its rank-4 head view for mask addition. Every prepared vision
model instead compacts processor padding before embedding and omits masks and
`obs_mask_add`; `obs_logits` directly owns the softmax-input quantization grid.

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

### Attention mask observer policy

Automatic selection uses MinMax when the selected observer lacks attention mask
support. This protects the finite range at `attn_mask`, `attention_mask`,
`causal_mask`, and `mask_add`, which observes masked logits immediately before
softmax. Dataset MSE, OCTAV, and both matmul-aware observers use the fallback.
MinMax receives the resolved dtype, qscheme, and channel axis and drops
algorithm-specific settings. Explicitly selecting an incompatible observer at
one of these sites raises a configuration error. Legacy `mse` retains its
existing selection behavior. MinMax still requires a finite range to freeze.

### Gemma4 SDPA attention layout

`model_args.attention.layout: sdpa` is an opt-in experimental layout that
replaces the QK, mask-add, Softmax and PV sites with one `SDPA` custom operator
(`docs/sdpa.md`). It is not part of the canonical `npu_export` contract.

- Q, K and V reach the operator token-major. Their existing boundary observers
  and `obs_attn_out_h` are
  the only attention-core grids; scores and weights carry no qparams.
- `obs_logits` is still calibrated, but only to derive the `logits_absmax`
  attribute: the smallest symmetric range enclosing the frozen logits grid.
  It must be per-tensor.
- Causality and the sliding window are operator attributes, with
  `diagonal_offset = K - T`. Export rejects an additive attention mask; a
  `(B, K)` bool or uint8 keep mask becomes the `key_valid` input.
- Export must go through `as_export_module()`, which resolves `logits_absmax`
  before tracing.

`model_args.attention.prefill_layout: sdpa` fuses only the static prefill
graph. `layout` stays `unrolled`, so calibration, eager evaluation, observers
and the decode graph are unchanged and the `npu_export` contract still holds
for decode. The prefill adapter then takes no `attention_mask` (pass `None`):
causality and the sliding window are attributes and every key is valid, so
`key_valid` is omitted.

Last-token-only prefill reuses decode graphs under the explicit finalize
compatibility policy. `export.finalize_compatibility: strict` is the default and
requires matching prefill/decode layouts throughout the actual trailing shared-KV
consumer suffix. `approximate` additionally permits exactly SDPA prefill to
unrolled Q=1 finalize for those consumers. SDPA in the producing prefix alone
remains eligible, and a model without that suffix performs no substitution.
Matching layouts remain non-approximate even under the approximate policy.

This opt-in grants permission for a numerical approximation. SDPA exposes only
Q/K/V/output quantization boundaries and `logits_absmax`, and its internal
precision is backend-defined; unrolled attention retains intermediate
fake-quantization boundaries. Numerical equivalence is not guaranteed. Independently
evaluate deployment accuracy for the intended hardware and checkpoint. The public
SDPA reference is not evidence of hardware equivalence. All existing topology,
cache, tensor, observer, quantization-domain, SDPA-operand and PLE checks remain
active; frozen observers and qparams are unchanged.

The policy does not select layouts or enable `last_token_only_prefill` or
`ple_prefill_split`. The wrapper-backed runtime uses
`debug.static_gemma4_runtime.finalize_compatibility` (omitted means strict).
Saved pipelines use their manifest policy and reject an explicitly conflicting
runtime policy. Approximate exports use manifest schema 4; schemas 1/2/3 retain
strict interpretation. See the
[Gemma4 artifact contract](../recipes/export/gemma4_artifacts.md#finalize-compatibility-policy)
for YAML examples, selective PLE, manifest validation and decode artifact reuse.

The composite `Gemma4TextLogitsPrefillExportAdapter` keeps its
`dict[layer_type, Optional[Tensor]]` mask ABI. All layers of one type must
therefore resolve to the same prefill mask contract: SDPA keep-vector/`None`
or explicit additive mask. Construction rejects incompatible same-type layers
before forwarding or tracing, identifying their indices and recommending
per-layer stages. Different types may mix these contracts. The text-logits
smoke exporter consumes the resolved adapter contracts and constructs one mask
per type; per-layer stages retain independent mask operands and may mix layouts
within a type.

`model_args.vision.attention.layout: sdpa` selects vision SDPA. Both vision
layouts are universally mask-free: encoder `obs_attention_mask`, attention
`obs_attn_mask` and `obs_mask_add` are removed from ownership, observation,
readiness, freeze and export. No synthetic zero masks remain. Explicit removed
site overrides reject; use `logits` for a softmax-input policy and recalibrate.
SDPA retains its output quantization and requires an affine scalar logits grid
to derive `logits_absmax`.

Native HF preprocessing remains unchanged for calibration and eager image/video
benchmarks. Each image/frame is validated and compacted independently before
patch embedding, preserving mixed geometry and order. `export.vision.profile`
only specializes deployment geometry. No `static_execution()` or ContextVar
selects execution; `validate_static_layout` remains opt-in text-fusion validation.
Checkpoints declare `compact-mask-free-v2`; all older Gemma4 vision checkpoints
require fresh preparation/calibration, or reproduction using their generating
commit. There is no automatic checkpoint migration. See the
[universal vision contract](../recipes/export/gemma4_artifacts.md#universal-model-execution-and-host-validation).

Both options reuse the observers of the explicit graph. A checkpoint prepared
and calibrated as `unrolled` can therefore switch without recalibration through
`select_prefill_export_layout("sdpa")` on text attention and
`select_layout("sdpa")` on vision attention; the per-layer Gemma4 export applies
them when its `model_args` set the options above.

The output observer's channel axis keeps its meaning across layouts. New vision
checkpoints use canonical `[B,H,S,D]` axes in unrolled and SDPA, including
per-channel and MX policies. Per-tensor affine grids permit variable sequence
lengths; feature/head grids retain their semantics, while token-axis affine
grids require their calibrated extent. Stateless MX grouping can vary with
shape eagerly, subject to separate Circle export/runtime limits. Old layout
provenance is not migrated into the new vision contract.
Text keeps `[B, H, S, D]` for `batched` calibration and `[B, S, H, D]` for
`unrolled` or direct `sdpa` calibration. Selecting a text prefill layout retains
the calibration/eager layout and applies the frozen output observer in that
layout. These selections never change the observer's policy, axis, scales, zero
points, or ownership. Per-tensor grids need no layout operations at the output.
Per-channel output-grid regression coverage includes PyTorch export and exported
execution; Circle conversion of these wrappers currently supports per-tensor
attention activation grids and rejects unsupported per-channel activation
quantization operators.

### LLaMA attention and cache

LLaMA attention, decoder-layer, and model wrappers interpret boolean and integer
(`uint8`, `int8`, `int16`, `int32`, `int64`) attention masks as keep masks: zero
masks a position and nonzero keeps it, subject to causality. Token masks of shape
`(B, K)` and query/key masks of shape `(B, Q, K)` or `(B, 1, Q, K)` share this
behavior. Floating-point masks are additive biases. Callers supply their causal
and padding constraints explicitly.

For both prefill and decode, `(B, Q, K)` and `(B, 1, Q, K)` express the same
additive bias shared across heads. The unrolled layout removes the singleton
head axis after observing the mask, preserving the exported input shape and
the query axis even when `Q = 1`. It rejects masks with separate biases per head.

Both LLaMA attention layouts check the raw key and value buffers before
slicing the occupied prefix or applying storage quantization. Each pair
must have matching shapes `(B, num_key_value_heads, past_length, head_dim)`,
with the same batch size as the hidden states. For grouped-query attention,
supply one entry per KV head. Empty HF slots are allowed. Allocated tensors
still have to match when the occupied length is zero. The full model checks
the supplied pairs for all active layers before the first cache update.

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
from tico.quantization import prepare, calibrate, convert
from tico.quantization.config import PTQConfig

prepared = prepare(model.eval(), PTQConfig())
report = calibrate(
    prepared,
    data_factory=make_calibration_data,
    forward_fn=run_calibration_sample,
)
quantized_model = convert(prepared)
```

Here `make_calibration_data()` provides one replayable pass and
`run_calibration_sample(prepared, sample)` performs the model invocation. The
[public guide](../README.md#calibration-runner) also shows how to calibrate
the default single-step observers with a manual forward loop. Collection alone leaves qparams unfrozen.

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
