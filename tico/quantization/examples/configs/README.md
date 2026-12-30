# Recipe Config Guide

This directory contains reusable YAML presets for the thin example CLIs.

A config describes **what workflow to run**. Python code describes **how the
workflow is implemented**.

Most new examples should be added as config files in this directory.

Use the [CLI examples](../README.md) to run a preset and the
[recipe developer guide](../../recipes/README.md) to extend its implementation.
For named specs, model-structure selectors, precedence, and override diagnostics,
see [PTQ override policies](ptq_override_policies.md).

For MMMU-Pro vision prompt modes, fixed-input generation comparisons and
per-sample JSONL diagnostics, see the [MMMU evaluation guide](../../recipes/evaluation/mmmu_pro.md).

## File naming

Use:

```text
<model_family>_<pipeline>[_purpose].yaml
```

Examples:

```text
llama_quantize.yaml
llama_eval_suite.yaml
llama_export.yaml
qwen3_vl_quantize.yaml
qwen3_vl_eval_suite.yaml
qwen3_vl_eval_suite_mx_override_polices.yaml
qwen3_vl_export.yaml
gemma4_quantize.yaml
gemma4_eval_suite.yaml
gemma4_export.yaml
gemma4_e4b_quantize.yaml
gemma4_e4b_eval_suite.yaml
gemma4_e4b_export.yaml
static_gemma4_e4b_runtime.yaml
gemma4_e2b_assistant_quantize.yaml
gemma4_e2b_assistant_export.yaml
```

Use lower snake case. Keep names descriptive but short.

Gemma4 E2B and E4B use `family: gemma4` and the same config-driven wrappers.
The existing `gemma4_{quantize,eval_suite,export}.yaml` files retain E2B
behavior. The `gemma4_e4b_*` files select `google/gemma-4-E4B-it` and distinct
`./out/gemma4_e4b_quantized` / `./out/gemma4_e4b_eval_suite` namespaces,
including E4B-specific answers, reviews, and summaries. Use
`static_gemma4_e4b_runtime.yaml` with `inspector --mode static-gemma4-runtime`
for the common static debug runtime. No separate E4B adapter is needed.

## Top-level schema

```yaml
model:        # Model family and checkpoint loading
runtime:      # Device, dtype, seed, progress behavior
calibration:  # Dataset and calibration sample settings
model_args:   # Optional model-family-specific wrapper/export args
pipeline:     # Ordered quantization/preprocessing stages
evaluation:   # Optional evaluation settings
export:       # Optional artifact output settings
```

Not every section is required for every model family, but committed configs
should be explicit enough to reproduce the intended workflow.

## `model`

```yaml
model:
  family: llama
  name_or_path: Maykeye/TinyLLama-v0
  trust_remote_code: false
  hf_token: null
  cache_dir: null
```

Rules:

- `family` must match a registered adapter in `recipes/adapters/__init__.py`.
- `name_or_path` can be overridden by `--model`.
- Do not commit personal paths or access tokens.
- Prefer `hf_token: null`; pass secrets through the environment or runtime
  tooling instead of YAML.

### `model.adapter` (optional)

`model.adapter` selects a differently registered adapter for the same family,
for example a variant registered by an out-of-tree package through
`register_adapter()`. `model.family` keeps its meaning for dataset defaults,
GPTQ/PTQ config selection, and export helpers, so the selected adapter must
declare the same `family`; a mismatch is rejected before model loading.

```yaml
extensions:
  - my_extension.recipes:activate   # registers the "gemma4_variant" key

model:
  family: gemma4
  adapter: gemma4_variant
  name_or_path: google/gemma-4-e2b-it
```

Without `model.adapter`, the built-in family adapter is used; registering a
variant never changes the default.

## `extensions` (optional)

`extensions` is a top-level list of `package.module` or
`package.module:callable` entries. Each entry is imported (and the callable
invoked without arguments) by `quantize`, `evaluate`, `export`,
`compare_side_by_side`, and `inspector --mode trace` before adapter
resolution, model loading, and checkpoint loading. Other inspector
smoke/static-runtime modes do not load extensions or resolve a recipe adapter.
Extensions register additional adapters, quantizers, or wrappers through the
public registration APIs.

```yaml
extensions:
  - my_extension.recipes:activate
```

Rules:

- Loading an extension executes trusted Python code installed in the current
  environment. It is an explicit opt-in per config and not a sandbox.
- A missing module or callable fails the run; nothing is skipped silently.
- Each invocation of these entrypoints loads the entries in its own process.
  An import performed by another process is not activation.
- Repeated loading must be safe; registration APIs treat re-registering the
  same object as a no-op and reject conflicting registrations.

## `runtime`

```yaml
runtime:
  device: cuda
  dtype: float32
  seed: 42
  show_progress: true
```

Rules:

- Include `seed` in every committed config.
- Use `cpu` for the smallest smoke configs when feasible.
- Use `cuda` for representative full quantization configs when CPU execution is
  unrealistic.
- Keep dtype names simple: `float32`, `float16`, or `bfloat16`.

## `calibration`

See [dataset roles and benchmark safety](../../recipes/data/README.md#dataset-roles-and-benchmark-safety)
for calibration-source eligibility, provenance, and explicit experimental opt-ins.

LLM example:

```yaml
calibration:
  dataset: Salesforce/wikitext
  dataset_config: wikitext-2-raw-v1
  split: train
  n_samples: 128
  seq_len: 2048
  decode_steps: 0
```

VLM example:

```yaml
calibration:
  dataset: vqav2
  n_samples: 128
  seq_len: 2048
  decode_steps: 8
```

Rules:

- `n_samples` should be small in smoke configs and representative in benchmark
  configs.
- Choose `calibration.seq_len` for representative calibration inputs. Configure
  `evaluation.max_seq_len` and `export.max_seq_len` independently.
- Dataset-specific logic belongs in `recipes/data/`, not in config parsing.

### Gemma4 optional calibration image geometry

Calibration uses native HF preprocessing by default, independently of
`export.vision.profile`. To resize calibration images explicitly:

```yaml
calibration:
  image_height: 576
  image_width: 1056
```

Both values must be positive integers. This setting is applied before every
algorithm stage through the common RGB/PIL helper, with exception-safe restoration
of adaptive processor resizing. Pixel normalization, patchification, processor
budgets and placeholder insertion remain in HF. It changes the calibration
sample distribution, so record it when comparing quantization results. It does
not change eager benchmark images. Legacy explicit `model_args.vision` image
height/width remains an applied fallback; conflicting pairs reject.

### Text window format in mixed VLM calibration

Text-only entries of `calibration.datasets` (for example `wikitext2`) are random
windows of the tokenized corpus. `calibration.text_format` selects how a window
is presented to the model:

| Value | Window content |
|---|---|
| `raw` (default) | Corpus tokens using the tokenizer's default special-token behavior. |
| `bos` | BOS, then the corpus tokens. |
| `chat_prefix` | The chat-template continuation prefix used by chat-prefix perplexity, then the corpus tokens. |

`raw` preserves the historical default tokenizer call; `bos` and `chat_prefix`
tokenize the corpus with `add_special_tokens=False`. When these calls produce
identical corpus token streams, the same seed selects the same corpus window
starts for every format. If the default call adds special tokens, the streams
and their indexing may differ, so identical body start positions across formats
are not guaranteed. Prefixed formats drop corpus tokens at the end of each
window to keep the prefix and body within the existing sequence-length limit.
Image-text samples always use the processor chat template and are not affected.
A value other than the historical `raw` is part of the GPTQ FP-input cache
fingerprint, independently of the common loader default.

The common loader default remains `raw`. Only `gemma4_quantize.yaml` explicitly
selects `chat_prefix`, based on the existing
[Gemma4 E2B W4A16 comparison](https://github.com/Samsung/TICO/pull/1172)
against `raw` with the same evaluator. Those results are fake-quant measurements,
not integer-backend validation; no `bos`-calibrated quantized model was compared.
The choice does not extend to E4B, Qwen3-VL, or the Gemma4 assistant preset.
`chat_prefix` uses the same continuation prefix as the chat-prefix perplexity
evaluator; this does not represent every product prompt distribution:

```yaml
calibration:
  text_format: chat_prefix
```

The single-dataset calibration path and the Gemma4 assistant's separate
calibration path do not read this option.

### VLM per-dataset sample selection

Mixed VLM calibration entries accept a `filter` block with two independent
selection modes. To pin samples by their stored `question_id` values:

```yaml
calibration:
  datasets:
    vqav2:
      split: train
      filter:
        question_ids: [120, "007"]
```

IDs are dataset values, not row indices; replace these example IDs with values
from the chosen dataset and split. All matching rows are selected in dataset
order, including multiple rows with the same ID or image. Repeated requested
IDs do not duplicate rows. Integer and string forms match, including `7` and
`"007"`. ID selection only needs the `question_id` column: neither `field` nor
class metadata is required. `n_per_class`, `max_classes`, and `distinct_images`
do not limit this selection. Missing IDs produce a warning even with
`verbose: false`; no matches or a missing `question_id` column raises an error.

Without `question_ids`, a positive `n_per_class` activates class selection:

```yaml
calibration:
  datasets:
    textvqa:
      split: train
      filter:
        field: image_classes
        n_per_class: 5
        max_classes: 10
        distinct_images: true
```

Class selection requires `field` (default `image_classes`) to exist. It uses
explicit `classes` when provided, otherwise the most frequent classes up to
`max_classes` (all classes by default). A multi-label row is kept only when all
its target classes remain below quota. Rows are considered in dataset order,
and `distinct_images: true` (the default) deduplicates by `image_id` when present.

`question_ids` accepts a non-empty list of integers or strings (Python callers
may also pass a tuple, normalized to a list). String IDs retain leading zeroes;
boolean and float IDs are rejected. `question_ids: null` leaves class selection
available. Combining non-null `classes` with `question_ids` is an error, including
`classes: []`. All filter options retain their normal configuration validation
even when ID selection ignores them.

Either active filter loads the dataset in non-streaming mode and uses lightweight
metadata to select indices before decoding selected rows. The entry's `n_samples`
does not cap the selection. Recipe entries inherit `calibration.n_samples`
(default 128) when the count is omitted. The recipe parser rejects zero and
negative counts, so remove an entry to exclude a dataset. Adapters can skip
selected rows without a valid image. An absent or inactive filter uses the
usual `n_samples` loading path.

### Gemma4 cached PTQ calibration

Gemma4 PTQ can collect observer statistics through prefill and cached decode:

```yaml
calibration:
  seq_len: 2048
  decode_steps: 8
```

`calibration.decode_steps` defaults to `0`, preserving prefill-only calibration.
An enabled PTQ stage's `decode_calibration_steps` overrides it when specified,
including an explicit `0`. Set the value under `calibration` for the usual case;
use the stage override when that PTQ stage needs a different count. Both settings
require non-negative integer values. They do not add decode calls to GPTQ
calibration or to runs without an enabled PTQ stage.
Repeated enabled PTQ stages must resolve to the same count because they share
calibration inputs.

For each sample, a positive effective count `D` runs one multimodal prefill with
a fresh cache, followed by exactly `D` single-token forwards through the prepared
model. Each decode uses the preceding cache and the greedy token from the last
valid logits; EOS does not shorten calibration. Thus `D=2` means three forward
calls. Images are processed during prefill only.

Cached decode accepts `input_ids` with a matching binary 2D attention mask
(contiguous valid tokens, with left or right padding). Positions are derived
from that mask; supplied positions must match. Sliding-attention models require
left padding; right padding would leave gaps in their decode cache window and
is rejected before prefill. Inputs with existing caches,
shared-KV state, `inputs_embeds`, or explicit `per_layer_inputs` are rejected.

Input preparation reserves `D` positions from the context budget using the same
effective setting as execution: `seq_len: 2048` with `decode_steps: 8` permits at
most 2040 processed prompt tokens. The processed length includes expanded image
tokens and must also fit the native model context. Supported eager calibration
is independent of the static export capacity; explicitly static execution still
obeys its wrapper profile. Image structure is preserved; samples that cannot fit
fail with an error. Externally supplied calibration inputs are checked before
execution as well.

These calls collect statistics in `Mode.CALIB`. Gemma4 `new_*` observers
calibrate producer storage, and `present_*` observers calibrate attention
computation. A shared-KV consumer observes its producer's real KV input even
during prefill. These calls do not validate accuracy with a quantized cache.

Prefill-only calibration (`decode_steps: 0`) establishes the storage and compute
grids needed for ordinary cached inference and decode export. Positive decode
calibration remains available for broader activation-statistics coverage; the
existing preset default remains `8`. There are no independent `past_key` or
`past_value` observer roles. Obsolete overrides are rejected: use `new_*` for
storage and `present_*` for computation, then reprepare and recalibrate. See the
[Gemma4 cache boundary contract](../../recipes/export/gemma4_artifacts.md#kv-cache-boundaries)
for supported policies and checkpoint compatibility.

### Llama and Qwen3-VL cached PTQ calibration

For Llama and Qwen3-VL PTQ, `decode_steps` reserves the final dataset token IDs
for teacher-forced cached decode inside each sample's existing `seq_len` budget.
The PTQ stage's `decode_calibration_steps` overrides this value. Values must be
non-negative; short samples clamp to leave one prefill token. A one-token sample
cannot collect a nonempty past cache. Zero selects prompt-only calibration.
The defaults are zero for Llama and one for Qwen3-VL. Qwen image/video placeholders
must remain wholly in prefill, with the reserved suffix containing text tokens.
Pixels run only during prefill, and temporary mRoPE request offsets are restored
after calibration, including errors.

Llama prompt-only calibration explicitly generates cache outputs, even when the
source model has `use_cache=False`. This collects `new_*` persistent-storage and
`present_*` attention-compute statistics without decode calls. Llama has no
independent past-cache observers: prefill output and decode input share the
`new_*` storage grid. Positive `decode_steps` remains useful for calibrating
decode activation ranges, but is not required to freeze or export either mode.

Qwen uses two independent KV domains. `new_k` and `new_v` own persistent
storage (S); `present_key` and `present_value` own attention computation (C).
Prefill outputs, decode inputs and decode deltas use the same S dtype, scale
and zero-point. Current KV branches directly from the raw tensor into S and C;
cached S values are converted to C before concatenation. Both attention Concat
inputs and its output use C, even when S and C differ. A full `present` cache
output remains in S. Reading a cache with `use_cache=False` does not modify it.

Qwen prompt-only calibration (`decode_calibration_steps: 0`) collects both
domains even when cache output is disabled, so it can prepare prefill and decode
export without a separate past-cache calibration pass. Positive decode counts
still improve general activation-distribution coverage; the default remains one.
Padding is handled by the attention mask, without past-specific observer filtering.
Active affine S/C observers require observed ranges and valid frozen qparams;
a frozen flag or finite scale alone is insufficient. `NO_QUANT`, identity and
explicitly bypassed observers retain their valid uses. Append-only HF dynamic
caches and static host buffers retain S tensors; fixed or sliding HF buffers
still require the static tuple/delta interface with external masks.

Affine cache grids support independent S/C policies, including UINT8 and INT16.
Matching MX storage/compute policies remain supported when their block axis
does not cross sequence positions. Mixed MX/affine policies, differing MX
configurations and sequence-axis cache quantization are explicitly rejected;
they do not satisfy the same appendable cache contract. Matching MX eager
execution and structural Circle export are separate from affine CPU parity:
the Circle reference runtime does not currently provide an MX value codec.

The obsolete `past_key` and `past_value` quantization overrides are rejected.
Configure storage through `new_*` and compute through `present_*`, then reprepare
and recalibrate. State dictionaries and serialized modules containing the old
`obs_past_*` observers are also rejected; their three-domain qparams cannot be
silently migrated into this two-domain contract. Discard caches produced by an
old checkpoint when regenerating it. Preserve the version metadata attached to
PyTorch `state_dict()` objects when saving and loading; removing that metadata
also removes the evidence needed to distinguish the cache contract version.

## `model_args`

Use `model_args` only for model-family-specific details needed by wrappers,
export, or debug modes.

Qwen3-VL example:

```yaml
model_args:
  profile: npu_export
  vision:
    grid_thw: [8, 24, 24]
    visual_start_idx: 0
    spatial_merge_size: 2
```

Gemma4 E2B/E4B uses universal compact vision with native HF preprocessing.
Deployment geometry belongs under `export.vision`, independently of eager inputs:

```yaml
model_args:
  vision:
    validate_static_layout: false
export:
  vision:
    profile: gemma4_66x36_264
```

This profile exports a 1056 × 576 image, 2376 compact patches and 264 visual
tokens. It leaves HF's 2520-patch capacity and native image/video resizing
unchanged. `e2b_66x36_264` remains the equivalent historical default name;
`e2b_57x42_266` exports another geometry from the same compatible checkpoint.
The profile does not select a checkpoint execution mode or force calibration or
benchmark preprocessing. Old `model_args.vision.profile` is rejected with
instructions to move the value to `export.vision.profile`.

Optional calibration geometry uses `calibration.image_height/image_width`.
Legacy explicit `model_args.vision.image_height/image_width` still applies as a
calibration fallback; conflicting old/new dimensions reject. Independent
LLaVA-Bench image resize settings are benchmark policy, not deployment profile
requirements. See the [compact vision contract](../../recipes/export/gemma4_artifacts.md#compact-static-vision-inputs).

Rules:

- Keep generic quantization parameters under `pipeline`, not `model_args`.
- Set both Gemma4 `calibration.image_height` and `image_width` for optional
  calibration resizing; omit both for native HF preprocessing.
- Enable Gemma4 `validate_static_layout` only for calibration inputs whose image
  placeholders follow the deployment layout.
- Document any new model-family-specific fields in this README.
- The adapter owns interpretation of `model_args`.

## `pipeline`

`pipeline` is an ordered list. The runner executes enabled stages in order.

```yaml
pipeline:
  - name: gptq
    enabled: true
    weight_bits: 4
    perchannel: true

  - name: ptq
    enabled: true
    activation: int16
    linear_weight: uint4
```

Rules:

- `name` must match a registered stage in `recipes/stages/__init__.py`.
- `enabled: false` keeps a stage documented but skips it.
- Stage ordering is meaningful; do not rely on a stage reordering the pipeline.
- Prefer a new config file when changing the stage list.

### Common stage patterns

GPTQ + PTQ:

```yaml
pipeline:
  - name: gptq
    enabled: true
    weight_bits: 4
    perchannel: true
    symmetric: false

  - name: ptq
    enabled: true
    activation: int16
    linear_weight: uint4
```

PTQ-only smoke:

```yaml
pipeline:
  - name: ptq
    enabled: true
    activation: int16
    linear_weight: uint8
```

PTQ activation can also use an explicit spec mapping, for example MX:

```yaml
pipeline:
  - name: ptq
    enabled: true
    activation:
      kind: mx
      elem_format: fp8_e4m3
      axis: -1
    linear_weight: uint4
```

Weight-only PTQ keeps activations in the floating-point runtime dtype while
quantizing weights:

```yaml
runtime:
  dtype: float32

pipeline:
  - name: ptq
    enabled: true
    activation:
      kind: no_quant
    linear_weight: uint4
```

`no_quant` disables observer statistics and fake-quantization for the selected
role. It does not choose the floating-point execution dtype; `runtime.dtype`
does that. `activation: null` retains the normal default-resolution behavior and
must not be used as an alias for disabling activation quantization.

### Observer selection (`observer`)

Affine specs accept an optional `observer` field that selects the calibration
observer. The default is `minmax`.

```yaml
pipeline:
  - name: ptq
    enabled: true
    activation:
      kind: affine
      dtype: int16
      observer: ema
      momentum: 0.95
    linear_weight: uint4
```

Supported observer names (case-insensitive):

| Name | Observer | Extra kwargs |
|---|---|---|
| `minmax` | `MinMaxObserver` (default) | — |
| `ema` | `EMAObserver` | `momentum` (float, 0–1, default 0.9) |
| `mse` | `MSEObserver` | `num_grid` (default 80), `num_zp_grid` (default 41), `alternating_search` (default true), `max_alternating_iters` (default 4), `search_chunk_size` (default 1048576) |
| `mse_matmul` | `MSEMatMulObserver` | `num_grid`, `search_chunk_size` (Dataset MSE defaults); Linear `act_in` only |
| `mse_batched_matmul` | `MSEBatchedMatMulObserver` | Same kwargs; Llama, Gemma4 text and Qwen-VL text attention compute `present_key` / `present_value` only |
| `mse_grad_octav` | `MSEGradOCTAVObserver` (experimental) | OCTAV kwargs plus required `experimental: true`; public Python `loss_fn` integration required |
| `mse_octav` | `MSEOCTAVObserver` | `num_bins` (bounded dtype-dependent default), `max_iters` (default 100), `tolerance` (default 1e-6), `histogram_chunk_size` (default 65536) |
| `dataset_mse` | `DatasetMSEObserver` | `num_grid` (integer ≥ 2, default 80), `search_chunk_size` (positive integer, default 1048576) |
| `percentile` | `PercentileObserver` | `percentile` (float, default 99.99), `lower_percentile`, `upper_percentile`, `max_samples` (int, default 131072), `samples_per_batch` (int, default 4096), `seed` (int, default 0) |

Dataset MSE is opt-in; existing presets and `mse` retain their behavior:

```yaml
pipeline:
  - name: ptq
    activation:
      kind: affine
      dtype: int16
      observer: dataset_mse
      num_grid: 80
      search_chunk_size: 1048576
```

With `int16` and an omitted qscheme, activation inference selects per-tensor
symmetric quantization. Python uses
`affine(DType.int(16), observer=DatasetMSEObserver, num_grid=80)` with the class
imported from `tico.quantization.wrapq.observers.dataset_mse`. Observer path
overrides use the same name and kwargs through the existing resolver.

`mse` searches each batch and unions the selected clipping bounds. `dataset_mse`
first collects the whole range, then replays the same calibration execution to
sum every element's squared error for a fixed candidate set. It normally needs
two runtime passes; static-only sources need no model forward or dataset pass.
Built-in adapters own sample-local prefill/decode/cache state and the runner
owns replay scheduling. Final qparams freeze in `convert()`. No new stage or
phase fields are needed. `dataset_mse` does not accept legacy MSE alternating
search settings. See [Dataset MSE calibration](../../wrapq/README.md#dataset-mse-calibration)
for candidate policy, FP64 accumulation, memory budget, finite-search limits and
the reset/recalibrate requirement for unfrozen explicit checkpoints.

`PercentileObserver` supports per-tensor quantization only. When using
explicit `lower_percentile`/`upper_percentile`, the qscheme must be asymmetric.

Llama excludes unused attention-scale observers from calibration and conversion
when the scale is fused into a projection, including the default `npu_export`
profile. With `scale_fusion: none`, those observers remain active. Percentile
still requires calibration data for every active observer; include cached decode
inputs when calibrating the KV-cache paths.

The `observer` field is only valid for `kind: affine` specs. Using it with
`kind: mx` or `kind: no_quant` raises `ValueError`.

Dataset OCTAV uses the same affine selector and override parser:

```yaml
pipeline:
  - name: ptq
    activation:
      kind: affine
      dtype: int8
      observer: mse_octav
      num_bins: 2048
      max_iters: 100
      tolerance: 0.000001
      histogram_chunk_size: 65536
```

This runs two dataset passes (`range`, `histogram`), or no data pass for
static-only sources. Automatic mask roles (`attn_mask`, `attention_mask`,
`causal_mask`) use MinMax with the selected dtype/qscheme; explicitly assigning
OCTAV to a mask is rejected. Existing `mse` and `dataset_mse` policies are
unchanged. See [Dataset OCTAV](../../wrapq/README.md#dataset-wide-octav-calibration)
for histogram approximation, solver and checkpoint policies.

`mse_grad_octav` uses the same selector parser with required `experimental: true`,
but built-in recipe adapters do not supply `loss_fn` or guaranteed loss-ready
outputs. Selecting it in YAML alone is unsupported and pending gradient work
fails before calibration data access or statistics reset. Use the
[public Python gradient API](../../README.md#gradient-calibration) and
[synthetic Linear example](../../wrapq/examples/calibrate_gradient_synthetic.py)
at audited `QuantLinear` input/output activation sites. Static parameters and
per-channel gradient activations are unsupported. Automatic incompatible
selection at `attn_mask`, `attention_mask`, `causal_mask` and `mask_add` falls back
to MinMax with the resolved affine grid; explicit incompatible mask overrides
raise an error. No existing preset enables this observer.

#### Matmul-aware calibration

Matmul-aware calibration uses per-site overrides while the normal activation
policy continues to cover outputs, storage grids, RoPE and masks. The runnable
[`llama_matmul_ptq_only.yaml`](./llama_matmul_ptq_only.yaml) preset uses existing
named specs and selectors to target decoder Linear inputs and Llama attention
compute operands on CPU, including connected prefill/decode. It uses the normal
model/dataset loaders; the synthetic CPU tests require no remote downloads.
Both reconstruction specs use a `search_chunk_size` of 1048576 elements per
scoring tensor. When adapting the preset to larger models or longer contexts,
check the budget against the actual contraction extents to avoid the slower
tiled fallback. See [scoring budget guidance](../../wrapq/README.md#matmul-aware-calibration).

For a single layer the equivalent PTQ stage fragment is:

```yaml
pipeline:
  - name: ptq
    activation: int16
    linear_weight: uint8
    decode_calibration_steps: 2
    raw_overrides:
      model.layers.0.self_attn.q_proj.act_in:
        kind: affine
        dtype: int8
        observer: mse_matmul
        num_grid: 8
      model.layers.0.self_attn.present_key:
        kind: affine
        dtype: int8
        observer: mse_batched_matmul
        num_grid: 8
      model.layers.0.self_attn.present_value:
        kind: affine
        dtype: int8
        observer: mse_batched_matmul
        num_grid: 8
```

A complete synthetic Python example for Linear inputs is:

```python
import torch
from torch import nn
from tico.quantization import prepare, calibrate, convert
from tico.quantization.config import PTQConfig, affine
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.observers.mse_matmul import MSEMatMulObserver

torch.manual_seed(0)
model = nn.Linear(4, 2, bias=False).eval()
config = PTQConfig(activation=affine(DType.int(8)))
config.set_override("act_in", affine(
    DType.int(8), observer=MSEMatMulObserver, num_grid=8,
))
samples = [torch.randn(2, 4), torch.randn(3, 4)]
prepared = prepare(model, config)
report = calibrate(prepared, data_factory=lambda: iter(samples),
                   forward_fn=lambda module, sample: module(sample))
assert report.runtime_passes == 2
quantized = convert(prepared)
```

These selectors require the public `calibrate()` two-pass workflow. A global
matmul-aware activation policy also selects unsupported sites and is rejected
by source preflight. Automatic mask roles retain MinMax with the selected
dtype/qscheme; explicit matmul-aware mask overrides reject. Both observers
require per-tensor qparams. See the [WrapQ contract](../../wrapq/README.md#matmul-aware-calibration)
for the output reconstruction objectives, typed borrowed context, supported
layouts, memory policy and limitations.

Quantization-spec overrides use **replacement semantics, not partial-update
semantics.** An override defines a new quantization spec and does not inherit
omitted fields or observer-specific options from the role-level spec. For an
affine override, omitting `observer` selects the default `minmax` observer, and
`dtype` must be specified. To preserve a non-default observer and its settings,
repeat them explicitly in the override or reference a named spec containing
those settings.

```yaml
# Role-level: EMA observer with momentum.
activation:
  kind: affine
  dtype: int16
  observer: ema
  momentum: 0.95

# Override: change dtype to int8 but keep EMA — must repeat observer settings.
raw_overrides:
  model.layers.0.self_attn.q_proj.act_out:
    dtype: int8
    observer: ema
    momentum: 0.95
```

Preprocessing + GPTQ + PTQ:

```yaml
pipeline:
  - name: spinquant
    enabled: true

  - name: gptq
    enabled: true
    weight_bits: 4

  - name: ptq
    enabled: true
```

### GPTQ precision

The `gptq` stage accepts two precision settings with
[`Qwen3VLGPTQConfig`](../../algorithm/qwen3_vl_gptq/README.md#gptqv2-and-fp-input-caching)
(the Qwen3-VL default) and
[`UniversalGPTQConfig`](../../algorithm/gptq/README.md#choosing-the-gptq-core-and-precision)
(`variant: universal`).

| Option | Default | Controls |
|---|---|---|
| `hessian_dtype` | `torch.float32` | Storage and accumulation of the Hessian and GPTQv2 cross-term, plus Hessian factorization. |
| `inp_dtype` | `torch.float32` | Input Gram products (`X @ X.T`) and GPTQv2 cross-term products (`dX @ X.T`) before accumulation. |

Both options support only `torch.float32` (YAML `float32`, `fp32`, or `float`)
and `torch.float64` (YAML `float64`, `fp64`, or `double`). GPTQ rejects
recognized names such as `fp16` and `bf16` for these options.
These settings are independent of model execution dtype, weight bit width,
and activation quantization dtype.

Universal GPTQ validates both options even though its default classic core
ignores them. To use both settings, select a core that accepts them via
`gptq_factory`.

```yaml
pipeline:
  - name: gptq
    variant: universal
    gptq_factory: tico.quantization.algorithm.qwen3_vl_gptq.gptq.GPTQ
    hessian_dtype: float64
    inp_dtype: float32
```

### GPTQ SMSE sensitivity

When GPTQ uses sensitivity-aware MSE, set `pipeline.<index>.mse: smse` and
configure sensitivity under that GPTQ stage:

```yaml
pipeline:
  - name: gptq
    enabled: true
    mse: smse
    sensitivity:
      mode: compute
      path: null
```

Omitting `sensitivity` or its `mode` selects `compute`. Mode names are
case-insensitive.

| Mode | Behavior | `path` |
|---|---|---|
| `compute` | Compute sensitivity for the current run only. | Must be omitted or `null`. |
| `save` | Compute sensitivity, use it for this run, and save it, replacing an existing file. | Required, non-empty path. |
| `load` | Load sensitivity for this run; a missing file raises `FileNotFoundError`. | Required, non-empty path. |
| `cache` | Load if the file exists; otherwise compute, use, and save sensitivity. | Required, non-empty path. |

Saving creates missing parent directories. Loaded files must contain a
dictionary of sensitivity tensors. In `llama_quantize.yaml` and
`qwen3_vl_quantize.yaml`, GPTQ is `pipeline.2`; use that index for CLI overrides.
See the [SMSE CLI example](../README.md#gptq-smse-sensitivity) for a cache run.

Gemma4 also saves a `<path>.manifest.json` file describing calibration inputs.
Both `load` and a `cache` hit require a matching manifest. If it is missing or
incompatible, recompute with `save` or choose a new cache path.

### GPTQ calibration-set compression

The GPTQ stage can run over a compressed calibration set: K-Means
representatives selected from pooled activation features replace the GPTQ
replay set, and each representative carries its raw cluster size through
`GPTQConfig.sample_weights`, so the weighted Hessian of the compressed set
approximates the Hessian of the full set. Add a `compression` section to the
existing GPTQ stage entry:

```yaml
# Inside the existing pipeline entry with name: gptq
compression:
  n_clusters: 32   # required: number of representatives (k)
  seed: 0          # required: no hidden default; the selection depends on it
  layers:          # optional: layer names to capture; default: every nn.Linear
    - model.layers.5.mlp.down_proj
  features: best   # best | concat (default: best, silhouette layer choice)
  scan_samples: 4096 # optional: cap for the best-layer silhouette scan
  mode: centroid   # centroid | medoid (default: centroid)
  pooling: mean    # mean | rms (default: mean)
  projection: none # none | pca (default: none)
  n_components: 64 # used by projection: pca
```

Behavior and scope:

- Feature collection replays the full calibration set once on the
  floating-point model before GPTQ wraps it; the total cost is N feature
  forwards plus `k` GPTQ replays instead of N GPTQ replays. Accepted
  approximation: the clustering features come from the pristine
  floating-point model, while GPTQ Hessians accumulate on the partially
  quantized wrapped model, so layer-input distributions drift block by
  block during GPTQ; the selected representatives (and their weights) are
  not re-derived from the drifted distributions. This is inherent to
  collecting any statistics up front (classic GPTQ does the same).
- The default `features: best` scores every candidate layer with an O(N^2)
  float64 pairwise-distance matrix: about 0.5 GB at N=8 000, 0.8 GB at
  N=10 000, and 3.2 GB at N=20 000. Set `scan_samples` to cap the scan:
  when the set is larger, the layer choice is made on a deterministic
  evenly spaced row subsample and the winning layer's representatives are
  recomputed on the full set, so cluster sizes keep the full-set scale and
  only the layer choice depends on the subsample. `scan_samples` must
  exceed `n_clusters` and is rejected for `features: concat` (no scan).
  With a single captured layer no scan runs at all: the silhouette cannot
  affect the layer choice, so representatives for that layer are selected
  directly.
- Feature collection itself retains one `(N, D)` float64 CPU tensor per
  captured layer: total host storage is `8 * N * sum(D_l)` bytes over the
  captured layers, collected in full before any subsampling —
  `scan_samples` bounds only the silhouette scan, not this storage. For a
  Llama-3.2-1B-like model (16 decoder layers, hidden size 2 048,
  intermediate size 8 192) with every `nn.Linear` input captured including
  the LM head, the feature dimension is
  `16 * (6 * 2 048 + 8 192) + 2 048 = 329 728` (each decoder layer
  contributes 6 × 2 048 for the attention and gate/up projections plus
  8 192 for `down_proj`; the LM head adds 2 048). That is roughly
  322 MiB at N=128, 1.26 GiB at N=512, 2.52 GiB at N=1 024,
  10.06 GiB at N=4 096 and 20.13 GiB at N=8 192, plus temporary
  allocations during concatenation and clustering. For large calibration
  sets, capture a short explicit `layers` list (one or two candidate
  layers) instead of every `nn.Linear`.
- Replay uses one forward per representative (ascending calibration order)
  with one scalar weight per forward. Batched calibration entries are
  deterministically split per row; entries whose structure cannot be split
  (e.g. batched mapping-style VLM samples) raise an error. The replay
  contract is enforced: the adapter must declare the
  `preserves_calibration_replay` capability (one model forward per
  calibration entry, in order; the class that defines the effective
  `forward_calibration` — found via the MRO, covering direct and
  intermediate overrides alike — must declare it in its own class body), and
  the stage verifies after the replay that
  the captured batch count equals the representative count, so adapters that
  merge or split entries fail loudly instead of misattributing the weights.
- Weights are raw cluster sizes (`sum == N`), never normalized, so the
  GPTQ damping keeps the full-set Hessian scale.
- `n_clusters >= N` prints a warning and runs the unchanged full-set path
  without sample weights. Explicit `layers` names are resolved against the
  model structure during the preflight (reusing the feature collector's
  layer resolution): an unknown name fails before the SMSE sensitivity
  resolution, before the feature-collection replay and before the
  `n_clusters >= N` no-op decision — a typo is never silently ignored — and
  the silhouette `k >= 2` requirement counts distinct resolved layers
  (duplicated names deduplicate). Implicit candidate discovery (omitting
  `layers`) is skipped when compression will not run (reliable counts and
  `n_clusters >= N`), so a model without any `nn.Linear` submodule still
  takes the documented no-op path. Explicit `sample_weights` cannot be combined with
  `compression`: the compressed replay replaces them with the selected
  representatives' cluster sizes, while the no-op path would keep them, so
  the combination is rejected before any replay. For entry shapes whose
  sample count cannot be
  inferred reliably (mapping-style entries, unbatched 1-D entries), the
  no-op decision is deferred until after feature collection, when the
  actual feature-row count is known: entries that actually carry more
  than one sample are then rejected by the alignment check instead of
  silently skipping compression. `n_clusters <= 0`, unknown keys, or missing
  required keys raise before any replay. `n_clusters: 1` requires
  `features: concat` (no silhouette) or a single captured layer with the
  default `features: best`; with several candidate layers it is rejected by
  a model-structure preflight before the SMSE sensitivity resolution and
  before feature collection, so a doomed config pays neither the
  forward/backward sensitivity passes (and writes no sensitivity cache)
  nor the collection forwards. Configs whose quantizer does not
  apply `sample_weights` (flagged via the config's `supports_sample_weights`
  capability; for example `variant: universal`) fail loudly.
- Scope is the GPTQ replay only. Compression affects only the GPTQ replay
  dataset: `ctx.calibration_inputs` are never modified, so subsequent PTQ
  dataset-wide activation observers and GPTQ SMSE sensitivity collection
  continue to use the full calibration dataset. Activation quantization
  parameters may still differ indirectly because compression can change the
  resulting GPTQ weights, and those weights change the activation
  distributions observed during later calibration. Note that dataset
  composition (the selected representatives) now determines the GPTQ Hessian
  estimate by design.

### Qwen3-VL GPTQv2 and FP input caching

For the built-in Qwen3-VL adapter, the default GPTQ stage variant selects
`Qwen3VLGPTQConfig`. To enable GPTQv2 with a disk cache, add these fields to the
existing GPTQ stage while retaining its weight policies and subsequent PTQ stage:

```yaml
# Inside the existing pipeline entry with name: gptq
variant: default
gptq_v2: true
fp_inputs_cache_path: ./out/qwen3_vl/fp_inputs_cache
```

`fp_inputs_cache_path` names a directory; its default `null` collects FP inputs
without a disk cache. The [Qwen3-VL GPTQv2 guide](../../algorithm/qwen3_vl_gptq/README.md#gptqv2-and-fp-input-caching)
owns memory behavior, cache publication, and reuse validation.

These options apply to the model-specific default variant. `variant: universal`
selects `UniversalGPTQConfig` instead; use its
[core and native-input settings](../../algorithm/gptq/README.md#choosing-the-gptq-core-and-precision)
to configure GPTQv2 through Universal GPTQ.

### GPTQ-to-PTQ weight qparam reuse

When GPTQ runs before PTQ, it updates the model weights and attaches the
per-module weight qparams used for that update. By default, PTQ reuses those
qparams in matching PTQ weight observers:

```yaml
pipeline:
  - name: gptq
    enabled: true
    weight_bits: 4
    weight_bits_overrides:
      model.visual.patch_embed.proj: 8

  - name: ptq
    enabled: true
    reuse_gptq_qparams: true  # default: true
    linear_weight: uint4
    vision_patch_embed_weight: uint8
```

Keep the GPTQ and PTQ weight policies compatible for every reused module,
including bit-width, signedness, qscheme, and channel granularity. The example
uses 8-bit asymmetric per-channel quantization for the Qwen3-VL vision patch
projection in both stages.

The handoff validates the actual attached GPTQ quantizer against each prepared
PTQ weight observer, after PTQ overrides have been applied. Its unsigned integer
range must match exactly: GPTQ 4-bit to PTQ `uint8`, GPTQ 8-bit to PTQ `uint4`,
and an unsigned GPTQ grid to a signed PTQ dtype all raise `ValueError` with the
module name and both quantization settings. The handoff does not change either
stage's bit-width or translate signed and unsigned grids automatically.

Scale and zero-point values must be valid for the target weight layout. Scales
must be finite and positive; zero-points must be finite integers in range.
Per-channel observers require float32 scales. Attached GPTQ metadata must retain
the original `maxq` and `perchannel` flag; scale and zero-point alone are not
enough to establish compatibility.
Channel axes and qparam shapes are checked against the wrapped weight. A
per-channel mapping can be collapsed to a per-tensor observer only when all
channel qparams are identical. All matched modules are checked before any
observer is loaded or locked, so an invalid module leaves the other observers
unchanged. Compatible qparams remain locked throughout PTQ calibration.

Set `reuse_gptq_qparams: false` to let PTQ weight observers compute qparams
from the current model weights. If GPTQ already ran, these are the GPTQ-updated
weights, not the original pre-GPTQ floating-point weights.

When reuse is enabled after an enabled GPTQ stage, PTQ fails if GPTQ metadata is
missing or if no PTQ weight observer accepts the attached qparams. Successful
reuse reports the number of matched PTQ weight observers.

## `evaluation`

LLaMA, Qwen3-VL, and Gemma4 use **FP eager vs Quant eager** for standard
quantization quality measurements. See the
[evaluation protocol](../../recipes/evaluation/README.md#standard-quality-protocol-fp-eager-vs-quant-eager)
for paired commands, metadata, PPL windows, and legacy checkpoint migration.

| Key | Default | Meaning |
|---|---|---|
| `max_seq_len` | `null` | Native model context when null; otherwise a positive integer no larger than the loaded model capacity |
| `use_cache` | `true` | Inference KV-cache default for both FP and Quant |
| `output_dir` | `null` | Optional directory for `evaluation_protocol.json` |

`calibration.seq_len` never limits evaluation or modifies pretrained positional
configuration. `export.max_seq_len` never supplies an evaluation default.
An explicit task-level PPL window (`perplexity.max_seq_len` for LLaMA,
`ppl.max_seq_len` for VLMs) may be smaller than the evaluation context. Record
the PPL window and stride when comparing scores.

```yaml
calibration:
  seq_len: 2048
evaluation:
  enabled: true
  max_seq_len: null
  use_cache: true
  output_dir: ./out/evaluation/fp
export:
  enabled: false
  max_seq_len: 2048
```

The calibration and export lengths remain 2048 in this example; the eager
evaluation uses the native model context. The `*_eval_suite.yaml` presets use
this policy. Other presets with an explicit evaluation limit keep that limit.
The static export default is independently `min(2048, model context)`;
set `export.max_seq_len` explicitly to reproduce another deployment profile.

LLM example:

```yaml
evaluation:
  enabled: true
  perplexity:
    dataset: Salesforce/wikitext
    dataset_config: wikitext-2-raw-v1
    split: test
  lm_eval_tasks: null
  max_seq_len: 2048
```

VLM example:

```yaml
evaluation:
  enabled: false
  vlm_tasks:
    - vqav2
    - textvqa
  coco: false
  llava_bench: false
  mmlu:
    enabled: false
    subjects: null
    n_shots: 5
    n_samples: -1
    batch_size: 1
  n_samples: 50
  max_seq_len: 2048
```

Rules:

- Expensive evaluation should default to `enabled: false` in smoke configs.
- Evaluation helpers belong in `recipes/evaluation/`.
- The model adapter decides which evaluation fields are meaningful.

### Selecting top-level evaluation targets

`evaluation.selected_tasks` is an optional exclusive allow-list used by the
evaluation adapters. It is normally populated by the `evaluate.py --tasks`
option.

```yaml
evaluation:
  enabled: true
  selected_tasks:
    - mmmu
    - ppl
```

Selection rules:

- When `selected_tasks` is absent or `null`, existing per-target `enabled`
  values and truthy fields determine which evaluations run.
- When `selected_tasks` is a list, only the listed top-level targets run.
- A selected target runs even when its nested `enabled` value is `false`.
- Dataset names, subjects, sample counts, and other benchmark details still
  come from their existing YAML fields or `--set` overrides.
- An explicit empty list runs no evaluation targets.
- Target names are canonical and have no aliases.

Canonical targets:

```text
LLaMA:
  lm_eval
  ppl

Qwen3-VL / Gemma4:
  vqa
  coco
  llava_bench
  videomme
  mmlu
  hellaswag
  mmmu
  ppl

Gemma4 only:
  cached_nll
```

`cached_nll` scores the first target from the last prefill logit and each
remaining target with a cached decode step. Use at least two targets per chunk
to exercise past-KV reads. The existing `ppl` targets score each window with one
uncached forward. Chunks are contiguous, non-overlapping spans of the
tokenized corpus; every variant under comparison therefore sees identical
targets, and the per-chunk records allow paired differences.

```yaml
evaluation:
  cached_nll:
    enabled: true
    dataset: wikitext2
    split: test
    mode: chat-prefix       # chat-prefix | raw
    prefix_tokens: 512      # prefilled corpus tokens (scored separately as prefill-only)
    target_tokens: 256      # teacher-forced cached targets per chunk
    n_chunks: 16
    start_offset: 0         # token offset of the first chunk
    output_json: null       # optional file, created exclusively
```

The context budget is checked on the actual chat-prefix token count `H`
(0 in `raw` mode) before the first model forward:
`H + prefix_tokens + target_tokens <= evaluation.max_seq_len`. The `T` targets
are scored from the prefill's last logit plus `T - 1` cached decode steps, so
the peak cached length is one token shorter than `H + P + T`; the whole-chunk
budget is kept deliberately conservative rather than allowing that extra
token. Corpus text comes from the registered dataset adapter (for example the
MMLU adapter renders question and choices); rows are joined with `"\n\n"`
exactly as the perplexity helpers do, empty WikiText rows included, and a
corpus without any non-whitespace text is rejected before tokenization. The
summary reports the mean NLL and `exp(mean NLL)` over the cached targets, the
valid scored-token count, the chat-prefix token IDs, and a separate
prefill-only score; prefix tokens are never counted as cached targets.

`lm_eval` requires a non-empty `evaluation.lm_eval_tasks` value. `vqa`
requires a non-empty `evaluation.vlm_tasks` value. `mmmu` requires an explicit
`evaluation.mmmu.dataset: MMMU/MMMU_Pro`; the original mixed MMMU evaluation
is unsupported. Other selected targets may use their evaluator defaults when
their detail mapping is omitted.

CLI examples:

```bash
# Run only the configured LM-Eval benchmark list.
python -m tico.quantization.examples.evaluate \
  --config tico/quantization/examples/configs/llama_eval_suite.yaml \
  --tasks lm_eval
```

```bash
# Run only MMMU and PPL; preserve their YAML detail settings.
python -m tico.quantization.examples.evaluate \
  --config tico/quantization/examples/configs/qwen3_vl_eval_suite.yaml \
  --tasks mmmu,ppl
```

```bash
# Select the VQA evaluator and override its dataset list separately.
python -m tico.quantization.examples.evaluate \
  --config tico/quantization/examples/configs/qwen3_vl_eval_suite.yaml \
  --tasks vqa \
  --set 'evaluation.vlm_tasks=[vqav2,textvqa]'
```

## `evaluation.vqav2`

Only the selected `vqa` target with `vqav2` in `evaluation.vlm_tasks` uses
this mapping. Omission, null or `enabled: false` preserves the legacy EM-only
integer tuple and console format. The two Gemma4 evaluation suites opt in.
Other VLM presets can opt in with `--set evaluation.vqav2.enabled=true`.

| Field | Default inside the mapping | Meaning |
|---|---|---|
| `enabled` | `true` | Boolean. Report VQA Accuracy and legacy EM from one answer. |
| `profile` | `lmms_v1` | Always normalize both sides. `gt_legacy` applies full normalization only for non-unanimous cleaned references. |
| `prompt_mode` | `tico` | Keep "Return ONLY the final answer with no extra words." Use `lmms` for "Answer the question using a single word or phrase." |
| `output_dir` | `null` | Optional new directory for predictions and summary. Keep the protocol directory outside it. Duplicate VQAv2 tasks use suffixes `.2`, `.3`, etc. |

The enabled path requires ten valid answers, the question and both IDs.
Unknown options are rejected. Prompt changes affect evaluation only.
The [VQAv2 workflow](../../recipes/evaluation/README.md#vqav2-generation-and-paired-evaluation)
covers the separate Judge command, paired comparisons and CPU-only imports.
No VQAv2 Judge is loaded during generation.

## `evaluation.llava_bench` for judge-based LLaVA-Bench scoring

The [Qwen3-VL evaluation preset](qwen3_vl_eval_suite.yaml) uses the following
judge settings. See the [LLaVA-Bench CLI workflow](../README.md#llava-bench-judge-evaluation)
for generation and judging commands.

```yaml
evaluation:
  enabled: true
  llava_bench:
    enabled: true
    mode: judge
    dataset: lmms-lab/llava-bench-in-the-wild
    split: train
    n_samples: 50
    start_index: 0
    max_new_tokens: 512
    temperature: 0.0
    image_max_pixels: 602112  # 768 * 28 * 28
    image_min_pixels: null
    resized_height: null
    resized_width: null
    visual_token_margin: 256
    candidate_label: Qwen3-VL-4B-Instruct
    baseline_label: reference
    candidate_answers: null
    baseline_answers: null
    regenerate: true  # Recompute candidate answers for each FP/Quant run.
    output:
      dir: ./out/qwen3_vl_eval_suite/llava_bench
      answers: ./out/qwen3_vl_eval_suite/llava_bench/qwen3_vl_4b.answers.jsonl
      reviews: ./out/qwen3_vl_eval_suite/llava_bench/qwen3_vl_4b.llama3_2_3b.reviews.jsonl
      summary: ./out/qwen3_vl_eval_suite/llava_bench/qwen3_vl_4b.llama3_2_3b.summary.json
    judge:
      enabled: true
      model_id: unsloth/Llama-3.2-3B-Instruct
      device: cuda
      dtype: float16
      max_new_tokens: 256
      temperature: 0.0
      swap_order: true
```

Rules:

- Use the original LLaVA-Bench question for generation; do not add short-answer
  constraints.
- Use greedy decoding for reproducible generation and judging unless an
  experiment explicitly requires sampling.
- For a fixed context, set `max_seq_len` and bound `image_max_pixels`. If the
  processed input still exceeds `max_seq_len - max_new_tokens`, evaluation
  raises an error. Reduce the image or generation budget.
- Report the judge model ID with every result. Llama 3.2 3B is useful for
  inexpensive regression checks, not for official-score claims.
- Use `judge.swap_order: true` for FP-vs-quant or baseline-vs-candidate
  comparisons to reduce judge position bias.
- To reuse an existing answer JSONL, set `candidate_answers` to its path and
  `regenerate: false`. The preset enables regeneration by default.
- Set `baseline_answers` when comparing a candidate answer file against an FP or
  runtime baseline. If `baseline_answers` is unset, the dataset reference answer
  is used as the baseline.

## `evaluation.mmmu` for MMMU-Pro multiple-choice evaluation

The Qwen3-VL and Gemma4 evaluation presets share this schema:

```yaml
evaluation:
  max_seq_len: 2048
  mmmu:
    enabled: true
    dataset: MMMU/MMMU_Pro
    subjects: [vision]
    n_shots: 0
    n_samples: 1000
    prompt_mode: strict_single_letter
    max_new_tokens: 16
    input_max_seq_len: null
    output_jsonl: null
    temperature: 0.0
    verbose: false
```

| Field under `evaluation.mmmu` | Configuration contract |
|---|---|
| `enabled` | Enables MMMU under normal target selection; an explicit `selected_tasks` list controls selection instead. |
| `dataset` | Required explicitly: `MMMU/MMMU_Pro`. The original mixed `MMMU/MMMU` benchmark is unsupported. |
| `subjects` | MMMU-Pro configurations: `vision`, `standard (4 options)`, and `standard (10 options)`. |
| `n_shots` | Few-shot count for the standard configurations; the image-only `vision` path ignores shots. The recipe default is 5; the vision presets set 0. |
| `n_samples` | Sample limit per configuration; the recipe default `-1` evaluates all samples. |
| `prompt_mode` | Vision only: `strict_single_letter` (default), `official_direct`, or `official_cot`. |
| `max_new_tokens` | Positive integer; explicit values override mode defaults. Omitted/`null` selects 16 for strict vision and standard configurations, 256 for direct vision; CoT requires an explicit value. |
| `input_max_seq_len` | Optional positive, fixed input cap including text and image tokens. Omitted/`null` uses automatic budgeting. |
| `output_jsonl` | Optional new diagnostic output file; omitted/`null` disables diagnostics. An existing file raises `FileExistsError`. |
| `temperature` | Generation temperature; defaults to `0.0`. |
| `verbose` | Overrides the evaluation's verbose setting when supplied. |

An explicit budget in a preset still wins when overriding `prompt_mode`; set
`max_new_tokens` as well, or use `null` to request the mode default. The total
input-plus-output capacity comes from `evaluation.max_seq_len`.

The [MMMU protocol guide](../../recipes/evaluation/mmmu_pro.md) owns supported-scope
validation, prompt migration, versioned answer parsing, and the diagnostic JSONL
contract. Its [budgeting rules](../../recipes/evaluation/mmmu_pro.md#configuration)
and [fixed-input comparison](../../recipes/evaluation/mmmu_pro.md#fixed-input-output-budget-comparison)
explain how these fields affect comparable FP/Quant runs.

## `export`

`preserve_embedding_quantization` is a boolean and defaults to `false`; the CLI
equivalent is `--preserve-embedding-quantization`. See
[CPU embedding contracts](../../../../docs/cpu_token_embedding.md) for supported
paths and the exact export policy.

`move_affine_quantize_before_layout` defaults to `true` and moves existing fixed
INT16 affine Q/DQ before supported private layout chains. It does not create or
calibrate a grid. `legalize_mx_affine_domains` defaults to `false`; an MX deployment
can opt in to operand adapters and native MX output rounding while preserving
explicit source and output boundaries. Both options, together with embedding
preservation, are forwarded to each staged Circle conversion through the resolved
`CompileConfigV1`. Explicit `true`/`false` values are required; strings, numbers,
and `null` raise a type error. Omission retains the public compile default.
See the [export guide](../../recipes/export/README.md) for the policy contract.

```yaml
export:
  enabled: false
  preserve_embedding_quantization: false
  move_affine_quantize_before_layout: true
  legalize_mx_affine_domains: false
  output_dir: ./out/llama
  artifacts:
    - ptq_checkpoint
```

Rules:

- When `output_dir` is provided, quantization saves
  `effective_quantize_config.yaml` and standalone export saves
  `effective_export_config.yaml` there, including CLI overrides.
- Use relative paths in committed configs.
- Artifact names should be stable and lower snake case.
- Export implementation belongs in `recipes/export/` and adapter orchestration.
- `circle_per_layer` is a generic artifact key; the selected model adapter
  chooses the model-family-specific stage layout.
- LLaMA `circle_bundle` opts in to paired prefill/decode Circle stages with a
  versioned manifest, frozen host context, and optional local tokenizer files
  under `output_dir`. It always exports paired stages regardless of
  `export.prefill_decode`, requires float32 model export or a supported
  quantized checkpoint, and needs `export.max_seq_len >= 2`.
  See the [bundle contract](../../recipes/export/llama_artifacts.md#llama-circle-bundles)
  and [generation CLI](../README.md#generate-from-a-llama-circle-bundle).
- Qwen3-VL Circle export requires `model_args.profile: npu_export`, and its
  fixed vision grid/start/merge values must match the wrapped checkpoint.
- Gemma4 `export.vision.profile` selects deployment geometry only. Compatible
  checkpoints support multiple profiles in separate output directories; frozen
  token-axis grids can constrain geometry reuse.
- Gemma4 `export.vision.granularity` accepts `monolithic`, `encoder`,
  `encoder_with_post`, `layer`, or `both`. `encoder` exports the complete vision
  pipeline as patch embedder, whole encoder stack, pooler, and post projection.
  `encoder_with_post` keeps the patch embedder separate and combines the entire
  encoder stack, pooler, and full post projection into one graph (two vision
  Circle files). Select it with
  `--set export.vision.granularity=encoder_with_post`. `layer` splits each encoder
  layer instead; `both` retains monolithic plus layer export. The API default
  and the E2B/E4B export presets use `layer`. Select the
  four-stage form with `--set export.vision.granularity=encoder`; see the
  [vision artifact contract](../../recipes/export/gemma4_artifacts.md#circle_layers-vision-pipeline).

## CLI overrides

Simple values can be overridden with `--set`:

```bash
python -m tico.quantization.examples.quantize \
  --config tico/quantization/examples/configs/llama_quantize.yaml \
  --set runtime.device=cpu \
  --set calibration.n_samples=1 \
  --set evaluation.enabled=false
```

Use dedicated config files for changes to `pipeline` stage ordering or large
nested model-specific structures.

The [CLI override reference](../README.md#cli-overrides) covers numeric and named
pipeline selectors and the convenience aliases.

## Gemma4 static generation prefill

`static_gemma4_runtime.yaml` and `static_gemma4_e4b_runtime.yaml` accept these
fields under `debug.static_gemma4_runtime`:

| Field | Default | Meaning |
|---|---|---|
| `last_token_only_prefill` | `false` | Finish a supported terminal shared-KV decoder suffix with one query at the final valid prompt position. All normal decode layers still execute. Must be a boolean. |
| `ple_prefill_split` | `false` | Also compute PLE only for full-sequence prefix layers and the suffix final valid token. Requires `last_token_only_prefill: true`; uses range-aware model-backed lookup. Export uses the same `export.ple_prefill_split` flag with `prefill_decode: true` and `.pt` lookup. |
| `finalize_compatibility` | `null` | Omitted wrapper-backed policy resolves to `strict`. `approximate` permits only SDPA prefill to unrolled finalize in the trailing shared-KV consumer suffix. Saved stages inherit the manifest policy when omitted and reject an explicit conflicting policy. Does not enable either prefill option. |
| `decode_kv_policy` | `null` | Model-backed default is `compact_sliding_v1`; saved stages select their recorded policy. An explicit `compact_sliding_v1` or `full_capacity_v1` must match a loaded bundle. Export uses `export.decode_kv_policy`, default `compact_sliding_v1`. |
| `text_artifacts` | `null` | Optional directory containing `text_pipeline.json` and matching decoder/LM-head Circle stages; selects CPU reference execution. Requires re-export for legacy directories lacking the manifest. |

New static exports use layer-specific Q=1 key capacities: `min(max_seq_len,
sliding_window)` for sliding attention and `max_seq_len` for full attention.
Prefill retains the full static query/key length. Schema 1 saved bundles keep
the legacy full-capacity decode ABI. `max_seq` still limits the full context;
sliding eviction never resets absolute RoPE position. See the
[compact cache shapes](../../recipes/export/gemma4_artifacts.md#compact-q1-cache-and-attention-shapes).

The prefill option applies to initial generation prefill, with the existing batch-size-1,
right-padding contract. A model without a shared suffix keeps full prefill;
malformed producer bindings or unsupported quantized activation policies raise
clear errors. Calibration and eager evaluation do not use this option. Saved
quantized text stages require matching calibrated frontend inputs; the inspector's
default frontend is floating point. See the
[artifact contract and commands](../../recipes/export/gemma4_artifacts.md#last-token-only-generation-prefill)
for alias reuse, supported observer policies, comparison, and export instructions.

`export.ple_prefill_split` defaults to `false`. Enable it with
`export.ple_embedding_format: pt` (or an `auto` table exceeding the existing
Circle size threshold) to replace full prefill PLE projection with prefix/suffix
artifacts. Circle lookup retains its all-layer ABI and is rejected for split PLE.
`export.prefill_decode: false` cannot be combined with this option. Models without
PLE or an eligible suffix keep their existing export.

`export.finalize_compatibility` accepts only `strict` (default) or `approximate`;
unknown strings, booleans, numbers, and `null` reject with a diagnostic.
It is separate from the boolean `export.strict` tracing option. The approximate
policy permits SDPA prefill to reuse existing unrolled decode artifacts for the
trailing shared-KV finalize suffix; all structural, cache, tensor, observer,
quantization and PLE restrictions remain active. Other layout mismatches reject.
Enable the deployment configuration explicitly:

```yaml
model_args:
  attention:
    layout: unrolled
    prefill_layout: sdpa
export:
  prefill_decode: true
  finalize_compatibility: approximate
  ple_prefill_split: true
  ple_embedding_format: pt
```

To execute that finalize path, independently enable runtime options:

```yaml
debug:
  static_gemma4_runtime:
    last_token_only_prefill: true
    ple_prefill_split: true
    finalize_compatibility: approximate
```

For wrapper-backed evaluation, supply a wrapper with the intended attention
layouts; the compatibility option does not change those layouts. For saved
pipelines, the manifest is authoritative: leave the runtime policy omitted
(or `null`) to inherit it, or explicitly select the same policy. A runtime
`approximate` setting cannot override a strict saved pipeline.

The policy is recorded in the export configuration. Approximate-policy exports
use text manifest schema 4; strict exports keep schema 2/3 as appropriate and
legacy schema 1/2/3 always means strict. `finalize_is_approximate` records an actual
permitted substitution, so matching layouts or no shared suffix still report
false. Approximation is not a numerical equivalence or accuracy-validation claim.
Independently evaluate deployment accuracy on the intended hardware and
checkpoint. See the
[compatibility policy reference](../../recipes/export/gemma4_artifacts.md#finalize-compatibility-policy).

## Adding a new config preset

1. Pick an existing config that is closest to the intended workflow.
2. Copy it and rename it using the naming convention.
3. Keep `model.family` consistent with an existing adapter unless the config is
   for a standalone example script.
4. Keep every stage name consistent with the stage registry.
5. Set `evaluation.enabled` and `export.enabled` intentionally.
6. Run a one-sample smoke test.
7. Add the new preset to documentation if it is a public workflow.

## Config checklist

Before committing a config:

- No secrets, personal paths, or machine-specific cache directories.
- `runtime.seed` is set when the config uses recipe runners.
- `model.family` is registered when the config uses recipe runners.
- `model.adapter`, when set, names a registered adapter for the same family and
  the package providing it is listed under `extensions`.
- Every `pipeline[*].name` is registered when the config has a pipeline.
- The config has a clear purpose: smoke, PTQ-only, GPTQ+PTQ, benchmark, debug,
  or export.
- Expensive evaluation/export is disabled unless the config is explicitly a
  benchmark/export preset.
- A minimal smoke command has been tested.
