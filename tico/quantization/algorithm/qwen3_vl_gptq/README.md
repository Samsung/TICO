## qwen3_vl_gptq

A Qwen3-VL specific GPTQ implementation. It applies the same core GPTQ algorithm as
[`../gptq/`](../gptq/README.md), but restructures the calibration and conversion flow
around Qwen3-VL's multimodal architecture, which the generic LLaMA-oriented quantizer
cannot handle.

### Why a separate implementation?

The generic `gptq/` quantizer assumes a single stack of decoder layers
(`model.model.layers`) and captures calibration inputs at the first decoder layer.
Qwen3-VL breaks those assumptions:

- **Two towers.** The model has a vision tower (patch embed → vision blocks →
  merger / deepstack mergers) and a text decoder, each needing its own
  layerwise pass.
- **Heterogeneous calibration batches.** Vision-language batches carry
  `pixel_values` (or `pixel_values_videos`) plus image tokens; text-only batches
  don't. Vision stages must only see vision batches, while text layers consume all
  batches.
- **Deepstack.** Qwen3-VL injects deepstack visual embeddings into early text
  decoder layers. When re-forwarding layer outputs for the next layer, the same
  `_deepstack_process` merging must be replayed, or the cached hidden states drift
  from the real forward pass.
- **Conv3d patch embed.** The vision patch embedding is a `Conv3d`; the bundled
  `gptq.py` adds Conv3d input unfolding for Hessian accumulation.

### How it works

1. **`prepare(model, config)`** — replaces `model.forward` with a wrapper that
   caches the *raw* model inputs (args/kwargs) and returns `None` without running
   the model. Pass `pixel_values` or `pixel_values_videos` by keyword.
   The recorder uses these keyword arguments to identify batches for the
   separate vision cache. Positional inputs alone skip vision collection.
2. **Calibration** — you call `model(...)` on your calibration batches (both
   vision-language and text-only). Nothing is executed; inputs are only recorded.
3. **`convert(model)`** — restores the original forward, resolves the Qwen3-VL
   components via the config's attribute paths, then quantizes stage by stage:

   1. `vision.patch_embed` — raw replay of vision batches, hooks collect stats.
   2. `vision.blocks` — first-block entry inputs are captured by replaying vision
      batches, then each block is quantized and re-forwarded layerwise (as in
      classic GPTQ).
   3. `vision.merger` — raw replay of vision batches.
   4. `vision.deepstack_merger[i]` — raw replay of vision batches, one merger at
      a time.
   5. `text.layers` — first-layer entry inputs are captured from *all* batches,
      then each decoder layer is quantized and re-forwarded layerwise, applying
      deepstack post-processing where applicable.
   6. `lm_head` (optional) — raw replay of all batches.

   If no vision batch was cached, vision stages are skipped with a warning.

As with the generic implementation, GPTQ performs **fake quantization** (weights
stay float, snapped to the grid), and the per-module `Quantizer` objects are
attached as `model.quantizers` (keyed by fully qualified module name) for reuse by
a subsequent real quantization step (e.g. `wrapq` / PTQ).

### Configuration (`Qwen3VLGPTQConfig`)

`Qwen3VLGPTQConfig` extends `GPTQConfig`, so all generic fields (`weight_bits`,
`weight_bits_overrides`, `perchannel`, `symmetric`, `mse`, `sensitivity`,
`percdamp`, `groupsize`, `actorder`, `static_groups`, `verbose`, `show_progress`)
work exactly as documented in [`../gptq/README.md`](../gptq/README.md). For
`weight_bits_overrides`, key matching is full name → stage-local name → full-name
suffix.

Four `mse` modes — `"mse"`, `"smse"`, `"mse_for_gptq"`, and
`"smse_for_gptq"` — are supported (see the [MSE section](../gptq/README.md#mse)
of the base README for details). As in the generic implementation, the
`*_for_gptq` modes use an accelerated approximate GPTQ (FPI_GPTQ) to tune the
quantizer grid and currently require `groupsize == -1`.

Qwen3-VL specific fields:

| Field | Default | Description |
|---|---|---|
| `quantize_vision` | `True` | Master switch for the vision tower. |
| `quantize_vision_patch_embed` | `True` | Quantize the patch embedding projection (`Conv3d`). |
| `quantize_vision_blocks` | `True` | Quantize the vision transformer blocks. |
| `quantize_vision_merger` | `True` | Quantize the final patch merger. |
| `quantize_vision_deepstack_mergers` | `True` | Quantize the auxiliary deepstack mergers. |
| `quantize_text` | `True` | Master switch for the text side. |
| `quantize_text_layers` | `True` | Quantize the text decoder layers. |
| `quantize_lm_head` | `False` | Quantize the output head (see the tied-embedding caveat in the base README). |
| `move_cache_to_cpu` | `False` | Store cached calibration inputs on CPU to reduce GPU memory pressure. |
| `cache_dtype` | `None` | Optional cast for floating-point inputs when `move_cache_to_cpu=True` (e.g. `torch.float16`). |
| `percdamp_mode` | `"static"` | `"static"` preserves the configured `percdamp`; `"auto"` derives a per-layer starting damping from stage type, calibration volume, effective observations, and Hessian diagonal spread. |
| `auto_percdamp_min` | `0.002` | Lower bound for auto-selected per-layer damping. |
| `auto_percdamp_max` | `0.08` | Upper bound for the auto-selected starting damping. |
| `auto_percdamp_retry_max` | `0.5` | Retry ceiling for per-layer damping escalation when Cholesky factorization fails or looks unstable. Independent of `auto_percdamp_max`, so layers already clamped to `auto_percdamp_max` can still be rescued by retries. |
| `auto_percdamp_ref_batches` | `0` | Reference calibration batch count used by the auto policy. `0` means "auto": use the actual total number of calibration batches replayed in this run, so the batch factor only raises damping for stages with reduced coverage (e.g. vision stages replaying fewer batches). |
| `auto_percdamp_ref_observations` | `0` | Reference effective token/patch observation count used by the auto policy. `0` means "auto": the GPTQ recipe stage derives it as `sum(datasets n_samples) * calibration.seq_len`; without a calibration spec the quantizer falls back to `128 * 2048` (262144). |
| `visual_attr` … `lm_head_attr` | HF defaults | Dotted attribute paths used to locate the model components (`model.visual`, `model.visual.blocks`, `model.visual.patch_embed.proj`, `model.visual.merger`, `model.visual.deepstack_merger_list`, `model.language_model`, `model.language_model.layers`, `lm_head`). Override these if the model structure differs. |

`validate()` enforces stage-switch consistency: sub-stage switches require their
master switch (e.g. `quantize_vision_blocks=True` requires `quantize_vision=True`),
and at least one stage must be enabled.

Auto damping is opt-in. It keeps `percdamp` as the base value and applies mild,
clamped multipliers for Qwen3-VL stages: vision patch embedding and merger stages
receive more regularization than text layers. During factorization, auto mode may
retry a numerically unstable layer with higher damping up to
`auto_percdamp_retry_max`; it does not silently fall back to a pseudo-inverse.

### GPTQv2 and FP input caching

`Qwen3VLGPTQConfig(gptq_v2=True)` enables input-error compensation in this
stage-wise Qwen3-VL quantizer. During conversion it pairs inputs from the model
being quantized with native inputs from the model state at entry to GPTQ. In a
recipe, these settings belong to the Qwen3-VL GPTQ stage with `variant: default`.
The [Universal GPTQ path](../gptq/README.md#universal-gptq) has its own factory and
native-input controls.

| Field | Default | Meaning |
|---|---|---|
| `gptq_v2` | `False` | Collect or load native FP inputs for the GPTQv2 correction. |
| `gptq_v2_alpha` | `0.25` | Strength of that correction; zero disables the correction. |
| `normalize_H` | `True` | Use running normalized statistics; `False` accumulates sums. |
| `hessian_dtype` | `torch.float32` | Storage/accumulation dtype for the Hessian and cross-term, and Hessian factorization dtype. |
| `inp_dtype` | `torch.float32` | Dtype of input Gram and GPTQv2 cross-term products. |
| `fp_inputs_cache_path` | `None` | Optional **directory** for native-input stage shards and `manifest.json`. Used with `gptq_v2=True`. |
| `calibration_dataset_spec` | `None` | Optional provenance string checked when reusing the FP input cache. Recipes populate it from calibration/runtime settings. |

Both precision fields accept only `torch.float32` or `torch.float64`; they do not
change the model's weight dtype. See the
[shared core description](../gptq/README.md#choosing-the-gptq-core-and-precision)
for the numerical roles of these settings.

For example, replace the configuration construction in the workflow below with:

```python
import torch

from tico.quantization.config.qwen3_vl_gptq import Qwen3VLGPTQConfig

config = Qwen3VLGPTQConfig(
    weight_bits=4,
    gptq_v2=True,
    fp_inputs_cache_path="./out/qwen3_vl/fp_inputs_cache",
    move_cache_to_cpu=True,
    hessian_dtype=torch.float64,
    inp_dtype=torch.float32,
)
config.validate()
```

The cache lifecycle is:

- **No disk path:** conversion collects native inputs from an additional copy of
  the model. No persistent FP input cache is written.
- **Directory without a manifest:** conversion collects native inputs, deduplicates
  shared inputs such as q/k/v, and writes stage shards as they become available.
  It publishes the manifest atomically only after the enabled stages succeed.
  A failed collection may leave shards, but does not publish a completed cache.
- **Directory with a valid manifest:** conversion loads stage shards on demand
  and avoids the additional model copy used for native-input collection. The
  ordinary `prepare()` and calibration-input recording steps are still required;
  use the same calibration batches and order.
- **Existing invalid or incompatible cache:** an unreadable/incomplete manifest,
  a fingerprint mismatch, or a missing/invalid requested shard raises an error.
  Select a fresh directory or remove the stale cache explicitly before rerunning.
  A single-file path is rejected.

Use a dedicated directory: fresh collection removes leftover files in its
`shards/` subdirectory, and publication removes unreferenced shards.

The fingerprint includes the model identifier, a sampled weight-state signature
captured **before this GPTQ run changes weights**, calibration provenance, and
`cache_dtype`. Thus upstream transformations such as SpinQuant affect the model
state used for reuse checks. Quantization settings such as `weight_bits` and
`percdamp` are intentionally excluded, allowing sweeps over those settings with
the same native inputs.

These checks have limits: the weight signature samples parameter values, and the
provenance is metadata rather than a hash of every calibration tensor. Python
callers leaving `calibration_dataset_spec=None` do not get that provenance check;
fingerprint fields missing on either side are skipped. Legacy manifests without
a fingerprint load with a warning. Regenerate those caches to enable the current
checks. See the [implementation](./quantizer.py) for the manifest and shard schema,
and the [recipe configuration guide](../../examples/configs/README.md#pipeline)
for YAML stage configuration.

### How to use Qwen3VLGPTQQuantizer

Supply `calibration_conversations` as an iterable of chat message lists accepted
by the processor. Include image or video inputs to exercise vision stages.

```python
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from tico.quantization import prepare, convert
from tico.quantization.config.qwen3_vl_gptq import Qwen3VLGPTQConfig

model_id = "Qwen/Qwen3-VL-2B-Instruct"
processor = AutoProcessor.from_pretrained(model_id)
model = Qwen3VLForConditionalGeneration.from_pretrained(model_id)
model.eval()

# 1. Prepare: model.forward now only records inputs.
config = Qwen3VLGPTQConfig(
    weight_bits=4,
    move_cache_to_cpu=True,  # recommended for large calibration sets
)
prepare(model, config, inplace=True)

# 2. Calibration: mix of vision-language and text-only batches.
#    Vision batches (with pixel_values) calibrate the vision tower;
#    all batches calibrate the text decoder.
for messages in calibration_conversations:
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    model(**inputs)

# 3. Convert: stagewise GPTQ over vision and text.
convert(model, inplace=True)

print(model.quantizers.keys())
```

To quantize only the text decoder of the multimodal model above, disable the
vision stages. Conversion still requires the vision modules to be present.

```python
# Text decoder only
config = Qwen3VLGPTQConfig(
    quantize_vision=False,
    quantize_vision_patch_embed=False,
    quantize_vision_blocks=False,
    quantize_vision_merger=False,
    quantize_vision_deepstack_mergers=False,
)
```

Mixed precision, e.g. keeping the patch embed at higher precision:

```python
config = Qwen3VLGPTQConfig(
    weight_bits=4,
    weight_bits_overrides={
        "patch_embed.proj": 8,  # suffix match
    },
)
```

### Memory notes

- Each call to the prepared model caches **raw model inputs**. Vision batches
  enter both the global and vision caches. Use `move_cache_to_cpu=True` to save
  GPU memory and optionally `cache_dtype=torch.float16` to reduce CPU storage.
  Cache size still grows with the number and size of batches.
- Raw-replay stages (`patch_embed`, `merger`, `deepstack_mergers`, `lm_head`) run
  a full model forward per cached batch, so their cost scales with calibration set
  size. Blocks/layers use cached stage-entry inputs and only re-run the stage
  itself.

### Differences from `gptq/` at a glance

| | `gptq/` | `qwen3_vl_gptq/` |
|---|---|---|
| Target | LLaMA-like text decoders | Qwen3-VL (vision + text) |
| Capture point | First decoder layer inputs | Raw model inputs (per stage replay) |
| Calibration forward | Runs up to layer 0, then stops | Never executes the model |
| Stages | Decoder layers (+ optional `lm_head`) | Patch embed, vision blocks, mergers, deepstack mergers, text layers, `lm_head` |
| Vision/text split | — | Separate vision cache; vision stages skip text-only batches |
| Deepstack handling | — | Replays `_deepstack_process` after each text layer |
| `use_orig_model_inference` | Supported | Not supported |
| Cache controls | Always CPU | `move_cache_to_cpu`, `cache_dtype` |
