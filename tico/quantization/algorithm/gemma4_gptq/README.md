## gemma4_gptq

A shared GPTQ implementation for dense Gemma4 E2B/E4B image-text models.
It applies the same core GPTQ algorithm as [`../gptq/`](../gptq/README.md) and
[`../qwen3_vl_gptq/`](../qwen3_vl_gptq/README.md), but restructures the
calibration and conversion flow around Gemma4's multimodal architecture.

### Why a separate implementation?

The generic `gptq/` quantizer assumes a single stack of decoder layers
(`model.model.layers`) and captures calibration inputs at the first decoder
layer. Gemma4 breaks those assumptions:

- **Two towers.** The model has a vision tower (patch embedder → vision
  encoder → pooler → multimodal embedder) and a text decoder, each needing its
  own layerwise pass.
- **Heterogeneous calibration batches.** Vision-language batches carry
  `pixel_values` plus image tokens; text-only batches don't. Vision stages must
  only see vision batches, while text layers consume all batches.
- **Per-Layer Embeddings (PLE).** Gemma4 uses PLE, which are handled internally
  by each text decoder layer. Unlike Qwen3-VL's deepstack, no special
  post-layer processing is needed during GPTQ re-forward.
- **Linear patch embedding.** Gemma4's vision patch embedder uses a `nn.Linear`
  (`input_proj`), not a `Conv3d` like Qwen3-VL.

### How it works

1. **`prepare(model, config)`** — replaces `model.forward` with a wrapper that
   caches the *raw* model inputs (args/kwargs) and returns `None` without
   running the model or its dispatch hooks. Batches containing `pixel_values`
   or `pixel_values_videos`, including mixed image/video requests, also enter
   the vision cache. This is intentionally pure input collection, not inference.
2. **Calibration** — you call `model(...)` on your calibration batches (both
   vision-language and text-only). Nothing is executed; inputs are only
   recorded.
3. **`convert(model)`** — restores the original forward, resolves the Gemma4
   components via the config's attribute paths, then quantizes stage by stage:

   1. `vision.patch_embed` — raw replay of vision batches, hooks collect stats.
   2. `vision.blocks` — replay vision batches and capture every first-block
      invocation, including all images and video frames in a mixed request.
      Continue through every vision branch, then stop before the resolved
      language model (`language_model_attr`), rather than stopping at the first
      vision invocation. Quantize and re-forward each block layerwise using
      those ordered compact inputs (as in classic GPTQ).
   3. `vision.pooler` — raw replay of vision batches.
   4. `vision.multimodal_embedder` — raw replay of vision batches.
   5. `text.layers` — first-layer entry inputs are captured from *all* batches,
      then each decoder layer is quantized and re-forwarded layerwise. No
      deepstack post-processing is needed (PLE is internal to each layer).
   6. `lm_head` (optional) — raw replay of all batches.

   If no vision batch was cached, vision stages are skipped with a warning.

Conversion temporarily disables the model's `use_cache` flags and restores their
original values on both success and failure. If conversion fails, the exception
propagates and recorded calibration inputs remain available. Weights already
quantized before the failure remain modified.

As with the generic implementation, GPTQ performs **fake quantization** (weights
stay float, snapped to the grid), and the per-module `Quantizer` objects are
attached as `model.quantizers` (keyed by fully qualified module name) for reuse
by a subsequent real quantization step (e.g. `wrapq` / PTQ).

### Dispatch hooks and offload

Vision stage-entry capture uses a prepended PyTorch forward pre-hook at the
caller boundary. It records inputs before existing module-local PyTorch and
Accelerate pre-transforms, while allowing the stage's normal forward and
post-transforms to run. Layerwise replay applies those transforms once again to the original
caller inputs, preserving invocation order, each compact sequence length and
its RoPE tensors. The captured count is the number of stage invocations, not raw
requests. It does not replace the target stage's forward slot. The
language-model stopper is also a prepended pre-hook, so vision collection sees
every image/video branch without executing the text decoder. Text-entry capture
intercepts the computation slot temporarily while preserving outer dispatch.

The compact installer preserves Accelerate's outer `forward` callable and
`_hf_hook` object. For a supported standard Accelerate wrapper it replaces only
`_old_forward`, which that wrapper dispatches dynamically. It validates the full
replacement set first, rejects unsupported custom wrapper shapes and is
idempotent. Unhooked modules use their ordinary computation slot; Accelerate
remains optional, with local CPU integration coverage using version 1.16.0.

Materialized models with supported dispatch hooks can use GPTQ. During the pure
input-cache phase only, the top-level caching forward intentionally executes no
computation or dispatch and returns `None`; conversion restores the exact saved
outer callable before replay. This temporary cache interception is distinct
from the compact installer's preservation of inference hooks.

GPTQ rejects active weight offloading before installation, cache interception or
weight mutation: this includes `AlignDevicesHook(offload=True)`, `CpuOffload`,
active hooks nested in `SequentialHook`, and meta parameters. `StopReplay` exits
can bypass Accelerate post-forward cleanup: the post-forward call is not protected
by `finally`. GPTQ also has no offload `weights_map` write-back algorithm to
preserve rewritten weights. Materialize weights and explicitly detach offload hooks before GPTQ.
These restrictions belong to GPTQ replay/weight updates: ordinary raw compact
eager inference retains supported CPU offload hooks and their normal lifecycle.

Native Accelerate-hooked whole-module pickling is unsupported; upstream local
hook closures can already fail serialization without compaction. Use
`state_dict` with reconstructed hooks, an unhooked whole-module checkpoint, or
explicit native hook detachment (for example `remove_hook_from_module`) before
whole-module serialization. The installer never strips hooks implicitly to make
a model pickleable.

### Configuration (`Gemma4GPTQConfig`)

`Gemma4GPTQConfig` extends `GPTQConfig`, so all generic fields (`weight_bits`,
`weight_bits_overrides`, `perchannel`, `symmetric`, `mse`, `sensitivity`,
`percdamp`, `groupsize`, `actorder`, `static_groups`, `verbose`,
`show_progress`) work exactly as documented in
[`../gptq/README.md`](../gptq/README.md). For `weight_bits_overrides`, key
matching is full name → stage-local name → full-name suffix.

The same config resolves the actual text layer stack for both variants: 35
layers for E2B and 42 for E4B. Projection shapes come from the HF modules,
including E2B double-wide shared MLPs and E4B ordinary shared MLPs.

Gemma4 specific fields:

| Field | Default | Description |
|---|---|---|
| `quantize_vision` | `True` | Quantize the vision tower. |
| `quantize_vision_patch_embed` | `True` | Quantize the patch embedder (`input_proj` Linear). |
| `quantize_vision_blocks` | `True` | Quantize the vision encoder blocks. |
| `quantize_vision_pooler` | `True` | Quantize the vision pooler (no-op if no Linear weights). |
| `quantize_multimodal_embedder` | `True` | Quantize the multimodal embedder (`embed_vision`). |
| `quantize_text` | `True` | Quantize the text side. |
| `quantize_text_layers` | `True` | Quantize the text decoder layers. |
| `quantize_lm_head` | `False` | Quantize the output head. |
| `move_cache_to_cpu` | `False` | Store cached calibration inputs on CPU to reduce GPU memory pressure. |
| `cache_dtype` | `None` | Optional cast for floating-point inputs when `move_cache_to_cpu=True` (e.g. `torch.float16`). |
| `vision_tower_attr` … `lm_head_attr` | HF defaults | Dotted attribute paths used to locate the model components. Override these if the model structure differs. |

`validate()` enforces stage-switch consistency: sub-stage switches require
their master switch (e.g. `quantize_vision_blocks=True` requires
`quantize_vision=True`), and at least one stage must be enabled.

Auto damping is opt-in and preserves the existing static behavior by default:

| Field | Default | Description |
|---|---|---|
| `percdamp_mode` | `"static"` | `"static"` uses `percdamp` unchanged. `"auto"` derives per-layer starting damping from stage type, calibration volume, effective observations, and Hessian diagonal spread. |
| `auto_percdamp_min` | `0.002` | Lower bound for auto-selected starting damping. |
| `auto_percdamp_max` | `0.08` | Upper bound for auto-selected starting damping. |
| `auto_percdamp_retry_max` | `0.5` | Retry ceiling when Cholesky factorization fails or looks unstable. Independent of `auto_percdamp_max`, so clamped layers can still be rescued. |
| `auto_percdamp_ref_batches` | `0` | Reference calibration batch count. `0` uses the actual total for this run, so the batch factor primarily corrects reduced vision-stage coverage. |
| `auto_percdamp_ref_observations` | `0` | Reference effective token/patch observations. `0` lets the recipe derive `sum(datasets n_samples) * calibration.seq_len`; programmatic fallback is `128 * 2048`. |

For example, enable auto damping in a recipe GPTQ stage with:

```yaml
- name: gptq
  enabled: true
  weight_bits: 4
  percdamp: 0.01
  percdamp_mode: auto
```

The Gemma4 policy gives additional regularization to patch embedding and the
multimodal embedder, accounts for different vision/text calibration coverage, and
uses the vision-batch ratio for text layers. Auto mode may retry numerically
unstable factorization with higher damping up to `auto_percdamp_retry_max`; it
does not silently fall back to a pseudo-inverse.

### How to use Gemma4GPTQQuantizer

Supply `calibration_conversations` as an iterable of chat message lists accepted
by the processor. Include image or video inputs to exercise vision stages.

```python
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText

from tico.quantization import prepare, convert
from tico.quantization.config.gemma4_gptq import Gemma4GPTQConfig

model_id = "google/gemma-4-E2B-it"  # or "google/gemma-4-E4B-it"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(model_id)
model.eval()

# 1. Prepare: model.forward now only records inputs.
config = Gemma4GPTQConfig(
    weight_bits=4,
    move_cache_to_cpu=True,  # recommended for large calibration sets
)
prepare(model, config, inplace=True)

# 2. Calibration: mix of vision-language and text-only batches.
#    Image/video batches calibrate the vision tower;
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

To quantize only the text decoder of the **multimodal model above**, disable
the vision stages and keep the default component paths. Conversion
[resolves the vision tower](./utils.py) before applying the stage switches.
A standalone `Gemma4ForCausalLM` lacks those components and is unsupported by
this quantizer.

```python
config = Gemma4GPTQConfig(
    quantize_vision=False,
    quantize_vision_patch_embed=False,
    quantize_vision_blocks=False,
    quantize_vision_pooler=False,
    quantize_multimodal_embedder=False,
)
```

Mixed precision, e.g. keeping the patch embed at higher precision:

```python
config = Gemma4GPTQConfig(
    weight_bits=4,
    weight_bits_overrides={
        "input_proj": 8,  # suffix match
    },
)
```

### Memory notes

- Each call to the prepared model caches **raw model inputs**. Vision batches
  enter both the global and vision caches. Use `move_cache_to_cpu=True` to save
  GPU memory and optionally `cache_dtype=torch.float16` to reduce CPU storage.
  Cache size still grows with the number and size of batches.
- The text-layer entry capture (hidden states, packed per-layer inputs, and
  attention masks for every batch) follows the same `move_cache_to_cpu` and
  `cache_dtype` settings; it is the largest cache for E4B-sized models.
- Raw-replay stages (`patch_embed`, `pooler`, `multimodal_embedder`, `lm_head`)
  run a full model forward per cached batch, so their cost scales with
  calibration set size. Blocks/layers use cached stage-entry inputs and only
  re-run the stage itself.

### Differences from `qwen3_vl_gptq/`

| | `qwen3_vl_gptq/` | `gemma4_gptq/` |
|---|---|---|
| Target | Qwen3-VL (vision + text) | Gemma4 E2B/E4B (vision + text) |
| Patch embedding | `Conv3d` (`patch_embed.proj`) | `Linear` (`patch_embedder.input_proj`) |
| Vision merger | `merger` + `deepstack_merger_list` | `pooler` + `embed_vision` (multimodal embedder) |
| Deepstack | Replays `_deepstack_process` after each text layer | Not present; PLE is internal to each layer |
| Stages | Patch embed, vision blocks, merger, deepstack mergers, text layers, `lm_head` | Patch embed, vision blocks, pooler, multimodal embedder, text layers, `lm_head` |
| Core GPTQ class | `qwen3_vl_gptq.gptq.GPTQ` (shared) | Re-exports same `GPTQ` class |
