# Wrapper Smoke Check

Wrapper smoke check is a lightweight developer workflow for validating
quantization wrappers, export paths, and numerical parity at module level. It
calibrates the prepared module by calling `case.forward(prepared, sample)`
for each selected calibration input under `torch.no_grad()`. The runner pauses
collection while building the evaluation input and computing the floating-point
reference, including decode cases that use the prepared wrapper as their
reference. Only the calibration samples selected by `--calibration-iters` or
the configuration contribute to activation and KV ranges. After conversion,
the runner compares floating-point and quantized outputs and can plot differences
or export the wrapped module to Circle.

Each case uses a deterministic synthetic module and representative inputs. This
supports local debugging and CI smoke checks; it does not replace full-model
evaluation, dataset-driven accuracy measurement, or latency benchmarks. See the
[CLI workflows](../../../examples/README.md) for model quantization and evaluation.

## CLI Usage

List available cases:

```bash
python -m tico.quantization.examples.inspector \
  --mode wrapper-smoke \
  --list-cases
```

Run one wrapper smoke check:

```bash
python -m tico.quantization.examples.inspector \
  --config tico/quantization/examples/configs/wrapper_smoke.yaml \
  --mode wrapper-smoke \
  --case llama_attention_prefill
```

Run with Circle export:

```bash
python -m tico.quantization.examples.inspector \
  --config tico/quantization/examples/configs/wrapper_smoke.yaml \
  --mode wrapper-smoke \
  --case qwen3_vl_vision_attention \
  --export circle \
  --output-dir ./out/wrapper_smoke
```

Run all registered cases:

```bash
python -m tico.quantization.examples.inspector \
  --config tico/quantization/examples/configs/wrapper_smoke.yaml \
  --mode wrapper-smoke \
  --case all
```

Fail immediately if parity thresholds are exceeded:

```bash
python -m tico.quantization.examples.inspector \
  --config tico/quantization/examples/configs/wrapper_smoke.yaml \
  --mode wrapper-smoke \
  --case llama_decoder_layer_prefill \
  --strict
```

Disable scatter-plot visualization:

```bash
python -m tico.quantization.examples.inspector \
  --config tico/quantization/examples/configs/wrapper_smoke.yaml \
  --mode wrapper-smoke \
  --case nn_linear \
  --no-plot
```

### Static decoder input contracts

Static Llama, Qwen3-VL text, and Gemma4 decoder cases assemble the export adapter
and its invocation together. Calibration, eager comparison, and export use explicit
host-owned additive causal masks and `(cos, sin)` RoPE tensors; cache-aware paths
also supply fixed-capacity past KV (or full shared KV for Gemma4 consumers). The
runner binds and validates these tensor shapes before Circle tracing, without an
extra model forward. These host inputs remain part of the exported graph ABI.

### Tiny top-level export boundaries

The runner keeps each case's production export preparation context active while
building its adapter/input pair, tracing and saving. The context restores the
source mode and temporary static profile even when export fails. Frozen source
observers are consumed without collecting new statistics during export.

`qwen3_vl_text_model` uses the production static text preparation context.
`qwen3_vl_model` and `qwen3_vl_for_conditional_generation` compose the production
fixed-grid vision, visual fusion, all text decoders, DeepStack fusion and final
normalization; the generation case also includes the LM head. Their two tensor
inputs are token IDs and pixels for one fixed image span. Mask and RoPE use the
production cache-free static profile, active for the entire capture.

`gemma4_for_causal_lm` and `gemma4_for_conditional_generation` export text-prefill
logits from external embeddings through every text decoder, final normalization,
LM head and logit softcapping. This matches their text-only numerical samples.
Token lookup and optional PLE lookup/projection prepare real host inputs before
capture; a multimodal vision tower is outside this text stage. The required
external-embedding and cache paths run during calibration before freezing.

`gemma4_assistant_core` exports the complete draft-one core with all ten supplied
shared-KV positions padded to full/sliding capacities of sixteen. Its host sparse
head remains outside that tensor-only core ABI. Capacity checks reject an input
that exceeds either profile; no shared-KV prefix is discarded.

### Llama 3.2-3B width and static-runtime Circle export

Llama cases default to `tiny`. The following profiles are available for every
registered Llama module case:

- `llama3_2_3b_dims` uses the original 3B MLP, hidden, and attention dimensions
  with smoke-sized inputs.
- `llama3_2_3b_static_runtime` uses the same dimensions with batch one and a
  fixed 2,048-token prefill/decode capacity.

Both profiles keep one synthetic layer and deterministic random weights.
`max_position_embeddings` follows the bounded smoke/export capacity instead
of the checkpoint's 131,072-token context limit. The dimensions profile uses
a 16-token capacity, while the static profile uses the configured runtime
value. Eager attention builds masks from the actual query and cached-key
lengths; static export inputs are prepared explicitly for the selected capacity.

Supported cases:

```text
llama_mlp
llama_attention_prefill
llama_attention_decode
llama_decoder_layer_prefill
llama_decoder_layer_decode
```

Run one fixed-shape Llama decoder layer:

```bash
python -m tico.quantization.examples.inspector \
  --config tico/quantization/examples/configs/wrapper_smoke.yaml \
  --mode wrapper-smoke \
  --case llama_decoder_layer_prefill \
  --export circle \
  --output-dir ./out/wrapper_smoke/llama3_2_3b_static_runtime \
  --calibration-iters 1 \
  --no-plot \
  --set debug.wrapper_smoke.llama.size_profile=llama3_2_3b_static_runtime
```

The decode profile uses hidden shape `(1, 1, 3072)`, an attention mask with
2,048 key slots, and K/V inputs with shape `(1, 8, 2047, 128)` by default.
Override the capacity with:

```bash
--set debug.wrapper_smoke.llama.static_runtime.max_seq=1024
```

### Qwen3-VL-4B width and static-runtime Circle export

Qwen3-VL cases also default to `tiny`:

- `qwen3_vl_4b_dims` uses the original 4B text and vision channel dimensions
  with smoke-sized inputs.
- `qwen3_vl_4b_static_runtime` uses those dimensions with the fixed TICO text
  and image runtime contract.

The bounded text cases keep one decoder layer. Bounded vision cases keep one
vision block while preserving the original patch, merger, attention, and MLP
widths. No checkpoint is downloaded.

Supported cases:

```text
qwen3_vl_text_attention_prefill
qwen3_vl_text_attention_decode
qwen3_vl_text_mlp
qwen3_vl_text_decoder_layer_prefill
qwen3_vl_text_decoder_layer_decode
qwen3_vl_vision_attention
qwen3_vl_vision_mlp
qwen3_vl_vision_block
qwen3_vl_vision_patch_embed
qwen3_vl_vision_patch_merger
qwen3_vl_vision_model
```

The default static contract is:

```text
Text prefill hidden           : (1, 2048, 2560)
Text decode hidden            : (1, 1, 2560)
Text decode K/V               : (1, 8, 2047, 128)
Vision grid_thw               : (1, 54, 72)
Vision patch tokens           : 3888
Merged visual tokens          : 972
Non-visual tokens             : 14
Logical valid sequence        : 986
Reserved visual capacity      : 1000
Physical visual arena start   : 1048
Visual segment start          : 4
```

Run one static Qwen text decoder layer:

```bash
python -m tico.quantization.examples.inspector \
  --config tico/quantization/examples/configs/wrapper_smoke.yaml \
  --mode wrapper-smoke \
  --case qwen3_vl_text_decoder_layer_prefill \
  --export circle \
  --output-dir ./out/wrapper_smoke/qwen3_vl_4b_static_runtime \
  --calibration-iters 1 \
  --no-plot \
  --set debug.wrapper_smoke.qwen3_vl.size_profile=qwen3_vl_4b_static_runtime
```

Run the one-layer vision model with the same fixed image grid:

```bash
python -m tico.quantization.examples.inspector \
  --config tico/quantization/examples/configs/wrapper_smoke.yaml \
  --mode wrapper-smoke \
  --case qwen3_vl_vision_model \
  --export circle \
  --output-dir ./out/wrapper_smoke/qwen3_vl_4b_static_runtime \
  --calibration-iters 1 \
  --no-plot \
  --set debug.wrapper_smoke.qwen3_vl.size_profile=qwen3_vl_4b_static_runtime
```

Static inputs can be overridden together:

```bash
--set debug.wrapper_smoke.qwen3_vl.static_runtime.max_seq=1024
--set debug.wrapper_smoke.qwen3_vl.static_runtime.grid_thw=[1,32,32]
--set debug.wrapper_smoke.qwen3_vl.static_runtime.visual_capacity=256
--set debug.wrapper_smoke.qwen3_vl.static_runtime.non_visual_tokens=14
--set debug.wrapper_smoke.qwen3_vl.static_runtime.visual_start_idx=4
```

The grid height and width must be divisible by the spatial merge size. The
merged visual tokens must fit both `visual_capacity` and `max_seq`.

The following embedding/full-model cases reject both 4B profiles before model
allocation:

```text
qwen3_vl_text_model
qwen3_vl_model
qwen3_vl_for_conditional_generation
```

Use the regular Qwen3-VL quantize/export recipe when full text depth, vocabulary
embeddings, LM head, or end-to-end multimodal execution is required.

### Dense Gemma4 width and static-runtime Circle export

Gemma4 cases default to the CPU-friendly `tiny` profile. Production-width
profiles are available explicitly for bounded wrapper cases:

- `e2b_dims` uses the original E2B channel, projection, patch, and position-table
  dimensions while retaining smoke-sized input tensors.
- `e2b_static_runtime` uses the same E2B dimensions and replaces the smoke input
  shapes with the fixed runtime contract used by the static Gemma4 path.
- `e4b_dims` uses hidden size 2560, intermediate size 10240, 8 query heads,
  2 KV heads (4 query groups each), sliding/full head dimensions 256/512,
  and `use_double_wide_mlp=False`, with smoke-sized inputs.
- `e4b_static_runtime` uses the same E4B widths with the common fixed runtime
  geometry and 256-wide external PLE inputs. Select the shared vision alias
  `gemma4_66x36_264`; legacy `e2b_66x36_264` has identical geometry.

All width profiles retain a one- or two-layer case topology and deterministically
random weights. They do not download a Hugging Face checkpoint or construct the
full text, vocabulary, PLE-table, or multimodal model.

Supported `e2b_dims` and `e4b_dims` cases:

```text
gemma4_text_mlp
gemma4_text_attention_prefill
gemma4_text_attention_decode
gemma4_text_attention_sliding_prefill
gemma4_text_attention_sliding_decode
gemma4_text_attention_k_eq_v_prefill
gemma4_text_attention_shared_kv_prefill
gemma4_text_attention_shared_kv_decode
gemma4_text_decoder_layer_prefill
gemma4_text_decoder_layer_sliding_prefill
gemma4_text_decoder_layer_decode
gemma4_text_decoder_layer_shared_kv
gemma4_vision_attention
gemma4_vision_encoder_layer
gemma4_vision_encoder
gemma4_vision_patch_embedder
gemma4_vision_pooler
gemma4_vision_model
gemma4_multimodal_embedder
```

`e2b_static_runtime` and `e4b_static_runtime` support the same bounded cases except
`gemma4_text_attention_k_eq_v_prefill`, which is a synthetic alternative-attention
branch outside the dense E2B/E4B runtime configuration.

Attention smoke cases use separate prefill and decode adapters. Full and sliding decode cases consume a single query token plus a fixed-capacity past cache. Shared-KV decode consumes a full externally managed K/V tuple and does not return a layer-owned K/V delta.

The common static-runtime geometry is shown below; text hidden size is 1536
for E2B and 2560 for E4B:

```text
Text prefill                  : (1, 2048, hidden_size)
Text decode hidden            : (1, 1, hidden_size)
Text decode K/V capacity      : 2048 tokens
Sliding window                : 512 tokens
Per-layer input (PLE)         : (1, S, 256)
Processor vision patch slots  : 2520
Vision valid patches          : 2376 = 36 x 66
Static vision graph patches   : 2376
Static vision padding patches : 0
Static pooler output slots    : 264
Valid visual tokens           : 264 = 12 x 22
Vision hidden size            : 768
```

The HF processor keeps `max_soft_tokens=280` and `pooling_kernel_size=3`:
2376 valid position IDs are followed by 144 `(-1, -1)` padding slots. Static
runtime cases validate that processor geometry and use compact patch tensors;
pooling emits only the 264 valid tokens. Generic tiny/dimensions smoke cases
continue to exercise the HF-compatible padded contract. See the
[compact vision artifact contract](../../export/gemma4_artifacts.md#compact-static-vision-inputs).

Run one original-width module with smoke-sized inputs:

```bash
python -m tico.quantization.examples.inspector \
  --config tico/quantization/examples/configs/wrapper_smoke.yaml \
  --mode wrapper-smoke \
  --case gemma4_text_decoder_layer_prefill \
  --export circle \
  --output-dir ./out/wrapper_smoke/gemma4_e2b_dims \
  --calibration-iters 1 \
  --no-plot \
  --set debug.wrapper_smoke.gemma4.size_profile=e2b_dims
```

Run the same case with the fixed E2B runtime shape:

```bash
python -m tico.quantization.examples.inspector \
  --config tico/quantization/examples/configs/wrapper_smoke.yaml \
  --mode wrapper-smoke \
  --case gemma4_text_decoder_layer_prefill \
  --export circle \
  --output-dir ./out/wrapper_smoke/gemma4_e2b_static_runtime \
  --calibration-iters 1 \
  --no-plot \
  --set debug.wrapper_smoke.gemma4.size_profile=e2b_static_runtime
```

The resulting filenames include the profile:

```text
gemma4_text_decoder_layer_prefill.e2b_dims.q.circle
gemma4_text_decoder_layer_prefill.e2b_static_runtime.q.circle
```

For the E4B variants, select `e4b_dims` or `e4b_static_runtime` in the same
commands, use an E4B output directory, and select the shared vision profile:

```bash
--set debug.wrapper_smoke.gemma4.size_profile=e4b_static_runtime
--set debug.wrapper_smoke.gemma4.static_runtime.profile=gemma4_66x36_264
```

E4B filenames include `.e4b_dims.` or `.e4b_static_runtime.`. Exact-width
execution is intentionally absent from the default test matrix; unit tests
validate these profiles through configuration metadata without allocating
production weights.

Static dimensions can be overridden for targeted debugging:

```bash
--set debug.wrapper_smoke.gemma4.static_runtime.max_seq=1024
--set debug.wrapper_smoke.gemma4.static_runtime.num_visual_tokens=264
--set debug.wrapper_smoke.gemma4.static_runtime.max_soft_tokens=280
```

`num_visual_tokens` must equal the pooled rectangular grid area, and
`max_soft_tokens` must use a Gemma4 processor-supported budget. The full default shapes intentionally create
large attention tensors, so use one calibration iteration and disable plotting
when the goal is Circle/compiler validation.

The following composite or vocabulary-sized cases reject all production-width profiles
before allocating a model:

```text
gemma4_text_scaled_word_embedding
gemma4_text_model
gemma4_model
gemma4_for_conditional_generation
gemma4_for_causal_lm
```

Use the regular Gemma4 quantize/export recipe when full layer depth, the full
vocabulary/PLE tables, pretrained weights, or end-to-end model evaluation is
required.

## Output Example

```text
┌───────────── Wrapper Smoke Summary ─────────────
│ Case             : llama_attention_prefill
│ Status           : PASS
│ Mean |diff|      : 0.042131
│ Max  |diff|      : 0.319825
│ PEIR             : 0.812314
│ Shape match      : True
│ Quant finite     : True
└─────────────────────────────────────────────────
Artifacts:
  - circle: ./out/wrapper_smoke/llama_attention_prefill.q.circle
```

When a check fails, the status line lists the failure kinds and each detail is
appended under `Messages:`:

```text
│ Status           : FAIL (ACCURACY, EXPORT)
...
Messages:
  - mean_abs_diff 0.152357 exceeds 0.100000
  - Circle export failed: ...
```

Failure kinds: `UNAVAILABLE` (case cannot run in this environment), `CONFIG`
(invalid case configuration), `SHAPE` (output shape mismatch), `NON-FINITE`
(NaN/Inf in an output), `ACCURACY` (parity threshold exceeded), `EXPORT`
(Circle export unsupported or failed).

Unavailable cases print the failure summary and write the requested JSON report
without constructing a model. With `--strict`, these diagnostics are emitted
before the failure is raised.

Visualization uses `plot_two_outputs()`, which supports Plotext 5 and 6. Use
`--no-plot` for checks that only need numerical summaries or Circle artifacts.

## Adding a New Case

Add a new file or registration entry under:

```text
tico/quantization/recipes/debug/wrapper_smoke/cases/
```

Define the case-specific inputs and behavior listed in [Architecture](#architecture),
then register the case in `registry.py`. Keep modules small and deterministic so
they run quickly on CPU whenever possible. Synthetic inputs should approximate
the real wrapper contract without large datasets or external preprocessing
pipelines. Reuse the shared runner for common quantization and export behavior.

After registration, replace `llama_attention_prefill` with the new case name:

```bash
python -m tico.quantization.examples.inspector --mode wrapper-smoke --case llama_attention_prefill
```

## Architecture

`examples/inspector.py` dispatches the selected registered case to the shared
runner. Case implementations use shared utilities and export helpers:

| Owner | Responsibilities |
|---|---|
| Case | Module construction, calibration and evaluation samples, export example inputs and behavior, parity thresholds, optional visualization behavior. |
| Registry | Available case names and case lookup. |
| Shared runner | Calibration and conversion, parity metrics (including PEIR and mean absolute error), plotting, Circle export, result formatting, and failure handling. |
