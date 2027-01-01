# Gemma4 export artifact contracts

This guide owns the common dense Gemma4 E2B/E4B PLE, vision, cache, and
external-embedding export contracts. Both variants use `family: gemma4`, the
same wrappers, and the same artifact names inside separate output directories.
Text widths, layer counts, PLE shapes, and attention geometry come from the
loaded config and attention modules.

| Text geometry | E2B | E4B |
|---|---|---|
| Model | `google/gemma-4-E2B-it` | `google/gemma-4-E4B-it` |
| Hidden / intermediate size | 1536 / 6144 | 2560 / 10240 |
| Decoder layers | 35 | 42 |
| Layer pattern | 4 sliding + 1 full, repeated 7 times | 5 sliding + 1 full, repeated 7 times |
| Query / KV heads | 8 / 1 | 8 / 2 |
| Sliding / full head dimension | 256 / 512 | 256 / 512 |
| Shared-KV layers / first shared layer | 20 / 15 | 18 / 24 |
| Sliding / full KV producer | 13 / 14 | 22 / 23 |
| Double-wide shared MLP | enabled | disabled |
| PLE shape per token | `[35, 256]` | `[42, 256]` |
| Packed PLE width | 8960 | 10752 |
| Vocabulary / PLE vocabulary | 262144 / 262144 | 262144 / 262144 |
| Sliding window | 512 | 512 |

The shared static vision profile `gemma4_66x36_264` has identical geometry,
position IDs, and position-ID hash to the retained `e2b_66x36_264` name. The
legacy default and manifest name remain unchanged. Vision outputs project to
the text hidden width: `[264, 1536]` for E2B and `[264, 2560]` for E4B.

The concrete file tables and runtime flow below use **E2B example values**:
1536, 35, and `[35, 256]` are not universal contracts. E4B emits decoder
indices `0..41`, hidden states `[B, S, 2560]`, PLE `[B, S, 42, 256]`, and
cache tensors `[B, 2, cache_length, head_dim]`; `head_dim` is 256 for sliding
and 512 for full attention. Each shared consumer takes storage KV from the
producer of its own layer type.

The existing E2B quantize and export presets provide the examples below:

```bash
python -m tico.quantization.examples.quantize \
  --config tico/quantization/examples/configs/gemma4_quantize.yaml \
  --model google/gemma-4-e2b-it

python -m tico.quantization.examples.export \
  --config tico/quantization/examples/configs/gemma4_export.yaml \
  --checkpoint ./out/gemma4_quantized/quantized_model.pt \
  --model google/gemma-4-e2b-it
```

The quantize preset enables GPTQ followed by PTQ with UINT4 linear weights,
INT16 activations and UINT8 embeddings, using native calibration preprocessing.
The export preset selects `max_seq_len=2048`, deployment profile
`e2b_66x36_264`, and `export.vision.granularity: layer`. The shapes below use
that E2B deployment configuration. File sizes depend on the checkpoint, quantization
policy, and serialization; inspect the generated artifacts for actual sizes.
The artifact tag `q` marks quantized graphs; a floating-point export uses
`f32` instead.

The E4B presets are `gemma4_e4b_quantize.yaml` and `gemma4_e4b_export.yaml`.
They select `google/gemma-4-E4B-it`, the common vision profile, and
`./out/gemma4_e4b_quantized` (with Circle files in its `circle_layers/`
subdirectory), keeping E2B artifacts separate. Eager quality evaluation uses
`gemma4_e4b_eval_suite.yaml`; static debug execution uses
`static_gemma4_e4b_runtime.yaml` through `inspector --mode static-gemma4-runtime`.

## Top level: `out/gemma4_quantized/` (E2B example)

| File | Description |
|---|---|
| `quantized_model.pt` | PTQ-wrapped model checkpoint after GPTQ and PTQ: float32 weights plus frozen observer qparams. Input of `export --checkpoint`. |
| `effective_quantize_config.yaml` | Resolved configuration of the quantize run (`gemma4_quantize.yaml` plus CLI overrides). |
| `circle_layers/` | Export output directory, described below. |

## `circle_layers/`: text pipeline (E2B example)

| File | Description |
|---|---|
| `token_embedding.q.circle` | Token embedding (scaled by sqrt(hidden)). Input `input_ids` `[1, S]` with dynamic `1 <= S <= 2048`, output `[1, S, 1536]`. Shared by prefill and decode, CPU. |
| `ple_embedding.q.pt` | Host-side PLE token lookup. UINT8 table `(262144, 8960)` with per-row scale/zero-point, `embed_scale`, and the four frozen observers replayed by the stage. The recipe's `auto` policy selects `.pt` because the estimated table size exceeds its 2 GiB threshold. Load with `Gemma4PLEEmbeddingHostTable.from_artifact`; output `[1, S, 35, 256]`. Shared by prefill and decode. |
| `ple_projection_prefill.q.circle` | PLE projection, norm, and combine stage for the NPU. Inputs `inputs_embeds` `[1, 2048, 1536]` and `per_layer_token_inputs` `[1, 2048, 35, 256]`, output `per_layer_inputs` `[1, 2048, 35, 256]`. |
| `ple_projection_decode.q.circle` | Same graph traced with `S = 1`. |
| `ple_pipeline.json` | PLE manifest: chosen `ple_embedding` format (`pt`) and size estimate, projection input/output shapes, and the qparams of the three boundary observers (`per_layer_token_inputs`, `per_layer_projection`, `per_layer_inputs`). |
| `multimodal_fusion_prefill.q.circle` | Fixed-slot fusion that writes the 264 visual embeddings into the text sequence starting at `visual_start_idx`. No weights. |
| `decoder_layer_prefill_0..34.q.circle` | The 35 text decoder layers at `S = 2048`. Inputs: hidden states, attention mask, RoPE, `per_layer_input` `[1, 2048, 256]` (plus shared K/V for shared-KV consumers); outputs hidden states (plus K/V). |
| `decoder_layer_decode_0..34.q.circle` | Single-token decode graphs with layer-specific past K/V: 511 sliding slots or 2047 full-attention slots at S=2048, W=512. |
| `text_pipeline.json` | Versioned decoder/LM-head manifest: static dimensions, producer indices, suffix boundary, and the single-token finalize capability/aliases. The loader validates shapes, dtypes and boundary grids from the referenced Circle files. |
| `lm_head.q.circle` | Final RMSNorm plus LM head. Input `[1, 1, 1536]`, output logits `[1, 1, 262144]`. Final logit softcapping is applied on the host. |

## Per-Layer Embedding (PLE) contract

When the text config sets `hidden_size_per_layer_input > 0`, the Gemma4
`circle_per_layer` export adds three PLE stages alongside the existing
`token_embedding`, `multimodal_fusion_*`, decoder-layer, and `lm_head` graphs:

```text
ple_embedding.<tag>.circle            # shared CPU lookup, dynamic 1 <= S <= max_seq_len
ple_embedding.<tag>.pt                # ...or the host table selected by the recipe's auto policy
ple_projection_prefill.<tag>.circle   # NPU projection/combine, S = max_seq_len
ple_projection_decode.<tag>.circle    # NPU projection/combine, S = 1
ple_pipeline.json                     # chosen format, shapes, and observer boundaries
```

- `ple_embedding` takes `input_ids` `[1, S]` (int64) and returns
  `per_layer_token_inputs` `[1, S, num_hidden_layers, hidden_size_per_layer_input]`.
  It follows the same dynamic-sequence contract as `token_embedding`
  (`make_token_embedding_dynamic_shapes`) and is the only artifact that
  contains the large `embed_tokens_per_layer` table. Prefill runs it with
  `S = max_seq_len`, decode with `S = 1`.
- `export.ple_embedding_format` selects the lookup artifact: `auto` (default)
  retains the recipe's 2 GiB estimated-size threshold and writes
  `ple_embedding.<tag>.pt` at or above that threshold; `circle` and `pt`
  force one format. The E2B table (262144 x 35 x 256 elements) is 9.4 GB in
  float32 and 2.35 GB at 8-bit weights. The E4B table has
  262144 x 42 x 256 elements: its UINT8 payload is 2.625 GiB before qparams,
  frozen observers, and ancillary metadata. `auto` selects the host `.pt`
  artifact for both variants and for both `f32` and `q` tags. This format
  policy is separate from the serializer's
  appended-payload support: explicitly selecting `circle` can write larger
  tables through the shared serializer. See
  [recipe format policies](../../../../docs/large_circle_export.md#recipe-format-policies).
- The `.pt` artifact stores the complete stage contract: the float table (or
  the integer table with its per-row weight qparams), `embed_scale`, the packed
  geometry, and the frozen `embedding`, `embed_scale`, `act_out`, and
  `per_layer_token_inputs` observers. `Gemma4PLEEmbeddingHostTable.from_artifact`
  replays the stage on the host bit-exactly against the export adapter. The
  current host loader materializes the complete artifact in memory; this is
  not streaming or out-of-core execution. E4B reuses this external host-table
  contract rather than placing its entire PLE table in a single inline
  Circle FlatBuffer.
- `ple_projection_*` take `inputs_embeds` `[1, S, hidden_size]` (the
  `mm_fusion` output for prefill, the token embedding for decode) and
  `per_layer_token_inputs`, and return packed `per_layer_inputs`
  `[1, S, num_hidden_layers, hidden_size_per_layer_input]`. The runtime feeds
  decoder layer `i` the slice `per_layer_inputs[:, :, i, :]`.
- Observer ownership: `ple_embedding` output and `ple_projection_*` input use
  the text-model `per_layer_token_inputs` observer, the normalized projection
  uses `per_layer_projection`, and the packed output plus every decoder-layer
  `per_layer_input` boundary use `per_layer_inputs`.

With `export.prefill_decode: false` the exporter writes only the unsuffixed
prefill-shaped `ple_projection.<tag>.circle`. Models without PLE emit no PLE
artifacts.

Inside `ple_projection_*`, `per_layer_model_projection_scale` and
`per_layer_input_scale` observe the two multiplication constants, and
`per_layer_sum` observes the projection-plus-token sum before the final scale.
These internal observers follow the configured activation policy; the existing
`per_layer_inputs` observer still owns the final output/decoder boundary. Both
prefill and decode reuse the same frozen observers and scale buffers.

Checkpoints created before these internal PLE observers were added must be
prepared and PTQ-calibrated again before quantization and export. Re-exporting an
older `quantized_model.pt` alone cannot supply the missing sum statistics and is
rejected with a recalibration message. Adding the intermediate fake-quant boundary
can change quantized outputs, so rerun accuracy validation after recalibration.

## External-embedding text logits

`Gemma4TextLogitsPrefillExportAdapter` composes the existing static prefill
adapters for every text decoder layer, the final norm, LM head and the original
top-level logit softcapping. It accepts host-prepared `inputs_embeds`, optional
projected `per_layer_inputs`, and mask/RoPE dictionaries, and returns all token
logits. Token lookup, vision/fusion and PLE lookup/projection remain separate
host or staged operations. Shared-KV models use the existing per-layer staged
export rather than this composite adapter.

The composite mask dictionary is keyed by attention `layer_type`, so every layer
of one type must use the same actual prefill mask ABI: additive explicit
attention, or SDPA with no mask/a bool or UINT8 keep vector. Construction rejects
incompatible layouts within one type with the affected type and layer indices.
Different types may use different ABIs (for example SDPA full attention and
unrolled sliding attention). Per-layer export stages have independent mask inputs
and are not subject to this composite-dictionary restriction.

The adapter requires the actual external-embedding and cache paths to have been
calibrated before conversion. Its live capability/mode guards preserve frozen
source state; constructing or exporting it does not collect statistics. The two
Gemma4 top-level wrapper smoke cases use this text-logits scope, including the
conditional model's text-only route. They do not claim to export its vision
pipeline in the same artifact.

## KV cache boundaries

Gemma4 text attention has two independent KV quantization domains:

| Domain | Tensor and qparam owner |
|---|---|
| Storage S: `new_k`, `new_v` | Current projected KV written to persistent storage. The producer owns the cache input/output dtype, scale, zero-point, and granularity. |
| Compute C: `present_key`, `present_value` | KV used by this attention layer. Both Concat operands and its output use this grid. |

Current raw KV branches before storage quantization: one branch applies `new_*`
to produce the persistent storage delta, and another applies `present_*`
directly for attention. Current attention KV therefore avoids rounding through
the storage grid. Existing cache inputs are explicitly converted from S to C;
there is no intermediate read grid. `past_key` and `past_value` observer
overrides are rejected with migration guidance. Configure `new_*` for storage
and `present_*` for computation, then reprepare and recalibrate.

The static host copies/slices prefill and decode deltas without requantizing
them. Prefill KV outputs, decode cache inputs and deltas, and shared consumer
inputs therefore use the producer's frozen `new_*` qparams. Supported Circle
cache conversions use per-tensor UINT8/INT16 affine policies, or a consistently
unquantized cache path. An explicitly declared external float source can also
feed an affine compute boundary. MX, per-channel cache grids, and unsupported
affine-to-identity paths are rejected rather than serialized with mismatched
Concat qparams. Disabling fake quantization on an affine cache boundary is also
rejected; use an explicit supported identity policy for a float path.

The full prepared text model binds each shared consumer to the corresponding
KV-owning layer of the same layer type, keeping full and sliding sources
separate. For standalone shared attention or decoder use, call
`bind_cache_source(producer_attention)` before calibration. Export also accepts
`as_export_module(cache_source=producer_attention)` to supply or check the
binding, but first binding a calibrated consumer is rejected: reprepare and
bind before calibration. The source is a reference, not an owned child module,
so consumer calibration does not reset or recalibrate producer observers or
traverse its weights. The consumer converts S directly to its own C grid and
never mutates producer storage.

Gemma4 Assistant receives KV from the FP target used by its existing assisted
generation adapter. Its backbone declares this external float storage contract
with `bind_external_float_cache()` and IdentityObserver storage boundaries;
it does not invent a quantized producer. In PyTorch, external FP KV is
fake-quantized directly to the assistant's `present_*` compute grid. Circle
export uses the normal quantization folding rules, which can fold this
conversion into integer KV inputs carrying the compute qparams. The PyTorch
float storage declaration does not force a float Circle input ABI; callers
must use the serialized input dtypes and qparams.

`cache_output_mode="delta"` returns current storage KV. `"present"`/`"full"`
returns the updated HF cache object or the full **storage** tuple. The shared-KV
dictionary likewise carries storage tensors. Compute-grid tensors are never
written back into an HF cache, and `use_cache=False` never updates it.

The HF runtime path supports non-offloaded `DynamicCache` and `StaticCache`
full/sliding layers using their cache-layer APIs. Reads exclude unoccupied
allocation slots. Offloaded, quantized, and other cache layer implementations
are rejected explicitly.

Prefill-only calibration (`calibration.decode_steps: 0`) establishes both S and
C for ordinary prefill and decode export, including shared consumers observing
their producer's KV during prefill. Optional cached decode calibration remains
available for broader activation-statistics coverage. The quantize preset keeps
`decode_steps: 8`; an active PTQ stage's `decode_calibration_steps` still takes
precedence. Missing storage or compute qparams require calibration; no scales
are synthesized or copied between unrelated observers.

The common WrapQ frozen-state schema persists every observer's exact grid,
policy, provenance, lock and bypass state, together with wrapper mode and
capability readiness. Gemma cache metadata version 3 adds source bindings and
grid fingerprints; it does not duplicate observer grids. Recreate the same
prepared model/configuration before loading a state dict so shared source
bindings are rebuilt. A successful `restored.load_state_dict(...)` restores
quantized mode directly; no recalculation or second freeze is needed. Recipe
whole-module loads validate the same frozen contract before inference/export.

Gemma4 conditional generation records an independent `lm_head` in its state
dict so loading separates it from the input embedding before copying weights.
For older state dicts without this flag, the prepared model must already match
the saved weight sharing.

Legacy cache-only version 2 state cannot restore non-cache grids exactly and
is rejected even with `strict=False`, as are old three-domain state dicts and
serialized module checkpoints. Reprepare the original floating-point
model, remove obsolete `past_*` overrides, rerun PTQ calibration and conversion,
and save a new checkpoint before export. Existing past qparams are never silently
discarded or remapped. No automatic checkpoint migration is provided.

## RoPE split/concat domains

With the `npu_export` profile (`rope="pre_negated_sin"`), the half split,
reorder, and concatenation between `q_norm`/`k_norm` and the sine
multiplication preserve the normalized values. Each branch inherits the frozen
norm output grid when the norm output and the branch's `q_x1/q_x2/q_cat`
(`k_x1/k_x2/k_cat`) sites are all per-tensor affine and none of those sites
has an explicit override:

- Calibration collects nothing at the inherited sites; the norm output
  observer is collected once per forward at its original location.
- Quantized execution re-declares the frozen norm grid on the halves and the
  reordered concat. No grid is derived, copied, or modified, and the ordinary
  exporter folds the redundant markers, so the serialized norm output, halves,
  and RoPE concat carry one identical domain with no Quantize between them.
- Q and K are decided independently. Shared-KV consumers inherit only the Q
  branch; the K branch belongs to the producer. Domains are never shared
  between Q and K or across layers.
- cos/sin inputs, `q_cos/q_sin/q_rot` (`k_*`), attention logits, softmax,
  outputs, weights, and the S/C cache grids are unchanged.

`rope="hf"`, per-channel or MX norm outputs or sites, float (`no_quant`) norm
outputs, and explicitly overridden sites keep their independent observers.
Disabling fake quantization on an inheriting norm output is rejected at freeze
time instead of silently floating the branch. The decision is fixed at wrapper
construction and persisted in the attention extra state (`gemma_rope`); a
state dict or whole-module checkpoint produced under the other policy is
rejected with `strict=False` as well. Checkpoints calibrated before this
policy existed load only into wrappers that still resolve to independent
grids (for example `rope="hf"` or explicit site overrides); otherwise
reprepare and recalibrate. No automatic conversion between the two policies
is provided.

## `circle_layers/`: vision pipeline

Configure the layout under `export.vision`:

```yaml
export:
  artifacts:
    - circle_per_layer
  vision:
    granularity: encoder    # monolithic | encoder | encoder_with_post | layer | both
    spatial_pooling: true   # default; uses the selected fixed patch geometry
```

With `spatial_pooling: true`, the 36×66 row-major patch grid is grouped into
264 windows of nine patches and exported with a 1×9 AveragePool at stride one.
The compact pooler produces exactly 264 output slots and retains its frozen
activation boundaries and final scaling. The default is `true`; set `false` to
keep the pooling MatMul. Other quantization policies that require the pooling
matrix continue to use MatMul. The option applies to all five granularities,
including the separate pooler graph in `encoder` mode and the combined graph in `encoder_with_post`.
Integer rounding can differ between target kernels.

| Granularity | Vision graphs |
|---|---|
| `monolithic` | One graph containing patch embedding, all encoder layers, pooling, and post projection. |
| `encoder` | Four graphs: patch embedder, the complete encoder stack, pooler, and post projection. |
| `encoder_with_post` | Two graphs: a separate patch embedder, then the complete encoder stack + pooler + entire post projection in one graph. |
| `layer` | Patch embedder, one graph per encoder layer, pooler, and post projection. |
| `both` | The `monolithic` and `layer` forms together. It does not add the `encoder` graph. |

The Python API default and the E2B/E4B export YAML presets use
`layer`. Select `encoder` through the existing generic override:

```bash
python -m tico.quantization.examples.export \
  --config tico/quantization/examples/configs/gemma4_export.yaml \
  --checkpoint ./out/gemma4_quantized/quantized_model.pt \
  --set export.vision.granularity=encoder \
  --output-dir ./out/gemma4_quantized/encoder_circle_layers
```

For a floating-point export, replace `--checkpoint ...` with `--source model`;
the vision files then use the `f32` tag. Use `gemma4_e4b_export.yaml` with the
E4B checkpoint for the same layout on E4B. Encoder layer count and hidden width
come from the loaded model rather than the E2B example values below.

| File | Description |
|---|---|
| `vision_prefill.q.circle` | Monolithic vision tower plus `embed_vision` projection. Input `pixel_values` `[1, 2376, 768]`, output visual tokens `[264, 1536]`. |
| `vision_patch_embedder.q.circle` | Split stage 1: patch embedding plus the baked positional embedding, output `[1, 2376, 768]`. |
| `vision_encoder.q.circle` | `encoder` stage 2: all encoder layers in model order in one graph. Inputs are `hidden_states`, `position_embeddings_cos`, `position_embeddings_sin`; output `hidden_states` `[1, 2376, 768]`. |
| `vision_encoder_with_post.q.circle` | `encoder_with_post` stage 2: the complete encoder stack, pooler, and full post projection. Same three encoder inputs; final `visual_embeds` output `[264, 1536]`. |
| `vision_encoder_layer_00..15.q.circle` | Split stage 2: the 16 vision encoder layers. Each takes `hidden_states` and the two RoPE tensors stored in `vision_context.pt`. |
| `vision_pooler.q.circle` | Split stage 3: pools 2376 valid patches into 264 visual tokens. |
| `vision_post_projection.q.circle` | Split stage 4: reshapes the 264 pooled tokens, applies configured standardization and `embed_vision`, output `[264, 1536]`. |
| `vision_context.pt` | Raw external context for the encoder stack or each split encoder layer: RoPE `cos`/`sin` `(1, 2376, 64)` only; no additive mask. Stored once instead of embedded in encoder graphs. |
| `vision_pipeline.json` | Split pipeline manifest: granularity, stage order, layer metadata, tensor shapes/dtypes, boundary observer/qparam contracts, and the `vision_context.pt` reference. |
| `vision_profile.json` | Static image profile `e2b_66x36_264`: 1056x576 image, 36x66 patch grid, processor capacity 2520 (2376 valid plus 144 padding), graph sequence 2376, 264 visual tokens, and separate processor/graph position-ID hashes. |
| `effective_export_config.yaml` | Resolved configuration of the export run (`gemma4_export.yaml` plus `--checkpoint` and `--model`). |

`encoder` writes exactly the four vision Circle files `vision_patch_embedder`,
`vision_encoder`, `vision_pooler`, and `vision_post_projection`, plus the context
and manifest. It does not write `vision_prefill` or `vision_encoder_layer_*`.
`monolithic` skips the split Circle/context files and writes a schema-v3
pipeline manifest with one stage, no external context and empty shared inputs. Use a separate output directory when
changing granularity so artifacts from an earlier export do not remain beside
the new files.

Compact encoder stages use the same mask-free ABI for unrolled and SDPA
attention: every graph patch is valid. Unrolled attention omits mask generation,
broadcast, quantization and addition; SDPA continues to omit `key_valid`.
`vision_context.pt` and the manifest's shared inputs list only compact RoPE tensors. Likewise, with
`model_args.attention.prefill_layout: sdpa` the `decoder_layer_prefill_*`
graphs take no attention mask input, while `decoder_layer_decode_*` are
unchanged. Both options also apply to an existing quantized checkpoint at
export time (see the WrapQ README, "Gemma4 SDPA attention layout").

The four-stage execution order is:

```text
vision_patch_embedder(pixel_values)
  -> hidden_states
vision_encoder(hidden_states, position_embeddings_cos, position_embeddings_sin)
  -> hidden_states
vision_pooler(hidden_states)
  -> pooled_hidden_states
vision_post_projection(pooled_hidden_states)
  -> visual_embeds
```

Load the context with `torch.load("vision_context.pt", weights_only=True)`.
Eager adapters take its two raw RoPE tensors in the encoder input order shown
above. For a
static profile with `S` patches, vision hidden width `H`, and attention head
dimension `D`, encoder input/output hidden states have shape `[1, S, H]`
and each RoPE tensor `[1, S, D]`. Context dtypes follow the
prepared encoder compute dtype and are recorded in `shared_encoder_inputs`;
use the tensors for the matching `vision_profile.json`. For a serialized Circle,
bind context according to its actual input dtype/qparams: float inputs use the
raw tensors, while affine integer inputs require host quantization
(`clamp(round(value / scale) + zero_point)` to the input integer range), rather
than an integer cast. Quantize context once and reuse it for that profile.

The raw RoPE tensors in `vision_context.pt` are runtime
inputs of the encoder Circle. Quantized execution applies the encoder-owned
context observers once before running the complete stack. Each layer retains
its own quantization operations without extra boundaries between internal
layers. The patch stage ends in the encoder input domain; the encoder applies
its input observer, all layers, its output observer, and then the pooler input
observer. The pooler input therefore uses the same frozen domain as the encoder
output. The pooler/post-projection boundary likewise reuses the pooler output
observer. These boundary declarations are bypassed in `NO_QUANT` mode.

The `encoder` manifest has stage IDs `patch_embedder`, `encoder`, `pooler`, and
`post_projection`, and exactly three artifact boundaries connecting adjacent
IDs. `num_layers` describes the entire encoder stack; internal layer edges
are not artifact boundaries. The profile, artifact tag, and context reference
identify the corresponding tensor contract. `static_profile` embeds the profile
geometry and position-ID hash. `compute_dtype` records hidden-state compute
types; `shared_encoder_inputs` records raw context `dtype` and serialized
`abi_dtype`, and
`shared_encoder_input_observers` records their frozen grids. `quantized_export`
selects the quantized path; each observer also records `fake_quant_enabled`.
Eager/fake-quant tensor dtypes and
serialized quantized Circle boundary dtypes are separate: use the generated
Circle tensors and their frozen scale/zero-point metadata when passing encoded
values between stages, including context inputs. Matching frozen observers make
neighboring serialized boundaries directly chainable without recalibration.

The host removes patch padding before patch embedding. Pooling produces only
valid tokens, so post projection needs no dummy-token slice or gather. Pooling
order, normalization and scaling, observer boundaries, standardization, and the
final projection keep their existing semantics.

### Compact static vision inputs

Every TICO-prepared Gemma4 vision model uses compact, mask-free attention with
variable image geometry. Native HF preprocessing owns resize, RGB conversion,
resampling, normalization, patchification, coordinates and placeholders. The host
removes only processor padding before patch embedding, preserving valid values
and order. Prepared checkpoints have no alternative padded attention path.

Previously compact calibration also admitted padded eager attention through the
same checkpoint. Zero-only mask statistics could clip negative padding masks and
admit dummy patches; `mask_add` quantization could clip scores again. Universal
compaction removes that mismatch and the unused mask quantization sites.

`export.vision.profile` selects deployment geometry. It does not change model
preparation, calibration preprocessing, eager inference or benchmark inputs.
One checkpoint with compatible frozen grids can export several geometries.
Neither processor `max_soft_tokens` nor model `default_output_length` changes.

| `e2b_66x36_264` deployment property | Value |
|---|---|
| Image height × width | 576 × 1056 |
| Patch grid; patch size | 36 × 66; 16 |
| Padded processor capacity | 2520 patches |
| Compact graph sequence | 2376 patches |
| Valid visual output | 264 tokens |

`gemma4_66x36_264` is an alias with the same geometry. `e2b_57x42_266` uses a
42 × 57 grid and produces 266 visual tokens. These names describe deployment
geometry independently of E2B/E4B weights.

### Universal model execution and host validation

`QuantGemma4VisionModel.forward()` accepts padded processor outputs or already
compact inputs. It validates the whole image/frame batch before collecting
statistics, then runs each image independently through batch-size-one compact
vision. Rectangles/counts may differ within a batch; image/frame order, pooled
order and placeholder positions are preserved. Text prompts remain dynamic.

Coordinates must form a complete row-major rectangle rooted at `(0, 0)`, followed
optionally by only `(-1, -1)` padding. Duplicates, gaps, reordering and malformed
padding reject. Both grid dimensions must be divisible by the pooling kernel and fit
the position embedding range; patch-vector width must match patch size. Valid
black patches remain present: values never determine validity. Host prefix slices
remove padding before patch embedding, RoPE and attention. Existing spatial
pooling derives its count from the valid rectangle, preserving HF values/order.

The adapter installs compact vision on its raw HF model before GPTQ or FP
evaluation. GPTQ collection, reconstruction, replay and sensitivity see the same
compact features as PTQ. Text-only calibration and cached decode retain their
behavior. Persistent sensitivity caches require matching contract/preprocessing
provenance; absent/stale sidecars require recomputation. Existing in-memory GPTQ
caches clear at normal lifecycle boundaries. See the
[GPTQ dispatch/offload contract](../../algorithm/gemma4_gptq/README.md#dispatch-hooks-and-offload)
for hook-managed replay and serialization limits.

`static_execution()`, its ContextVar, `_vision_calibration_kind`,
`_static_vision_calibration_contract` and generic/compact mixing checks are
removed. Computation no longer depends on a scope or profile.
`validate_static_layout` retains separate opt-in text-fusion validation;
benchmarks need not use deployment `visual_start_idx`.

The debug runtime validates external coordinates on the CPU at the host boundary.
Mutation/storage validation receipts are removed. Static adapters use validated,
fixed coordinates; exported graphs contain no dynamic compaction or padding masks.

### Deployment and optional calibration preprocessing

Ordinary eager inference, checkpoints and benchmarks use native HF preprocessing,
regardless of export profile. Calibration is native by default. Explicit
calibration resizing remains optional and independent:

```yaml
calibration:
  image_height: 576
  image_width: 1056
export:
  vision:
    profile: e2b_66x36_264
```

Supply both dimensions as positive integers. Legacy explicit
`model_args.vision.image_height/image_width` still applies as a calibration
fallback; conflicting old/new pairs reject. Old `model_args.vision.profile` is a
configuration error with guidance to use `export.vision.profile`. Export geometry
never silently supplies calibration dimensions.

`fixed_gemma4_image_processor_size` implements #1191's explicit image policy:
follow HF RGB conversion, resize with its PIL resampling filter, temporarily
disable adaptive resize, and retain HF normalization, patchification and
placeholders. Restoration is exception-safe. Setting `image_processor.size`
alone does not constrain Gemma4's patch-budget resize. `Gemma4StaticProcessor`
uses this policy for explicit deployment/runtime inputs; ordinary evaluation
does not wrap its processor. Runtime verification may retain padded references
while graph inputs contain only valid patches.

### Vision artifact compatibility

`vision_profile.json` retains schema 2 and `input_layout: compact`;
`vision_pipeline.json` retains schema 3 and its mask-free contract. Split encoder
inputs remain `hidden_states`, `position_embeddings_cos`, `position_embeddings_sin`,
in order. `vision_context.pt` contains only the two RoPE tensors. All five
granularities preserve boundary shapes, dtypes and producer-owned qparams.

Profiles record graph geometry/hashes separately from padded processor capacity.
Export validates its grid without binding that grid to the checkpoint. Compatible
checkpoints can export several profiles into separate clean directories. Old
padded artifacts/masked compact pipelines require complete regeneration; matching
names do not establish compatibility. Checkpoint contract versioning is separate
from artifact ABI versioning: observer ownership does not increment manifests or
the Circle binary schema.

### Calibration and frozen checkpoints

The prepare, ordered calibration and convert lifecycle validates only active
compact observers. Text-only calibration remains supported but cannot supply
missing vision statistics or authorize quantized vision export.

Vision model, encoder and attention state dictionaries and whole-module
checkpoints declare `compact-mask-free-v2`, supporting variable geometry without
a stored deployment profile. Older Gemma4 checkpoints, including padded generic
checkpoints, #1191 and previous #1193 versions, are unsupported. Reprepare the
original FP model, recalibrate GPTQ/PTQ, and regenerate checkpoints/artifacts.
There is no automatic migration, qparam copying/synthesis or frozen-state reset.
Reproduce old checkpoints through their generating commit in a separate checkout.

Per-tensor affine activations, including shipped W4A16 policies, do not bind
patch length `S` or visual count `V` to calibration geometry. They support valid
rectangles/profiles within model limits. Per-channel feature/head axes retain
semantics across unrolled/SDPA layouts. Token/visual-axis grids retain their
calibrated extent; incompatible `S`/`V` raises with guidance to recalibrate using
geometry-independent policies. Stateless MX groups can vary with eager shape;
converter/runtime representation limits still govern MX export.

Export reuses the exact frozen grids, including pooling weights, and preflights
the specialized vision graph before creating or replacing artifacts. It never
recalibrates a pooling grid to accommodate a new profile. Cached adapters also
reject source mode changes before any observer can collect statistics.

### Mask-free attention and frozen grids

All prepared Gemma4 vision executes
`QK -> FQ(logits_raw) -> Scale -> FQ(logits) -> Softmax -> FQ(softmax) -> PV`.
`obs_logits` owns the softmax input grid. Encoder `obs_attention_mask`, attention
`obs_attn_mask` and `obs_mask_add` are removed for every model: no ownership,
calibration, readiness, freeze, forward or export requirements remain. Synthetic
zero-mask observations are removed. Explicit removed-site overrides reject;
configure `logits` for a softmax-input policy and recalibrate. Old mask-add
qparams are never copied.

Vision SDPA is mask-free and retains Q/K/V/output quantization, `logits_absmax`
calibration, export preparation and Circle semantics. Its range requires an
affine scalar logits grid; MX/per-channel logits cannot provide that attribute.
Text attention and its masks are outside this change.

### Evaluation and reproducible accuracy comparisons

VQAv2, LLaVA-Bench, MMMU, COCO and Video-MME keep native preprocessing and their
existing input-building policies. Multiple images/frames compact independently
in eager vision, preserving placeholder/token order. MMMU's existing single-image
builder retains its original multi-image skip policy. There are no
static-checkpoint-specific benchmark rejections, resizes or skip rules. Explicit
LLaVA-Bench resize settings remain independent benchmark options, including the
E2B 896 × 896 and E4B 576 × 1056 presets. MMLU, HellaSwag, PPL and cached NLL
retain text-only behavior.

Video-MME keeps its native 70-soft-token/630-patch per-frame budget. Its existing
frame cap reserves generation space, four special-token positions and a 512-token
text margin:
`min(requested_frames, floor((context - max_new_tokens - 4 - 512) / 70))`.
A 2048-token context and 30 generated tokens permit 21 frames. Actual visual
counts may be lower after native geometry processing. Sampling, timestamps and
placeholder expansion are unchanged.

| Variant | Processor and execution | Comparison |
|---|---|---|
| Original HF FP | Native processor; original padded HF vision | Independent mathematical reference |
| TICO FP compact | Same native processor; compact vision | Compaction parity against HF |
| TICO Quant compact | Same native processor; fresh GPTQ/PTQ | Quantization against TICO FP |
| Deployment FP/Quant | Explicit fixed-image processor; selected graph | Preprocessing and quantization separately |

Keep weights, seeds, sample IDs, prompts and generation settings equal. Fixed-resize
preprocessing differences must not be attributed to quantization. The adapter
installs compact vision even for FP evaluation; load original HF directly through
Transformers outside the adapter for the independent reference. No additional
execution flag is needed.

```python
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from tico.quantization.recipes.evaluation.vlm import evaluate_vqa_tasks

name = "google/gemma-4-e2b-it"
processor = AutoProcessor.from_pretrained(name)
original_hf = AutoModelForImageTextToText.from_pretrained(
    name, dtype=torch.float32, device_map="cuda"
).eval()
print(evaluate_vqa_tasks(
    model=original_hf, processor=processor, tasks=["vqav2"], device="cuda",
    n_samples=50, max_seq_len=2048,
))
```

For an independent deployment-preprocessing comparison, repeat with matching
FP/Quant weights and samples using this explicit processor. Keep ordinary
benchmarks on the original processor:

```python
from tico.quantization.recipes.data.gemma4 import Gemma4StaticProcessor
from tico.quantization.wrapq.wrappers.gemma4.static_vision_profile import (
    get_gemma4_static_vision_profile,
)

fixed_processor = Gemma4StaticProcessor(
    processor, get_gemma4_static_vision_profile("e2b_66x36_264")
)
print(evaluate_vqa_tasks(
    model=original_hf, processor=fixed_processor, tasks=["vqav2"], device="cuda",
    n_samples=50, max_seq_len=2048,
))
```

With pretrained weights, calibration data and a suitable GPU, these recipes
reproduce native W4A16 calibration, optional explicit resizing, native evaluation
and two deployment exports. They are not claims of executed real-model GPU/NPU
validation:

```bash
# Native GPTQ W4 followed by PTQ A16 calibration.
python -m tico.quantization.examples.quantize \
  --config tico/quantization/examples/configs/gemma4_quantize.yaml \
  --output-dir ./out/gemma4_native_w4a16

# Optional fixed calibration experiment; an independent checkpoint.
python -m tico.quantization.examples.quantize \
  --config tico/quantization/examples/configs/gemma4_quantize.yaml \
  --set calibration.image_height=576 --set calibration.image_width=1056 \
  --output-dir ./out/gemma4_fixed_calibration_w4a16

# FP compact/native and Quant compact/native share the benchmark config.
python -m tico.quantization.examples.evaluate \
  --config tico/quantization/examples/configs/gemma4_eval_suite.yaml \
  --tasks vqa --set 'evaluation.vlm_tasks=[vqav2]' \
  --output-dir ./out/gemma4_accuracy/fp_compact_native
python -m tico.quantization.examples.evaluate \
  --config tico/quantization/examples/configs/gemma4_eval_suite.yaml \
  --checkpoint ./out/gemma4_native_w4a16/quantized_model.pt \
  --tasks vqa --set 'evaluation.vlm_tasks=[vqav2]' \
  --output-dir ./out/gemma4_accuracy/quant_compact_native

# One compatible checkpoint, two geometries, separate clean artifact directories.
python -m tico.quantization.examples.export \
  --config tico/quantization/examples/configs/gemma4_export.yaml \
  --checkpoint ./out/gemma4_native_w4a16/quantized_model.pt \
  --set export.vision.profile=e2b_66x36_264 \
  --set export.vision.granularity=both \
  --output-dir ./out/gemma4_native_w4a16/circle_66x36
python -m tico.quantization.examples.export \
  --config tico/quantization/examples/configs/gemma4_export.yaml \
  --checkpoint ./out/gemma4_native_w4a16/quantized_model.pt \
  --set export.vision.profile=e2b_57x42_266 \
  --set export.vision.granularity=both \
  --output-dir ./out/gemma4_native_w4a16/circle_57x42
```

Use `gemma4_e4b_quantize.yaml`, `gemma4_e4b_eval_suite.yaml` and
`gemma4_e4b_export.yaml` for E4B. Keep task-specific sample selection, answer
files and result-cache paths separate. Pretrained accuracy and target NPU
performance require independent measurements.

The CPU regression uses tiny random weights and seven cases: landscape,
portrait, square, a second wide rectangle, mixed-size images, three video frames,
and combined image/video inputs. Original padded HF versus its raw compact
helper is exact in BF16. FP32 projected visual max absolute error is below
`9e-8`, and prefill max absolute error below `1.8e-7`. Production wrapped vision
against the same HF text host also passes FP32/BF16 checks. Its BF16 differences
include existing folded patch-projection and custom RMS rounding; they are
separate from the exact raw BF16 compaction comparison.

Fresh synthetic W4A16 PTQ calibrates four samples across several rectangles,
then tests an unseen 24-patch grid, mixed images and video. Visual cosine stays
about 0.9977 and relative L2 about 0.068. To isolate vision quantization, the
same frozen vision/projection is also connected to the original HF text stack:

| Sample | Prefill relative L2, vision-only quantization | Prefill relative L2, full quantization |
|---|---|---|
| Unseen 24-patch grid | 0.08876835 | 0.17849627 |
| Mixed images | 0.08779607 | 0.21420335 |
| Three video frames | 0.05846920 | 0.38356404 |

Visual outputs are bit-exact between vision-only and fully quantized variants;
fusion errors are also effectively identical. The larger full-model prefill
errors therefore come primarily from the quantized text stack, outside the
vision compaction change. FP and vision-only quantization generate the same
three-token suffix for each case: `[76, 198, 138]`, `[206, 185, 55]` and
`[59, 128, 195]`, respectively. Full-model quantization gives `[76, 112, 138]`,
`[76, 69, 128]` and `[76, 128, 195]`. State-dict and whole-module reloads preserve
full-model outputs and generated IDs bit-exactly.
These use tiny random weights and naive four-sample PTQ, without GPTQ or
pretrained models. They are regression measurements, not benchmark accuracy. Reproduce them without downloads:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m unittest \
  test.quantization.wrapq.wrappers.gemma4.test_variable_vision_numerical -v
```

Actual named-profile exports also exercise the production patch counts with
tiny synthetic weights. One W4A16 checkpoint exports both grids; FP32 and W4A16
Circle artifacts execute through the reference runtime and retain their output
counts. Circle fake-quant reference versus eager errors are:

| Profile | Patches | Visual tokens | FP32 max absolute | W4A16 max absolute | W4A16 relative L2 |
|---|---|---|---|---|---|
| `e2b_66x36_264` | 2376 | 264 | 9.5367e-7 | 3.1471e-4 | 2.2177e-5 |
| `e2b_57x42_266` | 2394 | 266 | 9.5367e-7 | 4.7207e-4 | 2.1669e-5 |

W4A16 cosine exceeds 0.99999999975 for both grids. Quantized comparisons account
for eager/Circle fake-quant rounding with a final-linear error bound propagated
through quantized weights, output quantization and FP32 accumulation. These prove
serialized geometry and reference agreement, not pretrained accuracy or bit-exact
target integer/NPU behavior.

### Expected operation and memory reduction

For `e2b_66x36_264`, the sequence ratio is `2376 / 2520`. Operations and tensors
linear in sequence length, including input transfer and encoder hidden states,
shrink by about 5.7%. Dense QK/PV work and attention-matrix element counts shrink
by `1 - (2376 / 2520)**2`, about 11.1%. Pooler output slots decrease from 280 to
264. These ratios follow the selected profile rather than hardcoded graph
lengths, and apply to the corresponding dimensions for other static profiles.

Mask removal is additional to those padding reductions. Let `S` be compact
patch count, `H` the loaded vision config's attention head count, and `L` its
encoder layer count. It removes `H * L * S**2` scalar additions in the source
unrolled path. The broadcast mask itself is shared, so persistent context saving
is one `S**2 * element_size` tensor, not `H * L` copies. Logical mask reads can
repeat per head/layer; actual traffic depends on compiler fusion and caching.
For the default HF vision config (`H=12`, `L=16`) and `S=2376`, that is
1,083,912,192 scalar additions. One mask occupies 21.53 MiB FP32, 10.77 MiB
BF16/INT16, or 5.38 MiB UINT8. RoPE context remains unchanged. Do not count
`both`'s alternate monolithic and split artifact sets as one execution.

Existing TICO O1 can fold an embedded all-zero FP32 mask addition in monolithic
export. Removing the source operand still avoids creating it and removes the
external mask ABI in split graphs. Operator-count savings therefore depend on
granularity, frozen grids and optimizer settings, rather than always equaling
the source operation count. This observation says nothing about an NPU
compiler's independent optimization.

Actual serialized before/after counts for the tiny regression fixture (one
layer, one head, hidden size 8, eight valid patches / processor capacity 12,
spatial pooling, INT16 weights/activations, default O1) are below. A separate
W4A16 serialized export regression covers four-bit weights. Each row sums all
vision artifact files written for that granularity; `both` writes alternate complete pipelines and is
not one runtime execution. Baseline is #1193 head `8acd3be`; the current universal
implementation was re-exported and verified against it. Both pooling-policy
serialized checks pass. Separate W4A16 tests export two geometries (`S=8` and
`S=4`) from one loaded checkpoint and run them with the Circle reference runtime.

| Granularity | FP operators before → after | Quant operators before → after | Quant `QUANTIZE` before → after |
|---|---|---|---|
| monolithic | 74 → 74 | 89 → 89 | 8 → 8 |
| encoder | 83 → 83 | 94 → 94 | 8 → 8 |
| encoder_with_post | 82 → 82 | 93 → 93 | 8 → 8 |
| layer | 83 → 83 | 94 → 94 | 8 → 8 |
| both | 157 → 157 | 183 → 183 | 16 → 16 |

`ADD` totals stay seven per complete pipeline (14 for `both`); residual and RoPE
additions are preserved. This fixture's MinMax `logits`/`mask_add` grids were
equal, so O1 already folded the redundant quantization. Equal counts do not
imply that the removed boundary remains: serialized regressions check softmax
input qparams against `obs_logits`, prohibit mask operands/constants and rank-four
mask additions, and verify that removed observers have no active ownership.

Reproduce serialized inspection and reference execution with:

```bash
python -m unittest \
  test.quantization.recipes.export.test_gemma4_vision_patch_compaction.TestGemma4VisionPatchCompaction.test_serialized_circle_all_granularities -v
```

The sequence and mask-arithmetic savings above are theoretical reductions,
not measured NPU latency or peak memory.
Serialized Circle inspection establishes the exported dimensions and operators;
PyTorch/reference timing cannot establish target NPU performance. Measure patch
embedding, encoder, pooling, post projection, total vision latency, transfer,
context-artifact size and peak memory on the intended compiler/runtime.

### Encoder with post projection

`encoder_with_post` exports the patch embedder separately and combines the
entire encoder stack, pooler, and full post projection into one Circle.
Select it through YAML (`export.vision.granularity: encoder_with_post`) or the
existing CLI override:

```bash
python -m tico.quantization.examples.export \
  --config tico/quantization/examples/configs/gemma4_export.yaml \
  --checkpoint ./out/gemma4_quantized/quantized_model.pt \
  --set export.vision.granularity=encoder_with_post \
  --output-dir ./out/gemma4_quantized/encoder_with_post_circle_layers
```

For floating-point export, replace `--checkpoint ...` with `--source model`.
The same option works with `gemma4_e4b_export.yaml`; dimensions and layer count
come from the loaded model and static profile. The existing Python and YAML
defaults remain unchanged.

In a clean output directory, the only vision Circle files are
`vision_patch_embedder.<tag>.circle` and
`vision_encoder_with_post.<tag>.circle`, with `<tag>` equal to `q` or `f32`.
The export also writes `vision_context.pt`, `vision_pipeline.json`, and
`vision_profile.json`; text, PLE, and other requested artifacts retain their
existing settings. Export does not remove artifacts from earlier runs.

```text
vision_patch_embedder(pixel_values)
  -> hidden_states
vision_encoder_with_post(hidden_states, position_embeddings_cos, position_embeddings_sin)
  -> visual_embeds
```

The three inputs follow the encoder contract above: hidden states `[1, S, H]`
and each RoPE tensor `[1, S, D]`. RoPE remains an external input from `vision_context.pt`. The output is final visual embeddings
`[V, T]`, where `V` is the valid pooled-token count and `T` the text hidden width.
The complete post projection retains reshape, related observers, configured
standardization, dtype conversion, and `embed_vision`. Compact pooling has no
padded tokens to remove.
Its output semantics match the existing four-stage and monolithic paths.

The manifest contains exactly two stages, `patch_embedder` and
`encoder_with_post`, with one artifact boundary connecting them. `num_layers`
records the whole encoder stack; the three inputs, final output, profile, and
external context reference describe its contract. Encoder-to-pooler and
pooler-to-post-projection connections are internal operations. All existing
frozen observer applications remain, including repeated quantizers at those
former artifact boundaries. No source observer is recalibrated. Compute/raw
context dtypes and serialized integer dtype/qparams remain distinct as above.

The existing `StaticGemma4Runtime` debug path constructs a monolithic adapter
directly and does not consume `vision_pipeline.json`. This option changes saved
artifact composition without changing that runtime path. Relative to `encoder`,
vision graph calls decrease from four to two and artifact boundaries from three
to one. Actual NPU comparisons must measure vision latency, intermediate tensor
transfer cost, memory, and final visual embedding numerical agreement.

### Static vision profile ownership

Constants generated for a static export profile have separate local observers
finalized through the common validator. Gemma4 pooler profiles own independent
small observers: activation sites install exact source frozen snapshots, and the
generated pooling matrix derives its own grid. Source observers and calibration
reservoirs are not copied or shared with another quantization owner.

All pooler observer execution policies are captured when constructing the profile.
In particular, generating a new matrix preserves the source's enabled/disabled
fake-quant policy without reusing another matrix's grid or lock. Rebuild a profile
to capture subsequent source-policy changes. Capability and captured-mode guards
continue to check the live source owner. Constructing or exporting a profile must
not change source snapshots. The source checkpoint retains its universal eager
contract, frozen qparams and checkpoint topology. Saving/reloading it after one
or several geometry exports preserves eager inference; a later export cannot
change an earlier adapter's captured grids.

Exporting another profile, including a failed export, also leaves previously
created profile adapters unchanged.

## Runtime data flow (E2B example)

```text
Prefill:
  token_embedding(input_ids)           -> text_embeds       [1, 2048, 1536]
  vision_prefill(pixel_values)         -> visual_embeds     [264, 1536]
  multimodal_fusion_prefill            -> inputs_embeds     [1, 2048, 1536]
  ple_embedding(input_ids)   (host)    -> per_layer_token_inputs [1, 2048, 35, 256]
  ple_projection_prefill               -> per_layer_inputs  [1, 2048, 35, 256]
  decoder_layer_prefill_0..34         (layer i gets per_layer_inputs[:, :, i, :])
  lm_head(last hidden)                 -> logits

Decode (one token):
  token_embedding(next_token)          -> inputs_embeds     [1, 1, 1536]
  ple_embedding(next_token)  (host)    -> per_layer_token_inputs [1, 1, 35, 256]
  ple_projection_decode                -> per_layer_inputs  [1, 1, 35, 256]
  decoder_layer_decode_0..34          (past K/V managed by the host)
  lm_head                              -> logits
```

## Last-token-only generation prefill

`StaticGemma4Runtime` optionally finishes the trailing shared-KV decoder layers
with query length 1. Enable `debug.static_gemma4_runtime.last_token_only_prefill`
in the static runtime configuration; its default is `false`. This changes only
the initial generation prefill. Calibration and the eager full-text model remain
full sequence. `runtime.prefill(batch, last_token_only=False)` selects the
existing full-prefill reference path for comparison. Calls needing every prompt
hidden state must keep full prefill.

The supported maximum valid prompt is `S-1`, since the existing static runtime
reserves one cache slot for decode; finalize does not change that capacity.

The boundary comes from the instantiated layers, not E2B layer numbers. The
runtime resolves each consumer's preceding, same-type
`store_full_length_kv` producer and checks its explicit cache-source binding and
KV geometry. Only the contiguous terminal run of read-only consumers is eligible;
a model without that run executes full prefill. Malformed sharing raises an
error. Dense decoder RMSNorm, MLP, residual/scalar and PLE fusion operate per token;
only attention mixes tokens, and these consumers read prefix-produced KV.

For the current batch-size-1 right-padding contract, valid decoder positions are
the leading `L` slots after multimodal fusion, so `p = L - 1`. The runtime checks
the decoder validity mask against `valid_length`. It slices hidden state, the
already computed full `ple_projection_prefill` output, RoPE and the original
prefill mask's query row at this same `p`. Logical RoPE position and multimodal,
causal and sliding visibility are preserved. Without `ple_prefill_split`, PLE projection still processes all
`S` positions; it never switches to `ple_projection_decode` during finalize.

The shared-consumer **decode Circle is reused** for finalize. Its ABI is hidden
`[1,1,D]`, PLE `[1,1,P]`, RoPE `[1,1,head_dim]`, mask `[1,1,C_i]`, and shared
KV `[1,Hkv_i,C_i,Dh_i]`, where `C_i=min(S,W_i)` for sliding layers and `C_i=S`
for full layers. It has no K/V projection or append. For a sliding finalize,
the host selects up to `C_i-1` valid past KV slots preceding `p=L-1`,
places them chronologically in leading slots and the query token itself in fixed
slot `C_i-1`, and masks the intervening empty slots. It selects the same key columns from the original prefill mask row,
retaining additive bias and extra restrictions. A visible key outside that
compact range is rejected. Full-query prefill consumers continue to receive
all `S` invocation-local producer slots.

Finalize neither writes cache nor increases absolute position. Only after
preserving invocation-local KV does the host prepare the latest `C_i-1` prompt
tokens as persistent past for normal decode at absolute position `L`.
`last_token_only_prefill` and `ple_prefill_split` retain their existing support
conditions and frozen observer domains.

### Finalize compatibility policy

`export.finalize_compatibility` accepts `strict` (the default) and `approximate`.
`strict` requires each trailing shared-KV consumer's resolved prefill and decode
attention layouts to match. SDPA in the KV-owning prefix alone does not restrict
finalize. A model without a trailing shared-consumer suffix needs no substitution.

`approximate` additionally permits exactly `sdpa` prefill to `unrolled` decode
for consumers that execute through the finalize alias. It does not permit other
mismatched layout pairs. Matching layouts remain supported and are not reported
as approximate. The option grants permission for this attention-core substitution;
it does not enable last-token-only prefill or PLE split, select attention layouts,
or establish that deployment accuracy is acceptable.

For SDPA prefill, unrolled decode/finalize and selective PLE, use the production
configuration nesting:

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

All prefill layers still export their selected SDPA layout. Finalize aliases reuse
the existing unrolled decode files; no Q=1 SDPA finalize artifact is introduced.
Without this opt-in, an SDPA shared-consumer suffix remains valid for full prefill
and ordinary decode, but cannot use last-token-only prefill or PLE split.

SDPA exposes Q/K/V/output quantization boundaries and `logits_absmax`, while
unrolled attention retains intermediate fake-quantization boundaries. SDPA also
leaves internal arithmetic precision to the backend. Approximate finalize
therefore has no numerical equivalence guarantee. Deployment accuracy must be
independently evaluated on the intended hardware and checkpoint. The public
floating-point SDPA reference does not establish hardware equivalence, and this
option does not mark any approximation as accuracy-validated.

Topology, cache contracts, tensor shapes, frozen quantization domains, supported
SDPA operands, and PLE-specific checks remain mandatory under both policies.
The option never recalibrates observers or changes frozen qparams. Public static
prefill routes reject an unsupported last-token/split-PLE request before cache,
position, or split-PLE preparation state changes.

Saved pipelines own their exported policy. For wrapper-backed execution,
`debug.static_gemma4_runtime.finalize_compatibility` defaults to strict when
omitted; set it to `approximate` to permit the substitution in an already selected
SDPA-prefill/unrolled-decode wrapper. For saved Circle execution, an omitted
runtime policy inherits the manifest and an explicitly conflicting policy is
rejected. A runtime setting cannot opt a strict saved pipeline into approximation.
For example:

```yaml
debug:
  static_gemma4_runtime:
    last_token_only_prefill: true
    ple_prefill_split: true
    finalize_compatibility: approximate
```

The runtime warns once when an approximate finalize path is actually selected.
Policy selection alone does not produce an approximation warning for matching
layouts or a model without an eligible suffix.

Quantized finalize supports identity/per-tensor affine activation observers,
including the PLE boundary. Per-channel and MX activation policies are rejected
for query slicing. Compact sliding decode similarly requires sequence-independent
identity/per-tensor affine attention activations; weights retain their existing
policies. No grid is recalibrated or inferred from the reduced shape. Circle
reference execution validates fake-quant semantics, not bit-exact integer NPU
behavior.

Additive-only exports use `text_pipeline.json` schema 2 with
`decode_kv_policy: compact_sliding_v1`, per-layer `decode_capacity`, and
`finalize_contract: shared_consumer_decode_alias_v2`. Eligible finalize stages
alias existing decode files; no duplicate suffix weights are written. Schema 1
bundles retain the full-capacity ABI and `shared_consumer_decode_alias_v1`.
SDPA prefill exports use schema 3 and declare `prefill_attention_mask` on every
layer: `causal` means the prefill graph has no mask input and carries causal/window
attributes; `additive` retains the existing additive-mask input. Mixed layer
layouts are represented independently. Schema 3 keeps the schema-2 decode ABI,
per-layer capacities and `shared_consumer_decode_alias_v2` finalize aliases.
The loader requires these declarations and validates exact serialized inputs;
schema-1/schema-2 artifacts without the field retain their original additive ABI.
A contradictory legacy declaration or a missing schema-3 declaration is rejected.

Approximate-policy exports use schema 4, including when the selected layouts
match. They record `finalize_compatibility`, `finalize_supported`,
`finalize_is_approximate`, and `finalize_unsupported_reason`, together with explicit
per-layer prefill/decode layout metadata. `finalize_supported` grants execution
only when the requested policy and all remaining contracts permit it;
`finalize_is_approximate` is true only when a permitted attention-core substitution
actually occurs. It is false for matching layouts and for no eligible suffix.
Neither field claims accuracy validation. An explicitly unsupported pipeline stays
unsupported even with the approximate policy.

Strict exports retain schema 2 or 3 as appropriate. Schemas 1, 2, and 3 always
retain strict semantics and cannot implicitly opt into approximation. Their loader
independently disables finalize for an SDPA shared-consumer suffix even if an old
manifest advertised support; ordinary full prefill and decode remain available
when their artifacts and contracts permit them. Schema 4 validates policy and
layout metadata and rejects unknown, malformed, or contradictory declarations.
An older loader rejects schema 4 instead of interpreting approximate finalize as
strictly compatible. Schema 4 retains the schema-2 Circle ABI, decode capacities,
cache contracts, and finalize aliases. No text observer checkpoint format changes
or recalibration are required.

The static runtime can omit a standard additive mask for a `causal` prefill
graph only for batch-size-one right padding, after exact validation against the
standard host mask for its declared causal/sliding window. Padding query outputs
are unused and padding cache slots never enter persistent state. Left padding,
noncontiguous validity, biases, extra restrictions, and a keep vector supplied
to this mask-free pipeline contract are rejected with a mask-contract diagnostic.
Direct SDPA adapters additionally support an unquantized UINT8 `(B,K)` keep
vector; it bypasses additive-mask observers and remains a serialized control
input when present. The composite text-logits adapter follows the same rule.

An explicit `export.decode_kv_policy: full_capacity_v1` retains full-capacity
shapes for regression or sequence-dependent attention policies. The export
preset defaults to compact; `max_seq_len` always remains `S`. Missing metadata
never implies compact capacity. The loader verifies manifest
capacities against actual graph input/output shapes and unchanged storage
qparams, and rejects an explicit runtime policy mismatch.

### Compact Q=1 cache and attention shapes

Let `S` be the static context limit, `W_i` the causal window including the
current token, and `C_i=min(S,W_i)` for sliding layers (`C_i=S` for full layers).
The mask uses `k <= q` and `k > q-W_i`. These sequence lengths are independent
of the storage/compute quantization domains described above.

| Boundary | Shape |
|---|---|
| Full-query prefill producer output / consumer shared KV | `[B,Hkv_i,S,Dh_i]` |
| Decode producer past KV | `[B,Hkv_i,C_i-1,Dh_i]` |
| Decode producer current storage delta | `[B,Hkv_i,1,Dh_i]` |
| Decode attention KV / consumer shared KV | `[B,Hkv_i,C_i,Dh_i]` |
| Decode mask | `[B,1,C_i]` |
| Persistent producer K and V backing storage | Each `[B,Hkv_i,C_i-1,Dh_i]` |

There is no padding back to `S` inside sliding attention: QK, softmax and PV use
key extent `C_i`. A short prompt leaves valid past in leading chronological
slots, masked empty slots after it, and the producer's current token at fixed
slot `C_i-1`. Once full, past evicts its oldest token on each step. Shared
consumers read an invocation-owned snapshot of **old past plus current** before
write-back; they do not append current again or own independent persistent KV.
Snapshot storage remains valid through all consumers of that producer.

Absolute position `T` counts all processed tokens and drives RoPE and the global
context stop. `retained_len_i=min(T,C_i-1)` counts only stored past. Rolling a
sliding cache never resets position or rotates already stored keys again. Full
layers keep the original absolute write index. Batch size 1 with right padding
remains the supported static layout. Window 1 uses a zero-length producer past
input and retains no persistent tokens. Q>1 append,
assistant masking and blockwise/chunked prefill retain their existing contracts.

For `C_i=1`, unused empty past inputs may be unquantized FLOAT32 while current
KV outputs retain the producer's affine storage grid. After validating the empty
input shapes, the loader skips only their persistent input/output grid comparison.
Prefill/decode output and producer/shared-consumer grid checks still apply.

At `S=2048,W=512`, sliding past changes `2047 -> 511`, attention/shared/mask
key extent changes `2048 -> 512`, and the current delta remains length 1.
Persistent KV bytes are `2*B*sum_producers(Hkv_i*Dh_i*(C_i-1))*element_bytes`;
shared consumers contribute no persistent KV backing. For E2B's actual 12
sliding and 3 full producers (`Hkv=1`, `Dh=256/512`), this is 9,427,968 storage
elements instead of 18,865,152 with full-capacity producer buffers. FP32
semantic runtime backing is 37,711,872 bytes instead of 75,460,608 bytes.
The old runtime additionally allocated unused full-capacity consumer buffers:
all 35 layers occupied 176,074,752 FP32 bytes. An INT16 storage implementation
would use 18,855,936 versus 37,730,304 producer bytes; saved Circle reference
execution still returns FP32 semantic values. Invocation-local prefill and
step snapshots are additional transient memory, not persistent cache. These
shape and storage reductions are not a measured model latency improvement.

To export and run the floating-point artifact path with a matching model-backed
frontend:

```bash
python -m tico.quantization.examples.export \
  --config tico/quantization/examples/configs/gemma4_export.yaml \
  --source model --model google/gemma-4-e2b-it \
  --output-dir ./out/gemma4_fp/circle_layers

python -m tico.quantization.examples.inspector \
  --mode static-gemma4-runtime \
  --config tico/quantization/examples/configs/static_gemma4_runtime.yaml \
  --set debug.static_gemma4_runtime.text_artifacts=./out/gemma4_fp/circle_layers \
  --set debug.static_gemma4_runtime.last_token_only_prefill=true
```

Repeat the inspector command with `last_token_only_prefill=false` for the full
reference. `text_artifacts: null` uses model-backed static adapters instead of
saved Circle decoders. Saved stages use the built-in CPU `reference` runtime.
The inspector frontend is model-backed and does not load a calibrated checkpoint;
for checkpoint-exported quantized decoders, use `runtime.prefill_decoder(...)`
with fused embeddings and full PLE from the matching calibrated frontend. Do not
interpret a mixed floating frontend/quantized decoder run as full checkpoint
parity. The export command near the top of this guide writes those quantized
decoder artifacts from the existing checkpoint.

For an existing runtime with the same model/profile, this shows the calibrated
frontend connection and explicit decoder entry. `fused_hidden`, `full_ple`,
`prefill_masks`, and `prefill_rope` must describe the same right-padded prompt;
`full_ple` retains all `S` positions. Here `qtext` is the frozen text wrapper from
the checkpoint used for export (for a top-level saved PTQ wrapper:
`checkpoint.wrapped.model.wrapped.language_model.wrapped`).

```python
from tico.quantization.wrapq.wrappers.gemma4.export_adapters import (
    Gemma4PLEEmbeddingExportAdapter,
    Gemma4PLEProjectionExportAdapter,
    Gemma4TokenEmbeddingExportAdapter,
)

# Match token/PLE stages for subsequent normal decode as well as prefill inputs.
runtime.text_model = qtext
runtime.token_embedding = Gemma4TokenEmbeddingExportAdapter(qtext).eval()
runtime.ple_embedding = Gemma4PLEEmbeddingExportAdapter(qtext).eval()
runtime.ple_projection = Gemma4PLEProjectionExportAdapter(qtext).eval()
runtime.use_text_pipeline("./out/gemma4_quantized/circle_layers")
logits = runtime.prefill_decoder(
    fused_hidden, full_ple, prefill_masks, prefill_rope, valid_len,
    last_token_only=True,
)
for token_ids in continuation_tokens:  # Each tensor has shape [1, 1].
    logits = runtime.decode_one(token_ids)
```

Replace all four frontend fields together, as above, with stages from the same
calibrated checkpoint and static profile. The runtime tracks the identities of
`text_model`, `ple_embedding`, and `ple_projection`. When any changes, it drops
only its automatically generated split PLE and selective lookup adapters. This
synchronization runs in `use_text_pipeline()` and before subsequent PLE calls,
so field replacement also works without a saved decoder pipeline. Frontend
replacement also resets automatic selective lookup activation. Without an explicit
decode-lookup override, ordinary decode uses the installed public lookup until
supported model-backed split stages are requested and built for the new frontend.
This permits full prefill/decode with a full-only lookup policy even after the old
frontend used split PLE. Current-source stages are reused while the frontend is
unchanged. Existing mode/capability guards still apply; changing quantization mode
in place requires rebuilding the public export adapters. Start a new prefill after
replacement; `use_text_pipeline()` resets the generation cache.

Explicit host lookup and Circle projection connections remain caller-owned. A
caller can replace `ple_embedding`/`ple_projection` with the full-range host and
projection stages and install the corresponding phase stages:

```python
runtime._selective_ple_embedding = shared_host_lookup
runtime._split_ple_stages = (
    prefix_lookup, prefix_projection_circle,
    suffix_lookup, suffix_projection_circle,
)
```

The runtime preserves these explicitly replaced slots independently, including
when it invalidates another slot it generated itself. Keep these stages matched
to the installed frontend and checkpoint; replace explicit stages together when
switching artifact sets. Opaque host/Circle frontends need explicit split stages
for split prefill: the runtime cannot derive their layer ranges from a full-range
artifact and reports a missing split-stage connection instead of substituting
model-backed producers. The single host table remains shared by all lookup views.

For a PLE-disabled model leave `ple_embedding`, `ple_projection`, and `full_ple`
as `None`. This entry does not rerun embedding or layer 0 during finalize.

The loader is
`tico.quantization.recipes.export.gemma4_text_pipeline.load_gemma4_text_pipeline`;
`runtime.use_text_pipeline(directory)` validates its static profile and topology
before dispatch. Saved artifacts without `text_pipeline.json` require re-export
for this loader. The legacy model-backed full-prefill path remains available;
the runtime does not guess a finalize contract from old filenames.

Checkpoint-free regression coverage:

```bash
python -m unittest -v \
  test.quantization.wrapq.wrappers.gemma4.test_shared_kv_suffix \
  test.quantization.recipes.debug.test_static_gemma4_finalize \
  test.quantization.recipes.export.test_gemma4_finalize_circle \
  test.quantization.recipes.export.test_gemma4_finalize_saved_stage \
  test.quantization.recipes.export.test_gemma4_text_pipeline
```

## Selective PLE initial prefill

Enable `export.ple_prefill_split: true` together with `export.prefill_decode: true`
and `export.ple_embedding_format: pt`. The existing `auto` policy also works when
it selects `.pt` (including the dense E2B/E4B tables). A Circle lookup still returns
all layers and therefore rejects this combination before stage export. Set
`ple_prefill_split: false` to retain the previous full PLE producer. Calibration
and the eager model always retain full-sequence PLE computation.

Let `S=max_seq`, `L=num_hidden_layers`, `P=hidden_size_per_layer_input`, and `K`
be the boundary returned by `resolve_gemma4_shared_kv_suffix`. No variant-specific
layer number selects the split. The replacement artifacts are:

| Artifact stem | Inputs | Output | Original layers |
|---|---|---|---|
| `ple_projection_prefill_prefix` | `[1,S,H]`, `[1,S,K,P]` | `[1,S,K,P]` | `[0,K)` |
| `ple_projection_prefill_suffix` | `[1,1,H]`, `[1,1,L-K,P]` | `[1,1,L-K,P]` | `[K,L)` |
| `ple_projection_decode` | `[1,1,H]`, `[1,1,L,P]` | `[1,1,L,P]` | `[0,L)` |

Each stem receives the existing `.q.circle` or `.f32.circle` suffix. The full
`ple_projection_prefill` is not emitted in split mode. Use a separate directory
for full-reference exports; reusing an existing directory can retain obsolete
unreferenced artifacts. Decoder artifacts and `text_pipeline.json` retain their
existing ABI and finalize aliases. The SDPA-prefill/unrolled-finalize combination
requires `export.finalize_compatibility: approximate`; this permission makes the
same split PLE path available without a separate compatibility override. Strict
matching-layout exports keep their existing behavior.

The host selects prefix token rows and columns `[0:K*P]` directly from the one
shared lookup table. It selects suffix columns `[K*P:L*P]` only for original
`input_ids[:,p:p+1]`, where `p=valid_length-1` under right padding. Integer storage
is dequantized after this selection with the original weight qparams; vocabulary
row qparams are gathered by token ID, including repetitions. The complete table
remains resident in memory. There is no full-table float reconstruction during
range lookup, no separate phase tables, and no new storage format or mmap path.

Projection selects weight rows before its Linear operation. Its input for both
phases is **H0**, the original layer-0 input (multimodal fusion output), with the
same `p` selection for suffix. Prefix decoder output is not a PLE projection
input. The P-axis RMSNorm is independent for each token/layer and the original
scale, norm, projection, sum and final observers retain their operation order.
The `per_layer_token_inputs=None` helper branch still omits token addition and
final input scaling. Normal decode always computes all layers for one token.

Version 2 of `ple_pipeline.json` identifies split producers by phase, half-open
layer range, original decoder indices, static shapes, shared lookup reference,
H0/token-selection contract and observer qparams. Tensor `dtype`/`example_dtype`
describe floating fake-quant examples; `abi_dtype` records the serialized affine
boundary storage dtype (or float for identity/bypass). The observer reference
records the source grid and enabled/frozen flags. Version 1 remains the legacy
full producer contract; consumers of version 1 must reject version 2 rather than
assume a full packed output. Unsplit export continues to write version 1 with
additive contract metadata. Host-table schemas 1 (unfused scale) and 2 (fused
scale) retain their existing storage and scale semantics.

Frozen per-tensor affine and identity activation policies support slicing.
Shape-dependent per-channel or MX activations reject explicitly. Weight policies
are validated separately: supported affine channel weights keep their original
scale/zero-point and channel mapping; unsupported policies reject instead of
re-estimating qparams. Adapter creation and tracing do not recalibrate or change
source modes, and detached stages retain the live source capability guard.
For the selected `.pt` lookup, QUANT weights require an enabled affine grid
(per-tensor, vocabulary-row axis 0, or column axis 1, including negative-axis
equivalents); Identity/bypass-only/MX lookup weights reject explicitly. For
model-backed lookup, disabling weight fake quantization after freezing preserves
the original selected weights and retained grid, matching full lookup, while the
activation observers still run. This does not extend the existing integer `.pt`
artifact contract to storing off-grid original weights with weight FQ disabled.
Projection
weights support identity, per-tensor affine, or output-row affine grids. Norm
weights remain on the unchanged P axis. Identity and disabled activation payloads
reuse the existing host schemas and replay no fake-quant operation.

Runtime comparison settings under `debug.static_gemma4_runtime` are:

| Mode | `last_token_only_prefill` | `ple_prefill_split` |
|---|---|---|
| Full reference | `false` | `false` |
| Decoder suffix only (#1141) | `true` | `false` |
| Decoder and selective PLE | `true` | `true` |

Models without PLE or an eligible terminal suffix naturally retain their
existing paths. Invalid topology is an error. The explicit per-call full-prefill
reference override remains available. The runtime creates prefix PLE, releases
its token-lookup temporary, then creates the one-token suffix PLE from H0.
Both output buffers coexist during prefix execution; the prefix buffer and its
last layer view are released at the decoder boundary before suffix execution.
No packed full PLE is reassembled or retained as a decode cache.

```bash
python -m tico.quantization.examples.export \
  --config tico/quantization/examples/configs/gemma4_export.yaml \
  --checkpoint ./out/gemma4_quantized/quantized_model.pt \
  --set export.output_dir=./out/gemma4_split/circle_layers \
  --set export.ple_prefill_split=true \
  --set export.ple_embedding_format=pt

python -m tico.quantization.examples.inspector \
  --mode static-gemma4-runtime \
  --config tico/quantization/examples/configs/static_gemma4_runtime.yaml \
  --set debug.static_gemma4_runtime.last_token_only_prefill=true \
  --set debug.static_gemma4_runtime.ple_prefill_split=true
```

The inspector uses a floating model-backed frontend; checkpoint parity requires
the matching calibrated frontend described above. Run the same runtime command
with the other two setting combinations for comparison.

The produced PLE element count changes from `S*L*P` to `(S*K+L-K)*P`.
Projection MACs are those counts multiplied by `H` (one multiply-accumulate is
one MAC, batch size 1). For `S=2048,L=35,K=15,P=256`, a 2-byte output changes
from 35 MiB to 15.0098 MiB, a 57.1% reduction in that output payload. Lookup
activation and selected dequantization follow the same token/layer counts.
This is not a reduction of the table payload or total model RAM by 57.1%.
The 2-byte example describes an output storage representation; PyTorch floating
and fake-quantized tensors can use 4-byte float32 elements instead. Actual peak
activation also includes lookup/projection/norm/fake-quant intermediates, decoder
state and allocator behavior. Exporting the shared host artifact still performs
the existing full-table weight quantization; the selected-row reduction applies
to inference lookup, not to this one-time artifact construction.

The one lookup table payload is unchanged. Prefix and suffix projection weights
together equal one full projection matrix; normal decode stores another full
matrix, as with the previous prefill/decode pair. Frozen qparam/norm metadata and
Circle headers add per-artifact overhead. Exact artifact bytes, peak host RSS,
host latency and NPU latency/TTFT must be measured on the intended checkpoint and
backend; the element and MAC formulas alone establish none of those timings.

Checkpoint-free selective-producer and real Circle composition checks:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m unittest -v \
  test.quantization.recipes.debug.test_static_gemma4_split_ple \
  test.quantization.wrapq.wrappers.gemma4.test_ple_embedding_selection \
  test.quantization.wrapq.wrappers.gemma4.test_ple_projection_range \
  test.quantization.recipes.export.test_export_gemma4

OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m unittest -v \
  test.quantization.recipes.export.test_gemma4_split_ple_circle

OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 ./ccex test -k gemma4
```

These tests cover FP and frozen UINT8/INT16 PLE producers, original per-channel
weight grids, identity activations, selected dequantization, source-state
ownership, actual bounded Circle constants and quantized boundaries. The
composition test chains one shared `.pt` lookup through real Circle PLE,
decoder and head stages, including continuation decode, using FP and UINT8
semantic reference execution. It does not establish integer NPU equivalence.
