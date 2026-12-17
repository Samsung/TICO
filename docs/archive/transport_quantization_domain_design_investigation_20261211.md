# One owner for quantized transport domains

Design investigation, 2026-12-11. **Status: implemented in the working tree, 2026-12-12.**

Sections 1–17 preserve the investigation and its historical baseline. The
implementation record below documents the resulting architecture, resolved policy
questions, validation evidence and remaining limits. Section 18 remains the final
acceptance contract.

## 1. Executive summary

A current Circle export bug makes the case for consolidating quantization-domain inference and legalization for code-preserving transport operations. A four-element, two-branch module exports either a valid `RESHAPE -> QUANTIZE` or an invalid `RESHAPE` with different input/output scales, depending only on the order of independent fake-quant statements. Both artifacts pass structural verification and fake-quant reference parity. Native execution of the invalid artifact copies the wrong integer codes into the output domain, changing represented values by a factor of four.

The problem is structural: folding, forward propagation, backward propagation, and a dtype-mismatch legalizer independently interpret the same mutable `QPARAM_KEY` annotation. It means both “requested calibrated output grid” and “actual storage domain.” Existing-domain preservation prevents destructive overwrites, but no single owner reconciles incompatible constraints. Recent fixes repeatedly repair a particular operation or branch without closing this gap.

Recommend one **transport-domain resolution phase**, operating while Q/DQ provenance is available, that separates requests from assignments, resolves transport constraints, and materializes explicit conversions. Folding consumes its decisions. One shared set of transport rules serves inference and a strict final consistency validator. Arithmetic/backend dtype legalization remains a separate responsibility. Preserve wrapper calibration, frozen observer policies, public APIs, CLI/YAML, supported export modes, and valid stage ABI contracts.

This is a medium-to-large conversion refactor, proposed as six reviewable slices. It needs no pretrained model, accelerator, external compiler, or remote dataset to establish correctness. It is not a proposal to unify model attention implementations or redesign the entire quantization IR.

## 2. Repository baseline

| Item | Observed baseline |
|---|---|
| Delivery checkout | `/workspace/TICO`, branch `work`, HEAD `2d60d4cd379ba1b78d945d9b91b511043b3e720e` (`#1127`) |
| Initial working tree | Clean; no unrelated edits to overwrite |
| Configured remote | `origin=https://github.com/mhs4670go/TICO.git`, a fork rather than Samsung |
| Initial cached `origin/main` | `3768004`; remote fork `main` advertised `df65e0ef197a1b92573dc29e84c8d7284b2cdba3` |
| Latest Samsung `main` fetched and investigated | **`72df279eac31a23820f8d1ef561d185f175ff7eb`**, `[circle] Introduce SDPA custom operator (#1167)` |
| Isolation | Detached worktree `/tmp/tico-investigation-main`; original branch/HEAD untouched |
| Runtime | Linux x86_64; Python 3.12.14; existing `/workspace/TICO/.venv` |
| Dependencies actually used | Torch `2.13.0+cpu`, Transformers `5.18.0`, circle-schema `0.10.1`, NumPy `2.5.4`, FlatBuffers `25.12.19`, PyYAML `6.0.2` |
| Import isolation | Every executable probe/test used `PYTHONPATH=/tmp/tico-investigation-main` to override the older checkout's editable installation |

System `python` initially had no Torch. An attempted disposable `/tmp/tico-design-venv` installation began resolving Torch 2.15 and was cancelled after the existing configured 2.13 CPU environment was located. It was not used for evidence. No packages were changed in the repository environment. Network policy is restricted; Samsung Git fetch worked. No external compiler/NPU/ONERT execution, pretrained assets, full suite, or full-model quality benchmark was run. CPU native reference supports transport and quantization, not bit-exact quantized arithmetic kernels; those validation levels remain distinct.

Instructions and architectural references consulted include root and subsystem `AGENTS.md` (quantization, passes, Circle, tests), root README, `docs/{README,design,requirements,development,torch_version_policy}.md`, quantization/WrapQ/recipes/export guides, family artifact guides, wrapper-smoke guide, and Circle verification/runtime documentation. Relevant contribution/testing guidance is in the root and quantization guides rather than a separate contributing file. `docs/README.md` specifies descriptive `lower_snake_case.md` standalone filenames; this historical investigation follows that convention under `docs/archive/`. It is not a new current-behavior source of truth.

**Implementation baseline:** use Samsung `main` at the investigated commit or newer and recheck intervening changes. The report is delivered on the older existing task branch; it does not backport production code from main.

## 3. Candidate list and ranking

Three candidates were investigated. Ranking follows correctness evidence, recurrence, invariant clarity, validation, ownership reduction, then feasibility; estimates are engineering scope, not measured schedules.

| Rank / candidate | Subsystems, symbols and responsibility | Evidence and failure | Workarounds / affected workflows | Size, validation and migration |
|---|---|---|---|---|
| **1. Transport-domain inference and legalization ownership — selected** | `FoldQuantOps._inherit_qparam_from_view_chain`, forward/backward propagation, `InsertQuantizeOnDtypeMismatch`, MX remapping, serializer, runtime | Actual latest-main saved Circle order-dependent scale error (§5). Repeated repairs `c0a3cbc`, `54411f0`, `1d8f298`, `8dfcf16`. Domain equality and explicit conversion obligation have several writers but no enforcing owner. | Fold walks view/split/PAD/cat chains because propagation runs later; concat has complete-domain handling while reshape/permute still compare dtype alone. Affects all families, ordinary PTQ, per-layer/full export, cache transport. | Medium/large, six slices; strongest CPU-only artifact oracle; moderate migration risk around clipping, MX, and currently invalid exports. Highest demonstrated impact and best independent validation. |
| **2. Growing-cache quantization policy validation differs by wrapper** | `QuantLlamaAttention`, Qwen `QuantQwen3VLTextAttention._validate_cache_observers`, Gemma attention `_validate_cache_policy`; persistent storage versus temporary compute grid | `b704b57`, `5620abe`, `9343af8` separately repaired storage/compute branching. Tiny Llama with INT16 per-channel sequence-axis cache grids calibrates/freeze at length 2 then fails decode length 1: `Observer 'new_k': input does not match the grid channel extent.` Qwen explicitly rejects the policy; Gemma rejects non-per-tensor affine cache grids at freeze. | Same growing-cache invariant has per-family validation; Llama lacks equivalent early check. Qwen rejects time-spanning affine/MX combinations; Gemma deliberately supports a narrower policy. | Medium, about 3–4 slices; small wrapper CPU tests suffice. Useful but narrower demonstrated failure (late diagnostic rather than silently wrong saved graph); avoid erasing real Gemma shared-KV/sliding behavior or overrestricting Llama. |
| **3. Staged artifact boundary ABI validation has family-specific ownership** | Gemma `recipes/export/gemma4_text_pipeline.py` cache checks; Llama `runtime/llama.py:_check_contract`, `export/llama_bundle.py:_stage_contract`; Qwen staged export | Gemma checks actual Circle storage type/qparams across persistent cache and prefill/decode/shared-KV relationships; Llama checks shape/effective FP32 dtype without equivalent cross-stage qparam equality. Its checker predates later storage-domain changes. Gemma tests deliberately double artifact cache scales and require rejection. | Host cache copies/slices must preserve integer representation, but fake-quant execution exposes FP32. Shape-compatible mixed bundles could evade Llama checks. This is a supported-code-path risk, not a demonstrated corrupted-bundle execution in this investigation. | Medium, about 4–6 slices; small saved bundles and corruption tests. Moderate compatibility risk from confusing deliberate hidden-layer requantization with required cache equality. Ranked below an actual exporter correctness bug. |

Candidate 2 history includes `e1caa21` (separate Gemma past-read observers) followed by `9343af8` (two-domain simplification). Candidate 3 history includes `3257a58` (Llama bundle runtime), `c55199d` (Gemma saved pipeline), and `60342ce` (compact cache and boundary checks). These demonstrate historical drift, not a reason to impose identical family architectures. Neither candidate is part of the recommended implementation.

## 4. Selected design problem

**Invariant:** an operation that copies/reindexes quantized codes must preserve the represented values. For per-tensor affine transport, its data input/output share storage dtype, scale and zero point. An intentional grid change requires an explicit executable conversion. For per-channel/MX transport, the corresponding mapping must preserve element-to-grid/block membership, not simply copy an axis number. CONCATENATION requires compatible domains on every input connection and its output.

This investigation scopes the common owner to the currently handled transport paths: reshape, permute, slice, expand (or their legalized forms), split/getitem results, supported zero PAD, and concat. Shape/index operands are not quantized activations. Do not infer rules for arbitrary GATHER, nonzero PAD, arithmetic, normalization or new operators from the runtime's broad “value preserving” list.

Quantized computation can legitimately have different input/output grids: an MXINT8-input Linear producing INT16 is a concrete example (`6b63608`). The design is not “all connected tensors have identical qparams.” It is a rule per operation and edge.

## 5. Evidence

### 5.1 Saved-artifact reproduction

The probe uses two independent requests from `x`:

```python
a = FQ(x.reshape(2, 2), scale=0.125, zero_point=128)
b = FQ(x, scale=0.5, zero_point=128)
return a, b
```

Swapping statement order preserves eager outputs and output order. The sample is `[[-1, -0.5, 0.5, 1]]`, exactly representable on both grids. All quantizers are UINT8 `[0,255]`.

| Direct quantizer `b` executes first | Optimization | Actual Circle topology | Input domain | Reshape output domain | Native first output codes |
|---|---|---|---|---|---|
| No | O0 and default O1 | `RESHAPE` only | scale .5, ZP 128 | scale .125, ZP 128 | `[126,127,129,130]` **wrong** |
| Yes | O0 and default O1 | `RESHAPE -> QUANTIZE` | scale .5, ZP 128 | scale .5, then explicit .125 | `[120,124,132,136]` correct |

Every artifact was saved to a temporary `.circle`, reloaded through `CircleDocument.load`, inspected through `CircleReferenceRuntime.program`, structurally verified, and executed in both modes. `verify(raise_on_error=True)` and fake-quant parity pass in all four cases. Native input codes `[126,127,129,130]` represent the sample in the input domain. Independently computing `round(real/.125)+128` gives expected output codes `[120,124,132,136]`. The bad artifact instead represents `[-.25,-.125,.125,.25]` after dequantization in its declared output domain.

This proves a final integer-ABI error. It does **not** prove arbitrary-input floating eager parity is achievable after an input adopts the .5 grid. Finer-grid sibling branches cannot recover information already lost at a quantized input. Preserve the documented NPU folded-input policy; use representable samples to isolate the transport failure.

A second default-O1 save/reload probe replaced reshape with permute, slice, expand, zero PAD, split and concat. TRANSPOSE, STRIDED_SLICE, BROADCAST_TO and PAD all verified structurally but produced incorrect native represented values. SPLIT_V rejected the mismatch in `SplitWithSizesVisitor` (“must preserve its input domain; keep an explicit Quantize”), and CONCATENATION correctly inserted a conversion. This demonstrates both missing inference and inconsistent validation ownership across equivalent transport contracts. It is not necessary to speculate that every listed operation can fail: four more did.

`RESHAPE`'s real native implementation (`circle/runtime/kernels/shape_ops.py:_reshape`) returns `value.reshape(...)`, without a rescale. Fake-quant mode deliberately forwards real values through transport operations without applying a destination grid (`runtime/kernels/__init__.py`, `executor.py`). This documented reference behavior masks the malformed output metadata on this sample. It is not evidence that fake-quant mode should become an integer backend emulator.

### 5.2 Causal trace and blame

1. `fold_quant_ops.py:_inherit_qparam_from_view_chain` sees only metadata established so far. The first layout Q/DQ finds no domain on `x` and assigns .125 to reshape.
2. The later direct Q/DQ assigns .5 to `x`.
3. Forward propagation preserves the established affine destination (`propagate_qparam_forward.py:106`); backward propagation preserves the established source (`propagate_qparam_backward.py:190`). Each avoids a destructive global overwrite but leaves the relation invalid.
4. `_reshape_handler` returns on matching dtype (`insert_quantize_on_dtype_mismatch.py:426`). `_permute_handler` has the same shortcut. Slice, PAD and expand have no handlers in this pass's table.
5. `check_missing_qparam` checks presence, not relational consistency; making its `strict` flag true would not detect this case.
6. `CircleSubgraph.add_tensor_from_node` overrides FX dtype with `QPARAM_KEY` dtype and serializes qparams. `ReshapeVisitor`/`PermuteVisitor` serialize their operations without validating the relation.
7. O1 does not repair the invalid domain. Structural verification checks indices/dataflow/container consistency, not operator quantization constraints.

Blame dates reshape's same-dtype early return to `393d9dc2` (2025-07-21, old experimental path). Forward preservation comments came with `54411f0`; shared Q destination assignment changed again in `8dfcf16`. This is interacting old and new ownership, not merely an unimplemented operator.

### 5.3 Related correctness history

| Commit | Change and structural implication |
|---|---|
| `c0a3cbcf9c67cb2e760185eddf4d7c71901e534d` (#1080) | Backward propagation retargeted private explicit Quantize, including atomic arguments/metadata updates. A propagator also owned conversion semantics. |
| `54411f0ebf4782988193f1b40beab9d82c0f830d` | Subsequent saturation protection, split/PAD discovery in folding, established-domain preservation, and wrapper export repairs. Local inference copied into folding because later propagation was too late. |
| `1d8f29835853312edc5f08a1ce295d15ed6546e6` (#1101) | Removed width/model-origin concat exception; one backend-wide domain rule now lives in the dtype-mismatch pass. Preserve its edge-local, repeated-use, and sequential saturation behavior. Commit records UINT8 rescale compiler limitations; do not confuse Circle correctness with NPU support. |
| `8dfcf1608ab580375cb72318f001b2a2f46fa07d` (#1136) | Shared affine Quantize must own a destination independently of matching DQ count and direct integer users. |
| `6b6360818632a4c9c3ef29490954f8456dd7a867` (#1139) | Preserves valid MXINT8-input/INT16-output Linear; dtype harmonization is not a universal operation rule. |
| `ff2d750` (#1075), `a3b7f3d` (#1133) | MX axis/block transport and Qwen mixed-domain export need explicit semantic handling, not affine heuristics. |

Local fixes solve real regressions, but none separates destination requests from actual storage assignments or validates every supported transport relation.

## 6. Current behavior and data flow

```text
family config/adapter selects wrappers and observer specs
  -> PTQQuantizer.prepare -> wrap_supported -> lifecycle.enable_calibration
  -> manual model calls or shared calibrate runner
  -> QuantModuleBase._fq in CALIB delivers observations/context
  -> convert -> lifecycle.freeze_qparams
       inventory, derive candidates, validate groups/dependencies, transactional install
  -> Mode.QUANT -> observer.fake_quant using frozen qparams
  -> torch.export -> fake-quant decomposition into affine/MX Q/DQ
  -> ordinary graph legalization/layout normalization
  -> pre-fold embedding protection / optional layout move / optional MX-affine policy
  -> FoldQuantOps annotates producers or keeps requantizers
       + private source-domain discovery through transport
  -> weight dequant removal -> forward/backward propagation
  -> quantized clamp / qparam-safe constants / bias / placeholder cleanup
  -> dtype-mismatch insertion (also full-domain concat legalization)
  -> missing-qparam warning -> serialization -> default Circle O1
  -> final tensor dtype/qparams -> host/compiler/runtime ABI
```

`PTQQuantizer.convert` delegates freezing to `wrapq/lifecycle.py:freeze_qparams`. Observers derive candidate states without installation; wrapper `_validate_freeze` checks cross-source semantics; installation rolls back on failure. Frozen affine state feeds `AffineObserverBase.fake_quant`, including scale/ZP, dtype, range and axis. Imported GPTQ weight qparams are injected and locked before activation calibration. The exporter must not recompute or mutate those frozen grids.

The calibration runner schedules observer-declared collection steps; it does not finalize qparams. Export adapters supply static masks, RoPE, capacities and tensor-only call shapes while using frozen source observers. Per-layer export invokes the same core converter; it is not a separate domain authority.

The core pre-fold passes and folding bundle are separate RESTART managers. The phase split intentionally prevents downstream changes from re-entering policies requiring original Q/DQ provenance. Fold, forward/backward propagation and dtype insertion currently return `PassResult(False)` even when mutating metadata/graph. They rely on their scheduled scans rather than accurately driving a shared fixed point; the target must not accidentally loop by repeatedly generating equivalent adapters.

### Model differences: preserve semantics, avoid historical coupling

| Family | Semantic responsibilities remaining in wrappers/adapters | Domain-related historical implementation variation |
|---|---|---|
| Llama | Projection scaling/folding, optional GQA unrolling, cache layout, static RoPE/mask, layer ABI | Storage/compute cache separation repaired in its own commit; view/concat observer sites are independently calibrated. |
| Qwen3-VL | Text k-norm scaling, mRoPE, vision layout/DeepStack, multimodal/static profiles, token-local cache policy | Same storage/compute repair repeated independently; temporary static dtype alignment was fixed after wrapper export testing. |
| Gemma4 | q/k/v normalization, shared-KV producer topology, K=V support, full/sliding layers, grouped rank-three GQA, PLE, softcapping | RoPE split/concat sites borrow norm output under a specific per-tensor inherited policy (`f8e9b03`); grouped PV observers see different tensors/update multiplicity (`1290ce3`, `00ce0ac`). |

Gemma's borrowed frozen RoPE grid is a model calibration policy, not evidence that all families' observer placement should match. Explicit overrides and checkpoint provenance must survive. Likewise, grouped PV observer update rates/axes are meaningful. Backend code-copy legality is common infrastructure; calibrated site placement is not.

## 7. Current responsibility map

| Invariant / transformation | Current owner and additional writers | Readers / ordering assumptions | Failure / relevant tests |
|---|---|---|---|
| Observed statistics and frozen quantization request | Observer; lifecycle derives/installs, wrapper validates dependencies; GPTQ handoff can lock weight grids | `_fq`, export, state restore; calibration before freeze | Readiness/shape diagnostics; frozen-state and calibration tests |
| Actual tensor domain after Q/DQ folding | `FoldQuantOps`; also forward/backward propagation, weight removal, bias/clamp/constant logic, dtype insertion | Serializer treats one mutable `QPARAM_KEY` as final truth | Request/assignment confusion; shared requantizer regression tests |
| Domain through reshape/permute/slice/expand | Fold's private view walker plus forward/backward propagation | Fold must discover sources before later inference; dtype insertion only handles some targets | Order-dependent mismatch confirmed; metadata-copy tests miss relation |
| Split result domains | Fold getitem walk, forward propagation, MX helper; split serializer reads result metadata | Tuple bookkeeping is not itself a tensor domain; unused result slots matter | Split/concat and MX export tests |
| Zero PAD domain | Fold walker plus forward propagation; serializer/runtime encode zero in destination grid | Existing source domain needed before trailing Q folds | PAD saved-artifact tests; nonzero PAD/per-channel deliberately constrained |
| Concat domain selection and conversion | Forward infers identical or max-scale INT16 fallback; backward fills missing inputs; dtype insertion reconciles actual domains | Infer output before legalization; every input connection must eventually agree | Full-domain concat tests cover repeated/shared sources and saturation |
| MX mapping | `mx_qparam.remap_mx_qparam`; callers in fold, propagators and serializers | Normalize axis; preserve 32-element block membership; pre-fold policies before provenance loss | Unsupported regrouping raises; MX axis/block tests |
| Quantize destination | Explicit args plus folded metadata; backward may retarget private affine Q; insertion creates Q | Args/metadata must move atomically; don't delete sequential clipping | Serializer Quantize guard, retarget/shared-Q tests |
| Backend arithmetic dtype compatibility | `_linear/_bmm/_add/_mul/_relu_handler`, clamp and bias passes | Activation domains before bias; some inserted conversion intermediate grids are derived | MX Linear exception, dtype insertion tests; outside transport scope |
| Final Circle transport relation | No general owner; most visitors consume annotations; SplitV has its own domain guard; `verify` only structural | Assumes previous local rules produced a consistent graph; SplitV compares full DTO equality including diagnostic fields | Native probe fails while verification/fake parity pass; analogous split rejects instead |
| Persistent stage cache ABI | Family wrapper/exporter/runtime; uneven artifact checks | Host copy/slice is not rescale; frozen S grid reused | Family cache tests; separate candidate, not solved here |

Duplicated ownership is strongest in transport inference. Circular responsibility is explicit: folding needs inference to decide which Q survives, while propagation needs folding to expose domains. Pass-order dependence is observable in §5. Concat's old width exception is already deleted; do not recreate it. The stale compatibility shape is the dtype-only reshape/permute shortcut alongside newer full-domain concat rules. `check_missing_qparam` accurately describes presence checking; it is insufficient, rather than falsely claiming semantic verification. `InsertQuantizeOnDtypeMismatch`'s type-inference docstring no longer describes its full concat responsibility.

## 8. Root structural cause

A destination request is not a storage assignment. Today both are represented by the same freely writable `QuantParam`. An early scan can promote a layout's request to its actual domain before the source's domain is known. Later passes protect both records without an obligation to insert a conversion. Domain equality also has multiple definitions: dataclass equality includes min/max diagnostics, `_same_domain` excludes them, MX uses remapped block semantics, and some handlers compare only dtype.

Adding another target to the fold walk, reversing traversal, or strengthening “do not overwrite” guards cannot establish the missing relational invariant. Fixing reshape alone would still leave different operator lists, future targets, same-dtype ZP changes, and validators divergent. The coherent unit is **transport inference plus reconciliation plus validation**.

## 9. Required external contracts

Preserve:

- Public `tico.convert*`, quantization `prepare/calibrate/convert`, checkpoint APIs, CLI/YAML interfaces, option names/defaults and artifact filenames/formats.
- Frozen qparams, observer enable flags, capabilities and imports; no hidden recalibration during export. Dtype selection before prepare and frozen checkpoint rules remain intact.
- Valid Circle graph I/O ordering, roles, shapes, dtype/qparams, static prefill/decode capacity and masks/RoPE, shared cache storage ABI; per-layer and full conversion remain on the shared path.
- Existing explicit sequential quantization/rounding/saturation, shared integer Q consumers, direct code outputs, and protected float embedding islands.
- Existing optional `preserve_embedding_quantization`, `move_affine_quantize_before_layout`, and `legalize_mx_affine_domains` behavior and separation. Preserve valid MXINT8 Linear output domains.
- Current integer input adoption policy; do not introduce automatic float bridges to recover arbitrary PyTorch branch semantics.
- Default O1 and both bytes/file conversion, built-in reference default runtime, explicit external runtime selection.

Change: silently inconsistent transport artifacts must become correct explicit-conversion graphs, or reject before serialization when unsupported. Invalid artifacts are not a compatibility contract. For the reproduced graph, input remains .5/ZP128, second output remains the input domain, and first output remains .125/ZP128; reshape must operate in .5 and explicit Q must realize .125. Do not “fix” it by changing the first output scale or widening an error tolerance.

## 10. Target responsibility map

| Responsibility | Single owner | Other components' allowed role |
|---|---|---|
| Quantization site and frozen requested grid | Existing observer/lifecycle/wrapper | Export reads; never recalibrates |
| Transport rule (input/output relation, legal axis/block mapping) | Pure helpers in `quantization/passes/` near existing MX mapping | Planner, validators and relevant propagator adapters call the same rules |
| Requested domains, provenance and actual assignments for transport region | New transport resolver (proposed `resolve_transport_domains.py`) | Fold extracts/consumes decisions; no independent layout discovery |
| Placement/materialization of transport conversions | Same resolver | Reuse existing node creation and quantizer encoding helpers |
| Non-transport arithmetic backend policy | Existing owning arithmetic/clamp/bias logic | Cannot silently redefine finalized transport relations; rerun resolution if graph changes |
| Final transport proof before serialization | Read-only strict validator using shared rules | Serializer consumes final metadata; errors name offending edge and grids |
| Circle artifact regression check | Serialized-domain tests using actual tensors/operators | Structural verify and numerical runtime remain separately labelled |
| Static profiles and stage composition | Existing family adapters/exporters/runtime | Common transport resolver has no family switches |

## 11. Recommended design

### 11.1 A small domain model, not another whole-graph IR

Keep `ExportedProgram` and serializer `QuantParam`. Add private immutable domain descriptors/provenance within the owning quantization-pass package. Separate:

- **Domain**: storage format, affine scale/ZP and normalized axis, or MX format/axis/block semantics. Exact equality excludes observer min/max; scales must be finite/positive, axes valid. Compare actual artifact scales in their serialized float32 representation. Do not collapse distinct original quantizer effects merely because scales round to the same serialized value; that policy needs the confirmation in §16. No approximate equality may erase a real grid change.
- **Request**: the original Q/DQ site's domain, range/clipping, source, uses, and protected-policy flags. A scale/ZP-equal boundary can still be a saturation obligation. Keep Q/DQ range and rounding information separate from storage-domain identity.
- **Assignment**: the actual tensor storage domain, accompanied internally by origin (explicit source, inferred transport, legalized conversion). Only final assignments populate `QPARAM_KEY` for transport outputs.

Do not add fields to a public checkpoint format for this transient analysis. Existing `QuantParam` can remain the serialization DTO. No model-name strings, source node names or regexes in domain selection.

### 11.2 Resolve before destructive folding

After existing protected pre-fold policies complete, inventory all relevant Q/DQ requests and existing authoritative domains **without erasing markers**. Traverse graph dependencies, not the ordering of independent Q/DQ users. A request attached to a layout result cannot establish a conflicting actual layout domain before a known source anchor is considered.

Recommended algorithm:

1. Identify explicit quantizer boundaries, protected float islands, non-transport producers and transport components. Record use sites including graph outputs and repeated operands. Validate Q/DQ parameter agreement as today; mismatched DQ must not retarget a shared Q.
2. Establish source anchors from existing producer domains and direct producer Q/DQ decisions. Preserve current valid producer and graph-input ABI choices. Resolve the reproduced unique direct-source anchor (.5) before considering downstream reshape requests (.125), in either statement order.
3. Infer unassigned transport domains using common forward/inverse mapping rules. Backward inference may fill an unassigned producer only when requirements are compatible and no established boundary is crossed. Never mutate an established shared producer to satisfy a consumer.
4. Compare each requested result with the mapped actual domain. Equal domain and no clipping obligation permits removing the redundant marker. A different per-tensor affine request requires an explicit conversion after the transport result (or a proven-equivalent existing width optimization). Preserve Q/DQ sites until that conversion is materialized. A repeated input connection can share its conversion within the same consumer; no global retargeting.
5. Concat uses its existing coherent policy: established requested output has priority; equal inputs may concatenate in their common domain then convert once; distinct inputs convert only differing connections to the destination. Preserve the existing fallback selection for missing output domains, including symmetric INT16 max-scale inference, unless a separately justified compatibility change is approved.
6. Unsupported remapping or insufficient provenance produces a diagnostic before destructive lowering. Per-channel affine transfer must have an explicit axis/vector mapping proof; do not broaden current support by copying metadata. Reuse MX block checks. Retain the supported pre-fold MX/affine policy when explicit conversion is necessary before a layout that would regroup blocks.
7. Materialize the planned graph, update replacement/signature hooks, and lower Q/DQ according to that plan. Emit final actual transport domains. Validate every planned edge and quantizer arguments/metadata agreement.

**Ambiguous roots:** this task does not redefine producer/input quantization when several incompatible direct requests lack a unique existing anchor. Preserve supported existing anchor decisions and explicit boundaries. Do not invent a “largest scale wins” or node-name tie breaker. If the resolver cannot prove a representation under the existing NPU folding policy, reject with the conflicting sites/domains rather than silently choosing a grid or falling back to float. Inventory existing fanout tests before narrowing any previously supported path; unresolved handling is an implementation-time gate, not permission to silently change ABI. The confirmed unique-anchor case is not ambiguous and must be fixed.

A pure planning object is useful to avoid partial mutation on errors; it need not be a general solver framework. Bound inference work with a monotone worklist: assignments become known once, conflicts become explicit boundaries, and there is no alternating overwrite of the same node.

### 11.3 Shared rules and final proof

Start with current supported operations, using exact ATen targets/schema and shape metadata. Rules return a mapped domain, a conversion obligation, or an explicit unsupported reason. They distinguish data operands from shape/index operands, tuple split results, zero padding and MX membership. Arithmetic rules are deliberately separate.

Run a strict read-only transport validator at the end of `_prepare_exported_program`, after all arithmetic/clamp/bias/constant rewrites. It checks complete domains, mapped input/output equality for code-copy operations, all concat connections, and explicit conversion argument/metadata agreement. It should diagnose source and destination node/edge, formats, scales/ZPs/axes, and required action. Presence warnings remain a different tool; float islands and semantic index tensors remain legitimate.

The final graph carries storage semantics even when FX `meta['val']` is float or quantize meta kernels cannot execute the folded graph. Do not validate final dtype by simply comparing FX value dtype to Circle type. The serializer consumes assignments and existing operator guards; it must not infer missing transport grids independently.

O1 can rewrite the serialized graph, so mandatory tests inspect the saved, reloaded O1 artifact as well as O0. A narrow artifact-domain assertion helper is enough for initial coverage; broadening public `CircleDocument.verify` into backend semantic verification is outside this design. If a production artifact check is added, make it an explicit semantic check with its own contract, not a new undocumented meaning of structural verification.

### 11.4 Phase scheduling and boundaries

Keep pre-fold protected-policy scheduling unchanged. Replace the transport responsibilities currently spread through fold/forward/backward/dtype insertion with the resolver and its lowering. Non-transport weight, clamp, constant and bias responsibilities retain explicit order. Retain the ephemeral request/effect/assignment plan until final validation; late passes that change transport edges must update or invalidate affected entries and preserve the quantizer-effect provenance needed for re-resolution. Re-resolve those regions before final validation; never reconstruct clipping obligations from final `QuantParam` alone or re-enter the original pre-fold policy manager after provenance is gone. New passes must report modifications truthfully and be idempotent.

No wrapper changes are required for Llama/Qwen/Gemma adoption: their frozen marker requests feed the common resolver. Future families register wrappers/configs for their real operations; a new backend transport target needs one shared rule and tests, not four pass-specific operator lists. This phase does not validate cross-file cache bundle equality (candidate 3).

## 12. Alternatives considered

| Design | Ownership / complexity | Correctness and ordering | Compatibility, tests, extension, migration |
|---|---|---|---|
| **Recommended: request-aware transport resolver and shared rules** | One owner for inference, conversion decisions and actual transport domains; moderate/large integration, limited operator scope | Removes folding/propagation cycle; complete request inventory avoids sibling-order bug; final validator catches late drift | Preserve wrapper and valid ABI contracts. Strong CPU artifact oracle. New target adds one rule. Migrate six slices and remove duplicate paths. |
| A. Extend dtype legalizer to compare full domains for reshape/permute, add final validator | Smaller; folding/inference still have several writers. Useful containment fix inside an early slice if it is actually correct and temporary | Repairs reproduced affine mismatch after folding, but lost marker provenance makes narrow clipping, shared uses and MX decisions harder; more target handlers can drift again | Lower initial migration cost, good targeted tests. Leaves recurring architecture problem; not a complete implementation of this report. |
| B. Retain every explicit Q/DQ until Circle serialization and let visitors lower them | Quantizer boundaries have clear syntactic owners; substantially larger serializer/ABI change | Avoids destructive early fold decisions; transport metadata still needs code-domain proof. Risk of float intermediates and redundant boundaries, especially backend-required quantized ops | Could be robust with a typed quantized graph representation, but high migration cost, many visitors and native dtype assumptions change; more compilation/performance risk than needed. Testable on CPU, broader unsupported operator surface. |
| C. Make wrappers enforce one observer/grid per layout/concat region | Superficially small generic exporter change, but pushes backend transport rules into every family | Removes some conflicts by changing calibration, cannot fix arbitrary user modules or independent requested grids; semantic model differences become coupled | Breaks explicit overrides/frozen numerics and duplicates ownership in future models. Gemma inherited RoPE is a valid local policy, not a universal backend solution. Reject. |

Reordering passes or reverse iteration alone is not an alternative architecture: it changes which request wins without proving transport semantics. The recommended design is the smallest coherent ownership change, not the smallest text patch.

## 13. Compatibility and migration policy

Do not version public YAML/API/checkpoint interfaces for private planning metadata. Preserve existing flags, artifact names and valid stage contracts. Migrate default and opt-in modes together; no forever “legacy transport” switch or family exception. A short-lived internal dual-check during development is acceptable, but final conversion must have one authoritative route.

Existing incorrect artifacts are not repaired by loading; regenerate from frozen checkpoints. The confirmed artifact's external input/output domains remain unchanged while executable topology changes. Unsupported per-channel/MX transfer remains explicit rejection rather than newly guessed semantics. Preserve exact grids and clipping, not private helper signatures or whole-graph Quantize counts.

## 14. Detailed implementation slices

Each slice must pass its focused checks and leave the repository usable. File names for new private modules are proposed; nearby existing owners may be extended instead if the same single-owner boundary is retained.

| Slice | Objective and affected files/symbols | API/ownership change and deletion | Tests and actual artifacts | Dependencies / rollback |
|---|---|---|---|---|
| **1. Pin the contract and centralize pure rules** | `serialize/quant_param.py` DTO adapters; `quantization/passes/mx_qparam.py`; proposed `transport_domains.py`; tests under `test/quantization/passes/` | Private immutable domain/request types; exact domain equality and mapping/clipping distinction. No public format changes. Use current behavior for still-unmigrated callers. | Unit tests finite scales, axis normalization, equality excluding min/max, full/narrow range distinction, affine/MX supported and nearby rejected mappings. Add passing harness coverage for known-correct direct-first artifact. The actual failing-order regression lands with slice 2; do not add a permanent broken-behavior assertion or xfail. | Independent; rule introduction can roll back without graph change. No hidden broadening of supported schemes. |
| **2. Resolve the proven branch conflict end to end** | Proposed `resolve_transport_domains.py`; `FoldQuantOps.call`, its view walker; `_prepare_exported_program`; both propagators; reshape/permute handlers | Inventory request sites before destructive fold; shared rules own reshape/permute domain decisions. Fold consumes decisions for migrated targets. Remove those targets' duplicate view inference, forward/backward propagation branches and dtype-only paths in the same commit. | Both statement orders × O0/O1 saved/reloaded native code/dequant checks; same-grid no redundant Q; differing ZP, width direction, source outputs and shared users; saturation tests. For the known case assert .5 input, .125 first output and explicit conversion. | Slice 1. Correctness slice must include enabled final checking for migrated targets. Rollback together with its pipeline hook; never leave two active authorities. |
| **3. Migrate remaining transport and concat** | Fold `_inherit_qparam_from_view_chain`; forward/backward propagation transport branches; `_cat_handler`; split/MX helpers; node creation helpers | Resolver owns slice/expand/split/PAD/cat assignments and adapters. Delete private fold walker when last caller migrates. Remove old transport cases from propagators and dtype handler map; retain unrelated neg/maxpool/arithmetic behavior under explicit owners. | Existing PAD/split/concat artifact regressions, repeated input reuse, unused split slots, graph output aliases, nonzero PAD rejection, mixed/unassigned cases. Run full quantization pass tests. | Slice 2; preserve current concat output selection and protection semantics. Roll back by target group if needed; do not retain a permanent legacy mode. |
| **4. Integrate policy boundaries and strict final validation** | `_prepare_exported_program`; new read-only validator using shared rules; `LegalizeQuantizedClamp`, bias/constant/weight passes' integration; Quantize visitor guards | Final graph must satisfy transport constraints after late rewrites. Migrate/remove private Quantize retarget logic where superseded; prohibit silent input-domain rewrites. Keep pre-fold policies distinct and arithmetic dtype adaptation separate. | Failure injection: deliberately inconsistent FX domain, Q args vs metadata, missing mapping, mismatched DQ, sequential saturation, protected embedding, narrow INT16 clipping, MX layout remap/regroup. O0/O1 artifacts for each supported conversion direction. Check fixed-point termination/idempotence. | Slices 2–3. Diagnostics land with enabled checks, not a warning-only gate. Roll back validator and owning new transformations together if a supported case exposes an unresolved rule. |
| **5. Prove family and stage compatibility** | Wrapper frozen-state tests; `recipes/debug/wrapper_smoke` cases; `recipes/export/{llama,qwen3_vl,gemma4}.py` callers; relevant static adapters/tests | Callers use common converter; no independent qparam copying to compensate. Preserve source state during successful/failed export. Replace implementation-coupled pass tests with contract tests; preserve actual frozen/lifecycle assertions. | Tiny deterministic Llama/Qwen/Gemma prepare/calibrate/convert, state reload, prefill/decode and cache/no-cache, per-layer and representative full adapter export. Inspect saved Circle tensor contracts on hidden/RoPE/cache edges. Native transport subfixtures plus fake parity for quantized arithmetic. | Slice 4. No pretrained assets required. Any family-specific observer redesign is separate work; a family regression blocks rollout rather than justifying a special exporter branch. |
| **6. Finish removal, docs and regression gates** | Delete retired helper/import paths; update `docs/design.md`, WrapQ README as needed, export/debug guide, affected CLI config explanations only if their description changes | One route for transport ownership; document requested vs final domains and unsupported diagnostics. No public flag changes expected. | Full non-model `./ccex test`, focused version support smoke, format/static checks; bytes and direct-file O1 equivalence; no retained generated artifacts. Verify no old ownership call sites remain with `rg`. | All earlier slices. Rollback is coherent commits, not long-term dual implementation. Target backend compile smoke optional when available, explicitly distinct from acceptance proof. |

Tests to replace rather than mechanically preserve: `SingleOpPropagateQParamForwardTest`/backward base tests that assert which pass writes metadata; private `_retarget_affine_per_tensor_quantize` topology expectations when that path is removed; whole-wrapper aggregate Q counts when unrelated legal conversions change. Keep or strengthen behavioral assertions: established source domains, explicit output grids, sequential clipping, matching/mismatched DQ, native codes and frozen checkpoints. Narrow same-grid assertions remain valuable: no gratuitous adapter on a proven equal-domain edge.

Obsolete code to remove by completion: the fold private source-discovery walker, migrated transport lists/branches in both propagators, reshape/permute dtype-only handlers, duplicate concat domain comparison/adapter ownership, and any unused private retarget helper after callers migrate. Do not delete arithmetic handlers, maxpool fallback, neg semantics, MX mapping proofs, CPU embedding protection or clipping flags merely because their code is nearby.

## 15. Validation matrix

Every row below is CPU-capable and requires **no external model assets** unless explicitly stated. Random models use fixed seeds and existing synthetic fixtures. Native code checks use exact integer equality; floating tolerances must come from the existing operation contract, not be enlarged to accept a regression.

| Validation / property proved | Smallest fixture and expected result | Execution / artifact requirement |
|---|---|---|
| Confirmed independent-branch regression | Four-element module in §17; both statement orders preserve .5 input/.125 output and emit necessary Q | O0/O1 save, reload, inspect all data tensor scales/ZPs/dtypes, exact native codes and dequantization |
| Scale/ZP equality is stronger than dtype | Same fixture with distinct ZP, then equal grids; conversion in first case, none in equal case | Pure domain tests plus actual Circle; preserve unrelated consumers |
| Rounding and saturation cannot be merged | Existing split/concat saturation fixture and shared Q integer outputs; preserve both sequential round/clamp steps | Independent formula expected codes, native transport+Q, fake reference separately; avoid ties for core assertions, label tie-specific tests |
| Shared/repeated edges and graph aliases | One producer, two consumers, repeated concat operand, direct input/output aliases | Only conflicting edge converted, repeated edge reused, other codes unchanged; inspect artifact I/O identities/order |
| Transport closure | Reshape/permute/slice/expand/split/zero PAD chains with one established source and downstream request; unused split slot | Each code-copy relation consistent, explicit Q at changed grid; O0/O1 artifact inspection and native execution |
| Unsupported nearby paths | Nonzero PAD or unsupported affine channel reshape; missing shape/invalid axis; conflicting protected float island | Explicit rejection or preserved documented supported path, never metadata copy that asserts unsupported legality |
| MX domain correctness | Tiny 32/64-element aligned head split/merge, axis permute, then nonaligned regroup | Supported remap retains axis/block membership; invalid regroup errors. Inspect MX tensor type/axis and Q topology. Native MX execution only where runtime supports; no integer-backend claim |
| Opt-in policy isolation | Tiny MX->layout->INT16 fixture and explicit embedding fixture with each compile flag on/off | Existing policy behavior retained, no policy replay after folding; inspect actual clipping and Q/DQ/QUANTIZE topology |
| Lifecycle / imports | Tiny Linear and family attention prepare, manual and runner calibration, convert, reload; locked GPTQ weight grid | No export mutation/recalibration; final frozen qparams/flags identical; corresponding real Circle constants/contracts checked |
| Family attention compatibility | Existing tiny fixtures, e.g. hidden 8, 2 query/1 KV heads, head dim 4 for affine paths; separate MX aligned fixture | Llama/Qwen/Gemma prefill and chained decode, cache on/off; frozen state restored; preserve family-specific RoPE/normalization and observers |
| Static runtime ABI and per-layer export | One decoder layer, batch 1, prefill 2, decode 1, capacity 8; Gemma shared/sliding fixture with supported profile | Save/reload decoder artifacts; compare I/O order, roles, dtype/qparams/shapes; execute cache composition in fake reference and inspect transport edges. Same-site storage equality, not arbitrary adjacent hidden grids |
| Representative wrapper/full adapter export | Existing tiny Qwen text/vision/full-prefill and Gemma text-logits smoke; Llama decoder/head | Frozen-state and profile preservation on success/error; numerical parity under documented reference limits; actual Circle inspection, not mocked conversion |
| Invalid final state is caught | Mutate a transport output's qparams in an otherwise valid FX graph | Strict pre-serialization error identifies edge; presence checker alone is not the oracle. Serialize a deliberately bad tiny artifact in test helper only to prove checker assertions detect it |
| O1 and APIs | Same four-element graph through bytes and direct-file APIs, default optimization and O0 control | Reloaded tensor contracts and outputs agree; O1 cannot remove a required conversion or invent rescaling |
| Infrastructure | Focused suites then full non-model suite, formatter/static analysis | `./ccex test`; `./ccex format --no-apply-patches`; run oldest supported Torch smoke in CI. No need to run large models |
| Target compiler/device (optional follow-up) | Tiny INT16 and UINT8 rescale artifacts; existing MX/INT16 Linear | External backend required; report compile and execution independently. Known historical UINT8 same-dtype compiler limit is not permission to export an invalid graph |

Executed evidence in this investigation: four primary saved-artifact probes, the six-case transport probe (four additional bad artifacts, one explicit split rejection, one correct concat artifact), 24 focused pass regression tests (all passed), another focused domain-export discovery (9 passed; overlapping coverage), and 16 Gemma RoPE inheritance tests (all passed, including actual O0/O1 saved artifacts). Existing test warnings about missing qparams and an MX indexing deprecation were observed; they were not hidden. No full suite/format run is claimed for this documentation-only task.

## 16. Risks and open assumptions

**Confirmed facts:** the latest-main sibling-order bug; all four inspected artifacts' domains/topology; native/fake difference; passing existing focused regressions; repeated local domain fixes; current source ownership and family calibration differences.

**Compatibility risks:** preserving an invalid output by metadata-only overwrite would conceal the bug. Correct insertion can change topology and expose a target compiler's unsupported rescale. Do not preserve invalid artifacts for backend convenience. Valid I/O domains must remain stable; ambiguous unanchored roots need explicit handling and regression inventory before implementation approval. Explicit quantization clipping is richer than `QuantParam` equality.

**Export risks:** generic rules must not confuse FX float intermediates with final Circle storage types, tuple bookkeeping with tensor results, or a request with assignment. Serializer scale precision is float32; canonicalization must not turn tolerance-based approximate grids into “equal.” Actual saved artifacts, including O1, are mandatory proof.

**Migration risks:** changing all pass owners at once can strand weight/bias/clamp interactions; slices must remove migrated writers together and preserve the pre-fold phase boundary. Truthful `modified` reporting needs a terminating idempotent schedule. Checkpoint state contains frozen observer semantics, not new transient analysis state.

**Coverage gaps:** this investigation does not establish all arithmetic numerical parity, bit-exact NPU behavior, complete model quality, or every per-channel/MX combination. Existing local metadata tests mostly exercise annotated source-before-view cases. Fake-quant numerical checks can mask code-copy ABI mistakes; structural verify intentionally has a narrower contract.

**Performance:** extra necessary Q means real rescale work; preserve same-grid elimination and repeated-operand reuse. Avoid per-node rescans/deep copies of the whole graph or model tensors. Worklist planning should scale with transport edges; quantify planner time on a representative exported graph during implementation, without requiring huge model assets for correctness acceptance. Retaining marker metadata temporarily must not retain calibration tensors or clone weights.

**Open implementation-time confirmations:**

1. Inventory independent incompatible direct-source quantizers with no unique anchor; decide representability under the existing input folding policy without silently changing I/O ABI. This does not block the uniquely anchored regression fix.
2. Confirm the minimal affine per-channel mappings currently supported end to end; reject unproven mappings rather than enlarging scope.
3. Audit late `QParamSafeConstPropPass`/clamp/bias rewrites for new transport edges and exactly where final resolution/validation must rerun.
4. Verify narrow-range obligations survive every existing pre-fold policy and shared-Q consumer pattern; broad same-grid folding is insufficient.
5. Confirm float32 serialization canonicalization versus exact Python scale comparisons across all supported Torch families; preserve real grid distinctions.
6. Check whether implementation can replace private retargeting entirely or needs a proven request rewrite inside the resolver. There must be one owner either way.
7. Compiler support/performance for newly explicit conversions is unmeasured here. CPU structural/native transport acceptance does not imply device deployment support.

## 17. Relevant files, symbols, tests, and commits

All source references describe Samsung `72df279`, not the delivery checkout's older source. Line references are starting points, not stable APIs.

- `tico/quantization/wrapq/quantizer.py:47`, `lifecycle.py:276`, `wrappers/quant_module_base.py` (`QuantModuleBase._fq`), `observers/affine_base.py:589`: prepare/observation/freeze/fake-quant chain. `recipes/qparams.py`: locked GPTQ handoff.
- `tico/passes/decompose_fake_quantize.py`, `decompose_fake_quantize_tensor_qparams.py`: Q/DQ creation and enable/range contracts.
- `tico/quantization/passes/fold_quant_ops.py:58` and `:291`: private inference and graph-order folding; `propagate_qparam_forward.py:76`, `propagate_qparam_backward.py:51`: overlapping writers and private Q retargeting.
- `tico/quantization/passes/insert_quantize_on_dtype_mismatch.py` (`_same_domain`, `_cat_handler`), `:386`/`:416` (permute/reshape): full-domain versus dtype-only behavior.
- `tico/quantization/passes/mx_qparam.py`; `preserve_embedding_quantization.py`, `move_affine_quantize_before_layout.py`, `legalize_mx_affine_domains.py`: preserve their distinct policy boundaries.
- `tico/utils/convert.py:334`: pre-fold/folded phase scheduling; `tico/quantization/wrapq/utils/check_missing_qparam.py:80`: presence-only warning.
- `tico/serialize/quant_param.py`; `circle_graph.py:150`; `operators/op_{reshape,permute,quantize_per_tensor,dequantize_per_tensor,split_with_sizes}.py`: metadata-to-ABI path and existing visitor guards.
- `tico/circle/runtime/kernels/shape_ops.py:63`, `kernels/__init__.py:34`, `executor.py`: native copy and fake real-value semantics; `tico/circle/README.md` verification and quantized-mode contracts.
- `test/quantization/passes/test_{shared_requantizer_export,split_concat_domain_export,pad_domain_export,concat_domain_legalization,quantize_per_tensor_retarget,propagate_quant_param,propagate_qparam_backward,insert_quantize_on_dtype_mismatch,mx_qparam,mx_axis_export}.py`.
- `test/quantization/wrapq/test_frozen_state_export.py` (locate with `rg --files` if moved); `test/quantization/wrapq/wrappers/gemma4/test_rope_domain_inheritance.py`; tiny Qwen/Gemma/Llama recipe smoke/export and static cache tests.
- Family wrappers under `tico/quantization/wrapq/wrappers/{llama,qwen_vl,gemma4}/`; recipe export family helpers and `gemma4_text_pipeline.py`; `recipes/runtime/llama.py` and `export/llama_bundle.py` for non-selected ABI candidate.
- Principal commits: full hashes in §5.3; cache/model policy history in §3 and §6.

### Reproducible probe source

Save the following outside the repository as `/tmp/tico_domain_probe.py`; artifacts are temporary and automatically deleted. The assertion deliberately characterizes the **current broken baseline**; the future regression test must require correct native codes for both orders.

```python
import tempfile
from pathlib import Path

import numpy as np
import torch
import tico
from tico.circle import CircleDocument
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode


class Branches(torch.nn.Module):
    def __init__(self, direct_first=False):
        super().__init__()
        self.direct_first = direct_first

    def forward(self, x):
        if self.direct_first:
            b = torch.fake_quantize_per_tensor_affine(x, 0.5, 128, 0, 255)
            a = torch.fake_quantize_per_tensor_affine(x.reshape(2, 2), 0.125, 128, 0, 255)
        else:
            a = torch.fake_quantize_per_tensor_affine(x.reshape(2, 2), 0.125, 128, 0, 255)
            b = torch.fake_quantize_per_tensor_affine(x, 0.5, 128, 0, 255)
        return a, b


sample = torch.tensor([[-1.0, -0.5, 0.5, 1.0]])
input_codes = np.array([[126, 127, 129, 130]], dtype=np.uint8)
expected_codes = np.array([[120, 124], [132, 136]], dtype=np.uint8)
expected_real = np.array([[-1.0, -0.5], [0.5, 1.0]], dtype=np.float32)
for direct_first in (False, True):
    for optimize in (False, True):
        model = Branches(direct_first).eval()
        converted = tico.convert(
            model, (sample,), config=tico.CompileConfigV1(circle_optimize=optimize)
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "probe.circle"
            converted.save(path)
            document = CircleDocument.load(path)
            document.verify(raise_on_error=True)
            runtime = CircleReferenceRuntime(document)
        program = runtime.program
        native = runtime.run([input_codes], mode=ExecutionMode.NATIVE).outputs[0]
        fake = runtime.run([sample.numpy()], mode=ExecutionMode.FAKE_QUANTIZE).outputs[0]
        q = program.tensor(program.outputs[0]).quantization
        real = (native.astype(np.float32) - q.zero_point[0]) * q.scale[0]
        np.testing.assert_array_equal(model(sample)[0].numpy(), expected_real)
        np.testing.assert_array_equal(fake, expected_real)
        assert np.array_equal(native, expected_codes) == direct_first
        print(direct_first, optimize, [op.name for op in program.operators])
        print([(t.index, t.contract.quantization) for t in program.tensors])
        print(native.tolist(), real.tolist())
```

### Broader transport probe source

Save this additional investigation-only probe as `/tmp/tico_layout_sibling_probe.py`. It reports failures and rejected exports rather than treating exit zero as correctness success. It uses default O1, the same representable input and explicit native mode. The primary probe above remains the required exact regression oracle.

```python
import tempfile
from pathlib import Path
import torch, numpy as np, tico
from tico.circle import CircleDocument
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode
class M(torch.nn.Module):
 def __init__(self, kind): super().__init__(); self.kind=kind
 def forward(self,x):
  if self.kind=='permute': a=x.permute(1,0)
  elif self.kind=='slice': a=x[:, :2]
  elif self.kind=='expand': a=x.expand(2,4)
  elif self.kind=='pad': a=torch.nn.functional.pad(x,(1,1))
  elif self.kind=='split': a=torch.split(x,2,dim=1)[0]
  elif self.kind=='cat': a=torch.cat((x,x),dim=1)
  a=torch.fake_quantize_per_tensor_affine(a,.125,128,0,255)
  b=torch.fake_quantize_per_tensor_affine(x,.5,128,0,255)
  return a,b
x=torch.tensor([[-1.,-.5,.5,1.]])
for kind in ['permute','slice','expand','pad','split','cat']:
 m=M(kind).eval()
 try: c=tico.convert(m,(x,))
 except Exception as exc:
  print(kind, 'REJECTED', type(exc).__name__, str(exc)); continue
 with tempfile.TemporaryDirectory() as d:
  p=Path(d)/'p.circle';c.save(p);doc=CircleDocument.load(p);doc.verify(raise_on_error=True);r=CircleReferenceRuntime(doc)
 out=r.run([np.array([[126,127,129,130]],dtype=np.uint8)],mode=ExecutionMode.NATIVE).outputs[0]
 t=r.program.tensor(r.program.outputs[0]);q=t.quantization; real=(out.astype(np.float32)-q.zero_point[0])*q.scale[0]
 expected=m(x)[0].numpy()
 print(kind, [o.name for o in r.program.operators], 'native parity',np.array_equal(real,expected),'actual',real.tolist(),'expected',expected.tolist())
```

### Exact commands and experiment ledger

Commands below were run against the named paths. Routine `rg`, `sed`, `cat` inspections covered the files above; the critical reproducibility commands are complete. No temporary probe or generated Circle was left in the repository.

```sh
cd /workspace/TICO
git status --short
git branch --show-current
git rev-parse HEAD
git remote -v
git branch -av
git ls-remote https://github.com/Samsung/TICO.git refs/heads/main
git ls-remote origin refs/heads/main
git fetch https://github.com/Samsung/TICO.git main
git log -1 --format=fuller FETCH_HEAD
git log --oneline HEAD..FETCH_HEAD
git worktree add --detach /tmp/tico-investigation-main FETCH_HEAD

cd /tmp/tico-investigation-main
git log --all --oneline --grep='qparam\|Softmax\|softmax\|ownership\|freeze\|frozen\|domain' -65
git log -6 --oneline -- tico/quantization/passes/fold_quant_ops.py
git log -5 --oneline -- tico/quantization/passes/propagate_qparam_backward.py
git show --stat 54411f0
git show --stat 1d8f298
git blame -L 380,475 tico/quantization/passes/insert_quantize_on_dtype_mismatch.py
git blame -L 102,125 tico/quantization/passes/propagate_qparam_forward.py
rg -n 'TODO|FIXME|workaround|deprecated' tico/quantization/wrapq tico/passes tico/quantization/recipes/export tico/serialize

PYTHONPATH=/tmp/tico-investigation-main /workspace/TICO/.venv/bin/python /tmp/tico_domain_probe.py
PYTHONPATH=/tmp/tico-investigation-main /workspace/TICO/.venv/bin/python /tmp/tico_layout_sibling_probe.py
PYTHONPATH=/tmp/tico-investigation-main /workspace/TICO/.venv/bin/python -m unittest -v test.quantization.passes.test_shared_requantizer_export test.quantization.passes.test_split_concat_domain_export test.quantization.passes.test_pad_domain_export test.quantization.passes.test_concat_domain_legalization
PYTHONPATH=/tmp/tico-investigation-main /workspace/TICO/.venv/bin/python -m unittest discover -s test/quantization/passes -p 'test_*domain_export.py'
PYTHONPATH=/tmp/tico-investigation-main /workspace/TICO/.venv/bin/python -m unittest test.quantization.wrapq.wrappers.gemma4.test_rope_domain_inheritance -q
```

Outcomes: primary probe reproduced §5 four cases; broader probe reproduced four additional invalid transports, split rejection and correct concat; 24 tests in 25.764s OK; overlapping discovery 9 in 12.559s OK; Gemma 16 in 56.339s OK. A separate temporary tiny Llama prefill/freeze/decode experiment for candidate 2 confirmed the late channel-extent error; this supports ranking, not the selected regression's acceptance oracle. No performance or backend validation claim follows from these timings.

Final review criteria: the maintenance case rests on an actual saved-artifact error and repeated fixes; the implementer has a unique owner, migration/deletion list, external contracts, rejection boundaries, and independent code-level oracle. Ambiguous-root and unsupported-scheme assumptions are deliberately visible rather than hidden behind a generic abstraction.

## Implementation record — 2026-12-12

### Preflight and implementation baseline

Implementation uses Samsung `main` at
`72df279eac31a23820f8d1ef561d185f175ff7eb`, the exact investigated revision.
Branch `work` was fast-forwarded from `2d60d4c` to this revision, preserving the
approved untracked investigation report. Preflight found no architectural drift:
the old fold walker, duplicate propagation ownership, dtype-only layout handlers,
separate pre-fold manager, frozen wrapper requests and saved-artifact failure
matched the report. The existing Python 3.12 / Torch 2.13 CPU environment remained
usable, and `pip check` was clean. At validation completion, implementation changes
were uncommitted; no commit, push or external backend deployment had been performed.

### Final architecture and ownership

| Responsibility | Implemented owner and behavior |
|---|---|
| Frozen model requests | Existing wrapper observers and lifecycle; no family observer placement or calibration redesign |
| Exact storage-domain comparison and mapping | `tico/quantization/passes/transport_domains.py`: immutable `TensorDomain` snapshots, exact equality excluding observer statistics, and shared affine/channel/MX transport rules |
| Request inventory, source anchoring, reconciliation and Q/DQ lowering | `ResolveTransportDomains` in `resolve_transport_domains.py`; request domain and executable effect remain distinct |
| Constant source facts and encoding | `RemoveWeightDequantOp` validates real constant storage and DQ agreements; `QParamSafeConstPropPass` owns evaluated constant transformations and explicit float-to-affine encoding. Neither may choose a runtime consumer grid |
| Final proof | Read-only `validate_transport_domains`, checking complete mapped connections, Quantize argument/destination agreement and actual affine constant storage before serialization |
| Residual arithmetic propagation | `PropagateQParamForward` only supplies INT16 negation and custom MaxPool fallbacks; it preserves established outputs |
| Arithmetic dtype compatibility | `InsertQuantizeOnDtypeMismatch` retains Linear/Add/Mul/BMM/ReLU behavior, including native MXINT8-input Linear → INT16 output |
| Late rewrite integration | `_prepare_exported_program` runs an unconditional resolver refresh after the quantization manager, under the graph-signature replacement hook, followed by strict transport validation |
| Circle storage semantics | Serializer consumes resolved assignments and existing operator guards; FX value dtype remains an intermediate representation detail |

The resolver inventories all matching Q/DQ requests before lowering any of them.
Direct producer anchors are established before transport demands are resolved,
so a layout request cannot claim an independently anchored shared input through
statement order. Incompatible requests reaching an unanchored source reject
explicitly. Transport copies use their proven source domains; different supported
destinations retain or receive explicit conversions. Existing quantizer scales,
zero points and executable rounding/clipping boundaries are not merged or
retargeted to satisfy another consumer.

`FoldQuantOps`, its private transport-discovery walker, and
`PropagateQParamBackward` have been removed. The forward pass's scoped transport
branches/operator list, the dtype pass's concat/reshape/permute handlers, duplicate
domain comparison, pre-input adapter helper and private Quantize retarget route
have also been removed. There is one resolving route, with no model-family escape
path, permanent legacy option or parallel transport writer.

### Completed implementation slices

| Slice | Implemented change and acceptance evidence |
|---|---|
| 1. Shared rules and contract | Added pure domain comparison/mapping and independent final validation; `test_transport_domains.py` covers exact comparison, read-only checks, affine/channel/MX mappings and nearby rejected cases |
| 2. Proven sibling conflict | Added complete request inventory, direct anchors and explicit conversion reconciliation; saved-artifact regressions cover both statement orders, source/output contracts and O0/O1 |
| 3. Remaining transport and concat | Migrated slice/expand/split/PAD/concat into the same resolver and removed old transport owners; existing artifact and repeated/shared-connection tests now exercise the resolving owner |
| 4. Policy and final proof | Kept pre-fold policy scheduling separate; added unconditional late refresh, strict final validation, narrow-range and unsupported-DQ checks, idempotence and late-rewrite coverage |
| 5. Family and staged compatibility | Migrated affected callers/tests without changing wrapper calibration semantics; validation includes tiny family, frozen-state, static prefill/decode/cache and export coverage recorded in the ledger below |
| 6. Removal and documentation | Removed retired files/helpers/callers and updated `docs/design.md` plus the CPU embedding guide; format/static/full-suite results are recorded in the final validation ledger |

### Resolved implementation-time policy questions

- **Late writes and effects:** the audit found non-reporting writes in base
  constant propagation and `QuantizeBias`; constant evaluation can replace a
  placeholder and invalidate an earlier node-based plan. The quantization-safe
  constant owner now reports actual materialization changes truthfully. The unconditional
  refresh rebuilds assignments from the live graph. Surviving explicit Quantize
  arguments retain executable range/format/rounding information, and preserved
  clipping obligations retain their marker. The refresh does not reconstruct
  those effects from `QuantParam`, replay calibration, or rerun the original
  pre-fold policy manager. The replacement hook keeps graph signatures aligned.
- **Late identities:** transient matched-marker identities survive resolver
  replays. When constant materialization later proves an affine Quantize on a
  live transport result is an exact same-grid identity, the resolver removes
  it without deleting float or clipping boundaries. Protected embedding
  topology/native-oracle regressions keep their original strict assertions.
- **Unanchored sources:** incompatible affine demands reject rather than choose
  a consumer's grid. An unanchored marker-derived MX request keeps the real float
  input/layout and its explicit MX Quantize; it does not invent source shared
  exponent blocks. A bare assigned domain with no provable source or explicit
  conversion rejects instead of silently discarding that assignment.
- **Channels and MX:** per-channel transfer requires proof of the existing
  channel partition. Unsupported scale-vector slicing/extension or regrouping
  rejects. MX mapping retains existing axis/block proofs. No scale averaging,
  approximate equality or float32 canonicalization merges Python request effects.
- **Narrow INT16:** both raw Quantize and paired Q/DQ forms preserve the
  `[-32767,32767]` endpoint-clipping obligation even when their tensor grid equals
  a full-range INT16 grid. Artifact checks cover the resulting clamp contract.
- **Validation before erasure:** default affine Quantize arguments are checked
  against storage dtype and range before folding. A range `[0,255]` with INT16
  storage and negative scales reject before the marker or source proof disappears.
- **Explicit DQ dtype:** a matching per-tensor Q/DQ request with explicit
  Dequantize `out_dtype` rejects with a diagnostic; lowering never silently drops
  that requested dtype conversion.

### Constant materialization and unresolved boundaries

The resolver owns domains and conversions for **live** scoped transport.
`QParamSafeConstPropPass` retains its distinct constant evaluation and coupled
payload/qparam transformation, including existing channel-vector slicing. Its
callback runs only after actual constant evaluation, then its result becomes a
new constant placeholder. It cannot select a runtime consumer grid or retarget
its quantizer.

Final review reproduced and fixed a concrete interaction: a per-channel constant
weight DQ, optionally followed by permute, then per-tensor fake quantization could
lose its requested output grid if inference guessed across the unresolved weight
DQ. Quantization syntax is now a provenance barrier even before its authoritative
domain metadata is materialized. Consumer Q remains explicit until weight removal
reveals the true source domain. O0/O1 regressions check direct and permuted forms,
actual constant axis and values, output `.125/128` grid, native codes and clipping;
source discovery and constant materialization now stabilize before the resolver
on each restart, preserving supported constant transformations.

### Source-phase ordering adjustment

A finite probe proved a remaining ordering dependency: constant per-channel
DQ -> channel slice -> per-tensor Q exported alone, but adding an unrelated
quantized Clamp caused rejection before the constant owner could slice its scale
vector. Source weight discovery and constant materialization now run before the
resolver on **every** restart. Weight eligibility is checked against actual
constant carriers before parsing, so dynamic Q/DQ and user inputs stay with the
request owner. Known source grids cannot be retargeted by a mismatching DQ.
This preserves existing constant-only semantics without broadening unsupported
runtime per-channel slicing. Permanent with/without-Clamp O0/O1 subcases prove it.

### Literal encoding and final payload proof

Broad validation exposed a metadata-only literal assignment in quantized Conv3d
lowering: FP32 zero data was declared INT16, so 72 payload bytes disagreed with a
36-byte tensor contract. The general fix inventories authoritative data through
the existing constant owner, preserves float literal regions and their float
users, and creates explicit Quantize connections to existing/requested grids.
Qparam-safe constant propagation materializes eligible float-to-affine Q from
actual integer results and destination grids; integer codes never become floating
inputs merely because FX metadata says float. Final validation compares actual
affine constant storage with declared grids, including sub-byte storage aliases;
MX physical codecs retain their separate existing policy.

New nonzero-literal/nonzero-ZP UINT8 and INT16 tests inspect O0/O1 byte counts,
integer codes and dequantized values, shared float outputs and source state.
Existing Conv3d padding coverage remains unchanged. The narrow-range SDPA test
now asserts one SDPA plus four necessary Q/MAX pairs and actual `-32767` bounds.
The full-range asymmetric SDPA control still has exactly one SDPA operator.

### Artifact regression and controlled baseline comparison

The confirmed four-element fixture now exports, in **both independent statement
orders and with O0/O1**, a UINT8 input and reshape in scale `.5`, zero point `128`,
followed by an explicit Quantize to scale `.125`, zero point `128`. The separate
direct output remains in the `.5` source domain. Saved/reloaded Circle inspection
checks the tensor dtype/qparams and required topology. Native execution on input
codes `[126,127,129,130]` yields first-output codes **`[120,124,132,136]`**, matching
the independent represented-value oracle.

A controlled run used archived production sources from the exact baseline with
the six new `TransportDomainExportTest` methods. It produced **16 failures and
2 errors across their expanded cases**, establishing that the new regressions
detect the old behavior rather than only encoding a new implementation. The same
six methods pass against the implementation. Coverage includes sibling ordering,
same-grid removal, different zero point, direct-file conversion, ambiguous roots
with output-file preservation, and sequential rounding/saturation.

### Final validation ledger

Validation below separates completed checks on implementation snapshots from the
final delivered-source rerun. Sources were edited during parallel validation;
passing an earlier run is not a claim that every later edit was covered. Existing
qparam-presence, TreeSpec and MX-indexing warnings remained visible.

| Check and evidence | Observed result and scope |
|---|---|
| A: frozen export, frozen snapshot consumers, frozen observer state (`A_frozen.log`) | **40 passed**, 106.992 s; saved artifact/lifecycle and source-state coverage |
| B: LLM/Gemma wrapper export smoke contracts (`B_wrapper_smoke.log`) | **8 passed**, 2.843 s; tiny CPU wrapper/static export contracts |
| C: Llama/Qwen/Gemma cache Circle suites (`C_cache_circle.log`) | **20 passed**, 1719.370 s; saved prefill/decode artifacts and storage/compute boundary coverage |
| D: Qwen text/vision MX export suites (`D_mx_exports_rerun.log`) | **6 passed**, 57.739 s after migrating obsolete test instrumentation; schema/target-reference checks do not establish native MX codec or NPU execution |
| Owning quantization pass discovery, earlier complete implementation snapshot (`pass-suite-final.log`) | **330 passed**, 527.143 s; this predates the delivered-source barrier check below |
| Latest isolated rules and artifact regressions | **26 rule/validator methods and 6 artifact methods passed**; the six artifact methods also passed in `tico-artifact-final32.log` in 94.984 s. Exact primary codes are `[120,124,132,136]`, with `.5` reshape and explicit `.125` Quantize in both orders/O0/O1 |
| Supported older Torch smoke (`tico-torch211-final.log`) | **32 passed**, 45.739 s. The run verified `torch==2.11.0+cpu` from `/tmp/tico-torch211/torch/__init__.py`; project `.venv` Torch 2.13 was unchanged. This is a focused compatibility check, not the complete version matrix |
| Infrastructure static-analysis tests (`tico-infrastructure-static.log`) | **2 passed**, 241.220 s, covering generated Transformers fields/signatures in the Pylint extension |
| Explicit changed/new Python file lint (`lint-final-changed.log`) | **Exit 0, no lint issues**, 760.013 s; includes untracked resolver/rules/test files, not just tracked diffs |
| Later four-file lint (`lint-final-four-rerun.log`) | **Exit 0, no lint issues**, 110.795 s using a temporary `merge_base_with = "HEAD"` configuration override with explicit paths |
| Test-inventory proof (`final-inventory-summary.json`, `post-fix-inventory-delta.json`) | **5894** discovered non-model test IDs; shard sizes `[1474,1474,1473,1473]`; the multiset union exactly matches full discovery. Recheck after then-current fixes added/removed no IDs |

The exact A–D commands logged above were run from `/workspace/TICO`:

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python -m unittest -v test.quantization.wrapq.test_frozen_state_export test.quantization.recipes.export.test_frozen_snapshot_consumers test.quantization.wrapq.observers.test_frozen_state

OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python -m unittest -v test.quantization.recipes.debug.test_llm_wrapper_smoke_export_contracts test.quantization.recipes.debug.test_gemma4_wrapper_smoke_export_contracts

OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python -m unittest -v test.quantization.wrapq.wrappers.llama.test_kv_cache_circle test.quantization.wrapq.wrappers.qwen_vl.test_kv_cache_circle test.quantization.wrapq.wrappers.gemma4.test_kv_cache_circle

OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python -m unittest -v test.quantization.wrapq.wrappers.qwen_vl.test_mx_text_export test.quantization.wrapq.wrappers.qwen_vl.test_vision_mx_export
```

Static checks used the normal all-files command, then explicit changed/new paths
so untracked Python files were included. The first command reported one UFMT
finding in `test_propagate_quant_param.py`, which was corrected; it is not recorded
as a clean all-files pass. The explicit command below completed cleanly:

```sh
PATH="$PWD/.venv/bin:$PATH" ./ccex format --no-apply-patches

.venv/bin/lintrunner --force-color --config .lintrunner.toml \
  test/quantization/passes/test_concat_domain_legalization.py \
  test/quantization/passes/test_embedding_layout_consumer_boundary.py \
  test/quantization/passes/test_embedding_shared_float_layout.py \
  test/quantization/passes/test_explicit_embedding_retarget.py \
  test/quantization/passes/test_fold_quant_ops.py \
  test/quantization/passes/test_fold_quant_ops_embedding.py \
  test/quantization/passes/test_fold_quant_ops_reshape_requant.py \
  test/quantization/passes/test_fold_quant_ops_shared_producer.py \
  test/quantization/passes/test_fold_quant_ops_view_chain.py \
  test/quantization/passes/test_insert_quantize_on_dtype_mismatch.py \
  test/quantization/passes/test_legalize_mx_affine_domains.py \
  test/quantization/passes/test_legalize_quantized_clamp.py \
  test/quantization/passes/test_move_affine_quantize_before_layout.py \
  test/quantization/passes/test_mx_qparam.py \
  test/quantization/passes/test_pad_domain_export.py \
  test/quantization/passes/test_preserve_embedding_quantization.py \
  test/quantization/passes/test_propagate_qparam_backward.py \
  test/quantization/passes/test_propagate_quant_param.py \
  test/quantization/passes/test_shared_requantizer_export.py \
  test/quantization/passes/test_split_concat_domain_export.py \
  test/quantization/passes/test_transport_domain_export.py \
  test/quantization/passes/test_transport_domains.py \
  test/quantization/wrapq/wrappers/gemma4/test_text_decoder_ple_export_boundary.py \
  test/quantization/wrapq/wrappers/qwen_vl/test_mx_text_export.py \
  test/quantization/wrapq/wrappers/qwen_vl/test_vision_mx_export.py \
  test/unit_test/passes/test_decompose_fake_quantize_tensor_qparam.py \
  tico/quantization/passes/insert_quantize_on_dtype_mismatch.py \
  tico/quantization/passes/move_affine_quantize_before_layout.py \
  tico/quantization/passes/propagate_qparam_forward.py \
  tico/quantization/passes/resolve_transport_domains.py \
  tico/quantization/passes/transport_domains.py \
  tico/quantization/wrapq/examples/nn/quantize_tied_embedding.py \
  tico/serialize/operators/op_split_with_sizes.py \
  tico/utils/convert.py
```

A later lint retry used this temporary override and exact logged invocation:

```toml
# /tmp/tico-validation/lint-override.toml
merge_base_with = "HEAD"
```

```sh
.venv/bin/lintrunner --force-color --configs .lintrunner.toml /tmp/tico-validation/lint-override.toml -- tico/quantization/passes/resolve_transport_domains.py tico/quantization/passes/transport_domains.py test/quantization/passes/test_transport_domains.py test/quantization/passes/test_fold_quant_ops_embedding.py
```

**Full matrix command and inventory:** the supported four-shard runner used
`PATH="$PWD/.venv/bin:$PATH" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` for full and shard
`./ccex test --list-tests` discovery, compared all IDs as multisets, then ran the
following command separately for shard indices `0`, `1`, `2`, `3`:

```sh
PATH="$PWD/.venv/bin:$PATH" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ./ccex test --shard-index 0 --shard-count 4 --durations 15
PATH="$PWD/.venv/bin:$PATH" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ./ccex test --shard-index 1 --shard-count 4 --durations 15
PATH="$PWD/.venv/bin:$PATH" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ./ccex test --shard-index 2 --shard-count 4 --durations 15
PATH="$PWD/.venv/bin:$PATH" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ./ccex test --shard-index 3 --shard-count 4 --durations 15
```

The frozen 5,894-case matrix completed with raw shard exits **[1,1,0,1]**.
Counts/skips were 1,474/3, 1,474/29, 1,473/8 and 1,473/10 (50 skips total).
Its seven error and two failure events were six MX marker-shape errors, one obsolete
unmatched-Q expectation, the Conv3d literal-payload regression, and the narrow
SDPA topology expectation. This is **not a clean full-suite pass**. Corrected
source reruns cover every event: owning pass discovery, unchanged Conv3d coverage,
and the complete SDPA module. Two new literal-artifact methods were added after
frozen discovery and checked separately. Raw logs and exits were preserved.
Shard test times were 1535.842, 2273.543, 1410.339 and 1176.395 seconds.
The MX errors exposed newly decomposed marker nodes without output value metadata;
the resolver now normalizes their axis using the shape-preserving source instead.
The final owning run includes all five affected methods and both subcases of the
shared-producer method that generated those six errors.

**Delivered-source barrier:** a later 330-test owning-suite run completed with
**6 failures**, 279.265 s, all in same-grid protected-embedding topology assertions.
It was not a passing repeat of the earlier 330-test run. Root investigation
identified missing retained-marker provenance and corrected it; the immediate
focused protected-marker check passed **2 tests**, 6.942 s. Final delivered-source
suite results after that correction remain separate:

The final source-phase order was then checked separately. All commands below
ran on CPU without external model assets, with `OMP_NUM_THREADS=1` and
`MKL_NUM_THREADS=1`. Exit status was **0** for each completed acceptance run.
Comment-only cleanup after these runs did not change execution.

| Delivered-source check | Result and proof |
|---|---|
| Owning discovery (`final-source332.log`) | **332 passed**, 203.562 s, **0 skips**; includes all new transport/literal tests, protected embedding, clamp, MX, split/concat and source-phase ordering regressions |
| Frozen family export (`final-source-frozen3.log`) | **3 passed**, 78.536 s, 0 skips; tiny Llama/Qwen/Gemma restored-state prefill/decode Circle export; hidden and cache comparisons report maximum absolute error **0.0** |
| Literal, complete SDPA module and existing Conv3d acceptance (`ordering_literal_sdpa_conv.log`) | **15 passed**, 60.677 s, 0 skips; saved literal payloads, narrow/full-range SDPA distinction and unchanged Conv3d mode coverage |
| Wrapper smoke and text/vision MX (`ordering-wrapper-mx-final.log`) | **14 passed**, 101.253 s, 0 skips; tiny family wrappers, static cache/no-cache and MX text/vision artifact/reference contracts |
| Supported older Torch final source (`tico-oldest-all-final.log`) | **34 passed**, 33.636 s; same-process version/path verification proves use of isolated Torch **2.11.0+cpu**, covering all three new test modules |

Exact delivered-source invocations (the frozen command names the three selected
methods rather than rerunning unrelated lifecycle methods):

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m unittest discover -s test/quantization/passes

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m unittest -v test.quantization.wrapq.test_frozen_state_export.TestFrozenStateCircleExport.test_llama_prefill_decode_survive_frozen_state_restore test.quantization.wrapq.test_frozen_state_export.TestFrozenStateCircleExport.test_qwen_prefill_decode_survive_frozen_state_restore test.quantization.wrapq.test_frozen_state_export.TestFrozenStateCircleExport.test_gemma_prefill_decode_survive_frozen_state_restore

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m unittest -v test.quantization.passes.test_transport_constant_export test.unit_test.serialize.operator.test_op_sdpa test.quantization.wrapq.wrappers.nn.test_quant_conv3d_padding_modes.QuantConv3dPaddingModesTest.test_default_circle_export_preserves_padding_and_quantization

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m unittest -v test.quantization.recipes.debug.test_llm_wrapper_smoke_export_contracts test.quantization.recipes.debug.test_gemma4_wrapper_smoke_export_contracts test.quantization.wrapq.wrappers.qwen_vl.test_mx_text_export test.quantization.wrapq.wrappers.qwen_vl.test_vision_mx_export
```

Final non-model discovery contains **5,896 IDs**. Multiset comparison against the
frozen full matrix confirms exactly the two new literal methods were added and
no tests removed. The full 5,894-case matrix was not repeated after those fixes;
its failed events are covered by the final owning, SDPA/Conv3d and wrapper checks.
This evidence must not be summarized as one clean final full-suite run.

The reproducible final older-Torch command below also passed **34 tests**,
58.912 s, exit **0**, after comment cleanup (`tico-oldest-reproducible-final.log`):

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=/tmp/tico-torch211:$PWD .venv/bin/python -c 'import sys, torch, unittest; print(torch.__version__, torch.__file__, flush=True); assert torch.__version__ == "2.11.0+cpu"; suite = unittest.defaultTestLoader.loadTestsFromNames(["test.quantization.passes.test_transport_domains", "test.quantization.passes.test_transport_domain_export", "test.quantization.passes.test_transport_constant_export"]); result = unittest.TextTestRunner(verbosity=1).run(suite); sys.exit(not result.wasSuccessful())'
```

This is a dependency-isolated package target, installed without dependencies in
`/tmp/tico-torch211`; it is not a repository dependency or a replacement for the
configured Torch 2.13 environment. Final static-check evidence follows below.

The final all-changed/new Python lint run completed **exit 0, no lint issues**,
161.874 s, covering **38 files**, including the new untracked modules and tests.
SHA-256 source hashes before/after the run were identical. This applies the
repository UFMT, Pylint and mypy rules; the temporary configuration changes only
merge-base file selection because cached `origin/main` points to the older fork.
The exact invocation was:

```sh
.venv/bin/lintrunner --force-color --configs .lintrunner.toml /tmp/tico-validation/lint-override.toml -- test/quantization/passes/test_concat_domain_legalization.py test/quantization/passes/test_embedding_layout_consumer_boundary.py test/quantization/passes/test_embedding_shared_float_layout.py test/quantization/passes/test_explicit_embedding_retarget.py test/quantization/passes/test_fold_quant_ops.py test/quantization/passes/test_fold_quant_ops_embedding.py test/quantization/passes/test_fold_quant_ops_reshape_requant.py test/quantization/passes/test_fold_quant_ops_shared_producer.py test/quantization/passes/test_fold_quant_ops_view_chain.py test/quantization/passes/test_insert_quantize_on_dtype_mismatch.py test/quantization/passes/test_legalize_mx_affine_domains.py test/quantization/passes/test_legalize_quantized_clamp.py test/quantization/passes/test_move_affine_quantize_before_layout.py test/quantization/passes/test_mx_qparam.py test/quantization/passes/test_pad_domain_export.py test/quantization/passes/test_preserve_embedding_quantization.py test/quantization/passes/test_propagate_qparam_backward.py test/quantization/passes/test_propagate_quant_param.py test/quantization/passes/test_shared_requantizer_export.py test/quantization/passes/test_split_concat_domain_export.py test/quantization/passes/test_transport_constant_export.py test/quantization/passes/test_transport_domain_export.py test/quantization/passes/test_transport_domains.py test/quantization/wrapq/wrappers/gemma4/test_text_decoder_ple_export_boundary.py test/quantization/wrapq/wrappers/qwen_vl/test_mx_text_export.py test/quantization/wrapq/wrappers/qwen_vl/test_vision_mx_export.py test/unit_test/passes/test_decompose_fake_quantize_tensor_qparam.py test/unit_test/serialize/operator/test_op_sdpa.py tico/quantization/passes/insert_quantize_on_dtype_mismatch.py tico/quantization/passes/move_affine_quantize_before_layout.py tico/quantization/passes/propagate_qparam_forward.py tico/quantization/passes/qparam_safe_const_prop.py tico/quantization/passes/remove_weight_dequant_op.py tico/quantization/passes/resolve_transport_domains.py tico/quantization/passes/transport_domains.py tico/quantization/wrapq/examples/nn/quantize_tied_embedding.py tico/serialize/operators/op_split_with_sizes.py tico/utils/convert.py
```

`git diff --check` passed. Source search found no retired pass imports/calls,
private retargeting route, replacement legacy flag, or newly introduced TODO,
FIXME or skip. Final review checked all affected arithmetic handlers, common
conversion callers, literal payloads, and equivalent model wrapper paths.
The full-suite harness generated 805 ignored `.pt2`/`.circle` files under
`test/pt2_to_circle_test/artifacts`; they were moved intact to
`/tmp/tico-validation/full-suite-generated-artifacts` after validation. Final
source/docs/test searches contain no generated Circle/PT2 artifacts.

Independent maintainer review found no remaining correctness or ownership blocker.
It caught one stale pass-order comment in the tied-embedding example after the
38-file lint run; only that comment was corrected. The exact follow-up command
`.venv/bin/ufmt check tico/quantization/wrapq/examples/nn/quantize_tied_embedding.py`
passed (exit 0, one file already formatted), and `git diff --check` passed again.
No execution changed after the final source-order acceptance runs.

**Discarded, interrupted and intermediate attempts:**

- The first D run had **11 errors across 6 methods**, caused by test instrumentation
  still referring to removed `FoldQuantOps`; the migrated D rerun above passed.
  Earlier migration runs also failed while old ownership/topology expectations
  were being replaced. Their failures are development evidence, not final passes.
- After source materialization moved before resolution, the Qwen text/vision MX
  reference hooks captured an already coded-weight graph and failed to execute
  their float oracle (`F.linear` dtype mismatch). Circle conversion had succeeded.
  The two private test hooks now capture at the first `RemoveWeightDequantOp`
  call, before materialization, preserving every topology assertion and numerical
  tolerance. This is test-boundary migration, not a numerical fallback.
- The first archived-baseline attempt used an incomplete/inadequately isolated
  setup. It is superseded by the controlled archived-source run: **6 methods,
  16 failures, 2 errors**, 55.750 s. A misleadingly named
  `transport-baseline-corrected.log` actually records an integrated implementation
  run, **5 passed**, and is not baseline evidence.
- The initial unsharded full-suite command
  `PATH="$PWD/.venv/bin:$PATH" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 ./ccex test --durations 15`
  was interrupted with SIGINT after 385.572 s when switching to the supported
  sharded matrix. It has no full-suite verdict.
- A two-file lint refresh was terminated before completion (exit `-15`); an
  attempted combination of CLI `-m HEAD` with explicit paths was rejected by
  lintrunner (exit `2`). Neither is a lint success. The temporary configuration
  override above avoided that incompatible argument combination and completed.
- Earlier Torch 2.11 attempts are superseded by the final log that explicitly
  verifies both the imported version and file path. The default Torch 2.13
  environment was not replaced for compatibility testing.

A synthetic timing probe exported 16 independent affine-quantized reshape/permute branches (114 FX nodes before resolution, 66 afterward). Initial resolution took 65.309 ms; five idempotent replays had median 14.055 ms under concurrent validation load. Every replay reported no modification and the final validator passed. This is a small structural timing measurement, not a model/device performance result; graph-string and qparam snapshots remain linear replay overhead. The temporary command was `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD .venv/bin/python /tmp/tico-resolver-timing.py`.

### Validation limits and remaining risks

The narrow-INT16 artifact contains `MAXIMUM`, which is outside native quantized
arithmetic support in the reference runtime. Validation executes the extracted
Quantize prefix natively, checks the serialized bound and equal-domain clamp
connections, applies an independent `maximum` oracle to its integer codes, and
checks full fake-quant execution separately. It does not claim complete native
`MAXIMUM` execution or change runtime support to make the test pass.

The unanchored MX artifact check verifies saved/reloaded schema, FLOAT32 source
and layout, explicit Quantize topology, and MX output format/axis. It is
**schema-level evidence**; no native MX codec execution is claimed. Likewise,
fake-quant arithmetic parity is distinct from exact transport/native-code proof.
No NPU/compiler validation, full-model quality claim, device-performance result,
or complete cross-version matrix result follows from these CPU checks. The focused
new tests also pass on an isolated Torch 2.11.0+cpu package target; the project
environment remains Torch 2.13.0+cpu. Target conversion
support and performance remain external validation work; unsupported mappings
continue to reject rather than fall back silently.

## 18. Implementation Contract

Implementation and future maintenance may cite this section as the primary
acceptance contract, with §§11, 14 and 15 supplying design, slices and fixtures and
the implementation record identifying the final ownership and policy decisions.

**Unchanged behavior required**

1. Preserve public Python APIs, CLI/YAML, checkpoint formats and compile flags/defaults, valid artifact names and I/O order/shapes/domains, static cache/profile and family semantics.
2. Preserve frozen observers and locked GPTQ grids, explicit overrides, all intended sequential quantization/clipping and direct integer consumers; export must not collect statistics or mutate source lifecycle state.
3. Preserve default O1, common bytes/file/per-layer conversion, reference runtime selection and its documented fake/native distinction. Preserve legitimate MXINT8 Linear -> INT16 behavior and protected embedding policies.
4. Preserve the existing quantized-input folding policy; do not claim arbitrary floating eager branch equivalence after information is lost at an adopted input grid.

**Behavior required to change**

1. Both independent statement orders of the §17 module must export an actual .5-domain reshape followed by explicit .125-domain conversion, retaining the existing .5 input and .125 first-output ABI. Native output codes must be `[120,124,132,136]` for the provided input codes in O0 and O1.
2. Every supported transport edge must have a proven compatible storage-domain relation or explicit conversion; dtype equality alone is insufficient. Invalid/unsupported states must fail before emitting an artifact, with an edge/domain diagnostic.
3. Requests and actual assignments must be distinct until resolved. Independent layout requests cannot win against a known source anchor merely because a Q/DQ appears earlier in the graph.

**Selected ownership model**

- Observers/lifecycle own requested frozen quantization semantics.
- One common transport resolver owns source-domain inference, mapping, reconciliation, and conversion placement for the scoped transport operations.
- Shared pure operation rules define domain relationships, including MX block/axis proofs; a strict read-only final validator reuses those rules.
- The resolver lowers the resolved plan; serialization consumes final assignments. Arithmetic compatibility remains separately owned and cannot leave invalid transport edges.
- Constant facts come from actual bound data. Weight DQ discovery and constant
  evaluation stabilize before the resolver on every restart. Float literals
  require encoded integer results on quantized connections; final validation
  rejects metadata-only encoding. Existing constant-only scale-vector transforms
  do not authorize unproven runtime channel transforms.

**Private APIs allowed to change**

Private pass classes/helpers, inference metadata, pass boundaries, request descriptors and private retargeting APIs may change or disappear. `QuantParam` may remain a serializer DTO. Tests must follow semantic contracts rather than preserve those private shapes.

**Old paths required to disappear**

Remove the fold private transport-discovery walker after migration; migrated independent transport inference branches in forward/backward propagation; dtype-only reshape/permute handlers; duplicate concat conversion ownership and unused private retargeting. No permanent dual route, model-family exception, or legacy flag. Keep unrelated arithmetic, clipping, embedding and MX semantic support.

**Required tests and artifact inspection**

- Exact native code and dequantized-value regression for both statement orders, with actual save/reload O0/O1 tensor dtype/scale/ZP inspection and required QUANTIZE topology.
- Same-grid, same-dtype different-scale/ZP, sequential rounding/saturation, shared Q/DQ/direct integer users, repeated operands, source/graph output preservation, transport chains and split slots.
- MX mapping/regroup rejection, conservative per-channel handling, narrow-range clipping, policy flag combinations, late-rewrite validation and idempotent scheduling.
- Tiny Llama/Qwen/Gemma lifecycle, frozen reload, static prefill/decode/cache/no-cache and per-layer export regressions. Preserve model-specific RoPE/normalization/grouped attention/cache semantics and source state on export failure.
- Full owning pass tests, full non-model suite and format/static checks. Real pretrained assets or NPU infrastructure must not be necessary for structural acceptance.

**Success criteria**

The reproduced wrong artifact cannot be emitted; every scoped relation has one rule and one resolving owner; valid external contracts and frozen numerical requests remain intact; required saved-artifact native/code checks and family compatibility tests pass; removed ownership paths have no remaining callers; documentation explains the new boundary. Optional target validation is reported separately and honestly.

**Prohibited shortcuts**

Do not fix only statement order, overwrite a requested output grid, equate dtype with domain, erase saturation, recalibrate/share observers across families, add model-specific generic-pass conditions, introduce automatic float fallbacks, disable O1, weaken verification/tests/tolerances, or accept fake-quant parity/structural verify as proof of integer ABI correctness. Do not copy the runtime's entire value-preserving list as an unproven export rule set.

**Known open assumptions**

The implementation record resolves ambiguous transport-source policy,
conservative per-channel transfer, unconditional late refresh, exact scale
comparison, narrow-range provenance and removal of private retargeting. Preserve
those decisions or explicitly diagnose inability to prove a supported relation.
Broader quantization-scheme combinations, comprehensive cross-version matrices,
compiler/device support and performance remain separately unverified; these limits
do not excuse the confirmed unique-anchor failure.


## 19. PR #1188 review follow-up

This evidence is separate from the historical validation above. The live PR head
fetched for this follow-up was `932567ce5ee385d89f294785b2960cfac49dbfde`;
the fetched Samsung/TICO main was `5be29a73c85465806c9d082dd4b39001bda7ca36`.
The configured environment remains Torch `2.13.0+cpu` on Python 3.12.

### Integration and fixes

Main was merged with a normal merge, preserving existing PR history. The actual
conflicts were `docs/design.md`,
`test/quantization/passes/test_concat_domain_legalization.py`, and
`tico/quantization/passes/insert_quantize_on_dtype_mismatch.py`. Documentation
combines centralized transport ownership with main's nearest-neighbor resize
contract. Main's new UINT4 concat behavior and tests use the centralized resolver,
with storage dtype mapping, rather than restoring the removed concat owner.
Independent observer, embedding, Conv3d, Gemma and GPTQ changes from main remain.

The shared-NEG regression was an ownership/order error: backward transport demand
could label NEG before its input-derived INT16 arithmetic fallback ran. The
resolver now walks known inputs in graph order and calls the arithmetic owner's
single-node fallback rule before collecting backward demands. It then applies
backward proposals in graph order through that same forward walk, giving newly
established upstream facts and enabled fallbacks priority over a downstream
claim. Ambiguity is diagnosed only if the producer remains unassigned. Transport
mapping, concat selection/materialization, and branch conversions retain their
existing owner and rules. Satisfied bare requests are consumed once, preventing
duplicate conversions. The schedule is bounded, including alternating
transport/NEG chains and sources established by backward inference; there is no
second transport solver or new outer fixed-point loop. Explicit arithmetic
output requests and established domains remain authoritative.

Inserted affine conversions now use `float(domain.scale[0])`, satisfying the
serializer scalar contract for a legal integer-valued scale. They preserve the
source Quantize's arguments, domain and rounding effect.

### Regression evidence

At the exact reviewed head, the direct and transport-before-NEG public conversion
regressions failed all four O0/O1 subcases: the raw output was
`[-0.5, -1.5, 0.5, 1.5]` instead of
`[-0.625, -1.625, 0.625, 1.625]`. The unfixed integrated implementation also failed
all six subcases after adding a three-NEG/reshape chain. Final regressions save and
reload Circle, assert exact values and INT16 .125/0 versus UINT8 .5/128 output
grids, and prove conversion belongs only to the requesting branch. Their topology
checks permit conversion on either side of reshape and O1's reshape commuting.
Numerical evidence uses Circle FAKE_QUANTIZE, not native integer/NPU execution.

Additional tests cover literal concat before NEG, protected float concat
materialization, upstream backward inference with competing downstream requests,
explicit NEG output domains, and three unchanged resolver replays. The protected
float source remains unassigned and its raw output stays unchanged.

The internal integer-scale regression preassigns source .125/17 and concat
request 1/29, calls the resolver and final validator, then serializes Circle.
Before normalization it raises `ArgTypeError` at serialization (expected float,
found int); afterward the separate conversion uses float `1.0`, source arguments
remain .125/17, and validation, serialization and reference values succeed.

### Follow-up validation

Acceptance commands and outcomes are recorded below after completion. Earlier
exploratory suites were interrupted when implementation or test expectations
changed; they have no acceptance verdict. One intermediate 52-test run failed two
O1 topology assertions that required the raw NEG tensor itself to be the output;
the final assertions instead follow legal reshape paths while preserving exact
numerical and branch-conversion checks. An exploratory additional branch oracle
used a midpoint .25 grid; the final test uses the exact .0625 grid to isolate domain
ownership without introducing a reference midpoint-rounding question. No
numerical tolerance, skip, or validator was weakened.

Acceptance commands (CPU thread settings `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`
apply to unittest and ccex test; ccex and lintrunner use `.venv/bin` on `PATH`):

```sh
.venv/bin/python -m unittest -q \
  test.quantization.passes.test_transport_domains \
  test.quantization.passes.test_transport_domain_export \
  test.quantization.passes.test_transport_constant_export \
  test.quantization.passes.test_qparam_safe_const_prop \
  test.quantization.passes.test_remove_weight_dequant_op \
  test.quantization.passes.test_insert_quantize_on_dtype_mismatch \
  test.quantization.passes.test_propagate_quant_param \
  test.quantization.passes.test_mx_qparam \
  test.quantization.passes.test_split_concat_domain_export
.venv/bin/python -m unittest discover -q -s test/quantization/passes
.venv/bin/python -m unittest -q \
  test.quantization.passes.test_concat_domain_legalization \
  test.quantization.passes.test_mixed_dtype_concat_export \
  test.unit_test.passes.test_lower_to_resize_nearest_neighbor \
  test.unit_test.utils.test_register_custom_op
./ccex test
./ccex format --formatter-only --no-apply-patches
.venv/bin/ufmt check tico/quantization/passes/resolve_transport_domains.py tico/quantization/passes/propagate_qparam_forward.py test/quantization/passes/test_transport_domains.py test/quantization/passes/test_transport_domain_export.py
git diff --check
```

Static checks cover every surviving Python file in the feature diff against fetched
main, not just this follow-up. The exact lintrunner argument list is:

```sh
.venv/bin/lintrunner --take PYLINT,MYPY -- test/quantization/passes/test_concat_domain_legalization.py test/quantization/passes/test_embedding_layout_consumer_boundary.py test/quantization/passes/test_embedding_shared_float_layout.py test/quantization/passes/test_explicit_embedding_retarget.py test/quantization/passes/test_fold_quant_ops.py test/quantization/passes/test_fold_quant_ops_embedding.py test/quantization/passes/test_fold_quant_ops_reshape_requant.py test/quantization/passes/test_fold_quant_ops_shared_producer.py test/quantization/passes/test_fold_quant_ops_view_chain.py test/quantization/passes/test_insert_quantize_on_dtype_mismatch.py test/quantization/passes/test_legalize_mx_affine_domains.py test/quantization/passes/test_legalize_quantized_clamp.py test/quantization/passes/test_move_affine_quantize_before_layout.py test/quantization/passes/test_mx_qparam.py test/quantization/passes/test_pad_domain_export.py test/quantization/passes/test_preserve_embedding_quantization.py test/quantization/passes/test_propagate_qparam_backward.py test/quantization/passes/test_propagate_quant_param.py test/quantization/passes/test_shared_requantizer_export.py test/quantization/passes/test_split_concat_domain_export.py test/quantization/passes/test_transport_constant_export.py test/quantization/passes/test_transport_domain_export.py test/quantization/passes/test_transport_domains.py test/quantization/wrapq/wrappers/gemma4/test_text_decoder_ple_export_boundary.py test/quantization/wrapq/wrappers/qwen_vl/test_mx_text_export.py test/quantization/wrapq/wrappers/qwen_vl/test_vision_mx_export.py test/unit_test/passes/test_decompose_fake_quantize_tensor_qparam.py test/unit_test/serialize/operator/test_op_sdpa.py tico/quantization/passes/insert_quantize_on_dtype_mismatch.py tico/quantization/passes/move_affine_quantize_before_layout.py tico/quantization/passes/propagate_qparam_forward.py tico/quantization/passes/qparam_safe_const_prop.py tico/quantization/passes/remove_weight_dequant_op.py tico/quantization/passes/resolve_transport_domains.py tico/quantization/passes/transport_domains.py tico/quantization/wrapq/examples/nn/quantize_tied_embedding.py tico/serialize/operators/op_split_with_sizes.py tico/utils/convert.py
```

Completed follow-up acceptance checks:

| Check | Result |
|---|---|
| Focused review set | 139 tests, 286.085 s, OK, no skips |
| Owning quantization pass discovery | 342 tests, 653.451 s, OK, no skips |
| Concat/mixed-UINT4 and nearest-resize integration | 53 tests, 245.048 s, OK, no skips |
| Repository-wide formatter-only check | Exit 0, no lint issues |
| Final four-file UFMT check | Exit 0, all four files formatted |
| Complete 38-file Pylint/mypy recheck | Exit 0, no lint issues |
| Full non-model gate (`./ccex test`) | 6,132 run, 6,073 passed, 59 skipped; 5,648.463 s; OK, exit 0 |
| Final `git diff --check` and unmerged-entry inspection | Exit 0; no whitespace errors or unmerged entries |

One test-only line wrap after acceptance started was verified to preserve its
exact Python AST. Later corrections were limited to a Tensor buffer annotation
and an FX argument type-check annotation; they change no executable arithmetic or
resolver behavior. The initial static check reported those two typing issues;
the four-file Pylint/mypy recheck and complete 38-file recheck passed after
correction. The full non-model gate completed successfully as recorded above.

The 59 full-gate skips are reported separately from passing tests; this follow-up
added no skips. Expected-negative harness tests print `TEST FAILED` and other
failure-report examples to stdout; the authoritative outer unittest result is
`Ran 6132 tests ... OK (skipped=59)`, exit 0, with no failure/error entries. No
model assets were downloaded and no GPU/NPU or external runtime was required.

Superseded attempts of the focused, owning and full commands above were stopped
after implementation/test changes and are not acceptance passes. The initial
`./ccex format --no-apply-patches` all-file static run was also stopped; it was
replaced by the successful repository-wide formatter-only check plus complete
feature-diff Pylint/mypy checks. One initial four-file UFMT check found a line wrap;
its corrected repeat passed. These intermediate outcomes do not replace the
completed final checks above.

Remote tips were checked again after the full gate: PR head remained `932567ce`
and target main remained `5be29a73`. No validation failure remains unexplained.
