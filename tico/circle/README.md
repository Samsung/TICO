# Circle artifact tools

`tico.circle` provides a reusable Python library and command-line interface for inspecting and transforming
 exported Circle model artifacts. It operates on Circle object-model documents, separate from
 the existing `tico.passes` package, whose passes operate on PyTorch IR. Documents normally
 come from serialized files; explicit file conversion also runs the same export O1 pipeline
 on a normalized Circle document before final file serialization. See
 [Direct file conversion](../../docs/large_circle_export.md#direct-file-conversion).

This guide owns the serialized-artifact API, CLI, rewrite contracts, and reference
runtime behavior. The [system design](../../docs/design.md) describes the conversion
pipeline and its exported-graph invariants.

## Contents

- [Architecture](#architecture)
- [What verification means](#what-verification-means)
- [Python API](#python-api)
- [Command-line interface](#command-line-interface)
- [Graph and index handling](#graph-and-index-handling)
- [Writing a new Circle pass](#writing-a-new-circle-pass)
- [Testing](#testing)
- [Reference runtime](#reference-runtime)
- [Current limitations](#current-limitations)
- [Pass taxonomy](#pass-taxonomy)
- [Benchmark full-model O1 scheduling](#benchmark-full-model-o1-scheduling)

Related guides: [documentation index](../../docs/README.md),
[public conversion API](../../docs/getting_started.md),
[large artifacts and memory ownership](../../docs/large_circle_export.md), and
[Circle test helpers](../../test/support/circle/README.md).

## Architecture

```text
.circle bytes
    │
    ▼
tico.circle.io
    │  generated circle_schema Object API
    ▼
CircleDocument
    ├── CircleGraph             producer/consumer/traversal index
    ├── verify_document()       internal consistency checks
    ├── inspect                 stable summaries and text output
    ├── operations.extract      workflow-level graph extraction
    ├── runtime                 NumPy/PyTorch reference execution of the serialized model
    └── passes                  composable Circle-to-Circle rewrites
            ├── compatibility     optional legacy custom-op recovery
            ├── legalize          optional dynamic-FC lowering
            ├── optimize          generic passes plus optional pattern fusions
            └── compact           one-shot index compaction
```

## What verification means

Verification is a **static internal-consistency check** over the parsed Circle object
model.

### Checks currently performed

| Area | Checks | Result |
|---|---|---|
| Model containers | At least one subgraph exists; buffer 0 exists and is empty; the operator-code vector exists | Error on violation |
| Index integrity | Subgraph I/O, tensor buffers, operator opcodes, operator tensor lists, signature mappings, metadata buffers, and control-flow subgraph references are in range | Error on violation |
| Dataflow | A tensor has at most one producer; every consumed tensor and graph output is produced, declared as an input, or backed by a constant buffer | Error on violation |
| Tensor interface | `shape` and a non-empty `shapeSignature` have the same rank | Error on violation |
| Signatures | Each signature points to an existing subgraph, and mapped inputs/outputs are actual inputs/outputs of that subgraph | Error on violation |
| Graph hygiene | Duplicate I/O indices, duplicate tensor names, duplicate signature keys, inputs with producers, and unused tensors/buffers/operator codes | Warning |

Each finding includes a severity, a stable issue code, and an object path. For example:

```text
ERROR [UNDEFINED_INPUT] model.subgraphs[0].tensors[7]: Tensor 7 is consumed by
operators [3] but has no producer and is not an input or constant.
```

Loading and verification are separate stages. Malformed FlatBuffer bytes that cannot be
parsed fail during `CircleDocument.load()`; `verify()` checks consistency after parsing.

## Python API

### Load, inspect, verify, and save

```python
from tico.circle import CircleDocument
from tico.circle.inspect import format_document

model = CircleDocument.load("model.circle")
print(format_document(model, include_tensors=True, include_operators=True))

report = model.verify(raise_on_error=False)
for issue in report.issues:
    print(issue.format())

model.save("model.copy.circle")
```

`CircleDocument` owns a mutable generated `ModelT` object. Use `clone()` before a transformation when the original document must remain unchanged.

```python
copy = model.clone()
assert copy.model is not model.model
```

`CircleDocument.load()` reads the complete input into memory. `CircleDocument.load_mapped()`
maps a regular file read-only instead: graph metadata is unpacked into ordinary writable
objects, while appended constant payloads stay views of the mapping. The document owns the
mapping; release it with `release_payloads()` or by using the document as a context manager.
`clone()`, `copy.deepcopy()`, and detached extraction results copy their payloads and never
depend on the mapping. `save()` streams the header and payload views to a file without first
joining the complete binary, whereas `to_bytes()` always returns the complete binary. See
[Large Circle export](../../docs/large_circle_export.md) for the layout and ownership rules.

`tico.circle.io.write_circle_bytes()` writes an existing complete `bytes` object to
a path, binary stream, or `"-"` for standard output. It retries partial writes and
raises `CircleIOError` if a stream reports no progress or a write fails. File paths
use atomic replacement by default; a failed atomic write preserves the existing file.

```python
from tico.circle.operations import extract_by_operator_indices

with CircleDocument.load_mapped("model.circle") as mapped:
    result = extract_by_operator_indices(mapped, range(20, 65))
result.document.save("attention.circle")  # Independent of the released mapping.
```

### Extract operators by index

Operator ranges are inclusive in the CLI. The Python API accepts explicit indices.

```python
from tico.circle.operations import extract_by_operator_indices

result = extract_by_operator_indices(
    model,
    operator_indices=range(20, 65),
    subgraph_index=0,
)
result.document.save("attention.circle")

# Tensor indices before and after compaction are both available.
print(result.source_boundary)
print(result.boundary)
```

`source_boundary` uses tensor indices from the input model. `boundary` uses the
compacted tensor indices in `result.document`.

Extraction computes a new graph boundary from the selected region:

1. A non-constant tensor produced outside the region and consumed inside it becomes a graph input.
2. A tensor produced inside the region and consumed outside it becomes a graph output.
3. An original graph output produced inside the region remains an output.
4. A terminal selected tensor with no selected consumer becomes an output.
5. Constant tensors remain internal and retain their referenced buffers.
6. Dead operators, tensors, buffers, and operator codes are removed after boundary reconstruction.

Extraction clones graph and buffer-table metadata first and borrows the source's constant
payload storage while it trims the graph, so constants that will be discarded are never
copied. With the default `payload_ownership=PayloadOwnership.DETACHED`, the payloads that
remain are then copied once per buffer, and the returned document is independent of the
source document, its bytes, and any file mapping. `PayloadOwnership.BORROWED` skips that
final copy and keeps the surviving payload storage shared with the source; the result is
valid only while the source and its backing storage stay alive and unmodified. The CLI uses
the borrowed path because it owns the loaded document exclusively and saves at once.

### Extract paths between tensor names

Tensor selectors are regular expressions. A source tensor starts forward reachability; a destination
 tensor starts backward reachability. With both boundaries present, extraction keeps operators in the
 intersection, which corresponds to operators on directed paths between the boundaries.

```python
from tico.circle.operations import extract_by_tensor_patterns

result = extract_by_tensor_patterns(
    model,
    from_patterns=(r"^tico::args_0$",),
    to_patterns=(r"self_attn_o_proj.*",),
    subgraph_index=0,
)
result.document.save("attention.circle")
```

### Run optimization and cleanup passes

```python
from tico.circle.passes import (
    CanonicalizeEquivalentOpsPass,
    CirclePassManager,
    CommonSubexpressionEliminationPass,
    FoldConstantsPass,
    FuseLinearOpsPass,
    EliminateIdentityOpsPass,
    SimplifyViewOpsPass,
)
from tico.circle.passes.cleanup import (
    CompactIndicesPass,
    DeadCodeEliminationPass,
)

pipeline = CirclePassManager(
    [
        CanonicalizeEquivalentOpsPass(),
        FoldConstantsPass(),
        SimplifyViewOpsPass(),
        EliminateIdentityOpsPass(),
        FuseLinearOpsPass(),
        CommonSubexpressionEliminationPass(),
        DeadCodeEliminationPass(),
        CompactIndicesPass(),
    ]
)
result = pipeline.run(model)
print(result.changes)
model.save("model.optimized.circle")
```

`FoldConstantsPass` folds supported operators to a fixed point while preserving
existing output tensor indices and contracts. The first evaluator set covers `ADD`,
`MUL`, `CAST`, `RESHAPE`, `SHAPE`, `SQUEEZE`, and `GATHER`. Arithmetic folding is
limited to conservative dense cases, while exact quantized view operations may retain
their original qparams. Configurable storage and compute budgets prevent excessive
compile-time work or model growth. Newly dead producers are removed by default.

`CanonicalizeEquivalentOpsPass` reduces equivalent operator forms to a canonical
vocabulary. It converts static `EXPAND_DIMS`, one-input `PACK`, `SQUEEZE`, view-only
`STRIDED_SLICE`, and unit-dimension-only `TRANSPOSE` to `RESHAPE`; zero-valued
`PADV2` to `PAD`; and equal-size `SPLIT_V` to `SPLIT`.

`SimplifyViewOpsPass` rewires identity `RESHAPE` and `TRANSPOSE`, composes
compatible view chains, and moves `RESHAPE` after supported unary, scalar-binary, and
keep-dims `MEAN` operations. It intentionally leaves operators made unreachable by
rewiring in the graph. Schedule `DeadCodeEliminationPass` after it, followed by
`CompactIndicesPass`, to remove and compact those dead objects.

`EliminateIdentityOpsPass` removes contract-preserving `ADD` with an exact zero,
same-type `CAST`, full-range `SLICE`, identity `STRIDED_SLICE`, and one-output
`SPLIT` or `SPLIT_V`. Quantized arithmetic is kept conservative because fixed-point
requantization may remain observable even when real-number algebra suggests an
identity.

`FuseLinearOpsPass` absorbs supported static FLOAT32 affine patterns into
`FULLY_CONNECTED`, `CONV_2D`, `DEPTHWISE_CONV_2D`, and `TRANSPOSE_CONV` parameters.
It folds channel-wise post-linear `ADD`, `SUB`, and `MUL`; pre-FC affine input
transforms; decomposed BatchNorm-style `SUB`/`MUL`/`ADD` chains; and sums of two
compatible FC branches with a shared input. Existing weight and bias tensors are never
mutated in place, so shared parameters remain valid.

The pass replaces only the matched anchor operator. Superseded linear and affine
operators remain structurally valid but unreachable until an external
`DeadCodeEliminationPass` removes them. Run `CompactIndicesPass` afterward to remove
unused tensors, buffers, and operator codes. The initial implementation intentionally
skips quantized, sparse, variable, dynamic, non-finite, or unsupported broadcast
patterns. Floating-point parameter fusion is algebraically equivalent in real
arithmetic but may change rounding because it reassociates operations. Python callers
can set `LinearFusionPolicy(allow_float_reassociation=False)` to disable these
rewrites in a strict floating-point pipeline.

`CommonSubexpressionEliminationPass` reuses the outputs of structurally identical
pure operators. Its expression key includes the effective operator code and version,
ordered input identities, serialized options, intermediate contracts, and complete
output contracts including quantization metadata. Stateful, variable, control-flow,
random, and custom operators are skipped conservatively. Duplicate graph-output
producers are preserved so public tensor identities and names remain stable. Schedule
`DeadCodeEliminationPass` and `CompactIndicesPass` after CSE to remove superseded
operators and objects.

The built-in O1 preset runs the canonicalization, simplification, fusion, constant
folding, CSE, and dead-code passes in complete rounds until no pass reports a change, then
runs index compaction exactly once:

```python
from tico.circle.passes import create_o1_pipeline

result = create_o1_pipeline().run(model)
print(result.changes)
```

The canonicalization and rank-changing view rules reject dynamic, sparse, variable,
or unsupported per-axis-quantized patterns rather than guessing their semantics.
Contract-exact no-op rules may still handle dynamic tensors when the operator remains
an identity for every runtime shape.

By default, `CirclePassManager` verifies the document after every pass. 
Set `CirclePassContext(verify_after_each_pass=False)` only when a multi-step 
transformation intentionally has a temporary invalid state and performs 
explicit verification at the end.

### Optimization sessions and atomic rewrites

`CirclePassContext` retains one model-scoped `CircleOptimizationSession` for the
lifetime of a pass pipeline. The session caches `CircleGraph` producer/consumer
indexes by subgraph revision and lets builders that use the same tensor-type registry
and object factory share one canonical `ConstantPool`. A committed mutation advances
the affected revision and invalidates only the corresponding graph cache.

`CircleRulePass` applies each matched `CircleRewriteRule` in a
`CircleMutationTransaction`. Builders and tensor-use replacement helpers join the
active transaction automatically. If `apply()` raises or leaves the scope without
committing, appended buffers, operator codes, tensors, and operators are discarded;
captured operators and tensors, subgraph interfaces, and signature mappings are
restored. A custom rule that mutates an existing buffer payload directly must first
register that buffer with `current_mutation().watch_buffer(...)`.

Passes that still mutate the Object API directly remain supported. `CirclePassManager`
invalidates cached analyses when such a pass reports a change, and conservatively
rebuilds session state when a pass fails. Standalone code that mutates outside a pass
manager should call `context.session(document).mark_modified(...)` before reusing
cached analyses.

### Rule and pipeline scheduling

`CircleRulePass` uses a deterministic local worklist. After a rewrite it
revisits the captured producer/consumer neighborhood instead of rescanning the
complete graph prefix. Once local work is exhausted, one ordered full-graph
sweep validates that no non-local match was missed.

O1 uses `CirclePassStrategy.UNTIL_NO_CHANGE`: every optimization pass runs in
order for a complete round, and another round starts only when at least one
pass changed the document. Optional legacy custom-op recovery and dynamic
FullyConnected legalization run once in separate phases before optimization.
The compatibility-owned FC-GELU-FC recognizer runs inside the optimization phase
at its pattern-sensitive position, after generic canonicalization and simplification;
moving it into the earlier compatibility phase would change the decompositions it
can observe. `CompactIndicesPass` runs exactly once in the final `compact` phase.
The legacy `RESTART` strategy remains available for explicitly custom pipelines and
for scheduler comparison benchmarks.

## Command-line interface

The package installs one executable with subcommands:

```bash
tico-circle --help
```

All diagnostics are written to standard error. Binary Circle output can
 therefore be safely written to standard output and piped into another command.

### Inspect

```bash
tico-circle inspect model.circle

tico-circle inspect model.circle \
  --subgraph 0 \
  --tensors \
  --operators

tico-circle inspect model.circle --json
```

Operator names shown by `--operators` use the same builtin-code resolution as the
reference runtime, including legacy `deprecatedBuiltinCode` records.

### Verify

```bash
tico-circle verify model.circle

tico-circle verify model.circle --warnings-as-errors
```

The command performs the internal-consistency checks described in
[What verification means](#what-verification-means). It exits with status `1` when an
error is found. Warnings normally keep status `0`; `--warnings-as-errors` changes that
behavior for stricter CI use.

Verification also runs automatically:

- after graph extraction, unless `--no-verify` is used
- after each optimization pass and at pipeline completion, unless `--no-verify` is used
- during `tico-circle inspect --verify`

From Python, `CircleDocument.verify()` raises `CircleVerificationError` on structural
errors by default. Pass `raise_on_error=False` to inspect a `VerificationReport` without
raising.

### Extract by operator index

```bash
tico-circle extract model.circle \
  --subgraph 0 \
  --ops 20-64 \
  -o attention.circle
```

Multiple inclusive ranges and individual indices are supported:

```bash
tico-circle extract model.circle \
  --ops 0-10,15,20-24 \
  -o region.circle
```

A colon can also delimit an inclusive range, for example `20:64`.

When the input is a regular file, `extract` maps it read-only instead of reading it into
memory, borrows the surviving constant payloads from that mapping, and streams the result
to the output. Standard input and non-regular files use the ordinary in-memory loader.
Writing the result over the input path is supported through the atomic temporary-file
replacement; see [Large Circle export](../../docs/large_circle_export.md#mapped-input-and-extraction-ownership)
for the platform notes and memory semantics.

### Extract by tensor boundary

```bash
tico-circle extract model.circle \
  --from-tensor '^tico::args_0$' \
  --to-tensor 'self_attn_o_proj.*' \
  -o attention.circle
```

`--from-tensor` and `--to-tensor` may each be repeated. Add `--full-match` to use full regular-expression 
matching instead of search semantics.

### Keep other subgraphs

Extraction produces a single-subgraph model by default. Use `--keep-other-subgraphs` to retain the others.
Tensor cleanup is limited to the selected subgraph, while model-global buffer and operator-code compaction
 may remap references in every retained subgraph.

```bash
tico-circle extract merged.circle \
  --subgraph 1 \
  --ops 0-40 \
  --keep-other-subgraphs \
  -o merged.partial.circle
```

Global buffers are compacted across all retained subgraphs. A buffer shared by multiple retained subgraphs
 remains shared and is stored once.

### Signature policy

The default extraction policy drops signatures for the rewritten subgraph because newly introduced graph
 boundaries usually do not have a complete source signature mapping.

Use `--preserve-compatible-signatures` to keep a signature only when its input and output tensor sets
 exactly equal the extracted graph inputs and outputs.

```bash
tico-circle extract model.circle \
  --ops 0-100 \
  --preserve-compatible-signatures \
  -o model.extracted.circle
```

Signatures for untouched subgraphs remain intact when `--keep-other-subgraphs` is used.

### Optimize

```bash
tico-circle optimize model.circle \
  --passes simplify-view-ops,dce,compact \
  -o model.optimized.circle
```

Available passes:

| Name | Implementation | Behavior |
|---|---|---|
| `canonicalize-equivalent-ops` | `CanonicalizeEquivalentOpsPass` | Replaces equivalent operator spellings with canonical `RESHAPE`, `PAD`, or `SPLIT` forms |
| `cse` | `CommonSubexpressionEliminationPass` | Reuses structurally identical pure expressions while preserving graph-output tensor identities |
| `eliminate-identity-ops` | `EliminateIdentityOpsPass` | Removes operators that preserve the complete input tensor contract |
| `eliminate-transpose-bounded-layout-region` | `EliminateTransposeBoundedLayoutRegionPass` | Rewrites supported Transpose-bounded layout regions into the source layout |
| `fold-constants` | `FoldConstantsPass` | Folds supported constant operators with the selected `basic` or `heavy` evaluator profile |
| `fuse-composite-ops` | `FuseCompositeOpsPass` | Recognizes supported composite activation, normalization, and arithmetic patterns |
| `fuse-legacy-fc-gelu-fc` | `FuseLegacyFCGeluFCPass` | Recognizes the optional legacy FC-Erf GELU pattern |
| `fuse-linear-ops` | `FuseLinearOpsPass` | Folds safe static FLOAT32 affine patterns into linear weights and biases |
| `fuse-transpose-conv-slice` | `FuseTransposeConvSlicePass` | Fuses a supported static TransposeConv-Slice spatial pattern |
| `legalize-dynamic-fully-connected` | `LegalizeDynamicFullyConnectedPass` | Lowers supported dynamic-weight FLOAT32 FullyConnected operators |
| `resolve-legacy-custom-ops` | `ResolveLegacyCustomOpsPass` | Recovers selected former TensorFlow custom operators as Circle builtins |
| `simplify-arithmetic` | `SimplifyArithmeticPass` | Applies policy-controlled arithmetic canonicalization and simplification |
| `simplify-reduction-ops` | `SimplifyReductionOpsPass` | Simplifies supported consecutive or layout-adjacent reduction patterns |
| `simplify-view-ops` | `SimplifyViewOpsPass` | Rewires, composes, and safely moves compatible `RESHAPE` and `TRANSPOSE` views |
| `dce` | `DeadCodeEliminationPass` | Removes unreachable pure operators while preserving observable effects and protected graph inputs |
| `compact` | `CompactIndicesPass` | Removes unused tensors, buffers, and operator codes and remaps all supported references |

Dead-code elimination treats stateful, non-deterministic, custom, variable, and
subgraph-referencing operators as roots. Input pruning retains signature-bound inputs
and the complete input arity of subgraphs referenced by call or control-flow operators.

Run the built-in O1 pipeline with:

```bash
tico-circle optimize model.circle \
  --preset o1 \
  -o model.o1.circle
```

O1 owns its round-based fixed-point scheduling, so `--strategy` cannot be combined with `--preset`.
Use `--passes` and `--strategy` instead when a custom pass sequence is required.

Select the heavy evaluator profile or enable optional O1 phases explicitly:

```bash
tico-circle optimize model.circle \
  --preset o1 \
  --constant-folding-profile heavy \
  --fuse-transpose-conv-slice \
  --legalize-dynamic-fully-connected \
  --resolve-legacy-custom-ops \
  --fuse-legacy-fc-gelu-fc \
  -o model.o1.extended.circle
```

The heavy constant-folding profile works with `--preset o1` or a custom
`--passes` list containing `fold-constants`. Dynamic FullyConnected lowering
belongs to legalization, while custom-op recovery and the legacy FC-GELU-FC matcher are
compatibility options. These optional O1 flags require `--preset o1`; each underlying
transformation can also be selected directly by its canonical `--passes` name.

`--passes` defaults to `dce,compact`. View simplification is intentionally split
across three passes: `simplify-view-ops` rewires dataflow, `dce` removes newly dead
operators, and `compact` removes and remaps unused tensors, buffers, and operator codes.

Fold supported constant subgraphs and compact the newly unused objects with:

```bash
tico-circle optimize model.circle \
  --passes fold-constants,compact \
  -o model.constant-folded.circle
```

Canonicalize and simplify equivalent view and identity patterns with round scheduling:

```bash
tico-circle optimize model.circle \
  --passes canonicalize-equivalent-ops,simplify-view-ops,eliminate-identity-ops,dce,compact \
  --strategy until-no-change \
  -o model.simplified.circle
```

Round scheduling lets a later rewrite expose an earlier canonicalization candidate
during the next complete pass round. Use `restart` only for an explicitly legacy
custom pipeline or scheduler comparison.

Fuse static FLOAT32 linear and affine chains, then remove the superseded branches with:

```bash
tico-circle optimize model.circle \
  --passes fuse-linear-ops,dce,compact \
  --strategy until-no-change \
  -o model.linear-fused.circle
```

The constant-folding pass preserves existing output tensor indices, so graph outputs
and signature output mappings remain stable. It skips dynamic contracts, unresolved
external buffer offsets, unsafe integer overflow, non-zero fused activations,
unsupported qparams, and zero-element outputs. Appended payloads loaded through
`CircleDocument` are resolved before folding. Signature-bound graph inputs are retained
even when a metadata-only fold removes their data dependence.

`EliminateTransposeBoundedLayoutRegionPass` moves a region into the source layout when
all external data inputs cross one Transpose permutation and all external data outputs
cross its inverse. The registered layout-invariant operator families are:

- unary: `ABS`, `CAST`, `CEIL`, `COS`, `DEQUANTIZE`, `ELU`, `EXP`, `FLOOR`,
  `LEAKY_RELU`, `LOG`, `LOGICAL_NOT`, `LOGISTIC`, `NEG`, `QUANTIZE`, `RELU`,
  `RELU6`, `RELU_N1_TO_1`, `RSQRT`, `SIN`, `SQRT`, `SQUARE`, `TANH`, and
  `ZEROS_LIKE`
- binary without broadcasting: `ADD`, `DIV`, `EQUAL`, `FLOOR_DIV`, `FLOOR_MOD`,
  `GREATER`, `GREATER_EQUAL`, `LESS`, `LESS_EQUAL`, `LOGICAL_AND`, `LOGICAL_OR`,
  `MAXIMUM`, `MINIMUM`, `MUL`, `NOT_EQUAL`, `POW`, `SQUARED_DIFFERENCE`, and `SUB`
- variadic without broadcasting: `ADD_N`
- axis option remapping: `CONCATENATION`
- constant padding-row remapping: `PAD`, `PADV2`, and `MIRROR_PAD`
- constant rank-vector remapping: `TILE` and `SLICE`
- constant rank-vector and axis-mask remapping: rank-preserving `STRIDED_SLICE`
- multi-output axis-constant remapping: `SPLIT` and `SPLIT_V`

Unary inputs and outputs must have the same shape. Binary and variadic operators require
all data inputs and outputs to have exactly the same shape, so broadcasting remains a
region boundary. `CONCATENATION` remaps its normalized axis. `PADV2` preserves its
scalar padding value, and `MIRROR_PAD` preserves its reflection mode. `TILE` requires a
static INT32 multiples vector. `SLICE` requires static INT32 begin and size vectors and
supports `-1` only in the size vector. `STRIDED_SLICE` requires static INT32 begin, end,
and positive-stride vectors; it remaps begin/end masks and rejects ellipsis, new-axis,
shrink-axis, and offset modes. `SPLIT` requires a static INT32 axis, equal-size
outputs, and a matching `numSplits` option. `SPLIT_V` requires static INT32 axis and
size-splits constants, permits at most one inferred `-1` size, and validates every
output shape. Rank-changing or unsupported axis-sensitive operators such as `PRELU`,
`RESHAPE`, and `SOFTMAX` remain region boundaries.
Regions containing `MXINT8` or `MXFP4` tensors are also preserved: their block axes
remain layout-sensitive even though their affine scale and zero-point vectors are
empty. MX tensor contracts require a nonnegative `quantizedDimension` smaller than
the tensor rank.

Run the bounded-region pass with round scheduling and cleanup:

```bash
tico-circle optimize model.circle \
  --passes eliminate-transpose-bounded-layout-region,simplify-view-ops,dce,compact \
  --strategy until-no-change \
  -o model.optimized.circle
```

### Standard input and output

Use `-` for a binary stream:

```bash
tico-circle extract model.circle --ops 0-100 -o - \
  | tico-circle optimize - \
      --passes simplify-view-ops,dce,compact \
      -o output.circle
```

Do not redirect `inspect` text into a Circle transformation command; `inspect` writes text by design.

## Graph and index handling

Circle uses several independent index spaces:

- model-global buffer indices
- model-global operator-code indices
- model-global subgraph indices
- subgraph-local tensor indices
- signature tensor-map indices into one subgraph

`compact_model()` updates the supported references together rather than deleting individual objects in isolation.
It preserves buffer 0 and keeps model metadata buffers. It also remaps signature tensor maps after tensor compaction.

The extraction workflow refuses to remove a subgraph when a retained operator's Object API options refer to 
that subgraph. This prevents silently producing invalid `IF`, `WHILE`, `CALL_ONCE`, or similar control-flow models.

## Writing a new Circle pass

Implement `CirclePass.run()` and return a `CirclePassResult`.

```python
from tico.circle.passes import CirclePass, CirclePassResult


class RenameDescriptionPass(CirclePass):
    """Set a stable model description."""

    def run(self, document, context):
        if document.model.description == "optimized":
            return CirclePassResult(modified=False)
        document.model.description = "optimized"
        return CirclePassResult(modified=True, changes=1)
```

Pass requirements:

- place the implementation in the semantic package that owns its responsibility:
  `canonicalize`, `simplify`, `fold`, `fuse`, `legalize`, `compatibility`, or `cleanup`
- mutate only the supplied `CircleDocument` and report `modified=True` only when model
  state changed
- use `CircleRewriteRule` for local patterns so the shared worklist, optimization
  session, and atomic mutation transaction can manage invalidation and rollback;
  reserve a direct `CirclePass` for graph-global algorithms
- use `CircleGraph` or the session graph cache instead of rebuilding producer and
  consumer maps independently
- preserve Circle structural invariants at pass boundaries unless verification is
  explicitly disabled by the caller; preserve tensor contracts, signatures, subgraph
  references, shared buffers, and observable effects
- use the helpers in `rewrite.py` whenever deleting or remapping indexed objects
- register one canonical CLI name in `cli/main.py` when the pass is user-selectable,
  and update `passes/presets.py` only when a built-in pipeline should schedule it
- add positive and close non-matching tests; include multi-subgraph, shared-buffer,
  effect, signature, rollback, and fixed-point cases when applicable

## Testing

Run the Circle tool unit tests:

```bash
./ccex test -k circle
```

Reference runtime tests live under `test/unit_test/circle/runtime/`. Their expected
values are hand-computed or derived from independent formulas so that the kernels are
not validated against themselves; module tests under `test/modules/` then compare
execution results with PyTorch end to end.

The tests include a schema-independent Object API fixture so graph, selection, rewrite, verification, pass scheduling,
 and extraction behavior can be tested without generating binary fixtures. When `circle-schema` and `flatbuffers` are
 installed, an additional integration test serializes and deserializes a minimal generated `ModelT`.

Important test scenarios include:

- malformed containers, undefined dataflow, and duplicate or unused-resource diagnostics
- graph producer and consumer indexing
- operator and tensor-boundary selection, extraction boundary reconstruction, and
  preservation or removal of constants
- redundant Reshape and inverse Transpose elimination
- dead branch elimination
- signature tensor-map remapping
- shared buffer preservation across two subgraphs
- retained-subgraph/global-buffer compaction and indexed-object remapping
- single-subgraph extraction from a multi-subgraph model
- compatible and incompatible signature handling
- invalid buffer, tensor, operator-code, signature, and subgraph references
- atomic file writes and binary stream I/O
- generated Object API NumPy-vector round trips
- scalar and vector control-flow subgraph reference remapping
- metadata buffer preservation and remapping
- constant-fold fixed points, budgets, overflow rejection, and multi-output rollback
- equivalent-op canonicalization with static constants and output-contract checks
- no-op removal with graph-output and signature remapping
- identity and chained view simplification with malformed-pattern rejection
- generated Circle round-trip value preservation for representative semantic rewrites
- verification before and after passes, semantic taxonomy, and canonical CLI names
- atomic mutation rollback and optimization-session invalidation
- local worklist convergence, non-empty O1 idempotence, and byte-equivalent
  `RESTART`/`UNTIL_NO_CHANGE` scheduler results

## Reference runtime

`tico.circle.runtime` executes a serialized `.circle` model in-process with NumPy and
CPU PyTorch kernels. It is the default runtime behind `CircleModel.__call__()`,
`infer()` from `tico.interpreter.infer`, the end-to-end test harness, and the quantization
evaluation backend `BACKEND.CIRCLE`. It needs no ONE (`one-compiler`) or `onert`
installation.

The runtime is a correctness reference, not a performance runtime. It reads only the
Circle bytes (weights, options, shapes, shape signatures, quantization parameters);
it never consults the PyTorch graph that produced the model.

### Python API

```python
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode

runtime = CircleReferenceRuntime(circle_bytes)      # parses and decodes constants once
result = runtime.run([x_numpy, y_numpy])            # positional graph inputs
outputs = result.outputs                            # tuple of NumPy arrays

traced = runtime.run([x_numpy, y_numpy], trace=True)
traced.tensor_values[7]                             # materialized value by tensor index

runtime.probe_static_contracts()                    # zero-input contract check for static models
```

`CircleModel(circle_bytes, runtime="reference")` and
`CircleModel.load(path, runtime=...)` select the runtime for the high-level API; the
names `"circle-interpreter"` (ONE luci-interpreter through CFFI) and `"onert"` are
optional compatibility adapters that must be requested explicitly and need the external
package. The selection never changes based on which packages are installed.

### Execution contract

- Inputs are bound positionally in graph-input order and must already have the
  serialized dtype. `CircleModel` binds positional and keyword arguments by tensor
  name first (see `ModelInputSpec`).
- Every operator result is checked against the serialized tensor contract: the dtype
  must match exactly and every static dimension must match. Dimensions marked `-1` in
  `shapeSignature` may take any size, so dynamic-shape models run with any input size
  the exporter allowed. Results are never reshaped or cast to fit the metadata; a
  mismatch raises `CircleRuntimeValidationError` naming the operator.
- Constants are decoded with `TensorValueCodec` (little-endian, packed INT4/UINT4,
  zero-sized tensors, scalars). Loading complete binaries through `CircleDocument`
  resolves appended payloads before runtime preparation. Object API models that still
  contain unresolved external buffer `offset`/`size` fields are rejected.
- BFLOAT16 tensors are rejected during runtime preparation with
  `UnsupportedCircleOperatorError`. The artifact value codec preserves their raw
  bits as `uint16`; this storage representation does not provide BFLOAT16 arithmetic.
- Absent optional operands are encoded as tensor index `-1`; kernels that require the
  operand report it. A graph input that is also a graph output is returned as a copy.
- Inputs are never modified. Repeated `run()` calls share decoded constants and hold no
  state between calls. Multi-subgraph, control-flow, and variable operators are
  rejected with `UnsupportedCircleOperatorError`, as is every custom operator
  without a kernel registered under its custom code
  (`KernelRegistry.register_custom`). A custom operator never falls back to a
  builtin kernel.
- Intermediate values are released after their last consumer unless `trace=True`.

### Supported operators

Supported dtypes depend on the operator and operand. Floating-point arithmetic
and neural-network activations support FLOAT32. `LOGICAL_AND` and `LOGICAL_NOT`
require BOOL inputs; index and shape operands use the integer types required by
their kernels. Integer arithmetic support is kernel-specific and subject to the
quantized execution modes described in the next section.

Integer `DIV` preserves the full input precision, including INT64 and UINT64, and
truncates valid quotients toward zero. Division by zero and signed minimum divided
by `-1` retain their existing NumPy float-to-integer cast behavior.

Legacy `SELECT` requires equal data shapes and accepts a scalar condition, an
element-wise condition with the same shape, or a rank-1 condition selecting slices
along the first dimension. Mixed scalar representations with one element in every
input and output retain the declared output shape. `SELECT_V2` uses broadcasting.

`STRIDED_SLICE` normalizes negative indices and clamps out-of-range bounds in the
selected direction. With a negative stride, a begin before the first element
selects an empty slice; an end before the first element permits the slice to include
element zero. Begin/end masks override the explicit bounds, including those outside
the input, with the first/last bound in the selected direction.

| Group | Builtin operators |
|---|---|
| Arithmetic | `ADD`, `SUB`, `MUL`, `DIV`, `POW`, `MAXIMUM`, `MINIMUM` (broadcasting, fused activation) |
| Comparison / logical | `EQUAL`, `NOT_EQUAL`, `GREATER`, `GREATER_EQUAL`, `LESS`, `LESS_EQUAL`, `LOGICAL_AND`, `LOGICAL_NOT`, `SELECT`, `SELECT_V2` |
| Unary | `ABS`, `NEG`, `EXP`, `LOG`, `SIN`, `COS`, `SQRT`, `RSQRT`, `TANH`, `LOGISTIC`, `ROUND` |
| Activation | `RELU`, `RELU6`, `RELU_N1_TO_1`, `LEAKY_RELU`, `ELU`, `GELU` (exact and tanh approximation), `PRELU` |
| Data movement | `RESHAPE`, `TRANSPOSE`, `SQUEEZE`, `EXPAND_DIMS`, `BROADCAST_TO`, `CONCATENATION`, `SPLIT`, `SPLIT_V`, `SLICE`, `STRIDED_SLICE` (begin/end/shrink masks), `PAD`, `PADV2`, `GATHER` (axis, batchDims), `GATHER_ND`, `SHAPE`, `CAST` |
| Reduction | `MEAN`, `SUM`, `REDUCE_MAX`, `REDUCE_MIN`, `REDUCE_PROD`, `REDUCE_ANY`, `ARG_MAX`, `ARG_MIN`, `CUMSUM`, `SOFTMAX`, `LOG_SOFTMAX` |
| Neural network | `CONV_2D`, `DEPTHWISE_CONV_2D`, `TRANSPOSE_CONV`, `AVERAGE_POOL_2D`, `MAX_POOL_2D`, `FULLY_CONNECTED` (default weights format, `keepNumDims`, optional bias), `BATCH_MATMUL` (adjoint flags, batch broadcasting), `RESIZE_BILINEAR`, `RESIZE_NEAREST_NEIGHBOR`, `INSTANCE_NORM`, `RMS_NORM`, custom `SDPA` (see [`docs/sdpa.md`](../../docs/sdpa.md)) |
| Quantization | `QUANTIZE`, `DEQUANTIZE` (per-tensor and per-channel, FLOAT16 to FLOAT32) |

Semantics follow the TFLite reference kernels used by ONE's luci-interpreter:
`SAME` padding puts the extra padding element at the end, average pooling excludes
padded cells, `ROUND` rounds half to even, `QUANTIZE` rounds half away from zero,
resize follows `ComputeInterpolationValues`/`GetNearestNeighbor`, and `TRANSPOSE_CONV`
derives its implicit padding from the declared output shape.

For quantization, exact halfway values round away from zero; immediately adjacent
values round to the nearer integer, and integral values stay unchanged. FLOAT32
qparam arithmetic saturates to the exact integer storage endpoints, including
INT32/UINT32 and INT64/UINT64 limits that FLOAT32 cannot represent exactly.

`CUMSUM` accumulates in the input dtype. For FLOAT32 inputs
`[16777216, 1, -16777216]`, the second prefix rounds to `16777216`, so the
last prefix is `0`. PyTorch CPU can return `1` by keeping a wider running sum.
With `exclusive=True`, each result is the sum before the current element in the
selected direction, starting with zero even when that element is infinite or NaN.

Not supported: `STRIDED_SLICE` ellipsis/new-axis masks, `FULLY_CONNECTED` shuffled
weight formats, MX tensor types (`MXINT8`, `MXFP4`), `ATTENTION` and other unregistered custom or
backend-specific operators, control flow, and variables. Requests for these raise
`UnsupportedCircleOperatorError` with the operator index, builtin code, version, and
operand contracts.

### Quantized models

Integer tensors that carry affine quantization parameters are handled by an explicit
execution mode instead of by guessing backend arithmetic:

- `ExecutionMode.NATIVE` (default) executes tensors with their serialized dtype.
  Integer tensors *without* quantization parameters (indices, shapes, INT32/INT64
  arithmetic) use ordinary integer arithmetic. Quantized integer tensors may flow
  through value-preserving operators (`RESHAPE`, `TRANSPOSE`, `GATHER`, `CONCATENATION`,
  `SLICE`, `PAD`, ...), `QUANTIZE`, `DEQUANTIZE`, `ARG_MAX`, and `SHAPE` exactly.
  `PAD` inserts the output tensor's integer encoding of real zero, including
  per-channel zero points, while retaining the input's raw integer values.
  `PADV2` retains its explicit padding constant.
  `MAXIMUM` can select integer codes directly when both inputs and the output
  share a storage type, a positive finite per-tensor scale and a zero point.
  All three tensors must use plain affine quantization because
  `QuantizationDetails` overrides the scale and zero point.
  This supports the lower bound on narrow INT16 quantization.
  Arithmetic operators on quantized integer tensors (`FULLY_CONNECTED`, `CONV_2D`,
  `ADD`, ...) are rejected, because their integer requantization arithmetic is defined
  per backend and no bit-exact reference is claimed.
- `ExecutionMode.FAKE_QUANTIZE` reproduces the evaluation semantics that
  `onecc quantize --fake_quantize` used to provide (ONE's
  `ConvertToFakeQuantizedModelPass`): quantized constants are dequantized with their
  serialized parameters, every operator computes in FLOAT32, and each quantized
  activation is rounded to its serialized grid (quantize, clamp, dequantize) after the
  producing operator. Value-preserving operators pass dequantized values through
  without a requantization step, `QUANTIZE` becomes a grid round trip, `DEQUANTIZE`
  becomes an identity, and quantized graph inputs and outputs are exchanged as FLOAT32.
  This is a semantic reference of the quantization error, not a bit-exact emulation
  of an integer backend. Differences from ONE's pass: ONE applied it only to the
  operators it listed and rejected the others; the runtime classifies every supported
  operator as either value-preserving or requantizing.

Legacy embedding artifacts with distinct integer input/output domains are not proof
of native reference support: GATHER does not requantize codes.

To retain supported explicit embedding boundaries during PyTorch-to-Circle export,
set `CompileConfigV1(preserve_embedding_quantization=True)` (default: `False`).
Omitting the option retains the existing embedding export policy.

For serialized constant UINT8 row-wise (axis 0) `DEQUANTIZE -> GATHER` lookups,
the CPU runtime prepares a selected-row plan once. Runtime planning follows the
serialized graph independently of compile settings. It restores only requested
rows, leaving subsequent Q/DQ/MUL boundaries intact and the full-table DQ virtual
(even in traces). Unsafe target sharing or unsupported row contracts are diagnosed;
`enable_rowwise_gather=False` is an independent small-model oracle option; the
compile option does not select runtime execution mode or this optimization. See
[CPU token embedding](../../docs/cpu_token_embedding.md) for design rationale, memory behavior,
and external-runtime limitations.

`tico.quantization.evaluation.evaluate(..., BACKEND.CIRCLE)` uses the fake-quantize
mode through `CircleExecutor`.

### Dynamic shapes

A serialized dimension with `shapeSignature == -1` is dynamic. The runtime validates
input ranks and static dimensions, computes every intermediate shape from the actual
inputs (including `SHAPE`-derived reshape targets), and validates each result against
the static part of its contract. The same runtime instance can be called with different
dynamic sizes.

### Debugging

- `CircleReferenceRuntime(...).run(inputs, trace=True)` keeps every materialized tensor
  value in `tensor_values`, keyed by tensor index (virtual full-table DQ is omitted);
  combine it with
  `tico-circle inspect --tensors` to map indices to names.
- Error messages include the operator index, builtin name and code, operator version,
  and every operand's index, name, dtype, shape, and constant/activation role.
- `probe_static_contracts()` runs a static model on zero-valued inputs to find
  operators whose declared output shape or dtype disagrees with their computed result.

## Current limitations

This implementation performs structural Circle rewrites, bounded constant evaluation,
the documented optional legalizations, and reference execution through
`tico.circle.runtime`. Verification does not perform general static shape inference
or backend capability validation; execution provides operator-level shape/dtype
contract checks, and numerical parity is established by the tests that compare
execution results with PyTorch.

Additional limitations:

- A zero-element constant with no payload is recognized only when it is non-variable,
  owns a valid nonzero buffer, has a concrete shape and matching or absent shape
  signature, and is neither a graph input nor an operator output. Constant folding
  still skips zero-element outputs.
- Tensor name selectors rely on names being present and stable. Operator indices remain useful for debugging
 but may change after any rewrite.
- Signature synthesis is intentionally not attempted when extraction creates new boundaries; only an exactly
 compatible source signature can be retained.
- Control-flow references are discovered from scalar `*SubgraphIndex` fields, vector `*SubgraphIndices` fields,
 and `CallOptions.subgraph`. A new schema option with a different naming convention must be added to the reference walker.
- Structural verification does not guarantee that a runtime accepts the model or that outputs are numerically equivalent.
- The reference runtime is limited to the operator set listed under "Reference runtime" and to single-subgraph models.

## Pass taxonomy

Circle transformations are grouped by semantic responsibility under
`tico.circle.passes.optimization`:

- `canonicalize`: reduce equivalent operator spellings to a canonical form
- `simplify`: remove identities and simplify views, arithmetic, reductions,
  and layout regions
- `fold`: evaluate constant subgraphs under an explicit evaluator profile
- `fuse`: combine generic composite, linear, and spatial patterns
- `legalize`: lower representations that are not directly executable
- `compatibility`: recover legacy ONE or frontend-specific graph patterns

The temporary `canon`, `fusion`, and `remove` forwarding packages were
removed after the taxonomy migration. Import the semantic packages above;
deprecated class and CLI spellings are no longer accepted.

Constant folding uses one pass with an explicit profile instead of separate
basic and heavy pass implementations:

```python
from tico.circle.passes import ConstantFoldingProfile, FoldConstantsPass

folding = FoldConstantsPass(profile=ConstantFoldingProfile.HEAVY)
```

Affine integer `DEQUANTIZE` folding requires finite, positive FLOAT32 scales in
every channel. Zero, NaN, or positive-infinite scales leave the operator unchanged so
reference execution still reports invalid qparams. Negative scales retain their
existing tensor contract error. FLOAT16-to-FLOAT32 conversion without affine metadata
is unchanged.

### Benchmark full-model O1 scheduling

A caller-provided full Circle artifact can compare the former restart
scheduler with the round scheduler while requiring byte-identical output:

```bash
python3 -m test.performance.benchmark_circle_optimizer \
  model.circle \
  --repeat 3
```

The benchmark does not download or commit model artifacts. It reports elapsed
time, pass executions, output size, and SHA-256.
