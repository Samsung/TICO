# TICO Agent Guide

## Scope

These instructions apply to the entire repository. Read the nearest applicable
`AGENTS.md` for every path you change, including tests. More specific instructions
may add to or override these rules within their subtree.

TICO converts PyTorch modules and exported programs into Circle models. It also
provides a reference runtime, tools for serialized graphs, and quantization recipes
for neural networks, LLMs, and VLMs.

## Read before editing

Choose the relevant guides for the affected paths.

| Area | Local instructions | Start with |
|---|---|---|
| PyTorch graph passes | [tico/passes/AGENTS.md](tico/passes/AGENTS.md) | [Pipeline](docs/design.md#5-conversion-pipeline) and [graph invariants](docs/design.md#6-pass-manager-and-graph-invariants) |
| Circle documents, passes and execution | [tico/circle/AGENTS.md](tico/circle/AGENTS.md) | [Circle tools and runtime](tico/circle/README.md) |
| Quantization and recipes | [tico/quantization/AGENTS.md](tico/quantization/AGENTS.md) | [Public API](tico/quantization/README.md), [WrapQ](tico/quantization/wrapq/README.md), [recipe boundaries](tico/quantization/recipes/README.md) |
| Tests and fixtures | [test/AGENTS.md](test/AGENTS.md) | [Test harness](test/README.md), [correctness criteria](docs/system_test.md) |

For public behavior, check [Getting Started](docs/getting_started.md) and
[requirements](docs/requirements.md) against the implementation. Use the
[documentation map](docs/README.md#documentation-ownership) to update the owning
guide. Keep entry points short and link to detailed contracts. Avoid copying
version tables, model dimensions, test counts, or CI logs into other guides.

## Change routing

Find the narrowest owner and inspect a nearby implementation and test before
adding a module, script, or abstraction. For graph changes, first identify whether
the code operates on PyTorch IR, quantization metadata, or a Circle document.

| Change | Primary location |
|---|---|
| Public conversion, pass ordering, compile options | `tico/__init__.py`, `tico/utils/convert.py`, `tico/config/` |
| PyTorch graph legalization and optimization | `tico/passes/` |
| Conversion-time quantization rewrites, folding and qparam propagation | `tico/quantization/passes/` |
| Operator definitions and Circle serializer visitors | `tico/ops/`, `tico/utils/register_custom_op.py`, `tico/serialize/operators/` |
| Binary packing and document I/O | `tico/serialize/circle_binary.py`, `tico/circle/io.py` |
| Serialized graph inspection, extraction and optimization | `tico/circle/`, including `operations/` and `passes/` |
| Circle kernels and execution | `tico/circle/runtime/` |
| Callable model, runtime selection and external backends | `tico/utils/model.py`, `tico/interpreter/` |
| Quantization API and registration | `tico/quantization/public_interface.py`, `tico/quantization/quantizer_registry.py` |
| Quantization algorithms and policies | `tico/quantization/algorithm/`, `tico/quantization/config/` |
| Wrappers, observers, calibration and frozen state | `tico/quantization/wrapq/` |
| Recipe CLI and YAML presets | `tico/quantization/examples/`, `tico/quantization/examples/configs/` |
| Torch support and CI matrices | `tico/utils/compat/torch_version_policy.py` and the [version policy](docs/torch_version_policy.md) |

Within `tico/quantization/recipes/`, use `adapters/` for model-family behavior,
`stages/` for algorithm orchestration, and `extensions.py` for explicit extension
loading. Share helpers through `data/`, `evaluation/`, `export/`, and `debug/`.
Saved LLaMA bundle generation and cache updates belong in `runtime/`. Keep
workflow combinations in YAML and follow the [import rules](tico/quantization/recipes/README.md#import-rules).

## Global implementation rules

- Make the smallest coherent change and avoid unrelated refactoring. Preserve
  public APIs and defaults unless the task changes them. Follow nearby naming,
  typing, error handling, and layout.
- Keep generic passes and stages model-agnostic. Use adapters, wrappers, explicit
  registrations, or configuration for model-family behavior. Keep CLIs thin.
- Add production dependencies only for an explicit, justified requirement. Keep
  nightly pins in `infra/dependency/` and derive CI matrices from the central policy.
- Leave vendored and submodule content alone unless explicitly in scope.
- Surface conversion, export, verification, and quantization failures. Never change
  semantics through a silent fallback or hide failures by weakening assertions,
  increasing tolerances, or broadening skips.
- Update tests and the owning documentation when observable behavior changes.
- Never commit checkpoints, generated `.circle` or `.pt2` artifacts, graph dumps,
  credentials, tokens, or user-specific absolute paths.

## Conversion and runtime contracts

- Preserve graph signatures, state bindings, metadata, and output order. Run
  explicit quantize/dequantize rewrites before folding and make scheduling changes
  visible in the owning pipeline. Circle O1 operates on the Circle graph and is
  enabled by default for both in-memory and direct file conversion.
- Use the shared serializer for conversion and repacking. Preserve complete
  `bytes` in `CircleModel.circle_binary` and all bytes-returning APIs.
  Direct file conversion APIs return `None` and replace the destination atomically
  on success. Preserve the existing file on failure.
  Follow [large Circle export](docs/large_circle_export.md) for layout budgets,
  payload ownership, and memory limits. Only documented size conditions select
  appended storage. Propagate schema errors, invalid values, and `MemoryError`.
  Review peak memory and avoid whole-model copies when changing payload ownership.
- Keep `reference` as the default runtime. ONE and ONERT require explicit selection.
  Never probe installed backends for a fallback. Keep conversion, tests and default
  evaluation independent of external runtimes.
- Report structural verification, reference output parity, and actual backend
  validation separately. Fake-quantized execution alone cannot establish bit-exact
  integer behavior. Check both the serializer and the runtime against the operator
  contract when changing a custom op such as [SDPA](docs/sdpa.md).

## Quantization and staged export

- The [WrapQ calibration runner](tico/quantization/README.md#calibration-runner)
  collects statistics. For PTQ, `tico.quantization.convert` freezes qparams and
  returns a PyTorch module. `tico.convert` exports a Circle model. Keep GPTQ
  collection separate and preserve locked grids on transfer to PTQ.
- For replayed calibration, reproduce inputs and order and reset sample-local
  state such as KV caches. Preserve [dataset roles and provenance](tico/quantization/recipes/data/README.md).
  Keep calibration length, eager evaluation context, and static export capacity
  independent.
- Review [stage boundaries](tico/quantization/recipes/export/README.md) across the
  wrapper, adapter, exporter, manifest, and consuming runtime. Test connected stages
  with the intended I/O order, shapes, dtypes, frozen qparams, and cache updates.
  Use the family guide for profile-specific details. Keep host artifact selection
  separate from Circle buffer layout.

## Validation workflow

Use an existing configured environment when available. In a fresh virtual
environment, run `./ccex install` before `./ccex configure`. The latter sets up
both test and style tools. `./ccex configure test` alone needs Torch installed
already. See the [development guide](docs/development.md) for alternatives.

Start with a relevant keyword. Check that the selection includes the intended
tests. For example, only the second command below executes tests.

```bash
./ccex test -k SimpleAdd --list-tests
./ccex test -k SimpleAdd
```

- Expand to the owning subsystem and run `./ccex test` for cross-cutting changes.
  To [reproduce a CI shard](docs/development.md#inspect-assignments-and-reproduce-a-shard),
  match its environment, selection, zero-based index and count. Adding a keyword
  changes the partition.
- Prefer deterministic CPU fixtures. Run model tests such as
  `./ccex test -m "Llama*"` separately when model behavior changes or synthetic
  tests cannot cover it. Check model-specific dependencies first.
- For Python changes, `./ccex format --no-apply-patches` checks formatting and
  static analysis. `./ccex format` can edit files across the checkout. Inspect
  the diff for unrelated changes.
- For documentation changes, run `git diff --check`, check relative links and
  anchors, and exercise changed examples where feasible. The Python formatters
  do not validate Markdown.

## Test expectations by area

| Area | Coverage |
|---|---|
| Graph passes | Use `test/unit_test/passes/` or `test/quantization/passes/`. Check a match and a close non-match, structure and numerical behavior. |
| Operators and serialization | Pair focused unit tests with a conversion/parity case under `test/modules/` when applicable. Exercise default O1. The `.pt2` harness lives in `test/pt2_to_circle_test/`. |
| Circle graphs and runtime | Use `test/unit_test/circle/` and its `runtime/` tests. For default execution or evaluation changes also run `./ccex test -k runtime_independence`. |
| Quantization | Use the matching directory under `test/quantization/`. Extend `test/unit_test/quantization/` where it already owns the behavior. Check lifecycle, dtype, range, granularity, axis, and affected save/load paths. |
| Recipes | Use `test/quantization/recipes/` and the [download-free CPU checks](tico/quantization/recipes/debug/README.md#download-free-cpu-recipe-validation) where applicable. Check public YAML and CLI changes against the [config reference](tico/quantization/examples/configs/README.md). |

## Review priorities

Prioritize behavioral defects. Flag untested changes to shape, layout, aliasing,
state bindings, output semantics, or quantization grids. Check for hidden changes
in pass order, model-specific logic in generic code, and tests that rely on network
access or accelerators when a small CPU case would suffice. Leave mechanical
formatting to the repository formatter and CI.

## Commits and pull requests

Only create commits, push branches, or open pull requests when explicitly requested.

When creating a commit for a pull request, include the following DCO sign-off
line in the commit body as required by CI.

```text
TICO-DCO-1.0-Signed-off-by: <NAME> <<EMAIL>>
```

Do not force-push, rewrite existing commits, discard unrelated working-tree changes,
or modify another contributor's changes unless explicitly requested.

## Definition of done

1. The implementation follows subsystem responsibility boundaries.
2. Focused tests cover changed behavior and relevant failure or non-matching cases.
3. Formatting checks pass for the modified files.
4. Public behavior changes are documented.
5. The final report lists changed files, exact validation commands and outcomes,
   skipped or blocked checks, and remaining risks. Never report an unexecuted
   test as passing.
