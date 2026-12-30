# Model Adapter Developer Guide

Adapters isolate model-family-specific behavior from the generic quantization
pipeline.

Create or modify an adapter when the model family changes how any of the
following work:

- model/tokenizer/processor loading
- calibration input construction
- forward invocation during calibration
- PTQ config construction
- evaluation tasks or metrics
- export input shape or export module selection

Do **not** create a new example script just because a new model family needs a
slightly different loading path. Add an adapter and a config preset instead.

## Adapter contract

Every adapter implements `ModelAdapter`:

```python
class ModelAdapter(ABC):
    family: str
    evaluation_targets: frozenset[str]
    evaluation_target_requirements: Mapping[str, str]
    preserves_calibration_replay: bool  # default False; see below

    def validate_evaluation_config(self, cfg: Mapping[str, Any]) -> None: ...
    def requires_calibration_inputs(self, cfg: Mapping[str, Any]) -> bool: ...
    def get_calibration_contract(self, ctx: RecipeContext) -> Mapping[str, Any] | None: ...
    def get_gptq_config_class(self) -> type[BaseConfig] | None: ...  # optional hook
    def build_quant_target_context(self, model) -> QuantTargetResolverContext | None: ...  # optional hook
    def load_model(self, ctx: RecipeContext) -> RecipeContext: ...
    def build_calibration_inputs(self, ctx: RecipeContext) -> list[Any]: ...
    def forward_calibration(self, ctx, model, calibration_inputs, *, desc: str) -> None: ...
    def calibrate_prepared_model(self, ctx, prepared_model, stage_cfg) -> CalibrationReport | None: ...
    def build_ptq_config(self, ctx, stage_cfg): ...
    def evaluate(self, ctx: RecipeContext) -> None: ...
    def export(self, ctx: RecipeContext) -> None: ...
```

The adapter is selected from:

```yaml
model:
  family: llama
```

and registered in `recipes/adapters/__init__.py`.

Adapters that live outside the TICO source tree are registered at runtime with
`register_adapter(key, adapter)` from the same module, and selected with
`model.adapter` while `model.family` keeps naming the served family. See the
"Adapter registry and out-of-tree adapters" section in
[`../README.md`](../README.md) for the collision rules and the `extensions`
config key that loads such packages before adapter resolution.

## Evaluation target registry

Every adapter declares the canonical top-level evaluation targets that it
supports. The registry is used to validate `evaluation.selected_tasks` before
model loading.

```python
class GemmaAdapter(ModelAdapter):
    family = "gemma"
    evaluation_targets = frozenset(
        {
            "vqa",
            "coco",
            "llava_bench",
            "mmlu",
            "ppl",
        }
    )
    evaluation_target_requirements = {
        "vqa": "vlm_tasks",
    }
```

`evaluation_target_requirements` maps a top-level target to the config field
that must contain its benchmark details. Use it only when a selected evaluator
cannot run without a non-empty detail list.

Target names represent evaluator-level concepts. They must not duplicate config
key names merely for convenience:

```text
Good: lm_eval, vqa, ppl
Bad:  lm_eval_tasks, vlm_tasks, perplexity
```

The common `validate_evaluation_config()` implementation rejects unsupported
names and missing required details. Adapter `evaluate()` methods should gate
each helper with functions from `recipes/evaluation/selection.py`.

## When to add a new adapter

Add a new adapter when the model family needs its own implementation for one or
more of these areas:

| Difference | Adapter responsibility |
|---|---|
| HF class differs | `load_model` |
| Uses `AutoProcessor` instead of tokenizer-only flow | `load_model`, `build_calibration_inputs` |
| Calibration sample is a dict instead of `input_ids` tensor | `build_calibration_inputs`, `forward_calibration` |
| Requires special model args for wrappers | `build_ptq_config` |
| Has VQA, captioning, or multimodal evaluation | `evaluate` |
| Needs special export module or dummy input | `export` |

Do not add a new adapter for only a different model checkpoint of the same
family. Add a config preset or use `--model`.

## Step-by-step: adding a new model family

Assume the new family is `gemma`.

### 1. Create the adapter

Create:

```text
tico/quantization/recipes/adapters/gemma.py
```

Skeleton:

```python
from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from tico.quantization import calibrate, CalibrationReport
from tico.quantization.recipes.adapters.base import ModelAdapter
from tico.quantization.recipes.context import RecipeContext


class GemmaAdapter(ModelAdapter):
    family = "gemma"
    evaluation_targets = frozenset({"lm_eval", "ppl"})
    evaluation_target_requirements = {"lm_eval": "lm_eval_tasks"}

    def load_model(self, ctx: RecipeContext) -> RecipeContext:
        model_cfg = ctx.cfg["model"]
        runtime_cfg = ctx.cfg.get("runtime", {})
        # Load tokenizer/model here.
        # Set ctx.model, ctx.tokenizer or ctx.processor, ctx.device, ctx.dtype.
        return ctx

    def build_calibration_inputs(self, ctx: RecipeContext) -> list[Any]:
        # Return samples consumed by forward_calibration.
        return []

    def forward_calibration(
        self,
        ctx: RecipeContext,
        model: torch.nn.Module,
        calibration_inputs: Sequence[Any],
        *,
        desc: str,
    ) -> None:
        model.eval()
        with torch.no_grad():
            for sample in calibration_inputs:
                model(sample.to(ctx.device))

    def calibrate_prepared_model(
        self,
        ctx: RecipeContext,
        prepared_model: torch.nn.Module,
        stage_cfg: Mapping[str, Any],
    ) -> CalibrationReport:
        prepared_model.eval()

        def data_factory():
            return iter(ctx.calibration_inputs)

        def forward_fn(prepared, sample):
            # Initialize sample-local cache/position state here when needed.
            prepared(sample.to(ctx.device))

        return calibrate(
            prepared_model, data_factory=data_factory, forward_fn=forward_fn
        )

    def build_ptq_config(self, ctx: RecipeContext, stage_cfg: Mapping[str, Any]):
        # Return the model-family PTQ config.
        raise NotImplementedError

    def evaluate(self, ctx: RecipeContext) -> None:
        if not ctx.cfg.get("evaluation", {}).get("enabled", False):
            return
        # Call reusable evaluation helpers here.

    def export(self, ctx: RecipeContext) -> None:
        if not ctx.cfg.get("export", {}).get("enabled", False):
            return
        # Call reusable export helpers here.
```

### 2. Register the adapter

Edit `recipes/adapters/__init__.py`:

```python
from tico.quantization.recipes.adapters.gemma import GemmaAdapter

_ADAPTERS["gemma"] = GemmaAdapter()
```

### 3. Add config presets

Create at least one small smoke config and one representative full config:

```text
tico/quantization/examples/configs/gemma_ptq_only.yaml
tico/quantization/examples/configs/gemma_gptq_ptq.yaml
```

The smoke config should be cheap enough for CI or manual sanity checks.

### 4. Add tests

Recommended tests:

```text
test/quantization/recipes/test_gemma_adapter_import.py
test/quantization/recipes/test_gemma_config_load.py
test/quantization/integration/test_gemma_ptq_smoke.py
```

The import/config tests should not require downloading a large checkpoint.

## Calibration input conventions

Adapters decide the shape and type of calibration samples.

Common forms:

```python
# LLM
list[torch.Tensor]  # each sample is input_ids with shape [batch, seq]

# VLM
list[dict[str, torch.Tensor]]  # processor output consumed as model(**sample)
```

The generic stages should not assume a sample shape. They should call:

```python
ctx.adapter.forward_calibration(ctx, model, ctx.calibration_inputs, desc="...")
```

or:

```python
ctx.adapter.calibrate_prepared_model(ctx, prepared_model, stage_cfg)
```

### Replay correspondence capability

`preserves_calibration_replay` (class attribute, default `False`) declares
that `forward_calibration()` invokes the model exactly once per calibration
entry, in the given order, so the i-th invocation observes the i-th entry and
every invocation maps to one captured calibration batch. Opt-in features that
pair per-entry side data with per-batch captures require it: the GPTQ stage's
calibration-set compression pairs one cluster-size weight with one
representative, and an adapter that merges, splits or reorders entries would
silently misattribute the weights. The stage rejects compression for adapters
that leave the capability `False` (currently only the Gemma4 Assistant
adapter among the built-ins: assisted generation makes a model-dependent
number of assistant draft calls per prompt). After the replay, the stage also
verifies that the captured batch count equals the representative count, which
catches merging and splitting even in a wrongly-declared adapter; reordering
remains the adapter's declared guarantee. Because the capability is
inherited, the class that defines the effective `forward_calibration()` —
found via the MRO, so direct and intermediate overrides alike — must declare
`preserves_calibration_replay` explicitly in its own class body (the GPTQ
stage's compression rejects an adapter whose defining class only inherits
the declaration: the override may reorder or post-process entries in a way
the inherited declaration no longer describes, and a leaf subclass inherits
that override silently).

## PTQ calibration and replay

Built-in PTQ adapters call the public `calibrate()` once per
`calibrate_prepared_model()` invocation. Keep `forward_calibration()` as a raw
model-execution hook for GPTQ and other algorithm-specific collection; a
GPTQ-prepared catcher is not a PTQ runner input. External adapters can optionally
adopt the sample/factory pattern above without adding methods or changing YAML.
Existing implementations returning `None` remain supported. Neither a report nor
its absence establishes success or readiness; failures raise and `convert()`
checks and freezes qparams.

The factory creates a new iterable/progress iterator over the previously built
inputs on every pass. Do not regenerate datasets/preprocessing or split the
sample budget across passes. The callback uses its `prepared` argument and runs
one complete connected request, even when that entails several forwards. Do not
wrap an entire dataset as one sample or start separate collection cycles for
prefill and decode. Observers and the runner manage steps; adapters do not loop
over observer passes.

Initialize cache, position and mask state at every sample boundary, including
replay. Preserve input mappings/tensors and `ctx.cfg`. Keep execution state in
call-local closures, not registry-shared adapter instances. Restore temporary
request state, hooks and generation settings on success and failure around the
whole runner call; cleanup cannot rely on an exhausted/closed generator. A
static-only plan may call neither factory nor callback. For stochastic execution,
replay the pass's RNG sequence without reseeding every prompt. The runner checks
item counts, so adapter tests must also verify input/order and state equivalence.

The built-in execution semantics remain:

| Adapter | Per-sample behavior |
|---|---|
| Llama | Teacher-forced suffix decode within the original token budget; stage `decode_calibration_steps` overrides `calibration.decode_steps` (default 0). Prefill uses cache even with zero decode. |
| Qwen3-VL | Teacher-forced multimodal prefill/suffix decode, default 1 with explicit zero supported. Visual-span validation and zero-decode cache flags are preserved. Vision payload stays in prefill; request `rope_deltas` is restored between requests and after failure. |
| Gemma4 | Full prompt prefill, then exactly the configured number of greedy generated-token cached decodes (default 0), including after EOS. Existing padding, logical position, cache and native/static capacity checks apply. |
| Gemma4 Assistant | One full FP-target assisted generation per prompt, calling the prepared assistant's wrapped module. The aggregate assistant-call cap resets per pass and is checked after each completed prompt, before yielding the next. The target is reused across passes; hooks/settings are cleaned up and evaluation controls target retention. |

Gemma4 installs universal compact vision at load time, before GPTQ collection,
replay or sensitivity analysis. PTQ uses the same per-image/frame compaction
before patch embedding. Native HF preprocessing remains the default, including
variable geometry, ordered multiple images and native video budgets. Persistent
sensitivity caches require matching execution/preprocessing provenance; stale or
absent sidecars require recomputation.

Optional `calibration.image_height/image_width` explicitly resizes calibration
PIL images through the common exception-safe helper. Legacy explicit
`model_args.vision.image_height/image_width` remains an applied fallback, with
conflicts rejected. `export.vision.profile` specializes deployment only and
cannot force calibration/evaluation preprocessing; old `model_args.vision.profile`
is rejected with location guidance. The runtime can use the fixed deployment
processor independently.

Benchmark policies are preserved, including explicit LLaVA resize options, MMMU
multi-image skips and Video-MME's native 70-token/630-patch per-frame budget.
Text-only calibration/evaluation and dynamic prompt/placeholder positions are
unchanged. Checkpoints declare `compact-mask-free-v2`; older vision checkpoints
require fresh preparation/calibration, without automatic migration. See the
[universal vision contract](../export/gemma4_artifacts.md#universal-model-execution-and-host-validation).

A report counts callback invocations (samples/prompts), which can differ from
internal prefill/decode or assistant draft-call counts. No report file or new
scheduling configuration is required. See the
[public runner contract](../../README.md#calibration-runner) for static-only work,
retry and finalization behavior.

For example, selecting `observer: dataset_mse` in an affine spec needs no
adapter branch: its `range` and `candidate_error` steps use the same connected
sample execution on two runtime passes. Compatible static sources are collected
directly per local step. The observer selects fixed candidates and accumulates
SSE; the adapter continues to call `calibrate()` once for the complete run,
and `convert()` freezes the result. See
[Dataset MSE calibration](../../wrapq/README.md#dataset-mse-calibration).

## PTQ config construction

`build_ptq_config` should translate config values into the concrete TICO PTQ
config object for that model family.

Keep these rules:

- Parse PTQ specs using `quant_spec_from_config` from `recipes/utils.py`.
- Keep model-family wrapper names and model args in the adapter.
- Keep generic algorithm state in stages.
- Fail early if required model metadata is missing.

This simplified LLaMA example uses the only model type currently supported
by `build_llm_ptq_config`. For a new family, implement a matching PTQ config
builder or extend the existing builder first.

```python
def build_ptq_config(self, ctx, stage_cfg):
    return build_llm_ptq_config(
        model_type="llama",
        num_hidden_layers=len(ctx.model.model.layers),
        activation=quant_spec_from_config(stage_cfg.get("activation", "int16")),
        linear_weight=quant_spec_from_config(stage_cfg.get("linear_weight")),
        strict_wrap=bool(stage_cfg.get("strict_wrap", True)),
    )
```

## GPTQ config class selection

The generic `gptq` stage does not know model families. For the default GPTQ
variant it asks the adapter layer which config class to instantiate:

1. the selected adapter's `get_gptq_config_class()` result, when not `None`;
2. otherwise the result of the adapter registered under `adapter.family`
   (the family default), so an out-of-tree adapter that subclasses
   `ModelAdapter` directly and serves a built-in family keeps that family's
   config without implementing the hook;
3. otherwise the generic `GPTQConfig`.

`variant: universal` always uses `UniversalGPTQConfig` and never consults the
hook. `Qwen3VLAdapter` and `Gemma4Adapter` select `Qwen3VLGPTQConfig` and
`Gemma4GPTQConfig`; `LlamaAdapter` makes no selection. The resolver is
`resolve_gptq_config_class()` in `recipes/adapters/__init__.py`.

The hook only names the class. The stage filters the stage payload against
that class with `filter_dataclass_kwargs` and instantiates it, so fields that
exist only on the selected class are kept and unknown keys are dropped as
before. Do not build config instances, load models, or run
prepare/calibration/convert in the hook. A hook that raises, or returns
something other than a `BaseConfig` subclass or `None`, fails the stage; it is
never replaced by the generic config.

Connecting a dedicated GPTQ config to a new or out-of-tree adapter therefore
needs no change to the stage:

```python
from dataclasses import dataclass

from tico.quantization.config.gptq import GPTQConfig
from tico.quantization.recipes.adapters.base import ModelAdapter


@dataclass
class MyFamilyGPTQConfig(GPTQConfig):
    my_knob: int = 1

    @property
    def name(self) -> str:
        return "my_family_gptq"


class MyFamilyAdapter(ModelAdapter):
    family = "my_family"

    def get_gptq_config_class(self):
        return MyFamilyGPTQConfig
```

The config type still has to map to a quantizer through the quantizer registry
(`register_quantizer`); selecting a config class is not by itself GPTQ support
for that family.

### SMSE config construction and dtype preflight

Without calibration-set compression, the stage resolves sensitivity for
`smse` and `smse_for_gptq`, then calls the config constructor once. Custom
constructors can require or validate the resolved tensors.

With compression, the stage builds a preliminary config before resolving
sensitivity to check sample-weight support and adapter replay order. A config
that supports compression must allow the `sensitivity` field to be absent
or contain the raw recipe mapping at this point. The final SMSE config
receives resolved tensors.

For uncompressed SMSE, `UniversalGPTQConfig` and `Qwen3VLGPTQConfig` opt into
early validation of [`hessian_dtype` and `inp_dtype`](../../examples/configs/README.md#gptq-precision).
Invalid values fail before sensitivity computation or cache writes.
Subclasses that inherit the built-in `__post_init__()` unchanged inherit
this check through any number of levels.

The stage stops at the first class in the method resolution order (MRO)
that declares `_preflight_smse_dtypes` or defines `__post_init__()`. An
explicit flag takes precedence on that class. Without it, an override stops
automatic inheritance because it may support custom aliases or different
dtype rules. If your override keeps the built-in rules, redeclare
`_preflight_smse_dtypes: ClassVar[bool] = True` on that class to retain
early validation. Set it to `False` to opt out explicitly. This internal
config class flag is unavailable in YAML.

## PTQ selector override structure

Selector-based `override_policies` (see
[`../../examples/configs/ptq_override_policies.md`](../../examples/configs/ptq_override_policies.md))
need to know, per logical component, where a model keeps its layers, how many
there are, and which modules an `op_type` alias expands to. That structure is
declared by the adapter through `build_quant_target_context(model)`, which
returns a `QuantTargetResolverContext` from `recipes/override_policies.py`:

```python
from tico.quantization.recipes.adapters.base import ModelAdapter
from tico.quantization.recipes.override_policies import (
    COMMON_LINEAR_MODULES,
    ComponentQuantTargetInfo,
    QuantTargetResolverContext,
)


class MyFamilyAdapter(ModelAdapter):
    family = "my_family"

    def build_quant_target_context(self, model):
        return QuantTargetResolverContext(
            components={
                "text": ComponentQuantTargetInfo(
                    name="text",
                    layer_path_prefixes=(("model", "layers"),),
                    num_layers=len(model.model.layers),
                    op_aliases={"linear": COMMON_LINEAR_MODULES},
                ),
            }
        )
```

Component names are limited to `text` and `vision` (`component: all` in a
policy expands to every declared component). Each `layer_path_prefixes` entry
is combined with every selected layer index, module path, and observer name to
form exact override paths, so a component may list several prefixes when the
same layers can live under different parents. `COMMON_LINEAR_MODULES` is the
shared Hugging Face decoder-layer alias; extend or replace it per component.

`PTQStage` and the inspector trace resolve the structure once per run, before
`prepare()`, from the exact model instance `prepare()` receives (the stage
model, or the deep-copied model in trace mode) and the adapter that
`resolve_adapter()` selected:

1. the selected adapter's `build_quant_target_context(model)` result, when not
   `None`;
2. otherwise the result of the adapter registered under the canonical
   `adapter.family` key, so an out-of-tree adapter that subclasses
   `ModelAdapter` directly and serves a built-in family keeps that family's
   structure without implementing the hook;
3. otherwise `ValueError("PTQ override policies are not supported for model
   family ...")`.

`None` means "no declaration"; a valid context with no components is a
declaration and is used as-is. A hook that raises, or returns something other
than a `QuantTargetResolverContext` or `None`, fails the stage before
`prepare()` instead of falling back. The hook must only read `model.config`
and the submodule tree: do not load models, run prepare/calibration/convert,
touch tensors, or cache the model or context on the adapter. Nothing is
resolved when the stage has neither `override_policies` nor `raw_overrides`.

`LlamaAdapter`, `Qwen3VLAdapter`, and `Gemma4Adapter` declare their text and
vision components; `Gemma4AssistantAdapter` makes no declaration. The legacy
family-only helpers `build_quant_target_resolver_context(family=, model=)` and
`apply_ptq_override_policies(..., family=, model=)` resolve the same adapter
declarations through the registry; they accept the stripped, lower-cased
canonical family key only, so registry aliases such as `qwen3-vl` are still
rejected there. Declaring a context is not by itself PTQ support for the
family: wrappers and the PTQ config builder must still handle the model.

## Evaluation and export

Evaluation and export are adapter methods because the model family controls:

- tokenizer vs processor
- generation API
- benchmark compatibility
- maximum sequence length
- dummy inputs for export
- wrapper export module selection

However, reusable metric and export helpers should live in:

```text
recipes/evaluation/
recipes/export/
```

The adapter should orchestrate these helpers, not duplicate metric code.

## Adapter checklist

Before merging a new adapter:

- `family` is lower snake case.
- Adapter is registered in `recipes/adapters/__init__.py`.
- At least one config preset exists.
- Small calibration can run with `n_samples=1`.
- `forward_calibration` supports the sample type returned by
  `build_calibration_inputs`.
- `preserves_calibration_replay` is set (or deliberately left `False` with a
  comment) according to whether `forward_calibration` runs exactly one model
  forward per calibration entry, in order. The class that defines the
  effective `forward_calibration` must declare it in its own class body —
  the GPTQ stage's compression walks the MRO to the defining class and
  rejects an adapter whose defining class only inherits the declaration
  (direct and intermediate overrides alike).
- If your GPTQ config overrides `__post_init__()` and keeps the built-in dtype
  rules, redeclare `_preflight_smse_dtypes = True` to retain
  [early validation](#smse-config-construction-and-dtype-preflight).
- `build_ptq_config` does not mutate global state.
- Evaluation targets are registered with canonical names and have no aliases.
- Evaluation and export are optional and respect `enabled: false` when no exclusive selector is configured.
- No example imports this adapter-specific helper directly except through the
  recipe runner or debug CLI.
