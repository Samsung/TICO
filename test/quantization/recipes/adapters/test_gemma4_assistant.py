# Copyright (c) 2026 Samsung Electronics Co., Ltd. All Rights Reserved
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

try:
    from quantization.recipes.optional_dependency_stubs import (
        install_optional_dependency_stubs,
    )
except ModuleNotFoundError:
    from optional_dependency_stubs import install_optional_dependency_stubs

install_optional_dependency_stubs()

import copy
import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from typing import cast, TYPE_CHECKING
from unittest.mock import patch

import torch

from tico.quantization import convert, prepare
from tico.quantization.config import no_quant, PTQConfig
from tico.quantization.recipes.adapters import get_adapter
from tico.quantization.recipes.adapters.gemma4_assistant import (
    _load_causal_lm,
    Gemma4AssistantAdapter,
    TARGET_MODEL_ENV_VAR,
)
from tico.quantization.recipes.config import load_recipe_config
from tico.quantization.recipes.context import RecipeContext
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.observers.base import CollectionStep
from tico.quantization.wrapq.observers.minmax import MinMaxObserver
from tico.quantization.wrapq.wrappers.gemma4_assistant.static_inputs import (
    GEMMA4_ASSISTANT_CORE_INPUT_NAMES,
    GEMMA4_ASSISTANT_CORE_OUTPUT_NAMES,
)
from tico.quantization.wrapq.wrappers.gemma4_assistant.utils import (
    assistant_layer_type_head_dim,
)

if TYPE_CHECKING:
    from transformers.models.gemma4_assistant.configuration_gemma4_assistant import (
        Gemma4AssistantConfig,
    )


_SKIP_MSG = "required transformers Gemma4 assistant modules are not installed"
_CONFIG_DIR = (
    Path(__file__).resolve().parents[4]
    / "tico"
    / "quantization"
    / "examples"
    / "configs"
)


def _has_gemma4_assistant() -> bool:
    try:
        from transformers.models.gemma4_assistant.modeling_gemma4_assistant import (  # noqa: F401
            Gemma4AssistantForCausalLM,
        )
    except Exception:
        return False
    return True


def _make_sample(model: torch.nn.Module, kv_len: int = 10) -> dict:
    config = cast("Gemma4AssistantConfig", model.config)
    text_cfg = config.get_text_config()
    kv_heads = int(text_cfg.num_key_value_heads)
    full_head_dim = assistant_layer_type_head_dim(text_cfg, "full_attention")
    sliding_head_dim = assistant_layer_type_head_dim(text_cfg, "sliding_attention")
    return {
        "inputs_embeds": torch.randn(1, 1, 2 * int(config.backbone_hidden_size)),
        "position_ids": torch.tensor([[kv_len - 1]]),
        "attention_mask": torch.ones(1, kv_len, dtype=torch.long),
        "shared_kv_states": {
            "full_attention": (
                torch.randn(1, kv_heads, kv_len, full_head_dim),
                torch.randn(1, kv_heads, kv_len, full_head_dim),
            ),
            "sliding_attention": (
                torch.randn(1, kv_heads, kv_len, sliding_head_dim),
                torch.randn(1, kv_heads, kv_len, sliding_head_dim),
            ),
        },
        "use_cache": False,
    }


class _RecordingAutoClass:
    """Record ``from_pretrained`` calls and return a result or raise an error."""

    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls: list[tuple[str, dict]] = []

    def from_pretrained(self, name, **kwargs):
        self.calls.append((name, kwargs))
        if self.error is not None:
            raise self.error
        return self.result


class _TwoStepAssistantRange(MinMaxObserver):
    def collection_steps(self):
        return (CollectionStep("range"), CollectionStep("refine"))


class TestGemma4AssistantStaticCalibration(unittest.TestCase):
    def test_static_only_does_not_load_target_or_require_draft_calls(self):
        adapter = Gemma4AssistantAdapter()
        prepared = prepare(torch.nn.Linear(2, 2), PTQConfig(activation=no_quant()))
        ctx = RecipeContext(cfg={}, adapter=adapter, model=prepared)
        ctx.tokenizer = types.SimpleNamespace(pad_token_id=0)
        with patch.object(adapter, "_load_target_model") as load_target:
            report = adapter.calibrate_prepared_model(ctx, prepared, {})
        self.assertEqual(report.runtime_passes, 0)
        load_target.assert_not_called()
        convert(prepared)


class TestGemma4AssistantCausalLMLoader(unittest.TestCase):
    """``_load_causal_lm`` uses one auto class and never retries another."""

    def test_loader_failure_propagates_without_image_text_retry(self):
        for error in (
            ValueError("synthetic unrecognized config"),
            OSError("synthetic missing repository"),
            RuntimeError("synthetic loader failure"),
        ):
            with self.subTest(error=type(error).__name__):
                causal = _RecordingAutoClass(error=error)
                image_text = _RecordingAutoClass(result=object())
                with (
                    patch("transformers.AutoModelForCausalLM", causal),
                    patch("transformers.AutoModelForImageTextToText", image_text),
                ):
                    with self.assertRaises(type(error)) as raised:
                        _load_causal_lm("org/fake-target", dtype=torch.float32)

                self.assertIs(raised.exception, error)
                self.assertIsNone(raised.exception.__context__)
                self.assertEqual(len(causal.calls), 1)
                self.assertEqual(image_text.calls, [])

    def test_successful_load_forwards_arguments_once(self):
        model = object()
        causal = _RecordingAutoClass(result=model)
        image_text = _RecordingAutoClass(result=object())
        with (
            patch("transformers.AutoModelForCausalLM", causal),
            patch("transformers.AutoModelForImageTextToText", image_text),
        ):
            result = _load_causal_lm(
                "org/fake-target",
                dtype=torch.float32,
                trust_remote_code=True,
                token="hf_fake",
                cache_dir="fake-cache-dir",
            )

        self.assertIs(result, model)
        self.assertEqual(
            causal.calls,
            [
                (
                    "org/fake-target",
                    {
                        "dtype": torch.float32,
                        "trust_remote_code": True,
                        "token": "hf_fake",
                        "cache_dir": "fake-cache-dir",
                    },
                )
            ],
        )
        self.assertEqual(image_text.calls, [])


class TestGemma4AssistantAdapterRegistry(unittest.TestCase):
    def test_adapter_registry_returns_gemma4_assistant(self):
        self.assertIsInstance(get_adapter("gemma4_assistant"), Gemma4AssistantAdapter)
        self.assertIsInstance(get_adapter("gemma4-assistant"), Gemma4AssistantAdapter)

    def test_target_path_env_overrides_config(self):
        cfg = {"target_model": {"name_or_path": "from-config"}}
        with patch.dict(os.environ, {TARGET_MODEL_ENV_VAR: "from-env"}):
            self.assertEqual(
                Gemma4AssistantAdapter._resolve_target_path(cfg), "from-env"
            )
        env_without_target = {
            key: value
            for key, value in os.environ.items()
            if key != TARGET_MODEL_ENV_VAR
        }
        with patch.dict(os.environ, env_without_target, clear=True):
            self.assertEqual(
                Gemma4AssistantAdapter._resolve_target_path(cfg), "from-config"
            )
            with self.assertRaisesRegex(ValueError, "target_model"):
                Gemma4AssistantAdapter._resolve_target_path({})


class TestGemma4AssistantExampleConfigs(unittest.TestCase):
    def test_quantize_config_parses_with_expected_contract(self):
        cfg = load_recipe_config(_CONFIG_DIR / "gemma4_e2b_assistant_quantize.yaml")
        self.assertEqual(cfg["model"]["family"], "gemma4_assistant")
        self.assertEqual(
            cfg["model"]["name_or_path"], "google/gemma-4-E2B-it-assistant"
        )
        self.assertEqual(cfg["target_model"]["name_or_path"], "google/gemma-4-E2B-it")
        assistant_args = cfg["model_args"]["assistant"]
        self.assertEqual(assistant_args["batch_size"], 1)
        self.assertEqual(assistant_args["query_length"], 1)
        # The bidirectional sliding overlay is inclusive: the capacity must
        # exceed sliding_window (512) by at least one.
        self.assertGreater(assistant_args["sliding_kv_length"], 512)

        ptq_stage = next(stage for stage in cfg["pipeline"] if stage["name"] == "ptq")
        self.assertEqual(ptq_stage["activation"], "int16")
        self.assertEqual(ptq_stage["linear_weight"], "uint8")
        self.assertTrue(ptq_stage["strict_wrap"])
        self.assertEqual(
            set(cfg["export"]["artifacts"]),
            {
                "ptq_checkpoint",
                "assistant_core_circle",
                "assistant_sparse_head",
                "assistant_manifest",
            },
        )

    def test_export_config_parses_with_expected_contract(self):
        cfg = load_recipe_config(_CONFIG_DIR / "gemma4_e2b_assistant_export.yaml")
        self.assertEqual(cfg["model"]["family"], "gemma4_assistant")
        self.assertEqual(cfg["pipeline"], [])
        self.assertIn("assistant_core_circle", cfg["export"]["artifacts"])


@unittest.skipUnless(_has_gemma4_assistant(), _SKIP_MSG)
class TestGemma4AssistantAdapterWithTinyModel(unittest.TestCase):
    def setUp(self):
        from tico.quantization.recipes.debug.wrapper_smoke.cases.gemma4_assistant import (
            make_tiny_gemma4_assistant_model,
        )

        torch.manual_seed(2032)
        self.adapter = Gemma4AssistantAdapter()
        self.fp_model = make_tiny_gemma4_assistant_model()

    def _converted_ctx(self, cfg: dict) -> RecipeContext:
        ctx = RecipeContext(cfg=cfg, adapter=self.adapter, model=self.fp_model)
        stage_cfg = next(
            stage for stage in cfg.get("pipeline", []) if stage["name"] == "ptq"
        )
        qcfg = self.adapter.build_ptq_config(ctx, stage_cfg)
        prepared = prepare(ctx.model, qcfg)
        with torch.no_grad():
            prepared(**_make_sample(self.fp_model))
        ctx.model = convert(prepared)
        return ctx

    def test_build_ptq_config_maps_stage_fields(self):
        ctx = RecipeContext(cfg={}, adapter=self.adapter, model=self.fp_model)
        qcfg = self.adapter.build_ptq_config(
            ctx,
            {
                "activation": "int16",
                "linear_weight": "uint4",
                "projection_weight": "uint8",
                "centroid_weight": "uint8",
                "lm_head_weight": "uint8",
                "norm_weight": "int16",
                "strict_wrap": True,
            },
        )
        self.assertEqual(qcfg.activation.dtype, DType.int(16))
        self.assertEqual(
            qcfg.overrides["model"]["layers"]["0"]["self_attn"]["q_proj"]["weight"]["dtype"],  # type: ignore[index]
            DType.uint(4),
        )
        self.assertEqual(
            qcfg.overrides["pre_projection"]["weight"]["dtype"],  # type: ignore[index]
            DType.uint(8),
        )
        self.assertEqual(
            sorted(qcfg.overrides["model"]["layers"]),  # type: ignore[arg-type]
            ["0", "1"],
        )

    def test_load_target_model_compares_backbone_hidden_size(self):
        """The target compatibility check must use the assistant's
        ``backbone_hidden_size`` (the target width it consumes), not the
        assistant's own, much smaller, text-config ``hidden_size``."""
        text_cfg = self.fp_model.config.get_text_config()
        backbone_hidden_size = int(self.fp_model.config.backbone_hidden_size)
        draft_hidden_size = int(text_cfg.hidden_size)
        # The tiny fixture keeps the two widths distinct so the wrong
        # comparison is observable.
        self.assertNotEqual(backbone_hidden_size, draft_hidden_size)

        class _FakeTarget(torch.nn.Module):
            def __init__(self, hidden_size: int):
                super().__init__()
                self.config = types.SimpleNamespace(
                    hidden_size=hidden_size, vocab_size=int(text_cfg.vocab_size)
                )

        def _ctx() -> RecipeContext:
            return RecipeContext(
                cfg={"target_model": {"name_or_path": "fake-target"}},
                adapter=self.adapter,
                model=self.fp_model,
            )

        module = "tico.quantization.recipes.adapters.gemma4_assistant._load_causal_lm"
        matching = _FakeTarget(backbone_hidden_size)
        with patch(module, return_value=matching):
            ctx = _ctx()
            self.assertIs(self.adapter._load_target_model(ctx), matching)
            self.assertIs(ctx.artifacts["gemma4_assistant_target_model"], matching)

        with patch(module, return_value=_FakeTarget(draft_hidden_size)):
            with self.assertRaisesRegex(ValueError, "backbone_hidden_size"):
                self.adapter._load_target_model(_ctx())

    def test_forward_calibration_streams_real_assisted_generation(self):
        """Calibration must route prompts through target.generate with the
        prepared assistant plugged in as the assistant model."""
        qcfg = self.adapter.build_ptq_config(
            RecipeContext(cfg={}, adapter=self.adapter, model=self.fp_model),
            {"activation": "int16", "linear_weight": "uint8"},
        )
        prepared = prepare(self.fp_model, qcfg)
        sample = _make_sample(prepared.wrapped)

        generate_calls = []

        class _FakeTarget:
            def generate(self, *, input_ids, attention_mask, assistant_model, **kw):
                generate_calls.append(
                    {"input_ids": input_ids, "attention_mask": attention_mask, **kw}
                )
                # Mimic the MTP candidate generator: call the assistant with
                # the exact draft kwargs twice per prompt.
                for _ in range(2):
                    assistant_model(**sample)
                return input_ids

        ctx = RecipeContext(
            cfg={
                "calibration": {"max_new_tokens": 4, "num_assistant_tokens": 2},
                "runtime": {"show_progress": False},
            },
            adapter=self.adapter,
            model=prepared,
        )
        ctx.tokenizer = type("Tok", (), {"pad_token_id": 0, "eos_token_id": 1})()

        # Calibration prompts follow the build_calibration_inputs contract: a
        # dict carrying input_ids and an explicit (possibly left-padded) mask.
        prompt = {
            "input_ids": torch.tensor([[0, 0, 5, 6]], dtype=torch.long),
            "attention_mask": torch.tensor([[0, 0, 1, 1]], dtype=torch.long),
        }
        with patch.object(
            Gemma4AssistantAdapter, "_load_target_model", return_value=_FakeTarget()
        ):
            self.adapter.forward_calibration(ctx, prepared, [prompt], desc="test")

        self.assertEqual(len(generate_calls), 1)
        self.assertEqual(generate_calls[0]["max_new_tokens"], 4)
        self.assertEqual(generate_calls[0]["pad_token_id"], 0)
        self.assertTrue(
            torch.equal(generate_calls[0]["input_ids"], prompt["input_ids"])
        )
        self.assertTrue(
            torch.equal(generate_calls[0]["attention_mask"], prompt["attention_mask"])
        )
        converted = convert(prepared)
        missing = [
            name
            for name, obs in converted.wrapped.named_observers()
            if hasattr(obs, "has_qparams") and not obs.has_qparams
        ]
        self.assertEqual(missing, [])

    def _runner_ctx(self, *, two_steps=False, evaluation=False):
        qcfg = self.adapter.build_ptq_config(
            RecipeContext(cfg={}, adapter=self.adapter, model=self.fp_model),
            {"activation": "int16", "linear_weight": "uint8"},
        )
        prepared = prepare(self.fp_model, qcfg)
        if two_steps:
            module = prepared.wrapped.pre_projection.wrapped
            old = module.obs_act_in
            module.obs_act_in = _TwoStepAssistantRange(
                name=old.name,
                dtype=old.dtype,
                qscheme=old.qscheme,
                channel_axis=old.channel_axis,
            )
        ctx = RecipeContext(
            cfg={
                "calibration": {
                    "max_new_tokens": 4,
                    "num_assistant_tokens": 2,
                    "max_assistant_calls": 3,
                },
                "runtime": {"show_progress": False},
                "evaluation": {"enabled": evaluation},
            },
            adapter=self.adapter,
            model=prepared,
            calibration_inputs=[
                {
                    "input_ids": torch.tensor([[0, token]]),
                    "attention_mask": torch.tensor([[0, 1]]),
                }
                for token in (5, 6, 7)
            ],
        )
        ctx.tokenizer = types.SimpleNamespace(pad_token_id=0, eos_token_id=1)
        return ctx, prepared

    def test_runner_replays_generation_with_aggregate_cap_and_rng(self):
        ctx, prepared = self._runner_ctx(two_steps=True, evaluation=True)
        sample = _make_sample(prepared.wrapped)
        original_config = prepared.wrapped.generation_config
        config_before = copy.deepcopy(original_config.to_dict())
        original_hooks = len(prepared.wrapped._forward_hooks)
        records = []
        configs = []
        rng_states = []

        class Target:
            def generate(self, *, input_ids, assistant_model, **kwargs):
                # A genuine wrapped assistant forward, reached indirectly from
                # the target's generation entrypoint. Sampling is pass-local.
                value = torch.rand_like(sample["inputs_embeds"])
                records.append((input_ids.clone(), value.clone()))
                rng_states.append(torch.get_rng_state())
                configs.append(assistant_model.generation_config.num_assistant_tokens)
                assistant_model.generation_config.num_assistant_tokens += 1
                for _ in range(2):
                    assistant_model(**{**sample, "inputs_embeds": value})
                return input_ids

        target = Target()
        ctx.artifacts["gemma4_assistant_target_model"] = target
        with patch.object(
            self.adapter, "_load_target_model", return_value=target
        ) as load:
            report = self.adapter.calibrate_prepared_model(ctx, prepared, {})
        self.assertEqual(report.runtime_passes, 2)
        self.assertEqual([p.calls for p in report.passes], [2, 2])
        self.assertEqual([p.items for p in report.passes], [2, 2])
        self.assertEqual(configs, [2, 3, 2, 3])
        self.assertTrue(torch.equal(torch.get_rng_state(), rng_states[1]))
        self.assertEqual([ids[0, -1].item() for ids, _ in records], [5, 6, 5, 6])
        self.assertTrue(torch.equal(records[0][1], records[2][1]))
        self.assertTrue(torch.equal(records[1][1], records[3][1]))
        self.assertFalse(torch.equal(records[0][1], records[1][1]))
        # Two draft forwards per prompt: callback count is intentionally four
        # while the model is called eight times across both passes.
        input_site = next(
            s
            for s in report.sites
            if s.observer.endswith("pre_projection.wrapped.obs_act_in")
        )
        self.assertEqual([step.observations for step in input_site.steps], [4, 4])
        one_step_site = next(
            s
            for s in report.sites
            if s.observer.endswith("pre_projection.wrapped.obs_act_out")
        )
        self.assertEqual([step.observations for step in one_step_site.steps], [4])
        load.assert_called_once()
        self.assertIs(ctx.artifacts["gemma4_assistant_target_model"], target)
        self.assertIs(prepared.wrapped.generation_config, original_config)
        self.assertEqual(original_config.to_dict(), config_before)
        self.assertEqual(len(prepared.wrapped._forward_hooks), original_hooks)
        convert(prepared)

    def test_runner_single_pass_matches_raw_statistics_and_frozen_grids(self):
        ctx, prepared = self._runner_ctx()
        qcfg = self.adapter.build_ptq_config(
            RecipeContext(cfg={}, adapter=self.adapter, model=self.fp_model),
            {"activation": "int16", "linear_weight": "uint8"},
        )
        manual = prepare(copy.deepcopy(self.fp_model), qcfg)
        sample = _make_sample(prepared.wrapped)
        calls = []

        class Target:
            def generate(self, *, input_ids, assistant_model, **kwargs):
                calls.append(input_ids.clone())
                for _ in range(2):
                    assistant_model(**sample)
                return input_ids

        with patch.object(self.adapter, "_load_target_model", return_value=Target()):
            self.adapter.forward_calibration(
                ctx, manual, ctx.calibration_inputs, desc="manual"
            )
            report = self.adapter.calibrate_prepared_model(ctx, prepared, {})
        self.assertEqual(report.runtime_passes, 1)
        self.assertEqual(report.passes[0].calls, 2)
        self.assertEqual([ids[0, -1].item() for ids in calls], [5, 6, 5, 6])
        manual_observers = dict(manual.wrapped.named_observers())
        runner_observers = dict(prepared.wrapped.named_observers())
        self.assertEqual(manual_observers.keys(), runner_observers.keys())
        for name, actual in runner_observers.items():
            reference = manual_observers[name]
            if hasattr(actual, "min_val"):
                self.assertTrue(torch.equal(actual.min_val, reference.min_val), name)
                self.assertTrue(torch.equal(actual.max_val, reference.max_val), name)
        convert(manual)
        convert(prepared)
        for name, actual in runner_observers.items():
            actual_state = actual.frozen_state
            reference_state = manual_observers[name].frozen_state
            self.assertEqual(actual.dtype, manual_observers[name].dtype, name)
            self.assertEqual(actual_state.policy, reference_state.policy, name)
            for field in ("scale", "zero_point"):
                actual_value = getattr(actual_state, field)
                reference_value = getattr(reference_state, field)
                if actual_value is not None:
                    self.assertTrue(torch.equal(actual_value, reference_value), name)
                else:
                    self.assertIsNone(reference_value, name)

    def test_runner_failure_cleans_resources_and_allows_fresh_retry(self):
        ctx, prepared = self._runner_ctx(two_steps=True)
        sample = _make_sample(prepared.wrapped)
        original_config = prepared.wrapped.generation_config
        original_hooks = len(prepared.wrapped._forward_hooks)

        class Target:
            fail = True

            def generate(self, *, input_ids, assistant_model, **kwargs):
                assistant_model(**sample)
                if self.fail:
                    raise ValueError("synthetic generation failure")
                return input_ids

        target = Target()
        with patch.object(self.adapter, "_load_target_model", return_value=target):
            ctx.artifacts["gemma4_assistant_target_model"] = target
            with self.assertRaisesRegex(RuntimeError, "synthetic generation failure"):
                self.adapter.calibrate_prepared_model(ctx, prepared, {})
            self.assertEqual(len(prepared.wrapped._forward_hooks), original_hooks)
            self.assertIs(prepared.wrapped.generation_config, original_config)
            self.assertNotIn("gemma4_assistant_target_model", ctx.artifacts)
            target.fail = False
            ctx.artifacts["gemma4_assistant_target_model"] = target
            report = self.adapter.calibrate_prepared_model(ctx, prepared, {})
        self.assertEqual([p.calls for p in report.passes], [3, 3])
        self.assertNotIn("gemma4_assistant_target_model", ctx.artifacts)
        self.assertEqual(len(prepared.wrapped._forward_hooks), original_hooks)
        convert(prepared)

    def test_runner_runtime_pass_without_draft_calls_is_error(self):
        ctx, prepared = self._runner_ctx()
        target = types.SimpleNamespace(generate=lambda **kwargs: None)
        with patch.object(self.adapter, "_load_target_model", return_value=target):
            with self.assertRaisesRegex(RuntimeError, "no assistant draft calls"):
                self.adapter.calibrate_prepared_model(ctx, prepared, {})
        self.assertEqual(len(prepared.wrapped._forward_hooks), 0)

    def test_export_dispatches_sparse_head_and_manifest(self):
        cfg: dict = {
            "model": {
                "family": "gemma4_assistant",
                "name_or_path": "tiny-synthetic-assistant",
            },
            "model_args": {
                "assistant": {
                    "batch_size": 1,
                    "query_length": 1,
                    "full_kv_length": 16,
                    "sliding_kv_length": 8,
                }
            },
            "pipeline": [
                {
                    "name": "ptq",
                    "enabled": True,
                    "activation": "int16",
                    "linear_weight": "uint8",
                }
            ],
            "export": {
                "enabled": True,
                "artifacts": [
                    "ptq_checkpoint",
                    "assistant_core_circle",
                    "assistant_sparse_head",
                    "assistant_manifest",
                ],
            },
        }
        ctx = self._converted_ctx(cfg)

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg["export"]["output_dir"] = tmpdir
            self.adapter.export(ctx)

            output_dir = Path(tmpdir)
            self.assertTrue((output_dir / "quantized_model.pt").exists())
            self.assertTrue((output_dir / "gemma4_assistant_core.q.circle").exists())
            artifact_path = output_dir / "gemma4_assistant_sparse_head.pt"
            manifest_path = output_dir / "gemma4_assistant_manifest.json"
            self.assertTrue(artifact_path.exists())
            self.assertTrue(manifest_path.exists())

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["static_shape"]["full_kv_length"], 16)
            self.assertEqual(manifest["static_shape"]["sliding_kv_length"], 8)
            self.assertEqual(
                manifest["core_artifact"], "gemma4_assistant_core.q.circle"
            )

            # I/O contracts are read back from the exported Circle graph. Inputs
            # keep the ABI names given to the example tensors; outputs follow
            # the positional ABI order with their actual quantized shapes.
            self.assertEqual(
                [entry["name"].split("::")[-1] for entry in manifest["inputs"]],
                list(GEMMA4_ASSISTANT_CORE_INPUT_NAMES),
            )
            assistant = ctx.model.wrapped
            self.assertEqual(
                [(entry["dtype"], entry["shape"]) for entry in manifest["outputs"]],
                [
                    ("int16", [1, 1, int(assistant.backbone_hidden_size)]),
                    ("int16", [1, 1, int(assistant.hidden_size)]),
                    ("int16", [1, 1, int(assistant.masked_embedding.num_centroids)]),
                ],
            )
            self.assertEqual(
                len(manifest["outputs"]), len(GEMMA4_ASSISTANT_CORE_OUTPUT_NAMES)
            )
            self.assertEqual(manifest["sparse_head"]["execution_location"], "host")
            self.assertTrue(manifest["sparse_head"]["token_ordering_sha256"])
            self.assertEqual(manifest["assistant_config"]["num_hidden_layers"], 2)

            artifact = torch.load(artifact_path, weights_only=False)
            self.assertEqual(artifact["lm_head_weight_dtype"], "uint8")
            self.assertEqual(artifact["lm_head_weight_channel_axis"], 0)
            self.assertTrue(artifact["tied_to_embedding"])

            # The dequantized artifact weight must equal the fake-quantized
            # tied LM-head weight used by the quantized eager path.
            from tico.quantization.wrapq.wrappers.gemma4_assistant.sparse_head import (
                Gemma4AssistantSparseHead,
            )

            # The artifact stores the integer weight; the host head dequantizes
            # it lazily, so compare the dequantized view.
            head = Gemma4AssistantSparseHead.from_artifact(artifact)
            expected = ctx.model.wrapped._lm_head_weight()
            torch.testing.assert_close(
                head._get_dequantized_weight(), expected, atol=1e-6, rtol=1e-6
            )

    def test_export_manifest_requires_core_circle_artifact(self):
        """The manifest reads I/O contracts from the Circle graph, so it must
        not be written when assistant_core_circle is not exported."""
        cfg: dict = {
            "model": {"family": "gemma4_assistant", "name_or_path": "tiny"},
            "model_args": {"assistant": {"full_kv_length": 16, "sliding_kv_length": 8}},
            "pipeline": [
                {"name": "ptq", "activation": "int16", "linear_weight": "uint8"}
            ],
            "export": {
                "enabled": True,
                "artifacts": ["assistant_sparse_head", "assistant_manifest"],
            },
        }
        ctx = self._converted_ctx(cfg)
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg["export"]["output_dir"] = tmpdir
            with self.assertRaisesRegex(RuntimeError, "assistant_core_circle"):
                self.adapter.export(ctx)
            self.assertFalse((Path(tmpdir) / "gemma4_assistant_manifest.json").exists())

    def test_export_core_circle_requires_converted_model(self):
        """Floating-point models must be rejected by artifact export."""
        cfg = {
            "model": {"family": "gemma4_assistant", "name_or_path": "tiny"},
            "model_args": {"assistant": {"full_kv_length": 16, "sliding_kv_length": 8}},
            "export": {
                "enabled": True,
                "artifacts": ["assistant_manifest"],
            },
        }
        ctx = RecipeContext(cfg=cfg, adapter=self.adapter, model=self.fp_model)
        with self.assertRaises((TypeError, RuntimeError)):
            self.adapter.export(ctx)


if __name__ == "__main__":
    unittest.main()
