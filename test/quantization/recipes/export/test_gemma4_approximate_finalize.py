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

"""Opted-in finalize composes real SDPA prefill and existing decode artifacts."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from tico.quantization import convert, prepare
from tico.quantization.config.ptq import PTQConfig
from tico.quantization.config.specs import affine
from tico.quantization.recipes.adapters.gemma4 import Gemma4Adapter
from tico.quantization.recipes.config import load_recipe_config, save_effective_config
from tico.quantization.recipes.context import RecipeContext
from tico.quantization.recipes.debug.export_regression import _state_contract
from tico.quantization.recipes.export.gemma4 import (
    _select_export_attention_layouts,
    _unwrap_gemma4_components,
)
from tico.quantization.recipes.export.gemma4_text_pipeline import (
    Gemma4CircleTextStage,
    load_gemma4_text_pipeline,
)
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.qscheme import QScheme
from tico.quantization.wrapq.wrappers.gemma4.export_adapters import (
    Gemma4LMHeadExportAdapter,
    Gemma4PLEEmbeddingExportAdapter,
    Gemma4PLEProjectionExportAdapter,
    Gemma4TokenEmbeddingExportAdapter,
)
from tico.quantization.wrapq.wrappers.gemma4.ple_embedding_host import (
    Gemma4PLEEmbeddingHostTable,
)
from tico.quantization.wrapq.wrappers.gemma4.quant_text_decoder_layer import (
    QuantGemma4TextDecoderLayer,
)
from tico.quantization.wrapq.wrappers.gemma4.static_vision_profile import (
    build_gemma4_static_vision_profile,
)
from tico.quantization.wrapq.wrappers.gemma4.utils import (
    resolve_gemma4_shared_kv_suffix,
)
from tico.utils.signature import ModelInputSpec
from torch import nn

from test.quantization.recipes.debug.test_static_gemma4_finalize import (
    cache_snapshot,
    make_batch,
    make_runtime,
)

from test.quantization.recipes.export.gemma4_numerical_reference import (
    assert_stage_numerical_reference,
)
from test.quantization.wrapq.wrappers.gemma4.test_quant_for_conditional_generation import (
    _make_vision_config,
)
from test.quantization.wrapq.wrappers.gemma4.test_quant_text_model import (
    _has_gemma4,
    _make_text_config,
)


def _make_quantized_model(*, ple=False, activation_dtype=None):
    """Freeze a tiny conditional model without checkpoint or remote assets."""
    from transformers.models.gemma4.configuration_gemma4 import Gemma4Config
    from transformers.models.gemma4.modeling_gemma4 import (
        Gemma4ForConditionalGeneration,
    )

    torch.manual_seed(416)
    config = Gemma4Config(
        text_config=_make_text_config(
            layer_types=["sliding_attention", "full_attention"] * 2,
            num_kv_shared_layers=2,
            hidden_size_per_layer_input=8 if ple else 0,
            vocab_size_per_layer_input=128,
            global_head_dim=8,
            sliding_window=3,
        ),
        vision_config=_make_vision_config(),
        audio_config=None,
        image_token_id=10,
    )
    args: dict[str, Any] = {
        "text": {"max_seq": 10},
        "vision": {
            "visual_start_idx": 0,
            "num_visual_tokens": 4,
            "max_soft_tokens": 4,
            "patch_grid_height": 4,
            "patch_grid_width": 4,
        },
    }
    model = prepare(
        Gemma4ForConditionalGeneration(config).eval(),
        PTQConfig(
            activation=affine(
                activation_dtype or DType.int(16),
                qscheme=(
                    QScheme.PER_TENSOR_ASYMM
                    if activation_dtype is not None and not activation_dtype.signed
                    else QScheme.PER_TENSOR_SYMM
                ),
            ),
            weight=affine(DType.int(16)),
            model_args={"text": args["text"]},
        ),
    ).eval()
    ids = torch.ones(1, 10, dtype=torch.long)
    ids[:, :4] = 10
    _, _, vision, text = _unwrap_gemma4_components(model)
    profile = build_gemma4_static_vision_profile(
        args, vision_config=vision.config, max_seq_len=10
    )
    pixels = torch.randn(1, profile.num_patches, profile.patch_vector_size)
    positions = profile.build_image_position_ids()
    with torch.no_grad():
        model(
            input_ids=ids,
            pixel_values=pixels,
            image_position_ids=positions,
            use_cache=True,
        )
        external = torch.randn(1, 10, 16)
        text(
            inputs_embeds=external,
            per_layer_inputs=(
                text.get_per_layer_inputs(ids, external) if ple else None
            ),
            use_cache=True,
        )
    model = convert(model).eval()
    args["attention"] = {"layout": "unrolled", "prefill_layout": "sdpa"}
    return model, args


def _make_wrapper_runtime(model, args, *, ple=False):
    qmodel, _, vision, text = _unwrap_gemma4_components(model)
    _select_export_attention_layouts(text, vision, args)
    runtime = make_runtime(ple=ple)
    runtime.finalize_compatibility = "approximate"
    runtime.text_model = text
    runtime.text_config = text.config
    runtime.token_embedding = Gemma4TokenEmbeddingExportAdapter(text)
    runtime.lm_head = Gemma4LMHeadExportAdapter(qmodel)
    runtime.ple_embedding = Gemma4PLEEmbeddingExportAdapter(text) if ple else None
    runtime.ple_projection = Gemma4PLEProjectionExportAdapter(text) if ple else None
    runtime.shared_kv_suffix_start, runtime.shared_kv_producers = (
        resolve_gemma4_shared_kv_suffix(text.layers)
    )
    observer = text.obs_per_layer_inputs if ple else None
    runtime.prefill_layers = nn.ModuleList(
        cast(QuantGemma4TextDecoderLayer, layer.wrapped).as_export_module(
            "prefill", per_layer_input_observer=observer
        )
        for layer in text.layers
    )
    runtime.decode_layers = nn.ModuleList(
        cast(QuantGemma4TextDecoderLayer, layer.wrapped).as_export_module(
            "decode", per_layer_input_observer=observer
        )
        for layer in text.layers
    )
    return runtime


def _export_model(
    model,
    args,
    root,
    *,
    split=False,
    finalize_compatibility="approximate",
    prefill_decode=True,
    ple_embedding_format="pt",
):
    adapter = Gemma4Adapter()
    cfg = {
        "model_args": {key: value for key, value in args.items() if key != "vision"},
        "export": {
            "enabled": True,
            "artifacts": ["circle_per_layer"],
            "output_dir": str(root),
            "max_seq_len": 10,
            "prefill_decode": prefill_decode,
            "finalize_compatibility": finalize_compatibility,
            "ple_embedding_format": ple_embedding_format,
            "ple_prefill_split": split,
            "vision": args["vision"],
        },
    }
    adapter.export(RecipeContext(cfg=cfg, adapter=adapter, model=model))
    save_effective_config(root / "effective_config.yaml", cfg)
    return json.loads((root / "text_pipeline.json").read_text())


class _LookupRange(nn.Module):
    def __init__(self, host, start, end):
        super().__init__()
        self.host, self.start, self.end = host, start, end

    def forward(self, input_ids):
        return self.host(input_ids, layer_start=self.start, layer_end=self.end)


def _load_projection(root, name):
    from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode

    path = root / name
    binary = path.read_bytes()
    spec = ModelInputSpec(binary)
    reference = CircleReferenceRuntime(binary)
    return Gemma4CircleTextStage(
        path,
        input_shapes=dict(zip(spec.names, map(list, spec.shapes))),
        output_shapes=[list(t.shape) for t in reference.output_tensors],
        execution_mode=ExecutionMode.FAKE_QUANTIZE,
    )


@unittest.skipUnless(_has_gemma4(), "Transformers Gemma4 is required")
class TestGemma4ApproximateFinalize(unittest.TestCase):
    _previous_hidden: torch.Tensor | None

    def setUp(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)

    def assert_cache_equal(self, runtime, expected):
        self.assertEqual(len(runtime.layer_caches), len(expected))
        for cache, pair in zip(runtime.layer_caches, expected):
            for value, reference in zip((cache.past_k, cache.past_v), pair):
                torch.testing.assert_close(value, reference, atol=0, rtol=0)

    def _assert_artifacts(self, root, manifest):
        self.assertEqual(manifest["schema_version"], 4)
        self.assertEqual(manifest["finalize_compatibility"], "approximate")
        self.assertTrue(manifest["finalize_supported"])
        self.assertTrue(manifest["finalize_is_approximate"])
        self.assertIsNone(manifest["finalize_unsupported_reason"])
        saved = load_recipe_config(root / "effective_config.yaml")
        self.assertEqual(saved["export"]["finalize_compatibility"], "approximate")
        self.assertEqual(list(root.glob("*finalize*.circle")), [])
        pipeline = load_gemma4_text_pipeline(root)
        for index, (spec, prefill, decode) in enumerate(
            zip(pipeline.layers, pipeline.prefill_layers, pipeline.decode_layers)
        ):
            prefill_stage = cast(Gemma4CircleTextStage, prefill)
            decode_stage = cast(Gemma4CircleTextStage, decode)
            self.assertEqual(spec["prefill_attention_layout"], "sdpa")
            self.assertEqual(spec["decode_attention_layout"], "unrolled")
            self.assertTrue(
                any(
                    op.custom_code == "SDPA"
                    for op in prefill_stage.runtime.program.operators
                )
            )
            self.assertFalse(
                any(
                    op.custom_code == "SDPA"
                    for op in decode_stage.runtime.program.operators
                )
            )
            if index >= pipeline.suffix_start:
                self.assertEqual(spec["finalize_artifact"], spec["decode_artifact"])
                self.assertIs(
                    pipeline.finalize_layers[index - pipeline.suffix_start], decode
                )
        return pipeline

    def _compare_decoder_stages(self, saved, reference, *, check_corruption=False):
        # Replay every local source operation on the saved numerical boundaries.
        # Independently accumulated wrapper/Circle logits need not be identical:
        # affine ties-even vs ties-away alone can propagate across many layers.
        visited = set()
        handles = []
        self._decoder_outputs: dict[tuple[str, int], Any] = {}
        self._head_inputs: list[torch.Tensor] = []
        self._head_outputs: list[torch.Tensor] = []
        self._reference_corruption_checked = False

        def hook(original, key):
            program = None

            def compare(stage, args, kwargs, actual):
                nonlocal program
                if program is None:
                    program = torch.export.export(original, args, kwargs, strict=False)
                assert_stage_numerical_reference(
                    stage,
                    original,
                    args,
                    kwargs,
                    exported_program=program,
                    actual_outputs=actual,
                )
                if (
                    check_corruption
                    and key == ("prefill", 0)
                    and not self._reference_corruption_checked
                ):
                    self._assert_reference_rejects_corruption(
                        stage, original, args, kwargs, program
                    )
                    self._reference_corruption_checked = True
                visited.add(key)
                if key[0] == "head":
                    self.assertEqual(self._seen_calls, self._expected_calls)
                    self._head_inputs.append(args[0].clone())
                    self._head_outputs.append(actual.clone())
                else:
                    self._seen_calls.append(key)
                    for value, expected in zip(
                        kwargs["position_embeddings"], self._expected_rope[key[1]]
                    ):
                        torch.testing.assert_close(value, expected, atol=0, rtol=0)
                    if self._previous_hidden is not None:
                        incoming = kwargs["hidden_states"]
                        expected = self._previous_hidden
                        if expected.shape[1] != incoming.shape[1]:
                            expected = expected[
                                :,
                                self._last_valid_position : self._last_valid_position
                                + 1,
                            ]
                        torch.testing.assert_close(incoming, expected, atol=0, rtol=0)
                    self._previous_hidden = (
                        actual[0] if isinstance(actual, tuple) else actual
                    )
                    self._decoder_outputs[key] = actual

            return compare

        for phase, modules, originals in (
            ("prefill", saved.prefill_layers, reference.prefill_layers),
            ("decode", saved.decode_layers, reference.decode_layers),
            ("head", (saved.lm_head,), (reference.lm_head,)),
        ):
            for index, (stage, original) in enumerate(zip(modules, originals)):
                handle = stage.register_forward_hook(
                    hook(original, (phase, index)), with_kwargs=True
                )
                self.addCleanup(handle.remove)
                handles.append(handle)
        return visited, handles

    def _expect_calls(self, saved, batch=None, *, last_only=False):
        if batch is None:
            _, rope = saved.build_decode_masks_and_rope(
                batch_size=1, dtype=torch.float32
            )
            boundary = 0
            self._last_valid_position = 0
        else:
            _, rope = saved.build_prefill_masks_and_rope(
                batch["llm_input_ids"], batch["attention_mask"]
            )
            boundary = (
                saved.shared_kv_suffix_start if last_only else len(saved.prefill_layers)
            )
            self._last_valid_position = int(batch["valid_length"].item()) - 1
        self._expected_calls = [
            ("prefill" if index < boundary else "decode", index)
            for index in range(len(saved.prefill_layers))
        ]
        self._expected_rope = {
            index: tuple(
                (
                    value[:, self._last_valid_position : self._last_valid_position + 1]
                    if index >= boundary and batch is not None
                    else value
                )
                for value in rope[layer_type]
            )
            for index, layer_type in enumerate(saved.text_config.layer_types)
        }
        self._seen_calls: list[tuple[str, int]] = []
        self._previous_hidden = None

    def _assert_reference_rejects_corruption(
        self, stage, original, args, kwargs, program
    ):
        bound = stage.input_spec.bind(args, kwargs, check=False)
        trace = stage.runtime.run(bound, mode=stage.execution_mode, trace=True)
        assert trace.tensor_values is not None
        first = stage.runtime.program.operators[0].outputs[0]
        grid = stage.runtime.program.tensor(first).quantization
        assert grid is not None and len(grid.scale) == 1
        for off_grid in (False, True):
            values = dict(trace.tensor_values)
            corrupted = values[first].copy()
            if off_grid:
                # One ULP is numerically tiny, but is not a serialized grid value.
                corrupted.flat[0] = np.nextafter(corrupted.flat[0], np.float32(np.inf))
                message = "Off-grid saved boundary"
            else:
                # Stay on the INT16 grid, changing the arithmetic result instead.
                code = 0 if abs(float(corrupted.flat[0])) > grid.scale[0] else 16384
                corrupted.flat[0] = np.float32(code * grid.scale[0])
                message = "Operation-local numerical reference failed"
            values[first] = corrupted
            with (
                self.subTest(off_grid=off_grid),
                self.assertRaisesRegex(AssertionError, message),
            ):
                assert_stage_numerical_reference(
                    stage,
                    original,
                    args,
                    kwargs,
                    exported_program=program,
                    trace_values=values,
                )

    def _assert_last_token_logits(self, saved, actual, *, phase, valid_len):
        last_index = len(saved.prefill_layers) - 1
        output = self._decoder_outputs[(phase, last_index)]
        hidden = output[0] if isinstance(output, tuple) else output
        selected = (
            hidden if hidden.shape[1] == 1 else hidden[:, valid_len - 1 : valid_len]
        )
        torch.testing.assert_close(self._head_inputs[-1], selected, atol=0, rtol=0)
        expected = self._head_outputs[-1][:, -1, :]
        cap = saved.text_config.final_logit_softcapping
        if cap is not None:
            expected = torch.tanh(expected / cap) * cap
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def _assert_decode_cache(self, saved, previous, previous_lengths, *, position):
        # Storage is owned by actual serialized producer deltas. Check host
        # copies/rolling exactly, independently of source arithmetic rounding.
        for index, (cache, old_pair, filled) in enumerate(
            zip(saved.layer_caches, previous, previous_lengths)
        ):
            spec = saved._text_pipeline.layers[index]
            if spec["is_shared"]:
                self.assertEqual(cache.past_k.numel(), 0)
                self.assertEqual(cache.past_v.numel(), 0)
                self.assertEqual(cache.retained_len, 0)
                continue
            delta = self._decoder_outputs[("decode", index)][1:]
            for actual, old, current in zip(
                (cache.past_k, cache.past_v), old_pair, delta
            ):
                expected = torch.zeros_like(old)
                if spec["sliding_window"] is not None:
                    retained = min(filled, old.shape[2] - 1)
                    expected[:, :, :retained] = old[:, :, filled - retained : filled]
                    expected[:, :, retained : retained + 1] = current
                else:
                    expected.copy_(old)
                    expected[:, :, position : position + 1] = current
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            self.assertEqual(
                cache.retained_len, min(position + 1, cache.past_k.shape[2])
            )

    def test_quantized_production_export_full_finalize_and_decode(self):
        model, args = _make_quantized_model()
        reference = _make_wrapper_runtime(model, args)
        frozen = _state_contract(reference.text_model)
        batch = make_batch(4)
        with torch.no_grad(), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = _export_model(model, args, root)
            pipeline = self._assert_artifacts(root, manifest)
            saved = _make_wrapper_runtime(model, args)
            saved.use_text_pipeline(str(root))
            visited, handles = self._compare_decoder_stages(
                saved, reference, check_corruption=True
            )
            produced = {}
            for index, module in enumerate(saved.prefill_layers):
                if index in saved.shared_kv_producers:
                    continue

                def capture(module, inputs, outputs, index=index):
                    produced[index] = (outputs[1].clone(), outputs[2].clone())

                handles.append(module.register_forward_hook(capture))
            for last_only in (False, True):
                self._expect_calls(saved, batch, last_only=last_only)
                actual = saved.prefill(batch, last_token_only=last_only)
                self.assertTrue(torch.isfinite(actual).all())
                self._assert_last_token_logits(
                    saved,
                    actual,
                    phase="decode" if last_only else "prefill",
                    valid_len=4,
                )
                self.assertEqual(saved.past_len, 4)
                for index, cache in enumerate(saved.layer_caches):
                    if index in saved.shared_kv_producers:
                        self.assertEqual(cache.past_k.numel(), 0)
                        self.assertEqual(cache.past_v.numel(), 0)
                        self.assertEqual(cache.retained_len, 0)
                        continue
                    retained = min(4, cache.past_k.shape[2])
                    self.assertEqual(cache.retained_len, retained)
                    for value, output in zip(
                        (cache.past_k, cache.past_v), produced[index]
                    ):
                        expected_cache = torch.zeros_like(value)
                        start = 4 - retained if index == 0 else 0
                        expected_cache[:, :, :retained] = output[
                            :, :, start : start + retained
                        ]
                        torch.testing.assert_close(
                            value, expected_cache, atol=0, rtol=0
                        )
                previous = cache_snapshot(saved)
                previous_lengths = [cache.retained_len for cache in saved.layer_caches]
                self._expect_calls(saved)
                actual = saved.decode_one(torch.tensor([[17]]))
                self._assert_last_token_logits(
                    saved, actual, phase="decode", valid_len=1
                )
                self._assert_decode_cache(saved, previous, previous_lengths, position=4)
                self.assertEqual(saved.past_len, 5)
            self.assertTrue({("prefill", i) for i in range(4)} <= visited)
            self.assertTrue({("decode", i) for i in range(4)} <= visited)
            self.assertIn(("head", 0), visited)
            self.assertTrue(self._reference_corruption_checked)
            for handle in handles:
                handle.remove()
            self.assertEqual(_state_contract(reference.text_model), frozen)
            strict_request = _make_wrapper_runtime(model, args)
            strict_request._requested_finalize_compatibility = "strict"
            with self.assertRaisesRegex(ValueError, "finalize_compatibility conflicts"):
                strict_request.use_text_pipeline(str(root))
            self.assertEqual(strict_request.past_len, 0)
            self.assertEqual(strict_request.layer_caches, [])
            path = root / "text_pipeline.json"
            invalid_topology = copy.deepcopy(manifest)
            invalid_topology["layers"][2]["producer_index"] = 1
            path.write_text(json.dumps(invalid_topology))
            with self.assertRaisesRegex(ValueError, "producer contract"):
                load_gemma4_text_pipeline(root)
            invalid_capacity = copy.deepcopy(manifest)
            invalid_capacity["layers"][2]["decode_capacity"] = 9
            path.write_text(json.dumps(invalid_capacity))
            with self.assertRaisesRegex(ValueError, "decode capacity"):
                load_gemma4_text_pipeline(root)
            manifest["finalize_is_approximate"] = False
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "approximation"):
                load_gemma4_text_pipeline(root)
            manifest["finalize_supported"] = False
            manifest["finalize_unsupported_reason"] = "disabled by export"
            path.write_text(json.dumps(manifest))
            unsupported = load_gemma4_text_pipeline(root)
            self.assertFalse(unsupported.finalize_supported)
            self.assertFalse(unsupported.finalize_is_approximate)
            manifest["schema_version"] = 3
            manifest["finalize_supported"] = True
            manifest["finalize_is_approximate"] = True
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "legacy|Legacy|schema"):
                load_gemma4_text_pipeline(root)
            manifest.pop("finalize_compatibility")
            manifest.pop("finalize_is_approximate")
            path.write_text(json.dumps(manifest))
            strict_legacy = load_gemma4_text_pipeline(root)
            self.assertFalse(strict_legacy.finalize_supported)
            approximate_request = _make_wrapper_runtime(model, args)
            approximate_request.prefill(batch, last_token_only=False)
            previous = cache_snapshot(approximate_request)
            previous_caches = approximate_request.layer_caches
            approximate_request._requested_finalize_compatibility = "approximate"
            with self.assertRaisesRegex(ValueError, "finalize_compatibility conflicts"):
                approximate_request.use_text_pipeline(str(root))
            self.assertEqual(approximate_request.past_len, 4)
            self.assertIs(approximate_request.layer_caches, previous_caches)
            self.assert_cache_equal(approximate_request, previous)
            self.assertIs(pipeline.finalize_layers[0], pipeline.decode_layers[2])

    def test_strict_sdpa_split_ple_export_rejects_before_writing_artifacts(self):
        model, args = _make_quantized_model(ple=True)
        with torch.no_grad(), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "matching prefill/decode"):
                _export_model(
                    model, args, root, split=True, finalize_compatibility="strict"
                )
            self.assertEqual(list(root.iterdir()), [])
            with self.assertRaisesRegex(ValueError, "shared .pt host lookup"):
                _export_model(
                    model, args, root, split=True, ple_embedding_format="circle"
                )
            self.assertEqual(list(root.iterdir()), [])
            with self.assertRaisesRegex(ValueError, "requires export.prefill_decode"):
                _export_model(model, args, root, split=True, prefill_decode=False)
            self.assertEqual(list(root.iterdir()), [])

    def test_approximate_export_keeps_sdpa_operand_storage_restrictions(self):
        from tico.utils.errors import InvalidArgumentError

        model, args = _make_quantized_model(activation_dtype=DType.uint(8))
        with torch.no_grad(), tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(InvalidArgumentError, "SDPA.*affine INT16"):
                _export_model(model, args, Path(tmp))

    def test_quantized_split_ple_saved_pipeline_preserves_finalize_contract(self):
        model, args = _make_quantized_model(ple=True)
        reference = _make_wrapper_runtime(model, args, ple=True)
        frozen = _state_contract(reference.text_model)
        batch = make_batch(4)
        with torch.no_grad(), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = _export_model(model, args, root, split=True)
            self._assert_artifacts(root, manifest)
            ple_manifest = json.loads((root / "ple_pipeline.json").read_text())
            self.assertEqual(ple_manifest["schema_version"], 2)
            self.assertTrue(ple_manifest["ple_prefill_split"])
            self.assertEqual(ple_manifest["suffix_start"], 2)
            self.assertTrue((root / "ple_projection_prefill_prefix.q.circle").is_file())
            self.assertTrue((root / "ple_projection_prefill_suffix.q.circle").is_file())
            self.assertFalse((root / "ple_projection_prefill.q.circle").exists())
            saved = _make_wrapper_runtime(model, args, ple=True)
            saved.use_text_pipeline(str(root))
            visited, _ = self._compare_decoder_stages(saved, reference)
            # The decoder loader intentionally keeps frontend ownership with
            # its caller. Install the actual exported split projection stages.
            host = Gemma4PLEEmbeddingHostTable.from_artifact(
                root / "ple_embedding.q.pt"
            )
            saved._selective_ple_embedding = host
            saved._split_ple_stages = (
                _LookupRange(host, 0, 2),
                _load_projection(root, "ple_projection_prefill_prefix.q.circle"),
                _LookupRange(host, 2, 4),
                _load_projection(root, "ple_projection_prefill_suffix.q.circle"),
            )
            for stage, start, end in (
                (saved._split_ple_stages[1], 0, 2),
                (saved._split_ple_stages[3], 2, 4),
            ):
                original = Gemma4PLEProjectionExportAdapter(
                    reference.text_model, layer_start=start, layer_end=end
                )

                def projection_reference(
                    stage, args, kwargs, actual, original=original
                ):
                    assert_stage_numerical_reference(
                        stage, original, args, kwargs, actual_outputs=actual
                    )

                handle = stage.register_forward_hook(
                    projection_reference, with_kwargs=True
                )
                self.addCleanup(handle.remove)
            self._expect_calls(saved, batch, last_only=True)
            actual_unsplit = saved.prefill(batch, last_token_only=True)
            caches = cache_snapshot(saved)
            self._expect_calls(saved, batch, last_only=True)
            actual = saved.prefill(batch, last_token_only=True, ple_prefill_split=True)
            self.assertTrue(torch.isfinite(actual).all())
            torch.testing.assert_close(actual, actual_unsplit, atol=1e-5, rtol=1e-5)
            self._assert_last_token_logits(saved, actual, phase="decode", valid_len=4)
            self.assert_cache_equal(saved, caches)
            self.assertEqual(saved.past_len, 4)
            for cache in saved.layer_caches[2:]:
                self.assertEqual(cache.past_k.numel(), 0)
                self.assertEqual(cache.retained_len, 0)
            self.assertTrue({("prefill", 0), ("prefill", 1)} <= visited)
            self.assertTrue({("decode", 2), ("decode", 3)} <= visited)
            previous_lengths = [cache.retained_len for cache in saved.layer_caches]
            self._expect_calls(saved)
            actual_decode = saved.decode_one(torch.tensor([[17]]))
            self._assert_last_token_logits(
                saved, actual_decode, phase="decode", valid_len=1
            )
            self._assert_decode_cache(saved, caches, previous_lengths, position=4)
            self.assertEqual(saved.past_len, 5)
            self.assertTrue({("decode", i) for i in range(4)} <= visited)
            self.assertIn(("head", 0), visited)
            self.assertEqual(_state_contract(reference.text_model), frozen)


if __name__ == "__main__":
    unittest.main()
