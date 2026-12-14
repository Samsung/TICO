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

"""Checkpoint-free numerical and serialized compact vision regressions."""

import json
import tempfile
import unittest
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import torch

from tico.circle import CircleDocument
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode
from tico.quantization.config.ptq import PTQConfig
from tico.quantization.config.specs import affine
from tico.quantization.recipes.export.gemma4 import _export_gemma4_vision_stages
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.wrappers.gemma4.static_vision_profile import (
    Gemma4StaticVisionProfile,
)
from tico.quantization.wrapq.wrappers.gemma4.vision_split_export import (
    build_gemma4_vision_split_export_bundle,
)
from torch.utils._pytree import tree_flatten

from test.quantization.recipes.export.test_export_gemma4_vision_encoder import (
    _has_gemma4_vision,
    _observer_state,
    TinyVisionOwner,
)
from test.quantization.wrapq.wrappers.gemma4.test_quant_vision_model import (
    _make_vision_config,
)


def _profile():
    return Gemma4StaticVisionProfile(
        name="custom",
        visual_start_idx=1,
        num_visual_tokens=2,
        max_soft_tokens=3,
        patch_grid_height=2,
        patch_grid_width=4,
        patch_size=1,
        pooling_kernel_size=2,
    )


def _error_metrics(expected, actual):
    """Measure differences independently of assert_close."""
    lhs, rhs = expected.detach().double().flatten(), actual.detach().double().flatten()
    error = rhs - lhs
    return {
        "max_abs": error.abs().max().item(),
        "mean_abs": error.abs().mean().item(),
        "relative_l2": (error.norm() / lhs.norm().clamp_min(1e-30)).item(),
        "cosine": torch.nn.functional.cosine_similarity(lhs, rhs, dim=0).item(),
    }


def _inputs(profile):
    pixels = torch.rand(1, profile.num_patches, profile.patch_vector_size)
    # Black patches remain valid; nonzero dummy values prove coordinates own
    # compaction rather than a test on pixel magnitudes.
    pixels[:, 0] = 0
    pixels[:, profile.num_valid_patches :] = 0.875
    return pixels, profile.build_image_position_ids()


def _serialized_owner(profile, *, weight_dtype=None):
    """One real layer/head covers composition while limiting conversion cost."""
    vision_args = profile.to_vision_model_args()
    vision_args.pop("profile")
    config = PTQConfig(
        activation=affine(DType.int(16)),
        weight=affine(weight_dtype or DType.int(16)),
        model_args={"vision": vision_args},
    )
    return TinyVisionOwner(
        vision_config=_make_vision_config(
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=1,
            num_key_value_heads=1,
            head_dim=8,
            patch_size=1,
        ),
        qcfg=config,
    ).eval()


def _stages(model, pixels, positions):
    """Capture actual eager layer boundaries and position lookup results."""
    vision = model.vision_tower
    patch = vision.patch_embedder.wrapped
    values = {}
    padding = (positions == -1).all(-1)
    values["position_embeddings"] = patch._quant_position_embeddings(positions, padding)
    values["patch_projection"] = patch._project_pixel_values(pixels)
    values["rope_cos"], values["rope_sin"] = (
        vision.encoder.wrapped._gather_position_embeddings(positions)
    )
    handles = [
        vision.patch_embedder.register_forward_hook(
            lambda _m, _args, output: values.update(patch_embeddings=output.detach())
        ),
        vision.pooler.register_forward_hook(
            lambda _m, _args, output: values.update(
                pooled=output[0][output[1]].detach()
            )
        ),
    ]
    for index, layer in enumerate(vision.encoder.wrapped.layers):
        handles.append(
            layer.register_forward_hook(
                lambda _m, _args, output, key=f"layer_{index}": values.update(
                    {key: output.detach()}
                )
            )
        )
    try:
        values["projected"] = model(pixels, positions).detach()
    finally:
        for handle in handles:
            handle.remove()
    return values


@unittest.skipUnless(_has_gemma4_vision(), "transformers Gemma4 vision is unavailable")
class TestGemma4VisionPatchCompaction(unittest.TestCase):
    """Real attention, residuals and pool math retain valid token semantics."""

    def setUp(self):
        rng = torch.get_rng_state()
        self.addCleanup(torch.set_rng_state, rng)
        torch.manual_seed(1134)
        self.profile = _profile()
        self.pixels, self.positions = _inputs(self.profile)

    def _assert_state_equal(self, before, model):
        after = _observer_state(model)
        for name, expected in before.items():
            lhs, lhs_spec = tree_flatten(expected)
            rhs, rhs_spec = tree_flatten(after[name])
            self.assertEqual(lhs_spec, rhs_spec)
            for left, right in zip(lhs, rhs):
                if isinstance(left, torch.Tensor):
                    torch.testing.assert_close(left, right, atol=0, rtol=0)
                else:
                    self.assertEqual(left, right)

    def test_float_each_layer_and_spatial_pooling(self):
        self.metrics = {}
        for layout in ("unrolled", "sdpa"):
            config = PTQConfig(model_args={"vision": {"attention": {"layout": layout}}})
            rng = torch.get_rng_state()
            generic = TinyVisionOwner(qcfg=config).eval()
            torch.set_rng_state(rng)
            vision_args = {
                key: value
                for key, value in self.profile.to_vision_model_args().items()
                if key != "profile"
            }
            vision_args["attention"] = {"layout": layout}
            model = TinyVisionOwner(
                qcfg=PTQConfig(model_args={"vision": vision_args})
            ).eval()
            with torch.no_grad():
                baseline = _stages(generic, self.pixels, self.positions)
                pixels, positions = self.profile.compact_inputs(
                    self.pixels, self.positions
                )
                candidate = _stages(model, pixels, positions)
                for name, expected in baseline.items():
                    actual = candidate[name]
                    if expected.ndim == 3:
                        expected = expected[:, : self.profile.num_valid_patches]
                    with self.subTest(layout=layout, boundary=name):
                        # S-dependent GEMM/softmax reduction order permits FP32
                        # roundoff, using the same bounds as nearby FP32 tests.
                        torch.testing.assert_close(
                            actual, expected, atol=1e-5, rtol=1e-5
                        )
                        self.metrics[f"{layout}/{name}"] = _error_metrics(
                            expected, actual
                        )
                for spatial in (False, True):
                    bundle = build_gemma4_vision_split_export_bundle(
                        model,
                        pixel_position_ids=positions,
                        spatial_pooling=spatial,
                        static_profile=self.profile,
                    )
                    actual = bundle.monolithic(pixels)
                    torch.testing.assert_close(
                        actual, baseline["projected"], atol=1e-5, rtol=1e-5
                    )
                    self.assertEqual(
                        tuple(bundle.pooler(bundle.patch_embedder(pixels)).shape),
                        (1, 2, 8),
                    )
                    self.assertEqual(
                        tuple(bundle.position_embeddings_cos.shape), (1, 8, 4)
                    )

    def test_static_forms_share_fresh_w4a16_calibration(self):
        config = PTQConfig(
            activation=affine(DType.int(16)),
            weight=affine(DType.uint(4)),
            model_args={
                "vision": {
                    key: value
                    for key, value in self.profile.to_vision_model_args().items()
                    if key != "profile"
                }
            },
        )
        initial_rng = torch.get_rng_state()
        q0 = TinyVisionOwner(qcfg=config).eval()
        torch.set_rng_state(initial_rng)
        q2 = TinyVisionOwner(qcfg=config).eval()
        pixels, positions = self.profile.compact_inputs(self.pixels, self.positions)
        with torch.no_grad():
            fp = q0(pixels, positions)
            q0.enable_calibration()
            q0(self.pixels, self.positions)
            q0.freeze_qparams()
            q2.enable_calibration()
            q2(pixels, positions)
            q2.freeze_qparams()
            frozen = _observer_state(q0)
            baseline = q0(self.pixels, self.positions)
            reused = q0(pixels, positions)
            fresh = q2(pixels, positions)
            self.quant_metrics = {
                "padded_vs_float": _error_metrics(fp, baseline),
                "compact_vs_padded": _error_metrics(baseline, reused),
                "fresh_compact_vs_float": _error_metrics(fp, fresh),
            }
            # Canonical padded and compact inputs collect identical compact
            # statistics and execute the same graph with fresh calibration.
            torch.testing.assert_close(fresh, baseline, atol=0, rtol=0)
            torch.testing.assert_close(reused, baseline, atol=0, rtol=0)
            self.assertTrue(torch.isfinite(reused).all())
            self.assertTrue(torch.isfinite(fresh).all())
            self._assert_state_equal(frozen, q0)

    def test_multimodal_prefill_and_greedy_generation(self):
        """The unchanged HF text path consumes the same visual tokens."""
        from transformers.models.gemma4.modeling_gemma4 import (
            Gemma4ForConditionalGeneration,
        )

        from test.quantization.wrapq.wrappers.gemma4.test_quant_model import (
            _make_gemma4_config,
        )

        config = _make_gemma4_config()
        model = Gemma4ForConditionalGeneration(config).eval()
        with torch.no_grad():
            model.model.vision_tower.std_bias.zero_()
            model.model.vision_tower.std_scale.fill_(1)
        profile = _profile()
        # Reuse the actual tiny HF configuration's flattened patch width.
        pixels = torch.rand(
            1, profile.num_patches, 3 * config.vision_config.patch_size**2
        )
        positions = profile.build_image_position_ids()
        compact_pixels = pixels[:, : profile.num_valid_patches]
        compact_positions = positions[:, : profile.num_valid_patches]
        ids = torch.tensor([[2, config.image_token_id, config.image_token_id, 5]])
        common = {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "use_cache": False,
        }
        padded_args = {
            **common,
            "pixel_values": pixels,
            "image_position_ids": positions,
        }
        compact_args = {
            **common,
            "pixel_values": compact_pixels,
            "image_position_ids": compact_positions,
        }
        with torch.no_grad():
            baseline = model(**padded_args).logits
            candidate = model(**compact_args).logits
            torch.testing.assert_close(candidate, baseline, atol=1e-5, rtol=1e-5)
            self.prefill_metrics = _error_metrics(baseline, candidate)
            padded_tokens = model.generate(
                **padded_args, max_new_tokens=3, do_sample=False
            )
            compact_tokens = model.generate(
                **compact_args, max_new_tokens=3, do_sample=False
            )
            torch.testing.assert_close(compact_tokens, padded_tokens, atol=0, rtol=0)
            self.generated_tokens = compact_tokens.tolist()

    def test_static_and_previous_compact_vision_boundaries(self):
        """Compare old masked compact math with the model-level static contract."""
        self.mask_metrics = {}
        for dtype, quantized in (
            (torch.float32, False),
            (torch.bfloat16, False),
            (torch.float32, True),
        ):
            rng = torch.get_rng_state()
            generic = (
                TinyVisionOwner(
                    qcfg=PTQConfig(
                        activation=affine(DType.int(16)),
                        weight=affine(DType.uint(4)),
                    )
                )
                .eval()
                .to(dtype)
            )
            torch.set_rng_state(rng)
            static = (
                TinyVisionOwner(
                    qcfg=PTQConfig(
                        activation=affine(DType.int(16)),
                        weight=affine(DType.uint(4)),
                        model_args={
                            "vision": {
                                key: value
                                for key, value in self.profile.to_vision_model_args().items()
                                if key != "profile"
                            }
                        },
                    )
                )
                .eval()
                .to(dtype)
            )
            pixels, positions = self.profile.compact_inputs(
                self.pixels.to(dtype), self.positions
            )
            if quantized:
                for model in (generic, static):
                    model.enable_calibration()
                    with torch.no_grad():
                        model(pixels, positions)
                    model.freeze_qparams()
            before = [_observer_state(model) for model in (generic, static)]

            def capture(model):
                values: dict[str, list[torch.Tensor]] = {}
                with ExitStack() as stack:
                    for layer_idx, layer in enumerate(
                        cast(Any, model.vision_tower.encoder.wrapped).layers
                    ):
                        attention = layer.wrapped.self_attn.wrapped
                        observers = {
                            id(attention.obs_logits_raw): "logits_raw",
                            id(attention.obs_logits): "scaled_logits",
                            id(attention.obs_softmax): "softmax",
                            id(attention.obs_attn_out): "pv",
                        }
                        original = attention._fq

                        def record(
                            tensor,
                            observer,
                            *,
                            _original=original,
                            _observers=observers,
                            _idx=layer_idx,
                            **kwargs,
                        ):
                            result = _original(tensor, observer, **kwargs)
                            if id(observer) in _observers:
                                name = f"layer_{_idx}/{_observers[id(observer)]}"
                                values.setdefault(name, []).append(
                                    result.detach().clone()
                                )
                            return result

                        stack.enter_context(
                            patch.object(attention, "_fq", side_effect=record)
                        )
                    stages = _stages(model, pixels, positions)
                values.update({name: [tensor] for name, tensor in stages.items()})
                return values

            with torch.no_grad():
                baseline, candidate = capture(generic), capture(static)
            self.assertEqual(baseline.keys(), candidate.keys())
            for name, expected_list in baseline.items():
                actual_list = candidate[name]
                self.assertEqual(len(expected_list), len(actual_list))
                for expected, actual in zip(expected_list, actual_list):
                    with self.subTest(dtype=dtype, quantized=quantized, boundary=name):
                        self.assertEqual(actual.shape, expected.shape)
                        self.assertTrue(torch.isfinite(actual).all())
                        if not quantized:
                            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                        self.mask_metrics[f"{dtype}/{quantized}/{name}"] = (
                            _error_metrics(expected, actual)
                        )
            for state, model in zip(before, (generic, static)):
                self._assert_state_equal(state, model)

    def test_mask_free_multimodal_prefill_preserves_logits(self):
        """The real text model receives identical compact visual embeddings."""
        from tico.quantization.wrapq.wrappers.gemma4.quant_vision_model import (
            QuantGemma4VisionModel,
        )
        from transformers.models.gemma4.modeling_gemma4 import (
            Gemma4ForConditionalGeneration,
        )

        from test.quantization.wrapq.wrappers.gemma4.test_quant_model import (
            _make_gemma4_config,
        )

        for quantized in (False, True):
            config = _make_gemma4_config()
            model = Gemma4ForConditionalGeneration(config).eval()
            with torch.no_grad():
                model.model.vision_tower.std_bias.zero_()
                model.model.vision_tower.std_scale.fill_(1)
            profile = replace(self.profile, patch_size=config.vision_config.patch_size)
            qcfg = PTQConfig(
                activation=affine(DType.int(16)),
                weight=affine(DType.uint(4)),
                model_args={
                    "vision": {
                        key: value
                        for key, value in profile.to_vision_model_args().items()
                        if key != "profile"
                    }
                },
            )
            baseline_model = deepcopy(model)
            baseline_vision = QuantGemma4VisionModel(
                baseline_model.model.vision_tower,
                qcfg=PTQConfig(
                    activation=affine(DType.int(16)), weight=affine(DType.uint(4))
                ),
            ).eval()
            baseline_model.model.vision_tower = baseline_vision
            vision = QuantGemma4VisionModel(model.model.vision_tower, qcfg=qcfg).eval()
            model.model.vision_tower = vision
            pixels = torch.rand(1, profile.num_valid_patches, profile.patch_vector_size)
            positions = profile.build_image_position_ids(compact=True)
            ids = torch.tensor([[2, config.image_token_id, config.image_token_id, 5]])
            args = {
                "input_ids": ids,
                "attention_mask": torch.ones_like(ids),
                "pixel_values": pixels,
                "image_position_ids": positions,
                "use_cache": False,
            }
            with torch.no_grad():
                if quantized:
                    for owner, tower in (
                        (baseline_model, baseline_vision),
                        (model, vision),
                    ):
                        tower.enable_calibration()
                        owner(**args)
                        tower.freeze_qparams()
                baseline = baseline_model(**args).logits
                actual = model(**args).logits
                self.assertEqual(actual.shape, baseline.shape)
                self.assertTrue(torch.isfinite(actual).all())
                if not quantized:
                    torch.testing.assert_close(actual, baseline, atol=0, rtol=0)
                self.prefill_contract_metrics = _error_metrics(baseline, actual)
                if quantized:
                    expected_tokens = baseline_model.generate(
                        **args, max_new_tokens=3, do_sample=False
                    )
                    actual_tokens = model.generate(
                        **args, max_new_tokens=3, do_sample=False
                    )
                    torch.testing.assert_close(
                        actual_tokens, expected_tokens, atol=0, rtol=0
                    )
                    self.quantized_generated_tokens = actual_tokens.tolist()

    def test_default_w4a16_serialized_circle(self):
        """Default unsigned W4 weights retain a valid mask-free A16 graph."""
        from circle_schema import circle

        model = _serialized_owner(self.profile, weight_dtype=DType.uint(4))
        model.enable_calibration()
        with torch.no_grad():
            model(self.pixels, self.positions)
        model.freeze_qparams()
        before = _observer_state(model)
        pixels, positions = self.profile.compact_inputs(self.pixels, self.positions)
        with tempfile.TemporaryDirectory() as tmpdir, torch.no_grad():
            output = Path(tmpdir)
            _export_gemma4_vision_stages(
                gemma_model=model,
                qvision=model.vision_tower,
                profile=self.profile,
                pixel_values=self.pixels,
                pixel_position_ids=self.positions,
                text_hidden_size=4,
                artifact_tag="q",
                output_dir=output,
                granularity="monolithic",
                spatial_pooling=True,
                strict=False,
            )
            document = CircleDocument.load(output / "vision_prefill.q.circle")
            self.assertFalse(document.verify().issues)
            runtime = CircleReferenceRuntime(document)
            self.assertIn(
                circle.TensorType.TensorType.UINT4,
                {tensor.tensor_type for tensor in runtime.program.tensors},
            )
            actual = runtime.run(
                [pixels.numpy()], mode=ExecutionMode.FAKE_QUANTIZE
            ).outputs[0]
            expected = model(pixels, positions).numpy()
            # Eager and reference use distinct rounding implementations. Bound
            # their accumulated difference by two final A16 output quanta.
            output_scale = model.embed_vision.wrapped.obs_act_out._cached_scale.item()
            np.testing.assert_allclose(actual, expected, atol=2 * output_scale, rtol=0)
            self.w4_circle_metrics = _error_metrics(
                torch.from_numpy(expected), torch.from_numpy(actual)
            )
            self._assert_state_equal(before, model)

    def test_serialized_circle_all_granularities(self):
        """Inspect actual tensor/operator contracts and execute saved pipelines."""
        self.circle_metrics = {}
        self.circle_operator_counts = {}
        for quantized in (False, True):
            model = _serialized_owner(self.profile)
            pixels, positions = self.profile.compact_inputs(self.pixels, self.positions)
            if quantized:
                model.enable_calibration()
                with torch.no_grad():
                    model(pixels, positions)
                model.freeze_qparams()
            before = _observer_state(model)
            for spatial in (False, True):
                monolithic_result = None
                for granularity in (
                    "monolithic",
                    "encoder",
                    "encoder_with_post",
                    "layer",
                    "both",
                ):
                    with (
                        self.subTest(
                            quantized=quantized,
                            spatial=spatial,
                            granularity=granularity,
                        ),
                        tempfile.TemporaryDirectory() as tmpdir,
                        torch.no_grad(),
                        ExitStack() as dormant_sites,
                    ):
                        encoder = model.vision_tower.encoder.wrapped
                        inactive = [encoder.obs_attention_mask]
                        for layer in encoder.layers:
                            attention = layer.wrapped.self_attn.wrapped
                            inactive.extend(
                                (attention.obs_attn_mask, attention.obs_mask_add)
                            )
                        for observer in inactive:
                            for method in ("fake_quant", "require_frozen"):
                                dormant_sites.enter_context(
                                    patch.object(
                                        observer,
                                        method,
                                        side_effect=AssertionError(
                                            "inactive static mask observer"
                                        ),
                                    )
                                )
                        output = Path(tmpdir)
                        _export_gemma4_vision_stages(
                            gemma_model=model,
                            qvision=model.vision_tower,
                            profile=self.profile,
                            pixel_values=self.pixels,
                            pixel_position_ids=self.positions,
                            text_hidden_size=4,
                            artifact_tag="q" if quantized else "f32",
                            output_dir=output,
                            granularity=granularity,
                            spatial_pooling=spatial,
                            strict=False,
                        )
                        programs = {}
                        attention_qk_products = 0
                        attention_pv_products = 0
                        for path in output.glob("*.circle"):
                            document = CircleDocument.load(path)
                            self.assertFalse(document.verify().issues)
                            runtime = CircleReferenceRuntime(document)
                            programs[path.name] = runtime
                            prog = runtime.program
                            for tensor in prog.tensors:
                                self.assertNotIn(self.profile.num_patches, tensor.shape)
                            names = [op.name for op in prog.operators]
                            self.circle_operator_counts[
                                f"{quantized}/{spatial}/{granularity}/{path.name}"
                            ] = dict(Counter(names))
                            # Mask add is the only attention-core ADD with a
                            # rank-4 score result. Residual/RoPE ADDs must stay.
                            mask_shape = (1, 1, 8, 8)
                            self.assertFalse(
                                any(
                                    t.is_constant and t.shape == mask_shape
                                    for t in prog.tensors
                                )
                            )
                            for index in prog.inputs:
                                self.assertNotIn("mask", prog.tensor(index).name)
                                self.assertNotEqual(
                                    prog.tensor(index).shape, mask_shape
                                )
                            if "encoder" in path.name:
                                self.assertEqual(len(prog.inputs), 3)
                            for op in prog.operators:
                                if op.name == "ADD":
                                    self.assertNotEqual(
                                        prog.tensor(op.outputs[0]).shape, mask_shape
                                    )
                                if op.name in ("QUANTIZE", "DEQUANTIZE"):
                                    self.assertFalse(
                                        any(
                                            "mask" in prog.tensor(i).name
                                            for i in op.inputs + op.outputs
                                        )
                                    )
                                if op.name == "SOFTMAX":
                                    tensor = prog.tensor(op.inputs[0])
                                    if quantized:
                                        observer = (
                                            model.vision_tower.encoder.wrapped.layers[
                                                0
                                            ].wrapped.self_attn.wrapped.obs_logits
                                        )
                                        self.assertEqual(
                                            tensor.dtype, np.dtype("int16")
                                        )
                                        qparams = tensor.quantization
                                        assert qparams is not None
                                        self.assertEqual(
                                            qparams.scale,
                                            tuple(
                                                observer._cached_scale.flatten().tolist()
                                            ),
                                        )
                                        self.assertEqual(
                                            qparams.zero_point,
                                            tuple(
                                                observer._cached_zp.flatten().tolist()
                                            ),
                                        )
                                    else:
                                        self.assertEqual(
                                            tensor.dtype, np.dtype("float32")
                                        )
                            if "SOFTMAX" in names:
                                self.assertGreater(names.count("ADD"), 0)
                            for mask_operator in (
                                "BROADCAST_TO",
                                "EQUAL",
                                "REDUCE_ANY",
                                "FILL",
                            ):
                                self.assertNotIn(mask_operator, names)
                            self.assertNotIn("SELECT", names)
                            self.assertNotIn("SELECT_V2", names)
                            self.assertNotIn("PAD", names)
                            self.assertNotIn("GATHER", names)
                            for op in prog.operators:
                                if op.name == "BATCH_MATMUL":
                                    shapes = [prog.tensor(i).shape for i in op.inputs]
                                    if any(
                                        len(s) >= 2 and s[-2:] == (8, 8) for s in shapes
                                    ):
                                        attention_pv_products += 1
                                    if prog.tensor(op.outputs[0]).shape[-2:] == (8, 8):
                                        attention_qk_products += 1
                            if "pooler" in path.name:
                                self.assertEqual(
                                    prog.tensor(prog.outputs[0]).shape, (1, 2, 8)
                                )
                                self.assertEqual(
                                    names.count("AVERAGE_POOL_2D"), int(spatial)
                                )
                        if granularity == "monolithic":
                            stages = [
                                {"id": "monolithic", "artifact": next(iter(programs))}
                            ]
                            context = {}
                        else:
                            manifest = json.loads(
                                (output / "vision_pipeline.json").read_text()
                            )
                            stages = manifest["stages"]
                            context = torch.load(
                                output / "vision_context.pt", weights_only=True
                            )
                            self.assertEqual(
                                set(context),
                                {"position_embeddings_cos", "position_embeddings_sin"},
                            )
                            self.assertEqual(manifest["schema_version"], 3)
                            self.assertEqual(
                                manifest["attention_contract"], "mask_free"
                            )
                        actual = pixels.numpy()
                        previous = None
                        for stage in stages:
                            runtime = programs[stage["artifact"]]
                            prog = runtime.program
                            if previous is not None:
                                lhs, rhs = previous, prog.tensor(prog.inputs[0])
                                self.assertEqual(lhs.shape, rhs.shape)
                                self.assertEqual(lhs.dtype, rhs.dtype)
                                self.assertEqual(lhs.quantization, rhs.quantization)
                            args = [actual]
                            if stage["id"].startswith("encoder"):
                                args.extend(
                                    context[name]
                                    for name in (
                                        "position_embeddings_cos",
                                        "position_embeddings_sin",
                                    )
                                )
                            actual = runtime.run(
                                args,
                                mode=(
                                    ExecutionMode.FAKE_QUANTIZE
                                    if quantized
                                    else ExecutionMode.NATIVE
                                ),
                            ).outputs[0]
                            previous = prog.tensor(prog.outputs[0])
                        self.assertEqual(actual.shape, (2, 4))
                        self.assertGreater(attention_qk_products, 0)
                        self.assertGreater(attention_pv_products, 0)
                        expected = model(pixels, positions).numpy()
                        self.circle_metrics[f"{quantized}/{spatial}/{granularity}"] = (
                            _error_metrics(
                                torch.from_numpy(expected), torch.from_numpy(actual)
                            )
                        )
                        if not quantized:
                            np.testing.assert_allclose(
                                actual, expected, atol=1e-5, rtol=1e-5
                            )
                        else:
                            self.assertTrue(np.isfinite(actual).all())
                            if monolithic_result is None:
                                monolithic_result = actual
                            else:
                                np.testing.assert_array_equal(actual, monolithic_result)
                        self._assert_state_equal(before, model)


if __name__ == "__main__":
    unittest.main()
