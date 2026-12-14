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

"""Tests for the canonical Gemma4 static vision-prefill profile."""

try:
    from quantization.recipes.optional_dependency_stubs import (
        install_optional_dependency_stubs,
    )
except ModuleNotFoundError:
    from test.quantization.recipes.optional_dependency_stubs import (
        install_optional_dependency_stubs,
    )

install_optional_dependency_stubs()

import unittest
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import torch
import torch.nn as nn

from tico.quantization.recipes.debug.static_gemma4_runtime import StaticGemma4Runtime
from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.wrappers.gemma4.export_adapters import (
    build_gemma4_vision_prefill_export_module,
    Gemma4VisionPrefillExportAdapter,
)
from tico.quantization.wrapq.wrappers.gemma4.quant_vision_model import (
    QuantGemma4VisionModel,
)
from tico.quantization.wrapq.wrappers.gemma4.static_vision_profile import (
    Gemma4StaticVisionProfile,
)


class _FakePTQWrapper(nn.Module):
    """Expose one module through the PTQWrapper-compatible attribute."""

    def __init__(self, wrapped: nn.Module) -> None:
        super().__init__()
        self.wrapped = wrapped


class _FakeStaticVisionModel(nn.Module):
    """Return a model-output-like object from a static vision graph."""

    def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        """Return deterministic hidden states from the pixel-values-only ABI."""
        return SimpleNamespace(last_hidden_state=pixel_values + 1.0)


class _ScaleProjection(nn.Module):
    """Apply a visible projection after the static vision model."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Scale hidden states so the test observes projection execution."""
        return hidden_states * 2.0


class _FakeVisionModel(nn.Module):
    """Record static specialization requests."""

    def __init__(self) -> None:
        super().__init__()
        self.export_calls = 0
        self.last_position_ids: torch.Tensor | None = None

    def as_export_module(
        self,
        mode: str,
        *,
        pixel_position_ids: torch.Tensor,
        spatial_pooling: bool = False,
        static_profile: Gemma4StaticVisionProfile | None = None,
    ) -> nn.Module:
        """Return one deterministic static model."""
        del spatial_pooling, static_profile
        if mode != "prefill":
            raise ValueError(mode)
        self.export_calls += 1
        self.last_position_ids = pixel_position_ids.detach().clone()
        return _FakeStaticVisionModel()


class _FakeWrappedModel(nn.Module):
    """Provide the hierarchy consumed by the canonical builder."""

    def __init__(self) -> None:
        super().__init__()
        self._mode = Mode.NO_QUANT
        self.vision_model = _FakeVisionModel()
        self.vision_tower = _FakePTQWrapper(self.vision_model)
        self.embed_vision = _ScaleProjection()


class TestGemma4StaticVisionExportProfile(unittest.TestCase):
    """Validate adapter construction and single-profile runtime caching."""

    def setUp(self) -> None:
        """Create one valid fixed patch-position profile."""
        self.position_ids = torch.tensor(
            [[[0, 0], [1, 0], [0, 1], [1, 1]]],
            dtype=torch.long,
        )
        self.pixel_values = torch.randn(1, 4, 3)
        self.profile = Gemma4StaticVisionProfile(
            name="tiny",
            visual_start_idx=0,
            num_visual_tokens=4,
            max_soft_tokens=4,
            patch_grid_height=2,
            patch_grid_width=2,
            patch_size=1,
            pooling_kernel_size=1,
        )

    def _runtime(self, *, padded=True):
        """Build the runtime boundary without allocating a vision model."""
        profile = replace(self.profile, max_soft_tokens=6) if padded else self.profile
        runtime: Any = object.__new__(StaticGemma4Runtime)
        runtime._wrapped_model = _FakeWrappedModel()
        runtime.device = torch.device("cpu")
        runtime.vision_prefill = None
        runtime.vision_profile = profile
        runtime.layout = SimpleNamespace(max_seq=6, padding_side="right")
        runtime.text_config = SimpleNamespace(pad_token_id=0)
        runtime.config = SimpleNamespace(image_token_id=99)
        runtime.processor = lambda **kwargs: {
            "input_ids": torch.tensor([[99, 99, 99, 99, 8]]),
            "attention_mask": torch.ones(1, 5, dtype=torch.long),
            "pixel_values": torch.zeros(
                1, profile.num_patches, profile.patch_vector_size
            ),
            "image_position_ids": profile.build_image_position_ids(),
        }
        runtime.model = SimpleNamespace(dtype=torch.float32)
        runtime.last_token_only_prefill = False
        runtime.ple_prefill_split = False
        runtime._validate_prefill_finalize = lambda enabled: None
        runtime._prefill_valid_length = lambda ids, batch: 5
        runtime.token_embedding = lambda ids: torch.zeros(1, 6, 3)
        runtime.mm_fusion = lambda text, image: text
        runtime._prefill_fused = mock.Mock(return_value=torch.ones(1))
        return runtime

    def test_processor_boundary_is_the_only_full_validation_on_repeated_prefill(self):
        """Build, repeated prefill, and module cache hits read coordinates once."""
        runtime = self._runtime()
        original = Gemma4StaticVisionProfile.validate_image_position_ids
        calls = []

        def validate(profile, positions, **kwargs):
            calls.append(positions)
            return original(profile, positions, **kwargs)

        with mock.patch.object(
            Gemma4StaticVisionProfile, "validate_image_position_ids", new=validate
        ):
            batch = runtime.build_static_inputs("prompt", None)
            self.assertEqual(len(calls), 1)
            with mock.patch.object(
                Gemma4StaticVisionProfile,
                "compact_inputs",
                side_effect=AssertionError("repeated host validation"),
            ):
                runtime.prefill(batch)
                runtime.prefill(batch)
                runtime._get_or_create_vision_prefill(batch["image_position_ids"])
            self.assertEqual(len(calls), 1)
        self.assertEqual(runtime._wrapped_model.vision_model.export_calls, 1)

    def test_external_inputs_validate_once_and_mutations_invalidate_receipt(self):
        """A receipt proves exact coordinates, not just a compatible tensor shape."""
        runtime = self._runtime()
        profile = runtime.vision_profile
        pixels = torch.zeros(1, profile.num_patches, profile.patch_vector_size)
        positions = profile.build_image_position_ids()
        with mock.patch.object(
            Gemma4StaticVisionProfile,
            "compact_inputs",
            autospec=True,
            side_effect=Gemma4StaticVisionProfile.compact_inputs,
        ) as compact:
            pixels, positions = runtime._prepare_vision_inputs(pixels, positions)
            self.assertEqual(compact.call_count, 1)
            runtime._get_or_create_vision_prefill(positions)
            runtime._prepare_vision_inputs(pixels, positions)
            runtime._get_or_create_vision_prefill(positions)
            self.assertEqual(compact.call_count, 1)
            changed = positions.clone()
            changed[0, 0, 0] = 9
            with self.assertRaisesRegex(ValueError, "does not match"):
                runtime._prepare_vision_inputs(pixels, changed)
            positions[0, 0, 0] = 9
            with self.assertRaisesRegex(ValueError, "does not match"):
                runtime._get_or_create_vision_prefill(positions)
            with self.assertRaisesRegex(ValueError, "does not match"):
                runtime._prepare_vision_inputs(pixels, positions)

    def test_invalid_external_geometry_rejects_before_pixel_transfer(self):
        """External compact shapes alone cannot authorize the vision graph."""
        runtime = self._runtime()
        positions = runtime.vision_profile.build_image_position_ids(compact=True)
        positions[0, 0] = positions[0, 1]
        pixels = self.pixel_values
        original = torch.Tensor.to

        def transfer(tensor, *args, **kwargs):
            if tensor is pixels:
                self.fail("pixel transfer happened before coordinate validation")
            return original(tensor, *args, **kwargs)

        with mock.patch.object(torch.Tensor, "to", new=transfer):
            with self.assertRaisesRegex(ValueError, "does not match"):
                runtime._prepare_vision_inputs(pixels, positions)

    def test_validated_coordinates_do_not_bypass_pixel_shape_validation(self):
        """Every invocation still checks the compact pixel boundary metadata."""
        runtime = self._runtime()
        batch = runtime.build_static_inputs("prompt", None)
        with self.assertRaisesRegex(ValueError, "pixel_values does not match"):
            runtime._prepare_vision_inputs(
                torch.zeros(1, 5, 3), batch["image_position_ids"]
            )

    def test_inference_mode_build_owns_tracked_coordinates_once(self):
        """Inference-mode callers retain the same validation-free hot path."""
        runtime = self._runtime()
        with torch.inference_mode():
            batch = runtime.build_static_inputs("prompt", None)
            self.assertFalse(batch["image_position_ids"].is_inference())
            with mock.patch.object(
                Gemma4StaticVisionProfile,
                "compact_inputs",
                side_effect=AssertionError("repeated host validation"),
            ):
                runtime.prefill(batch)
                runtime.prefill(batch)
        batch["image_position_ids"][0, 0, 0] = 9
        with self.assertRaisesRegex(ValueError, "does not match"):
            runtime.prefill(batch)

    def test_builder_returns_complete_static_vision_stage(self) -> None:
        """The shared builder should specialize vision and retain projection."""
        wrapped_model = _FakeWrappedModel()

        module = build_gemma4_vision_prefill_export_module(
            wrapped_model,
            pixel_position_ids=self.position_ids,
        )

        self.assertIsInstance(module, Gemma4VisionPrefillExportAdapter)
        self.assertEqual(wrapped_model.vision_model.export_calls, 1)
        torch.testing.assert_close(
            wrapped_model.vision_model.last_position_ids,
            self.position_ids,
        )
        torch.testing.assert_close(
            module(self.pixel_values),
            (self.pixel_values + 1.0) * 2.0,
        )

    def test_runtime_builds_once_and_reuses_identical_profile(self) -> None:
        """Repeated images with the same position layout should reuse one graph."""
        wrapped_model = _FakeWrappedModel()
        runtime = cast(
            StaticGemma4Runtime,
            SimpleNamespace(
                _wrapped_model=wrapped_model,
                device=torch.device("cpu"),
                vision_prefill=None,
                vision_profile=self.profile,
            ),
        )

        first = StaticGemma4Runtime._get_or_create_vision_prefill(
            runtime,
            self.position_ids,
        )
        second = StaticGemma4Runtime._get_or_create_vision_prefill(
            runtime,
            self.position_ids.clone(),
        )

        self.assertIs(first, second)
        self.assertEqual(wrapped_model.vision_model.export_calls, 1)

    def test_runtime_bakes_compact_coordinates_for_a_padded_processor(self) -> None:
        """The processor capacity never determines the static graph length."""
        profile = replace(self.profile, max_soft_tokens=6)
        wrapped_model = _FakeWrappedModel()
        runtime = cast(
            StaticGemma4Runtime,
            SimpleNamespace(
                _wrapped_model=wrapped_model,
                device=torch.device("cpu"),
                vision_prefill=None,
                vision_profile=profile,
            ),
        )
        padded_ids = profile.build_image_position_ids()
        pixels = torch.zeros(1, profile.num_patches, profile.patch_vector_size)
        compact_pixels, compact_ids = profile.compact_inputs(pixels, padded_ids)
        module = StaticGemma4Runtime._get_or_create_vision_prefill(runtime, compact_ids)
        self.assertIsNotNone(wrapped_model.vision_model.last_position_ids)
        assert wrapped_model.vision_model.last_position_ids is not None
        self.assertEqual(
            tuple(wrapped_model.vision_model.last_position_ids.shape), (1, 4, 2)
        )
        self.assertEqual(tuple(module(compact_pixels).shape), (1, 4, 3))
        with self.assertRaisesRegex(ValueError, "does not match"):
            StaticGemma4Runtime._get_or_create_vision_prefill(runtime, padded_ids)

    def test_runtime_real_compact_attention_has_no_mask(self) -> None:
        """The runtime's canonical builder selects the mask-free static path."""
        from test.quantization.recipes.export.test_gemma4_vision_patch_compaction import (
            _has_gemma4_vision,
            _profile,
            _serialized_owner,
        )

        if not _has_gemma4_vision():
            self.skipTest("transformers Gemma4 vision is unavailable")
        rng = torch.get_rng_state()
        self.addCleanup(torch.set_rng_state, rng)
        torch.manual_seed(1191)
        profile = _profile()
        model = _serialized_owner(profile)
        runtime = cast(
            StaticGemma4Runtime,
            SimpleNamespace(
                _wrapped_model=model,
                device=torch.device("cpu"),
                vision_prefill=None,
                vision_profile=profile,
            ),
        )
        encoder = model.vision_tower.encoder.wrapped
        seen = []
        handle = encoder.layers[0].wrapped.self_attn.register_forward_pre_hook(
            lambda _module, _args, kwargs: seen.append(kwargs["attention_mask"]),
            with_kwargs=True,
        )
        self.addCleanup(handle.remove)
        positions = profile.build_image_position_ids(compact=True)
        pixels = torch.rand(1, profile.graph_num_patches, profile.patch_vector_size)
        with (
            mock.patch.object(
                encoder,
                "_make_bidirectional_mask",
                side_effect=AssertionError("static runtime generated a mask"),
            ),
            torch.no_grad(),
        ):
            module = StaticGemma4Runtime._get_or_create_vision_prefill(
                runtime, positions
            )
            first = module(pixels)
            second = StaticGemma4Runtime._get_or_create_vision_prefill(
                runtime, positions
            )(pixels)
        self.assertEqual(seen, [None, None])
        self.assertIsNone(encoder.attention_mask_template)
        torch.testing.assert_close(first, second, atol=0, rtol=0)

    def test_runtime_rejects_legacy_quantized_vision_before_building(self) -> None:
        """Loading legacy padded qparams cannot silently specialize a compact graph."""
        vision_model = object.__new__(QuantGemma4VisionModel)
        nn.Module.__init__(vision_model)
        vision_model._mode = Mode.QUANT
        vision_model.static_vision_profile = self.profile
        wrapped_model = _FakeWrappedModel()
        wrapped_model.vision_tower = _FakePTQWrapper(vision_model)
        runtime = cast(
            StaticGemma4Runtime,
            SimpleNamespace(
                _wrapped_model=wrapped_model,
                device=torch.device("cpu"),
                vision_prefill=None,
                vision_profile=self.profile,
            ),
        )
        with self.assertRaisesRegex(RuntimeError, "Reprepare, recalibrate"):
            StaticGemma4Runtime._get_or_create_vision_prefill(
                runtime, self.position_ids
            )
        self.assertIsNone(runtime.vision_prefill)

    def test_runtime_rejects_a_different_position_profile(self) -> None:
        """A new patch layout must use a new static runtime instance."""
        wrapped_model = _FakeWrappedModel()
        runtime = cast(
            StaticGemma4Runtime,
            SimpleNamespace(
                _wrapped_model=wrapped_model,
                device=torch.device("cpu"),
                vision_prefill=None,
                vision_profile=self.profile,
            ),
        )
        StaticGemma4Runtime._get_or_create_vision_prefill(
            runtime,
            self.position_ids,
        )
        changed = self.position_ids.clone()
        changed[0, 0, 0] = 7

        with self.assertRaisesRegex(ValueError, "does not match"):
            StaticGemma4Runtime._get_or_create_vision_prefill(runtime, changed)

    def test_runtime_requires_processor_position_ids(self) -> None:
        """Static vision cannot be specialized without processor coordinates."""
        runtime = cast(
            StaticGemma4Runtime,
            SimpleNamespace(
                _wrapped_model=_FakeWrappedModel(),
                device=torch.device("cpu"),
                vision_prefill=None,
                vision_profile=self.profile,
            ),
        )

        with self.assertRaisesRegex(ValueError, "requires image_position_ids"):
            StaticGemma4Runtime._get_or_create_vision_prefill(runtime, None)


if __name__ == "__main__":
    unittest.main()
