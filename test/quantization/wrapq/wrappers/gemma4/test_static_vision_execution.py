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

"""Every vision model validates and compacts native rectangular image grids."""

import io
import unittest
from contextlib import ExitStack
from copy import deepcopy
from unittest import mock

import torch

from tico.quantization.config.ptq import PTQConfig
from tico.quantization.config.specs import affine, no_quant
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.observers.base import ObserverBase
from tico.quantization.wrapq.qscheme import QScheme
from tico.quantization.wrapq.wrappers.gemma4.quant_vision_model import (
    QuantGemma4VisionModel,
)
from tico.quantization.wrapq.wrappers.gemma4.static_vision_profile import (
    Gemma4StaticVisionProfile,
)

from test.quantization.wrapq.wrappers.gemma4 import (
    test_quant_vision_model as vision_fixture,
)
from test.quantization.wrapq.wrappers.gemma4.test_quant_vision_model import (
    _has_gemma4_vision,
    _make_vision_config,
    _SKIP_MSG,
)


@unittest.skipUnless(_has_gemma4_vision(), _SKIP_MSG)
class TestStaticVisionExecution(unittest.TestCase):
    """Protect geometry validation, image ordering, and checkpoint provenance."""

    def setUp(self):
        torch.manual_seed(1191)
        self.profile = Gemma4StaticVisionProfile(
            name="custom",
            visual_start_idx=0,
            num_visual_tokens=1,
            max_soft_tokens=2,
            patch_grid_height=2,
            patch_grid_width=2,
            patch_size=4,
            pooling_kernel_size=2,
        )
        self.config = _make_vision_config(default_output_length=2)
        self.qcfg = PTQConfig(
            model_args={
                "vision": {
                    key: value
                    for key, value in self.profile.to_vision_model_args().items()
                    if key != "profile"
                }
            }
        )
        self.model = self._make_model()
        self.pixels = torch.randn(1, 8, self.profile.patch_vector_size)
        self.positions = self.profile.build_image_position_ids()

    def _make_model(self):
        return QuantGemma4VisionModel(
            vision_fixture.TestQuantGemma4VisionModel._make_vision_model(self.config),
            qcfg=self.qcfg,
        ).eval()

    def _assert_encoder_length(
        self,
        model: QuantGemma4VisionModel,
        pixels: torch.Tensor,
        positions: torch.Tensor,
        expected: int,
    ) -> torch.Tensor:
        with mock.patch.object(
            model.encoder, "forward", wraps=model.encoder.forward
        ) as encoder:
            with torch.no_grad():
                output = model(pixels, positions).last_hidden_state
        self.assertEqual(encoder.call_count, 1)
        self.assertEqual(encoder.call_args.kwargs["inputs_embeds"].shape[1], expected)
        self.assertTrue(torch.isfinite(output).all())
        return output

    def _assert_no_observation(self, callback, exception, message):
        with ExitStack() as stack:
            collectors = [
                stack.enter_context(
                    mock.patch.object(module, "collect", wraps=module.collect)
                )
                for module in self.model.modules()
                if isinstance(module, ObserverBase)
            ]
            with self.assertRaisesRegex(exception, message):
                callback()
            for collector in collectors:
                collector.assert_not_called()

    def test_ordinary_forward_always_compacts_and_accepts_canonical_compact(self):
        """Both public input forms select the same compact computation."""
        expected = self._assert_encoder_length(
            self.model, self.pixels, self.positions, 4
        )
        pixels, positions = self.profile.compact_inputs(self.pixels, self.positions)
        actual = self._assert_encoder_length(self.model, pixels, positions, 4)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        self.assertFalse(hasattr(self.model, "static_execution"))

    def test_invalid_external_positions_fail_before_observers(self):
        self.model.enable_calibration()
        for compact in (False, True):
            positions = self.profile.build_image_position_ids(compact=compact)
            positions[:, 0] = positions[:, 1]
            pixels = self.pixels[:, : positions.shape[1]]
            self._assert_no_observation(
                lambda: self.model(pixels, positions), ValueError, "row-major"
            )

    def test_supported_integer_coordinates_use_embedding_index_dtype(self):
        with torch.no_grad():
            expected = self.model(
                self.pixels[:, :4], self.positions[:, :4]
            ).last_hidden_state
            for dtype in (
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
                torch.uint8,
            ):
                with self.subTest(dtype=dtype):
                    actual = self.model(
                        self.pixels[:, :4], self.positions[:, :4].to(dtype)
                    ).last_hidden_state
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_all_images_validate_before_any_observation(self):
        self.model.enable_calibration()
        pixels = self.pixels.expand(2, -1, -1)
        positions = self.positions.expand(2, -1, -1).clone()
        positions[1, 0] = -1
        self._assert_no_observation(
            lambda: self.model(pixels, positions), ValueError, "prefix"
        )

    def test_multi_image_execution_preserves_order_and_batch_one(self):
        pixels = torch.cat((self.pixels, self.pixels + 1), dim=0)
        positions = self.positions.expand(2, -1, -1)
        with (
            torch.no_grad(),
            mock.patch.object(
                self.model.encoder, "forward", wraps=self.model.encoder.forward
            ) as encoder,
        ):
            actual = self.model(pixels, positions).last_hidden_state
        self.assertEqual(
            [call.kwargs["inputs_embeds"].shape[:2] for call in encoder.call_args_list],
            [(1, 4), (1, 4)],
        )
        with torch.no_grad():
            expected = torch.cat(
                [
                    self.model(pixels[i : i + 1], self.positions).last_hidden_state
                    for i in range(2)
                ],
                dim=0,
            )
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_variable_rectangles_and_mixed_images_preserve_counts_and_order(self):
        pixels = torch.randn(3, 20, self.profile.patch_vector_size)
        position_rows = []
        for height, width in ((2, 2), (2, 4), (4, 4)):
            index = torch.arange(height * width)
            valid = torch.stack((index % width, index // width), dim=-1)
            position_rows.append(
                torch.cat((valid, torch.full((20 - len(valid), 2), -1)))
            )
        positions = torch.stack(position_rows)
        with (
            torch.no_grad(),
            mock.patch.object(
                self.model.encoder, "forward", wraps=self.model.encoder.forward
            ) as encoder,
        ):
            actual = self.model(pixels, positions).last_hidden_state
        self.assertEqual(
            [call.kwargs["inputs_embeds"].shape[:2] for call in encoder.call_args_list],
            [(1, 4), (1, 8), (1, 16)],
        )
        self.assertTrue(
            all(
                call.kwargs["attention_mask"] is None for call in encoder.call_args_list
            )
        )
        with torch.no_grad():
            expected = torch.cat(
                [
                    self.model(
                        pixels[i : i + 1], positions[i : i + 1]
                    ).last_hidden_state
                    for i in range(3)
                ]
            )
        self.assertEqual(actual.shape, (7, 32))
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        self.assertFalse(hasattr(self.model, "static_vision_profile"))

    def test_invalid_range_pooling_and_coordinate_types_are_rejected(self):
        self.model.enable_calibration()
        for message, positions, pixels in (
            ("integer", self.positions.float(), self.pixels),
            ("nonempty", torch.full_like(self.positions, -1), self.pixels),
            (
                "padding",
                torch.tensor(
                    [
                        [
                            [0, 0],
                            [1, 0],
                            [0, 1],
                            [1, 1],
                            [-1, 0],
                            [-1, -1],
                            [-1, -1],
                            [-1, -1],
                        ]
                    ]
                ),
                self.pixels,
            ),
            (
                "divisible",
                torch.tensor(
                    [
                        [
                            [0, 0],
                            [1, 0],
                            [-1, -1],
                            [-1, -1],
                            [-1, -1],
                            [-1, -1],
                            [-1, -1],
                            [-1, -1],
                        ]
                    ]
                ),
                self.pixels,
            ),
        ):
            with self.subTest(message=message):
                self._assert_no_observation(
                    lambda: self.model(pixels, positions), ValueError, message
                )
        index = torch.arange(20)
        positions = torch.stack((index % 10, index // 10), dim=-1).unsqueeze(0)
        self._assert_no_observation(
            lambda: self.model(torch.randn(1, 20, 48), positions), ValueError, "range"
        )

    def test_roundtrip_retains_compact_execution(self):
        state = deepcopy(self.model.state_dict())
        buffer = io.BytesIO()
        torch.save(self.model, buffer)
        buffer.seek(0)
        pickled = torch.load(buffer, weights_only=False)
        from_state = self._make_model()
        from_state.load_state_dict(state)
        for model in (pickled, from_state):
            self._assert_encoder_length(model, self.pixels, self.positions, 4)
        self.assertFalse(any("static_execution" in key for key in state))

    def test_calibration_uses_one_contract_for_both_input_forms(self):
        self.model.enable_calibration()
        with torch.no_grad():
            self.model(self.pixels, self.positions)
            self.model(*self.profile.compact_inputs(self.pixels, self.positions))
        self.assertFalse(hasattr(self.model, "_vision_calibration_kind"))
        self.model.freeze_qparams()
        self.model.require_compact_vision_contract()

    def test_no_quant_vision_does_not_require_runtime_statistics(self):
        model = QuantGemma4VisionModel(
            vision_fixture.TestQuantGemma4VisionModel._make_vision_model(self.config),
            qcfg=PTQConfig(
                activation=no_quant(),
                weight=no_quant(),
                model_args=self.qcfg.model_args,
            ),
        ).eval()
        model.enable_calibration()
        model.freeze_qparams()
        model.require_compact_vision_contract()
        self._assert_encoder_length(model, self.pixels, self.positions, 4)

    def test_sequence_axis_observers_reject_new_extents_with_guidance(self):
        index = torch.arange(8)
        positions = torch.stack((index % 4, index // 4), dim=-1).unsqueeze(0)
        for path, axis in (
            ("patch_embedder.act_in", 1),
            ("patch_embedder.input_proj.act_in", 1),
            ("pooler.pool_weight", 2),
            ("pooler.pool_matmul_out", 1),
        ):
            for quantized in (False, True):
                with self.subTest(path=path, quantized=quantized):
                    qcfg = PTQConfig(
                        overrides={
                            path: affine(
                                DType.int(16),
                                qscheme=QScheme.PER_CHANNEL_SYMM,
                                channel_axis=axis,
                            )
                        }
                    )
                    model = QuantGemma4VisionModel(
                        vision_fixture.TestQuantGemma4VisionModel._make_vision_model(
                            self.config
                        ),
                        qcfg=qcfg,
                    ).eval()
                    model.enable_calibration()
                    with torch.no_grad():
                        model(self.pixels, self.positions)
                    if quantized:
                        model.freeze_qparams()
                    with self.assertRaisesRegex(RuntimeError, "feature/head-axis"):
                        model(self.pixels, positions)

    def test_feature_axis_observers_reuse_variable_geometry(self):
        qcfg = PTQConfig(
            overrides={
                "patch_embedder.act_in": affine(
                    DType.int(16), qscheme=QScheme.PER_CHANNEL_SYMM, channel_axis=-1
                )
            }
        )
        model = QuantGemma4VisionModel(
            vision_fixture.TestQuantGemma4VisionModel._make_vision_model(self.config),
            qcfg=qcfg,
        ).eval()
        index = torch.arange(8)
        positions = torch.stack((index % 4, index // 4), dim=-1).unsqueeze(0)
        model.enable_calibration()
        with torch.no_grad():
            model(self.pixels, self.positions)
            model(self.pixels, positions)
        model.freeze_qparams()
        self._assert_encoder_length(model, self.pixels, positions, 8)

    def test_checkpoint_rejects_every_old_contract(self):
        for contract in (None, "generic", "static-mask-free-v1", {"version": 1}):
            state = deepcopy(self.model.state_dict())
            state["_extra_state"]["vision_execution_contract"] = contract
            with (
                self.subTest(contract=contract),
                self.assertRaisesRegex(
                    RuntimeError, "reprepare, recalibrate and regenerate"
                ),
            ):
                self._make_model().load_state_dict(state)

    def test_legacy_whole_module_checkpoint_is_rejected_on_load(self):
        del self.model._vision_execution_contract
        checkpoint = io.BytesIO()
        torch.save(self.model, checkpoint)
        checkpoint.seek(0)
        with self.assertRaisesRegex(
            RuntimeError, "reprepare, recalibrate and regenerate"
        ):
            torch.load(checkpoint, weights_only=False)

    def test_missing_static_wrapper_state_is_rejected(self):
        state = deepcopy(self.model.state_dict())
        state.pop("_extra_state")
        with self.assertRaisesRegex(
            RuntimeError, "Missing Gemma4 compact vision checkpoint contract"
        ):
            self._make_model().load_state_dict(state, strict=False)

    def test_model_contract_cannot_be_changed_after_preparation(self):
        self.model._vision_execution_contract = "legacy"
        with self.assertRaisesRegex(RuntimeError, "Incompatible.*contract"):
            self.model(self.pixels, self.positions)


if __name__ == "__main__":
    unittest.main()
