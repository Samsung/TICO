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

"""Static profiles declare compact computation for the model lifecycle."""

import io
import unittest
from contextlib import ExitStack
from copy import deepcopy
from unittest import mock

import torch

from tico.quantization.config.ptq import PTQConfig
from tico.quantization.config.specs import no_quant
from tico.quantization.wrapq.observers.base import ObserverBase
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
        """Both public input forms select the same profile-defined computation."""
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
                lambda: self.model(pixels, positions), ValueError, "does not match"
            )
        self.assertFalse(self.model._static_vision_calibrated)

    def test_all_images_validate_before_any_observation(self):
        self.model.enable_calibration()
        pixels = self.pixels.expand(2, -1, -1)
        positions = self.positions.expand(2, -1, -1).clone()
        positions[1, 0] = -1
        self._assert_no_observation(
            lambda: self.model(pixels, positions), ValueError, "does not match"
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

    def test_roundtrip_retains_static_execution(self):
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

    def test_calibration_uses_one_contract_and_reset_clears_readiness(self):
        self.model.enable_calibration()
        with torch.no_grad():
            self.model(self.pixels, self.positions)
            self.model(*self.profile.compact_inputs(self.pixels, self.positions))
        self.assertTrue(self.model._static_vision_calibrated)
        self.assertFalse(hasattr(self.model, "_vision_calibration_kind"))
        self.model.enable_calibration()
        self.assertFalse(self.model._static_vision_calibrated)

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
        model.require_static_compact_calibration(self.profile)
        self._assert_encoder_length(model, self.pixels, self.positions, 4)

    def test_failed_encoder_does_not_create_readiness(self):
        self.model.enable_calibration()
        with mock.patch.object(
            self.model.encoder, "forward", side_effect=RuntimeError("encoder failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "encoder failed"):
                self.model(self.pixels, self.positions)
        self.assertFalse(self.model._static_vision_calibrated)

    def test_checkpoint_rejects_legacy_or_changed_contract(self):
        for change in ("legacy", "version", "geometry"):
            state = deepcopy(self.model.state_dict())
            if change == "legacy":
                state["_extra_state"].pop("vision_execution_contract")
            elif change == "version":
                state["_extra_state"]["vision_execution_contract"]["version"] = 0
            else:
                state["_extra_state"]["vision_execution_contract"]["profile"][
                    "patch_grid_width"
                ] = 99
            with (
                self.subTest(change=change),
                self.assertRaisesRegex(
                    RuntimeError, "Reprepare, recalibrate and regenerate"
                ),
            ):
                self._make_model().load_state_dict(state)

    def test_legacy_whole_module_checkpoint_is_rejected_on_load(self):
        del self.model._vision_execution_contract
        checkpoint = io.BytesIO()
        torch.save(self.model, checkpoint)
        checkpoint.seek(0)
        with self.assertRaisesRegex(
            RuntimeError, "Reprepare, recalibrate and regenerate"
        ):
            torch.load(checkpoint, weights_only=False)

    def test_missing_static_wrapper_state_is_rejected(self):
        state = deepcopy(self.model.state_dict())
        state.pop("_extra_state")
        with self.assertRaisesRegex(
            RuntimeError, "Missing Gemma4 static vision quantization contract"
        ):
            self._make_model().load_state_dict(state, strict=False)

    def test_model_contract_cannot_be_changed_after_preparation(self):
        self.model.static_vision_profile = None
        with self.assertRaisesRegex(RuntimeError, "Incompatible.*contract"):
            self.model(self.pixels, self.positions)


if __name__ == "__main__":
    unittest.main()
