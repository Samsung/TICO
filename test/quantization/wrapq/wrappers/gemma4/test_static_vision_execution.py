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

"""Scoped static vision execution leaves generic calls and checkpoint state intact."""

import io
import unittest
from contextlib import ExitStack
from copy import deepcopy
from unittest import mock

import torch

from tico.quantization.config.ptq import PTQConfig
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
    """Protect validation, scope lifetime, and calibration path provenance."""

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

    def test_static_scope_compacts_encoder_and_validates_only_once(self):
        """A configured profile affects only scoped calls, including repeated forwards."""
        baseline = self._assert_encoder_length(
            self.model, self.pixels, self.positions, 8
        )
        original = Gemma4StaticVisionProfile.validate_image_position_ids
        with mock.patch.object(
            Gemma4StaticVisionProfile,
            "validate_image_position_ids",
            autospec=True,
            side_effect=original,
        ) as validator:
            with self.model.static_execution(
                self.pixels, self.positions, device="cpu"
            ) as compact:
                for _ in range(2):
                    actual = self._assert_encoder_length(
                        self.model, compact[0], compact[1], 4
                    )
                    torch.testing.assert_close(actual, baseline, atol=1e-5, rtol=1e-5)
            self.assertEqual(validator.call_count, 1)
        self._assert_encoder_length(self.model, self.pixels, self.positions, 8)

    def test_invalid_external_compact_positions_fail_before_observers(self):
        """A compact shape alone cannot prove the coordinate grid."""
        self.model.enable_calibration()
        positions = self.profile.build_image_position_ids(compact=True)
        positions[:, 0] = positions[:, 1]

        def invalid_call():
            with self.model.static_execution(self.pixels[:, :4], positions):
                self.fail("Invalid coordinates entered the scope.")

        self._assert_no_observation(invalid_call, ValueError, "does not match")
        self.assertIsNone(self.model._vision_calibration_kind)
        self.assertIsNone(self.model._static_vision_calibration_contract)

    def test_replaced_or_mutated_scoped_inputs_fail_before_observers(self):
        """Identity and mutation metadata reject a substituted or modified input."""
        self.model.enable_calibration()
        for change in ("positions", "pixels", "mutate"):
            with self.subTest(change=change):
                with self.model.static_execution(
                    self.pixels, self.positions
                ) as compact:
                    pixels, positions = compact
                    if change == "positions":
                        positions = positions.clone()
                    elif change == "pixels":
                        pixels = pixels.clone()
                    else:
                        positions[:, 0] = -1
                    self._assert_no_observation(
                        lambda: self.model(pixels, positions),
                        ValueError,
                        "changed after host validation",
                    )
                if change == "mutate":
                    self.positions = self.profile.build_image_position_ids()
        self.assertIsNone(self.model._vision_calibration_kind)
        self.assertIsNone(self.model._static_vision_calibration_contract)

    def test_exception_resets_scope_before_next_generic_call(self):
        """A failed scope cannot change the following ordinary call's sequence."""
        with self.assertRaisesRegex(RuntimeError, "intentional scope failure"):
            with self.model.static_execution(self.pixels, self.positions) as compact:
                self._assert_encoder_length(self.model, compact[0], compact[1], 4)
                raise RuntimeError("intentional scope failure")
        self._assert_encoder_length(self.model, self.pixels, self.positions, 8)

    def test_scope_binding_is_not_serialized_even_when_saved_inside_scope(self):
        """State-dict and whole-module snapshots reload with generic execution."""
        with self.model.static_execution(self.pixels, self.positions) as compact:
            self._assert_encoder_length(self.model, compact[0], compact[1], 4)
            state = deepcopy(self.model.state_dict())
            buffer = io.BytesIO()
            torch.save(self.model, buffer)
            buffer.seek(0)
            pickled = torch.load(buffer, weights_only=False)
            from_state = self._make_model()
            from_state.load_state_dict(state)
            for model in (pickled, from_state):
                self._assert_encoder_length(model, self.pixels, self.positions, 8)
        for model in (pickled, from_state, self.model):
            self._assert_encoder_length(model, self.pixels, self.positions, 8)
        self.assertFalse(any("static_execution" in key for key in state))

    def test_mixed_calibration_paths_reject_both_orders_before_observation(self):
        """Generic and compact statistics cannot populate the same calibration cycle."""
        for first in ("generic", "compact"):
            with self.subTest(first=first):
                self.model.enable_calibration()
                with torch.no_grad():
                    if first == "generic":
                        self.model(self.pixels, self.positions)
                    else:
                        with self.model.static_execution(
                            self.pixels, self.positions
                        ) as compact:
                            self.model(*compact)
                marker = deepcopy(self.model._static_vision_calibration_contract)

                def opposite_call():
                    if first == "generic":
                        with self.model.static_execution(
                            self.pixels, self.positions
                        ) as compact:
                            self.model(*compact)
                    else:
                        self.model(self.pixels, self.positions)

                self._assert_no_observation(
                    opposite_call, RuntimeError, "Cannot mix generic and compact"
                )
                self.assertEqual(self.model._vision_calibration_kind, first)
                self.assertEqual(self.model._static_vision_calibration_contract, marker)

    def test_generic_calibration_has_no_compact_marker_and_reset_clears_kind(self):
        """Only successful explicit static calibration produces compact provenance."""
        self.model.enable_calibration()
        with torch.no_grad():
            self.model(self.pixels, self.positions)
        self.assertEqual(self.model._vision_calibration_kind, "generic")
        self.assertIsNone(self.model._static_vision_calibration_contract)
        self.model.enable_calibration()
        self.assertIsNone(self.model._vision_calibration_kind)
        with (
            torch.no_grad(),
            self.model.static_execution(self.pixels, self.positions) as compact,
        ):
            self.model(*compact)
        self.assertEqual(self.model._vision_calibration_kind, "compact")
        self.assertEqual(
            self.model._static_vision_calibration_contract, self.profile.to_manifest()
        )
        self.model.enable_calibration()
        self.assertIsNone(self.model._vision_calibration_kind)
        self.assertIsNone(self.model._static_vision_calibration_contract)

    def test_failed_static_encoder_does_not_create_compact_provenance(self):
        """Entering a scope or reaching the encoder cannot attest a completed sample."""
        self.model.enable_calibration()
        with self.model.static_execution(self.pixels, self.positions) as compact:
            with mock.patch.object(
                self.model.encoder,
                "forward",
                side_effect=RuntimeError("encoder failed"),
            ):
                with self.assertRaisesRegex(RuntimeError, "encoder failed"):
                    self.model(*compact)
        self.assertIsNone(self.model._static_vision_calibration_contract)

    def test_checkpoint_rejects_unknown_or_inconsistent_calibration_kind(self):
        """Corrupted calibration-kind discriminators are rejected on state load."""
        for kind, marker in (
            ("unknown", None),
            ("generic", self.profile.to_manifest()),
        ):
            with self.subTest(kind=kind):
                state = deepcopy(self.model.state_dict())
                state["_extra_state"]["vision_calibration_kind"] = kind
                state["_extra_state"]["static_vision_calibration_contract"] = marker
                with self.assertRaisesRegex(RuntimeError, "calibration"):
                    self._make_model().load_state_dict(state)


if __name__ == "__main__":
    unittest.main()
