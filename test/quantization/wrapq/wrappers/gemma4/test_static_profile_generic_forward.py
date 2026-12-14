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

"""Generic and static models preserve independent vision and text contracts."""

import copy
import io
import unittest
from typing import cast

import torch

from tico.quantization.config.ptq import PTQConfig
from tico.quantization.wrapq.wrappers.gemma4.quant_for_conditional_generation import (
    QuantGemma4ForConditionalGeneration,
)
from tico.quantization.wrapq.wrappers.gemma4.quant_model import QuantGemma4Model
from tico.quantization.wrapq.wrappers.gemma4.quant_vision_model import (
    QuantGemma4VisionModel,
)
from tico.quantization.wrapq.wrappers.gemma4.static_vision_profile import (
    Gemma4StaticVisionProfile,
)

from test.quantization.wrapq.wrappers.gemma4.test_quant_model import (
    _has_gemma4,
    _make_gemma4_config,
    _make_vision_config,
)


def _profile():
    return Gemma4StaticVisionProfile(
        name="custom",
        visual_start_idx=1,
        num_visual_tokens=4,
        max_soft_tokens=5,
        patch_grid_height=4,
        patch_grid_width=4,
        patch_size=4,
        pooling_kernel_size=2,
    )


def _config(profile):
    vision_args = profile.to_vision_model_args()
    del vision_args["profile"]
    return PTQConfig(model_args={"vision": vision_args})


def _positions(profile, height, width, batch=1):
    index = torch.arange(height * width)
    valid = torch.stack((index % width, index // width), dim=-1)
    padded = torch.cat(
        (valid, torch.full((profile.num_patches - height * width, 2), -1)), dim=0
    )
    return padded.unsqueeze(0).expand(batch, -1, -1).clone()


@unittest.skipUnless(_has_gemma4(), "transformers Gemma4 is unavailable")
class TestStaticProfileGenericForward(unittest.TestCase):
    """Compare generic padded vision with fixed compact model execution."""

    def setUp(self):
        rng = torch.get_rng_state()
        self.addCleanup(torch.set_rng_state, rng)
        torch.manual_seed(1191)
        self.profile = _profile()

    def _vision(self):
        from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionModel

        with torch.no_grad():
            fp = Gemma4VisionModel(_make_vision_config()).eval()
            fp.std_bias.zero_()
            fp.std_scale.fill_(1)
            baseline = QuantGemma4VisionModel(copy.deepcopy(fp)).eval()
            configured = QuantGemma4VisionModel(
                copy.deepcopy(fp), qcfg=_config(self.profile)
            ).eval()
        self.assertEqual(configured.static_vision_profile, self.profile)
        return baseline, configured

    def _capture_encoder_inputs(self, vision):
        captured = []

        def hook(_module, _args, kwargs):
            captured.append(tuple(kwargs["inputs_embeds"].shape))

        handle = vision.encoder.register_forward_pre_hook(hook, with_kwargs=True)
        self.addCleanup(handle.remove)
        return captured

    def test_canonical_padded_geometry_is_compacted(self):
        baseline, configured = self._vision()
        observed = self._capture_encoder_inputs(configured)
        pixels = torch.rand(1, self.profile.num_patches, self.profile.patch_vector_size)
        positions = self.profile.build_image_position_ids()
        with torch.no_grad():
            expected = baseline(pixels, positions).last_hidden_state
            actual = configured(pixels, positions).last_hidden_state
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
        self.assertEqual(observed, [(1, self.profile.graph_num_patches, 32)])

    def test_only_generic_model_accepts_variable_geometry(self):
        baseline, configured = self._vision()
        pixels = torch.rand(1, self.profile.num_patches, self.profile.patch_vector_size)
        positions = _positions(self.profile, 2, 8)
        with torch.no_grad():
            expected = baseline(pixels, positions).last_hidden_state
        self.assertTrue(torch.isfinite(expected).all())
        with self.assertRaisesRegex(
            ValueError, "does not match Gemma4 static vision profile"
        ):
            configured(pixels, positions)

    def test_multiple_images_use_independent_compact_batches(self):
        baseline, configured = self._vision()
        observed = self._capture_encoder_inputs(configured)
        pixels = torch.rand(2, self.profile.num_patches, self.profile.patch_vector_size)
        positions = _positions(self.profile, 4, 4, batch=2)
        with torch.no_grad():
            expected = baseline(pixels, positions).last_hidden_state
            actual = configured(pixels, positions).last_hidden_state
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
        self.assertEqual(observed, [(1, self.profile.graph_num_patches, 32)] * 2)
        self.assertEqual(actual.shape, (2 * self.profile.num_visual_tokens, 32))

    def test_generic_checkpoint_compatibility_and_static_rejection(self):
        baseline, configured = self._vision()
        pixels = torch.rand(1, self.profile.num_patches, self.profile.patch_vector_size)
        positions = self.profile.build_image_position_ids()
        baseline.enable_calibration()
        with torch.no_grad():
            baseline(pixels, positions)
        baseline.freeze_qparams()
        state = copy.deepcopy(baseline.state_dict())
        # Previous generic state did include these nullable path markers.
        state["_extra_state"]["static_vision_calibration_contract"] = None
        state["_extra_state"]["vision_calibration_kind"] = "generic"
        restored, _ = self._vision()
        restored.load_state_dict(state)
        with torch.no_grad():
            torch.testing.assert_close(
                restored(pixels, positions).last_hidden_state,
                baseline(pixels, positions).last_hidden_state,
                atol=0,
                rtol=0,
            )
        with self.assertRaisesRegex(
            RuntimeError, "Reprepare, recalibrate and regenerate"
        ):
            configured.load_state_dict(state)

    def test_frozen_legacy_generic_whole_module_preserves_output_and_qparams(self):
        from tico.quantization.wrapq.lifecycle import validate_frozen_model

        baseline, _ = self._vision()
        pixels = torch.rand(1, self.profile.num_patches, self.profile.patch_vector_size)
        positions = _positions(self.profile, 2, 8)
        baseline.enable_calibration()
        with torch.no_grad():
            baseline(pixels, positions)
        baseline.freeze_qparams()
        with torch.no_grad():
            expected = baseline(pixels, positions).last_hidden_state
        frozen = {
            name: observer.require_frozen()
            for name, observer in baseline.named_observers()
        }
        # Before static vision support, generic whole-module snapshots had none
        # of these wrapper metadata fields. Their existing qparams stay intact.
        for attribute in (
            "static_vision_profile",
            "_vision_execution_contract",
            "_static_vision_calibrated",
        ):
            delattr(baseline, attribute)
        for module in baseline.modules():
            if hasattr(module, "_static_vision"):
                delattr(module, "_static_vision")
        checkpoint = io.BytesIO()
        torch.save(baseline, checkpoint)
        checkpoint.seek(0)
        restored = torch.load(checkpoint, weights_only=False)
        validate_frozen_model(restored)
        self.assertIsNone(restored.static_vision_profile)
        with torch.no_grad():
            actual = restored(pixels, positions).last_hidden_state
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        observers = dict(restored.named_observers())
        self.assertEqual(set(observers), set(frozen))
        for name, expected_state in frozen.items():
            actual_state = observers[name].require_frozen()
            for field in (
                "kind",
                "policy",
                "provenance",
                "locked",
                "fake_quant_enabled",
                "observed_shape",
            ):
                self.assertEqual(
                    getattr(actual_state, field), getattr(expected_state, field)
                )
            for field in ("scale", "zero_point"):
                expected_tensor = getattr(expected_state, field)
                actual_tensor = getattr(actual_state, field)
                if expected_tensor is None:
                    self.assertIsNone(actual_tensor)
                else:
                    torch.testing.assert_close(
                        actual_tensor, expected_tensor, atol=0, rtol=0
                    )

    def test_legacy_static_without_profile_metadata_is_rejected(self):
        _, configured = self._vision()
        for attribute in (
            "static_vision_profile",
            "_vision_execution_contract",
            "_static_vision_calibrated",
        ):
            delattr(configured, attribute)
        checkpoint = io.BytesIO()
        torch.save(configured, checkpoint)
        checkpoint.seek(0)
        with self.assertRaisesRegex(
            RuntimeError, "Reprepare, recalibrate and regenerate"
        ):
            torch.load(checkpoint, weights_only=False)

    def test_video_frames_use_compact_vision_and_text_only_is_unchanged(self):
        from transformers.models.gemma4.modeling_gemma4 import (
            Gemma4ForConditionalGeneration,
        )

        with torch.no_grad():
            fp = Gemma4ForConditionalGeneration(_make_gemma4_config()).eval()
            fp.model.vision_tower.std_bias.zero_()
            fp.model.vision_tower.std_scale.fill_(1)
            baseline = QuantGemma4ForConditionalGeneration(copy.deepcopy(fp)).eval()
            configured = QuantGemma4ForConditionalGeneration(
                copy.deepcopy(fp), qcfg=_config(self.profile)
            ).eval()
        owner = cast(QuantGemma4Model, configured.model.wrapped)
        assert owner.vision_tower is not None
        vision = cast(QuantGemma4VisionModel, owner.vision_tower.wrapped)
        self.assertEqual(vision.static_vision_profile, self.profile)
        observed = self._capture_encoder_inputs(vision)
        frames = 2
        pixels = torch.rand(
            1, frames, self.profile.num_patches, self.profile.patch_vector_size
        )
        positions = (
            self.profile.build_image_position_ids()
            .unsqueeze(1)
            .expand(-1, frames, -1, -1)
        )
        ids = torch.tensor(
            [[2] + [11] * (frames * self.profile.num_visual_tokens) + [5]]
        )
        with torch.no_grad():
            kwargs = dict(
                input_ids=ids,
                pixel_values_videos=pixels,
                video_position_ids=positions,
                use_cache=False,
            )
            expected = baseline(**kwargs).logits
            actual = configured(**kwargs).logits
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
            self.assertEqual(
                observed, [(1, self.profile.graph_num_patches, 32)] * frames
            )
            text_ids = torch.tensor([[2, 5, 6]])
            expected_text = baseline(input_ids=text_ids, use_cache=False).logits
            actual_text = configured(input_ids=text_ids, use_cache=False).logits
            torch.testing.assert_close(actual_text, expected_text, atol=0, rtol=0)
            self.assertEqual(
                observed, [(1, self.profile.graph_num_patches, 32)] * frames
            )


if __name__ == "__main__":
    unittest.main()
