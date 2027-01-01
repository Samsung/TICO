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

"""Native padded HF reference versus variable-geometry compact vision.

Tiny deterministic random weights prove numerical and lifecycle contracts;
these measurements do not establish pretrained E2B/E4B benchmark accuracy.
"""

import copy
import io
import unittest
from contextlib import ExitStack
from typing import Any
from unittest import mock

import torch
from tico.quantization import convert, prepare
from tico.quantization.config.gemma4_builders import build_gemma4_ptq_config
from tico.quantization.config.ptq import PTQConfig
from tico.quantization.config.specs import affine, mx
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.qscheme import QScheme
from tico.quantization.wrapq.wrappers.gemma4.quant_for_conditional_generation import (
    QuantGemma4ForConditionalGeneration,
)
from tico.quantization.wrapq.wrappers.gemma4.quant_multimodal_embedder import (
    QuantGemma4MultimodalEmbedder,
)
from tico.quantization.wrapq.wrappers.gemma4.quant_vision_model import (
    QuantGemma4VisionModel,
)

from test.quantization.wrapq.wrappers.gemma4.test_quant_for_conditional_generation import (
    _has_gemma4,
    _make_gemma4_config,
)
from test.quantization.wrapq.wrappers.gemma4.test_quant_text_model import (
    _make_text_config,
)


def numerical_metrics(expected, actual):
    lhs, rhs = expected.double().flatten(), actual.double().flatten()
    error = rhs - lhs
    return {
        "max_abs": error.abs().max().item(),
        "relative_l2": (error.norm() / lhs.norm().clamp_min(1e-30)).item(),
        "cosine": torch.nn.functional.cosine_similarity(lhs, rhs, dim=0).item(),
    }


def _pixels(grids, dtype=torch.float32):
    """Canonical native-style padded rows with different valid patch counts."""
    capacity, vector = 28, 3 * 4**2
    pixels = torch.randn(len(grids), capacity, vector, dtype=dtype)
    positions = torch.full((len(grids), capacity, 2), -1, dtype=torch.long)
    for image, (height, width) in enumerate(grids):
        count = height * width
        coords = torch.arange(count)
        positions[image, :count] = torch.stack((coords % width, coords // width), -1)
        pixels[image, 0] = 0  # Real black patch must never be discarded.
        # Padding values are deliberately nonzero to expose accidental attention.
        pixels[image, count:] = 100
    return pixels, positions


def _sample(image_grids=(), frame_grids=(), dtype=torch.float32):
    sample: dict[str, torch.Tensor] = {}
    ids = [2, 20]
    if image_grids:
        pixels, positions = _pixels(image_grids, dtype)
        sample.update(pixel_values=pixels, image_position_ids=positions)
        for index, (height, width) in enumerate(image_grids):
            ids.extend([10] * (height * width // 4))
            ids.extend([21 + index, 25 + index])
    if frame_grids:
        pixels, positions = _pixels(frame_grids, dtype)
        sample.update(
            pixel_values_videos=pixels.unsqueeze(0),
            video_position_ids=positions.unsqueeze(0),
        )
        for index, (height, width) in enumerate(frame_grids):
            ids.append(30 + index)  # Preserve interleaved frame/timestamp tokens.
            ids.extend([11] * (height * width // 4))
    ids.append(40)
    sample["input_ids"] = torch.tensor([ids])
    return sample


def _capture(model, sample):
    """Capture real module outputs and actual HF attention operands/results."""
    from transformers.models.gemma4 import modeling_gemma4 as hf

    root = model.wrapped if hasattr(model, "wrapped") else model
    core = root.model.wrapped if hasattr(root.model, "wrapped") else root.model
    vision = (
        core.vision_tower.wrapped
        if hasattr(core.vision_tower, "wrapped")
        else core.vision_tower
    )
    wrapped = isinstance(vision, QuantGemma4VisionModel)
    encoder = vision.encoder.wrapped if wrapped else vision.encoder
    attention = (
        encoder.layers[0].wrapped.self_attn.wrapped
        if wrapped
        else encoder.layers[0].self_attn
    )
    captured: dict[str, Any] = {
        name: []
        for name in (
            "patch",
            "layer",
            "pooled",
            "visual",
            "logits_raw",
            "logits",
            "softmax",
            "pv",
        )
    }

    def save(name, select=lambda output: output):
        def hook(_module, _args, output):
            captured[name].append(select(output).detach().clone())

        return hook

    with ExitStack() as stack:
        for name, module, select in (
            ("patch", vision.patch_embedder, lambda output: output),
            ("layer", encoder.layers[0], lambda output: output),
            ("pooled", vision.pooler, lambda output: output[0][output[1]]),
            ("visual", core.embed_vision, lambda output: output),
        ):
            stack.callback(module.register_forward_hook(save(name, select)).remove)

        def text_inputs(_module, _args, kwargs):
            captured["fused"] = kwargs["inputs_embeds"].detach().clone()
            if kwargs.get("per_layer_inputs") is not None:
                captured["ple"] = kwargs["per_layer_inputs"].detach().clone()

        stack.callback(
            core.language_model.register_forward_pre_hook(
                text_inputs, with_kwargs=True
            ).remove
        )
        if wrapped:
            original = attention._fq
            sites = {
                attention.obs_logits_raw: "logits_raw",
                attention.obs_logits: "logits",
                attention.obs_softmax: "softmax",
                attention.obs_attn_out: "pv",
            }

            def capture_site(tensor, observer, **kwargs):
                result = original(tensor, observer, **kwargs)
                if observer in sites:
                    captured[sites[observer]].append(result.detach().clone())
                return result

            stack.enter_context(
                mock.patch.object(attention, "_fq", side_effect=capture_site)
            )
        else:
            original = hf.eager_attention_forward

            def capture_hf(module, query, key, value, attention_mask, **kwargs):
                output = original(module, query, key, value, attention_mask, **kwargs)
                if isinstance(module, hf.Gemma4VisionAttention):
                    raw = query @ hf.repeat_kv(
                        key, module.num_key_value_groups
                    ).transpose(-1, -2)
                    captured["logits_raw"].append(raw.detach().clone())
                    captured["logits"].append(
                        (raw * kwargs["scaling"]).detach().clone()
                    )
                    captured["softmax"].append(output[1].detach().clone())
                    captured["pv"].append(output[0].transpose(1, 2).detach().clone())
                return output

            stack.enter_context(
                mock.patch.object(hf, "eager_attention_forward", side_effect=capture_hf)
            )
        captured["prefill"] = model(**sample, use_cache=False).logits.detach().clone()
    if wrapped:
        groups = attention.num_key_value_heads
        for name in ("logits_raw", "logits", "softmax", "pv"):
            values = captured[name]
            captured[name] = [
                torch.cat(values[i : i + groups], dim=1)
                for i in range(0, len(values), groups)
            ]
    for name in ("pooled", "visual"):
        captured[name] = torch.cat(captured[name], dim=0)
    return captured


@unittest.skipUnless(_has_gemma4(), "transformers Gemma4 is unavailable")
class TestVariableVisionNumerical(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(1193)
        from transformers.models.gemma4.modeling_gemma4 import (
            Gemma4ForConditionalGeneration,
        )

        config = _make_gemma4_config()
        config.text_config = _make_text_config(
            vocab_size=256,
            hidden_size_per_layer_input=4,
            vocab_size_per_layer_input=256,
        )
        config.vision_config.default_output_length = 7
        self.fp = Gemma4ForConditionalGeneration(config).eval()
        self.fp.config.vision_config._attn_implementation = "eager"
        with torch.no_grad():
            self.fp.model.vision_tower.std_bias.zero_()
            self.fp.model.vision_tower.std_scale.fill_(1)

    def _assert_boundaries(
        self, reference, candidate, sample, dtype, *, raw_compaction=False
    ):
        # FP32 covers the nearby wrappers' GEMM roundoff. BF16 includes the
        # existing folded patch projection: HF evaluates 2*(pixels-.5) before
        # Linear, whereas the wrapper rounds 2*W and the folded bias first.
        # Allow four BF16 eps for that reordering plus norm/RoPE/reduction
        # rounding, scaled by each boundary's RMS for near-zero components.
        # This remains a direct elementwise assertion at every captured site.
        def assert_tensor(actual, expected, site):
            atol = rtol = 2e-5
            if dtype == torch.bfloat16:
                rtol = (1 if raw_compaction else 4) * torch.finfo(dtype).eps
                atol = rtol * expected.float().square().mean().sqrt().item()
            torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol, msg=site)

        counts_by_call = []
        if "image_position_ids" in sample:
            counts_by_call.append(
                (sample["image_position_ids"][..., 0] >= 0).sum(-1).tolist()
            )
        if "video_position_ids" in sample:
            counts_by_call.append(
                (sample["video_position_ids"].flatten(0, 1)[..., 0] >= 0)
                .sum(-1)
                .tolist()
            )
        for site in ("patch", "layer", "logits_raw", "logits", "softmax", "pv"):
            index = 0
            for baseline, counts in zip(reference[site], counts_by_call):
                for batch, count in enumerate(counts):
                    expected = (
                        baseline[batch : batch + 1, :count]
                        if site in ("patch", "layer")
                        else baseline[batch : batch + 1, :, :count]
                    )
                    if site in ("logits_raw", "logits", "softmax"):
                        expected = expected[..., :count]
                    actual = candidate[site][index]
                    assert_tensor(actual, expected, site)
                    self.assertEqual(
                        actual.shape[-2 if site not in ("patch", "layer") else 1], count
                    )
                    index += 1
            self.assertEqual(index, len(candidate[site]))
        for site in ("pooled", "visual", "fused", "ple"):
            assert_tensor(candidate[site], reference[site], site)
        if dtype == torch.bfloat16 and not raw_compaction:
            # Propagating BF16 vision roundoff through the original text model
            # can change cancelling near-zero logit components by several ULPs.
            # Check the complete prefill-logit vector at two BF16 eps, rather
            # than assigning cancelling components an arbitrary tolerance.
            error = (candidate["prefill"].float() - reference["prefill"].float()).norm()
            magnitude = reference["prefill"].float().norm()
            self.assertTrue(torch.all(error <= 2 * torch.finfo(dtype).eps * magnitude))
        else:
            assert_tensor(candidate["prefill"], reference["prefill"], "prefill")
        placeholders = (
            ((sample["input_ids"] == 10) | (sample["input_ids"] == 11)).sum().item()
        )
        self.assertEqual(candidate["visual"].shape[0], placeholders)
        # Exact visual order and dynamic slot placement follow the native
        # prompt rather than deployment fusion slots.
        visual_mask = (sample["input_ids"] == 10) | (sample["input_ids"] == 11)
        torch.testing.assert_close(
            candidate["fused"][visual_mask], candidate["visual"], atol=0, rtol=0
        )

    def test_native_padded_hf_and_compact_fp32_bf16_all_boundaries(self):
        self.fp_metrics = {}
        for dtype in (torch.float32, torch.bfloat16):
            reference = copy.deepcopy(self.fp).to(dtype)
            # Share the original HF text host to isolate vision compaction and
            # projection from unrelated text wrapper BF16 arithmetic changes.
            candidate = copy.deepcopy(self.fp).to(dtype)
            candidate.model.vision_tower = QuantGemma4VisionModel(
                candidate.model.vision_tower, qcfg=PTQConfig()
            ).eval()
            candidate.model.embed_vision = QuantGemma4MultimodalEmbedder(
                candidate.model.embed_vision, qcfg=PTQConfig()
            ).eval()
            for name, images, frames in (
                ("landscape", ((2, 4),), ()),
                ("portrait", ((4, 2),), ()),
                ("square", ((4, 4),), ()),
                ("wide", ((2, 6),), ()),
                ("multi_image", ((2, 4), (4, 4)), ()),
                ("video", (), ((2, 4), (4, 4), (2, 6))),
                ("image_and_video", ((4, 2),), ((2, 6), (4, 4))),
            ):
                with self.subTest(dtype=dtype, geometry=name), torch.no_grad():
                    sample = _sample(images, frames, dtype)
                    before = _capture(reference, sample)
                    after = _capture(candidate, sample)
                    self._assert_boundaries(before, after, sample, dtype)
                    self.fp_metrics[f"{dtype}/{name}"] = {
                        site: numerical_metrics(before[site], after[site])
                        for site in ("visual", "prefill")
                    }

    def test_raw_hf_compaction_fp32_bf16_parity(self):
        from tico.quantization.wrapq.wrappers.gemma4.vision_compaction import (
            install_gemma4_compact_vision,
        )

        self.raw_compaction_metrics = {}
        for dtype in (torch.float32, torch.bfloat16):
            reference = copy.deepcopy(self.fp).to(dtype)
            candidate = copy.deepcopy(reference)
            install_gemma4_compact_vision(candidate)
            for name, images, frames in (
                ("landscape", ((2, 4),), ()),
                ("portrait", ((4, 2),), ()),
                ("square", ((4, 4),), ()),
                ("wide", ((2, 6),), ()),
                ("multi_image", ((2, 4), (4, 4)), ()),
                ("video", (), ((2, 4), (4, 4), (2, 6))),
                ("image_and_video", ((4, 2),), ((2, 6), (4, 4))),
            ):
                with self.subTest(dtype=dtype, geometry=name), torch.no_grad():
                    sample = _sample(images, frames, dtype)
                    before, after = _capture(reference, sample), _capture(
                        candidate, sample
                    )
                    self._assert_boundaries(
                        before, after, sample, dtype, raw_compaction=True
                    )
                    self.raw_compaction_metrics[f"{dtype}/{name}"] = {
                        site: numerical_metrics(before[site], after[site])
                        for site in ("visual", "prefill")
                    }

    def _w4a16(self):
        return build_gemma4_ptq_config(
            num_text_layers=self.fp.config.text_config.num_hidden_layers,
            num_vision_layers=self.fp.config.vision_config.num_hidden_layers,
            linear_weight=affine(DType.uint(4)),
            vision_patch_embed_weight=affine(DType.uint(4)),
        )

    @torch.no_grad()
    def test_lm_head_state_dict_roundtrip(self):
        qcfg = self._w4a16()
        sample = _sample(((2, 4),))
        source = prepare(copy.deepcopy(self.fp), qcfg).eval()
        source(**sample, use_cache=False)
        source = convert(source)
        head = source.wrapped.get_output_embeddings()
        embedding = source.wrapped.get_input_embeddings()
        self.assertIs(head.weight, embedding.weight)

        for independent in (False, True):
            with self.subTest(independent=independent):
                if independent:
                    # Mimic the separate parameter installed by lm_head_gptq.
                    head.weight = torch.nn.Parameter(-head.weight, requires_grad=False)
                restored = prepare(copy.deepcopy(self.fp), qcfg).eval()
                restored.load_state_dict(source.state_dict())
                table = restored.wrapped.get_input_embeddings().weight
                projection = restored.wrapped.get_output_embeddings().weight
                self.assertEqual(projection is not table, independent)
                self.assertTrue(torch.equal(table, embedding.weight))
                self.assertTrue(torch.equal(projection, head.weight))
                self.assertTrue(
                    torch.equal(
                        restored(**sample, use_cache=False).logits,
                        source(**sample, use_cache=False).logits,
                    )
                )

    def test_w4a16_multi_geometry_calibration_checkpoint_and_generation(self):
        qcfg = self._w4a16()
        prepared = prepare(copy.deepcopy(self.fp), qcfg)
        samples = [
            _sample(((2, 4),)),
            _sample(((4, 4),)),
            _sample(((2, 6),)),
            _sample((), ((4, 2), (2, 6))),
        ]
        with torch.no_grad():
            for sample in samples:
                prepared(**sample, use_cache=False)
        frozen = convert(prepared)
        state_data, whole_data = io.BytesIO(), io.BytesIO()
        torch.save(frozen.state_dict(), state_data)
        torch.save(frozen, whole_data)
        state_data.seek(0)
        whole_data.seek(0)
        restored = prepare(copy.deepcopy(self.fp), qcfg)
        restored.load_state_dict(torch.load(state_data, weights_only=False))
        whole = torch.load(whole_data, weights_only=False)
        self.quant_metrics = {}
        self.vision_only_metrics = {}
        self.geometry_generations: dict[str, dict[str, list[list[int]]]] = {}
        # Reuse the exact same frozen vision/projection weights and qparams.
        # Keeping the original HF text host separates vision quantization from
        # text and multimodal-fusion quantization in the full-model experiment.
        quant_core = frozen.wrapped.model.wrapped
        vision_only = copy.deepcopy(self.fp)
        vision_only.model.vision_tower = copy.deepcopy(quant_core.vision_tower)
        vision_only.model.embed_vision = copy.deepcopy(quant_core.embed_vision)
        snapshot = {
            name: value.detach().clone()
            for name, value in frozen.state_dict().items()
            if isinstance(value, torch.Tensor)
        }
        with torch.no_grad():
            # Novel valid count24 and mixed image/frame counts were absent from
            # calibration; perTensor activation grids are independent of length.
            for name, sample in (
                ("unseen", _sample(((4, 6),))),
                ("multi_image", _sample(((4, 2), (4, 6)))),
                ("video", _sample((), ((2, 6), (2, 4), (4, 4)))),
            ):
                before = _capture(self.fp, sample)
                after = _capture(frozen, sample)
                branch_only = _capture(vision_only, sample)
                torch.testing.assert_close(
                    branch_only["visual"], after["visual"], atol=0, rtol=0
                )
                visual_mask = (sample["input_ids"] == 10) | (sample["input_ids"] == 11)
                torch.testing.assert_close(
                    branch_only["fused"][visual_mask],
                    branch_only["visual"],
                    atol=0,
                    rtol=0,
                )
                self.assertTrue(torch.isfinite(branch_only["prefill"]).all())
                self.vision_only_metrics[name] = {
                    site: numerical_metrics(before[site], branch_only[site])
                    for site in ("visual", "fused", "prefill")
                }
                self.geometry_generations[name] = {}
                for label, generation_model in (
                    ("FP", self.fp),
                    ("vision_only", vision_only),
                    ("full_quant", frozen),
                ):
                    generated = generation_model.generate(
                        **sample,
                        max_new_tokens=3,
                        do_sample=False,
                        use_cache=False,
                        suppress_tokens=[10, 11, 12],
                        eos_token_id=None,
                        pad_token_id=0,
                    )
                    self.assertEqual(
                        generated.shape[-1], sample["input_ids"].shape[-1] + 3
                    )
                    torch.testing.assert_close(
                        generated[:, :-3], sample["input_ids"], atol=0, rtol=0
                    )
                    self.geometry_generations[name][label] = generated[:, -3:].tolist()
                for clone in (restored, whole):
                    actual = clone(**sample, use_cache=False).logits
                    torch.testing.assert_close(actual, after["prefill"], atol=0, rtol=0)
                self.quant_metrics[name] = {
                    site: numerical_metrics(before[site], after[site])
                    for site in ("visual", "fused", "prefill")
                }
                self.assertTrue(torch.isfinite(after["prefill"]).all())
            sample = _sample(((4, 6),))
            self.generated_tokens: list[list[list[int]]] = []
            for model in (frozen, restored, whole):
                tokens = model.generate(
                    **sample,
                    max_new_tokens=3,
                    do_sample=False,
                    use_cache=False,
                    suppress_tokens=[10, 11, 12],
                    eos_token_id=None,
                    pad_token_id=0,
                )
                self.generated_tokens.append(tokens.tolist())
            self.assertEqual(self.generated_tokens[0], self.generated_tokens[1])
            self.assertEqual(self.generated_tokens[0], self.generated_tokens[2])
        for name, value in snapshot.items():
            torch.testing.assert_close(
                frozen.state_dict()[name], value, atol=0, rtol=0, msg=name
            )

    def test_mixed_count_image_and_video_placeholder_mismatches_reject(self):
        candidate = QuantGemma4ForConditionalGeneration(
            copy.deepcopy(self.fp), qcfg=PTQConfig()
        ).eval()
        for sample, token_id in (
            (_sample(((2, 4), (4, 4))), 10),
            (_sample((), ((2, 4), (4, 4))), 11),
        ):
            with self.subTest(token_id=token_id), torch.no_grad():
                ids = sample["input_ids"].clone()
                placeholder = (ids == token_id).nonzero()[0, 1]
                ids[0, placeholder] = 20
                with self.assertRaisesRegex(ValueError, "placeholder count"):
                    candidate(**{**sample, "input_ids": ids}, use_cache=False)
                ids = sample["input_ids"].clone()
                ids[0, 1] = token_id
                with self.assertRaisesRegex(ValueError, "placeholder count"):
                    candidate(**{**sample, "input_ids": ids}, use_cache=False)

    def test_variable_attention_policy_extent_contracts(self):
        from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionAttention

        attention = Gemma4VisionAttention(
            self.fp.config.vision_config, layer_idx=0
        ).eval()
        samples = []
        for length in (8, 12, 16):
            hidden = torch.randn(1, length, self.fp.config.vision_config.hidden_size)
            angles = torch.randn(1, length, self.fp.config.vision_config.head_dim)
            samples.append((hidden, (angles.cos(), angles.sin())))
        for name, spec in (
            ("per_tensor", affine(DType.int(16))),
            (
                "head_channel",
                affine(DType.int(16), qscheme=QScheme.PER_CHANNEL_SYMM, channel_axis=1),
            ),
            ("mx", mx(axis=-1)),
        ):
            with self.subTest(policy=name):
                qcfg = PTQConfig()
                qcfg.set_override("logits", spec)
                prepared = prepare(copy.deepcopy(attention), qcfg)
                with torch.no_grad():
                    for hidden, rope in samples[:2]:
                        prepared(hidden, rope, None)
                frozen = convert(prepared)
                with torch.no_grad():
                    for hidden, rope in samples:
                        result = frozen(hidden, rope, None)[0]
                        self.assertEqual(result.shape[:2], hidden.shape[:2])
                        self.assertTrue(torch.isfinite(result).all())
        # A token-indexed frozen affine grid cannot represent another token
        # extent. Reject it explicitly instead of copying/truncating qparams.
        qcfg = PTQConfig()
        qcfg.set_override(
            "logits",
            affine(DType.int(16), qscheme=QScheme.PER_CHANNEL_SYMM, channel_axis=3),
        )
        prepared = prepare(copy.deepcopy(attention), qcfg)
        with torch.no_grad():
            prepared(*samples[0], None)
            with self.assertRaisesRegex(
                (ValueError, RuntimeError), "(shape|extent|channel|dimension)"
            ):
                prepared(*samples[1], None)
        frozen = convert(prepared)
        with (
            torch.no_grad(),
            self.assertRaisesRegex(
                (ValueError, RuntimeError), "(shape|extent|channel|dimension)"
            ),
        ):
            frozen(*samples[1], None)


if __name__ == "__main__":
    unittest.main()
