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

"""Tests for the T8(c) weighted Hessian accumulation (``sample_weights``).

Covers the opt-in ``GPTQConfig.sample_weights`` knob: per-calibration-batch
weights ``H = Σ_b w_b · x_b x_bᵀ``. Each entry is either a non-negative
finite scalar or a 1-D non-negative finite tensor of length ``inp.shape[0]``
(sqrt-weighted onto the input before the reshape that merges batch and
sequence into rows, so every token of row ``r`` gets weight ``w[r]``).

The default ``sample_weights=None`` path must stay bit-identical to the
pre-T8(c) behavior.
"""

import dataclasses
import unittest
from unittest import mock

import torch

from tico.quantization import convert, prepare
from tico.quantization.algorithm.gptq.gptq import GPTQ
from tico.quantization.config.gemma4_gptq import Gemma4GPTQConfig
from tico.quantization.config.gptq import GPTQConfig, UniversalGPTQConfig
from tico.quantization.config.qwen3_vl_gptq import Qwen3VLGPTQConfig
from tico.quantization.recipes.utils import filter_dataclass_kwargs


def _bits(t: torch.Tensor | None) -> torch.Tensor:
    """Return the raw float32 bit pattern of a tensor (bit-identity check)."""
    assert t is not None, "H must have been accumulated by add_batch"
    return t.detach().cpu().contiguous().view(torch.int32)


def _linear_gptq() -> GPTQ:
    """A fresh GPTQ state over a small deterministic Linear layer."""
    torch.manual_seed(0)
    return GPTQ(torch.nn.Linear(4, 3, bias=False))


class _TwoLinearModel(torch.nn.Module):
    """Minimal model accepted by the classic GPTQ quantizer (no model.layers)."""

    def __init__(self):
        super().__init__()
        self.m = torch.nn.ModuleList([torch.nn.Linear(16, 16) for _ in range(2)])

    def forward(self, x):
        for layer in self.m:
            x = layer(x)
        return x


# --- Config validation tests ---


class TestSampleWeightsConfig(unittest.TestCase):
    def test_default_is_none(self):
        conf = GPTQConfig()
        conf.validate()
        self.assertIsNone(conf.sample_weights)

    def test_valid_entries(self):
        GPTQConfig(sample_weights=[1.0, 0, 2]).validate()
        GPTQConfig(sample_weights=(1.0, torch.tensor([0.5, 2.0]))).validate()
        GPTQConfig(sample_weights=torch.tensor([1.0, 2.0])).validate()

    def test_rejects_bad_container(self):
        with self.assertRaises(TypeError):
            GPTQConfig(sample_weights=3.0).validate()  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            GPTQConfig(sample_weights="1.0 2.0").validate()  # type: ignore[arg-type]

    def test_rejects_bool_entry(self):
        # bool is a subclass of int and would silently act as 0.0/1.0.
        with self.assertRaises(ValueError):
            GPTQConfig(sample_weights=[True]).validate()

    def test_rejects_negative_entry(self):
        with self.assertRaises(ValueError):
            GPTQConfig(sample_weights=[1.0, -0.5]).validate()

    def test_rejects_non_finite_scalar_entry(self):
        with self.assertRaises(ValueError):
            GPTQConfig(sample_weights=[float("nan")]).validate()
        with self.assertRaises(ValueError):
            GPTQConfig(sample_weights=[float("inf")]).validate()

    def test_rejects_negative_top_level_tensor(self):
        # The bare 1-D tensor (per-batch scalar shorthand) must be validated
        # like the list representation — a negative weight slipped through
        # validate() before the value check was added.
        with self.assertRaises(ValueError):
            GPTQConfig(sample_weights=torch.tensor([1.0, -0.5])).validate()

    def test_rejects_non_finite_top_level_tensor(self):
        with self.assertRaises(ValueError):
            GPTQConfig(sample_weights=torch.tensor([1.0, float("nan")])).validate()
        with self.assertRaises(ValueError):
            GPTQConfig(sample_weights=torch.tensor([1.0, float("inf")])).validate()

    def test_rejects_non_numeric_entry(self):
        with self.assertRaises(ValueError):
            GPTQConfig(sample_weights=[1.0, "0.5"]).validate()  # type: ignore[list-item]

    def test_rejects_2d_tensor_entry(self):
        with self.assertRaises(ValueError):
            GPTQConfig(sample_weights=[torch.ones(2, 3)]).validate()

    def test_rejects_non_floating_tensor_entry(self):
        # Integer weights would silently truncate sqrt/rounding semantics.
        with self.assertRaises(ValueError):
            GPTQConfig(sample_weights=[torch.tensor([1, 2])]).validate()
        with self.assertRaises(ValueError):
            GPTQConfig(sample_weights=torch.tensor([True, False])).validate()

    def test_rejects_2d_top_level_tensor(self):
        with self.assertRaises(ValueError):
            GPTQConfig(sample_weights=torch.ones(2, 3)).validate()

    def test_field_is_dataclass_field_and_breaks_equality(self):
        names = {f.name for f in dataclasses.fields(GPTQConfig)}
        self.assertIn("sample_weights", names)
        # Any manifest built from the full field set (dataclass equality or
        # kwargs filtering) changes when the knob changes, so cached GPTQ
        # artifacts derived from the config are invalidated.
        self.assertNotEqual(GPTQConfig(), GPTQConfig(sample_weights=[2.0]))

    def test_yaml_payload_maps_sample_weights_onto_config(self):
        # The GPTQ recipe stage builds the config with
        # config_cls(**filter_dataclass_kwargs(config_cls, payload)), so the
        # YAML keys map straight onto the dataclass fields (no new plumbing).
        payload = {
            "sample_weights": [2.0, 0.5],
            "not_a_field": 1,
        }
        filtered = filter_dataclass_kwargs(GPTQConfig, payload)
        self.assertEqual(filtered, {"sample_weights": [2.0, 0.5]})


# --- Sibling config guard tests ---


class TestSiblingConfigGuards(unittest.TestCase):
    def test_universal_rejects_sample_weights(self):
        # The universal executor calls gptq.add_batch(inp, out) with no
        # weight parameter (GPTQProtocol has none), so a non-default value
        # would be silently ignored: it must reject it.
        UniversalGPTQConfig().validate()
        with self.assertRaises(ValueError):
            UniversalGPTQConfig(sample_weights=[1.0, 0.5]).validate()

    def test_family_configs_reject_sample_weights(self):
        # Gemma4/Qwen3-VL run vendored GPTQ cores that do not consume the
        # knob; an explicitly set option must fail loudly instead of being
        # silently ignored.
        Gemma4GPTQConfig().validate()
        with self.assertRaises(ValueError):
            Gemma4GPTQConfig(sample_weights=[1.0, 0.5]).validate()
        Qwen3VLGPTQConfig().validate()
        with self.assertRaises(ValueError):
            Qwen3VLGPTQConfig(sample_weights=[1.0, 0.5]).validate()


# --- Core numerical tests ---


class TestWeightedHessianCore(unittest.TestCase):
    def test_none_and_all_ones_are_bit_identical_to_default(self):
        # Regression pin for the "defaults unchanged" rule: weight=None and
        # scalar 1.0 must leave the unweighted accumulation untouched.
        torch.manual_seed(7)
        xs = [torch.randn(2, 3, 4) for _ in range(3)]
        g_default = _linear_gptq()
        g_none = _linear_gptq()
        g_one = _linear_gptq()
        for x in xs:
            g_default.add_batch(x, None)
            g_none.add_batch(x, None, weight=None)
            g_one.add_batch(x, None, weight=1.0)
        self.assertTrue(torch.equal(_bits(g_default.H), _bits(g_none.H)))
        self.assertTrue(torch.equal(_bits(g_default.H), _bits(g_one.H)))
        self.assertEqual(g_default.nsamples, g_none.nsamples)
        self.assertEqual(g_default.nsamples, g_one.nsamples)

    def test_hand_computed_two_batches(self):
        # H == 2·x1x1ᵀ + 0.5·x2x2ᵀ. The sqrt-multiply is applied in the
        # accumulation dtype (fp32), the outer products accumulate in fp64
        # (inp.double()), and H is stored back in fp32; the tolerance below
        # comfortably covers that fp32-level rounding for O(1) inputs.
        torch.manual_seed(1)
        g = _linear_gptq()
        x1 = torch.randn(2, 4)
        x2 = torch.randn(3, 4)
        g.add_batch(x1, None, weight=2.0)
        g.add_batch(x2, None, weight=0.5)
        expected = 2.0 * (x1.double().t() @ x1.double()) + 0.5 * (
            x2.double().t() @ x2.double()
        )
        H = g.H
        assert H is not None
        self.assertTrue(torch.allclose(H, expected.to(H.dtype), rtol=1e-5, atol=1e-5))
        self.assertEqual(g.nsamples, 2)

    def test_per_row_tensor_entry_equals_per_row_scalars(self):
        # A 1-D tensor weight of length inp.shape[0] gives every token of
        # row r the weight w[r]. It must equal replaying each row as its own
        # scalar-weighted batch. The two paths differ only in matmul
        # batching/addition order, so compare with a tight allclose instead
        # of bit identity.
        torch.manual_seed(3)
        g_tensor = _linear_gptq()
        g_scalar = _linear_gptq()
        x = torch.randn(3, 5, 4)
        w = torch.tensor([2.0, 0.5, 1.5])
        g_tensor.add_batch(x, None, weight=w)
        for r in range(3):
            g_scalar.add_batch(x[r : r + 1], None, weight=w[r].item())
        H_tensor = g_tensor.H
        H_scalar = g_scalar.H
        assert H_tensor is not None and H_scalar is not None
        self.assertTrue(torch.allclose(H_tensor, H_scalar, rtol=1e-6, atol=1e-6))
        self.assertEqual(g_tensor.nsamples, 3)
        self.assertEqual(g_tensor.nsamples, g_scalar.nsamples)

    def test_per_row_tensor_on_2d_input(self):
        # For a 2-D collector input the leading dim is the row dim, so the
        # per-row weight applies per token row (draft semantics: the
        # sqrt-multiply happens before the reshape/transpose).
        torch.manual_seed(4)
        g = _linear_gptq()
        x = torch.randn(4, 4)
        w = torch.tensor([1.0, 2.0, 3.0, 4.0])
        g.add_batch(x, None, weight=w)
        weighted = x.double() * w.double().sqrt().unsqueeze(1)
        expected = weighted.t() @ weighted
        H = g.H
        assert H is not None
        self.assertTrue(torch.allclose(H, expected.to(H.dtype), rtol=1e-5, atol=1e-5))

    def test_fp16_scalar_weight_does_not_overflow(self):
        # Regression: the sqrt-multiply must run in the accumulation dtype,
        # not fp16 — 10000.0 * sqrt(100.0) = 100000 > fp16 max (65504)
        # overflowed to inf before the fp64 conversion in add_batch, even
        # though the Hessian contribution is representable.
        torch.manual_seed(8)
        g = GPTQ(torch.nn.Linear(1, 2, bias=False))
        x = torch.full((1, 1), 10000.0, dtype=torch.float16)
        g.add_batch(x, None, weight=100.0)
        H = g.H
        assert H is not None
        self.assertTrue(torch.isfinite(H).all())
        expected = 100.0 * (x.double().t() @ x.double())
        self.assertTrue(torch.allclose(H, expected.to(H.dtype), rtol=1e-6))

    def test_fp16_per_row_weight_does_not_overflow(self):
        # Same overflow class for a per-row tensor weight: row 0 carries
        # 10000.0 * sqrt(100.0) = 100000, which must not saturate in fp16.
        torch.manual_seed(9)
        g = GPTQ(torch.nn.Linear(2, 2, bias=False))
        x = torch.tensor([[10000.0, 1.0], [5000.0, 1.0]], dtype=torch.float16)
        w = torch.tensor([100.0, 4.0])
        g.add_batch(x, None, weight=w)
        H = g.H
        assert H is not None
        self.assertTrue(torch.isfinite(H).all())
        weighted = x.double() * w.double().sqrt().unsqueeze(1)
        expected = weighted.t() @ weighted
        self.assertTrue(torch.allclose(H, expected.to(H.dtype), rtol=1e-6))

    def test_zero_weight_excludes_batch(self):
        torch.manual_seed(5)
        g_weighted = _linear_gptq()
        g_reference = _linear_gptq()
        x1 = torch.randn(2, 3, 4)
        x2 = torch.randn(1, 3, 4)
        g_weighted.add_batch(x1, None)
        g_weighted.add_batch(x2, None, weight=0.0)
        g_reference.add_batch(x1, None)
        self.assertTrue(torch.equal(_bits(g_weighted.H), _bits(g_reference.H)))
        # nsamples still counts raw (unweighted) rows, including the
        # zero-weighted batch (2 + 1 rows here).
        self.assertEqual(g_weighted.nsamples, 3)

    def test_per_row_weight_length_mismatch_raises(self):
        g = _linear_gptq()
        with self.assertRaises(ValueError):
            g.add_batch(torch.randn(2, 3, 4), None, weight=torch.ones(5))

    def test_negative_weight_raises(self):
        g = _linear_gptq()
        with self.assertRaises(ValueError):
            g.add_batch(torch.randn(2, 3, 4), None, weight=-1.0)


# --- End-to-end tests ---


class TestEndToEnd(unittest.TestCase):
    def _calibrated_model(self, conf):
        torch.manual_seed(11)
        model = _TwoLinearModel().eval()
        model = prepare(model, conf)
        for _ in range(4):
            model(torch.randn(1, 16))
        return model

    @torch.inference_mode()
    def test_all_one_weights_produce_bit_identical_quantized_weights(self):
        # The "defaults unchanged" rule end-to-end: all-1.0 weights must not
        # perturb the Hessians, hence neither the qparams nor the GPTQ
        # updated weights.
        default_model = self._calibrated_model(GPTQConfig(show_progress=False))
        one_model = self._calibrated_model(
            GPTQConfig(show_progress=False, sample_weights=[1.0] * 4)
        )
        default_model = convert(default_model, inplace=True)
        one_model = convert(one_model, inplace=True)
        # model.quantizers is keyed by full module name; the module paths are
        # identical across the two runs.
        self.assertEqual(sorted(default_model.quantizers), sorted(one_model.quantizers))
        for lin_default, lin_one in zip(default_model.m, one_model.m):
            self.assertTrue(
                torch.equal(_bits(lin_default.weight), _bits(lin_one.weight))
            )
        for name, q_default in default_model.quantizers.items():
            q_one = one_model.quantizers[name]
            self.assertTrue(torch.equal(_bits(q_default.scale), _bits(q_one.scale)))
            self.assertTrue(torch.equal(_bits(q_default.zero), _bits(q_one.zero)))

    @torch.inference_mode()
    def test_weighted_mse_grid_search_smoke(self):
        # The knob must not crash the mse grid-search path; no numerical
        # expectation is asserted here.
        model = self._calibrated_model(
            GPTQConfig(
                show_progress=False,
                weight_bits=4,
                mse="mse",
                sample_weights=[2.0, 0.5, 1.0, 0.25],
            )
        )
        model = convert(model, inplace=True)
        self.assertEqual(len(model.quantizers), 2)

    @torch.inference_mode()
    def test_weights_reach_add_batch_per_batch_index(self):
        conf = GPTQConfig(show_progress=False, sample_weights=[1.0, 2.0, 0.5, 4.0])
        model = self._calibrated_model(conf)

        captured = []
        original_add_batch = GPTQ.add_batch

        def spy(self_gptq, inp, out=None, **kwargs):
            captured.append(kwargs.get("weight"))
            return original_add_batch(self_gptq, inp, out, **kwargs)

        with mock.patch.object(GPTQ, "add_batch", spy):
            convert(model, inplace=True)

        # Both linear modules are hooks on the same replay forward, so every
        # batch weight appears once per module: the pairs [w_b, w_b] follow
        # the calibration batch order.
        self.assertEqual(captured, [w for w in [1.0, 2.0, 0.5, 4.0] for _ in range(2)])

    @torch.inference_mode()
    def test_tensor_entries_reach_add_batch(self):
        # A 1-D tensor entry inside the list must survive
        # _resolve_sample_weights (list(weights) keeps the tensor) and reach
        # add_batch as a tensor through the hook path; scalars stay scalars.
        conf = GPTQConfig(
            show_progress=False,
            sample_weights=[torch.ones(1), 2.0, torch.ones(1), 1.0],
        )
        model = self._calibrated_model(conf)

        captured = []
        original_add_batch = GPTQ.add_batch

        def spy(self_gptq, inp, out=None, **kwargs):
            captured.append(kwargs.get("weight"))
            return original_add_batch(self_gptq, inp, out, **kwargs)

        with mock.patch.object(GPTQ, "add_batch", spy):
            convert(model, inplace=True)

        expected = [torch.ones(1), 2.0, torch.ones(1), 1.0]
        # Both linear modules are hooks on the same replay forward, so every
        # batch weight appears once per module, in calibration batch order.
        self.assertEqual(len(captured), 8)
        for batch_idx, w in enumerate(expected):
            for k in (2 * batch_idx, 2 * batch_idx + 1):
                captured_w = captured[k]
                if isinstance(w, torch.Tensor):
                    assert isinstance(captured_w, torch.Tensor)
                    self.assertTrue(torch.equal(captured_w, w))
                else:
                    self.assertEqual(captured_w, w)

    def test_per_row_mismatch_error_names_entry_and_module(self):
        # A bad per-row tensor entry deep inside the replay must be reported
        # with its sample_weights index and the offending module name.
        conf = GPTQConfig(
            show_progress=False,
            sample_weights=[1.0, 2.0, torch.ones(7), 1.0],
        )
        model = self._calibrated_model(conf)
        with self.assertRaisesRegex(
            ValueError,
            r"sample_weights\[2\] for module '[^']*m\.0'.*first dimension \(1\)",
        ):
            convert(model, inplace=True)

    def test_convert_runs_with_grad_disabled(self):
        # Regression pin: convert() must keep its @torch.no_grad() (the
        # layer-major replay must never build autograd graphs against
        # requires_grad weights — the decorator was once lost while a helper
        # was inserted above it). This test deliberately does NOT apply
        # inference_mode, so the grad flag recorded inside the add_batch spy
        # reflects convert()'s own grad state.
        conf = GPTQConfig(show_progress=False)
        model = self._calibrated_model(conf)

        grad_flags = []
        original_add_batch = GPTQ.add_batch

        def spy(self_gptq, inp, out=None, **kwargs):
            grad_flags.append(torch.is_grad_enabled())
            return original_add_batch(self_gptq, inp, out, **kwargs)

        with mock.patch.object(GPTQ, "add_batch", spy):
            convert(model, inplace=True)

        self.assertTrue(grad_flags)
        self.assertFalse(any(grad_flags))

    @torch.inference_mode()
    def test_length_mismatch_names_both_counts(self):
        # One weight for four captured batches: the error must name both
        # numbers so the user can fix the calibration payload.
        model = self._calibrated_model(
            GPTQConfig(show_progress=False, sample_weights=[1.0])
        )
        with self.assertRaisesRegex(
            ValueError,
            r"sample_weights has 1 .* 4 calibration batches",
        ):
            convert(model, inplace=True)


if __name__ == "__main__":
    unittest.main()
