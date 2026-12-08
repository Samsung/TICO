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

"""Tests for the T8(a) GPTQ stabilizers.

Covers the two opt-in ``GPTQConfig`` knobs:

* ``mse_tolerance``: relative tolerance for the MSE grid-search winner
  (a candidate replaces the incumbent only if
  ``err < best * (1 - mse_tolerance)``).
* ``actorder_precision``: relative bucketing precision for the Hessian
  diagonal before the activation-order sort (stable descending argsort).

Both default to the exact previous behavior (``0.0`` / ``None``).
"""

import dataclasses
import unittest
from unittest import mock

import torch

from tico.quantization import convert, prepare
from tico.quantization.algorithm.gptq import quant as quant_module
from tico.quantization.algorithm.gptq.gptq import _bucket_actorder_diag, GPTQ
from tico.quantization.algorithm.gptq.quant import quantize, Quantizer
from tico.quantization.config.gemma4_gptq import Gemma4GPTQConfig
from tico.quantization.config.gptq import GPTQConfig, UniversalGPTQConfig
from tico.quantization.config.qwen3_vl_gptq import Qwen3VLGPTQConfig
from tico.quantization.recipes.utils import filter_dataclass_kwargs


def _strict_reference_find_params(q: Quantizer, W: torch.Tensor) -> None:
    """Reference MSE grid search with the ORIGINAL strict `err < best` rule.

    Replicates ``Quantizer.find_params`` + ``_optimize_mse`` step by step so
    that the default (``mse_tolerance=0.0``) results can be compared against
    it bit-for-bit.
    """
    q.maxq = q.maxq.to(W.device)
    shape = W.shape
    x = W.flatten(1)  # perchannel + weight path

    q.scale, q.zero, xmin, xmax = q._compute_scale_zero_bounds(x)

    dev = x.device
    best = torch.full([x.shape[0]], float("inf"), device=dev)
    for i in range(int(q.maxshrink * q.grid)):
        p = 1 - i / q.grid
        scale1, zero1 = q._compute_shrink_params(p, xmin, xmax)
        q_err = quantize(x, scale1.unsqueeze(1), zero1.unsqueeze(1), q.maxq)
        q_err -= x
        q_err.abs_()
        q_err.pow_(q.norm)
        err = torch.sum(q_err, 1)
        tmp = err < best
        if torch.any(tmp):
            best[tmp] = err[tmp]
            q.scale[tmp] = scale1[tmp]
            q.zero[tmp] = zero1[tmp]

    q._expand_for_per_tensor(shape, weight=True)
    q._reshape_scale_zero(shape, weight=True)


def _bits(t: torch.Tensor) -> torch.Tensor:
    """Return the raw float32 bit pattern of a tensor (bit-identity check)."""
    return t.detach().cpu().contiguous().view(torch.int32)


class _TwoLinearModel(torch.nn.Module):
    """Minimal model accepted by the classic GPTQ quantizer (no model.layers)."""

    def __init__(self):
        super().__init__()
        self.m = torch.nn.ModuleList([torch.nn.Linear(16, 16) for _ in range(2)])

    def forward(self, x):
        for layer in self.m:
            x = layer(x)
        return x


class TestGPTQStabilizerConfig(unittest.TestCase):
    def test_defaults_are_opt_out(self):
        conf = GPTQConfig()
        conf.validate()
        self.assertEqual(conf.mse_tolerance, 0.0)
        self.assertIsNone(conf.actorder_precision)

    def test_subclass_inherits_knobs(self):
        conf = UniversalGPTQConfig(mse_tolerance=1e-5, actorder_precision=1e-3)
        self.assertEqual(conf.mse_tolerance, 1e-5)
        self.assertEqual(conf.actorder_precision, 1e-3)

    def test_universal_config_rejects_knobs(self):
        # The universal executor drops both knobs (GPTQProtocol has no
        # parameters for them, even when its default factory builds the
        # classic GPTQ class), so UniversalGPTQConfig must reject non-default
        # values instead of silently ignoring them.
        UniversalGPTQConfig().validate()
        with self.assertRaises(ValueError):
            UniversalGPTQConfig(mse_tolerance=1e-5).validate()
        with self.assertRaises(ValueError):
            UniversalGPTQConfig(actorder_precision=1e-3).validate()

    def test_model_family_configs_reject_knobs(self):
        # Gemma4/Qwen3-VL inherit the knobs from GPTQConfig but their
        # stage-walking quantizers run a vendored GPTQ implementation that
        # never forwards them, so both configs must reject non-default values
        # instead of silently ignoring them.
        for config_cls in (Gemma4GPTQConfig, Qwen3VLGPTQConfig):
            config_cls().validate()
            with self.assertRaises(ValueError):
                config_cls(mse_tolerance=1e-5).validate()
            with self.assertRaises(ValueError):
                config_cls(actorder_precision=1e-3).validate()

    def test_mse_tolerance_range(self):
        GPTQConfig(mse_tolerance=0.0).validate()
        GPTQConfig(mse_tolerance=1e-5).validate()
        GPTQConfig(mse_tolerance=0.99).validate()
        with self.assertRaises(ValueError):
            GPTQConfig(mse_tolerance=-0.01).validate()
        with self.assertRaises(ValueError):
            GPTQConfig(mse_tolerance=1.0).validate()

    def test_actorder_precision_must_be_positive(self):
        GPTQConfig(actorder_precision=None).validate()
        GPTQConfig(actorder_precision=1e-6).validate()
        with self.assertRaises(ValueError):
            GPTQConfig(actorder_precision=0.0).validate()
        with self.assertRaises(ValueError):
            GPTQConfig(actorder_precision=-1e-3).validate()

    def test_actorder_precision_must_be_finite(self):
        # NaN and +inf satisfy neither `<= 0.0`; +inf additionally produces
        # all-NaN bucket sort keys from a finite Hessian diagonal
        # (max(diag) * inf = inf, then round(d / inf) * inf = 0 * inf = NaN),
        # so validation must reject non-finite values explicitly.
        with self.assertRaises(ValueError):
            GPTQConfig(actorder_precision=float("nan")).validate()
        with self.assertRaises(ValueError):
            GPTQConfig(actorder_precision=float("inf")).validate()
        with self.assertRaises(ValueError):
            GPTQConfig(actorder_precision=float("-inf")).validate()

    def test_actorder_precision_inert_without_actorder(self):
        # Documented as inert (not rejected) when actorder is disabled, in
        # line with the per-field validation style of GPTQConfig.validate().
        GPTQConfig(actorder=False, actorder_precision=1e-3).validate()


class TestMseTolerance(unittest.TestCase):
    def setUp(self):
        rng_state = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng_state)

    def test_default_mse_tolerance_is_bit_identical_to_strict_less(self):
        torch.manual_seed(1234)
        W = torch.randn(8, 12)

        reference = Quantizer()
        reference.configure(bits=8, perchannel=True, sym=False, mse="mse")
        _strict_reference_find_params(reference, W)

        for kwargs in ({}, {"mse_tolerance": 0.0}):
            q = Quantizer()
            q.configure(bits=8, perchannel=True, sym=False, mse="mse", **kwargs)
            q.find_params(W, weight=True)
            self.assertTrue(
                torch.equal(_bits(q.scale), _bits(reference.scale)),
                "default grid-search scale differs from the strict `<` rule",
            )
            self.assertTrue(
                torch.equal(_bits(q.zero), _bits(reference.zero)),
                "default grid-search zero differs from the strict `<` rule",
            )

    def test_update_best_params_tolerance(self):
        # Candidate 0.97 vs incumbent 1.0: within a 5% tolerance band -> no
        # update; candidate 0.90 beats the band -> update.
        q = Quantizer()
        q.configure(bits=8, mse="mse", mse_tolerance=0.05)
        best = torch.tensor([1.0])
        q._update_best_params(
            best, torch.tensor([0.97]), torch.tensor([2.0]), torch.tensor([3.0])
        )
        self.assertEqual(best.item(), 1.0)
        self.assertEqual(q.scale.item(), 0.0)  # incumbent params kept

        q._update_best_params(
            best, torch.tensor([0.90]), torch.tensor([2.0]), torch.tensor([3.0])
        )
        self.assertAlmostEqual(best.item(), 0.90, places=6)
        self.assertEqual(q.scale.item(), 2.0)
        self.assertEqual(q.zero.item(), 3.0)

        # With tolerance 0.0 even a hair of improvement updates the winner.
        q0 = Quantizer()
        q0.configure(bits=8, mse="mse")
        best0 = torch.tensor([1.0])
        q0._update_best_params(
            best0, torch.tensor([0.999999]), torch.tensor([2.0]), torch.tensor([3.0])
        )
        self.assertAlmostEqual(best0.item(), 0.999999, places=6)
        self.assertEqual(q0.scale.item(), 2.0)

    def _run_grid_search(self, mse_tolerance, errors):
        q = Quantizer()
        q.configure(
            bits=4,
            perchannel=True,
            sym=False,
            mse="mse",
            grid=10,
            maxshrink=0.8,
            mse_tolerance=mse_tolerance,
        )
        x = torch.tensor([[-0.7, 0.3, 0.5]])
        xmin = torch.tensor([-0.7])
        xmax = torch.tensor([0.5])

        calls = {"i": 0}

        def compute_error_fn(_x, scale1, zero1):
            i = calls["i"]
            calls["i"] += 1
            err_val = errors[i] if i < len(errors) else 5.0
            return torch.full([1], err_val, dtype=torch.float32)

        q.scale = torch.zeros(1)
        q.zero = torch.zeros(1)
        q._grid_search(x, xmin, xmax, compute_error_fn)
        self.assertEqual(calls["i"], int(q.maxshrink * q.grid))
        return q.scale.item(), q.zero.item()

    def test_grid_search_winner_respects_tolerance(self):
        # Errors: i=0 -> 1.0, i=1 -> 0.6, i>=2 -> 0.95.
        errors = [1.0, 0.6, 0.95]

        def winner_scale_zero(winner_idx):
            q = Quantizer()
            q.configure(bits=4, perchannel=True, sym=False, mse="mse", grid=10)
            xmin = torch.tensor([-0.7])
            xmax = torch.tensor([0.5])
            p = 1 - winner_idx / 10
            scale1, zero1 = q._compute_shrink_params(p, xmin, xmax)
            return scale1.item(), zero1.item()

        # Tolerance 0.5: 0.6 is not < 1.0 * (1 - 0.5) -> incumbent (i=0) wins.
        scale, zero = self._run_grid_search(0.5, errors)
        expected = winner_scale_zero(0)
        self.assertAlmostEqual(scale, expected[0], places=6)
        self.assertAlmostEqual(zero, expected[1], places=6)

        # Tolerance 0.0: 0.6 < 1.0 -> the better candidate (i=1) wins.
        scale, zero = self._run_grid_search(0.0, errors)
        expected = winner_scale_zero(1)
        self.assertAlmostEqual(scale, expected[0], places=6)
        self.assertAlmostEqual(zero, expected[1], places=6)

        # A gap larger than the tolerance still updates the winner.
        scale, zero = self._run_grid_search(0.5, [1.0, 0.4])
        expected = winner_scale_zero(1)
        self.assertAlmostEqual(scale, expected[0], places=6)
        self.assertAlmostEqual(zero, expected[1], places=6)

    def _run_gptq_adjusted_search(self, mse_tolerance, errors):
        """Drive `_optimize_gptq_adjusted` (mse_for_gptq path) with scripted errors.

        `iterate_GPTQ_batched` is patched so the per-grid-point error equals
        ``errors[i]`` (falling back to 5.0), which pins the winner to a known
        grid index. The path shares `_update_best_params` with the plain MSE
        search, so the tolerance must apply identically. `chunk_size=64` is
        passed explicitly because the default (`None`) runs the original
        sequential path, which never calls the batched kernel.
        """
        q = Quantizer()
        q.configure(
            bits=4,
            perchannel=True,
            sym=False,
            mse="mse_for_gptq",
            grid=10,
            maxshrink=0.8,
            mse_tolerance=mse_tolerance,
            chunk_size=64,
        )
        x = torch.tensor([[-0.7, 0.3, 0.5]])
        xmin = torch.tensor([-0.7])
        xmax = torch.tensor([0.5])
        Hinv = torch.eye(3)

        calls = {"grid_points": 0}

        def fake_iterate_batched(
            scale_all,
            zero_all,
            maxq,
            x_,
            Hinv_,
            max_num_of_iters=15,
        ):
            n_grid = scale_all.shape[0]
            base = calls["grid_points"]
            calls["grid_points"] += n_grid
            # The batched entry point is called once per caller-side chunk
            # in ascending grid order, so index the scripted errors by the
            # global grid position, not the position within the chunk.
            err_vals = [
                errors[base + j] if base + j < len(errors) else 5.0
                for j in range(n_grid)
            ]
            # (qv - 0)^2 summed over the columns must equal err_vals[j],
            # with Hinv = eye so the mse_for_gptq error is plain sum(q^2).
            qv = torch.tensor(err_vals).view(-1, 1, 1) ** 0.5 / x_.shape[1] ** 0.5
            q_all = qv.expand(n_grid, x_.shape[0], x_.shape[1]).contiguous()
            pre_q_all = torch.zeros_like(q_all)
            return q_all, pre_q_all

        q.scale = torch.zeros(1)
        q.zero = torch.zeros(1)
        with mock.patch.object(
            quant_module, "iterate_GPTQ_batched", fake_iterate_batched
        ):
            q._optimize_gptq_adjusted(x, Hinv, None, xmin, xmax)
        self.assertEqual(calls["grid_points"], int(q.maxshrink * q.grid))
        return q.scale.item(), q.zero.item()

    def test_gptq_adjusted_search_respects_tolerance(self):
        # Errors: i=0 -> 1.0, i=1 -> 0.6, i>=2 -> 0.95 (same script as the
        # plain-MSE test above).
        errors = [1.0, 0.6, 0.95]

        def winner_scale_zero(winner_idx):
            q = Quantizer()
            q.configure(bits=4, perchannel=True, sym=False, mse="mse", grid=10)
            p = 1 - winner_idx / 10
            scale1, zero1 = q._compute_shrink_params(
                p, torch.tensor([-0.7]), torch.tensor([0.5])
            )
            return scale1.item(), zero1.item()

        # Tolerance 0.5: 0.6 is not < 1.0 * (1 - 0.5) -> incumbent (i=0) wins.
        scale, zero = self._run_gptq_adjusted_search(0.5, errors)
        expected = winner_scale_zero(0)
        self.assertAlmostEqual(scale, expected[0], places=6)
        self.assertAlmostEqual(zero, expected[1], places=6)

        # Tolerance 0.0: the better candidate (i=1) wins.
        scale, zero = self._run_gptq_adjusted_search(0.0, errors)
        expected = winner_scale_zero(1)
        self.assertAlmostEqual(scale, expected[0], places=6)
        self.assertAlmostEqual(zero, expected[1], places=6)


class TestActorderPrecision(unittest.TestCase):
    def setUp(self):
        rng_state = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng_state)

    def _run_fasterquant_and_spy_argsort(self, diag_values, **fasterquant_kwargs):
        """Run fasterquant(actorder=True) and record all torch.argsort calls.

        Returns (perm, recorded_argsort_calls).
        """
        torch.manual_seed(42)
        linear = torch.nn.Linear(4, 2, bias=False)

        gptq = GPTQ(linear)
        gptq.H = torch.diag(torch.tensor(diag_values, dtype=torch.float32))
        gptq.nsamples = 8
        gptq.quantizer.configure(bits=8, perchannel=True, sym=False)

        recorded = []
        real_argsort = torch.argsort

        def spy(*args, **kwargs):
            out = real_argsort(*args, **kwargs)
            recorded.append((args, dict(kwargs), out))
            return out

        with mock.patch.object(torch, "argsort", spy):
            gptq.fasterquant(actorder=True, **fasterquant_kwargs)

        perm_calls = [c for c in recorded if c[1].get("descending") is True]
        self.assertEqual(len(perm_calls), 1, "expected exactly one perm argsort")
        perm = perm_calls[0][2]
        return perm, recorded

    def _fixture_diags(self):
        # Columns 1 and 2 are a near-tie (relative gap ~4e-4): below the
        # actorder_precision=1e-3 bucket but above float noise. The two
        # variants swap which column holds the slightly larger value.
        return (
            [1.5, 1.0002, 0.9998, 0.5],
            [1.5, 0.9998, 1.0002, 0.5],
        )

    def test_default_actorder_precision_keeps_previous_sort(self):
        diags, _ = self._fixture_diags()
        perm, recorded = self._run_fasterquant_and_spy_argsort(diags)

        # The old code path: single positional tensor (raw diag(H)) and
        # `descending=True` only - no bucketing and no `stable` kwarg.
        perm_calls = [c for c in recorded if c[1].get("descending") is True]
        args, kwargs, _ = perm_calls[0]
        self.assertEqual(len(args), 1)
        self.assertEqual(kwargs, {"descending": True})
        self.assertTrue(torch.equal(args[0], torch.tensor(diags, dtype=torch.float32)))
        self.assertEqual(perm.tolist(), [0, 1, 2, 3])

    def test_bucketed_sort_is_deterministic_under_tie_perturbation(self):
        diag_a, diag_b = self._fixture_diags()

        perm_a, _ = self._run_fasterquant_and_spy_argsort(
            diag_a, actorder_precision=1e-3
        )
        perm_b, _ = self._run_fasterquant_and_spy_argsort(
            diag_b, actorder_precision=1e-3
        )

        # Perturbing the tie below the bucket precision must not change the
        # permutation...
        self.assertEqual(perm_a.tolist(), perm_b.tolist())
        # ...and it is a valid permutation that keeps the tie in index order.
        self.assertEqual(sorted(perm_a.tolist()), [0, 1, 2, 3])
        self.assertEqual(perm_a.tolist(), [0, 1, 2, 3])

        # The fixture really flips the ordering under the unperturbed sort,
        # proving the determinism above is due to the bucketing.
        plain_a, _ = self._run_fasterquant_and_spy_argsort(diag_a)
        plain_b, _ = self._run_fasterquant_and_spy_argsort(diag_b)
        self.assertNotEqual(plain_a.tolist(), plain_b.tolist())

    def test_bucketed_sort_uses_bucketed_values_and_stable_flag(self):
        diags, _ = self._fixture_diags()
        _, recorded = self._run_fasterquant_and_spy_argsort(
            diags, actorder_precision=1e-3
        )
        perm_calls = [c for c in recorded if c[1].get("descending") is True]
        args, kwargs, _ = perm_calls[0]
        self.assertEqual(kwargs, {"descending": True, "stable": True})

        diag = torch.tensor(diags, dtype=torch.float32)
        precision = diag.max().abs() * 1e-3
        expected = torch.round(diag / precision) * precision
        self.assertTrue(torch.equal(args[0], expected))

    def test_bucket_helper_matches_relative_formula(self):
        diag = torch.tensor([1.5, 1.0002, 0.9998, 0.5])
        precision = diag.max().abs() * 1e-3
        expected = torch.round(diag / precision) * precision
        self.assertTrue(torch.equal(_bucket_actorder_diag(diag, 1e-3), expected))

    def test_bucket_helper_degenerate_diagonal(self):
        # All-zero (or otherwise non-positive grid) diagonal: bucketing is
        # undefined, so the diagonal must be returned unchanged (no NaN) and
        # the stable sort must stay deterministic.
        zero = torch.zeros(4)
        bucketed = _bucket_actorder_diag(zero, 1e-3)
        self.assertTrue(torch.equal(bucketed, zero))
        self.assertEqual(
            torch.argsort(bucketed, descending=True, stable=True).tolist(),
            [0, 1, 2, 3],
        )

    def test_bucketing_reduces_sensitivity_without_guaranteeing_identity(
        self,
    ):
        # Documented limitation (reviewer example): bucketing is a
        # sensitivity reduction, not a cross-run identity guarantee. Values
        # near a bucket boundary can land in different buckets, and because
        # the grid scale is max(diag) * precision, a tiny perturbation of the
        # maximum alone can change the permutation of untouched columns.
        precision = 1e-3
        diag_a = torch.tensor([1.0, 0.5004999, 0.5005001])
        diag_b = torch.tensor([1.000001, 0.5004999, 0.5005001])

        perm_a = torch.argsort(
            _bucket_actorder_diag(diag_a, precision), descending=True, stable=True
        )
        perm_b = torch.argsort(
            _bucket_actorder_diag(diag_b, precision), descending=True, stable=True
        )

        # The max-perturbed grid merges the near-tie into one bucket (stable
        # sort keeps index order), while the unperturbed grid splits it.
        self.assertEqual(perm_b.tolist(), [0, 1, 2])
        self.assertEqual(perm_a.tolist(), [0, 2, 1])
        self.assertNotEqual(perm_a.tolist(), perm_b.tolist())

    def test_bucket_helper_scale_ref_ignores_synthetic_patch_values(self):
        # Dead columns are patched to diag == 1 before bucketing. With the
        # default (implicit) scale reference the synthetic 1 dominates the
        # grid and collapses live columns 4x apart into one bucket...
        patched = torch.tensor([1e-4, 4e-4, 1.0])
        default_grid = _bucket_actorder_diag(patched, 1e-3)
        self.assertEqual(default_grid[0].item(), default_grid[1].item())
        # ...while measuring the grid on the live (pre-patch) values keeps
        # them in distinct buckets and leaves the dead-column key untouched.
        live = torch.tensor([1e-4, 4e-4])
        bucketed = _bucket_actorder_diag(patched, 1e-3, scale_ref=live)
        self.assertGreater(bucketed[1].item(), bucketed[0].item())
        self.assertAlmostEqual(bucketed[2].item(), 1.0, delta=1e-5)
        # An empty reference (all columns dead) leaves the diagonal unchanged.
        self.assertTrue(
            torch.equal(
                _bucket_actorder_diag(patched, 1e-3, scale_ref=torch.tensor([])),
                patched,
            )
        )

    def test_bucketed_sort_bucket_scale_excludes_dead_column_patch(self):
        # Regression (reviewer example): live columns 1e-4 vs 4e-4 (4x apart)
        # plus dead columns patched to 1. The bucket size must be measured on
        # the live diagonal (4e-4 * 1e-3 = 4e-7), so the live columns keep
        # their relative order instead of collapsing into one grid bucket.
        diag = [1e-4, 4e-4, 0.0, 0.0]
        perm, recorded = self._run_fasterquant_and_spy_argsort(
            diag, actorder_precision=1e-3
        )
        # Dead columns (patched to 1) sort first in index order; live columns
        # follow in descending original order (4e-4 before 1e-4). Without the
        # pre-patch scale reference the live pair ties at bucket 0 and the
        # stable sort yields [2, 3, 0, 1].
        self.assertEqual(perm.tolist(), [2, 3, 1, 0])
        perm_call = [c for c in recorded if c[1].get("descending") is True][0]
        keys = perm_call[0][0]
        self.assertGreater(keys[1].item(), keys[0].item())


class TestManifestAndPlumbing(unittest.TestCase):
    def setUp(self):
        rng_state = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng_state)

    def test_knobs_are_dataclass_fields_and_break_equality(self):
        names = {f.name for f in dataclasses.fields(GPTQConfig)}
        self.assertIn("mse_tolerance", names)
        self.assertIn("actorder_precision", names)

        # Any manifest built from the full field set (dataclass equality or
        # kwargs filtering) changes when a knob changes, so cached GPTQ
        # artifacts derived from the config are invalidated.
        self.assertNotEqual(GPTQConfig(), GPTQConfig(mse_tolerance=1e-5))
        self.assertNotEqual(GPTQConfig(), GPTQConfig(actorder_precision=1e-3))

    def test_yaml_payload_maps_knobs_onto_config(self):
        # The GPTQ recipe stage builds the config with
        # config_cls(**filter_dataclass_kwargs(config_cls, payload)), so the
        # YAML keys map straight onto the dataclass fields.
        payload = {
            "mse_tolerance": 1e-5,
            "actorder_precision": 1e-3,
            "not_a_field": 1,
        }
        filtered = filter_dataclass_kwargs(GPTQConfig, payload)
        self.assertEqual(filtered, {"mse_tolerance": 1e-5, "actorder_precision": 1e-3})

    @torch.inference_mode()
    def test_knobs_flow_from_config_to_quantizer_and_gptq(self):
        torch.manual_seed(0)
        model = _TwoLinearModel().eval()
        conf = GPTQConfig(
            show_progress=False,
            weight_bits=4,
            mse="mse",
            mse_tolerance=1e-5,
            actorder_precision=1e-3,
        )

        model = prepare(model, conf)
        for _ in range(4):
            model(torch.randn(1, 16))

        captured_kwargs = []
        original_fasterquant = GPTQ.fasterquant

        def spy(self_gptq, *args, **kwargs):
            captured_kwargs.append(dict(kwargs))
            return original_fasterquant(self_gptq, *args, **kwargs)

        with mock.patch.object(GPTQ, "fasterquant", spy):
            convert(model, inplace=True)

        # Both linear modules were quantized through GPTQ.fasterquant and
        # received the actorder knob.
        self.assertEqual(len(captured_kwargs), 2)
        for kwargs in captured_kwargs:
            self.assertEqual(kwargs.get("actorder_precision"), 1e-3)

        # The attached quantizers carry the MSE tolerance knob set from the
        # config (mse grid search actually ran because mse="mse").
        quantizers = getattr(model, "quantizers")
        self.assertEqual(len(quantizers), 2)
        for quantizer in quantizers.values():
            self.assertEqual(quantizer.mse_tolerance, 1e-5)


if __name__ == "__main__":
    unittest.main()
