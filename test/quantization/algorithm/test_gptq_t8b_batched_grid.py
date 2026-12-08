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

"""Tests for the T8(b) batched GPTQ grid search (`chunk_size`).

Covers:

* ``iterate_GPTQ_batched`` numerical parity with the sequential
  ``iterate_GPTQ`` when driven with caller-side chunking (batched and 2-D
  matmul kernels are not bit-identical, so parity is checked with float32
  tolerances).
* Winner parity of the batched ``Quantizer._optimize_gptq_adjusted`` grid
  search against the original sequential grid search for both
  ``mse_for_gptq`` and ``smse_for_gptq``, including with ``mse_tolerance``
  set and an exact tie in the grid (zero channel: every grid point has
  zero error, so the first grid point must win in both paths), plus an
  exact-parity case at 4 bits on stable inputs.

  Winner parity holds for these fixed seeds on this build; it is NOT a
  cross-environment guarantee: batched and 2-D matmul kernels differ in
  floating-point rounding, so near-tied candidates can flip (see the
  ``chunk_size``/``mse_tolerance`` docs).
* On rounding-boundary inputs (weights built from an actual grid candidate's
  quantization midpoints), the selected grid point may legitimately flip
  between the kernels; there the test asserts the weaker documented
  guarantee instead: both paths must select a candidate whose error matches
  the other path's winner (and the sequential best) within float32
  tolerance — no materially worse candidate may win.
* The ``chunk_size=None`` default (opt-in batching): it must run the
  original sequential per-grid-point ``iterate_GPTQ`` grid search — never
  the batched kernel — reproducing the pre-batching numerics and memory
  profile, and the opt-in batched search must not land on a materially
  worse candidate than the sequential default.
* ``chunk_size`` config validation and the guards rejecting the knob in
  the configs whose quantizer path drops it.
"""

import unittest
from typing import Any
from unittest import mock

import torch

from tico.quantization.algorithm.fpi_gptq.util import iterate_GPTQ, iterate_GPTQ_batched
from tico.quantization.algorithm.gptq import quant as quant_module
from tico.quantization.algorithm.gptq.quant import Quantizer
from tico.quantization.config.fpi_gptq import FPIGPTQConfig
from tico.quantization.config.gemma4_gptq import Gemma4GPTQConfig
from tico.quantization.config.gptq import GPTQConfig, UniversalGPTQConfig
from tico.quantization.config.qwen3_vl_gptq import Qwen3VLGPTQConfig


def _make_spd_inverse(cols: int) -> torch.Tensor:
    """Well-conditioned SPD matrix inverted into an `Hinv`-like tensor."""
    A = torch.randn(cols, cols)
    H = A @ A.t() + cols * torch.eye(cols)
    return torch.linalg.inv(H)


def _sequential_grid_search(q, x, Hinv, sensitivity, xmin, xmax, errs_out=None):
    """Replicate the pre-T8b sequential `_optimize_gptq_adjusted`.

    Walks the grid one point at a time with the untouched sequential
    `iterate_GPTQ`, using the very same `_update_best_params` reduction,
    so the resulting `q.scale` / `q.zero` are what the original
    implementation would have produced (modulo the matmul kernels).
    """
    num_of_iters = 15
    dev = x.device
    best = torch.full([x.shape[0]], float("inf"), device=dev)
    for i in range(int(q.maxshrink * q.grid)):
        p = 1 - i / q.grid
        scale1, zero1 = q._compute_shrink_params(p, xmin, xmax)
        q1, pre_q = iterate_GPTQ(
            scale1.unsqueeze(1),
            zero1.unsqueeze(1),
            q.maxq,
            x,
            Hinv,
            max_num_of_iters=num_of_iters,
        )
        if sensitivity is not None:
            err = ((q1 - x) ** 2) * sensitivity.to(q1.device)
        else:
            err = ((q1 - pre_q) / torch.diag(Hinv)) ** 2
        err = torch.sum(err, 1)
        if errs_out is not None:
            errs_out.append(err.detach().clone())
        best = q._update_best_params(best, err, scale1, zero1)


def _make_quantizer(
    mse,
    mse_tolerance=0.0,
    chunk_size=None,
    sensitivity=None,
    grid=100,
    maxshrink=0.8,
    bits=8,
):
    q = Quantizer()
    q.configure(
        bits=bits,
        perchannel=True,
        sym=False,
        mse=mse,
        grid=grid,
        maxshrink=maxshrink,
        sensitivity=sensitivity,
        mse_tolerance=mse_tolerance,
        chunk_size=chunk_size,
    )
    return q


def _selected_error(q, x, Hinv):
    """Error of ``q``'s selected candidate via the 2-D kernel.

    Same formula as the ``mse_for_gptq`` branch of
    ``_optimize_gptq_adjusted`` (which fixes ``max_num_of_iters=15``).
    """
    qv, pre_qv = iterate_GPTQ(
        q.scale.unsqueeze(1),
        q.zero.unsqueeze(1),
        q.maxq,
        x,
        Hinv,
        max_num_of_iters=15,
    )
    return torch.sum(((qv - pre_qv) / torch.diag(Hinv)) ** 2, 1)


class TestIterateGPTQBatchedParity(unittest.TestCase):
    def setUp(self):
        rng_state = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng_state)

    def test_parity_with_sequential_across_chunk_sizes(self):
        torch.manual_seed(7)
        rows, cols, n_grid, iters = 5, 12, 7, 15
        W = torch.randn(rows, cols)
        Hinv = _make_spd_inverse(cols)
        maxq = 255
        scale_all = torch.rand(n_grid, rows, 1) * 0.1 + 0.02
        zero_all = torch.randint(0, maxq + 1, (n_grid, rows, 1)).float()

        seq_Q_parts = []
        seq_W_parts = []
        for i in range(n_grid):
            q_i, w_i = iterate_GPTQ(
                scale_all[i], zero_all[i], maxq, W, Hinv, max_num_of_iters=iters
            )
            seq_Q_parts.append(q_i)
            seq_W_parts.append(w_i)
        seq_Q = torch.stack(seq_Q_parts)
        seq_W = torch.stack(seq_W_parts)

        # Chunking is the caller's job (mirrors _optimize_gptq_adjusted): slice
        # the grid and call the single-batch kernel once per chunk.  Sizes:
        # single, small, exact grid size, and one leaving a trailing partial
        # chunk.
        for chunk_size in (1, 2, n_grid, n_grid + 3):
            with self.subTest(chunk_size=chunk_size):
                Q_parts, W_parts = [], []
                for start in range(0, n_grid, chunk_size):
                    end = min(start + chunk_size, n_grid)
                    Qc, Wc = iterate_GPTQ_batched(
                        scale_all[start:end],
                        zero_all[start:end],
                        maxq,
                        W,
                        Hinv,
                        max_num_of_iters=iters,
                    )
                    Q_parts.append(Qc)
                    W_parts.append(Wc)
                Q = torch.cat(Q_parts, dim=0)
                Wc = torch.cat(W_parts, dim=0)
                self.assertEqual(Q.shape, (n_grid, rows, cols))
                self.assertEqual(Wc.shape, (n_grid, rows, cols))
                # Not bit-exact across matmul kernels: float32 tolerances.
                torch.testing.assert_close(Q, seq_Q, atol=1e-6, rtol=1e-4)
                torch.testing.assert_close(Wc, seq_W, atol=1e-6, rtol=1e-4)

    def test_chunk_size_below_one_raises(self):
        # The kernel no longer chunks internally; the >= 1 guarantee is
        # enforced at the knob's entry point (Quantizer.configure), which is
        # what bounds the slices the grid search hands to the kernel.
        q = Quantizer()
        with self.assertRaises(ValueError):
            q.configure(bits=8, mse="mse_for_gptq", chunk_size=0)
        with self.assertRaises(ValueError):
            q.configure(bits=8, mse="mse_for_gptq", chunk_size=-3)


class TestGPTQAdjustedWinnerParity(unittest.TestCase):
    """End-to-end parity of the batched `_optimize_gptq_adjusted` search."""

    def setUp(self):
        rng_state = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng_state)

    def _run_pair(self, mse, mse_tolerance, chunk_size, seed, bits=8, x_override=None):
        torch.manual_seed(seed)
        if x_override is not None:
            x = x_override.clone()
            rows, cols = x.shape
        else:
            rows, cols = 6, 16
            x = torch.randn(rows, cols)
            # Exact tie: every grid point quantizes the zero channel with
            # zero error, so the FIRST grid point must win in both paths.
            x[0] = 0.0
        Hinv = _make_spd_inverse(cols)
        sensitivity = None
        if mse == "smse_for_gptq":
            sensitivity = torch.rand(rows, cols) + 0.1

        q_ref = _make_quantizer(
            mse, mse_tolerance=mse_tolerance, sensitivity=sensitivity, bits=bits
        )
        q_bat = _make_quantizer(
            mse,
            mse_tolerance=mse_tolerance,
            chunk_size=chunk_size,
            sensitivity=sensitivity,
            bits=bits,
        )
        q_ref.scale, q_ref.zero, xmin, xmax = q_ref._compute_scale_zero_bounds(x)
        q_bat.scale, q_bat.zero, xmin_b, xmax_b = q_bat._compute_scale_zero_bounds(x)
        torch.testing.assert_close(xmin, xmin_b)
        torch.testing.assert_close(xmax, xmax_b)

        errs: list[torch.Tensor] = []
        _sequential_grid_search(q_ref, x, Hinv, sensitivity, xmin, xmax, errs)
        q_bat._optimize_gptq_adjusted(x, Hinv, sensitivity, xmin_b, xmax_b)
        return q_ref, q_bat, x, Hinv, sensitivity, torch.stack(errs), (xmin, xmax)

    def _assert_parity(
        self, mse, mse_tolerance, chunk_size, seed, bits=8, x_override=None
    ):
        q_ref, q_bat, _, _, _, _, _ = self._run_pair(
            mse, mse_tolerance, chunk_size, seed, bits=bits, x_override=x_override
        )
        self.assertTrue(
            torch.equal(q_bat.scale, q_ref.scale),
            f"batched scale differs (mse={mse}, tol={mse_tolerance}, "
            f"chunk={chunk_size})",
        )
        self.assertTrue(torch.equal(q_bat.zero, q_ref.zero))

    def test_mse_for_gptq_winner_parity(self):
        for chunk_size in (64, 1):
            for seed in (3, 11):
                with self.subTest(chunk_size=chunk_size, seed=seed):
                    self._assert_parity("mse_for_gptq", 0.0, chunk_size, seed)

    def test_smse_for_gptq_winner_parity(self):
        for chunk_size in (64, 1):
            for seed in (3, 11):
                with self.subTest(chunk_size=chunk_size, seed=seed):
                    self._assert_parity("smse_for_gptq", 0.0, chunk_size, seed)

    def test_winner_parity_with_mse_tolerance(self):
        # With mse_tolerance set, near-tied grid points must keep the first
        # winner in both paths (the T8a tolerance semantics).
        for mse in ("mse_for_gptq", "smse_for_gptq"):
            for chunk_size in (64, 1, 7):
                with self.subTest(mse=mse, chunk_size=chunk_size):
                    self._assert_parity(mse, 1e-5, chunk_size, 5)

    def _selected_error(self, q, x, Hinv):
        return _selected_error(q, x, Hinv)

    def test_winner_parity_4bit_stable_inputs(self):
        # Exact winner parity at 4 bits on seeded (deterministic) inputs
        # away from rounding midpoints. Holds for these fixed seeds on this
        # build; NOT a cross-environment guarantee (see the module
        # docstring).
        for seed in (3, 12):
            with self.subTest(seed=seed):
                self._assert_parity("mse_for_gptq", 0.0, 64, seed, bits=4)

    def test_rounding_midpoint_selected_error_parity(self):
        # The flip-prone shape reported for the batched search: 4-bit
        # quantization of weights sitting ON the quantization midpoints of
        # an actual grid candidate, where tiny matmul-kernel rounding
        # differences are most likely to cross a rounding boundary inside
        # the iterative correction. Here a winner FLIP between the kernels
        # is allowed (documented limitation), so the asserted guarantee is
        # the selection rule, not the selected grid point: both paths must
        # land on a candidate whose error matches the other path's winner
        # (and the sequential best) within the float32 tolerance of the two
        # matmul kernels — no materially worse candidate may win.
        cols = 16  # one weight per 4-bit level (maxq == 15)
        q = _make_quantizer("mse_for_gptq", bits=4)
        base = torch.linspace(0.1, 1.0, cols).unsqueeze(0)
        q.scale, q.zero, xmin, xmax = q._compute_scale_zero_bounds(base)
        # First grid-point candidate (p = 1.0); with a positive base the
        # zero point is 0 and the crafted range [-0.5*scale, 14.5*scale]
        # re-derives exactly this scale, so the midpoints below sit on the
        # rounding boundaries of the grid actually evaluated.
        scale1, zero1 = q._compute_shrink_params(1.0, xmin, xmax)
        self.assertTrue(torch.all(zero1 == 0))
        levels = torch.arange(cols, dtype=torch.float32).unsqueeze(0)
        midpoint_x = (levels - 0.5 - zero1) * scale1
        # Deterministic epsilon off the exact midpoints via a FIXED
        # generator (immune to the ambient RNG state).
        gen = torch.Generator().manual_seed(12)
        midpoint_x = midpoint_x * (
            1 + 1e-3 * torch.randn(midpoint_x.shape, generator=gen)
        )

        for chunk_size in (64, 1, 7):
            with self.subTest(chunk_size=chunk_size):
                q_ref, q_bat, x, Hinv, _, errs, _ = self._run_pair(
                    "mse_for_gptq",
                    0.0,
                    chunk_size,
                    12,
                    bits=4,
                    x_override=midpoint_x,
                )
                err_ref = self._selected_error(q_ref, x, Hinv)
                err_bat = self._selected_error(q_bat, x, Hinv)
                best_seq = errs.min(dim=0).values
                torch.testing.assert_close(err_bat, err_ref, rtol=1e-3, atol=1e-8)
                torch.testing.assert_close(err_bat, best_seq, rtol=1e-3, atol=1e-8)

    def test_exact_tie_keeps_first_grid_point(self):
        # The zero channel ties exactly (err == 0) at every grid point;
        # the strict `err < best` rule must keep the first grid point
        # (p = 1) in the batched path, matching the sequential path.
        for mse in ("mse_for_gptq", "smse_for_gptq"):
            with self.subTest(mse=mse):
                q_ref, q_bat, _, _, _, _, (xmin, xmax) = self._run_pair(
                    mse, 1e-5, 64, 5
                )
                expected_scale = (xmax[0] - xmin[0]) / 255.0
                self.assertAlmostEqual(
                    q_bat.scale[0].item(), expected_scale.item(), places=6
                )
                self.assertEqual(q_bat.scale[0].item(), q_ref.scale[0].item())

    def test_winner_within_tolerance_of_grid_optimum(self):
        # The winner's (recomputed) error must stay within the tolerance
        # window of the grid optimum: winner_err <= grid_min / (1 - tol)
        # (plus sequential-vs-batched float noise).
        for mse in ("mse_for_gptq", "smse_for_gptq"):
            tol = 1e-5
            with self.subTest(mse=mse):
                _, q_bat, x, Hinv, sensitivity, err_stack, _ = self._run_pair(
                    mse, tol, 64, 5
                )
                grid_min = err_stack.min(dim=0).values
                q_w, pre_q = iterate_GPTQ(
                    q_bat.scale.unsqueeze(1),
                    q_bat.zero.unsqueeze(1),
                    q_bat.maxq,
                    x,
                    Hinv,
                    max_num_of_iters=15,
                )
                if sensitivity is not None:
                    err_w = torch.sum(((q_w - x) ** 2) * sensitivity, 1)
                else:
                    err_w = torch.sum(((q_w - pre_q) / torch.diag(Hinv)) ** 2, 1)
                bound = grid_min / (1.0 - tol) * (1.0 + 1e-3) + 1e-9
                self.assertTrue(
                    torch.all(err_w <= bound),
                    f"winner error {err_w} exceeds grid-optimum bound {bound}",
                )

    def test_mse_unset_is_unaffected_by_chunk_size(self):
        # Backward compatibility: without an MSE mode the grid search never
        # runs and chunk_size has no effect at all.
        torch.manual_seed(4)
        W = torch.randn(5, 10)
        results = []
        for chunk_size in (1, 64):
            q = Quantizer()
            q.configure(bits=8, perchannel=True, sym=False, chunk_size=chunk_size)
            q.find_params(W, weight=True)
            results.append((q.scale.clone(), q.zero.clone()))
        self.assertTrue(torch.equal(results[0][0], results[1][0]))
        self.assertTrue(torch.equal(results[0][1], results[1][1]))


class TestCallerSideChunking(unittest.TestCase):
    """`chunk_size` must bound the grid slices handed to the kernel.

    The batched kernel is single-batch: it processes exactly the grid slice
    it receives as ONE matmul batch, so `_optimize_gptq_adjusted` has to
    consume the results one chunk at a time; calling the kernel with the
    full grid at once would silently make the knob useless for bounding
    peak memory.  The matmul-batch-size test below pins the stronger
    property that the configured `chunk_size` is the ACTUAL batch size of
    the correction matmuls (a kernel that re-split its input internally
    would silently cap the batch and make large `chunk_size` values
    useless).
    """

    def test_kernel_gets_at_most_chunk_size_grid_points(self):
        torch.manual_seed(0)
        rows, cols, grid, maxshrink, chunk_size = 4, 8, 100, 0.8, 7
        n_grid = int(maxshrink * grid)  # 80
        x = torch.randn(rows, cols)
        Hinv = _make_spd_inverse(cols)
        q = _make_quantizer(
            "mse_for_gptq", chunk_size=chunk_size, grid=grid, maxshrink=maxshrink
        )
        q.scale, q.zero, xmin, xmax = q._compute_scale_zero_bounds(x)

        real_iterate = iterate_GPTQ_batched
        observed = []

        def spy(scale_all, zero_all, *args, **kwargs):
            observed.append(scale_all.shape[0])
            return real_iterate(scale_all, zero_all, *args, **kwargs)

        with mock.patch.object(quant_module, "iterate_GPTQ_batched", spy):
            q._optimize_gptq_adjusted(x, Hinv, None, xmin, xmax)

        # ceil(80 / 7) = 12 calls: 11 full chunks plus a trailing partial.
        full, rem = divmod(n_grid, chunk_size)
        self.assertEqual(observed, [chunk_size] * full + ([rem] if rem else []))
        self.assertEqual(sum(observed), n_grid)

    def test_chunk_size_larger_than_grid_is_single_call(self):
        torch.manual_seed(0)
        rows, cols = 4, 8
        x = torch.randn(rows, cols)
        Hinv = _make_spd_inverse(cols)
        q = _make_quantizer("mse_for_gptq", chunk_size=1024)
        q.scale, q.zero, xmin, xmax = q._compute_scale_zero_bounds(x)

        real_iterate = iterate_GPTQ_batched
        observed = []

        def spy(scale_all, zero_all, *args, **kwargs):
            observed.append(scale_all.shape[0])
            return real_iterate(scale_all, zero_all, *args, **kwargs)

        with mock.patch.object(quant_module, "iterate_GPTQ_batched", spy):
            q._optimize_gptq_adjusted(x, Hinv, None, xmin, xmax)

        n_grid = int(q.maxshrink * q.grid)
        self.assertEqual(observed, [n_grid])

    def test_matmul_batch_sizes_match_chunk_size(self):
        # The configured chunk_size must be the ACTUAL batch size of the
        # correction matmuls: a kernel re-splitting its input internally
        # (e.g. an old default of 64) would silently cap the batch and make
        # chunk_size > 64 a no-op for speed while keeping the memory cost.
        rows, cols, grid, maxshrink = 4, 8, 100, 0.8
        n_grid = int(maxshrink * grid)  # 80: the production default grid
        num_of_iters = 15  # fixed inside _optimize_gptq_adjusted
        # (chunk_size, expected per-call matmul batch sizes: each grid chunk
        # drives one call of exactly `num_of_iters` same-size matmuls).
        # chunk_size=64/70 make a re-introduced internal batch cap of 64
        # observable: a capped kernel would split the 70/80-size batches.
        cases = (
            (7, [[7] * num_of_iters] * 11 + [[3] * num_of_iters]),
            (64, [[64] * num_of_iters, [16] * num_of_iters]),
            (70, [[70] * num_of_iters, [10] * num_of_iters]),
            (n_grid, [[n_grid] * num_of_iters]),
            (128, [[n_grid] * num_of_iters]),
        )
        for chunk_size, expected_calls in cases:
            with self.subTest(chunk_size=chunk_size):
                torch.manual_seed(0)
                x = torch.randn(rows, cols)
                Hinv = _make_spd_inverse(cols)
                q = _make_quantizer(
                    "mse_for_gptq",
                    chunk_size=chunk_size,
                    grid=grid,
                    maxshrink=maxshrink,
                )
                q.scale, q.zero, xmin, xmax = q._compute_scale_zero_bounds(x)

                real_matmul = torch.matmul
                real_iterate = iterate_GPTQ_batched
                matmul_batches = []
                call_batches = []

                def spy_matmul(a, b):
                    if a.dim() == 3:  # the batched correction matmul only
                        matmul_batches.append(a.shape[0])
                    return real_matmul(a, b)

                def spy_iterate(scale_all, zero_all, *args, **kwargs):
                    start = len(matmul_batches)
                    result = real_iterate(scale_all, zero_all, *args, **kwargs)
                    call_batches.append(matmul_batches[start:])
                    return result

                with (
                    mock.patch.object(torch, "matmul", spy_matmul),
                    mock.patch.object(
                        quant_module, "iterate_GPTQ_batched", spy_iterate
                    ),
                ):
                    q._optimize_gptq_adjusted(x, Hinv, None, xmin, xmax)

                # Each grid chunk drives exactly one kernel call, whose
                # matmul batch size equals the chunk's slice size; batch
                # sizes are grouped per call so two adjacent same-size
                # chunks cannot be merged.
                self.assertEqual(call_batches, expected_calls)


class TestSequentialDefault(unittest.TestCase):
    """`chunk_size=None` (the default) restores the sequential grid search.

    Backward compatibility: without an explicit chunk_size, the GPTQ-adjusted
    grid search must run the pre-batching per-grid-point `iterate_GPTQ` loop
    (via `_grid_search`) and never call the batched kernel, so existing
    `mse_for_gptq`/`smse_for_gptq` users keep their pre-T8b numerics and
    memory profile unless they explicitly opt into batching.
    """

    def _make_problem(self, seed, bits=8):
        torch.manual_seed(seed)
        rows, cols = 6, 16
        x = torch.randn(rows, cols)
        # Exact tie channel, as in the parity tests.
        x[0] = 0.0
        Hinv = _make_spd_inverse(cols)
        q = _make_quantizer("mse_for_gptq", bits=bits)  # chunk_size defaults to None
        q.scale, q.zero, xmin, xmax = q._compute_scale_zero_bounds(x)
        return q, x, Hinv, xmin, xmax

    def test_default_runs_sequential_kernel_only(self):
        q, x, Hinv, xmin, xmax = self._make_problem(3)
        n_grid = int(q.maxshrink * q.grid)
        real_seq = iterate_GPTQ
        seq_calls = []

        def spy_seq(*args, **kwargs):
            seq_calls.append(1)
            return real_seq(*args, **kwargs)

        with (
            mock.patch.object(quant_module, "iterate_GPTQ", spy_seq),
            mock.patch.object(quant_module, "iterate_GPTQ_batched") as spy_batched,
        ):
            q._optimize_gptq_adjusted(x, Hinv, None, xmin, xmax)

        self.assertEqual(len(seq_calls), n_grid)
        spy_batched.assert_not_called()
        # A winner was actually selected.
        self.assertTrue(torch.all(q.scale != 0))

    def test_default_matches_the_pre_t8b_sequential_implementation(self):
        # The default path must reproduce the pre-T8b sequential search
        # bit-exactly: same kernel, same per-grid-point reduction order.
        # 4-bit inputs are used so that at least one channel selects a
        # NON-initial grid point (the 8-bit fixture happens to select the
        # first/MinMax grid point everywhere, which would let the comparison
        # below pass vacuously against the untouched MinMax qparams).
        q, x, Hinv, xmin, xmax = self._make_problem(3, bits=4)
        init_scale = q.scale.clone()
        # Actually run the search under test on q.
        q._optimize_gptq_adjusted(x, Hinv, None, xmin, xmax)
        # Guard against the vacuous pass: some channel must have moved off
        # the first (MinMax) grid point.
        self.assertGreater(int(torch.sum(q.scale != init_scale)), 0)
        q_ref = _make_quantizer("mse_for_gptq", bits=4)
        q_ref.scale, q_ref.zero, _, _ = q_ref._compute_scale_zero_bounds(x)
        _sequential_grid_search(q_ref, x, Hinv, None, xmin, xmax)
        self.assertTrue(torch.equal(q.scale, q_ref.scale))
        self.assertTrue(torch.equal(q.zero, q_ref.zero))

    def test_batched_opt_in_not_worse_than_sequential_default(self):
        # The opt-in batched search may flip near-tied winners (documented
        # limitation), so the asserted guarantee is the selection rule: both
        # paths must land on a candidate whose recomputed error matches the
        # other path's within the float32 tolerance of the two kernels.
        for chunk_size in (1, 64):
            with self.subTest(chunk_size=chunk_size):
                q_seq, x, Hinv, xmin, xmax = self._make_problem(3)
                q_seq._optimize_gptq_adjusted(x, Hinv, None, xmin, xmax)
                q_bat = _make_quantizer("mse_for_gptq", chunk_size=chunk_size)
                q_bat.scale, q_bat.zero, xmin_b, xmax_b = (
                    q_bat._compute_scale_zero_bounds(x)
                )
                q_bat._optimize_gptq_adjusted(x, Hinv, None, xmin_b, xmax_b)
                torch.testing.assert_close(
                    _selected_error(q_bat, x, Hinv),
                    _selected_error(q_seq, x, Hinv),
                    rtol=1e-3,
                    atol=1e-8,
                )


class TestChunkSizeConfig(unittest.TestCase):
    def test_default_validates(self):
        conf = GPTQConfig()
        conf.validate()
        # None (the default) keeps the original sequential grid search.
        self.assertIsNone(conf.chunk_size)

    def test_positive_values_validate(self):
        for value in (1, 2, 8, 64, 10000):
            with self.subTest(value=value):
                GPTQConfig(chunk_size=value).validate()

    def test_non_positive_raises(self):
        for value in (0, -1, -64):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    GPTQConfig(chunk_size=value).validate()

    def test_non_int_raises(self):
        # bool is excluded from the accepted int family.
        bad_values: list[Any] = [1.5, "8", True, False]
        for value in bad_values:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    GPTQConfig(chunk_size=value).validate()


class TestFamilyConfigGuards(unittest.TestCase):
    def test_family_configs_reject_chunk_size(self):
        # The Gemma4 quantizer path never forwards chunk_size to the shared
        # Quantizer.configure(), so a non-default value would be silently
        # ignored: it must reject it.
        Gemma4GPTQConfig().validate()
        with self.assertRaises(ValueError):
            Gemma4GPTQConfig(chunk_size=32).validate()

    def test_universal_accepts_chunk_size(self):
        # The universal executor's finish_collection() forwards chunk_size
        # to quantizer.configure() whenever the resolved quantizer accepts
        # it, so the config must accept (not reject) the knob. Stabilizer
        # knobs stay rejected (GPTQProtocol still drops them).
        UniversalGPTQConfig(chunk_size=32).validate()
        with self.assertRaises(ValueError):
            UniversalGPTQConfig(mse_tolerance=1e-5).validate()

    def test_qwen3_vl_accepts_chunk_size(self):
        # The Qwen3-VL vendored GPTQ shares the core Quantizer and its
        # quantizer forwards chunk_size to configure(), so the config must
        # accept (not reject) the knob. Stabilizer knobs stay rejected.
        Qwen3VLGPTQConfig(chunk_size=32).validate()
        with self.assertRaises(ValueError):
            Qwen3VLGPTQConfig(mse_tolerance=1e-5).validate()

    def test_classic_config_accepts_chunk_size(self):
        GPTQConfig(chunk_size=32).validate()

    def test_fpi_config_knob_not_settable(self):
        # FPIGPTQConfig's custom __init__ does not accept the knob at all
        # (constructor raises TypeError), and the FPI algorithm never runs
        # the GPTQ-adjusted grid search (it uses find_params + a direct
        # iterate_GPTQ call), so no guard is needed there.
        with self.assertRaises(TypeError):
            FPIGPTQConfig(  # type: ignore[call-arg] # pylint: disable=unexpected-keyword-arg
                chunk_size=32,
            )


if __name__ == "__main__":
    unittest.main()
