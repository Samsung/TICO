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

"""Unit tests for the MSE grid-search observer."""

import copy
import unittest
from typing import Any, Optional
from unittest import mock

import torch

from tico.quantization.wrapq.dtypes import DType, INT8, UINT8
from tico.quantization.wrapq.observers.base import ObserverNotReadyError
from tico.quantization.wrapq.observers.minmax import MinMaxObserver
from tico.quantization.wrapq.observers.mse import MSEObserver
from tico.quantization.wrapq.qscheme import QScheme


def _tensor(value: Optional[torch.Tensor]) -> torch.Tensor:
    assert value is not None
    return value


def _mean_squared_fake_quant_error(observer, values: torch.Tensor) -> float:
    """Return the observer's fake-quantization MSE on ``values``."""
    quantized = observer.fake_quant(values.clone().float())
    return float((values.float() - quantized).square().mean())


class MSEObserverTest(unittest.TestCase):
    def setUp(self) -> None:
        """Make every deterministic search reproducible."""
        torch.manual_seed(0)

    def _outlier_tensor(self, count: int = 1000) -> torch.Tensor:
        """Return seeded gaussian data with one dominant outlier."""
        values = torch.randn(count)
        values[0] = 40.0
        return values

    def _uint4(self, **kwargs) -> MSEObserver:
        """Return a uint4 per-tensor asymmetric MSE observer."""
        return MSEObserver(name="activation", dtype=DType.uint(4), **kwargs)

    def _minmax(self, dtype: DType = DType.uint(4), **kwargs) -> MinMaxObserver:
        """Return a matching MinMax observer for baseline comparisons."""
        return MinMaxObserver(name="minmax", dtype=dtype, **kwargs)

    def test_constructor_rejects_invalid_search_policy(self) -> None:
        with self.assertRaisesRegex(ValueError, "num_grid"):
            MSEObserver(name="bad", num_grid=1)
        with self.assertRaisesRegex(ValueError, "num_zp_grid"):
            MSEObserver(name="bad", num_zp_grid=2)
        with self.assertRaisesRegex(ValueError, "max_alternating_iters"):
            MSEObserver(name="bad", max_alternating_iters=-1)
        with self.assertRaisesRegex(ValueError, "search_chunk_size"):
            MSEObserver(name="bad", search_chunk_size=0)

    def test_missing_stats_are_not_ready(self) -> None:
        observer = self._uint4()
        with self.assertRaises(ObserverNotReadyError):
            observer.derive_candidate()
        observer.collect(torch.empty(0))
        with self.assertRaises(ObserverNotReadyError):
            observer.derive_candidate()

    def test_searched_grid_beats_minmax_for_low_bits(self) -> None:
        values = self._outlier_tensor()

        minmax = self._minmax(dtype=DType.uint(4))
        minmax.collect(values)
        minmax.compute_qparams()

        observer = self._uint4()
        observer.collect(values)
        observer.compute_qparams()

        minmax_error = _mean_squared_fake_quant_error(minmax, values)
        mse_error = _mean_squared_fake_quant_error(observer, values)
        self.assertLess(mse_error, minmax_error)
        # Check the scale ordering for this fixture and candidate configuration.
        # Including the MinMax incumbent establishes an error baseline, not a
        # universal ordering of the selected scale versus the MinMax scale.
        self.assertLessEqual(
            float(observer._cached_scale), float(minmax._cached_scale) + 1e-12
        )

    def test_symmetric_scheme_keeps_zero_point(self) -> None:
        values = torch.randn(1000)
        values[5] = -30.0

        observer = MSEObserver(
            name="activation", dtype=DType.int(4), qscheme=QScheme.PER_TENSOR_SYMM
        )
        observer.collect(values)
        scale, zero_point = observer.compute_qparams()

        self.assertEqual(int(zero_point), 0)
        self.assertGreater(float(scale), 0.0)

        minmax = self._minmax(dtype=DType.int(4), qscheme=QScheme.PER_TENSOR_SYMM)
        minmax.collect(values)
        minmax.compute_qparams()
        self.assertLess(
            _mean_squared_fake_quant_error(observer, values),
            _mean_squared_fake_quant_error(minmax, values),
        )
        self.assertLessEqual(float(scale), float(minmax._cached_scale) + 1e-12)

    def test_alternating_search_never_worsens_the_plain_candidate(self) -> None:
        values = self._outlier_tensor()

        plain = self._uint4(alternating_search=False)
        plain.collect(values)
        plain.compute_qparams()

        alternating = self._uint4(alternating_search=True, max_alternating_iters=2)
        alternating.collect(values)
        alternating.compute_qparams()

        # Each refinement round keeps the previous candidate in its grid, so
        # the alternating result cannot be worse than the plain scale search.
        self.assertLessEqual(
            _mean_squared_fake_quant_error(alternating, values),
            _mean_squared_fake_quant_error(plain, values) + 1e-9,
        )

    def test_multi_batches_merge_by_interval_union(self) -> None:
        first = torch.randn(64)
        second = torch.randn(64) * 3.0

        merged = self._uint4()
        merged.collect(first)
        merged.collect(second)

        first_only = self._uint4()
        first_only.collect(first)

        self.assertLessEqual(float(merged.clip_min_val), float(first_only.clip_min_val))
        self.assertGreaterEqual(
            float(merged.clip_max_val), float(first_only.clip_max_val)
        )

        # An interval union commutes, so collection order cannot change grid.
        reversed_order = self._uint4()
        reversed_order.collect(second)
        reversed_order.collect(first)
        merged.compute_qparams()
        reversed_order.compute_qparams()
        self.assertTrue(torch.equal(merged._cached_scale, reversed_order._cached_scale))
        self.assertTrue(torch.equal(merged._cached_zp, reversed_order._cached_zp))

    def test_per_channel_search_matches_minmax_contract(self) -> None:
        values = torch.randn(16, 8)
        values[:, 3] *= 8.0

        minmax = self._minmax(
            dtype=DType.uint(4),
            qscheme=QScheme.PER_CHANNEL_ASYMM,
            channel_axis=-1,
        )
        minmax.collect(values)
        minmax.compute_qparams()
        minmax._cached_scale = minmax._cached_scale.float()
        minmax._cached_zp = minmax._cached_zp.to(torch.int)

        observer = MSEObserver(
            name="activation",
            dtype=DType.uint(4),
            qscheme=QScheme.PER_CHANNEL_ASYMM,
            channel_axis=-1,
        )
        observer.collect(values)
        scale, zero_point = observer.compute_qparams()

        self.assertEqual(scale.shape, (8,))
        self.assertEqual(scale.dtype, torch.float32)
        self.assertEqual(zero_point.shape, (8,))
        self.assertTrue(bool(((zero_point >= 0) & (zero_point <= 15)).all()))
        self.assertTrue(
            bool((observer._cached_scale <= minmax._cached_scale + 1e-9).all())
        )
        self.assertLessEqual(
            _mean_squared_fake_quant_error(observer, values),
            _mean_squared_fake_quant_error(minmax, values) + 1e-9,
        )

    def test_negative_and_positive_channel_axis_agree(self) -> None:
        values = torch.randn(4, 8)

        negative = MSEObserver(
            name="negative",
            dtype=DType.uint(4),
            qscheme=QScheme.PER_CHANNEL_ASYMM,
            channel_axis=-1,
        )
        positive = MSEObserver(
            name="positive",
            dtype=DType.uint(4),
            qscheme=QScheme.PER_CHANNEL_ASYMM,
            channel_axis=1,
        )
        negative.collect(values)
        positive.collect(values)

        self.assertTrue(torch.equal(negative.clip_min_val, positive.clip_min_val))
        self.assertTrue(torch.equal(negative.clip_max_val, positive.clip_max_val))

    def test_chunk_size_does_not_change_the_result(self) -> None:
        values = torch.randn(1000)

        large = self._uint4(search_chunk_size=1 << 20)
        large.collect(values)
        small = self._uint4(search_chunk_size=64)
        small.collect(values)

        self.assertTrue(torch.equal(large.clip_min_val, small.clip_min_val))
        self.assertTrue(torch.equal(large.clip_max_val, small.clip_max_val))

    def test_candidate_budget_bounds_intermediate_with_many_channels(self) -> None:
        """Respect ``search_chunk_size`` when channels x candidates exceed it.

        One row across all 64 channels and 80 candidate scales is 5,120
        elements, so row-only chunking cannot honor a budget of 64. The
        search must also block the channel/candidate dimensions, and a
        smaller budget must not change the searched grid.
        """
        values = torch.randn(16, 64)
        shared = dict(
            dtype=UINT8,
            qscheme=QScheme.PER_CHANNEL_ASYMM,
            channel_axis=1,
            num_grid=80,
        )
        small = MSEObserver(name="activation", search_chunk_size=64, **shared)
        large = MSEObserver(name="activation", search_chunk_size=1 << 20, **shared)

        # The only consumer of the [rows, channels, candidates] intermediate
        # is the .square() call in _accumulated_error, so spying on it bounds
        # the peak materialized candidate-error tensor.
        real_square = torch.Tensor.square
        peak_elements = 0

        def _spy_square(tensor: torch.Tensor) -> torch.Tensor:
            nonlocal peak_elements
            peak_elements = max(peak_elements, tensor.numel())
            return real_square(tensor)

        with mock.patch.object(torch.Tensor, "square", _spy_square):
            small.collect(values)
        self.assertLessEqual(peak_elements, 64)

        large.collect(values)
        small_scale, small_zp = small.compute_qparams()
        large_scale, large_zp = large.compute_qparams()
        torch.testing.assert_close(small_scale, large_scale)
        torch.testing.assert_close(small_zp, large_zp, rtol=0, atol=1e-6)

    def test_alternating_search_keeps_selected_zero_point(self) -> None:
        """Alternating refinement must not discard the incumbent zero-point.

        Regression: on this outlier batch the scale search shrinks the scale
        so far that the derived zero-point center jumps to 254 and the
        num_zp_grid window [234, 255] excludes the selected zp=221; without
        retaining it, alternating search ended at zp=234 with MSE 1.748 —
        worse than both the plain search and MinMax.
        """
        values = torch.tensor(
            [-55.71969223022461, 9.203100204467773] + [5.9334211349487305] * 100000
        )

        plain = MSEObserver(name="plain", dtype=UINT8, alternating_search=False)
        plain.collect(values)
        plain.compute_qparams()

        alternating = MSEObserver(name="alt", dtype=UINT8, alternating_search=True)
        alternating.collect(values)
        alternating.compute_qparams()

        plain_mse = _mean_squared_fake_quant_error(plain, values)
        alternating_mse = _mean_squared_fake_quant_error(alternating, values)
        self.assertLessEqual(alternating_mse, plain_mse)
        self.assertLess(alternating_mse, 1e-3)

    def test_zero_outside_range_does_not_break_minmax_floor(self) -> None:
        """Zero-excluded data must follow the affine base zero-inclusion policy.

        Regression: the unanchored asymmetric base scale searched only up to
        (max - min) / (qmax - qmin), so the alpha = 1 candidate was NOT the
        MinMax grid; positive-only data was clipped or collapsed to zero.
        """
        positive = torch.rand(4096) + 1.0
        cases: tuple[tuple[str, torch.Tensor, dict[str, Any]], ...] = (
            ("rand in [1, 2]", positive, {}),
            ("positive constant", torch.full((32,), 0.25), {}),
            ("negative constant", torch.full((32,), -0.25), {}),
            (
                "positive per-channel",
                (torch.rand(512, 8) + 1.0)
                * torch.tensor([1.0, 2.0, 3.0, 0.5, 0.2, 1.0, 4.0, 0.1]),
                {
                    "qscheme": QScheme.PER_CHANNEL_ASYMM,
                    "channel_axis": 1,
                },
            ),
        )
        for label, values, scheme in cases:
            with self.subTest(case=label):
                minmax = self._minmax(dtype=UINT8, **scheme)
                minmax.collect(values)
                minmax.compute_qparams()

                observer = MSEObserver(name="activation", dtype=UINT8, **scheme)
                observer.collect(values)
                observer.compute_qparams()

                minmax_mse = _mean_squared_fake_quant_error(minmax, values)
                mse = _mean_squared_fake_quant_error(observer, values)
                self.assertLessEqual(mse, minmax_mse)

        quantized = torch.full((32,), 0.25)
        observer = MSEObserver(name="activation", dtype=UINT8)
        observer.collect(quantized)
        observer.compute_qparams()
        self.assertFalse(bool(torch.all(observer.fake_quant(quantized.clone()) == 0)))

    def test_narrow_range_final_mse_not_worse_than_minmax(self) -> None:
        """Final grids must follow the shared policy, not the raw search.

        Regression: the search previously ranked pre-policy grids, so a
        winner below the 1e-8 scale floor or with sub-1e-8 coverage width
        was replaced during freezing by a different (scale, zp), making the
        final fake-quantization MSE worse than MinMax. Candidates are now
        scored through ``_derive_grid()`` itself and the winning bounds are
        stored unchanged.
        """
        cases: tuple[tuple[str, torch.Tensor], ...] = (
            (
                "near-degenerate width collapses to floor",
                torch.tensor([0.0, 1e-8] + [9e-9] * 1000),
            ),
            (
                "sub-floor scale re-derives the zero-point",
                torch.tensor([-64, 75] + [10] * 300).float() * 1e-8,
            ),
        )
        for label, values in cases:
            for alternating in (True, False):
                with self.subTest(case=label, alternating=alternating):
                    minmax = self._minmax(dtype=UINT8)
                    minmax.collect(values)
                    minmax.compute_qparams()

                    observer = MSEObserver(
                        name="activation", dtype=UINT8, alternating_search=alternating
                    )
                    observer.collect(values)
                    observer.compute_qparams()

                    self.assertLessEqual(
                        _mean_squared_fake_quant_error(observer, values),
                        _mean_squared_fake_quant_error(minmax, values),
                    )

    def test_single_batch_final_mse_never_worse_than_minmax(self) -> None:
        """The raw MinMax bounds are an explicit incumbent candidate.

        Because the batch MinMax grid is always scored, the frozen grid of a
        single-batch calibration can never be worse than MinMax on that
        batch, for any dtype, scheme or search policy.
        """
        torch.manual_seed(0)
        schemes: tuple[tuple[str, dict[str, Any]], ...] = (
            ("per-tensor asym", {}),
            ("per-tensor sym", {"qscheme": QScheme.PER_TENSOR_SYMM}),
            (
                "per-channel asym",
                {"qscheme": QScheme.PER_CHANNEL_ASYMM, "channel_axis": 1},
            ),
        )
        for dtype in (UINT8, DType.int(4)):
            for scheme_label, scheme in schemes:
                for alternating in (True, False):
                    for label, values in (
                        ("tiny range", (torch.rand(2048, 8) - 0.5) * 1e-9),
                        ("wide range", (torch.rand(2048, 8) - 0.5) * 1e3),
                        ("positive only", torch.rand(2048, 8) + 1.0),
                        ("positive constant", torch.full((64, 8), 0.25)),
                        ("zero constant", torch.zeros(64, 8)),
                        (
                            "near-degenerate column",
                            torch.tensor([0.0, 1e-8] + [9e-9] * 1000)
                            .unsqueeze(1)
                            .expand(-1, 8)
                            .contiguous(),
                        ),
                    ):
                        with self.subTest(
                            dtype=str(dtype),
                            scheme=scheme_label,
                            alternating=alternating,
                            data=label,
                        ):
                            minmax = self._minmax(dtype=dtype, **scheme)
                            minmax.collect(values)
                            minmax.compute_qparams()

                            observer = MSEObserver(
                                name="activation",
                                dtype=dtype,
                                alternating_search=alternating,
                                **scheme,
                            )
                            observer.collect(values)
                            observer.compute_qparams()

                            observer_mse = (
                                (values.float() - observer.fake_quant(values.clone()))
                                .square()
                                .mean()
                            )
                            minmax_mse = (
                                (values.float() - minmax.fake_quant(values.clone()))
                                .square()
                                .mean()
                            )
                            self.assertTrue(
                                bool((observer_mse <= minmax_mse + 1e-9).all()),
                                msg=f"observer MSE {observer_mse} > MinMax "
                                f"MSE {minmax_mse}",
                            )

    def test_constant_zero_batch_yields_valid_degenerate_grid(self) -> None:
        observer = self._uint4()
        observer.collect(torch.zeros(5))
        scale, _ = observer.compute_qparams()
        self.assertTrue(bool(torch.isfinite(scale)))
        self.assertGreater(float(scale), 0.0)
        self.assertTrue(bool((observer.fake_quant(torch.zeros(5)) == 0).all()))

        symmetric = MSEObserver(
            name="symmetric", dtype=INT8, qscheme=QScheme.PER_TENSOR_SYMM
        )
        symmetric.collect(torch.zeros(5))
        scale, zero_point = symmetric.compute_qparams()
        self.assertAlmostEqual(float(scale), 1e-8, delta=1e-9)
        self.assertEqual(int(zero_point), 0)

    def test_nonfinite_statistics_are_invalid_not_missing(self) -> None:
        observer = self._uint4()
        observer.collect(torch.tensor([float("nan"), 1.0]))
        with self.assertRaises(RuntimeError) as caught:
            observer.derive_candidate()
        self.assertNotIsInstance(caught.exception, ObserverNotReadyError)
        self.assertIsNone(observer.frozen_state)
        self.assertTrue(observer.enabled)

    def test_state_dict_resumes_an_interrupted_calibration(self) -> None:
        first = torch.randn(64)
        second = torch.randn(64) * 3.0

        source = self._uint4()
        source.collect(first)

        resumed = self._uint4()
        resumed.load_state_dict(copy.deepcopy(source.state_dict()))
        resumed.collect(second)
        resumed.compute_qparams()

        direct = self._uint4()
        direct.collect(first)
        direct.collect(second)
        direct.compute_qparams()

        self.assertTrue(torch.equal(resumed._cached_scale, direct._cached_scale))
        self.assertTrue(torch.equal(resumed._cached_zp, direct._cached_zp))

    def test_frozen_grid_roundtrips_exactly(self) -> None:
        values = self._outlier_tensor()

        observer = self._uint4()
        observer.collect(values)
        observer.compute_qparams()
        observer.disable_fake_quant()

        receiver = self._uint4()
        receiver.load_state_dict(copy.deepcopy(observer.state_dict()))

        self.assertTrue(receiver._frozen)
        self.assertTrue(torch.equal(receiver._cached_scale, observer._cached_scale))
        self.assertTrue(torch.equal(receiver._cached_zp, observer._cached_zp))
        receiver.compute_qparams()
        self.assertTrue(
            torch.equal(
                _tensor(receiver.require_frozen().scale),
                _tensor(observer.require_frozen().scale),
            )
        )

    def test_search_policy_mismatch_rejects_state_load(self) -> None:
        source = self._uint4()
        source.collect(torch.randn(32))
        source.compute_qparams()

        mismatched_grid = MSEObserver(
            name="activation", dtype=DType.uint(4), num_grid=40
        )
        with self.assertRaisesRegex(RuntimeError, "incompatible frozen policy"):
            mismatched_grid.load_state_dict(copy.deepcopy(source.state_dict()))

        mismatched_search = MSEObserver(
            name="activation", dtype=DType.uint(4), alternating_search=False
        )
        with self.assertRaisesRegex(RuntimeError, "incompatible frozen policy"):
            mismatched_search.load_state_dict(copy.deepcopy(source.state_dict()))

    def test_calibration_is_deterministic(self) -> None:
        values = self._outlier_tensor()

        first = self._uint4()
        first.collect(values)
        first_scale, first_zp = first.compute_qparams()

        second = self._uint4()
        second.collect(values)
        second_scale, second_zp = second.compute_qparams()

        self.assertTrue(torch.equal(first_scale, second_scale))
        self.assertTrue(torch.equal(first_zp, second_zp))

    def test_locked_import_suppresses_mse_collection(self) -> None:
        observer = self._uint4()
        observer.load_qparams(torch.tensor(0.25), torch.tensor(6))
        observer.collect(self._outlier_tensor())

        candidate = observer.derive_candidate()
        self.assertEqual(candidate.provenance, "imported")
        self.assertAlmostEqual(float(_tensor(candidate.scale)), 0.25)
        self.assertTrue(bool(torch.isposinf(observer.clip_min_val)))

    def test_bfloat16_input_produces_float32_grid(self) -> None:
        observer = MSEObserver(
            name="activation",
            dtype=UINT8,
            qscheme=QScheme.PER_CHANNEL_ASYMM,
            channel_axis=-1,
        )
        observer.collect(torch.randn(8, 4).to(torch.bfloat16))
        scale, zero_point = observer.compute_qparams()

        self.assertEqual(scale.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(scale).all()))
        self.assertTrue(bool((scale > 0).all()))
        self.assertTrue(bool(torch.isfinite(zero_point).all()))

    def test_extra_repr_reports_search_settings(self) -> None:
        observer = MSEObserver(
            name="activation", num_grid=16, num_zp_grid=9, max_alternating_iters=1
        )
        summary = observer.extra_repr()
        self.assertIn("num_grid=16", summary)
        self.assertIn("num_zp_grid=9", summary)
        self.assertIn("max_alternating_iters=1", summary)

    def test_reset_clears_merged_coverage(self) -> None:
        observer = self._uint4()
        observer.collect(self._outlier_tensor())
        observer.reset()

        self.assertTrue(bool(torch.isposinf(observer.clip_min_val)))
        self.assertTrue(bool(torch.isneginf(observer.clip_max_val)))
        with self.assertRaises(ObserverNotReadyError):
            observer.derive_candidate()


if __name__ == "__main__":
    unittest.main()
