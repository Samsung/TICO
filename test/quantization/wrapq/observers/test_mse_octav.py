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

"""Deterministic, independent histogram and numerical OCTAV references."""

import copy
import gc
import unittest
import weakref

import torch

from tico.quantization.wrapq.dtypes import INT16, INT4, INT8, UINT4, UINT8
from tico.quantization.wrapq.observers.base import CollectionStep, ObserverNotReadyError
from tico.quantization.wrapq.observers.mse_octav import MSEOCTAVObserver, solve_octav
from tico.quantization.wrapq.qscheme import QScheme


def _finish(observer, samples):
    for step in observer.collection_steps():
        observer.begin_step(step)
        for sample in samples:
            observer.collect(sample)
        observer.end_step(step)
    return observer


def _hist_reference(values, edges):
    """Scalar half-open bin assignment, no bucketize/histogram production helper."""
    counts = torch.zeros(edges.numel() - 1, dtype=torch.int64)
    sums = torch.zeros(edges.numel() - 1, dtype=torch.float64)
    zero = 0
    for value in values.double().flatten().tolist():
        zero += int(value == 0)
        for index in range(counts.numel()):
            if edges[index] <= value and (
                value < edges[index + 1] or index == counts.numel() - 1
            ):
                counts[index] += 1
                sums[index] += value
                break
        else:
            raise AssertionError("reference value outside frozen range")
    return counts, sums, zero


class MSEOCTAVObserverTest(unittest.TestCase):
    def _observer(self, **kwargs):
        return MSEOCTAVObserver(name="test", dtype=INT4, num_bins=32, **kwargs)

    def test_plan_and_settings_are_explicit_and_bounded(self):
        observer = self._observer()
        self.assertEqual(
            observer.collection_steps(),
            (CollectionStep("range"), CollectionStep("histogram")),
        )
        for dtype in (INT4, INT8, INT16):
            default = MSEOCTAVObserver(name="default", dtype=dtype)
            self.assertLessEqual(default.num_bins, 65536)
            self.assertGreaterEqual(default.num_bins, 2)
        for kwargs, key in (
            ({"num_bins": 1}, "num_bins"),
            ({"num_bins": 1 << 24}, "num_bins"),
            ({"num_bins": True}, "num_bins"),
            ({"max_iters": 0}, "max_iters"),
            ({"tolerance": 0.0}, "tolerance"),
            ({"tolerance": float("nan")}, "tolerance"),
            ({"histogram_chunk_size": 0}, "histogram_chunk_size"),
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, key):
                    MSEOCTAVObserver(name="bad", **kwargs)

    def test_count_sum_zero_mass_and_exact_bin_boundaries(self):
        observer = MSEOCTAVObserver(
            name="histogram", dtype=INT4, num_bins=8, histogram_chunk_size=3
        )
        values = torch.tensor(
            [-4.0, -3.0, -2.0, -1.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, -2.75, 0.25],
            dtype=torch.float64,
        )
        _finish(observer, [values])
        counts, sums, zero = _hist_reference(values, observer.hist_edges[0])
        torch.testing.assert_close(observer.hist_count[0], counts, rtol=0, atol=0)
        torch.testing.assert_close(observer.hist_sum[0], sums, rtol=0, atol=0)
        self.assertEqual(observer.zero_count.item(), zero)
        self.assertEqual(observer.hist_sum.dtype, torch.float64)
        self.assertEqual(observer.hist_edges.dtype, torch.float64)
        self.assertEqual(observer.hist_count.dtype, torch.int64)
        # Actual sample sums differ from a bin-centre substitution.
        centres = (observer.hist_edges[0, :-1] + observer.hist_edges[0, 1:]) / 2
        self.assertFalse(torch.equal(sums, centres * counts))
        self.assertIsNone(observer.frozen_state)
        self.assertFalse(observer.has_qparams)
        snapshot = copy.deepcopy(observer.state_dict())
        first, second = observer.derive_candidate(), observer.derive_candidate()
        torch.testing.assert_close(first.scale, second.scale, rtol=0, atol=0)
        for key, value in snapshot.items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(
                    observer.state_dict()[key], value, rtol=0, atol=0
                )

    def test_batch_split_order_and_histogram_chunk_do_not_change_distribution(self):
        values = torch.tensor(
            [-2.0, -1.75, -0.5, 0.0, 0.0, 0.25, 0.5, 1.0, 7.0]
        ).repeat(10)
        baseline = _finish(self._observer(histogram_chunk_size=1), [values])
        for samples in (
            [values[:1], values[1:31], values[31:]],
            list(reversed(list(values.split(7)))),
            [values.flip(0)],
        ):
            with self.subTest(lengths=[sample.numel() for sample in samples]):
                observer = _finish(self._observer(histogram_chunk_size=17), samples)
                for key in (
                    "hist_count",
                    "hist_sum",
                    "zero_count",
                    "clip_min_val",
                    "clip_max_val",
                ):
                    torch.testing.assert_close(
                        getattr(observer, key),
                        getattr(baseline, key),
                        rtol=1e-12,
                        atol=1e-12,
                    )
                torch.testing.assert_close(
                    observer.derive_candidate().scale,
                    baseline.derive_candidate().scale,
                    rtol=0,
                    atol=0,
                )

    def test_symmetric_iteration_matches_independent_fp64_fixed_point(self):
        # All central values are inliers at the solution; the lone outlier is
        # clipped. Start the independent iteration inside that stable set.
        values = torch.cat((torch.tensor([-0.5, 0.5]).repeat(200), torch.tensor([8.0])))
        for dtype in (INT4, INT8):
            observer = MSEOCTAVObserver(
                name="symmetric",
                dtype=dtype,
                qscheme=QScheme.PER_TENSOR_SYMM,
                num_bins=1024,
                tolerance=1e-10,
            )
            _finish(observer, [values])
            radius = torch.tensor(4.0, dtype=torch.float64)
            x = values.double()
            factors = torch.where(
                x < 0,
                torch.tensor(-dtype.qmin / dtype.qmax, dtype=torch.float64),
                torch.ones_like(x),
            )
            for _ in range(20):
                tails = x.abs() > factors * radius
                denominator = factors[tails].square().sum() + (
                    ~tails
                ).sum().double() / (12 * dtype.qmax**2)
                radius = (factors[tails] * x[tails].abs()).sum() / denominator
            self.assertGreater(radius, 0.5)
            self.assertLess(radius, 8.0)
            torch.testing.assert_close(
                observer.clip_max_val.squeeze(), radius, rtol=1e-9, atol=1e-9
            )
            torch.testing.assert_close(
                observer.clip_min_val.squeeze(), -radius, rtol=1e-9, atol=1e-9
            )

    def test_signed_extra_negative_slot_uses_actual_affine_endpoint(self):
        values = torch.cat(
            (torch.tensor([-0.5, 0.5]).repeat(200), torch.tensor([-8.0]))
        )
        observer = _finish(
            self._observer(qscheme=QScheme.PER_TENSOR_SYMM, tolerance=1e-10), [values]
        )
        ratio = torch.tensor(-INT4.qmin / INT4.qmax, dtype=torch.float64)
        expected = ratio * 8 / (ratio.square() + 400 / (12.0 * INT4.qmax**2))
        torch.testing.assert_close(
            observer.clip_max_val.squeeze(), expected, rtol=1e-9, atol=1e-9
        )
        wrong_symmetric_endpoints = 8 / (1 + 400 / (12.0 * INT4.qmax**2))
        self.assertGreater(abs(expected.item() - wrong_symmetric_endpoints), 0.01)

    def test_fp64_accumulation_survives_module_dtype_moves(self):
        values = torch.tensor([2**24 + 1, 2**24 + 2, 2**24 + 3], dtype=torch.float64)
        observer = self._observer(histogram_chunk_size=1)
        _finish(observer, [values[::2], values[1::2]])
        self.assertEqual(observer.hist_sum.sum().item(), sum(values.tolist()))
        for method in ("half", "bfloat16", "float", "double"):
            before = observer.hist_sum.clone()
            getattr(observer, method)()
            self.assertEqual(observer.hist_sum.dtype, torch.float64)
            self.assertEqual(observer.min_val.dtype, torch.float64)
            torch.testing.assert_close(observer.hist_sum, before, rtol=0, atol=0)
        observer.reset()
        self.assertEqual(observer.hist_sum.dtype, torch.float64)
        self.assertEqual(observer.hist_count.dtype, torch.int64)

    def test_noncontiguous_multichannel_histogram_matches_scalar_reference(self):
        values = torch.tensor(
            [[-2.0, -1.75, 0.0, 1.0], [0.0, 0.25, 0.75, 4.0], [-4.0, -1.0, 0.0, 2.0]],
            dtype=torch.float64,
        ).T
        self.assertFalse(values.is_contiguous())
        observer = _finish(
            self._observer(
                qscheme=QScheme.PER_CHANNEL_SYMM,
                channel_axis=-1,
                histogram_chunk_size=1,
            ),
            [values],
        )
        for channel in range(values.shape[-1]):
            count, sums, zeros = _hist_reference(
                values[:, channel], observer.hist_edges[channel]
            )
            torch.testing.assert_close(
                observer.hist_count[channel], count, rtol=0, atol=0
            )
            torch.testing.assert_close(observer.hist_sum[channel], sums, rtol=0, atol=0)
            self.assertEqual(observer.zero_count[channel].item(), zeros)

    def test_asymmetric_bounds_match_independent_coupled_linear_solve(self):
        values = torch.cat(
            (torch.tensor([-0.5, 0.0, 0.5]).repeat(50), torch.tensor([-8.0, 10.0]))
        )
        observer = self._observer(qscheme=QScheme.PER_TENSOR_ASYMM, tolerance=1e-10)
        _finish(observer, [values])
        # At this solution only the two extremes clip. Include all zero samples
        # in the asymmetric uniform-noise count, following its declared model.
        lam = torch.tensor(
            150 / (12 * (INT4.qmax - INT4.qmin) ** 2), dtype=torch.float64
        )
        system = torch.stack((1 + lam, -lam, -lam, 1 + lam)).reshape(2, 2)
        expected = torch.linalg.solve(
            system, torch.tensor([-8.0, 10.0], dtype=torch.float64)
        )
        self.assertLess(expected[0], -0.5)
        self.assertGreater(expected[1], 0.5)
        torch.testing.assert_close(
            observer.clip_min_val.squeeze(), expected[0], rtol=1e-9, atol=1e-9
        )
        torch.testing.assert_close(
            observer.clip_max_val.squeeze(), expected[1], rtol=1e-9, atol=1e-9
        )
        # The coupled off-diagonal terms move both bounds; independent endpoint
        # divisions would solve a different system.
        self.assertFalse(
            torch.allclose(
                expected, torch.tensor([-8.0, 10.0], dtype=torch.float64) / (1 + lam)
            )
        )

    def test_outlier_is_meaningfully_clipped_without_global_mse_claim(self):
        values = torch.cat((torch.tensor([-0.5, 0.5]).repeat(200), torch.tensor([8.0])))
        observer = _finish(self._observer(qscheme=QScheme.PER_TENSOR_SYMM), [values])
        self.assertLess(observer.clip_max_val.item(), 7.0)
        self.assertGreater(observer.clip_max_val.item(), 0.5)

    def test_asymmetric_constant_with_zero_mass_uses_noise_count(self):
        values = torch.cat((torch.zeros(1200), torch.tensor([3.0])))
        observer = _finish(
            self._observer(qscheme=QScheme.PER_TENSOR_ASYMM, tolerance=1e-10), [values]
        )
        expected = torch.tensor(
            3 / (1 + 1200 / (12.0 * (INT4.qmax - INT4.qmin) ** 2)), dtype=torch.float64
        )
        torch.testing.assert_close(
            observer.clip_max_val.squeeze(), expected, rtol=1e-9, atol=1e-9
        )
        self.assertEqual(observer.clip_min_val.item(), 0.0)

    def test_large_finite_range_derives_representable_affine_scale(self):
        values = torch.tensor([-3e38, 0.0, 3e38])
        for scheme in (QScheme.PER_TENSOR_SYMM, QScheme.PER_TENSOR_ASYMM):
            observer = _finish(self._observer(qscheme=scheme), [values])
            scale, zero_point = observer.compute_qparams()
            self.assertEqual(scale.dtype, torch.float32)
            self.assertTrue(torch.isfinite(scale).all())
            self.assertTrue((scale > 0).all())
            self.assertTrue(
                ((zero_point >= INT4.qmin) & (zero_point <= INT4.qmax)).all()
            )

    def test_solver_failures_are_diagnostic_and_pure(self):
        edges = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64)
        count = torch.tensor([1, 1], dtype=torch.int64)
        sums = torch.tensor([-0.5, 0.5], dtype=torch.float64)
        snapshots = [value.clone() for value in (edges, count, sums)]
        with self.assertRaisesRegex(RuntimeError, "converg"):
            solve_octav(
                edges,
                count,
                sums,
                torch.tensor(0),
                qmin=-8,
                qmax=7,
                symmetric=True,
                max_iters=1,
                tolerance=1e-12,
            )
        with self.assertRaisesRegex(ValueError, "counts|zero"):
            solve_octav(
                edges, count, sums, torch.tensor(3), qmin=-8, qmax=7, symmetric=False
            )
        with self.assertRaisesRegex(ValueError, "finite"):
            solve_octav(
                edges,
                count,
                sums * float("inf"),
                torch.tensor(0),
                qmin=-8,
                qmax=7,
                symmetric=True,
            )
        for value, snapshot in zip((edges, count, sums), snapshots):
            torch.testing.assert_close(value, snapshot, rtol=0, atol=0)

    def test_symmetric_zero_mass_does_not_add_rounding_noise(self):
        values = torch.tensor([-2.0, -0.75, -0.25, 0.25, 0.75, 2.0]).repeat(20)
        original = _finish(self._observer(qscheme=QScheme.PER_TENSOR_SYMM), [values])
        with_zeros = _finish(
            self._observer(qscheme=QScheme.PER_TENSOR_SYMM), [values, torch.zeros(1000)]
        )
        self.assertEqual(with_zeros.zero_count.item(), 1000)
        torch.testing.assert_close(
            with_zeros.clip_min_val, original.clip_min_val, rtol=1e-12, atol=1e-12
        )
        torch.testing.assert_close(
            with_zeros.clip_max_val, original.clip_max_val, rtol=1e-12, atol=1e-12
        )

    def test_degenerate_inputs_are_finite_and_iteration_parity_independent(self):
        for scheme in (QScheme.PER_TENSOR_SYMM, QScheme.PER_TENSOR_ASYMM):
            for values in (
                torch.zeros(12),
                torch.full((12,), 3.0),
                torch.full((12,), -3.0),
                torch.tensor([1.0, 1.25, 2.0]),
                torch.tensor([-1.0, -1.25, -2.0]),
                torch.tensor([1e-12, 2e-12, -1e-12]),
                torch.tensor([-1e30, 1e30]),
            ):
                with self.subTest(scheme=scheme, values=values):
                    states = []
                    for maximum in (99, 100):
                        observer = _finish(
                            self._observer(qscheme=scheme, max_iters=maximum), [values]
                        )
                        state = observer.derive_candidate()
                        self.assertTrue(torch.isfinite(state.scale).all())
                        self.assertTrue((state.scale > 0).all())
                        self.assertTrue(
                            (
                                (state.zero_point >= INT4.qmin)
                                & (state.zero_point <= INT4.qmax)
                            ).all()
                        )
                        states.append(state)
                    torch.testing.assert_close(
                        states[0].scale, states[1].scale, rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        states[0].zero_point, states[1].zero_point, rtol=0, atol=0
                    )

    def test_no_data_nonfinite_changed_replay_and_incomplete_are_errors(self):
        observer = self._observer()
        with self.assertRaisesRegex(RuntimeError, "step|explicit"):
            observer.collect(torch.ones(3))
        observer.begin_step("range")
        with self.assertRaisesRegex(ObserverNotReadyError, "data|range"):
            observer.end_step("range")
        for value in (float("nan"), float("inf"), -float("inf")):
            observer = self._observer()
            observer.begin_step("range")
            with self.assertRaisesRegex(RuntimeError, "finite"):
                observer.collect(torch.tensor([value]))
        observer = self._observer()
        observer.begin_step("range")
        observer.collect(torch.tensor([-1.0, 1.0]))
        observer.end_step("range")
        with self.assertRaises(RuntimeError):
            observer.derive_candidate()
        observer.begin_step("histogram")
        with self.assertRaisesRegex(RuntimeError, "range|outside|replay"):
            observer.collect(torch.tensor([-2.0, 1.0]))

    def test_policy_mutation_requires_fresh_collection(self):
        for key, value in (
            ("num_bins", 64),
            ("max_iters", 101),
            ("tolerance", 1e-5),
            ("histogram_chunk_size", 2),
        ):
            observer = _finish(
                self._observer(), [torch.tensor([-2.0, 0.0, 0.5, 1.0, 3.0])]
            )
            setattr(observer, key, value)
            with self.assertRaisesRegex(RuntimeError, "policy|reset|recalibrat"):
                observer.derive_candidate()

    def test_qscheme_axis_and_actual_affine_kernel(self):
        values = torch.tensor([[-2.0, 0.25, 1.0], [-0.5, 0.0, 3.0], [1.0, 0.5, 6.0]])
        cases = (
            (INT4, QScheme.PER_TENSOR_SYMM, None),
            (UINT4, QScheme.PER_TENSOR_ASYMM, None),
            (UINT8, QScheme.PER_CHANNEL_ASYMM, -1),
            (INT8, QScheme.PER_CHANNEL_SYMM, 0),
            (INT16, QScheme.PER_TENSOR_SYMM, None),
        )
        for dtype, scheme, axis in cases:
            with self.subTest(dtype=dtype, scheme=scheme, axis=axis):
                observer = MSEOCTAVObserver(
                    name="kernel",
                    dtype=dtype,
                    qscheme=scheme,
                    channel_axis=axis,
                    num_bins=32,
                )
                _finish(observer, [values])
                scale, zp = observer.compute_qparams()
                self.assertEqual(
                    scale.numel(), 1 if axis is None else values.shape[axis]
                )
                self.assertEqual(zp.dtype, torch.int32)
                self.assertTrue(torch.isfinite(scale).all() & (scale > 0).all())
                if axis is None:
                    expected = torch.fake_quantize_per_tensor_affine(
                        values, scale, zp, dtype.qmin, dtype.qmax
                    )
                else:
                    expected = torch.fake_quantize_per_channel_affine(
                        values, scale, zp, axis % values.ndim, dtype.qmin, dtype.qmax
                    )
                torch.testing.assert_close(
                    observer.fake_quant(values), expected, rtol=0, atol=0
                )

    def test_state_size_is_bounded_and_activation_graph_is_borrowed(self):
        observer = self._observer()
        values = torch.linspace(-2.0, 3.0, 10001, requires_grad=True)
        reference = weakref.ref(values)
        _finish(observer, [values])
        for name, value in observer.named_buffers():
            self.assertIsNone(value.grad_fn, name)
            self.assertFalse(value.requires_grad, name)
            self.assertLessEqual(value.numel(), 2 * observer.num_bins + 2, name)
        del values
        gc.collect()
        self.assertIsNone(reference())
        copied = copy.deepcopy(observer)
        torch.testing.assert_close(copied.hist_sum, observer.hist_sum, rtol=0, atol=0)
        observer.reset()
        self.assertEqual(observer.hist_sum.numel(), 0)
        self.assertEqual(observer.hist_count.numel(), 0)
