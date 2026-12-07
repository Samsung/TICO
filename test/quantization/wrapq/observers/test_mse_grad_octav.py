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

"""Independent numerical references for gradient-magnitude-weighted OCTAV."""

import copy
import gc
import unittest
import weakref
from typing import Any
from unittest.mock import patch

import torch

from tico.quantization.wrapq.calibration import run_calibration
from tico.quantization.wrapq.dtypes import INT16, INT4, INT8, UINT8
from tico.quantization.wrapq.lifecycle import enable_calibration
from tico.quantization.wrapq.observers.base import CollectionStep, Observation
from tico.quantization.wrapq.observers.minmax import MinMaxObserver
from tico.quantization.wrapq.observers.mse_grad_octav import MSEGradOCTAVObserver
from tico.quantization.wrapq.observers.mse_octav import MSEOCTAVObserver
from tico.quantization.wrapq.observers.octav_solver import solve_weighted_octav
from tico.quantization.wrapq.qscheme import QScheme
from tico.quantization.wrapq.wrappers.quant_module_base import (
    QuantModuleBase,
    RuntimeObservationSource,
)


class _WeightedSite(QuantModuleBase):
    def __init__(self, observer):
        super().__init__()
        self.obs = observer

    def _all_observers(self):
        return (self.obs,)

    def observation_sources(self):
        return (RuntimeObservationSource("act", self.obs, supports_grad=True),)

    def forward(self, x):
        return self._fq(x, self.obs, site="act")


def _finish(observer, samples):
    """Use the real execution/session contract and an explicit sum-reduced loss."""
    model = _WeightedSite(observer)
    enable_calibration(model)
    run_calibration(
        model,
        data_factory=lambda: iter(samples),
        forward_fn=lambda prepared, sample: prepared(sample[0]),
        loss_fn=lambda output, sample: (output.double() * sample[1].double()).sum(),
    )
    return observer


def _ordinary(observer, values):
    for step in observer.collection_steps():
        observer.begin_step(step)
        observer.collect(values)
        observer.end_step(step)
    return observer


def _reference(values, gradients, edges):
    """Scalar Python accumulation independent of bucketize/scatter code."""
    mass = [0.0] * (edges.numel() - 1)
    moment = [0.0] * len(mass)
    zero = 0.0
    for value, gradient in zip(
        values.double().flatten().tolist(), gradients.double().flatten().tolist()
    ):
        weight = abs(gradient)
        if value == 0:
            zero += weight
        for index in range(len(mass)):
            if edges[index] <= value and (
                value < edges[index + 1] or index == len(mass) - 1
            ):
                mass[index] += weight
                moment[index] += value * weight
                break
        else:
            raise AssertionError("reference activation outside fixed range")
    return (
        torch.tensor(mass, dtype=torch.float64),
        torch.tensor(moment, dtype=torch.float64),
        zero,
    )


class MSEGradOCTAVObserverTest(unittest.TestCase):
    def _observer(self, **kwargs):
        return MSEGradOCTAVObserver(
            name="weighted", dtype=INT4, num_bins=32, experimental=True, **kwargs
        )

    def test_experimental_opt_in_per_tensor_and_declared_plan(self):
        invalid_values: tuple[Any, ...] = (False, None, 1, "true")
        for value in invalid_values:
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "experimental"):
                    MSEGradOCTAVObserver(name="bad", experimental=value)
        with self.assertRaisesRegex(ValueError, "experimental"):
            MSEGradOCTAVObserver(name="bad")
        for scheme in (QScheme.PER_CHANNEL_SYMM, QScheme.PER_CHANNEL_ASYMM):
            with self.assertRaisesRegex(ValueError, "per.tensor|per.channel"):
                self._observer(qscheme=scheme, channel_axis=0)
        self.assertEqual(
            self._observer().collection_steps(),
            (
                CollectionStep("range"),
                CollectionStep("gradient_histogram", requires_grad=True),
            ),
        )
        self.assertFalse(self._observer().supports_attention_mask)

    def test_actual_weighted_mass_moments_and_abs_gradient(self):
        values = torch.tensor(
            [-4.0, -3.0, -2.75, -1.0, 0.0, 0.0, 0.25, 1.0, 2.0, 4.0],
            dtype=torch.float64,
        )
        gradients = torch.tensor(
            [0.25, -1.0, 1.5, -2.0, 4.0, -0.5, 3.0, -0.25, 0.0, 2.0],
            dtype=torch.float64,
        )
        observer = _finish(
            self._observer(histogram_chunk_size=3), [(values, gradients)]
        )
        mass, moment, zero = _reference(values, gradients, observer.hist_edges[0])
        torch.testing.assert_close(observer.hist_count[0], mass, rtol=0, atol=0)
        torch.testing.assert_close(observer.hist_sum[0], moment, rtol=0, atol=0)
        self.assertEqual(observer.zero_count.item(), zero)
        for buffer in (observer.hist_count, observer.hist_sum, observer.zero_count):
            self.assertEqual(buffer.dtype, torch.float64)
        centres = (observer.hist_edges[0, :-1] + observer.hist_edges[0, 1:]) / 2
        self.assertFalse(torch.equal(moment, centres * mass))
        self.assertNotEqual(mass.sum().item(), gradients.square().sum().item())

    def test_low_precision_weighted_products_promote_before_multiplication(self):
        values = torch.tensor([-50000.0, 0.0, 10000.0, 50000.0], dtype=torch.float16)
        gradients = torch.tensor(
            [30000.0, -60000.0, 40000.0, -50000.0], dtype=torch.float16
        )
        observer = _finish(
            self._observer(histogram_chunk_size=1), [(values, gradients)]
        )
        mass, moment, zero = _reference(values, gradients, observer.hist_edges[0])
        torch.testing.assert_close(observer.hist_count[0], mass, rtol=0, atol=0)
        torch.testing.assert_close(observer.hist_sum[0], moment, rtol=0, atol=0)
        self.assertEqual(observer.zero_count.item(), zero)
        self.assertTrue(torch.isfinite(observer.hist_sum).all())
        self.assertGreater(
            observer.hist_sum.abs().max().item(), torch.finfo(torch.float16).max
        )

    def test_unit_weights_reproduce_ordinary_octav(self):
        values = torch.cat(
            (torch.tensor([-0.5, 0.0, 0.5]).repeat(100), torch.tensor([-8.0, 10.0]))
        )
        for scheme in (QScheme.PER_TENSOR_SYMM, QScheme.PER_TENSOR_ASYMM):
            with self.subTest(scheme=scheme):
                weighted = _finish(
                    self._observer(qscheme=scheme), [(values, torch.ones_like(values))]
                )
                plain = _ordinary(
                    MSEOCTAVObserver(
                        name="plain", dtype=INT4, num_bins=32, qscheme=scheme
                    ),
                    values,
                )
                torch.testing.assert_close(
                    weighted.hist_count, plain.hist_count.double(), rtol=0, atol=0
                )
                torch.testing.assert_close(
                    weighted.hist_sum, plain.hist_sum, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    weighted.clip_min_val, plain.clip_min_val, rtol=1e-12, atol=1e-12
                )
                torch.testing.assert_close(
                    weighted.clip_max_val, plain.clip_max_val, rtol=1e-12, atol=1e-12
                )
                torch.testing.assert_close(
                    weighted.derive_candidate().scale,
                    plain.derive_candidate().scale,
                    rtol=0,
                    atol=0,
                )

    def test_global_weight_scaling_including_tiny_and_large_mass_preserves_grid(self):
        values = torch.cat(
            (torch.tensor([-0.5, 0.0, 0.5]).repeat(100), torch.tensor([-8.0, 10.0]))
        ).double()
        weights = (
            torch.arange(1, values.numel() + 1, dtype=torch.float64) / values.numel()
        )
        for scheme in (QScheme.PER_TENSOR_SYMM, QScheme.PER_TENSOR_ASYMM):
            baseline = _finish(
                self._observer(qscheme=scheme, tolerance=1e-10), [(values, weights)]
            )
            for multiplier in (1e-200, 1e200, 13.0):
                with self.subTest(scheme=scheme, multiplier=multiplier):
                    changed = _finish(
                        self._observer(qscheme=scheme, tolerance=1e-10),
                        [(values, weights * multiplier)],
                    )
                    torch.testing.assert_close(
                        changed.clip_min_val,
                        baseline.clip_min_val,
                        rtol=1e-9,
                        atol=1e-9,
                    )
                    torch.testing.assert_close(
                        changed.clip_max_val,
                        baseline.clip_max_val,
                        rtol=1e-9,
                        atol=1e-9,
                    )
                    torch.testing.assert_close(
                        changed.derive_candidate().scale,
                        baseline.derive_candidate().scale,
                        rtol=1e-6,
                        atol=0,
                    )
                    torch.testing.assert_close(
                        changed.derive_candidate().zero_point,
                        baseline.derive_candidate().zero_point,
                        rtol=0,
                        atol=0,
                    )

    def test_uneven_batches_and_noncontiguous_inputs_accumulate_same_objective(self):
        values = torch.tensor(
            [[-2.0, 0.0, 0.5, 8.0], [-1.0, 0.25, 0.75, 9.0]], dtype=torch.float64
        ).T
        weights = torch.tensor(
            [[0.25, 0.5, -1.0, 2.0], [-3.0, 0.0, 0.75, -0.25]], dtype=torch.float64
        ).T
        self.assertFalse(values.is_contiguous())
        baseline = _finish(self._observer(histogram_chunk_size=1), [(values, weights)])
        split = _finish(
            self._observer(histogram_chunk_size=7),
            [
                (values[:1], weights[:1]),
                (values[1:3], weights[1:3]),
                (values[3:], weights[3:]),
            ],
        )
        for key in (
            "hist_count",
            "hist_sum",
            "zero_count",
            "clip_min_val",
            "clip_max_val",
        ):
            torch.testing.assert_close(
                getattr(split, key), getattr(baseline, key), rtol=1e-12, atol=1e-12
            )
        torch.testing.assert_close(
            split.derive_candidate().scale,
            baseline.derive_candidate().scale,
            rtol=0,
            atol=0,
        )

    def test_weighted_symmetric_fixed_point_matches_independent_reference(self):
        values = torch.cat(
            (torch.tensor([-0.5, 0.5]).repeat(200), torch.tensor([-8.0]))
        ).double()
        weights = torch.cat((torch.full((400,), 2.0), torch.tensor([0.25]))).double()
        observer = _finish(
            self._observer(qscheme=QScheme.PER_TENSOR_SYMM, tolerance=1e-10),
            [(values, weights)],
        )
        ratio = -INT4.qmin / INT4.qmax
        expected = 0.25 * ratio * 8 / (0.25 * ratio**2 + 800 / (12 * INT4.qmax**2))
        self.assertGreater(expected, 0.5)
        torch.testing.assert_close(
            observer.clip_max_val.squeeze(),
            torch.tensor(expected, dtype=torch.float64),
            rtol=1e-9,
            atol=1e-9,
        )

    def test_weighted_asymmetric_coupled_system_uses_exact_zero_mass(self):
        values = torch.cat(
            (torch.tensor([-0.5, 0.0, 0.5]).repeat(50), torch.tensor([-8.0, 10.0]))
        ).double()
        weights = torch.cat(
            (torch.tensor([2.0, 3.0, 4.0]).repeat(50), torch.tensor([0.5, 2.0]))
        ).double()
        observer = _finish(
            self._observer(qscheme=QScheme.PER_TENSOR_ASYMM, tolerance=1e-10),
            [(values, weights)],
        )
        lam = 450 / (12 * (INT4.qmax - INT4.qmin) ** 2)
        matrix = torch.tensor([[0.5 + lam, -lam], [-lam, 2 + lam]], dtype=torch.float64)
        expected = torch.linalg.solve(
            matrix, torch.tensor([-4.0, 20.0], dtype=torch.float64)
        )
        self.assertLess(expected[0].item(), -0.5)
        self.assertGreater(expected[1].item(), 0.5)
        torch.testing.assert_close(
            observer.clip_min_val.squeeze(), expected[0], rtol=1e-9, atol=1e-9
        )
        torch.testing.assert_close(
            observer.clip_max_val.squeeze(), expected[1], rtol=1e-9, atol=1e-9
        )
        self.assertEqual(observer.zero_count.item(), 150.0)

    def test_zero_gradient_mass_warns_and_uses_deterministic_full_range(self):
        values = torch.tensor([-3.0, 0.0, 0.25, 8.0])
        for scheme in (QScheme.PER_TENSOR_SYMM, QScheme.PER_TENSOR_ASYMM):
            with self.subTest(scheme=scheme):
                with self.assertWarnsRegex(RuntimeWarning, "zero.*mass|zero.*gradient"):
                    weighted = _finish(
                        self._observer(qscheme=scheme),
                        [(values, torch.zeros_like(values))],
                    )
                baseline = MinMaxObserver(name="minmax", dtype=INT4, qscheme=scheme)
                baseline.collect(values)
                baseline_state = baseline.derive_candidate()
                assert baseline_state.scale is not None
                assert baseline_state.zero_point is not None
                torch.testing.assert_close(
                    weighted.derive_candidate().scale.reshape(-1),
                    baseline_state.scale.reshape(-1),
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    weighted.derive_candidate().zero_point.reshape(-1),
                    baseline_state.zero_point.reshape(-1),
                    rtol=0,
                    atol=0,
                )
                self.assertEqual(weighted.hist_count.sum().item(), 0.0)

    def test_constant_sparse_zero_and_affine_policies_are_finite(self):
        for dtype, scheme in (
            (UINT8, QScheme.PER_TENSOR_ASYMM),
            (INT16, QScheme.PER_TENSOR_SYMM),
            (INT16, QScheme.PER_TENSOR_ASYMM),
            (INT8, QScheme.PER_TENSOR_SYMM),
        ):
            for values in (
                torch.zeros(4),
                torch.full((4,), 3.0),
                torch.full((4,), -3.0),
                torch.tensor([-2.0, 0.0, 0.5, 8.0]),
            ):
                with self.subTest(dtype=dtype, scheme=scheme, values=values):
                    weights = torch.zeros_like(values)
                    weights[-1] = 0.25
                    observer = MSEGradOCTAVObserver(
                        name="grid",
                        dtype=dtype,
                        qscheme=scheme,
                        num_bins=32,
                        experimental=True,
                    )
                    _finish(observer, [(values, weights)])
                    state = observer.derive_candidate()
                    assert state.scale is not None and state.zero_point is not None
                    self.assertEqual(state.scale.numel(), 1)
                    self.assertEqual(state.scale.dtype, torch.float32)
                    self.assertEqual(state.zero_point.dtype, torch.int32)
                    self.assertTrue(
                        torch.isfinite(state.scale).all() & (state.scale > 0).all()
                    )
                    self.assertTrue(
                        (
                            (state.zero_point >= dtype.qmin)
                            & (state.zero_point <= dtype.qmax)
                        ).all()
                    )

    def test_large_exact_zero_mass_does_not_erase_small_nonzero_mass(self):
        values = torch.tensor([0.0, 1e-10, 1.0], dtype=torch.float64)
        gradients = torch.tensor([1e100, 1.0, 0.0], dtype=torch.float64)
        observer = _finish(
            self._observer(qscheme=QScheme.PER_TENSOR_SYMM), [(values, gradients)]
        )
        self.assertEqual(observer.hist_nonzero_mass.sum().item(), 1.0)
        self.assertEqual(observer.zero_count.item(), 1e100)
        torch.testing.assert_close(
            observer.clip_max_val.squeeze(), values[1], rtol=1e-12, atol=0
        )

    def test_extreme_exact_zero_mass_preserves_symmetric_objective_and_diagnoses_asymmetric_limit(
        self,
    ):
        values = torch.tensor([0.0, 1.0], dtype=torch.float64)
        gradients = torch.tensor([1e300, 1e-300], dtype=torch.float64)
        symmetric = _finish(
            self._observer(qscheme=QScheme.PER_TENSOR_SYMM), [(values, gradients)]
        )
        self.assertEqual(symmetric.clip_max_val.item(), 1.0)
        self.assertEqual(symmetric.hist_nonzero_mass.sum().item(), 1e-300)
        with self.assertRaisesRegex(RuntimeError, "dynamic range|capacity"):
            _finish(
                self._observer(qscheme=QScheme.PER_TENSOR_ASYMM), [(values, gradients)]
            )

    def test_many_zero_and_nonzero_weights_share_one_bin_without_false_corruption(self):
        generator = torch.Generator().manual_seed(40)
        values = torch.tensor([0.0, 0.01], dtype=torch.float64).repeat(5000)
        values = torch.cat((values, values.new_tensor([1.0])))
        weights = torch.rand(values.shape, dtype=torch.float64, generator=generator)
        for scheme in (QScheme.PER_TENSOR_SYMM, QScheme.PER_TENSOR_ASYMM):
            with self.subTest(scheme=scheme):
                observer = _finish(self._observer(qscheme=scheme), [(values, weights)])
                zero_bin = int(
                    torch.bucketize(
                        values.new_zeros(()), observer.hist_edges[0, 1:-1], right=True
                    )
                )
                nonzero_bin = int(
                    torch.bucketize(
                        values.new_tensor(0.01),
                        observer.hist_edges[0, 1:-1],
                        right=True,
                    )
                )
                self.assertEqual(zero_bin, nonzero_bin)
                # Canonical totals use one addition of independently accumulated
                # zero and nonzero mass, avoiding contradictory reduction orders.
                expected = observer.hist_nonzero_mass.clone()
                expected[0, zero_bin] += observer.zero_count[0]
                torch.testing.assert_close(
                    observer.hist_count, expected, rtol=0, atol=0
                )
                self.assertEqual(observer.hist_sample_count.dtype, torch.int64)
                self.assertEqual(
                    observer.hist_sample_count.sum().item(), values.numel()
                )
                self.assertTrue(torch.isfinite(observer.derive_candidate().scale).all())

    def test_long_constant_edge_reduction_respects_fp64_accumulation_error_bound(self):
        generator = torch.Generator().manual_seed(0)
        count = 100000
        values = torch.full((count,), 0.1, dtype=torch.float64)
        weights = torch.rand(count, dtype=torch.float64, generator=generator)
        for scheme in (QScheme.PER_TENSOR_SYMM, QScheme.PER_TENSOR_ASYMM):
            with self.subTest(scheme=scheme):
                observer = _finish(self._observer(qscheme=scheme), [(values, weights)])
                self.assertEqual(observer.hist_sample_count.sum().item(), count)
                # A gamma_n bound covers the weighted-product and two positive
                # reductions; this tolerance scales with actual reduction size.
                epsilon = torch.finfo(torch.float64).eps
                gamma = (count + 1) * epsilon / (1 - (count + 1) * epsilon)
                torch.testing.assert_close(
                    observer.clip_max_val.squeeze(), values[0], rtol=4 * gamma, atol=0
                )

    def test_finite_operands_with_unrepresentable_weighted_products_are_explicit_errors(
        self,
    ):
        for activation, gradient, message in (
            (1e-300, 1e-300, "underflow|capacity"),
            (1e200, 1e200, "nonfinite|overflow"),
        ):
            with self.subTest(activation=activation, gradient=gradient):
                observer = self._observer()
                model = _WeightedSite(observer)
                enable_calibration(model)
                values = torch.tensor([activation], dtype=torch.float64)
                weights = torch.tensor([gradient], dtype=torch.float64)
                # Zero forward loss with a finite prescribed gradient isolates
                # histogram product capacity from scalar-loss overflow checks.
                with self.assertRaisesRegex(RuntimeError, message):
                    run_calibration(
                        model,
                        data_factory=lambda: iter([(values, weights)]),
                        forward_fn=lambda prepared, sample: prepared(sample[0]),
                        loss_fn=lambda output, sample: (
                            (output - sample[0]) * sample[1]
                        ).sum(),
                    )

    def test_weighted_solver_rejects_invalid_statistics_without_mutation(self):
        edges = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64)
        mass = torch.tensor([0.5, 1.25], dtype=torch.float64)
        sums = torch.tensor([-0.25, 0.625], dtype=torch.float64)
        zero = torch.tensor(0.0, dtype=torch.float64)
        saved = [value.clone() for value in (edges, mass, sums, zero)]
        with self.assertRaisesRegex(RuntimeError, "converg"):
            solve_weighted_octav(
                edges,
                mass,
                sums,
                zero,
                qmin=-8,
                qmax=7,
                symmetric=True,
                max_iters=1,
                tolerance=1e-12,
            )
        invalid = (
            (edges, mass[:1], sums, zero),
            (edges, mass * float("nan"), sums, zero),
            (edges, -mass, sums, zero),
            (edges, mass, sums, zero.new_tensor(4.0)),
            (edges, mass, sums * float("inf"), zero),
            (edges, mass, sums.new_tensor([-100.0, 100.0]), zero),
        )
        for arguments in invalid:
            with self.subTest(arguments=arguments):
                with self.assertRaises((ValueError, RuntimeError)):
                    solve_weighted_octav(*arguments, qmin=-8, qmax=7, symmetric=True)
        for accumulation_count in (
            torch.ones(2, dtype=torch.float64),
            torch.tensor([-1, 1], dtype=torch.int64),
            torch.ones(3, dtype=torch.int64),
            torch.tensor([0, 1], dtype=torch.int64),
        ):
            with self.subTest(accumulation_count=accumulation_count):
                with self.assertRaisesRegex(ValueError, "accumulation counts"):
                    solve_weighted_octav(
                        edges,
                        mass,
                        sums,
                        zero,
                        qmin=-8,
                        qmax=7,
                        symmetric=True,
                        accumulation_count=accumulation_count,
                    )
        for tensor, original in zip((edges, mass, sums, zero), saved):
            torch.testing.assert_close(tensor, original, rtol=0, atol=0)

    def test_payload_validation_rejects_missing_shape_and_nonfinite_gradients(self):
        observer = self._observer()
        values = torch.tensor([-1.0, 0.0, 1.0])
        observer.begin_step("range")
        observer.collect(values)
        observer.end_step("range")
        # Exercise the statistics hook's own corruption checks independently of
        # the runner, which never delivers malformed activation/gradient pairs.
        with patch.object(
            observer, "_active_collection_step", observer.collection_steps()[1]
        ):
            for gradient, message in (
                (None, "gradient"),
                (torch.ones(2), "shape"),
                (torch.tensor([1.0, float("nan"), 1.0]), "finite"),
                (torch.tensor([1.0, float("inf"), 1.0]), "finite"),
            ):
                with self.subTest(gradient=gradient):
                    with self.assertRaisesRegex(RuntimeError, message):
                        observer._observe(Observation(values, {}, gradient=gradient))

    def test_weighted_fp64_storage_survives_dtype_moves_and_reset(self):
        values = torch.tensor([2**24 + 1, 2**24 + 2, 2**24 + 3], dtype=torch.float64)
        weights = torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64)
        observer = _finish(self._observer(histogram_chunk_size=1), [(values, weights)])
        snapshots = {
            name: value.clone()
            for name, value in observer.named_buffers()
            if name
            in (
                "hist_count",
                "hist_sum",
                "zero_count",
                "hist_nonzero_mass",
                "min_val",
                "max_val",
            )
        }
        for method in ("half", "bfloat16", "float", "double"):
            getattr(observer, method)()
            for name, snapshot in snapshots.items():
                self.assertEqual(getattr(observer, name).dtype, torch.float64)
                torch.testing.assert_close(
                    getattr(observer, name), snapshot, rtol=0, atol=0
                )
        sample_count = observer.hist_sample_count.clone()
        for method in ("half", "bfloat16", "float", "double"):
            getattr(observer, method)()
            self.assertEqual(observer.hist_sample_count.dtype, torch.int64)
            torch.testing.assert_close(
                observer.hist_sample_count, sample_count, rtol=0, atol=0
            )
        observer.reset()
        for name in ("hist_count", "hist_sum", "zero_count"):
            self.assertEqual(getattr(observer, name).dtype, torch.float64)
            self.assertEqual(getattr(observer, name).numel(), 0)

        self.assertEqual(observer.hist_sample_count.dtype, torch.int64)
        self.assertEqual(observer.hist_sample_count.numel(), 0)

    def test_buffers_are_graph_free_bounded_and_frozen_state_round_trips(self):
        values = torch.linspace(-2, 3, 1001, requires_grad=True)
        weights = torch.linspace(0.25, 2, values.numel())
        reference = weakref.ref(values)
        observer = _finish(self._observer(), [(values, weights)])
        for name, value in observer.named_buffers():
            self.assertFalse(value.requires_grad, name)
            self.assertIsNone(value.grad_fn, name)
            self.assertLessEqual(value.numel(), 2 * observer.num_bins + 2, name)
        del values
        gc.collect()
        self.assertIsNone(reference())
        state = observer.derive_candidate()
        observer.install_candidate(state)
        loaded = self._observer()
        loaded.load_state_dict(copy.deepcopy(observer.state_dict()))
        torch.testing.assert_close(
            loaded.require_frozen().scale,
            observer.require_frozen().scale,
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            loaded.require_frozen().zero_point,
            observer.require_frozen().zero_point,
            rtol=0,
            atol=0,
        )
        restored_unfrozen = self._observer()
        observer.reset()
        _finish(observer, [(torch.tensor([-1.0, 0.5, 3.0]), torch.ones(3))])
        restored_unfrozen.load_state_dict(copy.deepcopy(observer.state_dict()))
        with self.assertRaisesRegex(RuntimeError, "recalibrat|fresh"):
            restored_unfrozen.derive_candidate()


if __name__ == "__main__":
    unittest.main()
