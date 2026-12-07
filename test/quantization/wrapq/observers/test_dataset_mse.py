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

"""Independent finite-grid references for dataset-wide affine calibration."""

import copy
import gc
import unittest
import weakref
from unittest import mock

import torch

from tico.quantization.wrapq.dtypes import DType, INT16, INT8, UINT4, UINT8
from tico.quantization.wrapq.observers.base import (
    CollectionStep,
    FrozenObserverState,
    ObserverNotReadyError,
)
from tico.quantization.wrapq.observers.dataset_mse import DatasetMSEObserver
from tico.quantization.wrapq.qscheme import QScheme


def _rows(values, axis):
    if axis is None:
        return values.reshape(-1, 1)
    return values.movedim(axis, -1).reshape(-1, values.shape[axis])


def _reference_grid(lower, upper, dtype, scheme):
    """Independent transcription of the affine grid's documented numeric policy.

    Deliberately do not call DatasetMSEObserver or AffineObserverBase helpers.
    Each interval is derived separately, so a candidate dimension can never
    influence the per-tensor near-degenerate branch.
    """
    if scheme.is_symmetric():
        scale = (torch.maximum(lower.abs(), upper.abs()) / dtype.qmax).clamp(min=1e-8)
        return scale, torch.zeros_like(scale, dtype=torch.int)
    width = upper - lower
    if not scheme.is_per_channel() and bool((width.abs() < 1e-8).all()):
        if torch.allclose(lower, torch.zeros_like(lower)):
            return torch.ones_like(lower), torch.zeros_like(lower, dtype=torch.int)
        if bool((lower > 0).all()):
            return lower.clamp(min=1e-8), torch.zeros_like(lower, dtype=torch.int)
        return lower.abs().clamp(min=1e-8), torch.full_like(
            lower, dtype.qmax, dtype=torch.int
        )
    width = torch.where(lower > 0, upper, width)
    width = torch.where(upper < 0, -lower, width)
    scale = (width / (dtype.qmax - dtype.qmin)).clamp(min=1e-8)
    zp = (dtype.qmin - lower / scale).round().clamp(dtype.qmin, dtype.qmax)
    return scale, zp.to(torch.int)


def _fake_quant(values, scale, zp, dtype, axis):
    if axis is None:
        return torch.fake_quantize_per_tensor_affine(
            values, scale, zp, dtype.qmin, dtype.qmax
        )
    return torch.fake_quantize_per_channel_affine(
        values, scale, zp, axis % values.ndim, dtype.qmin, dtype.qmax
    )


def _reference(values, dtype=UINT4, scheme=QScheme.PER_TENSOR_ASYMM, axis=None, grid=8):
    """Enumerate all bounds independently and score unchunked PyTorch fake quant."""
    rows = _rows(values.float(), axis)
    raw_min, raw_max = rows.amin(0), rows.amax(0)
    anchored_min, anchored_max = raw_min.clamp(max=0), raw_max.clamp(min=0)
    if scheme.is_symmetric():
        base = torch.maximum(anchored_min.abs(), anchored_max.abs()).clamp(min=1e-12)
        base = base / dtype.qmax
    else:
        base = (anchored_max - anchored_min).clamp(min=1e-12)
        base = base / (dtype.qmax - dtype.qmin)
    lowers, uppers = [raw_min], [raw_max]
    for j in range(1, grid + 1):
        scale = base * (torch.tensor(float(j)) / grid)
        if scheme.is_symmetric():
            lower, upper = -dtype.qmax * scale, dtype.qmax * scale
        else:
            zp = (
                (dtype.qmin - anchored_min / scale)
                .round()
                .clamp(dtype.qmin, dtype.qmax)
            )
            lower, upper = (dtype.qmin - zp) * scale, (dtype.qmax - zp) * scale
        lowers.append(lower)
        uppers.append(upper)
    scales, zps, errors = [], [], []
    for lower, upper in zip(lowers, uppers):
        scale, zp = _reference_grid(lower, upper, dtype, scheme)
        reconstructed = _fake_quant(values, scale, zp, dtype, axis)
        residual = values.double() - reconstructed.double()
        errors.append(_rows(residual.square(), axis).sum(0))
        scales.append(scale)
        zps.append(zp)
    return tuple(
        torch.stack(parts, dim=1) for parts in (lowers, uppers, scales, zps, errors)
    )


def _finish(observer, batches):
    for step in observer.collection_steps():
        observer.begin_step(step)
        for values in batches:
            observer.collect(values)
        observer.end_step(step)
    return observer


def _uneven_batches():
    # The 400 central values deserve 400 times the weight of the single outlier.
    return torch.tensor([0.3, 0.45, 0.8, 1.1]).repeat(100), torch.tensor([8.0])


class DatasetMSEObserverTest(unittest.TestCase):
    def _observer(self, **kwargs):
        return DatasetMSEObserver(name="activation", dtype=UINT4, num_grid=8, **kwargs)

    def test_small_public_settings_and_collection_plan(self):
        observer = DatasetMSEObserver(name="default")
        self.assertEqual(observer.num_grid, 80)
        self.assertEqual(observer.search_chunk_size, 1 << 20)
        self.assertEqual(
            observer.collection_steps(),
            (CollectionStep("range"), CollectionStep("candidate_error")),
        )
        for kwargs, field in (
            ({"num_grid": 1}, "num_grid"),
            ({"search_chunk_size": 0}, "search_chunk_size"),
            ({"num_grid": 2.5}, "num_grid"),
            ({"num_grid": True}, "num_grid"),
            ({"search_chunk_size": 1.5}, "search_chunk_size"),
            ({"search_chunk_size": True}, "search_chunk_size"),
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, field):
                    DatasetMSEObserver(name="bad", **kwargs)
        with self.assertRaises(TypeError):
            # The unsupported keyword is the behavior under test.
            DatasetMSEObserver(  # type: ignore[call-arg]  # pylint: disable=unexpected-keyword-arg
                name="bad", alternating_search=True
            )

    def test_bruteforce_bounds_grid_sse_and_frozen_error(self):
        cases = (
            (UINT4, QScheme.PER_TENSOR_ASYMM, None),
            (UINT8, QScheme.PER_CHANNEL_ASYMM, -1),
            (INT16, QScheme.PER_TENSOR_SYMM, None),
            (INT8, QScheme.PER_CHANNEL_SYMM, 1),
            (INT8, QScheme.PER_TENSOR_ASYMM, None),
        )
        values = torch.tensor(
            [[-2.0, 0.3], [-0.7, 0.45], [0.0, 0.8], [0.8, 1.1], [5.0, 8.0]]
        )
        for dtype, scheme, axis in cases:
            with self.subTest(dtype=dtype, scheme=scheme):
                observer = DatasetMSEObserver(
                    name="reference",
                    dtype=dtype,
                    qscheme=scheme,
                    channel_axis=axis,
                    num_grid=8,
                )
                _finish(observer, [values[:1], values[1:]])
                lower, upper, scales, zps, errors = _reference(
                    values, dtype, scheme, axis
                )
                torch.testing.assert_close(
                    observer.candidate_min, lower, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    observer.candidate_max, upper, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    observer.candidate_scale, scales, rtol=0, atol=0
                )
                torch.testing.assert_close(observer.candidate_zp, zps, rtol=0, atol=0)
                torch.testing.assert_close(
                    observer.candidate_sse, errors, rtol=1e-12, atol=1e-12
                )
                expected_index = errors.argmin(1, keepdim=True)
                torch.testing.assert_close(
                    observer.clip_min_val, lower.gather(1, expected_index).squeeze(1)
                )
                torch.testing.assert_close(
                    observer.clip_max_val, upper.gather(1, expected_index).squeeze(1)
                )
                # Hooks finish statistics; only explicit finalization installs qparams.
                self.assertFalse(observer.has_qparams)
                self.assertIsNone(observer.frozen_state)
                scale, zp = observer.compute_qparams()
                torch.testing.assert_close(
                    scale, scales.gather(1, expected_index).squeeze(1), rtol=0, atol=0
                )
                torch.testing.assert_close(
                    zp, zps.gather(1, expected_index).squeeze(1), rtol=0, atol=0
                )
                frozen_error = _rows(
                    (values.double() - observer.fake_quant(values).double()).square(),
                    axis,
                ).sum(0)
                torch.testing.assert_close(
                    frozen_error, errors.min(1).values, rtol=1e-12, atol=1e-12
                )
                self.assertTrue(bool((frozen_error <= errors[:, 0]).all()))

    def test_elements_have_equal_weight_not_observation_means(self):
        central, outlier = _uneven_batches()
        values = torch.cat((central, outlier))
        observer = _finish(self._observer(), [central, outlier])
        _, _, scales, zps, errors = _reference(values)
        wrongly_weighted = []
        for scale, zp in zip(scales.T, zps.T):
            wrongly_weighted.append(
                sum(
                    (
                        batch.double()
                        - _fake_quant(batch, scale, zp, UINT4, None).double()
                    )
                    .square()
                    .mean()
                    for batch in (central, outlier)
                )
            )
        self.assertEqual(int(errors.argmin()), 6)
        self.assertEqual(int(torch.stack(wrongly_weighted).argmin()), 0)
        self.assertEqual(int(observer.candidate_sse.argmin()), 6)
        self.assertEqual(observer.element_count.tolist(), [401])
        torch.testing.assert_close(
            observer.candidate_sse, errors, rtol=1e-12, atol=1e-12
        )
        self.assertLess(float(errors[0, 6]), float(errors[0, 0]))

    def test_partition_and_observation_order_preserve_candidates_and_objective(self):
        values = torch.cat(_uneven_batches())
        partitions = (
            [values],
            [values[:1], values[1:379], values[379:400], values[400:]],
            [values[400:], values[379:400], values[1:379], values[:1]],
        )
        observers = [
            _finish(self._observer(search_chunk_size=13), parts) for parts in partitions
        ]
        for observer in observers[1:]:
            for name in (
                "candidate_min",
                "candidate_max",
                "candidate_scale",
                "candidate_zp",
                "element_count",
            ):
                torch.testing.assert_close(
                    getattr(observer, name), getattr(observers[0], name), rtol=0, atol=0
                )
            torch.testing.assert_close(
                observer.candidate_sse,
                observers[0].candidate_sse,
                rtol=1e-12,
                atol=1e-12,
            )
            self.assertEqual(int(observer.candidate_sse.argmin()), 6)

    def test_per_channel_winners_and_fixed_range_during_error_pass(self):
        values = torch.cat(_uneven_batches())
        values = torch.stack((values, torch.ones_like(values)), dim=1)
        observer = self._observer(qscheme=QScheme.PER_CHANNEL_ASYMM, channel_axis=-1)
        observer.begin_step("range")
        observer.collect(values[:400])
        self.assertEqual(observer.candidate_min.numel(), 0)
        observer.collect(values[400:])
        observer.end_step("range")
        names = (
            "min_val",
            "max_val",
            "candidate_min",
            "candidate_max",
            "candidate_scale",
            "candidate_zp",
        )
        fixed = {name: getattr(observer, name).clone() for name in names}
        observer.begin_step("candidate_error")
        for batch in (values[400:], values[:400]):
            observer.collect(batch)
            for name in names:
                torch.testing.assert_close(
                    getattr(observer, name), fixed[name], rtol=0, atol=0
                )
        observer.end_step("candidate_error")
        self.assertEqual(observer.candidate_sse.argmin(1).tolist(), [6, 0])
        self.assertEqual(observer.element_count.tolist(), [401, 401])
        _, _, _, _, expected = _reference(
            values, scheme=QScheme.PER_CHANNEL_ASYMM, axis=-1
        )
        torch.testing.assert_close(
            observer.candidate_sse, expected, rtol=1e-12, atol=1e-12
        )

    def test_constant_one_sided_and_near_degenerate_ranges_keep_baseline(self):
        cases = (
            torch.zeros(5),
            torch.full((5,), 0.25),
            torch.full((5,), -0.25),
            torch.tensor([1.0, 1.3, 2.0]),
            torch.tensor([-2.0, -1.3, -1.0]),
            torch.tensor([0.0, 1e-8, 9e-9, 9e-9]),
            torch.tensor([-64.0, 75.0, 10.0, 10.0]) * 1e-8,
        )
        for values in cases:
            with self.subTest(values=values):
                observer = _finish(self._observer(), [values])
                lower, upper, _, _, errors = _reference(values)
                torch.testing.assert_close(
                    observer.candidate_sse, errors, rtol=1e-12, atol=1e-24
                )
                # Candidate zero preserves the raw range, even when alpha=1 differs.
                torch.testing.assert_close(
                    observer.candidate_min[:, 0], values.min().reshape(1)
                )
                torch.testing.assert_close(
                    observer.candidate_max[:, 0], values.max().reshape(1)
                )
                best = errors.argmin(1, keepdim=True)
                torch.testing.assert_close(
                    observer.clip_min_val, lower.gather(1, best).squeeze(1)
                )
                torch.testing.assert_close(
                    observer.clip_max_val, upper.gather(1, best).squeeze(1)
                )
                scale, _ = observer.compute_qparams()
                self.assertTrue(bool(torch.isfinite(scale).all()))
                self.assertTrue(bool((scale > 0).all()))
                error = (
                    (values.double() - observer.fake_quant(values).double())
                    .square()
                    .sum()
                )
                self.assertLessEqual(float(error), float(errors[:, 0].sum()))
        zero = _finish(self._observer(), [torch.zeros(5)])
        self.assertEqual(int(zero.candidate_sse.argmin()), 0)
        self.assertTrue(torch.equal(zero.clip_min_val, zero.candidate_min[:, 0]))
        # Raw constant MinMax is a distinct candidate from the alpha=1 proposal.
        positive = _finish(self._observer(), [torch.full((5,), 0.25)])
        self.assertFalse(
            torch.equal(positive.candidate_scale[:, 0], positive.candidate_scale[:, -1])
        )

    def test_half_step_rounding_signed_asymmetric_and_saturation(self):
        # Range [-7, 8] gives a signed asymmetric baseline scale=1, zp=-1.
        # At half steps the actual affine kernel rounds before adding zp.
        values = torch.tensor([-7.0, -0.5, 0.5, 1.5, 8.0])
        dtype = DType.int(4)
        observer = DatasetMSEObserver(name="signed", dtype=dtype, num_grid=8)
        _finish(observer, [values])
        self.assertEqual(float(observer.candidate_scale[0, 0]), 1.0)
        self.assertEqual(int(observer.candidate_zp[0, 0]), -1)
        expected = _fake_quant(
            values, torch.tensor(1.0), torch.tensor(-1, dtype=torch.int), dtype, None
        )
        torch.testing.assert_close(
            expected, torch.tensor([-7.0, 0.0, 0.0, 2.0, 8.0]), rtol=0, atol=0
        )
        self.assertEqual(float(observer.candidate_sse[0, 0]), 0.75)
        # Shrunk proposals saturate both extrema and must include that error.
        lower, upper, _, _, errors = _reference(values, dtype=dtype)
        self.assertGreater(float(errors[0, 1]), float(errors[0, 0]))
        torch.testing.assert_close(
            observer.candidate_sse, errors, rtol=1e-12, atol=1e-12
        )
        best = errors.argmin(1, keepdim=True)
        torch.testing.assert_close(
            observer.clip_min_val, lower.gather(1, best).squeeze(1)
        )
        torch.testing.assert_close(
            observer.clip_max_val, upper.gather(1, best).squeeze(1)
        )

    def test_low_precision_input_uses_finite_fp64_sse(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                values = torch.tensor(
                    [-30000.0, -123.0, 17.0, 1000.0, 30000.0], dtype=dtype
                ).repeat(50)
                observer = _finish(
                    self._observer(search_chunk_size=7), [values[:1], values[1:]]
                )
                _, _, _, _, errors = _reference(values)
                self.assertEqual(observer.candidate_sse.dtype, torch.float64)
                self.assertEqual(observer.element_count.dtype, torch.int64)
                self.assertTrue(bool(torch.isfinite(observer.candidate_sse).all()))
                self.assertGreater(
                    float(observer.candidate_sse.max()), torch.finfo(torch.float16).max
                )
                torch.testing.assert_close(
                    observer.candidate_sse, errors, rtol=1e-12, atol=1e-12
                )
                observer.compute_qparams()
                final = (
                    (values.double() - observer.fake_quant(values).double())
                    .square()
                    .sum()
                )
                torch.testing.assert_close(final, errors.min(), rtol=1e-12, atol=1e-12)

    def test_dtype_moves_preserve_live_collection_values_and_qparams(self):
        batches = (
            torch.tensor([[-627.34, 256.13], [-18.231, 512.27], [31.7, -34.621]]),
            torch.tensor([[196.42, 7.123], [92.11, -204.41], [731.46, 94.11]]),
        )
        storage_dtypes = {
            "min_val": torch.float32,
            "max_val": torch.float32,
            "candidate_min": torch.float32,
            "candidate_max": torch.float32,
            "candidate_scale": torch.float32,
            "candidate_zp": torch.int32,
            "candidate_sse": torch.float64,
            "element_count": torch.int64,
            "clip_min_val": torch.float32,
            "clip_max_val": torch.float32,
        }

        def snapshot(observer):
            result = {}
            for name, dtype in storage_dtypes.items():
                buffer = getattr(observer, name)
                self.assertEqual(buffer.dtype, dtype, name)
                result[name] = buffer.clone()
            return result

        def check_move(observer, method, **kwargs):
            before = snapshot(observer)
            getattr(observer, method)(**kwargs)
            torch.testing.assert_close(snapshot(observer), before, rtol=0, atol=0)

        for scheme, axis in (
            (QScheme.PER_TENSOR_ASYMM, None),
            (QScheme.PER_CHANNEL_ASYMM, -1),
        ):
            with self.subTest(scheme=scheme):
                observer = self._observer(qscheme=scheme, channel_axis=axis)
                reference = _finish(
                    self._observer(qscheme=scheme, channel_axis=axis), batches
                )

                observer.begin_step("range")
                observer.collect(batches[0])
                check_move(observer, "half")
                observer.collect(batches[1])
                observer.end_step("range")
                check_move(observer, "bfloat16")
                check_move(observer, "double")

                observer.begin_step("candidate_error")
                observer.collect(batches[0])
                partial = observer.candidate_sse
                self.assertGreater(float(partial.max()), torch.finfo(torch.float16).max)
                self.assertFalse(torch.equal(partial, partial.float().double()))
                check_move(observer, "float")
                check_move(observer, "half")
                check_move(observer, "to", dtype=torch.bfloat16)
                observer.collect(batches[1])
                observer.end_step("candidate_error")

                expected = snapshot(reference)
                torch.testing.assert_close(snapshot(observer), expected, rtol=0, atol=0)
                torch.testing.assert_close(
                    observer.candidate_sse.argmin(dim=1),
                    reference.candidate_sse.argmin(dim=1),
                    rtol=0,
                    atol=0,
                )
                actual_grid = observer.derive_candidate()
                expected_grid = reference.derive_candidate()
                torch.testing.assert_close(
                    (actual_grid.scale, actual_grid.zero_point),
                    (expected_grid.scale, expected_grid.zero_point),
                    rtol=0,
                    atol=0,
                )

                observer.reset()
                empty = snapshot(observer)
                for name in observer._SEARCH_BUFFERS:
                    self.assertEqual(empty[name].numel(), 0, name)
                _finish(observer, batches)
                torch.testing.assert_close(snapshot(observer), expected, rtol=0, atol=0)

    def test_nonfinite_observations_and_accumulated_errors_fail(self):
        for step in ("range", "candidate_error"):
            for invalid in (float("nan"), float("inf"), -float("inf")):
                with self.subTest(step=step, invalid=invalid):
                    observer = self._observer()
                    if step == "candidate_error":
                        observer.begin_step("range")
                        observer.collect(torch.tensor([-1.0, 1.0]))
                        observer.end_step("range")
                    observer.begin_step(step)
                    with self.assertRaisesRegex(RuntimeError, "finite|NaN|Inf|invalid"):
                        observer.collect(torch.tensor([0.0, invalid]))
                        observer.end_step(step)
                    self.assertIsNone(observer.frozen_state)
        for invalid_sse in (float("inf"), float("nan"), -1.0):
            with self.subTest(invalid_sse=invalid_sse):
                observer = self._observer()
                observer.begin_step("range")
                observer.collect(torch.tensor([-1.0, 1.0]))
                observer.end_step("range")
                observer.begin_step("candidate_error")
                observer.collect(torch.tensor([-1.0, 1.0]))
                observer.candidate_sse[0, 0] = invalid_sse
                with self.assertRaisesRegex(RuntimeError, "finite|negative|invalid"):
                    observer.end_step("candidate_error")
                self.assertIsNone(observer.frozen_state)

    def test_chunk_budget_negative_axis_and_noncontiguous_input(self):
        generator = torch.Generator().manual_seed(42)
        # Shape [5, 6, 4], channel axis -2; moved/strided observations are borrowed.
        values = torch.randn(5, 4, 12, generator=generator)[:, :, ::2].transpose(1, 2)
        self.assertFalse(values.is_contiguous())
        shared = dict(qscheme=QScheme.PER_CHANNEL_ASYMM, channel_axis=-2)
        small, large = self._observer(search_chunk_size=3, **shared), self._observer(
            **shared
        )
        real_square = torch.Tensor.square
        peak = 0

        def tracked_square(tensor):
            nonlocal peak
            peak = max(peak, tensor.numel())
            return real_square(tensor)

        with mock.patch.object(torch.Tensor, "square", tracked_square):
            _finish(small, [values])
        self.assertGreater(peak, 0)
        self.assertLessEqual(peak, 3)  # C*K=54 exceeds the budget even for one row.
        _finish(large, [values])
        torch.testing.assert_close(
            small.candidate_sse, large.candidate_sse, rtol=1e-12, atol=1e-12
        )
        torch.testing.assert_close(
            small.clip_min_val, large.clip_min_val, rtol=0, atol=0
        )
        torch.testing.assert_close(
            small.clip_max_val, large.clip_max_val, rtol=0, atol=0
        )
        positive_axis = self._observer(
            channel_axis=1, qscheme=QScheme.PER_CHANNEL_ASYMM
        )
        _finish(positive_axis, [values])
        torch.testing.assert_close(
            small.candidate_sse, positive_axis.candidate_sse, rtol=1e-12, atol=1e-12
        )

    def test_changed_search_policy_requires_reset(self):
        values = torch.tensor([-1.0, 0.3, 2.0])
        observer = self._observer()
        observer.begin_step("range")
        observer.collect(values)
        observer.end_step("range")
        observer.num_grid = 4
        with self.assertRaisesRegex(RuntimeError, "policy changed|reset.*recalibrate"):
            observer.begin_step("candidate_error")
            observer.collect(values)
        complete = _finish(self._observer(), [values])
        complete.dtype = UINT8
        with self.assertRaisesRegex(RuntimeError, "policy changed|reset.*recalibrate"):
            complete.derive_candidate()

    def test_reset_keeps_buffer_device_dtype_and_flags(self):
        observer = _finish(self._observer(), [torch.tensor([-1.0, 0.3, 2.0])])
        observer.to(dtype=torch.float64)
        observer.enabled = False
        observer.disable_fake_quant()
        metadata = {
            name: (buffer.device, buffer.dtype)
            for name, buffer in observer.named_buffers()
        }
        observer.reset()
        self.assertFalse(observer.enabled)
        self.assertFalse(observer.fake_quant_enabled)
        self.assertIsNone(observer.frozen_state)
        self.assertFalse(observer.collection_complete)
        for name, buffer in observer.named_buffers():
            self.assertEqual((buffer.device, buffer.dtype), metadata[name])
        self.assertEqual(observer.candidate_sse.numel(), 0)
        self.assertEqual(observer.element_count.numel(), 0)

    def test_same_device_alignment_preserves_buffers_without_to_calls(self):
        values = torch.tensor([[-1.0, 0.3], [0.0, 1.1], [2.0, 4.0]])
        observer = self._observer(qscheme=QScheme.PER_CHANNEL_ASYMM, channel_axis=-1)
        _finish(observer, [values])
        buffers = dict(observer.named_buffers())
        statistics = {name: buffer.clone() for name, buffer in buffers.items()}
        # Alignment alone must not replace tensors or even request a no-op copy.
        with mock.patch.object(
            torch.Tensor, "to", side_effect=AssertionError("unexpected state copy")
        ):
            observer._align_collection_device(values.device)
            observer._align_collection_device(values.device)
        for name, buffer in observer.named_buffers():
            self.assertIs(buffer, buffers[name])
            self.assertEqual(buffer.device, statistics[name].device)
            self.assertEqual(buffer.dtype, statistics[name].dtype)
            torch.testing.assert_close(buffer, statistics[name], rtol=0, atol=0)

    def test_same_device_scoring_uses_only_fp64_dtype_conversions(self):
        values = torch.tensor([[-1.0, 0.3, 1.0], [0.0, 1.1, -3.0], [2.0, 4.0, 2.0]])
        for scheme, axis in (
            (QScheme.PER_TENSOR_ASYMM, None),
            (QScheme.PER_CHANNEL_ASYMM, -1),
        ):
            with self.subTest(scheme=scheme):
                observer = self._observer(
                    qscheme=scheme, channel_axis=axis, search_chunk_size=2
                )
                observer.begin_step("range")
                observer.collect(values)
                observer.end_step("range")
                buffers = dict(observer.named_buffers())
                fixed = {
                    name: getattr(observer, name).clone()
                    for name in (
                        "min_val",
                        "max_val",
                        "candidate_min",
                        "candidate_max",
                        "candidate_scale",
                        "candidate_zp",
                    )
                }
                real_to = torch.Tensor.to
                conversions = []

                def tracked_to(tensor, *args, **kwargs):
                    conversions.append((args, kwargs))
                    # Device alignment has already happened outside the scoring
                    # loop. Residual arithmetic alone promotes to FP64 here.
                    self.assertIn(
                        (args, kwargs),
                        (((torch.float64,), {}), ((), {"dtype": torch.float64})),
                    )
                    return real_to(tensor, *args, **kwargs)

                observer.begin_step("candidate_error")
                with mock.patch.object(torch.Tensor, "to", tracked_to):
                    observer.collect(values[:1])
                    observer.collect(values[1:])
                self.assertGreater(len(conversions), 0)
                for name, buffer in observer.named_buffers():
                    self.assertIs(buffer, buffers[name])
                    self.assertEqual(buffer.dtype, buffers[name].dtype)
                for name, expected in fixed.items():
                    torch.testing.assert_close(
                        getattr(observer, name), expected, rtol=0, atol=0
                    )
                self.assertEqual(observer.candidate_sse.dtype, torch.float64)
                self.assertEqual(observer.element_count.dtype, torch.int64)
                observer.end_step("candidate_error")
                _, _, _, _, expected_error = _reference(
                    values, scheme=scheme, axis=axis
                )
                torch.testing.assert_close(
                    observer.candidate_sse, expected_error, rtol=1e-12, atol=1e-12
                )

    def test_base_observation_gates_skip_device_alignment(self):
        values = torch.tensor([[-1.0, 0.3], [2.0, 4.0]])
        shared = dict(qscheme=QScheme.PER_CHANNEL_ASYMM, channel_axis=-1)
        empty = self._observer(**shared)
        disabled = self._observer(**shared)
        disabled.enabled = False
        frozen = _finish(self._observer(**shared), [values])
        frozen.compute_qparams()
        imported = self._observer(**shared)
        imported.load_qparams(
            torch.tensor([0.25, 0.5]), torch.tensor([3, 4], dtype=torch.int), lock=True
        )
        bypassed = self._observer(**shared)
        bypassed.install_candidate(
            FrozenObserverState(
                "bypass",
                bypassed.policy_signature(),
                "bypassed",
                fake_quant_enabled=False,
                observed_shape=tuple(values.shape),
            )
        )
        cases = (
            ("empty", empty, values[:0]),
            ("disabled", disabled, values),
            ("frozen", frozen, values),
            ("imported", imported, values),
            ("bypassed", bypassed, values),
        )
        for label, observer, observation in cases:
            with self.subTest(gate=label):
                buffers = dict(observer.named_buffers())
                snapshots = {name: buffer.clone() for name, buffer in buffers.items()}
                with mock.patch.object(
                    observer,
                    "_align_collection_device",
                    side_effect=AssertionError(
                        "numerical collection gate was bypassed"
                    ),
                ) as align:
                    observer.collect(observation)
                    observer.observe_shape_only(values)
                    align.assert_not_called()
                for name, buffer in observer.named_buffers():
                    self.assertIs(buffer, buffers[name])
                    torch.testing.assert_close(buffer, snapshots[name], rtol=0, atol=0)
        # The authoritative per-channel gate still validates imported extent.
        with mock.patch.object(imported, "_align_collection_device") as align:
            with self.assertRaisesRegex(
                RuntimeError, "channel extent|grid does not match"
            ):
                imported.collect(torch.ones(2, 3))
            align.assert_not_called()

    def test_checkpoint_policy_mismatch_is_rejected(self):
        source = _finish(self._observer(), [torch.tensor([-1.0, 0.3, 2.0])])
        source.compute_qparams()
        receivers = (
            DatasetMSEObserver(name="activation", dtype=UINT4, num_grid=4),
            DatasetMSEObserver(
                name="activation", dtype=UINT4, num_grid=8, search_chunk_size=7
            ),
        )
        for receiver in receivers:
            with self.subTest(policy=receiver.policy_signature()):
                with self.assertRaisesRegex(RuntimeError, "incompatible frozen policy"):
                    receiver.load_state_dict(copy.deepcopy(source.state_dict()))

    def test_collection_retains_only_small_detached_statistics(self):
        observer = self._observer(qscheme=QScheme.PER_CHANNEL_ASYMM, channel_axis=-1)
        observer.begin_step("range")
        values = torch.arange(1200.0, requires_grad=True).reshape(400, 3) * 0.01
        borrowed = weakref.ref(values)
        observer.collect(values)
        del values
        gc.collect()
        self.assertIsNone(borrowed())
        observer.end_step("range")
        observer.begin_step("candidate_error")
        values = torch.arange(1200.0, requires_grad=True).reshape(400, 3) * 0.01
        borrowed = weakref.ref(values)
        observer.collect(values)
        del values
        gc.collect()
        self.assertIsNone(borrowed())
        observer.end_step("candidate_error")
        # Buffer sizes depend on C=3 and K=9, not the 1,200 observed elements.
        for buffer in observer.buffers():
            self.assertIsNone(buffer.grad_fn)
            self.assertFalse(buffer.requires_grad)
            self.assertLessEqual(buffer.numel(), 3 * 9)
        self.assertEqual(observer.element_count.tolist(), [400, 400, 400])

    def test_missing_or_incomplete_statistics_and_reset_new_channel_extent(self):
        observer = self._observer(qscheme=QScheme.PER_CHANNEL_ASYMM, channel_axis=-1)
        with self.assertRaises(ObserverNotReadyError):
            observer.derive_candidate()
        with self.assertRaisesRegex(RuntimeError, "active collection step"):
            observer.collect(torch.ones(2, 3))
        with self.assertRaisesRegex(RuntimeError, "expected step.*range"):
            observer.begin_step("candidate_error")
        observer.begin_step("range")
        observer.collect(torch.empty(0, 3))
        with self.assertRaises(ObserverNotReadyError):
            observer.end_step("range")
        observer.reset()
        observer.begin_step("range")
        observer.collect(torch.ones(2, 3))
        observer.end_step("range")
        with self.assertRaises(ObserverNotReadyError):
            observer.derive_candidate()
        observer.begin_step("candidate_error")
        with self.assertRaises(ObserverNotReadyError):
            observer.end_step("candidate_error")
        observer.reset()
        self.assertEqual(observer.candidate_min.numel(), 0)
        self.assertEqual(observer.candidate_sse.numel(), 0)
        self.assertEqual(observer.element_count.numel(), 0)
        self.assertIsNone(observer.active_collection_step)
        _finish(observer, [torch.ones(2, 5)])
        self.assertEqual(observer.candidate_sse.shape, (5, 9))
        self.assertEqual(observer.element_count.tolist(), [2] * 5)
        self.assertEqual(observer.compute_qparams()[0].shape, (5,))


if __name__ == "__main__":
    unittest.main()
