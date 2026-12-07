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

"""Structural work and allocation regressions for matmul reconstruction scoring.

These checks use operation counts and real dispatched tensor shapes, not timing
thresholds. Independent numerical references remain in test_mse_matmul.py.
"""

import unittest
from contextlib import nullcontext
from unittest.mock import patch

import torch

from tico.quantization.wrapq.dtypes import UINT4
from tico.quantization.wrapq.observers.base import Observation
from tico.quantization.wrapq.observers.matmul_context import (
    AttentionKeyContext,
    AttentionValueContext,
    LinearInputContext,
)
from tico.quantization.wrapq.observers.mse_matmul import (
    MSEBatchedMatMulObserver,
    MSEMatMulObserver,
)
from torch.utils._python_dispatch import TorchDispatchMode

from test.quantization.wrapq.observers.test_mse_matmul import (
    _BUDGET_WARNING,
    _context_key,
    _expected,
)


def _tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _tensors(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _tensors(item)


class _ScoringTrace(TorchDispatchMode):
    """Keep metadata only, distinguishing allocated outputs from borrowed views."""

    def __init__(self, operand):
        super().__init__()
        self.allocations = []
        self.matrix_ops = []
        self.operand_storage = operand.untyped_storage().data_ptr()
        self.operand_conversions = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        # A view of an oversized borrowed operand does not allocate its logical
        # tensor size. Copies and dtype conversions do allocate and are checked.
        input_storage = {
            tensor.untyped_storage().data_ptr()
            for tensor in _tensors((args, kwargs))
            if tensor.numel()
        }
        result = func(*args, **kwargs)
        name = str(func)
        if (
            name == "aten._to_copy.default"
            and kwargs.get("dtype") == torch.float64
            and args[0].untyped_storage().data_ptr() == self.operand_storage
        ):
            self.operand_conversions.append(tuple(args[0].shape))
        for tensor in _tensors(result):
            if (
                tensor.numel()
                and tensor.untyped_storage().data_ptr() not in input_storage
            ):
                self.allocations.append((name, tuple(tensor.shape), tensor.numel()))
        if name in (
            "aten.mm.default",
            "aten.mv.default",
            "aten.bmm.default",
            "aten.addmm.default",
        ):
            self.matrix_ops.append(
                (
                    name,
                    tuple(tuple(tensor.shape) for tensor in _tensors(args)),
                    tuple(tuple(tensor.shape) for tensor in _tensors(result)),
                )
            )
        return result


def _score(values, payload, *, budget, grid=2):
    observer_type = (
        MSEMatMulObserver
        if isinstance(payload, LinearInputContext)
        else MSEBatchedMatMulObserver
    )
    observer = observer_type(
        name="work regression", dtype=UINT4, num_grid=grid, search_chunk_size=budget
    )
    observer.begin_step("range")
    observer.collect(values)
    observer.end_step("range")
    observer.begin_step("candidate_error")
    residual_calls = []
    original_residual = observer._residual

    def residual(block, candidate):
        residual_calls.append((candidate, block.numel(), tuple(block.shape)))
        return original_residual(block, candidate)

    operand = (
        payload.weight
        if isinstance(payload, LinearInputContext)
        else (
            payload.query
            if isinstance(payload, AttentionKeyContext)
            else payload.probabilities
        )
    )
    trace = _ScoringTrace(operand)
    with patch.object(observer, "_residual", side_effect=residual), trace:
        observer.observe(Observation(values, {_context_key(payload): payload}))
    observer.end_step("candidate_error")
    return observer, residual_calls, trace


class MatmulScoringWorkTest(unittest.TestCase):
    def setUp(self):
        self.generator = torch.Generator().manual_seed(902)

    def _random(self, *shape, dtype=torch.float32):
        return torch.randn(*shape, generator=self.generator).to(dtype)

    def _assert_budget(self, trace, budget):
        self.assertTrue(
            trace.allocations, "the allocation tracer must observe real work"
        )
        oversized = [
            (name, shape, count)
            for name, shape, count in trace.allocations
            if count > budget
        ]
        self.assertEqual(
            len(oversized),
            0,
            f"new individual tensor allocations exceeded {budget} elements: {oversized[:5]}",
        )

    def _assert_multirow(self, trace):
        self.assertTrue(
            any(
                name in ("aten.mm.default", "aten.bmm.default")
                and len(inputs[0]) >= 2
                and inputs[0][-2] > 1
                and len(outputs[0]) >= 2
                and outputs[0][-2] > 1
                for name, inputs, outputs in trace.matrix_ops
            ),
            "sufficient budgets must use matrix products with multiple output rows",
        )

    def _assert_reference(self, observer, values, payload):
        lower, upper, scales, zps, errors = _expected(
            [(values, payload)],
            dtype=observer.dtype,
            qscheme=observer.qscheme,
            grid=observer.num_grid,
        )
        for field, expected in zip(
            (
                "candidate_min",
                "candidate_max",
                "candidate_scale",
                "candidate_zp",
                "candidate_sse",
            ),
            (lower, upper, scales, zps, errors),
        ):
            torch.testing.assert_close(
                getattr(observer, field), expected, rtol=1e-12, atol=1e-12
            )
        winner = errors.argmin(1, keepdim=True)
        torch.testing.assert_close(
            observer.clip_min_val, lower.gather(1, winner).squeeze(1), rtol=0, atol=0
        )
        torch.testing.assert_close(
            observer.clip_max_val, upper.gather(1, winner).squeeze(1), rtol=0, atol=0
        )

    def test_linear_residual_is_reused_across_output_tiles_and_rows_are_batched(self):
        values = self._random(7, 5)
        payload = LinearInputContext(self._random(23, 5))
        observer, calls, trace = _score(values, payload, budget=64)
        candidates = observer.num_grid + 1
        self.assertEqual(len(calls), candidates)
        self.assertEqual(
            sum(count for _candidate, count, _shape in calls),
            values.numel() * candidates,
        )
        self._assert_multirow(trace)
        self._assert_budget(trace, 64)
        self._assert_reference(observer, values, payload)

    def test_key_and_value_residuals_are_reused_across_queries_and_gqa_replicas(self):
        values = self._random(2, 2, 7, 5)
        for payload_type, extent in (
            (AttentionKeyContext, 5),
            (AttentionValueContext, 7),
        ):
            payload = payload_type(self._random(2, 6, 9, extent), 3)
            with self.subTest(payload=payload_type.__name__):
                observer, calls, trace = _score(values, payload, budget=64)
                candidates = observer.num_grid + 1
                self.assertEqual(
                    len(calls), candidates * values.shape[0] * values.shape[1]
                )
                self.assertEqual(
                    sum(count for _candidate, count, _shape in calls),
                    values.numel() * candidates,
                )
                self._assert_multirow(trace)
                self._assert_budget(trace, 64)
                self._assert_reference(observer, values, payload)

    def test_residual_slabs_are_reused_when_only_the_contraction_extent_fits(self):
        attention_values = self._random(2, 2, 7, 5)
        examples = (
            (self._random(13, 5), LinearInputContext(self._random(23, 5))),
            (attention_values, AttentionKeyContext(self._random(2, 6, 9, 5), 3)),
            (attention_values, AttentionValueContext(self._random(2, 6, 9, 7), 3)),
        )
        for values, payload in examples:
            with self.subTest(payload=type(payload).__name__):
                observer, calls, trace = _score(values, payload, budget=17)
                self.assertEqual(
                    sum(count for _candidate, count, _shape in calls),
                    values.numel() * (observer.num_grid + 1),
                )
                self.assertTrue(all(count <= 17 for _candidate, count, _shape in calls))
                self._assert_multirow(trace)
                self._assert_budget(trace, 17)
                self._assert_reference(observer, values, payload)

    def test_fitting_counterpart_conversion_is_reused_across_candidates_and_residual_slabs(
        self,
    ):
        # Each operand (or attention KV group) fits, while the source needs
        # several residual slabs. Its FP64 conversion should happen once per
        # observation/group, rather than once per candidate or source slab.
        values = self._random(2, 2, 7, 3)
        examples = (
            (self._random(13, 5), LinearInputContext(self._random(3, 5)), 1),
            (values, AttentionKeyContext(self._random(2, 4, 1, 3), 2), 4),
            (values, AttentionValueContext(self._random(2, 4, 1, 7), 2), 4),
        )
        for observed, payload, conversions in examples:
            with self.subTest(payload=type(payload).__name__):
                observer, calls, trace = _score(observed, payload, budget=17)
                self.assertGreater(len(calls), observer.num_grid + 1)
                self.assertEqual(len(trace.operand_conversions), conversions)
                self._assert_budget(trace, 17)
                self._assert_reference(observer, observed, payload)

    def test_more_queries_and_replicas_do_not_repeat_fitting_residual_work(self):
        values = self._random(1, 2, 7, 5)
        for payload_type, extent in (
            (AttentionKeyContext, 5),
            (AttentionValueContext, 7),
        ):
            records = []
            for query_length, repeats in ((1, 1), (17, 1), (17, 3)):
                payload = payload_type(
                    self._random(1, 2 * repeats, query_length, extent), repeats
                )
                observer, calls, trace = _score(values, payload, budget=64)
                records.append(
                    (len(calls), sum(count for _candidate, count, _shape in calls))
                )
                self._assert_budget(trace, 64)
                self._assert_reference(observer, values, payload)
            self.assertEqual(records, [records[0]] * len(records))
            self.assertEqual(records[0][1], values.numel() * (observer.num_grid + 1))

    def test_tiny_and_large_chunks_preserve_full_matmul_cross_terms_and_allocation_budget(
        self,
    ):
        values = self._random(2, 2, 5, 3)
        examples = (
            (values.reshape(-1, 3), LinearInputContext(self._random(7, 3)), 3),
            (values, AttentionKeyContext(self._random(2, 4, 2, 3), 2), 3),
            (values, AttentionValueContext(self._random(2, 4, 2, 5), 2), 5),
        )
        for observed, payload, extent in examples:
            for budget in (1, 3, 7, 32, 256):
                with self.subTest(payload=type(payload).__name__, budget=budget):
                    warning = (
                        self.assertWarnsRegex(UserWarning, _BUDGET_WARNING)
                        if budget < extent
                        else nullcontext()
                    )
                    with warning:
                        observer, calls, trace = _score(
                            observed, payload, budget=budget
                        )
                    self.assertTrue(calls)
                    self.assertTrue(
                        all(count <= budget for _candidate, count, _shape in calls)
                    )
                    self._assert_budget(trace, budget)
                    self._assert_reference(observer, observed, payload)

    def test_noncontiguous_low_precision_operands_preserve_work_budget_and_reference(
        self,
    ):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            values = self._random(2, 2, 3, 4, dtype=dtype).transpose(-1, -2)
            examples = (
                (
                    values,
                    AttentionKeyContext(
                        self._random(2, 4, 3, 2, dtype=dtype).transpose(-1, -2), 2
                    ),
                ),
                (
                    values,
                    AttentionValueContext(
                        self._random(2, 4, 4, 2, dtype=dtype).transpose(-1, -2), 2
                    ),
                ),
                (
                    values.reshape(4, 4, 3).transpose(0, 1),
                    LinearInputContext(self._random(3, 5, dtype=dtype).T),
                ),
            )
            for observed, payload in examples:
                self.assertFalse(observed.is_contiguous())
                for budget in (1, 17, 256):
                    with self.subTest(
                        dtype=dtype, payload=type(payload).__name__, budget=budget
                    ):
                        warning = (
                            self.assertWarnsRegex(UserWarning, _BUDGET_WARNING)
                            if budget == 1
                            else nullcontext()
                        )
                        with warning:
                            observer, _calls, trace = _score(
                                observed, payload, budget=budget
                            )
                        self._assert_budget(trace, budget)
                        self._assert_reference(observer, observed, payload)
