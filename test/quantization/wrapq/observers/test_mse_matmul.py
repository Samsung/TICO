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

"""Independent direct-matmul references for per-tensor reconstruction observers."""

import copy
import gc
import unittest
import warnings
import weakref
from contextlib import contextmanager, nullcontext
from dataclasses import FrozenInstanceError

import torch

from tico.quantization.wrapq.dtypes import INT4, UINT4
from tico.quantization.wrapq.observers.base import CollectionStep, Observation
from tico.quantization.wrapq.observers.dataset_mse import DatasetMSEObserver
from tico.quantization.wrapq.observers.matmul_context import (
    AttentionKeyContext,
    AttentionValueContext,
    LinearInputContext,
)
from tico.quantization.wrapq.observers.mse_matmul import (
    MSEBatchedMatMulObserver,
    MSEMatMulObserver,
)
from tico.quantization.wrapq.qscheme import QScheme

from test.quantization.wrapq.observers.test_dataset_mse import _reference

_BUDGET_WARNING = r"Observer .*: contraction extent \d+ exceeds search_chunk_size=\d+\."

# Observer names used by the tests. The expected warning label is passed to the
# warning assertions as one of these literals instead of being read back from
# ``observer.diagnostic_name``, which is the same property the production
# warning composes its text from.
_ROLE_NAME = "arbitrary role name"
_LABELED_SITE = "model.layers.1.self_attn.q_proj.act_in"


@contextmanager
def _capture_budget_warnings():
    with warnings.catch_warnings(record=True) as caught:
        warnings.filterwarnings("always", message=_BUDGET_WARNING, category=UserWarning)
        yield caught


def _context_key(payload):
    return (
        "linear_matmul"
        if isinstance(payload, LinearInputContext)
        else "attention_matmul"
    )


def _collect(observer, samples):
    observer.begin_step("range")
    for values, _context in samples:
        observer.collect(values)
    observer.end_step("range")
    observer.begin_step("candidate_error")
    for values, context in samples:
        observer.observe(Observation(values, {_context_key(context): context}))
    observer.end_step("candidate_error")
    return observer


def _direct_loss(error, payload):
    """Literal output reconstruction objective with separate B/H/R loops.

    No Gram construction or production loss helper is used. The loops expose
    head grouping and retain batch identity rather than reducing it into a Gram.
    """
    error = error.double()
    if isinstance(payload, LinearInputContext):
        return (
            (error.reshape(-1, error.shape[-1]) @ payload.weight.double().T)
            .square()
            .sum()
        )
    result = torch.zeros((), dtype=torch.float64)
    for batch in range(error.shape[0]):
        for head in range(error.shape[1]):
            for repeat in range(payload.kv_rep):
                query_head = head * payload.kv_rep + repeat
                if isinstance(payload, AttentionKeyContext):
                    reconstructed = (
                        payload.query[batch, query_head].double() @ error[batch, head].T
                    )
                else:
                    reconstructed = (
                        payload.probabilities[batch, query_head].double()
                        @ error[batch, head]
                    )
                result += reconstructed.square().sum()
    return result


def _expected(samples, *, dtype, qscheme, grid):
    all_values = torch.cat([values.flatten() for values, _ in samples])
    lowers, uppers, scales, zps, _elementwise = _reference(
        all_values, dtype, qscheme, None, grid=grid
    )
    errors = []
    for candidate in range(scales.shape[1]):
        total = torch.zeros((), dtype=torch.float64)
        for values, payload in samples:
            quantized = torch.fake_quantize_per_tensor_affine(
                values, scales[:, candidate], zps[:, candidate], dtype.qmin, dtype.qmax
            )
            total += _direct_loss(values.double() - quantized.double(), payload)
        errors.append(total)
    return lowers, uppers, scales, zps, torch.stack(errors).reshape(1, -1)


class MatmulObserverTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(47)

    def _observer(self, kind="linear", **kwargs):
        observer = MSEMatMulObserver if kind == "linear" else MSEBatchedMatMulObserver
        return observer(name=_ROLE_NAME, dtype=UINT4, num_grid=8, **kwargs)

    def _collect_with_budget_warning(self, observer, samples):
        with self.assertWarnsRegex(UserWarning, _BUDGET_WARNING):
            return _collect(observer, samples)

    def _assert_budget_warning(self, caught, observer, extent, label):
        # ``label`` is passed explicitly instead of being read back from
        # ``observer.diagnostic_name``, which would restate the production
        # property that composes the warning text.
        self.assertEqual(len(caught), 1)
        self.assertIs(caught[0].category, UserWarning)
        message = str(caught[0].message)
        self.assertIn(f"Observer {label!r}", message)
        self.assertIn(
            f"contraction extent {extent} exceeds search_chunk_size="
            f"{observer.search_chunk_size}",
            message,
        )
        self.assertIn("residual recomputation", message)
        self.assertIn("small FP64 matmul calls", message)
        self.assertIn("Increase search_chunk_size", message)

    def test_budget_warning_uses_site_label_and_warns_once_per_cycle(self):
        extent = 4
        weight = torch.randn(3, extent)
        samples = [
            (torch.randn(2, extent), LinearInputContext(weight)),
            (torch.randn(2, extent), LinearInputContext(weight)),
        ]

        # A directly constructed observer keeps the local role name and does not
        # fabricate a module path.
        plain = self._observer(search_chunk_size=3)
        self.assertIsNone(plain.site_label)
        with _capture_budget_warnings() as caught:
            _collect(plain, samples)
        self._assert_budget_warning(caught, plain, extent, _ROLE_NAME)
        self.assertIn(f"Observer {_ROLE_NAME!r}", str(caught[0].message))
        self.assertNotIn("model.layers", str(caught[0].message))

        labeled = self._observer(search_chunk_size=3)
        labeled.site_label = _LABELED_SITE
        with _capture_budget_warnings() as caught:
            _collect(labeled, samples)
        self._assert_budget_warning(caught, labeled, extent, _LABELED_SITE)
        self.assertIn(f"Observer {_LABELED_SITE!r}", str(caught[0].message))
        self.assertNotIn(f"Observer {_ROLE_NAME!r}", str(caught[0].message))
        # Diagnostics only: the selected grid and scores are unaffected.
        torch.testing.assert_close(
            labeled.candidate_sse, plain.candidate_sse, rtol=0, atol=0
        )
        torch.testing.assert_close(
            labeled.derive_candidate().scale,
            plain.derive_candidate().scale,
            rtol=0,
            atol=0,
        )

        # reset() clears the warn-once state, so the next cycle warns once again.
        labeled.reset()
        with _capture_budget_warnings() as caught:
            _collect(labeled, samples)
        self._assert_budget_warning(caught, labeled, extent, _LABELED_SITE)

    def _assert_reference(self, observer, samples):
        lowers, uppers, scales, zps, sse = _expected(
            samples,
            dtype=observer.dtype,
            qscheme=observer.qscheme,
            grid=observer.num_grid,
        )
        for field, reference in zip(
            (
                "candidate_min",
                "candidate_max",
                "candidate_scale",
                "candidate_zp",
                "candidate_sse",
            ),
            (lowers, uppers, scales, zps, sse),
        ):
            torch.testing.assert_close(
                getattr(observer, field), reference, rtol=1e-12, atol=1e-12
            )
        winner = sse.argmin(1, keepdim=True)
        torch.testing.assert_close(
            observer.clip_min_val, lowers.gather(1, winner).squeeze(1), rtol=0, atol=0
        )
        torch.testing.assert_close(
            observer.clip_max_val, uppers.gather(1, winner).squeeze(1), rtol=0, atol=0
        )
        first = observer.derive_candidate()
        assert first.scale is not None and first.zero_point is not None
        self.assertEqual(first.scale.numel(), 1)
        self.assertEqual(first.zero_point.numel(), 1)
        self.assertEqual(observer.candidate_sse.dtype, torch.float64)
        self.assertIsNone(observer.frozen_state)
        frozen_scale, frozen_zp = observer.compute_qparams()
        torch.testing.assert_close(
            frozen_scale, scales.gather(1, winner).squeeze(1), rtol=0, atol=0
        )
        torch.testing.assert_close(
            frozen_zp, zps.gather(1, winner).squeeze(1), rtol=0, atol=0
        )

    def test_typed_payloads_and_context_declared_only_for_error_pass(self):
        for kind, key in (
            ("linear", "linear_matmul"),
            ("attention", "attention_matmul"),
        ):
            observer = self._observer(kind)
            self.assertEqual(
                observer.collection_steps(),
                (
                    CollectionStep("range"),
                    CollectionStep(
                        "candidate_error", required_context=frozenset({key})
                    ),
                ),
            )
        context = LinearInputContext(torch.ones(2, 3))
        with self.assertRaises(FrozenInstanceError):
            context.weight = torch.zeros(2, 3)  # type: ignore[misc]
        for kind in ("linear", "attention"):
            for kwargs in (
                {"qscheme": QScheme.PER_CHANNEL_ASYMM, "channel_axis": 0},
                {"channel_axis": 0},
            ):
                with self.subTest(kind=kind, kwargs=kwargs):
                    with self.assertRaisesRegex(ValueError, "per.tensor|channel"):
                        self._observer(kind, **kwargs)

    def test_linear_budget_warning_uses_validated_input_feature_extent(self):
        budget = 3
        for extent in (budget, budget + 1):
            with self.subTest(extent=extent):
                values = torch.randn(2, extent)
                weight = torch.randn(5, extent)
                observer = self._observer(search_chunk_size=budget)
                with _capture_budget_warnings() as caught:
                    observer.begin_step("range")
                    observer.collect(values)
                    observer.end_step("range")
                    self.assertEqual(caught, [])
                    observer.begin_step("candidate_error")
                    invalid_weight = LinearInputContext(weight[:, :-1])
                    with self.assertRaisesRegex(ValueError, "same contraction extent"):
                        observer.observe(
                            Observation(values, {"linear_matmul": invalid_weight})
                        )
                    self.assertEqual(caught, [])
                    sample = (values, LinearInputContext(weight))
                    observation = Observation(values, {"linear_matmul": sample[1]})
                    observer.observe(observation)
                    observer.observe(observation)
                    observer.end_step("candidate_error")
                if extent > budget:
                    self._assert_budget_warning(caught, observer, extent, _ROLE_NAME)
                else:
                    self.assertEqual(caught, [])
                self._assert_reference(observer, [sample, sample])

    def test_attention_key_budget_warning_uses_head_dimension(self):
        # The sequence length exceeds the budget, but the head dimension fits.
        values = torch.randn(1, 2, 4, 2)
        payload = AttentionKeyContext(torch.randn(1, 4, 2, 2), 2)
        observer = self._observer("attention", search_chunk_size=3)
        with _capture_budget_warnings() as caught:
            _collect(observer, [(values, payload)])
        self.assertEqual(caught, [])

    def test_attention_value_budget_warns_at_first_decode_overage_and_after_reset(self):
        budget = 3
        values = torch.randn(1, 2, budget + 1, 2)
        prefill = (
            values[:, :, :budget],
            AttentionValueContext(torch.randn(1, 4, 3, budget).softmax(-1), 2),
        )
        decode = (
            values,
            AttentionValueContext(torch.randn(1, 4, 1, budget + 1).softmax(-1), 2),
        )
        samples = [prefill, decode, decode]
        observer = self._observer("attention", search_chunk_size=budget)
        with _capture_budget_warnings() as caught:
            observer.begin_step("range")
            for tensor, _ in samples:
                observer.collect(tensor)
            observer.end_step("range")
            observer.begin_step("candidate_error")
            observer.observe(Observation(prefill[0], {"attention_matmul": prefill[1]}))
            invalid_heads = AttentionValueContext(torch.ones(1, 3, 1, budget + 1), 2)
            with self.assertRaisesRegex(ValueError, "batch/head mapping"):
                observer.observe(
                    Observation(values, {"attention_matmul": invalid_heads})
                )
            self.assertEqual(caught, [])
            observation = Observation(decode[0], {"attention_matmul": decode[1]})
            observer.observe(observation)
            self._assert_budget_warning(caught, observer, budget + 1, _ROLE_NAME)
            observer.observe(observation)
            observer.end_step("candidate_error")
        self._assert_budget_warning(caught, observer, budget + 1, _ROLE_NAME)
        previous_sse = observer.candidate_sse.clone()

        observer.reset()
        with _capture_budget_warnings() as caught:
            _collect(observer, samples)
        self._assert_budget_warning(caught, observer, budget + 1, _ROLE_NAME)
        torch.testing.assert_close(observer.candidate_sse, previous_sse, rtol=0, atol=0)
        self._assert_reference(observer, samples)

    def test_linear_full_offdiagonal_loss_and_unequal_observation_sizes(self):
        weight = torch.tensor(
            [[1.0, 2.0, -0.5, 1.0], [2.0, 4.0, -1.0, 2.0], [-1.0, 0.0, 1.0, 3.0]]
        )
        samples = [
            (torch.randn(1, 2, 4), LinearInputContext(weight)),
            (torch.randn(3, 1, 4) * 3, LinearInputContext(weight * 0.25)),
        ]
        observer = self._collect_with_budget_warning(
            self._observer(search_chunk_size=3), samples
        )
        self._assert_reference(observer, samples)

    def test_offdiagonal_reconstruction_selects_a_different_grid_than_elementwise_mse(
        self,
    ):
        values = torch.randn(8, 3, generator=torch.Generator().manual_seed(60)) * 2
        weight = torch.ones(2, 3)
        observer = self._collect_with_budget_warning(
            self._observer(search_chunk_size=2), [(values, LinearInputContext(weight))]
        )
        elementwise = _reference(values, UINT4, QScheme.PER_TENSOR_ASYMM, None, grid=8)[
            -1
        ]
        self.assertEqual(elementwise.argmin().item(), 0)
        self.assertEqual(observer.candidate_sse.argmin().item(), 7)
        self.assertGreater(
            (observer.candidate_sse[0, 0] - observer.candidate_sse[0, 7]).item(), 0.1
        )
        # W.T @ W has equal diagonal weights: replacing its off-diagonal terms
        # with zero would select the ordinary elementwise MSE winner at zero.
        self._assert_reference(observer, [(values, LinearInputContext(weight))])

    def test_key_gqa_batch_identity_decode_and_different_batch_sizes(self):
        # Query magnitudes differ sharply across batches. A batch-summed Gram
        # used for every K would overcount and use another batch's distribution.
        key = torch.randn(2, 2, 5, 3)
        query = torch.randn(2, 6, 1, 3)
        query[1] *= 7
        samples = [
            (key, AttentionKeyContext(query, 3)),
            (
                torch.randn(1, 2, 3, 3) * 2,
                AttentionKeyContext(torch.randn(1, 6, 2, 3), 3),
            ),
        ]
        observer = self._collect_with_budget_warning(
            self._observer("attention", search_chunk_size=2), samples
        )
        self._assert_reference(observer, samples)

    def test_value_gqa_decode_past_current_and_contraction_cross_terms(self):
        value = torch.tensor(
            [
                [[[0.3, -0.7], [0.8, 0.2], [-1.1, 0.4], [0.6, 1.3], [2.4, -0.5]]],
                [[[0.7, 1.2], [-0.4, -0.9], [1.1, 0.6], [-0.8, 0.1], [3.0, -1.0]]],
            ]
        )
        probabilities = torch.tensor(
            [
                [[[0.1, 0.2, 0.15, 0.25, 0.3]], [[0.3, 0.1, 0.2, 0.15, 0.25]]],
                [[[0.25, 0.15, 0.1, 0.2, 0.3]], [[0.15, 0.3, 0.25, 0.2, 0.1]]],
            ]
        )
        payload = AttentionValueContext(probabilities, 2)
        samples = [(value, payload)]
        observer = self._collect_with_budget_warning(
            self._observer("attention", search_chunk_size=1), samples
        )
        # Deliberately exhibit the cross terms lost by squaring Tkv chunks.
        q = torch.fake_quantize_per_tensor_affine(
            value,
            observer.candidate_scale[:, 1],
            observer.candidate_zp[:, 1],
            UINT4.qmin,
            UINT4.qmax,
        )
        residual = value.double() - q.double()
        full = _direct_loss(residual, payload)
        wrong = sum(
            _direct_loss(
                residual[:, :, start : start + 1],
                AttentionValueContext(probabilities[..., start : start + 1], 2),
            )
            for start in range(5)
        )
        self.assertGreater(abs((full - wrong).item()), 1e-5)
        self._assert_reference(observer, samples)

    def test_all_objectives_are_invariant_to_search_chunk_size(self):
        linear_samples = [(torch.randn(3, 5), LinearInputContext(torch.randn(2, 5)))]
        key_samples = [
            (torch.randn(2, 2, 4, 3), AttentionKeyContext(torch.randn(2, 4, 2, 3), 2))
        ]
        value_samples = [
            (
                torch.randn(2, 2, 5, 3),
                AttentionValueContext(torch.randn(2, 4, 2, 5).softmax(-1), 2),
            )
        ]
        for kind, samples, extent in (
            ("linear", linear_samples, 5),
            ("attention", key_samples, 3),
            ("attention", value_samples, 5),
        ):
            baseline = _collect(self._observer(kind, search_chunk_size=4096), samples)
            for size in (1, 3, 11):
                with self.subTest(
                    kind=kind, payload=type(samples[0][1]).__name__, size=size
                ):
                    warning = (
                        self.assertWarnsRegex(UserWarning, _BUDGET_WARNING)
                        if size < extent
                        else nullcontext()
                    )
                    with warning:
                        observer = _collect(
                            self._observer(kind, search_chunk_size=size), samples
                        )
                    torch.testing.assert_close(
                        observer.candidate_sse,
                        baseline.candidate_sse,
                        rtol=1e-12,
                        atol=1e-12,
                    )
                    torch.testing.assert_close(
                        observer.derive_candidate().scale,
                        baseline.derive_candidate().scale,
                        rtol=0,
                        atol=0,
                    )

    def test_unrolled_kv_heads_have_the_same_gqa_objective(self):
        for is_key in (True, False):
            values = torch.randn(2, 2, 4, 3)
            operand = torch.randn(2, 6, 1, 3 if is_key else 4)
            payload_type = AttentionKeyContext if is_key else AttentionValueContext
            batched_samples = [(values, payload_type(operand, 3))]
            unrolled_samples = [
                (
                    values[:, head : head + 1],
                    payload_type(operand[:, head * 3 : (head + 1) * 3], 3),
                )
                for head in range(2)
            ]
            batched = self._collect_with_budget_warning(
                self._observer("attention", search_chunk_size=2), batched_samples
            )
            unrolled = self._collect_with_budget_warning(
                self._observer("attention", search_chunk_size=2), unrolled_samples
            )
            torch.testing.assert_close(
                unrolled.candidate_sse, batched.candidate_sse, rtol=1e-12, atol=1e-12
            )
            torch.testing.assert_close(
                unrolled.derive_candidate().scale,
                batched.derive_candidate().scale,
                rtol=0,
                atol=0,
            )

    def test_zero_and_rank_deficient_counterparts_are_valid_and_ties_keep_minmax(self):
        for kind, samples in (
            ("linear", [(torch.randn(2, 3), LinearInputContext(torch.zeros(2, 3)))]),
            (
                "attention",
                [
                    (
                        torch.randn(2, 1, 4, 3),
                        AttentionKeyContext(torch.zeros(2, 2, 1, 3), 2),
                    )
                ],
            ),
            (
                "attention",
                [
                    (
                        torch.randn(2, 1, 4, 3),
                        AttentionValueContext(torch.zeros(2, 2, 1, 4), 2),
                    )
                ],
            ),
        ):
            observer = _collect(self._observer(kind), samples)
            torch.testing.assert_close(
                observer.candidate_sse,
                torch.zeros_like(observer.candidate_sse),
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                observer.clip_min_val, observer.candidate_min[:, 0], rtol=0, atol=0
            )
            self._assert_reference(observer, samples)

    def _ready_for_context(self, kind, values):
        observer = self._observer(kind)
        observer.begin_step("range")
        observer.collect(values)
        observer.end_step("range")
        observer.begin_step("candidate_error")
        return observer

    def test_missing_wrong_payload_and_linear_semantic_shapes_reject(self):
        values = torch.ones(2, 3)
        for context, error in (
            ({}, "context|linear_matmul"),
            ({"linear_matmul": torch.ones(2, 3)}, "LinearInputContext|context"),
            ({"linear_matmul": LinearInputContext(torch.ones(3))}, "weight|rank|shape"),
            (
                {"linear_matmul": LinearInputContext(torch.ones(2, 4))},
                "contraction|extent|shape|weight",
            ),
            (
                {"linear_matmul": LinearInputContext(torch.full((2, 3), float("nan")))},
                "finite",
            ),
        ):
            observer = self._ready_for_context("linear", values)
            with self.subTest(context=context):
                with self.assertRaisesRegex(
                    (RuntimeError, ValueError, TypeError), error
                ):
                    observer.observe(Observation(values, context))
        observer = self._ready_for_context("linear", torch.ones(3))
        observer.observe(
            Observation(
                torch.ones(3), {"linear_matmul": LinearInputContext(torch.ones(2, 3))}
            )
        )
        observer.end_step("candidate_error")
        self.assertTrue(observer.collection_complete)

    def test_attention_layout_batch_head_extent_and_gqa_validation(self):
        values = torch.ones(2, 2, 4, 3)
        invalid = [
            AttentionKeyContext(torch.ones(2, 4, 1, 3), 0),
            AttentionKeyContext(torch.ones(2, 4, 1, 3), True),
            AttentionKeyContext(torch.ones(2, 4, 1, 3), 1.5),  # type: ignore[arg-type]
            AttentionKeyContext(torch.ones(1, 4, 1, 3), 2),
            AttentionKeyContext(torch.ones(2, 3, 1, 3), 2),
            AttentionKeyContext(torch.ones(2, 4, 1, 4), 2),
            AttentionKeyContext(torch.ones(2, 4, 3), 2),
            AttentionValueContext(torch.ones(2, 4, 1, 3), 2),
            AttentionValueContext(torch.full((2, 4, 1, 4), float("inf")), 2),
            LinearInputContext(torch.ones(2, 3)),
        ]
        for payload in invalid:
            with self.subTest(payload=payload):
                observer = self._ready_for_context("attention", values)
                with self.assertRaisesRegex(
                    (RuntimeError, ValueError, TypeError),
                    "context|rank|shape|batch|head|extent|kv_rep|finite|group|Attention",
                ):
                    observer.observe(Observation(values, {"attention_matmul": payload}))
        observer = self._ready_for_context("attention", values.reshape(4, 4, 3))
        with self.assertRaisesRegex(
            (RuntimeError, ValueError, TypeError), "rank|shape|layout|canonical"
        ):
            observer.observe(
                Observation(
                    values.reshape(4, 4, 3),
                    {
                        "attention_matmul": AttentionKeyContext(
                            torch.ones(2, 4, 1, 3), 2
                        )
                    },
                )
            )

    def test_device_nonfloating_and_scalar_input_contexts_reject(self):
        values = torch.ones(2, 3)
        for payload, pattern in (
            (LinearInputContext(torch.ones(2, 3, device="meta")), "device"),
            (LinearInputContext(torch.ones(2, 3, dtype=torch.int64)), "floating"),
        ):
            observer = self._ready_for_context("linear", values)
            with self.assertRaisesRegex((TypeError, ValueError, RuntimeError), pattern):
                observer.observe(Observation(values, {"linear_matmul": payload}))
        observer = self._ready_for_context("linear", torch.tensor(1.0))
        with self.assertRaisesRegex(ValueError, "input|contraction|extent"):
            observer.observe(
                Observation(
                    torch.tensor(1.0),
                    {"linear_matmul": LinearInputContext(torch.ones(2, 3))},
                )
            )

    def test_affine_dtype_policy_and_statistics_dtype_moves(self):
        for dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                values = torch.tensor([[-1.2, 0.3, 2.0], [1.0, -0.2, 0.5]], dtype=dtype)
                samples = [
                    (
                        values,
                        LinearInputContext(
                            torch.tensor([[1.0, 0.2, -0.7]], dtype=torch.float64)
                        ),
                    )
                ]
                observer = self._collect_with_budget_warning(
                    self._observer(search_chunk_size=2), samples
                )
                self._assert_reference(observer, samples)
                self.assertEqual(observer.fake_quant(values).dtype, dtype)
        observer = _collect(
            self._observer(),
            [(torch.randn(2, 3), LinearInputContext(torch.randn(2, 3)))],
        )
        before = observer.candidate_sse.clone()
        scales = observer.candidate_scale.clone()
        for method in ("half", "bfloat16", "float", "double"):
            getattr(observer, method)()
            self.assertEqual(observer.candidate_sse.dtype, torch.float64)
            self.assertEqual(observer.candidate_scale.dtype, torch.float32)
            torch.testing.assert_close(observer.candidate_sse, before, rtol=0, atol=0)
            torch.testing.assert_close(observer.candidate_scale, scales, rtol=0, atol=0)

    def test_symmetric_signed_grids_use_actual_affine_execution(self):
        values = torch.tensor([[-2.0, 0.25, 4.0], [-0.75, -1.0, 0.5]])
        samples = [(values, LinearInputContext(torch.tensor([[1.0, 2.0, -0.5]])))]
        observer = MSEMatMulObserver(
            name="signed symmetric",
            dtype=INT4,
            qscheme=QScheme.PER_TENSOR_SYMM,
            num_grid=8,
            search_chunk_size=1,
        )
        self._collect_with_budget_warning(observer, samples)
        self._assert_reference(observer, samples)
        frozen_zero_point = observer.require_frozen().zero_point
        assert frozen_zero_point is not None
        self.assertTrue((frozen_zero_point == 0).all())

    def test_attention_counterpart_updates_are_not_cached_or_retained(self):
        for payload_type in (AttentionKeyContext, AttentionValueContext):
            values = torch.randn(1, 1, 4, 3, requires_grad=True)
            operand = torch.randn(
                1,
                2,
                1,
                3 if payload_type is AttentionKeyContext else 4,
                requires_grad=True,
            )
            payload = payload_type(operand, 2)
            values_ref, operand_ref = weakref.ref(values), weakref.ref(operand)
            observer = self._ready_for_context("attention", values)
            observer.observe(Observation(values, {"attention_matmul": payload}))
            initial = observer.candidate_sse.clone()
            with torch.no_grad():
                operand.mul_(2)
            observer.observe(Observation(values, {"attention_matmul": payload}))
            observer.end_step("candidate_error")
            torch.testing.assert_close(
                observer.candidate_sse, initial * 5, rtol=1e-12, atol=1e-12
            )
            del values, operand, payload
            gc.collect()
            self.assertIsNone(values_ref())
            self.assertIsNone(operand_ref())

    def test_authoritative_state_and_frozen_checkpoint_need_no_context(self):
        values = torch.tensor([[-1.0, 0.25, 2.0]])
        for kind in ("linear", "attention"):
            observer = self._observer(kind)
            observer.load_qparams(
                torch.tensor(0.25), torch.tensor(4, dtype=torch.int32), lock=True
            )
            observer.observe(Observation(values, {}))
            self.assertEqual(observer.candidate_sse.numel(), 0)
            state = observer.derive_candidate()
            self.assertEqual(state.provenance, "imported")
            self.assertTrue(state.locked)
            torch.testing.assert_close(state.scale, torch.tensor(0.25), rtol=0, atol=0)
        observer = self._collect_with_budget_warning(
            self._observer(search_chunk_size=2),
            [(values, LinearInputContext(torch.ones(2, 3)))],
        )
        observer.compute_qparams()
        checkpoint = copy.deepcopy(observer.state_dict())
        base_checkpoint = DatasetMSEObserver(name=observer.name).state_dict()
        self.assertEqual(checkpoint.keys(), base_checkpoint.keys())
        self.assertEqual(
            checkpoint["_extra_state"].keys(), base_checkpoint["_extra_state"].keys()
        )
        restored = self._observer(search_chunk_size=2)
        restored.load_state_dict(checkpoint, strict=True)
        before = restored.candidate_sse.clone()
        restored.observe(Observation(values, {}))
        torch.testing.assert_close(restored.candidate_sse, before, rtol=0, atol=0)
        torch.testing.assert_close(
            restored.fake_quant(values), observer.fake_quant(values), rtol=0, atol=0
        )

    def test_borrowed_context_graph_not_retained_and_live_inplace_weight_is_rescored(
        self,
    ):
        values = torch.randn(2, 3, requires_grad=True)
        weight = torch.randn(2, 3, requires_grad=True)
        refs = weakref.ref(values), weakref.ref(weight)
        observer = self._observer()
        observer.begin_step("range")
        observer.collect(values)
        observer.end_step("range")
        observer.begin_step("candidate_error")
        payload = LinearInputContext(weight)
        observer.observe(Observation(values, {"linear_matmul": payload}))
        initial = observer.candidate_sse.clone()
        with torch.no_grad():
            weight.mul_(2)
        observer.observe(Observation(values, {"linear_matmul": payload}))
        observer.end_step("candidate_error")
        torch.testing.assert_close(
            observer.candidate_sse, initial * 5, rtol=1e-12, atol=1e-12
        )
        for name, buffer in observer.named_buffers():
            self.assertIsNone(buffer.grad_fn, name)
            self.assertFalse(buffer.requires_grad, name)
        del values, weight, payload
        gc.collect()
        self.assertIsNone(refs[0]())
        self.assertIsNone(refs[1]())
        restored = self._observer()
        restored.load_state_dict(copy.deepcopy(observer.state_dict()))
        with self.assertRaisesRegex(RuntimeError, "reset|recalibrat|fresh"):
            restored.derive_candidate()
        restored.reset()
        samples = [(torch.ones(1, 3), LinearInputContext(torch.zeros(2, 3)))]
        _collect(restored, samples)
        self.assertTrue((restored.candidate_sse == 0).all())
