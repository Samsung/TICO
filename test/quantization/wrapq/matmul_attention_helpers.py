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

"""Shared capture helpers for family `attention_matmul` calibration tests.

Observer deliveries and executed QK/PV operands are captured separately. After
matching their values and GQA association per forward, the validated deliveries
can be used for an independent FP64 reconstruction SSE calculation. See the
[WrapQ contract](../../../tico/quantization/wrapq/README.md#matmul-aware-calibration).
"""

from contextlib import contextmanager
from typing import Any, Callable, Iterable, Sequence
from unittest.mock import patch

import torch

from tico.quantization import calibrate
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.observers.matmul_context import (
    AttentionKeyContext,
    AttentionValueContext,
)
from tico.quantization.wrapq.observers.mse_matmul import MSEBatchedMatMulObserver
from torch.overrides import TorchFunctionMode

from test.quantization.wrapq.test_matmul_calibration import _reference_loss


class _AttentionOperands(TorchFunctionMode):
    """Record explicit QK -> softmax -> PV calls in one attention layout method.

    TorchFunctionMode sees projections as F.linear, without descending into their
    implementation. Only explicit matmuls are recorded; observer reconstruction
    is suspended separately. Operation order and softmax delimit QK/PV, even when
    projection, QK and PV shapes happen to coincide.
    """

    def __init__(self):
        super().__init__()
        self.qk: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.pv: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.phase = "QK"
        self.suspended = False

    @contextmanager
    def pause(self):
        previous = self.suspended
        self.suspended = True
        try:
            yield
        finally:
            self.suspended = previous

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if not self.suspended:
            if func in (torch.Tensor.matmul, torch.matmul):
                assert self.phase in ("QK", "PV"), self.phase
                left, right = args
                records = self.qk if self.phase == "QK" else self.pv
                records.append((left.detach().clone(), right.detach().clone()))
                self.phase = "softmax" if self.phase == "QK" else "QK"
            elif func is torch.softmax:
                assert self.phase == "softmax", self.phase
                self.phase = "PV"
        return func(*args, **(kwargs or {}))


def _validate_attention_operands(
    group,
    trace: _AttentionOperands,
    wrapper,
    *,
    layout: str,
    num_kv_heads: int,
    kv_rep: int,
    query_heads_per_matmul: int,
):
    """Match deliveries to arithmetic positions, preserving head and token order.

    Family tests specify how many head-major query rows an unrolled matmul groups.
    Expected operands come only from executed matmuls and that fixture geometry,
    never from the payloads under test. Repeated K/V heads are compared in full,
    including every consumed cache column in connected decode.
    """
    num_heads = num_kv_heads * kv_rep
    expected_pairs = 1 if layout == "batched" else num_heads // query_heads_per_matmul
    assert len(trace.qk) == len(trace.pv) == expected_pairs
    assert trace.phase == "QK", trace.phase

    def canonical(records, *, key):
        left_heads, right_heads = [], []
        for left, right in records:
            if key:
                right = right.transpose(-2, -1)
            if layout == "unrolled":
                batch, rows, width = left.shape
                # Qwen uses one head per matmul; Gemma groups head-major rows.
                left = left.reshape(batch, query_heads_per_matmul, -1, width)
                right = right.unsqueeze(1).expand(-1, query_heads_per_matmul, -1, -1)
                assert rows % query_heads_per_matmul == 0
            left_heads.append(left)
            right_heads.append(right)
        return torch.cat(left_heads, dim=1), torch.cat(right_heads, dim=1)

    query, key = canonical(trace.qk, key=True)
    probabilities, value = canonical(trace.pv, key=False)
    assert query.shape[1] == probabilities.shape[1] == num_heads
    assert key.shape[1] == value.shape[1] == num_heads
    assert query.shape[-2] == probabilities.shape[-2]
    assert key.shape[-2] == value.shape[-2] == probabilities.shape[-1]

    # Keep these tiny fixtures discriminating: a zero query, uniform P, or
    # identical KV groups could conceal a wiring/mapping regression.
    assert torch.count_nonzero(query) > 0
    assert not torch.equal(
        probabilities, probabilities[..., :1].expand_as(probabilities)
    )
    for operand in (query, probabilities, key, value):
        assert not torch.equal(operand[:, :kv_rep], operand[:, kv_rep : 2 * kv_rep])

    for observer, actual_left, actual_right, label in (
        (wrapper.obs_present_key, query, key, "Q"),
        (wrapper.obs_present_value, probabilities, value, "P"),
    ):
        records = group[observer]
        assert len(records) == (num_kv_heads if layout == "unrolled" else 1)
        assert all(payload.kv_rep == kv_rep for _, payload in records)
        observed = torch.cat([values for values, _ in records], dim=1)
        delivered = torch.cat(
            [
                payload.query if label == "Q" else payload.probabilities
                for _, payload in records
            ],
            dim=1,
        )
        # Compare semantic head mapping, not storage or aliasing properties.
        torch.testing.assert_close(
            observed.repeat_interleave(kv_rep, dim=1),
            actual_right,
            rtol=0,
            atol=0,
            msg=f"attention operand mismatch: {'K' if label == 'Q' else 'V'}",
        )
        torch.testing.assert_close(
            delivered,
            actual_left,
            rtol=0,
            atol=0,
            msg=f"attention operand mismatch: {label}",
        )


def capture_attention_matmul(
    prepared: torch.nn.Module,
    wrapper: torch.nn.Module,
    samples: Sequence[Any],
    forward_fn: Callable[[torch.nn.Module, Any], Any],
    *,
    layout: str,
    num_kv_heads: int,
    kv_rep: int,
    query_heads_per_matmul: int,
):
    """Calibrate, capture deliveries and arithmetic, and validate correspondence.

    Returns `(report, calls, groups)`:

    - `calls`: `(observer, observed tensor, payload)` records collected while the
      `candidate_error` step was active, in observation order.
    - `groups`: one dict of `observer -> [record]` per wrapper forward call, so a
      test can check what one forward delivered together. Per-forward grouping
      matches deliveries to executed matmuls, regardless of whether context was
      delivered before or after the corresponding arithmetic. It does not imply
      any shared per-forward sample counter in the observer.

    Only the selected attention layout method is traced. Before a forward's
    records are returned, all delivered K/V and Q/P values are checked against
    its independently captured arithmetic operands.
    """
    calls: list[tuple[Any, torch.Tensor, Any]] = []
    groups: list[dict[Any, list[tuple[torch.Tensor, Any]]]] = []
    original_observe = MSEBatchedMatMulObserver._observe
    inner_forward = wrapper.forward
    method_name = "_forward_" + layout
    attention_forward = getattr(wrapper, method_name)
    traces: list[_AttentionOperands] = []

    def record(observer, observation):
        step = observer.active_collection_step
        if step is not None and step.name == "candidate_error":
            values = observation.tensor
            payload = observation.context["attention_matmul"]
            is_key = observer is wrapper.obs_present_key
            assert is_key == isinstance(
                payload, AttentionKeyContext
            ), f"observer {observer.name} received the wrong payload kind"
            counterpart = payload.query if is_key else payload.probabilities
            # Canonical layouts: K/V [B,Hkv,Tkv,D] plus its counterpart
            # [B,Hkv*kv_rep,...] carrying the contraction extent of the matmul.
            assert values.ndim == 4, tuple(values.shape)
            assert counterpart.ndim == 4, tuple(counterpart.shape)
            assert payload.kv_rep > 0
            assert counterpart.shape[0] == values.shape[0], (
                tuple(counterpart.shape),
                tuple(values.shape),
            )
            assert counterpart.shape[1] == values.shape[1] * payload.kv_rep, (
                tuple(counterpart.shape),
                tuple(values.shape),
            )
            extent = values.shape[-1] if is_key else values.shape[-2]
            assert counterpart.shape[-1] == extent, (
                tuple(counterpart.shape),
                tuple(values.shape),
            )
            assert counterpart.device == values.device
            record_group = groups[-1] if groups else {}
            snapshot = (
                AttentionKeyContext(counterpart.detach().clone(), payload.kv_rep)
                if is_key
                else AttentionValueContext(counterpart.detach().clone(), payload.kv_rep)
            )
            entry = (observer, values.detach().clone(), snapshot)
            calls.append(entry)
            record_group.setdefault(observer, []).append((entry[1], snapshot))
        with traces[-1].pause():
            return original_observe(observer, observation)

    def traced_attention(*args, **kwargs):
        with traces[-1]:
            return attention_forward(*args, **kwargs)

    def grouped_forward(*args, **kwargs):
        groups.append({})
        traces.append(_AttentionOperands())
        result = inner_forward(*args, **kwargs)
        if groups[-1]:
            _validate_attention_operands(
                groups[-1],
                traces[-1],
                wrapper,
                layout=layout,
                num_kv_heads=num_kv_heads,
                kv_rep=kv_rep,
                query_heads_per_matmul=query_heads_per_matmul,
            )
        return result

    with (
        patch.object(MSEBatchedMatMulObserver, "_observe", record),
        patch.object(wrapper, "forward", grouped_forward),
        patch.object(wrapper, method_name, traced_attention),
    ):
        report = calibrate(
            prepared, data_factory=lambda: iter(samples), forward_fn=forward_fn
        )
    return report, calls, groups


def nonempty_groups(
    groups: Iterable[dict[Any, list[tuple[torch.Tensor, Any]]]],
) -> list[dict[Any, list[tuple[torch.Tensor, Any]]]]:
    """Drop the forward calls of passes that collected a different step."""
    return [group for group in groups if group]


def group_by_observer(
    calls: Iterable[tuple[Any, torch.Tensor, Any]],
) -> dict[Any, list[tuple[torch.Tensor, Any]]]:
    """Group recorded `(observer, tensor, payload)` calls per observer."""
    grouped: dict[Any, list[tuple[torch.Tensor, Any]]] = {}
    for observer, values, payload in calls:
        grouped.setdefault(observer, []).append((values, payload))
    return grouped


def reference_sse(
    observer: MSEBatchedMatMulObserver,
    calls: Sequence[tuple[torch.Tensor, Any]],
    dtype: DType,
) -> torch.Tensor:
    """FP64 SSE using deliveries already validated against executed operands.

    The reconstruction formula is independent of observer scoring; candidate
    scales/zero points are intentionally shared with the observer's grid.
    """
    return torch.stack(
        [
            sum(
                _reference_loss(
                    values,
                    payload,
                    observer.candidate_scale[0, candidate],
                    observer.candidate_zp[0, candidate],
                    dtype,
                )
                for values, payload in calls
            )
            for candidate in range(observer.candidate_scale.shape[1])
        ]
    )


def saw_decode_step(calls: Sequence[tuple[torch.Tensor, Any]]) -> bool:
    """Whether one record came from a connected decode step (`Tq=1 < Tkv`)."""
    return any(
        (
            values.shape[-2] > payload.query.shape[-2]
            if isinstance(payload, AttentionKeyContext)
            else values.shape[-2] > payload.probabilities.shape[-2]
        )
        for values, payload in calls
    )
