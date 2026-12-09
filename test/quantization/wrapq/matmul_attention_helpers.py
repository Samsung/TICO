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

These helpers own only the family-independent recording and scoring of the
operands a wrapper delivers during the `candidate_error` collection step, so
every family test asserts the same canonical-layout, per-forward grouping, and
reconstruction contract. See the
[WrapQ contract](../../../tico/quantization/wrapq/README.md#matmul-aware-calibration).
"""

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

from test.quantization.wrapq.test_matmul_calibration import _reference_loss


def capture_attention_matmul(
    prepared: torch.nn.Module,
    wrapper: torch.nn.Module,
    samples: Sequence[Any],
    forward_fn: Callable[[torch.nn.Module, Any], Any],
):
    """Calibrate once while recording every delivered attention operand.

    Returns `(report, calls, groups)`:

    - `calls`: `(observer, observed tensor, payload)` records collected while the
      `candidate_error` step was active, in observation order.
    - `groups`: one dict of `observer -> [record]` per wrapper forward call, so a
      test can check what one forward delivered together. Deliveries that share
      one forward must describe one operand layout (same rank and non-temporal
      dimensions, same `kv_rep`), because the chunked observer accumulator scores
      them with a single shared sample counter.
    """
    calls: list[tuple[Any, torch.Tensor, Any]] = []
    groups: list[dict[Any, list[tuple[torch.Tensor, Any]]]] = []
    original_observe = MSEBatchedMatMulObserver._observe
    inner_forward = wrapper.forward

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
        return original_observe(observer, observation)

    def grouped_forward(*args, **kwargs):
        groups.append({})
        return inner_forward(*args, **kwargs)

    with (
        patch.object(MSEBatchedMatMulObserver, "_observe", record),
        patch.object(wrapper, "forward", grouped_forward),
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
    """Unchunked reconstruction SSE per candidate, independent of the observer."""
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
