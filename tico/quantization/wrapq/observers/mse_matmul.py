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

"""Dataset-wide affine candidate searches using matmul reconstruction error."""

import math
from typing import Optional

import torch

from tico.quantization.wrapq.dtypes import DType, UINT8
from tico.quantization.wrapq.observers.base import CollectionStep, Observation
from tico.quantization.wrapq.observers.dataset_mse import DatasetMSEObserver
from tico.quantization.wrapq.observers.matmul_context import (
    AttentionKeyContext,
    AttentionValueContext,
    LinearInputContext,
)
from tico.quantization.wrapq.qscheme import QScheme


class _MatMulObserverBase(DatasetMSEObserver):
    """Fixed per-tensor candidates; no operands or Gram matrices are retained."""

    supports_attention_mask = False
    context_key: str

    def __init__(
        self,
        *,
        name: str,
        dtype: DType = UINT8,
        qscheme: QScheme = QScheme.PER_TENSOR_ASYMM,
        channel_axis: Optional[int] = None,
        num_grid: int = 80,
        search_chunk_size: int = 1 << 20,
    ) -> None:
        if qscheme.is_per_channel() or channel_axis is not None:
            raise ValueError(
                "Matmul-aware activation observers require per-tensor quantization without channel_axis."
            )
        super().__init__(
            name=name,
            dtype=dtype,
            qscheme=qscheme,
            num_grid=num_grid,
            search_chunk_size=search_chunk_size,
        )

    def collection_steps(self) -> tuple[CollectionStep, ...]:
        return CollectionStep("range"), CollectionStep(
            "candidate_error", required_context=frozenset({self.context_key})
        )

    def _apply(self, fn, recurse=True):
        # Search grids must retain the execution kernel's float32 proposal
        # arithmetic and FP64 accumulated loss under module dtype moves.
        names = ("min_val", "max_val", *self._SEARCH_BUFFERS)
        saved = {name: getattr(self, name) for name in names if hasattr(self, name)}
        result = super()._apply(fn, recurse=recurse)
        for name, value in saved.items():
            setattr(self, name, value.to(device=getattr(self, name).device))
        return result

    def _flat_chunks(self, tensor):
        if tensor.is_contiguous():
            flat = tensor.view(-1)
            for start in range(0, tensor.numel(), self.search_chunk_size):
                yield flat[start : start + self.search_chunk_size]
        else:
            for start in range(0, tensor.numel(), self.search_chunk_size):
                indices = torch.arange(
                    start,
                    min(start + self.search_chunk_size, tensor.numel()),
                    device=tensor.device,
                )
                yield tensor[torch.unravel_index(indices, tensor.shape)]

    def _validate_operand(self, tensor, x, label):
        if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
            raise TypeError(
                f"Observer {self.name!r}: {label} must be a real floating tensor."
            )
        if tensor.device != x.device:
            raise ValueError(
                f"Observer {self.name!r}: {label} device must match the observed tensor device."
            )
        if not tensor.numel():
            raise ValueError(
                f"Observer {self.name!r}: {label} must have nonempty extents."
            )
        if any(
            not bool(torch.isfinite(chunk).all()) for chunk in self._flat_chunks(tensor)
        ):
            raise ValueError(
                f"Observer {self.name!r}: {label} contains nonfinite values."
            )

    def _residual(self, values, candidate):
        quantized = torch.fake_quantize_per_tensor_affine(
            values,
            self.candidate_scale[0, candidate],
            self.candidate_zp[0, candidate],
            self.dtype.qmin,
            self.dtype.qmax,
        )
        return values.to(torch.float64) - quantized.to(torch.float64)

    @torch.no_grad()
    def _observe(self, observation: Observation) -> None:
        assert self.active_collection_step is not None
        if self.active_collection_step.name == "range":
            super()._observe(observation)
            return
        self._check_candidate_policy()
        x = observation.tensor
        self._validate_operand(x, x, "observed activation")
        payload = observation.context[self.context_key]
        self._validate_context(x, payload)
        self._align_collection_device(x.device)
        self._accumulate_matmul(x, payload)
        self.element_count[0] += x.numel()

    def _validate_context(self, x, payload):
        raise NotImplementedError

    def _accumulate_matmul(self, x, payload):
        raise NotImplementedError


class MSEMatMulObserver(_MatMulObserverBase):
    """Choose a grid by dataset-wide ||(X-Q(X)) @ W.T||_F squared.

    X has layout [..., K], and borrowed LinearInputContext.weight is the live
    [O, K] operand. The full reconstruction loss includes off-diagonal Gram
    terms. Neither a Gram matrix nor an activation is stored. Contraction chunks
    are summed into each output before squaring, preserving cross terms.
    """

    context_key = "linear_matmul"

    def _validate_context(self, x, payload):
        if not isinstance(payload, LinearInputContext):
            raise TypeError(
                f"Observer {self.name!r}: linear_matmul requires LinearInputContext."
            )
        weight = payload.weight
        self._validate_operand(weight, x, "linear weight")
        if x.ndim < 1 or weight.ndim != 2 or x.shape[-1] != weight.shape[1]:
            raise ValueError(
                f"Observer {self.name!r}: Linear input [..., K] requires weight [O, K] with the same contraction extent."
            )

    def _accumulate_matmul(self, x, payload):
        weight = payload.weight
        outputs, contraction = weight.shape
        output_block = max(1, min(outputs, math.isqrt(self.search_chunk_size)))
        contraction_block = max(1, self.search_chunk_size // output_block)
        # Enumerate logical rows without making a full copy for noncontiguous X.
        rows = math.prod(x.shape[:-1])
        contiguous_rows = x.view(-1, contraction) if x.is_contiguous() else None
        for candidate in range(self.candidate_scale.shape[1]):
            for row in range(rows):
                if contiguous_rows is not None:
                    values = contiguous_rows[row]
                elif x.ndim == 1:
                    values = x
                else:
                    index = torch.unravel_index(
                        torch.tensor(row, device=x.device), x.shape[:-1]
                    )
                    values = x[index]
                for out_start in range(0, outputs, output_block):
                    out_end = min(out_start + output_block, outputs)
                    reconstructed = torch.zeros(
                        out_end - out_start, dtype=torch.float64, device=x.device
                    )
                    for start in range(0, contraction, contraction_block):
                        end = min(start + contraction_block, contraction)
                        error = self._residual(values[start:end], candidate)
                        reconstructed += (
                            weight[out_start:out_end, start:end].double() @ error
                        )
                    self.candidate_sse[0, candidate] += reconstructed.square().sum()


class MSEBatchedMatMulObserver(_MatMulObserverBase):
    """Per-tensor GQA key/value grids minimizing local output reconstruction.

    Canonical K/V layout is [B,Hkv,Tkv,D]. Post-RoPE query layout is
    [B,Hkv*R,Tq,D]; probability layout is [B,Hkv*R,Tq,Tkv]. Every query head
    contributes once to its associated KV head, within its own batch. Tq can
    differ from Tkv, including decode Tq=1. No batch broadcasting is supported.
    Unrolled callers may deliver [B,1,Tkv,D] with its R paired query heads.

    Key loss reconstructs local QK scores, not the full softmax output. Value
    loss reconstructs P@V using all present KV columns, including past tokens.
    Output tiles accumulate the complete contracted dimension before squaring.
    No Tkv-by-Tkv Gram is constructed, and all temporary tiles are bounded by
    search_chunk_size elements (individual buffers, not total process memory).
    """

    context_key = "attention_matmul"

    def _validate_context(self, x, payload):
        if not isinstance(payload, (AttentionKeyContext, AttentionValueContext)):
            raise TypeError(
                f"Observer {self.name!r}: attention_matmul requires AttentionKeyContext or AttentionValueContext."
            )
        if (
            isinstance(payload.kv_rep, bool)
            or not isinstance(payload.kv_rep, int)
            or payload.kv_rep <= 0
        ):
            raise ValueError(
                f"Observer {self.name!r}: kv_rep must be a positive integer."
            )
        operand = (
            payload.query
            if isinstance(payload, AttentionKeyContext)
            else payload.probabilities
        )
        self._validate_operand(operand, x, "attention counterpart")
        if x.ndim != 4 or operand.ndim != 4:
            raise ValueError(
                f"Observer {self.name!r}: attention tensors require canonical rank-4 layouts."
            )
        if (
            x.shape[0] != operand.shape[0]
            or operand.shape[1] != x.shape[1] * payload.kv_rep
        ):
            raise ValueError(
                f"Observer {self.name!r}: attention batch/head mapping requires matching B and Hq = Hkv * kv_rep; broadcast is unsupported."
            )
        extent = (
            x.shape[-1] if isinstance(payload, AttentionKeyContext) else x.shape[-2]
        )
        if operand.shape[-1] != extent:
            raise ValueError(
                f"Observer {self.name!r}: attention counterpart has incompatible contraction extent."
            )

    def _accumulate_matmul(self, x, payload):
        for candidate in range(self.candidate_scale.shape[1]):
            for batch in range(x.shape[0]):
                for head in range(x.shape[1]):
                    values = x[batch, head]
                    for replica in range(payload.kv_rep):
                        query_head = head * payload.kv_rep + replica
                        if isinstance(payload, AttentionKeyContext):
                            self._key_error(
                                values, payload.query[batch, query_head], candidate
                            )
                        else:
                            self._value_error(
                                values,
                                payload.probabilities[batch, query_head],
                                candidate,
                            )

    def _key_error(self, values, query, candidate):
        query_block = max(1, min(query.shape[0], math.isqrt(self.search_chunk_size)))
        contraction_block = max(1, self.search_chunk_size // query_block)
        for token in range(values.shape[0]):
            for query_start in range(0, query.shape[0], query_block):
                query_end = min(query_start + query_block, query.shape[0])
                reconstructed = torch.zeros(
                    query_end - query_start, dtype=torch.float64, device=values.device
                )
                for start in range(0, values.shape[1], contraction_block):
                    end = min(start + contraction_block, values.shape[1])
                    error = self._residual(values[token, start:end], candidate)
                    reconstructed += (
                        query[query_start:query_end, start:end].double() @ error
                    )
                self.candidate_sse[0, candidate] += reconstructed.square().sum()

    def _value_error(self, values, probabilities, candidate):
        value_block = max(1, min(values.shape[1], math.isqrt(self.search_chunk_size)))
        contraction_block = max(1, self.search_chunk_size // value_block)
        for query in range(probabilities.shape[0]):
            for value_start in range(0, values.shape[1], value_block):
                value_end = min(value_start + value_block, values.shape[1])
                reconstructed = torch.zeros(
                    value_end - value_start, dtype=torch.float64, device=values.device
                )
                for start in range(0, values.shape[0], contraction_block):
                    end = min(start + contraction_block, values.shape[0])
                    error = self._residual(
                        values[start:end, value_start:value_end], candidate
                    )
                    reconstructed += probabilities[query, start:end].double() @ error
                self.candidate_sse[0, candidate] += reconstructed.square().sum()
