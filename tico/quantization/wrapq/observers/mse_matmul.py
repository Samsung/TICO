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
import warnings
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

    def reset(self) -> None:
        super().reset()
        self._warned_small_budget = False

    def collection_steps(self) -> tuple[CollectionStep, ...]:
        return CollectionStep("range"), CollectionStep(
            "candidate_error", required_context=frozenset({self.context_key})
        )

    def _flat_chunks(self, tensor):
        if tensor.numel() <= self.search_chunk_size:
            yield tensor
        elif tensor.ndim <= 1 or tensor.is_contiguous():
            flat = tensor.view(-1)
            for start in range(0, tensor.numel(), self.search_chunk_size):
                yield flat[start : start + self.search_chunk_size]
        else:
            # Borrow strided slices rather than allocating rank * chunk index
            # matrices (or a complete contiguous copy) for validation.
            block = max(1, self.search_chunk_size // math.prod(tensor.shape[1:]))
            for index in range(0, tensor.shape[0], block):
                if block == 1:
                    yield from self._flat_chunks(tensor[index])
                else:
                    yield from self._flat_chunks(tensor[index : index + block])

    def _counterpart(self, tensor):
        # Reuse a small FP64 operand for this observation only. Large operands
        # stay borrowed; _matrix_error converts their bounded slices on demand.
        return tensor.double() if tensor.numel() <= self.search_chunk_size else tensor

    def _matrix_error(self, values, counterparts, candidate):
        """Sum ||E @ C.T||² for [rows,K] values and [replicas,N,K] C.

        When one contracted row fits, cache full-contraction residual slabs
        outside every counterpart/output tile and GQA replica. Otherwise retain
        one output tile and accumulate all contraction chunks before squaring.
        Every newly allocated numerical tensor has at most search_chunk_size
        elements; this bounds individual buffers, not their combined footprint.
        """
        budget = self.search_chunk_size
        rows, contraction = values.shape
        columns = counterparts.shape[1]
        total = values.new_zeros((), dtype=torch.float64)
        if contraction <= budget:
            row_block = min(rows, budget // contraction)
            column_block = min(columns, budget // max(contraction, row_block))
            for row in range(0, rows, row_block):
                error = self._residual(values[row : row + row_block], candidate)
                for counterpart in counterparts:
                    for column in range(0, columns, column_block):
                        operand = counterpart[column : column + column_block].double()
                        reconstructed = error @ operand.T
                        total += reconstructed.square().sum()
            return total

        # Even a single full-contraction residual row cannot fit. Bounded
        # output tiles require rescoring residual chunks for other tiles; do
        # not retain a list of chunks that would bypass the memory budget.
        row_block = min(rows, math.isqrt(budget))
        column_block = min(columns, math.isqrt(budget))
        contraction_block = budget // max(row_block, column_block)
        for row in range(0, rows, row_block):
            for counterpart in counterparts:
                for column in range(0, columns, column_block):
                    reconstructed = values.new_zeros(
                        (
                            min(row_block, rows - row),
                            min(column_block, columns - column),
                        ),
                        dtype=torch.float64,
                    )
                    for start in range(0, contraction, contraction_block):
                        end = min(start + contraction_block, contraction)
                        error = self._residual(
                            values[row : row + row_block, start:end], candidate
                        )
                        operand = counterpart[
                            column : column + column_block, start:end
                        ].double()
                        reconstructed += error @ operand.T
                    total += reconstructed.square().sum()
        return total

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
        contraction = self._validate_context(x, payload)
        if contraction > self.search_chunk_size and not self._warned_small_budget:
            self._warned_small_budget = True
            warnings.warn(
                f"Observer {self.diagnostic_name!r}: contraction extent {contraction} exceeds "
                f"search_chunk_size={self.search_chunk_size}. This can increase "
                "residual recomputation and small FP64 matmul calls. Increase "
                "search_chunk_size to avoid the tiled fallback.",
                UserWarning,
                stacklevel=4,
            )
        self._align_collection_device(x.device)
        self._accumulate_matmul(x, payload)
        self.element_count[0] += x.numel()

    def _validate_context(self, x, payload) -> int:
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

    def _validate_context(self, x, payload) -> int:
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
        return x.shape[-1]

    def _accumulate_matmul(self, x, payload):
        counterpart = self._counterpart(payload.weight).unsqueeze(0)
        for candidate in range(self.candidate_scale.shape[1]):
            for values in self._matrices(x):
                self.candidate_sse[0, candidate] += self._matrix_error(
                    values, counterpart, candidate
                )

    def _matrices(self, x):
        # Flatten only view-safe storage. For other layouts, borrow matrices
        # from the leading dimensions instead of copying the whole activation.
        if x.is_contiguous() or x.ndim <= 2:
            yield x.view(-1, x.shape[-1])
        else:
            for index in range(x.shape[0]):
                yield from self._matrices(x[index])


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

    def _validate_context(self, x, payload) -> int:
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
        return extent

    def _accumulate_matmul(self, x, payload):
        is_key = isinstance(payload, AttentionKeyContext)
        operand = payload.query if is_key else payload.probabilities
        for batch in range(x.shape[0]):
            for head in range(x.shape[1]):
                values = x[batch, head]
                # ||P @ E_V||_F == ||E_V.T @ P.T||_F. Per-tensor fake
                # quantization is elementwise, so strided V.T tiles use the
                # exact same affine grid and output dtype as V tiles.
                if not is_key:
                    values = values.T
                first = head * payload.kv_rep
                counterparts = self._counterpart(
                    operand[batch, first : first + payload.kv_rep]
                )
                for candidate in range(self.candidate_scale.shape[1]):
                    self.candidate_sse[0, candidate] += self._matrix_error(
                        values, counterparts, candidate
                    )
