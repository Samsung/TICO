# Copyright (c) 2025 Samsung Electronics Co., Ltd. All Rights Reserved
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

from typing import Optional

import torch

from tico.quantization.wrapq.observers.base import ObserverBase
from tico.utils.mx.mx_ops import _reshape_to_blocks, _shared_exponents, quantize_mx


class MXObserver(ObserverBase):
    """MX (micro-scaling) observer: no min/max, no affine qparams."""

    rounding_counts: Optional[torch.Tensor] = None
    rounding_override: Optional[str] = None

    def __init__(
        self,
        *,
        name: str,
        elem_format: str = "int8",
        axis: int = 0,
        shared_exp_method: str = "max",
        round: str = "nearest",
        **base_kwargs,
    ):
        super().__init__(name=name, **base_kwargs)
        self.elem_format = elem_format
        self.axis = axis
        self.shared_exp_method = shared_exp_method
        self.round = round

    def reset(self) -> None:
        # No state to reset
        return

    @torch.no_grad()
    def _update_stats(self, x: torch.Tensor, **kwargs) -> None:
        # No stats required
        return None

    def compute_qparams(self):
        # MX path does not produce affine qparams; keep interface contract.
        return None

    @torch.no_grad()
    def _count_rounding(self, x: torch.Tensor) -> None:
        # MXINT8 uses a shared exponent per 32 elements and six fractional bits.
        blocks, axes, _, _ = _reshape_to_blocks(x, [self.axis], block_size=32)
        exp = _shared_exponents(
            blocks, method=self.shared_exp_method, axes=[axes[0] + 1]
        )
        scaled = blocks / (2 ** exp.clamp_min(-127)) * 64
        ties = scaled.frac().abs() == 0.5
        mismatch = ties & (scaled.trunc().remainder(2) == 0) & (scaled.abs() < 127)

        assert self.rounding_counts is not None
        self.rounding_counts = self.rounding_counts.to(x.device)
        self.rounding_counts[0] += x.numel()  # Exclude block padding.
        self.rounding_counts[1] += ties.sum()
        self.rounding_counts[2] += mismatch.sum()

    def fake_quant(self, x: torch.Tensor) -> torch.Tensor:
        if self.rounding_counts is not None:
            self._count_rounding(x)

        rounding = self.round
        if self.rounding_override == "half_to_even":
            rounding = "even"
        elif self.rounding_override == "half_away_from_zero":
            rounding = "nearest"
        elif self.rounding_override is not None:
            raise ValueError(f"Unknown rounding rule: {self.rounding_override!r}")

        return quantize_mx(
            x,
            elem_format=self.elem_format,
            axis=self.axis,
            shared_exp_method=self.shared_exp_method,
            round=rounding,
        )
