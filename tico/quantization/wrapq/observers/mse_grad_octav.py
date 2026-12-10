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

"""Experimental gradient-magnitude-weighted, dataset-wide OCTAV observer."""

import warnings
from typing import Optional

import torch

from tico.quantization.wrapq.dtypes import DType, UINT8
from tico.quantization.wrapq.observers.base import CollectionStep, Observation
from tico.quantization.wrapq.observers.mse_octav import MSEOCTAVObserver
from tico.quantization.wrapq.observers.octav_solver import solve_weighted_octav
from tico.quantization.wrapq.qscheme import QScheme


class MSEGradOCTAVObserver(MSEOCTAVObserver):
    """Experimental per-tensor OCTAV weighted by ``abs(dL/dx)``.

    The histogram approximates ``sum_i abs(dL/dx_i) * error(x_i)**2``.
    This is a reconstruction proxy, not exact task-loss optimization, a Hessian,
    or a Fisher objective. The complete range pass fixes edges before replay;
    the runner then delivers detached activation/gradient pairs from the same
    execution. Loss reduction determines weighting across examples: use a
    deliberate sum reduction when batch sizes differ.

    Masses and actual weighted first moments accumulate in FP64, without
    per-observation normalization. Exact zeros follow ordinary OCTAV's noise
    convention. A valid collection with zero total gradient mass uses full-range
    MinMax bounds and emits a RuntimeWarning. Disconnected or nonfinite gradients
    are errors. Solver nonconvergence also raises; no clipping-width heuristic
    or silent numerical fallback is applied. Positive mass ratios that cannot
    survive FP64 solver normalization raise an explicit capacity error rather
    than silently dropping their objective terms.

    Only audited runtime floating activation sites are supported by the runner.
    Static parameters, per-channel activations, attention masks, QAT, higher-order
    gradients, distributed execution and checkpoint recomputation are unsupported.
    Construction requires the explicit ``experimental=True`` opt-in.
    """

    hist_nonzero_mass: torch.Tensor
    hist_sample_count: torch.Tensor

    _HISTOGRAM_BUFFERS = (
        *MSEOCTAVObserver._HISTOGRAM_BUFFERS,
        "hist_nonzero_mass",
        "hist_sample_count",
    )

    def __init__(
        self,
        *,
        name: str,
        dtype: DType = UINT8,
        qscheme: QScheme = QScheme.PER_TENSOR_ASYMM,
        channel_axis: Optional[int] = None,
        num_bins: Optional[int] = None,
        max_iters: int = 100,
        tolerance: float = 1e-6,
        histogram_chunk_size: int = 65536,
        experimental: bool = False,
    ) -> None:
        if experimental is not True:
            raise ValueError("MSEGradOCTAVObserver requires experimental=True.")
        if qscheme.is_per_channel() or channel_axis is not None:
            raise ValueError(
                "MSEGradOCTAVObserver supports only per-tensor activations."
            )
        self.experimental = True
        super().__init__(
            name=name,
            dtype=dtype,
            qscheme=qscheme,
            channel_axis=None,
            num_bins=num_bins,
            max_iters=max_iters,
            tolerance=tolerance,
            histogram_chunk_size=histogram_chunk_size,
        )

    def collection_steps(self) -> tuple[CollectionStep, ...]:
        return (
            CollectionStep("range"),
            CollectionStep("gradient_histogram", requires_grad=True),
        )

    def reset(self) -> None:
        super().reset()
        if hasattr(self, "hist_count"):
            self.hist_count = self.hist_count.to(torch.float64)
            self.zero_count = self.zero_count.to(torch.float64)
            self.hist_sample_count = self.hist_sample_count.to(torch.int64)

    @torch.no_grad()
    def _update_stats(self, x: torch.Tensor) -> None:
        step = self.active_collection_step
        if step is not None and step.requires_grad:
            raise RuntimeError(
                f"Observer {self.name!r}, step {step.name!r}: a completed activation/gradient pair from the calibration runner is required."
            )
        super()._update_stats(x)

    @torch.no_grad()
    def _observe(self, observation: Observation) -> None:
        step = self.active_collection_step
        if step is None or not step.requires_grad:
            super()._observe(observation)
            return
        x, gradient = observation.tensor, observation.gradient
        if not isinstance(gradient, torch.Tensor):
            raise RuntimeError(f"Observer {self.name!r}: missing gradient payload.")
        if (
            not x.is_floating_point()
            or not gradient.is_floating_point()
            or gradient.shape != x.shape
            or gradient.device != x.device
        ):
            raise RuntimeError(
                f"Observer {self.name!r}: gradient must be a real floating tensor with the activation's shape and device."
            )
        for name in ("min_val", "max_val", *self._HISTOGRAM_BUFFERS):
            value = getattr(self, name)
            if value.device != x.device:
                setattr(self, name, value.to(device=x.device))
        self._check_histogram_policy()
        for activation_chunk, gradient_chunk in zip(
            self._chunks(x), self._chunks(gradient)
        ):
            # Convert both operands before abs/product/reductions, so finite
            # fp16/bf16 values do not overflow in their source dtype first.
            values = activation_chunk.to(torch.float64)
            weights = gradient_chunk.to(torch.float64).abs()
            if not bool(torch.isfinite(values).all() & torch.isfinite(weights).all()):
                raise RuntimeError(
                    f"Observer {self.name!r}: nonfinite activation or gradient payload."
                )
            if bool(((values < self.min_val[0]) | (values > self.max_val[0])).any()):
                raise RuntimeError(
                    f"Observer {self.name!r}: gradient histogram replay input is outside the fixed range."
                )
            bins = torch.bucketize(
                values, self.hist_edges[0, 1:-1].contiguous(), right=True
            )
            products = weights * values
            if bool(((weights > 0) & (values != 0) & (products == 0)).any()):
                raise RuntimeError(
                    f"Observer {self.name!r}: weighted product underflow exceeds float64 storage capacity."
                )
            self.hist_sum[0].scatter_add_(0, bins, products)
            nonzero = values != 0
            self.hist_nonzero_mass[0].scatter_add_(0, bins[nonzero], weights[nonzero])
            self.zero_count[0] += weights[values == 0].sum()
            self.hist_sample_count[0].scatter_add_(0, bins, torch.ones_like(bins))
        # Total mass is a derived view of the two authoritative components.
        # Independently accumulating it would introduce inconsistent rounding
        # between a long scatter reduction and the separate exact-zero sum.
        self.hist_count.copy_(self.hist_nonzero_mass)
        zero_bin = torch.bucketize(
            self.hist_edges.new_zeros(()),
            self.hist_edges[0, 1:-1].contiguous(),
            right=True,
        )
        self.hist_count[0, zero_bin] += self.zero_count[0]
        if not all(
            bool(torch.isfinite(value).all())
            for value in (
                self.hist_count,
                self.hist_sum,
                self.zero_count,
                self.hist_nonzero_mass,
            )
        ):
            raise RuntimeError(
                f"Observer {self.name!r}: nonfinite accumulated weighted histogram statistics."
            )

    @torch.no_grad()
    def _end_step(self, step: CollectionStep) -> None:
        if step.name == "range":
            super()._end_step(step)
            self.hist_count = self.hist_count.to(torch.float64)
            self.zero_count = self.zero_count.to(torch.float64)
            self.hist_nonzero_mass = torch.zeros_like(self.hist_count)
            self.hist_sample_count = torch.zeros_like(
                self.hist_count, dtype=torch.int64
            )
            return
        self._check_histogram_policy()
        if not self.hist_count.numel():
            raise RuntimeError(f"Observer {self.name!r}: no weighted histogram data.")
        if not bool((self.hist_count > 0).any()):
            if bool(
                (self.hist_count != 0).any()
                | (self.hist_sum != 0).any()
                | (self.zero_count != 0).any()
                | (self.hist_nonzero_mass != 0).any()
            ):
                raise RuntimeError(
                    f"Observer {self.name!r}: invalid zero-mass weighted histogram."
                )
            warnings.warn(
                f"Observer {self.name!r}: zero gradient mass; using full-range MinMax bounds.",
                RuntimeWarning,
                stacklevel=2,
            )
            self.clip_min_val = self.min_val.clone()
            self.clip_max_val = self.max_val.clone()
            return
        lower, upper = solve_weighted_octav(
            self.hist_edges[0],
            self.hist_count[0],
            self.hist_sum[0],
            self.zero_count[0],
            qmin=self.dtype.qmin,
            qmax=self.dtype.qmax,
            symmetric=self.qscheme.is_symmetric(),
            max_iters=self.max_iters,
            tolerance=self.tolerance,
            nonzero_mass=self.hist_nonzero_mass[0],
            accumulation_count=self.hist_sample_count[0],
        )
        self.clip_min_val, self.clip_max_val = lower.reshape(1), upper.reshape(1)

    def _policy(self) -> tuple:
        return super()._policy() + (self.experimental,)
