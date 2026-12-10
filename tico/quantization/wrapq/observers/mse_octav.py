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

"""Dataset-wide OCTAV with bounded, fixed-edge streaming histogram statistics."""

import math
from typing import Optional

import torch

from tico.quantization.wrapq.dtypes import DType, UINT8
from tico.quantization.wrapq.observers.affine_base import AffineObserverBase
from tico.quantization.wrapq.observers.base import CollectionStep, ObserverNotReadyError
from tico.quantization.wrapq.observers.octav_solver import solve_octav
from tico.quantization.wrapq.qscheme import QScheme


class MSEOCTAVObserver(AffineObserverBase):
    """Two-pass OCTAV approximation on one dataset-wide fixed histogram.

    Bins are left-inclusive and right-exclusive, except the inclusive final
    upper edge. A threshold within a bin classifies the whole bin at its actual
    conditional mean. Exact zero mass is tracked separately. Histogram storage
    is O(channels * num_bins); input temporaries are chunk-bounded, including
    noncontiguous inputs. No activation, graph or context is retained.

    ``num_bins`` defaults to 2**min(bits+2, 12), with a hard maximum of 65536.
    ``max_iters`` bounds solver iterations; nonconvergence raises. ``tolerance``
    is a relative threshold tolerance after normalization by the largest bin
    mean. The second pass must stay within the first pass's raw range.
    """

    supports_attention_mask = False
    hist_edges: torch.Tensor
    hist_count: torch.Tensor
    hist_sum: torch.Tensor
    zero_count: torch.Tensor
    clip_min_val: torch.Tensor
    clip_max_val: torch.Tensor
    _histogram_policy: Optional[tuple]

    _HISTOGRAM_BUFFERS: tuple[str, ...] = (
        "hist_edges",
        "hist_count",
        "hist_sum",
        "zero_count",
        "clip_min_val",
        "clip_max_val",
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
    ) -> None:
        num_bins = (1 << min(dtype.bits + 2, 12)) if num_bins is None else num_bins
        for key, value, minimum in (
            ("num_bins", num_bins, 2),
            ("max_iters", max_iters, 1),
            ("histogram_chunk_size", histogram_chunk_size, 1),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{key} must be an integer >= {minimum}.")
        if num_bins > 65536:
            raise ValueError("num_bins must be <= 65536.")
        if (
            isinstance(tolerance, bool)
            or not isinstance(tolerance, (float, int))
            or not math.isfinite(tolerance)
            or not 0 < tolerance < 1
        ):
            raise ValueError("tolerance must be finite and satisfy 0 < tolerance < 1.")
        self.num_bins = num_bins
        self.max_iters = max_iters
        self.tolerance = float(tolerance)
        self.histogram_chunk_size = histogram_chunk_size
        super().__init__(
            name=name, dtype=dtype, qscheme=qscheme, channel_axis=channel_axis
        )
        for key in self._HISTOGRAM_BUFFERS:
            self.register_buffer(
                key,
                torch.empty(
                    0,
                    dtype=(
                        torch.int64
                        if key in ("hist_count", "zero_count")
                        else torch.float64
                    ),
                ),
            )
        self.reset()

    def collection_steps(self) -> tuple[CollectionStep, ...]:
        return CollectionStep("range"), CollectionStep("histogram")

    def reset(self) -> None:
        super().reset()
        self.min_val = self.min_val.to(torch.float64)
        self.max_val = self.max_val.to(torch.float64)
        self._histogram_policy = None
        if hasattr(self, "hist_edges"):
            for key in self._HISTOGRAM_BUFFERS:
                value = getattr(self, key)
                setattr(
                    self,
                    key,
                    value.new_empty(
                        (0,),
                        dtype=(
                            torch.int64
                            if key in ("hist_count", "zero_count")
                            else torch.float64
                        ),
                    ),
                )

    def _apply(self, fn, recurse=True):
        # nn.Module.float()/half()/bfloat16() must not round collected FP64
        # statistics and then promote the damaged result back to FP64.
        names = ("min_val", "max_val", *self._HISTOGRAM_BUFFERS)
        saved = {name: getattr(self, name) for name in names if hasattr(self, name)}
        result = super()._apply(fn, recurse=recurse)
        for name, value in saved.items():
            setattr(self, name, value.to(device=getattr(self, name).device))
        return result

    def _chunks(self, x):
        if x.is_contiguous():
            flat = x.view(-1)
            for start in range(0, x.numel(), self.histogram_chunk_size):
                yield flat[start : start + self.histogram_chunk_size]
        else:
            for start in range(0, x.numel(), self.histogram_chunk_size):
                indices = torch.arange(
                    start,
                    min(start + self.histogram_chunk_size, x.numel()),
                    device=x.device,
                )
                yield x[torch.unravel_index(indices, x.shape)]

    @torch.no_grad()
    def _update_stats(self, x: torch.Tensor) -> None:
        assert self.active_collection_step is not None
        for name in ("min_val", "max_val", *self._HISTOGRAM_BUFFERS):
            value = getattr(self, name)
            if value.device != x.device:
                setattr(self, name, value.to(device=x.device))
        channels = 1 if self.channel_axis is None else x.shape[self.channel_axis]
        if self.min_val.ndim == 0:
            self.min_val = self.min_val.expand(channels).clone()
            self.max_val = self.max_val.expand(channels).clone()
        histogram = self.active_collection_step.name == "histogram"
        if histogram:
            self._check_histogram_policy()
        for channel in range(channels):
            source = (
                x if self.channel_axis is None else x.select(self.channel_axis, channel)
            )
            for chunk in self._chunks(source):
                values = chunk.to(torch.float64)
                if not bool(torch.isfinite(values).all()):
                    raise RuntimeError(
                        f"Observer {self.name!r}: nonfinite calibration input."
                    )
                if not histogram:
                    self.min_val[channel] = torch.minimum(
                        self.min_val[channel], values.amin()
                    )
                    self.max_val[channel] = torch.maximum(
                        self.max_val[channel], values.amax()
                    )
                    continue
                if bool(
                    (
                        (values < self.min_val[channel])
                        | (values > self.max_val[channel])
                    ).any()
                ):
                    raise RuntimeError(
                        f"Observer {self.name!r}: histogram replay input is outside the fixed range."
                    )
                bins = torch.bucketize(
                    values, self.hist_edges[channel, 1:-1].contiguous(), right=True
                )
                self.hist_count[channel].scatter_add_(0, bins, torch.ones_like(bins))
                self.hist_sum[channel].scatter_add_(0, bins, values)
                self.zero_count[channel] += (values == 0).sum()
        if histogram and not bool(torch.isfinite(self.hist_sum).all()):
            raise RuntimeError(
                f"Observer {self.name!r}: nonfinite accumulated histogram sum."
            )

    @torch.no_grad()
    def _end_step(self, step: CollectionStep) -> None:
        if step.name == "range":
            if bool(torch.isposinf(self.min_val).all()) and bool(
                torch.isneginf(self.max_val).all()
            ):
                raise ObserverNotReadyError(f"Observer {self.name!r}: no range data.")
            if not bool(
                (torch.isfinite(self.min_val) & torch.isfinite(self.max_val)).all()
            ):
                raise RuntimeError(
                    f"Observer {self.name!r}: invalid calibration range."
                )
            minimum, maximum = self.min_val.clamp(max=0), self.max_val.clamp(min=0)
            fraction = torch.linspace(
                0, 1, self.num_bins + 1, dtype=torch.float64, device=minimum.device
            )
            # Split at zero so a bin cannot cancel positive and negative
            # nonzero mass into an artificial zero conditional mean. Each
            # half is uniform; allocate bins in proportion to its range.
            rows = []
            for lower, upper in zip(minimum, maximum):
                if lower < 0 < upper:
                    normalizer = max(float(-lower), float(upper))
                    negative_extent = float(-lower) / normalizer
                    positive_extent = float(upper) / normalizer
                    proportion = negative_extent / (negative_extent + positive_extent)
                    negative_bins = min(
                        self.num_bins - 1, max(1, round(self.num_bins * proportion))
                    )
                    negative = torch.linspace(
                        0,
                        1,
                        negative_bins + 1,
                        dtype=torch.float64,
                        device=minimum.device,
                    )
                    positive = torch.linspace(
                        0,
                        1,
                        self.num_bins - negative_bins + 1,
                        dtype=torch.float64,
                        device=minimum.device,
                    )
                    rows.append(
                        torch.cat((lower * (1 - negative), upper * positive[1:]))
                    )
                else:
                    rows.append(lower * (1 - fraction) + upper * fraction)
            self.hist_edges = torch.stack(rows)
            self.hist_count = torch.zeros(
                (minimum.numel(), self.num_bins),
                dtype=torch.int64,
                device=minimum.device,
            )
            self.hist_sum = torch.zeros_like(self.hist_count, dtype=torch.float64)
            self.zero_count = torch.zeros_like(minimum, dtype=torch.int64)
            self._histogram_policy = self._policy()
        else:
            self._check_histogram_policy()
            if not self.hist_count.numel() or not bool(
                (self.hist_count.sum(dim=1) > 0).all()
            ):
                raise ObserverNotReadyError(
                    f"Observer {self.name!r}: no histogram data."
                )
            bounds = [
                solve_octav(
                    self.hist_edges[c],
                    self.hist_count[c],
                    self.hist_sum[c],
                    self.zero_count[c],
                    qmin=self.dtype.qmin,
                    qmax=self.dtype.qmax,
                    symmetric=self.qscheme.is_symmetric(),
                    max_iters=self.max_iters,
                    tolerance=self.tolerance,
                )
                for c in range(self.hist_count.shape[0])
            ]
            self.clip_min_val = torch.stack([a for a, _ in bounds])
            self.clip_max_val = torch.stack([b for _, b in bounds])

    def _check_histogram_policy(self):
        if self._histogram_policy != self._policy():
            raise RuntimeError(
                f"Observer {self.name!r}: histogram policy changed; reset and recalibrate."
            )

    def _statistics_bounds(self) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.clip_min_val.numel():
            raise ObserverNotReadyError(
                f"Observer {self.name!r}: complete range and histogram before conversion."
            )
        self._check_histogram_policy()
        return self.clip_min_val, self.clip_max_val

    def _derive_grid(self, minimum, maximum):
        # Keep range arithmetic FP64: a finite float32 range can have a
        # difference larger than float32.max while its scale is representable.
        scale, zp = super()._derive_grid(minimum.double(), maximum.double())
        scale = scale.float()
        if not bool((torch.isfinite(scale) & (scale > 0)).all()):
            raise RuntimeError(
                f"Observer {self.name!r}: OCTAV scale exceeds float32 affine grid range."
            )
        return scale, zp

    def _policy(self) -> tuple:
        return super()._policy() + (
            self.num_bins,
            self.max_iters,
            self.tolerance,
            self.histogram_chunk_size,
        )

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        for name in self._HISTOGRAM_BUFFERS:
            value = state_dict.get(prefix + name)
            if value is not None:
                setattr(
                    self,
                    name,
                    getattr(self, name).new_empty(value.shape, dtype=value.dtype),
                )
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def extra_repr(self) -> str:
        return f"num_bins={self.num_bins}, max_iters={self.max_iters}, tolerance={self.tolerance}, histogram_chunk_size={self.histogram_chunk_size}"
