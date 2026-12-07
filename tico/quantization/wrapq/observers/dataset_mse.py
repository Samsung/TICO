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

"""Dataset-wide finite affine grid search using streaming, two-step collection."""

from typing import Optional

import torch

from tico.quantization.wrapq.dtypes import DType, UINT8
from tico.quantization.wrapq.observers.affine_base import AffineObserverBase
from tico.quantization.wrapq.observers.base import CollectionStep, ObserverNotReadyError
from tico.quantization.wrapq.qscheme import QScheme
from tico.quantization.wrapq.utils.reduce_utils import channelwise_minmax


class DatasetMSEObserver(AffineObserverBase):
    """Select the fixed candidate with minimum dataset-wide squared error.

    ``range`` collects the full raw range and constructs a MinMax baseline plus
    ``num_grid`` scale proposals. ``candidate_error`` evaluates those unchanged
    effective grids on replayed observations. Every observed element has equal
    weight; no activation, context, or autograd graph is retained. Persistent
    statistics occupy O(channels * candidates) space.

    Search uses the first scale-proposal policy of :class:`MSEObserver`, without
    alternating refinement or batch-wise bounds union. It optimizes only this
    finite candidate set, not all possible affine grids. Final qparam installation
    remains the responsibility of ``convert()`` (or ``compute_qparams()``).

    Args:
        name: Observer role for diagnostics.
        dtype: Affine integer quantization dtype.
        qscheme: Per-tensor/per-channel, symmetric/asymmetric policy.
        channel_axis: Channel axis for per-channel policies.
        num_grid: Scale proposals besides the raw MinMax baseline (at least 2).
        search_chunk_size: Maximum elements in each candidate-error intermediate.
            Candidates are processed individually, with rows and channels blocked
            within this budget. This also works when channels * candidates exceeds
            the budget. Residuals, squares, and accumulated SSE use float64.
    """

    supports_attention_mask = False

    candidate_min: torch.Tensor
    candidate_max: torch.Tensor
    candidate_scale: torch.Tensor
    candidate_zp: torch.Tensor
    candidate_sse: torch.Tensor
    element_count: torch.Tensor
    clip_min_val: torch.Tensor
    clip_max_val: torch.Tensor
    _candidate_policy: Optional[tuple]

    _SEARCH_BUFFERS = (
        "candidate_min",
        "candidate_max",
        "candidate_scale",
        "candidate_zp",
        "candidate_sse",
        "element_count",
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
        num_grid: int = 80,
        search_chunk_size: int = 1 << 20,
    ) -> None:
        for key, value, minimum in (
            ("num_grid", num_grid, 2),
            ("search_chunk_size", search_chunk_size, 1),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{key} must be an integer >= {minimum}.")
        self.num_grid = num_grid
        self.search_chunk_size = search_chunk_size
        super().__init__(
            name=name, dtype=dtype, qscheme=qscheme, channel_axis=channel_axis
        )
        for buffer in self._SEARCH_BUFFERS:
            storage_dtype = {
                "candidate_sse": torch.float64,
                "element_count": torch.int64,
                "candidate_zp": torch.int32,
            }.get(buffer, torch.float32)
            self.register_buffer(buffer, torch.empty(0, dtype=storage_dtype))
        self.reset()

    def collection_steps(self) -> tuple[CollectionStep, ...]:
        return CollectionStep("range"), CollectionStep("candidate_error")

    def reset(self) -> None:
        super().reset()
        self._candidate_policy = None
        # AffineObserverBase.__init__ calls reset before these buffers exist.
        if hasattr(self, "candidate_min"):
            for name in self._SEARCH_BUFFERS:
                buffer = getattr(self, name)
                dtype = torch.float64 if name == "candidate_sse" else buffer.dtype
                setattr(self, name, buffer.new_empty((0,), dtype=dtype))

    def _apply(self, fn, recurse=True):
        # Keep the original grid and SSE values before module dtype conversion.
        # Restore them on the destination device chosen by the module move.
        names = ("min_val", "max_val", *self._SEARCH_BUFFERS)
        saved = {name: getattr(self, name) for name in names if hasattr(self, name)}
        result = super()._apply(fn, recurse=recurse)
        for name, value in saved.items():
            setattr(self, name, value.to(device=getattr(self, name).device))
        return result

    def _align_collection_device(self, device: torch.device) -> None:
        """Keep small numerical state with observations, preserving storage dtypes.

        prepare() can attach CPU observers to an already placed model. Move
        state once at delivery, rather than moving grids and SSE reductions in
        every candidate/row chunk. Check buffers themselves so reset() and normal
        module moves need no separate device bookkeeping.
        """
        for name in ("min_val", "max_val", *self._SEARCH_BUFFERS):
            buffer = getattr(self, name)
            if buffer.device != device:
                setattr(self, name, buffer.to(device=device))

    @torch.no_grad()
    def _update_stats(self, x: torch.Tensor) -> None:
        if not bool(torch.isfinite(x).all()):
            raise RuntimeError(f"Observer {self.name!r}: nonfinite calibration input.")
        assert self.active_collection_step is not None
        self._align_collection_device(x.device)
        if self.active_collection_step.name == "range":
            if self.channel_axis is None:
                minimum, maximum = x.amin(), x.amax()
            else:
                minimum, maximum = channelwise_minmax(x, self.channel_axis)
            self.min_val = torch.minimum(self.min_val, minimum.to(self.min_val))
            self.max_val = torch.maximum(self.max_val, maximum.to(self.max_val))
        else:
            self._check_candidate_policy()
            self._accumulate_error(x)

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
            self._make_candidates()
        else:
            self._check_candidate_policy()
            if not self.element_count.numel() or not bool(
                (self.element_count > 0).all()
            ):
                raise ObserverNotReadyError(
                    f"Observer {self.name!r}: no candidate-error data."
                )
            if not bool(
                (torch.isfinite(self.candidate_sse) & (self.candidate_sse >= 0)).all()
            ):
                raise RuntimeError(
                    f"Observer {self.name!r}: nonfinite or negative accumulated SSE."
                )
            # argmin retains the first candidate on ties, including MinMax at 0.
            winner = self.candidate_sse.argmin(dim=1, keepdim=True)
            self.clip_min_val = self.candidate_min.gather(1, winner).squeeze(1)
            self.clip_max_val = self.candidate_max.gather(1, winner).squeeze(1)

    def _make_candidates(self) -> None:
        raw_min, raw_max = self.min_val.reshape(-1), self.max_val.reshape(-1)
        # Proposal arithmetic matches MSE's float32 search; only these proposals
        # use zero anchoring. Preserve raw bounds separately for constant ranges.
        minimum = raw_min.float().clamp(max=0)
        maximum = raw_max.float().clamp(min=0)
        qmin, qmax = self.dtype.qmin, self.dtype.qmax
        if self.qscheme.is_symmetric():
            base = torch.maximum(minimum.abs(), maximum.abs()).clamp(min=1e-12) / qmax
        else:
            base = (maximum - minimum).clamp(min=1e-12) / (qmax - qmin)
        alpha = (
            torch.arange(1, self.num_grid + 1, device=base.device, dtype=torch.float32)
            / self.num_grid
        )
        scale = base[:, None] * alpha[None, :]
        if self.qscheme.is_symmetric():
            upper = scale * qmax
            lower = -upper
        else:
            zp = torch.round(qmin - minimum[:, None] / scale).clamp(qmin, qmax)
            lower, upper = (qmin - zp) * scale, (qmax - zp) * scale
        self.candidate_min = torch.cat(
            (raw_min[:, None].to(self.clip_min_val), lower.to(self.clip_min_val)), dim=1
        )
        self.candidate_max = torch.cat(
            (raw_max[:, None].to(self.clip_max_val), upper.to(self.clip_max_val)), dim=1
        )
        # Derive one candidate at a time: per-tensor near-degenerate reduction
        # must not couple the baseline to other proposals on the candidate axis.
        grids = [
            self._derive_grid(self.candidate_min[:, k], self.candidate_max[:, k])
            for k in range(self.num_grid + 1)
        ]
        self.candidate_scale = torch.stack([s for s, _ in grids], dim=1)
        self.candidate_zp = torch.stack([z for _, z in grids], dim=1)
        if not bool(
            (torch.isfinite(self.candidate_scale) & (self.candidate_scale > 0)).all()
        ) or not bool(
            ((self.candidate_zp >= qmin) & (self.candidate_zp <= qmax)).all()
        ):
            raise RuntimeError(f"Observer {self.name!r}: invalid candidate grid.")
        self.candidate_sse = torch.zeros_like(self.candidate_scale, dtype=torch.float64)
        self.element_count = torch.zeros_like(raw_min, dtype=torch.int64)
        self._candidate_policy = self._policy()

    def _check_candidate_policy(self) -> None:
        if self._candidate_policy != self._policy():
            raise RuntimeError(
                f"Observer {self.name!r}: search policy changed; reset and recalibrate."
            )

    def _accumulate_error(self, x: torch.Tensor) -> None:
        # A borrowed view when layout permits; any reshape copy is call-local.
        values = (
            x.reshape(-1, 1)
            if self.channel_axis is None
            else x.movedim(self.channel_axis, -1).reshape(
                -1, x.shape[self.channel_axis]
            )
        )
        channels, candidates = self.candidate_scale.shape
        channel_block = min(channels, self.search_chunk_size)
        row_block = max(1, self.search_chunk_size // channel_block)
        for c in range(0, channels, channel_block):
            end = min(c + channel_block, channels)
            for k in range(candidates):
                scale = self.candidate_scale[c:end, k]
                zp = self.candidate_zp[c:end, k]
                for r in range(0, values.shape[0], row_block):
                    rows = values[r : r + row_block, c:end]
                    # Use exactly the execution kernels, including inverse-scale
                    # arithmetic, zero-point rounding order, and output dtype.
                    if self.channel_axis is None:
                        quantized = torch.fake_quantize_per_tensor_affine(
                            rows, scale, zp, self.dtype.qmin, self.dtype.qmax
                        )
                    else:
                        quantized = torch.fake_quantize_per_channel_affine(
                            rows, scale, zp, 1, self.dtype.qmin, self.dtype.qmax
                        )
                    residual = rows.to(torch.float64) - quantized.to(torch.float64)
                    self.candidate_sse[c:end, k] += residual.square().sum(dim=0)
            self.element_count[c:end] += values.shape[0]

    def _statistics_bounds(self) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.clip_min_val.numel():
            raise ObserverNotReadyError(
                f"Observer {self.name!r}: complete range and candidate_error before conversion."
            )
        self._check_candidate_policy()
        return self.clip_min_val, self.clip_max_val

    def _policy(self) -> tuple:
        return super()._policy() + (self.num_grid, self.search_chunk_size)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        # Restore dynamic shapes without changing the checkpoint lifecycle
        # contract: the base requires reset for every unfrozen explicit plan.
        for name in self._SEARCH_BUFFERS:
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
        return f"num_grid={self.num_grid}, search_chunk_size={self.search_chunk_size}"
