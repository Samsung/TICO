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

"""MSE grid-search observer for affine quantization."""

from __future__ import annotations

import math
from typing import Any, Optional, Tuple

import torch

from tico.quantization.wrapq.dtypes import DType, UINT8
from tico.quantization.wrapq.observers.affine_base import AffineObserverBase
from tico.quantization.wrapq.qscheme import QScheme
from tico.quantization.wrapq.utils.reduce_utils import channelwise_minmax

# Guards the base-scale division for constant calibration batches. Candidate
# grids are scored through ``AffineObserverBase._derive_grid``, which applies
# the final scale floor during both the search and freezing.
_BASE_SCALE_EPS = 1e-12


class MSEObserver(AffineObserverBase):
    """Affine observer that selects clipping bounds by finite MSE grid search.

    For every calibration batch the observer searches affine quantization
    candidates and keeps the one with the lowest scored fake-quantization error

        ``(x - Q(x; scale, zp))**2``

    summed over the batch (per-tensor) or independently per channel, among
    the candidates evaluated. This finite search does not guarantee a global
    optimum over all affine grids.

    The raw batch min/max bounds are the initial incumbent, explicitly
    including the MinMax baseline. The scale search generates ``num_grid``
    proposals ``alpha * base_scale`` with ``alpha`` in ``(0, 1]`` from
    zero-anchored statistics; the incumbent is retained separately. Candidate
    bounds are converted to the clipping-buffer dtype and device before
    scoring their effective grids (scale and zero-point) derived through
    ``AffineObserverBase._derive_grid()``, including its minimum-scale and
    near-degenerate-range policies. The MinMax comparison uses the raw-bound
    incumbent, without assuming that the ``alpha = 1`` proposal reproduces it.

    For asymmetric schemes with ``alternating_search=True``, the batch
    candidate is refined by alternating an integer zero-point neighborhood
    controlled by ``num_zp_grid`` with a scale search at the fixed zero-point,
    for ``max_alternating_iters`` rounds followed by a final zero-point search.
    Symmetric schemes always keep ``zp = 0`` and skip the zero-point search.

    Every selection step retains the incumbent as the first candidate and
    preserves it on equal accumulated error, so refinement does not increase
    the scored effective-grid error. Selected clipping bounds are returned
    and stored unchanged, without reconstruction from scale and zero-point.
    For a single calibration batch, evaluation and freezing apply the same
    grid derivation policy to the same stored bounds.

    Across batches, selected clipping bounds are merged by element-wise
    interval union. This approximates calibration over the complete dataset;
    it is not a joint MSE optimization. The merged bounds guarantee neither
    global MSE optimality, aggregate error no worse than a separately
    calibrated MinMax observer, nor preservation of the full representable
    coverage of every previously selected effective grid.

    Error accumulation is chunked: at most ``search_chunk_size`` candidate-
    error elements are materialized at once, which bounds peak memory for
    large activation tensors without changing the result (exact sum
    reduction).

    Args:
        name: Observer role name reported in error messages and summaries.
        dtype: Integer quantization dtype defining the candidate grid range.
        qscheme: Affine quantization scheme (per-tensor or per-channel,
            asymmetric or symmetric).
        channel_axis: Channel axis for ``PER_CHANNEL_*`` schemes; ignored for
            per-tensor schemes.
        num_grid: Number of generated scale proposals in ``(0, base_scale]``;
            the incumbent is retained separately.
        num_zp_grid: Controls the integer zero-point neighborhood width around
            the derived zero-point for asymmetric schemes.
        alternating_search: Refine asymmetric batch candidates by alternating
            scale/zero-point searches. Ignored for symmetric schemes.
        max_alternating_iters: Number of alternating refinement rounds per
            batch when ``alternating_search`` is enabled.
        search_chunk_size: Maximum number of candidate-error elements
            (rows x channels x candidates) materialized during one search
            chunk.

    Raises:
        ValueError: If ``num_grid < 2``, ``num_zp_grid < 3``,
            ``max_alternating_iters < 0`` or ``search_chunk_size < 1``.
    """

    clip_min_val: torch.Tensor
    clip_max_val: torch.Tensor

    def __init__(
        self,
        *,
        name: str,
        dtype: DType = UINT8,
        qscheme: QScheme = QScheme.PER_TENSOR_ASYMM,
        channel_axis: Optional[int] = None,
        num_grid: int = 80,
        num_zp_grid: int = 41,
        alternating_search: bool = True,
        max_alternating_iters: int = 4,
        search_chunk_size: int = 1 << 20,
    ) -> None:
        """Create an MSE grid-search observer with the given search policy."""
        if num_grid < 2:
            raise ValueError("num_grid must be at least 2.")
        if num_zp_grid < 3:
            raise ValueError("num_zp_grid must be at least 3.")
        if max_alternating_iters < 0:
            raise ValueError("max_alternating_iters must be non-negative.")
        if search_chunk_size < 1:
            raise ValueError("search_chunk_size must be positive.")

        self.num_grid = int(num_grid)
        self.num_zp_grid = int(num_zp_grid)
        self.alternating_search = bool(alternating_search)
        self.max_alternating_iters = int(max_alternating_iters)
        self.search_chunk_size = int(search_chunk_size)

        super().__init__(
            name=name, dtype=dtype, qscheme=qscheme, channel_axis=channel_axis
        )

        # Interval union of selected clipping bounds across batches, persisted
        # so an interrupted calibration can be saved and resumed.
        self.register_buffer("clip_min_val", torch.tensor(math.inf))
        self.register_buffer("clip_max_val", torch.tensor(-math.inf))
        self.reset()

    def reset(self) -> None:
        """Clear observed ranges, merged clipping bounds and cached qparams.

        Keeps the clipping buffers registered; resetting begins a fresh
        calibration cycle and clears the merged selected clipping bounds.
        """
        super().reset()
        # The affine base calls reset() before this subclass registers its
        # buffers; the guard skips that first invocation.
        if hasattr(self, "clip_min_val"):
            self.clip_min_val = self.clip_min_val.new_full((), math.inf)
            self.clip_max_val = self.clip_max_val.new_full((), -math.inf)

    @torch.no_grad()
    def _update_stats(self, x: torch.Tensor) -> None:
        """Update raw ranges and union one batch's selected clipping bounds.

        Args:
            x: Nonempty calibration tensor supplied by ``collect()``.
        """
        if self.channel_axis is None:
            curr_min, curr_max = x.min(), x.max()
        else:
            curr_min, curr_max = channelwise_minmax(x, self.channel_axis)
        self.min_val = torch.minimum(self.min_val, curr_min)
        self.max_val = torch.maximum(self.max_val, curr_max)

        lower, upper = self._search_batch_bounds(x)
        # Element-wise interval union; broadcasting grows scalar buffers to
        # the per-channel vector shape on the first batch. The bounds already
        # carry the clipping-buffer dtype and device from the selection.
        self.clip_min_val = torch.minimum(self.clip_min_val, lower)
        self.clip_max_val = torch.maximum(self.clip_max_val, upper)

    @torch.no_grad()
    def _search_batch_bounds(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the selected clipping bounds from one batch's candidate search.

        Args:
            x: Nonempty calibration tensor.

        Returns:
            Winning ``(lower, upper)`` clipping bounds as per-channel vectors
            (length 1 for per-tensor schemes) in the clipping-buffer dtype
            and device. Single-batch freezing re-applies the grid policy to
            these exact bounds.
        """
        values = self._channelwise_flat(x)

        # Preserve the raw statistics for the exact MinMax candidate; the
        # shared policy applies its own zero-anchoring to these bounds.
        raw_min = values.amin(dim=0)
        raw_max = values.amax(dim=0)

        # Zero anchoring is used only to generate additional proposals.
        batch_min = raw_min.clamp(max=0)
        batch_max = raw_max.clamp(min=0)

        bounds = self._search_scale_bounds(
            values, batch_min, batch_max, fixed_zp=None, incumbent=(raw_min, raw_max)
        )

        if self.qscheme.is_symmetric() or not self.alternating_search:
            return bounds

        for _ in range(self.max_alternating_iters):
            bounds = self._search_zero_point_bounds(values, batch_min, bounds)
            _, zp = self._derive_grid(*bounds)
            bounds = self._search_scale_bounds(
                values, batch_min, batch_max, fixed_zp=zp, incumbent=bounds
            )
        return self._search_zero_point_bounds(values, batch_min, bounds)

    def _select_bounds(
        self,
        values: torch.Tensor,
        lower: torch.Tensor,
        upper: torch.Tensor,
        incumbent: Tuple[torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Score candidate bounds through the frozen-grid derivation policy.

        Each candidate clipping interval is converted to the clipping-buffer
        dtype and device, then mapped through ``_derive_grid()``, the exact
        policy applied at freezing. The resulting effective grid is scored
        by the fake-quantization error. Candidates are derived one interval at
        a time because the per-tensor policy uses ``torch.all()`` and must not
        couple the near-degenerate range handling of different candidates.

        The incumbent bounds are retained as the first candidate: the shared
        policy's scale floor or near-degenerate handling can change a
        proposal's grid. Retaining the incumbent makes the scored error
        non-increasing at every step, and ``argmin`` keeps it on ties.

        Args:
            values: Float32 ``[rows, C]`` batch view.
            lower: Proposed interval lower bounds ``[C, K]``.
            upper: Proposed interval upper bounds ``[C, K]``.
            incumbent: Current ``(lower, upper)`` bounds ``[C]`` to retain.

        Returns:
            Winning ``(lower, upper)`` bounds ``[C]`` in the clipping-buffer
            dtype and device, exactly as they were derived and scored.
        """
        # Convert before scoring so that storing the bounds does not change them.
        lower = lower.to(self.clip_min_val)
        upper = upper.to(self.clip_max_val)
        previous_lower = incumbent[0].to(self.clip_min_val)
        previous_upper = incumbent[1].to(self.clip_max_val)

        # Retain the incumbent as the first candidate.
        lower = torch.cat((previous_lower.unsqueeze(1), lower), dim=1)
        upper = torch.cat((previous_upper.unsqueeze(1), upper), dim=1)

        # Apply the same grid derivation policy used during freezing.
        grids = [
            self._derive_grid(lower[:, index], upper[:, index])
            for index in range(lower.shape[1])
        ]
        scales = torch.stack([grid[0] for grid in grids], dim=1).to(
            device=values.device, dtype=torch.float32
        )
        zps = torch.stack([grid[1] for grid in grids], dim=1).to(
            device=values.device, dtype=torch.float32
        )

        errors = self._accumulated_error(values, scales, zps)
        best = errors.argmin(dim=1, keepdim=True).to(device=lower.device)

        # Return the exact bounds used to derive and evaluate the winning grid.
        return (
            lower.gather(1, best).squeeze(1),
            upper.gather(1, best).squeeze(1),
        )

    def _channelwise_flat(self, x: torch.Tensor) -> torch.Tensor:
        """Reshape an input to float32 ``[rows, channels]`` for search.

        Args:
            x: Nonempty calibration tensor.

        Returns:
            Two-dimensional float32 view with the channel axis last, or a
            single column for per-tensor schemes.
        """
        values = x.detach()
        if self.channel_axis is None:
            return values.reshape(-1, 1).to(torch.float32)
        channel_axis = self.channel_axis % values.ndim
        moved = values.movedim(channel_axis, -1)
        return moved.reshape(-1, values.shape[channel_axis]).to(torch.float32)

    def _base_scale(
        self,
        batch_min: torch.Tensor,
        batch_max: torch.Tensor,
    ) -> torch.Tensor:
        """Return the base proposal scale ``[C]`` for the alpha search.

        Args:
            batch_min: Zero-anchored per-channel batch minimum ``[C]``.
            batch_max: Zero-anchored per-channel batch maximum ``[C]``.

        Returns:
            Per-channel base scale before the effective-grid policy is applied.
        """
        qmin, qmax = self.dtype.qmin, self.dtype.qmax
        if self.qscheme.is_symmetric():
            max_abs = torch.maximum(batch_min.abs(), batch_max.abs())
            return max_abs.clamp(min=_BASE_SCALE_EPS) / qmax
        rng = (batch_max - batch_min).clamp(min=_BASE_SCALE_EPS)
        return rng / (qmax - qmin)

    def _derived_zero_point(
        self, batch_min: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        """Return the float zero-point implied by a scale and the batch min.

        Args:
            batch_min: Zero-anchored per-channel batch minimum ``[C]``.
            scale: Per-channel scale ``[C]`` or candidate scales ``[C, K]``.

        Returns:
            Float zero-point clamped to the integer grid range, broadcast to
            the scale shape.
        """
        qmin, qmax = self.dtype.qmin, self.dtype.qmax
        while batch_min.dim() < scale.dim():
            batch_min = batch_min.unsqueeze(-1)
        return torch.round(qmin - batch_min / scale).clamp(qmin, qmax)

    def _search_scale_bounds(
        self,
        values: torch.Tensor,
        batch_min: torch.Tensor,
        batch_max: torch.Tensor,
        fixed_zp: Optional[torch.Tensor],
        incumbent: Tuple[torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Select clipping bounds from scale proposals and the incumbent.

        Args:
            values: Float32 ``[rows, C]`` batch view.
            batch_min: Zero-anchored per-channel batch minimum ``[C]``.
            batch_max: Zero-anchored per-channel batch maximum ``[C]``.
            fixed_zp: Per-channel float zero-point held constant during the
                proposal, or ``None`` to derive it from the batch minimum for
                each proposed scale.
            incumbent: Current ``(lower, upper)`` bounds retained by the
                selection.

        Returns:
            Winning clipping bounds ``(lower, upper)`` as ``[C]`` vectors.
        """
        base = self._base_scale(batch_min, batch_max)
        alphas = torch.linspace(
            1.0 / self.num_grid, 1.0, self.num_grid, device=values.device
        )
        scales = base.unsqueeze(1) * alphas.unsqueeze(0)  # [C, G]

        if self.qscheme.is_symmetric():
            zps = torch.zeros_like(scales)
        elif fixed_zp is not None:
            zps = (
                fixed_zp.to(values.device, torch.float32).unsqueeze(1).expand_as(scales)
            )
        else:
            zps = self._derived_zero_point(batch_min, scales)  # [C, G]

        lower, upper = self._grid_coverage(scales, zps)
        return self._select_bounds(values, lower, upper, incumbent)

    def _search_zero_point_bounds(
        self,
        values: torch.Tensor,
        batch_min: torch.Tensor,
        incumbent: Tuple[torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Select clipping bounds from zero-point proposals and the incumbent.

        The proposal scale is the effective scale of the incumbent bounds, so
        the zero-point neighborhood is centered using that scale and the
        zero-anchored batch minimum. The incumbent bounds are retained by the
        selection because the shared policy can map every proposed zero-point
        to a different effective grid.

        Args:
            values: Float32 ``[rows, C]`` batch view.
            batch_min: Zero-anchored per-channel batch minimum ``[C]``.
            incumbent: Current ``(lower, upper)`` bounds retained by the
                selection.

        Returns:
            Winning clipping bounds ``(lower, upper)`` as ``[C]`` vectors.
        """
        qmin, qmax = self.dtype.qmin, self.dtype.qmax
        half = self.num_zp_grid // 2
        scale, _ = self._derive_grid(*incumbent)
        scale = scale.to(device=values.device, dtype=torch.float32)
        center = self._derived_zero_point(batch_min, scale)  # [C]
        offsets = torch.arange(
            -half, half + 1, device=values.device, dtype=torch.float32
        )
        zps = (center.unsqueeze(1) + offsets.unsqueeze(0)).clamp(qmin, qmax)  # [C, Z]
        scales = scale.unsqueeze(1).expand_as(zps)

        lower, upper = self._grid_coverage(scales, zps)
        return self._select_bounds(values, lower, upper, incumbent)

    def _accumulated_error(
        self,
        values: torch.Tensor,
        scales: torch.Tensor,
        zps: torch.Tensor,
    ) -> torch.Tensor:
        """Sum squared fake-quantization errors for each candidate column.

        The row, channel and candidate dimensions are blocked so that the
        intermediate candidate-error tensor never materializes more than
        ``search_chunk_size`` elements, even when one row across all channel
        and candidate columns already exceeds the budget. Chunked exact-sum
        reduction keeps the result unchanged.

        Args:
            values: Float32 ``[rows, C]`` batch view.
            scales: Per-channel candidate scales ``[C, K]``.
            zps: Per-channel candidate float zero-points ``[C, K]``.

        Returns:
            Per-channel summed squared error ``[C, K]``.
        """
        qmin, qmax = self.dtype.qmin, self.dtype.qmax
        channels, candidates = scales.shape
        budget = self.search_chunk_size
        # Size the blocks so channel_block * candidate_block <= budget; the
        # product is <= budget in both regimes: candidates <= budget keeps the
        # full candidate block and caps channels accordingly, while
        # candidates > budget keeps a single truncated candidate block.
        candidate_block = min(candidates, budget)
        channel_block = min(channels, max(1, budget // candidate_block))
        row_block = max(1, budget // (channel_block * candidate_block))
        error = torch.zeros_like(scales)
        for channel_start in range(0, channels, channel_block):
            channel_end = min(channel_start + channel_block, channels)
            values_c = values[:, channel_start:channel_end]
            for candidate_start in range(0, candidates, candidate_block):
                candidate_end = min(candidate_start + candidate_block, candidates)
                scales_k = scales[
                    channel_start:channel_end, candidate_start:candidate_end
                ].unsqueeze(
                    0
                )  # [1, Cb, Kb]
                zps_k = zps[
                    channel_start:channel_end, candidate_start:candidate_end
                ].unsqueeze(
                    0
                )  # [1, Cb, Kb]
                accumulated = torch.zeros(
                    channel_end - channel_start,
                    candidate_end - candidate_start,
                    dtype=torch.float32,
                    device=values.device,
                )
                for row_start in range(0, values_c.shape[0], row_block):
                    rows = values_c[row_start : row_start + row_block]
                    rows = rows.unsqueeze(2)  # [n, Cb, 1]
                    quantized = torch.round(rows / scales_k) + zps_k
                    quantized = quantized.clamp(qmin, qmax)
                    dequantized = (quantized - zps_k) * scales_k
                    accumulated += (rows - dequantized).square().sum(dim=0)
                error[channel_start:channel_end, candidate_start:candidate_end] = (
                    accumulated
                )
        return error

    def _grid_coverage(
        self, scale: torch.Tensor, zp: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate candidate clipping bounds from proposed scales and zero-points.

        These bounds pass through ``_derive_grid()`` before scoring; selected
        bounds are preserved directly rather than reconstructed here.

        Args:
            scale: Proposed per-channel scales ``[C]`` or ``[C, K]``.
            zp: Proposed float zero-points with the same shape as ``scale``.

        Returns:
            ``(lower, upper)`` candidate bounds with the input shape.
            Asymmetric bounds are the proposal's representable grid coverage.
            Symmetric bounds are centered at zero using ``qmax * scale``;
            they need not equal the full representable grid coverage.
        """
        qmin, qmax = self.dtype.qmin, self.dtype.qmax
        if self.qscheme.is_symmetric():
            upper = scale * qmax
            return -upper, upper
        lower = (qmin - zp) * scale
        upper = (qmax - zp) * scale
        return lower, upper

    def _statistics_bounds(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the interval union of selected clipping bounds for freezing.

        Returns:
            ``(clip_min_val, clip_max_val)``; the affine base treats the
            initial ``(+inf, -inf)`` pair as missing calibration statistics.
        """
        return self.clip_min_val, self.clip_max_val

    def _policy(self) -> tuple:
        """Identify the search policy so incompatible state loading is rejected."""
        return super()._policy() + (
            self.num_grid,
            self.num_zp_grid,
            self.alternating_search,
            self.max_alternating_iters,
            self.search_chunk_size,
        )

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[int, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        """Accept persisted clipping buffers whose merged shape changed.

        Args:
            state_dict: Dictionary being loaded, keyed by the module prefix.
            prefix: Parameter-name prefix of this observer in the dictionary.
            local_metadata: Metadata supplied by ``nn.Module``.
            strict: Whether missing or unexpected keys must be reported.
            missing_keys: Accumulator for missing keys.
            unexpected_keys: Accumulator for unexpected keys.
            error_msgs: Accumulator for loading errors.
        """
        for name in ("clip_min_val", "clip_max_val"):
            key = prefix + name
            if key in state_dict:
                value = state_dict[key]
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
        """Return search settings for module summaries."""
        return (
            f"num_grid={self.num_grid}, num_zp_grid={self.num_zp_grid}, "
            f"alternating_search={self.alternating_search}, "
            f"max_alternating_iters={self.max_alternating_iters}, "
            f"search_chunk_size={self.search_chunk_size}"
        )
