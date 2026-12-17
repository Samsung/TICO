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

from typing import cast, Iterable, Optional, TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from tico.quantization.config.ptq import PTQConfig
from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.observers.base import ObserverBase
from tico.quantization.wrapq.wrappers.gemma4.static_vision_profile import (
    DEFAULT_GEMMA4_STATIC_VISION_PROFILE,
    Gemma4StaticVisionProfile,
    get_gemma4_static_vision_profile,
)
from tico.quantization.wrapq.wrappers.quant_module_base import QuantModuleBase
from tico.quantization.wrapq.wrappers.registry import try_register

if TYPE_CHECKING:
    from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionPooler

    from tico.quantization.wrapq.wrappers.gemma4.export_adapters import (
        Gemma4VisionPoolerPrefillExportAdapter,
    )

ExportMode = str


@try_register("transformers.models.gemma4.modeling_gemma4.Gemma4VisionPooler")
class QuantGemma4VisionPooler(QuantModuleBase):
    """PTQ wrapper for Gemma4 vision pooler.

    The pooler performs spatial pooling of vision patch tokens and scales the
    result by ``sqrt(hidden_size)`` in float32.  The wrapper observes both the
    input and the pooled output so that activation quantization ranges are
    calibrated on both sides of the pooler.

    Static export specializes the pooling matrix geometry while retaining exact
    independent snapshots of every frozen observer. Source state stays unchanged.
    """

    root_hidden_size: torch.Tensor
    pool_weights: torch.Tensor
    num_valid_outputs: int
    spatial_profile: Gemma4StaticVisionProfile | None = None

    def __init__(
        self,
        fp_pooler: nn.Module,
        *,
        qcfg: Optional[PTQConfig] = None,
        fp_name: Optional[str] = None,
    ):
        fp_pooler = cast("Gemma4VisionPooler", fp_pooler)
        super().__init__(qcfg, fp_name=fp_name)

        self.module = fp_pooler
        assert type(fp_pooler.hidden_size) is int
        self.hidden_size: int = fp_pooler.hidden_size
        assert type(fp_pooler.root_hidden_size) is float
        self.register_buffer(
            "root_hidden_size", torch.tensor(fp_pooler.root_hidden_size)
        )

        self.obs_act_in = self._make_obs("act_in")
        self.obs_pool_in = self._make_obs("pool_in")
        self.obs_pool_out = self._make_obs("pool_out")
        self.obs_pool_weight = self._make_obs("pool_weight")
        self.obs_root_hidden_size = self._make_obs("root_hidden_size")
        self.obs_pool_matmul_out = self._make_obs("pool_matmul_out")

    def observation_sources(self):
        """Declare local observations delivered by this wrapper during forward."""
        return self._runtime_observation_sources()

    def _all_observers(self) -> Iterable[ObserverBase]:
        return (
            self.obs_act_in,
            self.obs_pool_in,
            self.obs_pool_weight,
            self.obs_root_hidden_size,
            self.obs_pool_matmul_out,
            self.obs_pool_out,
        )

    @staticmethod
    def _build_pool_weights(
        *,
        seq_len: int,
        output_length: int,
        pixel_position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Precompute the pooling weight matrix and output mask.

        This replaces the dynamic ``F.one_hot`` + ``torch.div`` computation in
        ``Gemma4VisionPooler._avg_pool_by_positions`` with a one-time
        precomputation that produces the same result.

        Args:
            seq_len: Number of input patches (``S``).
            output_length: Number of output soft tokens (``V``).
            pixel_position_ids: Patch position ids ``(1, S, 2)``.

        Returns:
            Tuple of ``(weights, mask)`` where:
            - ``weights`` has shape ``(1, V, S)`` — averaging weight matrix
            - ``mask`` has shape ``(1, V)`` — valid output token mask
        """
        k = int((seq_len // output_length) ** 0.5)
        k_squared = k * k
        if k_squared * output_length != seq_len:
            raise ValueError(
                f"Cannot pool {seq_len} patches to {output_length} soft tokens: "
                f"{k=}^2 times {output_length=} must equal {seq_len}."
            )

        # Clamp padding positions (which are -1) to 0 so they don't break
        # the index computation.  Padding patches have zero hidden states so
        # they contribute nothing to the average.
        clamped = pixel_position_ids.clamp(min=0)

        # Compute image width in patches (max_x + 1).
        max_x = clamped[..., 0].max(dim=-1, keepdim=True)[0] + 1  # (1, 1)

        # Compute which output slot each input patch maps to.
        kernel_idxs = torch.div(clamped, k, rounding_mode="floor")  # (1, S, 2)
        kernel_idxs = kernel_idxs[..., 0] + (max_x // k) * kernel_idxs[..., 1]  # (1, S)

        # Build the weight matrix
        weights = F.one_hot(kernel_idxs.long(), output_length).float() / k_squared

        # Transpose for matmul: (1, V, S) so that weights @ hidden_states = (1, V, D)
        weights = weights.transpose(1, 2)  # (1, V, S)

        # Compute output mask: True where at least one patch contributes.
        mask = torch.logical_not((weights == 0).all(dim=2))  # (1, V)

        return weights, mask

    @classmethod
    def _build_export_pool_weights(
        cls,
        *,
        seq_len: int,
        output_length: int,
        pixel_position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, int]:
        """Build a padding-baked pooling matrix for one static profile.

        ``padding_positions`` is completely determined by the construction-time
        position profile.  Instead of exporting a Boolean mask and applying
        ``masked_fill`` at runtime, this helper zeros the corresponding columns
        of the pooling matrix before tracing.  For any input hidden states,

        ``W_baked @ hidden == W @ hidden.masked_fill(padding, 0)``.

        The full pooling output keeps ``output_length`` rows so standalone
        pooler export preserves its eager pooled-feature shape.  The returned
        integer records how many output rows are valid; the full vision-model
        export uses it to remove the static invalid suffix without a Boolean
        output mask.
        """
        if (
            pixel_position_ids.dim() != 3
            or pixel_position_ids.shape[0] != 1
            or pixel_position_ids.shape[-1] != 2
        ):
            raise ValueError(
                "Gemma4 VisionPooler export requires pixel_position_ids with "
                "shape (1, num_patches, 2), got "
                f"{tuple(pixel_position_ids.shape)}."
            )

        weights, _ = cls._build_pool_weights(
            seq_len=seq_len,
            output_length=output_length,
            pixel_position_ids=pixel_position_ids,
        )
        padding_positions = (pixel_position_ids == -1).all(dim=-1)
        weights = weights.masked_fill(padding_positions.unsqueeze(1), 0.0)

        valid_outputs = torch.logical_not((weights == 0).all(dim=2))
        valid_row = valid_outputs[0]
        num_valid_outputs = int(valid_row.sum().item())
        if num_valid_outputs <= 0:
            raise ValueError(
                "Gemma4 VisionPooler export profile contains no valid pooled "
                "output positions."
            )

        # Static Gemma4 profiles use a row-major rectangular patch grid followed
        # by padding.  Their valid pooled rows must therefore form one prefix,
        # which can later be represented by Slice instead of a Boolean mask or
        # an integer Gather input.
        expected_valid_row = (
            torch.arange(output_length, device=valid_row.device) < num_valid_outputs
        )
        if not torch.equal(valid_row, expected_valid_row):
            valid_indices = torch.nonzero(valid_row, as_tuple=True)[0].tolist()
            raise ValueError(
                "Gemma4 VisionPooler static export requires valid pooled "
                "positions to form a contiguous prefix, got indices "
                f"{valid_indices}."
            )

        return weights, num_valid_outputs

    def forward(
        self,
        hidden_states: torch.Tensor,
        pixel_position_ids: torch.Tensor,
        padding_positions: torch.Tensor,
        output_length: int,
    ):
        """Run the pooler and observe pooled visual features.

        Args:
            hidden_states: Vision encoder output with shape ``(B, S, D)``.
            pixel_position_ids: Patch position ids with shape ``(B, S, 2)``.
            padding_positions: Boolean padding mask with shape ``(B, S)``.
            output_length: Number of soft tokens to produce.
        """
        if output_length > hidden_states.shape[1]:
            raise ValueError(
                f"Cannot output more soft tokens (requested {output_length}) than there are patches"
                f" ({hidden_states.shape[1]}). Change the value of `num_soft_tokens` when processing."
            )

        pool_weights, pool_mask = self._build_pool_weights(
            seq_len=pixel_position_ids.shape[1],
            output_length=output_length,
            pixel_position_ids=pixel_position_ids,
        )

        hidden_states = self._fq(hidden_states, self.obs_act_in)

        # Step 1: Zero out padding positions.
        hidden_states = hidden_states.masked_fill(padding_positions.unsqueeze(-1), 0)

        # Step 2: Fake-quantize input (collects stats in CALIB, applies Q-DQ in QUANT).
        hidden_states = self._fq(hidden_states, self.obs_pool_in)

        # Step 3: Fake-quantize pool_weights (weight quantization for matmul).
        pool_weights_q = self._fq(pool_weights, self.obs_pool_weight)

        # Step 4: Spatial pooling via precomputed weight matrix.
        # pool_weights_q: (1, V, S), hidden_states.float(): (1, S, D)
        pooled: torch.Tensor = pool_weights_q @ hidden_states.float()  # (1, V, D)

        # Step 5: Fake-quantize matmul output (intermediate activation).
        pooled = self._fq(pooled, self.obs_pool_matmul_out)

        # Step 6: Scale by sqrt(hidden_size) in float32.
        root_hidden_size = self._fq(self.root_hidden_size, self.obs_root_hidden_size)
        pooled = pooled * root_hidden_size

        # Step 7: Fake-quantize final output (collects stats in CALIB, applies Q-DQ in QUANT).
        pooled = self._fq(pooled, self.obs_pool_out)

        # Step 8: Apply precomputed output mask.
        updated_padding = pool_mask.expand(pooled.shape[0], -1)  # (1, V)

        return pooled, updated_padding

    def _spatial_pool(
        self, hidden_states: torch.Tensor, profile: Gemma4StaticVisionProfile
    ) -> torch.Tensor:
        # Pack each spatial window contiguously for a stride-one AveragePool.
        width = profile.patch_grid_width
        kernel = profile.pooling_kernel_size
        rows, cols = profile.soft_grid_height, profile.soft_grid_width
        depth = hidden_states.shape[-1]
        valid_hidden_states = (
            hidden_states
            if hidden_states.shape[1] == profile.graph_num_patches
            else hidden_states[:, : profile.num_valid_patches]
        )
        strips = valid_hidden_states.reshape(1, rows, kernel * width, depth)
        parts = [
            strips[:, :, i * width : (i + 1) * width].reshape(
                1, rows, cols, kernel * depth
            )
            for i in range(kernel)
        ]
        windows = torch.cat(parts, dim=-1).reshape(1, rows * cols, kernel**2, depth)
        pooled = F.avg_pool2d(
            windows.float().permute(0, 3, 1, 2), (1, kernel**2), stride=1
        )
        pooled = pooled.permute(0, 2, 3, 1).reshape(1, rows * cols, depth)
        pooled = self._fq(pooled, self.obs_pool_matmul_out)
        padding_slots = self.pool_weights.shape[1] - rows * cols
        return F.pad(pooled, (0, 0, 0, padding_slots)) if padding_slots else pooled

    def forward_export(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Run the decomposed static pooler forward.

        Construction-time specialization has already baked padded input columns
        into ``pool_weights``.  The runtime graph therefore contains neither a
        Boolean padding input nor a ``masked_fill`` operation.

        The returned tensor retains all fixed ``output_length`` rows.  Invalid
        suffix rows are zero and are stripped by ``QuantGemma4VisionModel``
        using the construction-time ``num_valid_outputs`` integer.

        Args:
            hidden_states: Vision encoder output ``(1, S, D)``.

        Returns:
            Pooled features with shape ``(1, V, D)`` in float32.
        """
        self.require_entry_available()
        hidden_states = self._fq(hidden_states, self.obs_act_in)

        # Fake-quantize input (collects stats in CALIB, applies Q-DQ in QUANT).
        hidden_states = self._fq(hidden_states, self.obs_pool_in)

        if self.spatial_profile is None:
            pool_weights_q = self._fq(self.pool_weights, self.obs_pool_weight)
            pooled = self._fq(
                pool_weights_q @ hidden_states.float(), self.obs_pool_matmul_out
            )
        else:
            pooled = self._spatial_pool(hidden_states, self.spatial_profile)

        # Scale by sqrt(hidden_size) in float32.
        root_hidden_size = self._fq(self.root_hidden_size, self.obs_root_hidden_size)
        pooled = pooled * root_hidden_size

        # Fake-quantize final output.
        pooled = self._fq(pooled, self.obs_pool_out)

        return pooled

    def as_export_module(
        self,
        mode: ExportMode = "prefill",
        *,
        output_length: int,
        pixel_position_ids: torch.Tensor,
        spatial_pooling: bool = False,
        static_profile: Gemma4StaticVisionProfile | None = None,
    ) -> "Gemma4VisionPoolerPrefillExportAdapter":
        self.require_entry_available()
        if mode != "prefill":
            raise ValueError(f"Unsupported Gemma4 VisionPooler export mode: {mode!r}")

        from tico.quantization.wrapq.wrappers.gemma4.export_adapters import (
            Gemma4VisionPoolerPrefillExportAdapter,
        )

        if self._mode not in (Mode.NO_QUANT, Mode.QUANT):
            raise RuntimeError(
                "Gemma4 VisionPooler export requires NO_QUANT or QUANT mode, "
                f"got {self._mode}."
            )

        if self._mode is Mode.QUANT:
            for obs in self._all_observers():
                obs.require_frozen()

        # Precompute a numeric pooling matrix with padding already baked in.
        weights, num_valid_outputs = self._build_export_pool_weights(
            seq_len=pixel_position_ids.shape[1],
            output_length=output_length,
            pixel_position_ids=pixel_position_ids,
        )
        # A registered profile is a distinct quantization owner. Fresh observers
        # install exact small snapshots, never shared observers or sample stores.
        specialized = QuantGemma4VisionPooler(
            self.module, qcfg=self.qcfg, fp_name=self.fp_name
        )
        specialized.training = self.training
        specialized.root_hidden_size = self.root_hidden_size.detach().clone()
        specialized.register_buffer("pool_weights", weights, persistent=False)
        specialized.num_valid_outputs = num_valid_outputs
        for source, profile in zip(
            self._all_observers(), specialized._all_observers(), strict=True
        ):
            profile.to(device=self.root_hidden_size.device)
            if self._mode is Mode.QUANT:
                state = source.require_frozen()
                if (
                    source is self.obs_pool_weight
                    and state.fake_quant_enabled
                    and source.channel_axis is not None
                    and state.scale is not None
                ):
                    axis = source.channel_axis
                    if (
                        not -weights.ndim <= axis < weights.ndim
                        or weights.shape[axis] != state.scale.numel()
                    ):
                        raise ValueError(
                            "Gemma4 vision pool_weight export does not match the frozen per-channel extent. "
                            "Use a per-tensor pool_weight observer, or reprepare and recalibrate for the requested geometry."
                        )
                profile.install_candidate(state)
            else:
                profile.set_fake_quant_enabled(source.fake_quant_enabled)
        specialized.set_extra_state(self.get_extra_state())

        if spatial_pooling:
            static_profile = static_profile or get_gemma4_static_vision_profile(
                DEFAULT_GEMMA4_STATIC_VISION_PROFILE
            )
            compact = pixel_position_ids.shape[1] == static_profile.graph_num_patches
            expected_output_length = (
                static_profile.num_visual_tokens
                if compact
                else static_profile.max_soft_tokens
            )
            if output_length == expected_output_length and torch.equal(
                pixel_position_ids,
                static_profile.build_image_position_ids(
                    device=pixel_position_ids.device, compact=compact
                ),
            ):
                # Preserve the matrix path for grids that change the coefficient,
                # or intermediate policies that depend on the padded activation shape.
                scalar_domains = self._mode is Mode.NO_QUANT or all(
                    obs.require_frozen().kind in ("affine", "identity")
                    and obs.channel_axis is None
                    for obs in (
                        specialized.obs_act_in,
                        specialized.obs_pool_in,
                        specialized.obs_pool_matmul_out,
                    )
                )
                if scalar_domains and torch.equal(
                    specialized._fq(weights, specialized.obs_pool_weight), weights
                ):
                    specialized.spatial_profile = static_profile

        return Gemma4VisionPoolerPrefillExportAdapter(
            specialized, capability_owner=self
        )
