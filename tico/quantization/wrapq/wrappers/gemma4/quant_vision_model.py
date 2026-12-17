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

from tico.quantization.config.ptq import PTQConfig
from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.utils.utils import join_name
from tico.quantization.wrapq.wrappers.gemma4.utils import (
    compact_gemma4_vision_inputs,
    validate_gemma4_vision_position_ids,
)
from tico.quantization.wrapq.wrappers.llama.export_adapters import (
    register_fake_quant_meta_kernels_for_dynamic_export,
)
from tico.quantization.wrapq.wrappers.ptq_wrapper import PTQWrapper
from tico.quantization.wrapq.wrappers.quant_module_base import (
    QuantModuleBase,
    StaticObservationSource,
)
from tico.quantization.wrapq.wrappers.registry import try_register

if TYPE_CHECKING:
    from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionModel

    from tico.quantization.wrapq.wrappers.gemma4.export_adapters import (
        Gemma4VisionPoolerPrefillExportAdapter,
    )

    from tico.quantization.wrapq.wrappers.gemma4.static_vision_profile import (
        Gemma4StaticVisionProfile,
    )


@try_register("transformers.models.gemma4.modeling_gemma4.Gemma4VisionModel")
class QuantGemma4VisionModel(QuantModuleBase):
    """PTQ wrapper for the Gemma4 vision model.

    Every prepared vision model uses compact, mask-free execution. Eager
    inputs retain HF preprocessing and may contain different rectangular grids;
    forward_export specializes one grid without changing the checkpoint contract.

    The vision model encodes image pixels into visual soft tokens through:
    - Patch embedder: Projects pixels to patch embeddings with position encoding
    - Encoder: Processes embeddings through transformer layers
    - Pooler: Reduces spatial dimension to fixed number of soft tokens
    - Standardization: Applies learned std_bias and std_scale (if enabled)
    """

    std_bias: torch.Tensor
    std_scale: torch.Tensor
    patch_embedder_export: nn.Module
    encoder_export: nn.Module
    pooler_export: "Gemma4VisionPoolerPrefillExportAdapter"

    def __init__(
        self,
        fp_model: nn.Module,
        *,
        qcfg: Optional[PTQConfig] = None,
        fp_name: Optional[str] = None,
    ):
        fp_model = cast("Gemma4VisionModel", fp_model)
        super().__init__(qcfg, fp_name=fp_name)
        self.module = fp_model
        self.config = fp_model.config
        self._vision_execution_contract = "compact-mask-free-v2"

        # Wrap submodules with PTQWrapper
        # Note: These will use specialized wrappers (QuantGemma4VisionPatchEmbedder,
        # QuantGemma4VisionEncoder, QuantGemma4VisionPooler) if registered
        self.patch_embedder = PTQWrapper(
            fp_model.patch_embedder,
            qcfg=qcfg.child("patch_embedder") if qcfg else None,
            fp_name=join_name(fp_name, "patch_embedder"),
        )
        self.encoder = PTQWrapper(
            fp_model.encoder,
            qcfg=qcfg.child("encoder") if qcfg else None,
            fp_name=join_name(fp_name, "encoder"),
        )
        self.pooler = PTQWrapper(
            fp_model.pooler,
            qcfg=qcfg.child("pooler") if qcfg else None,
            fp_name=join_name(fp_name, "pooler"),
        )

        # Register std_bias and std_scale as buffers if standardize is enabled
        if self.config.standardize:
            self.register_buffer(
                "std_bias",
                (
                    fp_model.std_bias.clone()
                    if hasattr(fp_model, "std_bias")
                    else torch.empty(self.config.hidden_size)
                ),
                persistent=False,
            )
            self.register_buffer(
                "std_scale",
                (
                    fp_model.std_scale.clone()
                    if hasattr(fp_model, "std_scale")
                    else torch.empty(self.config.hidden_size)
                ),
                persistent=False,
            )

        # Observers
        self.obs_minus_bias = self._make_obs("minus_bias")
        self.obs_strip_padding = self._make_obs("strip_padding")
        self.obs_last_hidden_state = self._make_obs("last_hidden_state")
        self.obs_std_bias = (
            self._make_obs("std_bias") if self.config.standardize else None
        )
        self.obs_std_scale = (
            self._make_obs("std_scale") if self.config.standardize else None
        )

    def require_compact_vision_contract(self) -> None:
        """Require the universal computation and normal observer readiness."""
        if getattr(self, "_vision_execution_contract", None) != "compact-mask-free-v2":
            raise RuntimeError(
                "Incompatible Gemma4 vision checkpoint contract; reprepare, recalibrate and regenerate the checkpoint for universal compact vision."
            )
        self.require_entry_available()
        if self._mode is Mode.QUANT:
            self.require_capability("required")

    def get_extra_state(self):
        state = super().get_extra_state()
        state["vision_execution_contract"] = self._vision_execution_contract
        return state

    def set_extra_state(self, state):
        if (
            not isinstance(state, dict)
            or state.get("vision_execution_contract") != "compact-mask-free-v2"
        ):
            raise RuntimeError(
                "Incompatible Gemma4 vision checkpoint contract; reprepare, recalibrate and regenerate the checkpoint for universal compact vision."
            )
        super().set_extra_state(state)
        self._vision_execution_contract = state["vision_execution_contract"]

    def __getstate__(self):
        state = super().__getstate__()
        for name in (
            "patch_embedder_export",
            "encoder_export",
            "pooler_export",
            "output_length",
            "num_valid_pool_outputs",
        ):
            state.pop(name, None)
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        if getattr(self, "_vision_execution_contract", None) != "compact-mask-free-v2":
            raise RuntimeError(
                "Incompatible Gemma4 vision checkpoint contract; reprepare, recalibrate and regenerate the checkpoint for universal compact vision."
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
        if prefix + "_extra_state" not in state_dict:
            raise RuntimeError(
                "Missing Gemma4 compact vision checkpoint contract; reprepare, recalibrate and regenerate the checkpoint."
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

    def _validate_loaded_state(self) -> None:
        if self._vision_execution_contract != "compact-mask-free-v2":
            raise RuntimeError(
                "Incompatible Gemma4 compact vision checkpoint contract; reprepare and recalibrate."
            )

    def observation_sources(self):
        static: tuple[StaticObservationSource, ...] = ()
        if self.config.standardize:
            assert self.obs_std_bias is not None
            assert self.obs_std_scale is not None
            static = (
                self._static_observation_source(
                    "std_bias", self.obs_std_bias, lambda: self.std_bias
                ),
                self._static_observation_source(
                    "std_scale", self.obs_std_scale, lambda: self.std_scale
                ),
            )
        static_observers = {source.observer for source in static}
        return static + self._runtime_observation_sources(
            observer
            for observer in self._all_observers()
            if observer not in static_observers
        )

    def _prepare_calibration(self) -> None:
        """Capture standardization constants after the common observer reset."""
        # Collect std_bias and std_scale statistics if standardize is enabled
        if (
            self.config.standardize
            and self.obs_std_bias is not None
            and self.obs_std_scale is not None
        ):
            self._collect_static(self.obs_std_bias, self.std_bias)
            self._collect_static(self.obs_std_scale, self.std_scale)

    def forward(
        self, pixel_values: torch.Tensor, pixel_position_ids: torch.Tensor, **kwargs
    ):
        """Compact native HF image/frame grids and execute each independently.

        Both padded and compact canonical inputs are accepted. All external
        rows are validated before any observation; different valid lengths are
        never repadded inside the model. Visual tokens concatenate in image order.
        """
        from transformers.models.gemma4.modeling_gemma4 import BaseModelOutputWithPast

        self.require_compact_vision_contract()
        compact_inputs = compact_gemma4_vision_inputs(
            pixel_values,
            pixel_position_ids,
            patch_size=self.config.patch_size,
            pooling_kernel_size=self.config.pooling_kernel_size,
            position_embedding_size=self.config.position_embedding_size,
        )
        try:
            outputs = [
                self._forward_vision(pixels, positions, **kwargs).last_hidden_state
                for pixels, positions in compact_inputs
            ]
        except RuntimeError as exc:
            if "channel extent" not in str(exc) and "channel axis" not in str(exc):
                raise
            raise RuntimeError(
                f"{exc} Gemma4 variable vision geometry requires compatible observer axes: "
                "use per-tensor or feature/head-axis activation observers, or reprepare "
                "and recalibrate for the requested geometry."
            ) from exc
        return BaseModelOutputWithPast(
            last_hidden_state=cast(torch.FloatTensor, torch.cat(outputs, dim=0))
        )

    def _forward_vision(self, pixel_values, pixel_position_ids, **kwargs):
        from transformers.models.gemma4.modeling_gemma4 import BaseModelOutputWithPast

        # Compute output_length dynamically
        pooling_kernel_size = self.config.pooling_kernel_size
        output_length = pixel_values.shape[-2] // (
            pooling_kernel_size * pooling_kernel_size
        )

        # Create padding mask from pixel_position_ids
        padding_positions = (pixel_position_ids == -1).all(dim=-1)

        # Patch embedder
        inputs_embeds = self.patch_embedder(
            pixel_values, pixel_position_ids, padding_positions
        )

        # Encoder
        output = self.encoder(
            inputs_embeds=inputs_embeds,
            attention_mask=None,
            _positions_validated=True,
            pixel_position_ids=pixel_position_ids,
            **kwargs,
        )

        # The encoder may return a BaseModelOutputWithPast (HF original) or a
        # plain tensor (QuantGemma4VisionEncoder wrapper).  Handle both cases.
        if isinstance(output, torch.Tensor):
            encoder_hidden = output
        else:
            encoder_hidden = output.last_hidden_state

        # Pooler
        hidden_states, pooler_mask = self.pooler(
            hidden_states=encoder_hidden,
            pixel_position_ids=pixel_position_ids,
            padding_positions=padding_positions,
            output_length=output_length,
        )

        # Strip padding tokens
        hidden_states = hidden_states[pooler_mask]
        hidden_states = self._fq(hidden_states, self.obs_strip_padding)

        # Standardization (conditional based on config)
        if self.config.standardize:
            std_bias = self.std_bias
            std_scale = self.std_scale
            if self._mode is Mode.QUANT:
                assert self.obs_std_bias is not None
                assert self.obs_std_scale is not None
                std_bias = self.obs_std_bias.fake_quant(std_bias)
                std_scale = self.obs_std_scale.fake_quant(std_scale)
            hidden_states = hidden_states - std_bias.float()
            hidden_states = self._fq(hidden_states, self.obs_minus_bias)
            hidden_states = hidden_states * std_scale.float()

        # Cast to input dtype
        hidden_states = hidden_states.to(inputs_embeds.dtype)

        # Quantize output
        hidden_states = self._fq(hidden_states, self.obs_last_hidden_state)

        return BaseModelOutputWithPast(
            last_hidden_state=cast(torch.FloatTensor, hidden_states)
        )

    def forward_export(self, pixel_values: torch.Tensor):
        """Run the pixel-values-only static vision graph for torch.export.

        All position-dependent tensors are materialized by ``as_export_module``.
        The exported ABI therefore contains only the compact static patch
        values and cannot mix runtime coordinates with baked encoder or pooler
        templates.
        """
        self.require_entry_available()
        from transformers.models.gemma4.modeling_gemma4 import BaseModelOutputWithPast

        inputs_embeds = self.patch_embedder_export(pixel_values)
        encoder_hidden = self.encoder_export(inputs_embeds)

        hidden_states = self.pooler_export(
            hidden_states=encoder_hidden,
        )

        # Static profiles place all valid pooled rows in one prefix.  Slice and
        # reshape reproduce eager ``hidden_states[pooler_mask]`` without a
        # Boolean tensor in the exported graph.
        if self.num_valid_pool_outputs != self.output_length:
            hidden_states = hidden_states[:, : self.num_valid_pool_outputs, :]
        hidden_states = hidden_states.reshape(-1, self.config.hidden_size)
        hidden_states = self._fq(hidden_states, self.obs_strip_padding)

        if self.config.standardize:
            assert self.obs_std_bias is not None
            assert self.obs_std_scale is not None
            std_bias = self._fq(self.std_bias, self.obs_std_bias)
            std_scale = self._fq(self.std_scale, self.obs_std_scale)
            hidden_states = hidden_states - std_bias.float()
            hidden_states = self._fq(hidden_states, self.obs_minus_bias)
            hidden_states = hidden_states * std_scale.float()

        hidden_states = hidden_states.to(inputs_embeds.dtype)
        hidden_states = self._fq(hidden_states, self.obs_last_hidden_state)
        return BaseModelOutputWithPast(
            last_hidden_state=cast(torch.FloatTensor, hidden_states)
        )

    def as_export_module(
        self,
        mode: str = "prefill",
        *,
        pixel_position_ids: torch.Tensor,
        spatial_pooling: bool = False,
        static_profile: Optional["Gemma4StaticVisionProfile"] = None,
        **kwargs,
    ) -> nn.Module:
        """Prepare the model for torch.export by precomputing static tensors.

        This method:
        1. Requires either NO_QUANT or QUANT mode
        2. Recursively converts submodules to fixed-profile export adapters
        3. Bakes patch positions, padding, encoder, and pooler templates
        4. Returns a module whose runtime ABI accepts only ``pixel_values``

        Submodule export adapters are stored as separate attributes
        (``patch_embedder_export``, ``encoder_export``, and ``pooler_export``)
        so that the original wrapper attributes are not mutated.
        ``forward_export()`` uses only these static export paths.

        Args:
            mode: Export mode (only "prefill" is supported).
            pixel_position_ids: Construction-time patch positions with shape
                ``(1, num_patches, 2)``. They specialize all position-dependent
                templates and do not remain as a runtime graph input.
            **kwargs: Additional arguments (unused).

        Returns:
            Gemma4VisionModelPrefillExportAdapter wrapping this module.
        """
        self.require_entry_available()
        if mode != "prefill":
            raise ValueError(f"Unsupported Gemma4 VisionModel export mode: {mode!r}")

        if self._mode not in (Mode.NO_QUANT, Mode.QUANT):
            raise RuntimeError(
                "Gemma4 VisionModel export requires NO_QUANT or QUANT mode, "
                f"got {self._mode}."
            )

        if self._mode is Mode.QUANT:
            self.require_capability("required")

        if (
            pixel_position_ids.dim() != 3
            or pixel_position_ids.shape[0] != 1
            or pixel_position_ids.shape[-1] != 2
        ):
            raise ValueError(
                "pixel_position_ids must have shape (1, num_patches, 2), "
                f"got {tuple(pixel_position_ids.shape)}."
            )

        if static_profile is not None:
            static_profile.validate(vision_config=self.config)
            static_profile.validate_image_position_ids(pixel_position_ids, compact=True)

        self.require_compact_vision_contract()
        _, _, max_patches = validate_gemma4_vision_position_ids(
            pixel_position_ids,
            pooling_kernel_size=self.config.pooling_kernel_size,
            position_embedding_size=self.config.position_embedding_size,
            allow_padding=False,
        )
        self.output_length = max_patches // self.config.pooling_kernel_size**2

        padding_positions = (pixel_position_ids == -1).all(dim=-1)

        object.__setattr__(
            self,
            "patch_embedder_export",
            self.patch_embedder.as_export_module(
                mode=mode,
                pixel_position_ids=pixel_position_ids,
                padding_positions=padding_positions,
            ),
        )
        object.__setattr__(
            self,
            "encoder_export",
            self.encoder.as_export_module(
                mode=mode,
                pixel_position_ids=pixel_position_ids,
            ),
        )
        profile_kwargs = (
            {"static_profile": static_profile} if static_profile is not None else {}
        )
        object.__setattr__(
            self,
            "pooler_export",
            self.pooler.as_export_module(
                mode=mode,
                output_length=self.output_length,
                pixel_position_ids=pixel_position_ids,
                spatial_pooling=spatial_pooling,
                **profile_kwargs,
            ),
        )
        self.num_valid_pool_outputs = int(self.pooler_export.num_valid_outputs)
        if not 0 < self.num_valid_pool_outputs <= self.output_length:
            raise ValueError(
                "Gemma4 vision pooler produced an invalid static valid-output "
                f"count: valid={self.num_valid_pool_outputs}, "
                f"capacity={self.output_length}."
            )

        if self._mode is Mode.QUANT:
            register_fake_quant_meta_kernels_for_dynamic_export()

        from tico.quantization.wrapq.wrappers.gemma4.export_adapters import (
            Gemma4VisionModelPrefillExportAdapter,
        )

        return Gemma4VisionModelPrefillExportAdapter(wrapped_model=self)

    def _all_observers(self) -> Iterable:
        """Return observers reachable in the configured vision-model path."""
        yield self.obs_last_hidden_state
        yield self.obs_strip_padding
        if self.config.standardize:
            yield self.obs_minus_bias
            if self.obs_std_bias is not None:
                yield self.obs_std_bias
            if self.obs_std_scale is not None:
                yield self.obs_std_scale
