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

from copy import deepcopy
from typing import cast, Iterable, Optional, TYPE_CHECKING

import torch
import torch.nn as nn

from tico.quantization.config.ptq import PTQConfig
from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.utils.utils import join_name
from tico.quantization.wrapq.wrappers.gemma4.static_vision_profile import (
    has_gemma4_static_vision_profile,
)
from tico.quantization.wrapq.wrappers.llama.export_adapters import (
    register_fake_quant_meta_kernels_for_dynamic_export,
)
from tico.quantization.wrapq.wrappers.ptq_wrapper import PTQWrapper
from tico.quantization.wrapq.wrappers.quant_module_base import (
    QuantModuleBase,
    RuntimeObservationSource,
    StaticObservationSource,
)
from tico.quantization.wrapq.wrappers.registry import try_register

if TYPE_CHECKING:
    from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionModel

    from tico.quantization.wrapq.wrappers.gemma4.static_vision_profile import (
        Gemma4StaticVisionProfile,
    )


@try_register("transformers.models.gemma4.modeling_gemma4.Gemma4VisionModel")
class QuantGemma4VisionModel(QuantModuleBase):
    """PTQ wrapper for the Gemma4 vision model.

    Preparation declares either generic padded vision or fixed compact vision.
    Eager forward preserves that declaration during calibration and inference;
    forward_export specializes position-dependent tensors for torch.export.

    The vision model encodes image pixels into visual soft tokens through:
    - Patch embedder: Projects pixels to patch embeddings with position encoding
    - Encoder: Processes embeddings through transformer layers
    - Pooler: Reduces spatial dimension to fixed number of soft tokens
    - Standardization: Applies learned std_bias and std_scale (if enabled)
    """

    std_bias: torch.Tensor
    std_scale: torch.Tensor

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
        self.static_vision_profile: Optional["Gemma4StaticVisionProfile"] = None
        if has_gemma4_static_vision_profile(self.qcfg.model_args):
            from tico.quantization.wrapq.wrappers.gemma4.static_vision_profile import (
                build_gemma4_static_vision_profile,
                canonicalize_gemma4_static_vision_model_args,
            )

            normalized = canonicalize_gemma4_static_vision_model_args(
                self.qcfg.model_args
            )
            static_vision_args = normalized["vision"]
            self.static_vision_profile = build_gemma4_static_vision_profile(
                normalized,
                vision_config=self.config,
                max_seq_len=int(static_vision_args["visual_start_idx"])
                + int(static_vision_args["num_visual_tokens"]),
            )
        # This declaration is fixed at preparation time, independent of the
        # calibration samples and text fusion layout used by an eager caller.
        self._vision_execution_contract = self._configured_execution_contract()
        self._static_vision_calibrated = False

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

    def _configured_execution_contract(self):
        profile = getattr(self, "static_vision_profile", None)
        if profile is None:
            return None
        return {
            "version": 1,
            "execution": "compact_mask_free",
            "profile": profile.to_manifest(),
        }

    def _validate_execution_contract(self) -> None:
        if (
            getattr(self, "_vision_execution_contract", None)
            != self._configured_execution_contract()
        ):
            raise RuntimeError(
                "Incompatible Gemma4 static vision quantization contract. "
                "Reprepare, recalibrate and regenerate the checkpoint with the configured "
                "static profile; legacy static checkpoints cannot be reused."
            )
        if self.static_vision_profile is not None and not isinstance(
            getattr(self, "_static_vision_calibrated", None), bool
        ):
            raise RuntimeError(
                "Corrupt Gemma4 static vision calibration readiness; reprepare and recalibrate."
            )

    def get_extra_state(self):
        self._validate_execution_contract()
        state = super().get_extra_state()
        if self.static_vision_profile is not None:
            state["vision_execution_contract"] = deepcopy(
                self._vision_execution_contract
            )
            state["static_vision_calibrated"] = self._static_vision_calibrated
        return state

    def set_extra_state(self, state):
        if not isinstance(state, dict):
            raise RuntimeError(
                "Corrupt Gemma4 vision checkpoint state; reprepare and recalibrate."
            )
        expected = self._configured_execution_contract()
        contract = state.get("vision_execution_contract")
        # Existing generic checkpoints retain their original observer contract.
        # Old static checkpoints must never be interpreted as a generic model.
        legacy_static = (
            state.get("static_vision_calibration_contract") is not None
            or state.get("vision_calibration_kind") == "compact"
        )
        if contract != expected or legacy_static:
            raise RuntimeError(
                "Incompatible Gemma4 static vision quantization contract. "
                "Reprepare, recalibrate and regenerate the checkpoint; legacy static "
                "checkpoints and generic/static contract switching are unsupported."
            )
        if expected is not None and not isinstance(
            state.get("static_vision_calibrated"), bool
        ):
            raise RuntimeError(
                "Corrupt Gemma4 static vision calibration readiness; reprepare and recalibrate."
            )
        super().set_extra_state(state)
        self._vision_execution_contract = deepcopy(contract)
        self._static_vision_calibrated = state.get("static_vision_calibrated", False)

    def __setstate__(self, state):
        super().__setstate__(state)
        if "static_vision_profile" not in state:
            if has_gemma4_static_vision_profile(self.qcfg.model_args):
                raise RuntimeError(
                    "Legacy Gemma4 static vision checkpoint. Reprepare, recalibrate "
                    "and regenerate the checkpoint with the configured static profile."
                )
            # Generic whole-module checkpoints predate static profile metadata.
            # Their padded execution and frozen observer grids are unchanged.
            self.static_vision_profile = None
        self._validate_execution_contract()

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
        if (
            self.static_vision_profile is not None
            and prefix + "_extra_state" not in state_dict
        ):
            raise RuntimeError(
                "Missing Gemma4 static vision quantization contract; reprepare, recalibrate and regenerate the checkpoint."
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
        self._validate_execution_contract()

    def _requires_runtime_vision_statistics(self) -> bool:
        return any(
            isinstance(source, RuntimeObservationSource)
            and source.observer.collection_required
            for module in self.modules()
            if isinstance(module, QuantModuleBase)
            for source in module.observation_sources()
        )

    def _validate_freeze(self, plan, available: set[str]) -> None:
        self._validate_execution_contract()
        if (
            self.static_vision_profile is not None
            and "required" in available
            and not self._static_vision_calibrated
            and self._requires_runtime_vision_statistics()
        ):
            raise RuntimeError(
                "Static Gemma4 vision requires a completed compact calibration sample; reprepare and recalibrate."
            )

    def require_static_compact_calibration(
        self, profile: "Gemma4StaticVisionProfile"
    ) -> None:
        """Validate the model declaration and readiness before static export."""
        self._validate_execution_contract()
        if self.static_vision_profile != profile:
            raise RuntimeError(
                "Static vision export requires the profile configured at model preparation; reprepare and recalibrate for this profile."
            )
        if (
            self._mode is Mode.QUANT
            and not self._static_vision_calibrated
            and self._requires_runtime_vision_statistics()
        ):
            raise RuntimeError(
                "Gemma4 static vision requires fresh compact calibration; reprepare, recalibrate and regenerate the checkpoint."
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
        self._validate_execution_contract()
        self._static_vision_calibrated = False
        # Collect std_bias and std_scale statistics if standardize is enabled
        if (
            self.config.standardize
            and self.obs_std_bias is not None
            and self.obs_std_scale is not None
        ):
            self._collect_static(self.obs_std_bias, self.std_bias)
            self._collect_static(self.obs_std_scale, self.std_scale)

    def forward(
        self,
        pixel_values: torch.Tensor,
        pixel_position_ids: torch.Tensor,
        **kwargs,
    ):
        """Run Gemma4 vision model with dynamic shapes and conditional branching.

        This forward method supports:
        - Dynamic output_length computation from pixel_values shape
        - Conditional standardization based on config.standardize

        A configured static profile validates and compacts every image/frame at
        this external eager boundary. Models without a profile retain HF's
        padded variable-geometry computation.

        This method is NOT exportable via torch.export due to dynamic operations.
        Use forward_export() for export.

        Args:
            pixel_values: Patch values with shape (images, patches, patch_vector_size).
            pixel_position_ids: Patch positions with shape (batch_size, max_patches, 2).
                Padding patches are indicated by (-1, -1).
            **kwargs: Additional arguments passed to encoder.

        Returns:
            BaseModelOutputWithPast with last_hidden_state containing visual soft tokens.
        """
        from transformers.models.gemma4.modeling_gemma4 import BaseModelOutputWithPast

        self._validate_execution_contract()
        profile = self.static_vision_profile
        if profile is not None:
            self.require_static_compact_calibration(profile)
            self.require_entry_available()
            if self._mode is Mode.QUANT:
                self.require_capability("required")
            if (
                not isinstance(pixel_values, torch.Tensor)
                or pixel_values.ndim != 3
                or pixel_values.shape[0] < 1
            ):
                raise ValueError(
                    "Static Gemma4 vision expects pixel_values with shape (images, patches, patch_vector_size). Use static preprocessing for each image/frame."
                )
            if (
                not isinstance(pixel_position_ids, torch.Tensor)
                or pixel_position_ids.ndim != 3
                or pixel_position_ids.shape[0] != pixel_values.shape[0]
            ):
                raise ValueError(
                    "Static Gemma4 vision requires canonical pixel_position_ids for every image/frame."
                )
            # Validate the entire external batch before any observer collects.
            # Each image/frame then uses the same batch-size-one compact graph.
            compact_inputs = [
                profile.compact_inputs(
                    pixel_values[i : i + 1], pixel_position_ids[i : i + 1]
                )
                for i in range(pixel_values.shape[0])
            ]
            outputs = [
                self._forward_vision(
                    pixels, positions, compact=True, **kwargs
                ).last_hidden_state
                for pixels, positions in compact_inputs
            ]
            if self._mode is Mode.CALIB:
                self._static_vision_calibrated = True
            return BaseModelOutputWithPast(
                last_hidden_state=cast(torch.FloatTensor, torch.cat(outputs, dim=0))
            )
        return self._forward_vision(
            pixel_values, pixel_position_ids, compact=False, **kwargs
        )

    def _forward_vision(
        self, pixel_values, pixel_position_ids, *, compact: bool, **kwargs
    ):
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
            attention_mask=(
                None if compact else ~padding_positions
            ),  # None is established by the static host geometry contract.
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

        if static_profile is None:
            static_profile = getattr(self, "static_vision_profile", None)
        if static_profile is not None:
            self.require_static_compact_calibration(static_profile)
            static_profile.validate(vision_config=self.config)
            static_profile.validate_image_position_ids(pixel_position_ids, compact=True)

        pooling_kernel_size = self.config.pooling_kernel_size
        max_patches = pixel_position_ids.shape[-2]
        self.output_length = max_patches // (pooling_kernel_size * pooling_kernel_size)
        assert (
            self.output_length * (pooling_kernel_size * pooling_kernel_size)
            == max_patches
        ), "max_patches must be divisible by pooling_kernel_size^2"

        padding_positions = (pixel_position_ids == -1).all(dim=-1)

        self.patch_embedder_export = self.patch_embedder.as_export_module(
            mode=mode,
            pixel_position_ids=pixel_position_ids,
            padding_positions=padding_positions,
        )
        self.encoder_export = self.encoder.as_export_module(
            mode=mode,
            pixel_position_ids=pixel_position_ids,
        )
        profile_kwargs = (
            {"static_profile": static_profile} if static_profile is not None else {}
        )
        self.pooler_export = self.pooler.as_export_module(
            mode=mode,
            output_length=self.output_length,
            pixel_position_ids=pixel_position_ids,
            spatial_pooling=spatial_pooling,
            **profile_kwargs,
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
