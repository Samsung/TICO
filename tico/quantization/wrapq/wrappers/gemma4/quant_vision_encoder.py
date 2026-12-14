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

from typing import Any, cast, Optional, Tuple, TYPE_CHECKING

import torch
import torch.nn as nn

from tico.quantization.config.ptq import ExportMode, PTQConfig
from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.observers.base import ObserverBase
from tico.quantization.wrapq.utils.utils import join_name
from tico.quantization.wrapq.wrappers.gemma4.export_adapters import (
    Gemma4VisionEncoderPrefillExportAdapter,
)
from tico.quantization.wrapq.wrappers.ptq_wrapper import PTQWrapper
from tico.quantization.wrapq.wrappers.quant_module_base import QuantModuleBase
from tico.quantization.wrapq.wrappers.registry import try_register

if TYPE_CHECKING:
    from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionEncoder


@try_register("transformers.models.gemma4.modeling_gemma4.Gemma4VisionEncoder")
class QuantGemma4VisionEncoder(QuantModuleBase):
    """Mask-free vision encoder for variable compact image geometries.

    Eager forward gathers RoPE for already validated compact coordinates. Export
    prepares fixed RoPE buffers; neither path accepts padding or an attention mask.
    """

    _VISION_EXECUTION_CONTRACT = "compact-mask-free-v2"
    cos_table: torch.Tensor
    sin_table: torch.Tensor
    position_embeddings_cos_template: torch.Tensor
    position_embeddings_sin_template: torch.Tensor

    def __init__(
        self,
        fp_encoder: nn.Module,
        *,
        qcfg: Optional[PTQConfig] = None,
        fp_name: Optional[str] = None,
    ):
        fp_encoder = cast("Gemma4VisionEncoder", fp_encoder)
        super().__init__(qcfg, fp_name=fp_name)
        if "attention_mask" in self.qcfg.overrides:
            raise ValueError(
                "Gemma4 compact vision has no attention_mask observer. Remove the override and reprepare and recalibrate."
            )
        self._vision_execution_contract = self._VISION_EXECUTION_CONTRACT
        self.module = fp_encoder
        self.config = fp_encoder.config
        self.rotary_emb = fp_encoder.rotary_emb
        self.layers = nn.ModuleList(
            [
                PTQWrapper(
                    layer,
                    qcfg=qcfg.child("layers").child(str(i)) if qcfg else None,
                    fp_name=join_name(fp_name, f"layers.{i}"),
                )
                for i, layer in enumerate(fp_encoder.layers)
            ]
        )

        mk = self._make_obs
        self.obs_act_in = mk("act_in")
        self.obs_position_cos = mk("position_embeddings_cos")
        self.obs_position_sin = mk("position_embeddings_sin")
        self.obs_encoder_out = mk("encoder_out")

        # Register RoPE tables for `forward`
        self._register_rope_tables()

    def __getstate__(self):
        state = super().__getstate__().copy()
        state["_buffers"] = {
            key: value
            for key, value in state["_buffers"].items()
            if key
            not in {
                "position_embeddings_cos_template",
                "position_embeddings_sin_template",
            }
        }
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        if (
            getattr(self, "_vision_execution_contract", None)
            != self._VISION_EXECUTION_CONTRACT
        ):
            raise RuntimeError(
                "Unsupported Gemma4 vision checkpoint; reprepare, recalibrate and regenerate the checkpoint."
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
                "Missing Gemma4 compact vision contract; reprepare, recalibrate and regenerate the checkpoint."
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

    def get_extra_state(self):
        state = super().get_extra_state()
        state["vision_execution_contract"] = self._VISION_EXECUTION_CONTRACT
        return state

    def set_extra_state(self, state):
        if (
            not isinstance(state, dict)
            or state.get("vision_execution_contract") != self._VISION_EXECUTION_CONTRACT
        ):
            raise RuntimeError(
                "Unsupported Gemma4 vision checkpoint; reprepare, recalibrate and regenerate the checkpoint."
            )
        super().set_extra_state(state)

    def _register_rope_tables(self) -> None:
        """Precompute sin/cos lookup tables for ALL possible position ID values.

        position_embedding_size defines the vocabulary size for position IDs
        (max position value = position_embedding_size - 1).
        This replaces the dynamic matmul+cos/sin computation in forward()
        with a simple gather from precomputed tables.

        Called from ``__init__`` so tables are available during calibration.
        """
        inv_freq = self.rotary_emb.inv_freq  # [spatial_dim // 2]
        attention_scaling = self.rotary_emb.attention_scaling

        max_pos = self.config.position_embedding_size  # e.g. 10240
        position_indices = torch.arange(
            max_pos, dtype=torch.float, device=inv_freq.device
        )  # [0..max_pos-1]
        # freq_table[pos, i] = inv_freq[i] * pos  — equivalent to the matmul in original forward
        freq_table = torch.outer(
            position_indices, inv_freq
        )  # [max_pos, spatial_dim//2]
        # Concat to match the full embedding dim per spatial dim (same as original: cat(freqs, freqs))
        emb_table = torch.cat(
            (freq_table, freq_table), dim=-1
        )  # [max_pos, spatial_dim]
        cos_table = emb_table.cos() * attention_scaling  # [max_pos, spatial_dim]
        sin_table = emb_table.sin() * attention_scaling  # [max_pos, spatial_dim]
        self.register_buffer("cos_table", cos_table, persistent=False)
        self.register_buffer("sin_table", sin_table, persistent=False)

    def _gather_position_embeddings(
        self,
        pixel_position_ids: torch.Tensor,
        dtype: torch.dtype = torch.float32,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Gather position embeddings from precomputed lookup tables.

        Equivalent to ``Gemma4VisionRotaryEmbedding.forward()`` but uses
        precomputed ``cos_table``/``sin_table`` instead of dynamic matmul.

        Args:
            pixel_position_ids: Patch positions as (x, y) coordinates,
                shaped ``(B, S, 2)``.  Padding patches have (-1, -1).
            dtype: Target dtype for the output tensors.

        Returns:
            ``(cos, sin)`` tuple each shaped ``(B, S, head_dim)``.
        """
        all_cos, all_sin = [], []
        for i in range(2):
            dim_pos = pixel_position_ids[
                :, :, i
            ]  # [B, S], validated compact coordinates
            all_cos.append(self.cos_table[dim_pos])
            all_sin.append(self.sin_table[dim_pos])
        cos = torch.cat(all_cos, dim=-1).to(dtype=dtype)  # [B, S, head_dim]
        sin = torch.cat(all_sin, dim=-1).to(dtype=dtype)  # [B, S, head_dim]
        return (cos, sin)

    def uses_sdpa_attention(self) -> bool:
        """Return whether every encoder layer uses the ``sdpa`` layout."""
        layouts = set()
        for layer in self.layers:
            attention = getattr(
                getattr(getattr(layer, "wrapped", layer), "self_attn", None),
                "wrapped",
                None,
            )
            options = getattr(attention, "attn_options", None)
            layouts.add("unrolled" if options is None else options.layout)
        if len(layouts) > 1:
            raise RuntimeError(
                "Gemma4 vision encoder layers must share one attention layout, "
                f"got {sorted(layouts)}."
            )
        return layouts == {"sdpa"}

    @staticmethod
    def _validate_compact_positions(pixel_position_ids: torch.Tensor) -> None:
        if pixel_position_ids.ndim != 3 or pixel_position_ids.shape[-1] != 2:
            raise ValueError(
                "Gemma4 vision encoder requires compact pixel_position_ids with shape (B,S,2)."
            )
        if not torch.compiler.is_compiling() and bool((pixel_position_ids < 0).any()):
            raise ValueError(
                "Gemma4 vision encoder requires compact coordinates without padding; use the vision model host boundary."
            )

    # ------------------------------------------------------------------
    # Dynamic evaluation forward
    # ------------------------------------------------------------------

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        pixel_position_ids: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Run the vision encoder with dynamic RoPE on compact coordinates.

        This path mirrors the Hugging Face ``Gemma4VisionEncoder`` forward and
        is used during calibration and accuracy evaluation. It gathers position
        embeddings for the compact coordinates without constructing a mask.

        Args:
            inputs_embeds: Input patch embeddings shaped ``(B, S, hidden_size)``.
            attention_mask: Optional 2-D attention mask shaped ``(B, S)``.
                ``None`` means every patch is valid; callers own that validation.
            pixel_position_ids: Optional 2-D pixel position ids shaped
                ``(B, S, 2)``.  Hugging Face name for the same tensor.
            **kwargs: Additional keyword arguments forwarded to each encoder
                layer for Hugging Face API compatibility.

        Returns:
            Output hidden states shaped ``(B, S, hidden_size)``.
        """
        # Compute position_embeddings dynamically from lookup tables using
        # the actual pixel_position_ids for this batch.
        if attention_mask is not None:
            raise ValueError(
                "Gemma4 vision encoder is mask-free; compact processor padding at the vision model boundary."
            )
        if pixel_position_ids is None:
            raise ValueError("Gemma4 vision encoder requires pixel_position_ids.")
        if not kwargs.pop("_positions_validated", False):
            self._validate_compact_positions(pixel_position_ids)
        cos, sin = self._gather_position_embeddings(
            pixel_position_ids, dtype=inputs_embeds.dtype
        )

        # Observe position embeddings
        cos = self._fq(cos, self.obs_position_cos)
        sin = self._fq(sin, self.obs_position_sin)
        position_embeddings = (cos, sin)

        hidden_states = self._fq(inputs_embeds, self.obs_act_in)

        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                attention_mask=None,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        return self._fq(hidden_states, self.obs_encoder_out)

    # ------------------------------------------------------------------
    # Static export forward
    # ------------------------------------------------------------------

    def forward_export(
        self,
        inputs_embeds: torch.Tensor,
    ) -> torch.Tensor:
        """Run the vision encoder using pre-computed static templates.

        This path uses position embeddings from pre-computed templates
        that were materialised by
        ``as_export_module``.  It contains no dynamic shape-dependent
        computation and is safe for ``torch.export`` tracing.

        Args:
            inputs_embeds: Input patch embeddings shaped ``(1, S, hidden_size)``.

        Returns:
            Output hidden states shaped ``(1, S, hidden_size)``.
        """
        # Precomputed position embeddings.
        self.require_entry_available()
        cos = self._fq(
            self.position_embeddings_cos_template,
            self.obs_position_cos,
        )
        sin = self._fq(
            self.position_embeddings_sin_template,
            self.obs_position_sin,
        )
        position_embeddings = (cos, sin)

        hidden_states = self._fq(inputs_embeds, self.obs_act_in)

        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                attention_mask=None,
                position_embeddings=position_embeddings,
            )

        return self._fq(hidden_states, self.obs_encoder_out)

    # ------------------------------------------------------------------
    # Export adapter
    # ------------------------------------------------------------------

    def as_export_module(
        self,
        mode: ExportMode = "prefill",
        *,
        pixel_position_ids: torch.Tensor,
    ) -> nn.Module:
        """Return a static export adapter for the requested execution mode.

        ``forward_export`` uses fixed RoPE templates and no mask.

        Args:
            mode: Export mode (only ``"prefill"`` is supported).
            pixel_position_ids: Fixed 2-D pixel position ids shaped
                ``(1, S, 2)``.

        Returns:
            A ``Gemma4VisionEncoderPrefillExportAdapter`` wrapping this module.
        """
        self.require_entry_available()
        if mode != "prefill":
            raise ValueError(f"Unsupported Gemma4 vision encoder export mode: {mode!r}")

        if self._mode not in (Mode.NO_QUANT, Mode.QUANT):
            raise RuntimeError(
                "Gemma4 vision encoder export requires NO_QUANT or QUANT mode, "
                f"got {self._mode}."
            )

        if self._mode is Mode.QUANT:
            self.require_capability("required")

        # Hugging Face casts vision RoPE to the hidden-state dtype. Match the
        # encoder compute dtype when baking static templates so BF16 models do
        # not promote only Q/K to FP32 while V remains BF16.
        template_dtype = next(self.module.parameters()).dtype
        if pixel_position_ids is None:
            raise ValueError("Gemma4 vision encoder requires pixel_position_ids.")
        self._validate_compact_positions(pixel_position_ids)
        cos, sin = self._gather_position_embeddings(
            pixel_position_ids,
            dtype=template_dtype,
        )
        self.register_buffer("position_embeddings_cos_template", cos, persistent=False)
        self.register_buffer("position_embeddings_sin_template", sin, persistent=False)

        if self.uses_sdpa_attention():
            for layer in self.layers:
                encoder_layer = cast(Any, cast(PTQWrapper, layer).wrapped)
                encoder_layer.self_attn.wrapped.prepare_static_export()

        return Gemma4VisionEncoderPrefillExportAdapter(self)

    def observation_sources(self):
        """Declare local observations delivered by this wrapper during forward."""
        return self._runtime_observation_sources()

    def _all_observers(self) -> tuple[ObserverBase, ...]:
        """Return observers owned directly by this wrapper."""
        return (
            self.obs_act_in,
            self.obs_position_cos,
            self.obs_position_sin,
            self.obs_encoder_out,
        )
