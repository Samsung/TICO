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

from typing import cast, Optional, Tuple, TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from tico.quantization.config.gemma4_attention import (
    Gemma4VisionAttentionOptions,
    get_gemma4_vision_attention_options,
    validate_gemma4_vision_attention_options,
    VisionAttentionLayout,
)
from tico.quantization.config.ptq import PTQConfig
from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.observers.base import ObserverBase
from tico.quantization.wrapq.observers.mx import MXObserver
from tico.quantization.wrapq.utils.utils import join_name
from tico.quantization.wrapq.wrappers.gemma4.utils import sdpa_logits_absmax
from tico.quantization.wrapq.wrappers.ptq_wrapper import PTQWrapper
from tico.quantization.wrapq.wrappers.quant_module_base import QuantModuleBase
from tico.quantization.wrapq.wrappers.registry import try_register

if TYPE_CHECKING:
    from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionAttention


@try_register("transformers.models.gemma4.modeling_gemma4.Gemma4VisionAttention")
class QuantGemma4VisionAttention(QuantModuleBase):
    """Mask-free PTQ vision attention on independently compacted images.

    The vision model validates and removes processor padding before this wrapper.
    QK, scaling, softmax and PV remain explicit in the unrolled layout; the
    logits observer owns the softmax input grid. The SDPA layout preserves its
    scalar logits range and canonical head-major output observer semantics.
    """

    _VISION_EXECUTION_CONTRACT = "compact-mask-free-v2"
    _ROPE_NDIM = 2

    def __init__(
        self,
        fp_attn: nn.Module,
        *,
        qcfg: Optional[PTQConfig] = None,
        fp_name: Optional[str] = None,
    ):
        fp_attn = cast("Gemma4VisionAttention", fp_attn)
        super().__init__(qcfg, fp_name=fp_name)
        self.attn_options = get_gemma4_vision_attention_options(self.qcfg)
        for site in ("attn_mask", "mask_add"):
            if site in self.qcfg.overrides:
                migration = (
                    " Configure logits to control the softmax input grid."
                    if site == "mask_add"
                    else " Remove the mask override."
                )
                raise ValueError(
                    f"Gemma4 compact vision has no {site} observer."
                    + migration
                    + " Reprepare and recalibrate the model."
                )
        self._vision_execution_contract = self._VISION_EXECUTION_CONTRACT
        self._sdpa_export_logits_absmax: Optional[float] = None
        self.module = fp_attn
        self.config = fp_attn.config
        self.layer_idx = fp_attn.layer_idx
        self.layer_type = getattr(fp_attn, "layer_type", None)
        self.head_dim = int(fp_attn.head_dim)
        self.num_heads = int(
            getattr(fp_attn, "num_heads", self.config.num_attention_heads)
        )
        self.num_key_value_heads = int(
            getattr(
                fp_attn,
                "num_key_value_heads",
                self.config.num_key_value_heads,
            )
        )
        self.num_key_value_groups = int(fp_attn.num_key_value_groups)
        self.scaling = float(getattr(fp_attn, "scaling", 1.0))
        self.attention_dropout = float(
            getattr(fp_attn, "attention_dropout", 0.0) or 0.0
        )
        self.is_causal = bool(getattr(fp_attn, "is_causal", False))

        self.q_proj = PTQWrapper(
            fp_attn.q_proj,
            qcfg=qcfg.child("q_proj") if qcfg else None,
            fp_name=join_name(fp_name, "q_proj"),
        )
        self.k_proj = PTQWrapper(
            fp_attn.k_proj,
            qcfg=qcfg.child("k_proj") if qcfg else None,
            fp_name=join_name(fp_name, "k_proj"),
        )
        self.v_proj = PTQWrapper(
            fp_attn.v_proj,
            qcfg=qcfg.child("v_proj") if qcfg else None,
            fp_name=join_name(fp_name, "v_proj"),
        )
        self.o_proj = PTQWrapper(
            fp_attn.o_proj,
            qcfg=qcfg.child("o_proj") if qcfg else None,
            fp_name=join_name(fp_name, "o_proj"),
        )
        self.q_norm = PTQWrapper(
            fp_attn.q_norm,
            qcfg=qcfg.child("q_norm") if qcfg else None,
            fp_name=join_name(fp_name, "q_norm"),
        )
        self.k_norm = PTQWrapper(
            fp_attn.k_norm,
            qcfg=qcfg.child("k_norm") if qcfg else None,
            fp_name=join_name(fp_name, "k_norm"),
        )
        self.v_norm = PTQWrapper(
            fp_attn.v_norm,
            qcfg=qcfg.child("v_norm") if qcfg else None,
            fp_name=join_name(fp_name, "v_norm"),
        )

        mk = self._make_obs
        self.obs_hidden = mk("hidden")

        # RoPE tables.
        self.obs_cos = mk("cos")
        self.obs_sin = mk("sin")

        # rotate_half sub-steps for Q.
        self.obs_q_x1 = mk("q_x1")
        self.obs_q_x2 = mk("q_x2")
        self.obs_q_neg = mk("q_neg")
        self.obs_q_cat = mk("q_cat")

        # rotate_half sub-steps for K.
        self.obs_k_x1 = mk("k_x1")
        self.obs_k_x2 = mk("k_x2")
        self.obs_k_neg = mk("k_neg")
        self.obs_k_cat = mk("k_cat")

        # RoPE combine points.
        self.obs_q_cos = mk("q_cos")
        self.obs_q_sin = mk("q_sin")
        self.obs_q_rot = mk("q_rot")
        self.obs_k_cos = mk("k_cos")
        self.obs_k_sin = mk("k_sin")
        self.obs_k_rot = mk("k_rot")

        # Mask-free attention math.
        self.obs_logits_raw = mk("logits_raw")
        self.obs_scale = mk("scale")
        self.obs_logits = mk("logits")
        self.obs_softmax = mk("softmax")
        self.obs_attn_out = mk("attn_out")
        self.obs_attn_weights = mk("attn_weights")
        self.obs_attn_out_h = mk("attn_out_h")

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

    def _fq_attention_output(
        self, tensor: torch.Tensor, *, token_major: bool
    ) -> torch.Tensor:
        # Calibration and fake quantization use canonical [B,H,S,D] axes for
        # shape-dependent grids. MX shares exponents dynamically, but its axis
        # still denotes the same semantic dimension across core layouts.
        observer = self.obs_attn_out_h
        axis = (
            observer.axis if isinstance(observer, MXObserver) else observer.channel_axis
        )
        if token_major and axis is not None and axis % 4 in (1, 2):
            return self._fq(tensor.transpose(1, 2), observer).transpose(1, 2)
        return self._fq(tensor, observer)

    def select_layout(self, layout: VisionAttentionLayout) -> None:
        """Select the attention layout of a prepared wrapper.

        The observers calibrated for the explicit graph cover the fused
        operator, so a frozen ``"unrolled"`` checkpoint can switch to
        ``"sdpa"`` without recalibration. Quantization state is not touched.
        """
        options = Gemma4VisionAttentionOptions(layout=layout)
        validate_gemma4_vision_attention_options(options)
        self.attn_options = options
        self._sdpa_export_logits_absmax = None

    def prepare_static_export(self) -> None:
        """Resolve values that the export trace cannot read from observers."""
        if self.attn_options.layout == "sdpa" and self._mode is Mode.QUANT:
            self._sdpa_export_logits_absmax = self._sdpa_logits_absmax()

    def _sdpa_logits_absmax(self) -> float:
        """Return the frozen logit range carried as ``logits_absmax``."""
        return sdpa_logits_absmax(self.obs_logits, owner="Gemma4 vision")

    @staticmethod
    def _expand_rope_table(table: torch.Tensor) -> torch.Tensor:
        """Return a RoPE table shaped as ``(B, S, 1, H)`` for vision attention."""
        if table.dim() == 2:
            table = table.unsqueeze(0)
        if table.dim() == 3:
            table = table.unsqueeze(2)
        if table.dim() != 4:
            raise RuntimeError(
                "Gemma4 vision RoPE table must have rank 2, 3, or 4, "
                f"got shape={tuple(table.shape)}."
            )
        return table

    def _rot(
        self,
        tensor: torch.Tensor,
        obs_x1,
        obs_x2,
        obs_neg,
        obs_cat,
    ) -> torch.Tensor:
        """Apply Gemma4/Hugging Face ``rotate_half`` as ``[-x2, x1]``."""
        x1, x2 = torch.chunk(tensor, 2, dim=-1)
        x1 = self._fq(x1, obs_x1)
        x2 = self._fq(x2, obs_x2)
        neg_x2 = self._fq(-x2, obs_neg)
        return self._fq(torch.cat((neg_x2, x1), dim=-1), obs_cat)

    def _apply_rope_part(
        self,
        tensor: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        obs_x1,
        obs_x2,
        obs_neg,
        obs_cat,
        obs_cos,
        obs_sin,
        obs_rot,
    ) -> torch.Tensor:
        """Apply one spatial RoPE partition to Q or K before head transposition."""
        half = self._rot(tensor, obs_x1, obs_x2, obs_neg, obs_cat)
        cos_part = self._fq(tensor * cos, obs_cos)
        sin_part = self._fq(half * sin, obs_sin)
        return self._fq(cos_part + sin_part, obs_rot)

    def _apply_multidimensional_rope(
        self,
        tensor: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        obs_x1,
        obs_x2,
        obs_neg,
        obs_cat,
        obs_cos,
        obs_sin,
        obs_rot,
    ) -> torch.Tensor:
        """Apply Gemma4 2-D RoPE to Q or K.

        ``Gemma4VisionRotaryEmbedding`` concatenates one RoPE table for each of
        the x and y dimensions. Gemma4 vision therefore always partitions the
        head channels into exactly two parts instead of deriving the partition
        count from ``position_ids`` at runtime.
        """
        ndim = self._ROPE_NDIM
        num_input_channels = int(tensor.shape[-1])
        num_rotated_channels_per_dim = 2 * (num_input_channels // (2 * ndim))

        if num_rotated_channels_per_dim <= 0:
            raise ValueError(
                "Invalid Gemma4 vision RoPE configuration: "
                "num_rotated_channels_per_dim must be positive, got "
                f"{num_rotated_channels_per_dim} "
                f"(head_dim={num_input_channels}, ndim={ndim})."
            )
        if num_rotated_channels_per_dim * ndim != num_input_channels:
            raise ValueError(
                "Gemma4 vision head_dim must be divisible by ``2 * ndim`` for "
                "multidimensional RoPE: "
                f"head_dim={num_input_channels}, ndim={ndim}."
            )

        split_sizes = [num_rotated_channels_per_dim] * ndim
        cos = self._expand_rope_table(cos)
        sin = self._expand_rope_table(sin)

        tensor_parts = torch.split(tensor, split_sizes, dim=-1)
        cos_parts = torch.split(cos, split_sizes, dim=-1)
        sin_parts = torch.split(sin, split_sizes, dim=-1)

        rotated_parts = [
            self._apply_rope_part(
                tensor_parts[idx],
                cos_parts[idx],
                sin_parts[idx],
                obs_x1,
                obs_x2,
                obs_neg,
                obs_cat,
                obs_cos,
                obs_sin,
                obs_rot,
            )
            for idx in range(ndim)
        ]
        return torch.cat(rotated_parts, dim=-1)

    def _attention_forward(
        self,
        *,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run grouped-query vision attention without materializing repeated K/V."""
        batch_size, num_heads, q_len, _ = query_states.shape
        num_kv_heads = key_states.size(1)
        kv_rep = self.num_key_value_groups

        attn_weights_parts: list[torch.Tensor] = []
        attn_out_parts: list[torch.Tensor] = []

        for kv_idx in range(num_kv_heads):
            key_i = key_states[:, kv_idx : kv_idx + 1, :, :]
            value_i = value_states[:, kv_idx : kv_idx + 1, :, :]
            head_start = kv_idx * kv_rep
            head_end = min(head_start + kv_rep, num_heads)
            query_i = query_states[:, head_start:head_end, :, :]
            if query_i.size(1) == 0:
                continue

            logits_i = query_i @ key_i.transpose(-2, -1)
            logits_i = self._fq(logits_i, self.obs_logits_raw)
            scale = self._fq(
                torch.tensor(
                    self.scaling,
                    device=logits_i.device,
                    dtype=logits_i.dtype,
                ),
                self.obs_scale,
            )
            logits_i = self._fq(logits_i * scale, self.obs_logits)

            attn_i = torch.softmax(logits_i, dim=-1, dtype=torch.float32).to(
                query_states.dtype
            )
            if self.training and self.attention_dropout > 0.0:
                attn_i = F.dropout(attn_i, p=self.attention_dropout, training=True)
            attn_i = self._fq(attn_i, self.obs_softmax)

            out_i = self._fq(attn_i @ value_i, self.obs_attn_out)
            attn_weights_parts.append(attn_i)
            attn_out_parts.append(out_i)

        if not attn_out_parts:
            raise RuntimeError("Gemma4 vision attention produced no head outputs.")

        attn_weights = self._fq(
            torch.cat(attn_weights_parts, dim=1),
            self.obs_attn_weights,
        )
        attn_out_h = self._fq_attention_output(
            torch.cat(attn_out_parts, dim=1),
            token_major=False,
        )
        attn_output = attn_out_h.transpose(1, 2).reshape(batch_size, q_len, -1)
        return self.o_proj(attn_output), attn_weights

    def _forward_sdpa(
        self,
        *,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
    ) -> tuple[torch.Tensor, None]:
        """Run bidirectional SDPA without a keep vector or additive mask."""
        batch_size, seq_len, _, _ = query_states.shape
        if self.training and self.attention_dropout > 0.0:
            raise RuntimeError("Gemma4 vision SDPA layout does not support dropout.")

        def _scores() -> torch.Tensor:
            keys = key_states.transpose(1, 2)
            if self.num_key_value_groups != 1:
                keys = keys.repeat_interleave(self.num_key_value_groups, dim=1)
            return (query_states.transpose(1, 2) @ keys.transpose(-2, -1)) * (
                self.scaling
            )

        logits_absmax = 0.0
        if self._mode is Mode.CALIB:
            # Collect the score range that QUANT hands to the operator.
            self._fq(_scores(), self.obs_logits)
        elif self._mode is Mode.QUANT:
            if torch.compiler.is_compiling():
                if self._sdpa_export_logits_absmax is None:
                    raise RuntimeError(
                        "Gemma4 vision SDPA layout must be exported through "
                        "as_export_module(), which resolves logits_absmax "
                        "before tracing."
                    )
                logits_absmax = self._sdpa_export_logits_absmax
            else:
                logits_absmax = self._sdpa_logits_absmax()

        attn_out = torch.ops.circle_custom.sdpa(
            query_states,
            key_states,
            value_states,
            None,
            self.scaling,
            False,
            0,
            0,
            logits_absmax,
        )

        attn_out = self._fq_attention_output(attn_out, token_major=True)
        attn_output = attn_out.reshape(batch_size, seq_len, -1)
        return self.o_proj(attn_output), None

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        """Run Gemma4 vision attention with explicit PTQ observation points.

        Args:
            hidden_states: Input patch states shaped ``(B, S, hidden_size)``.
            position_embeddings: Tuple ``(cos, sin)`` produced by
                ``Gemma4VisionRotaryEmbedding``. Each table is expected to be
                shaped ``(B, S, head_dim)``.
            attention_mask: Must be None. Compact images contain no invalid patches.
            position_ids: Accepted for Hugging Face call compatibility. Gemma4
                vision RoPE is always 2-D, so this tensor is not inspected.

        Returns:
            Tuple ``(attn_output, attn_weights)`` following the Hugging Face
            vision attention contract.
        """
        if attention_mask is not None:
            raise ValueError(
                "Gemma4 vision attention is mask-free; compact processor padding at the vision model boundary."
            )
        if position_embeddings is None:
            raise RuntimeError(
                "Gemma4 vision attention requires ``position_embeddings=(cos, sin)``."
            )

        hidden = self._fq(hidden_states, self.obs_hidden)
        batch_size, seq_len, _ = hidden.shape
        query_shape = (batch_size, seq_len, self.num_heads, self.head_dim)
        kv_shape = (batch_size, seq_len, self.num_key_value_heads, self.head_dim)

        cos, sin = position_embeddings
        cos = self._fq(cos, self.obs_cos)
        sin = self._fq(sin, self.obs_sin)

        query_states = self.q_proj(hidden).view(query_shape)
        query_states = self.q_norm(query_states)
        query_states = self._apply_multidimensional_rope(
            query_states,
            cos,
            sin,
            self.obs_q_x1,
            self.obs_q_x2,
            self.obs_q_neg,
            self.obs_q_cat,
            self.obs_q_cos,
            self.obs_q_sin,
            self.obs_q_rot,
        )

        key_states = self.k_proj(hidden).view(kv_shape)
        key_states = self.k_norm(key_states)
        key_states = self._apply_multidimensional_rope(
            key_states,
            cos,
            sin,
            self.obs_k_x1,
            self.obs_k_x2,
            self.obs_k_neg,
            self.obs_k_cat,
            self.obs_k_cos,
            self.obs_k_sin,
            self.obs_k_rot,
        )

        value_states = self.v_proj(hidden).view(kv_shape)
        value_states = self.v_norm(value_states)

        if self.attn_options.layout == "sdpa":
            return self._forward_sdpa(
                query_states=query_states,
                key_states=key_states,
                value_states=value_states,
            )

        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        return self._attention_forward(
            query_states=query_states,
            key_states=key_states,
            value_states=value_states,
        )

    def observation_sources(self):
        """Declare local observations delivered by this wrapper during forward."""
        return self._runtime_observation_sources()

    def _all_observers(self) -> tuple[ObserverBase, ...]:
        """Return only active observers, retaining dormant module attributes."""
        common = (
            self.obs_hidden,
            self.obs_cos,
            self.obs_sin,
            self.obs_q_x1,
            self.obs_q_x2,
            self.obs_q_neg,
            self.obs_q_cat,
            self.obs_k_x1,
            self.obs_k_x2,
            self.obs_k_neg,
            self.obs_k_cat,
            self.obs_q_cos,
            self.obs_q_sin,
            self.obs_q_rot,
            self.obs_k_cos,
            self.obs_k_sin,
            self.obs_k_rot,
        )
        if self.attn_options.layout == "sdpa":
            # Scores and weights are internal to the SDPA operator: only the
            # logit range and the output grid are quantization state.
            return common + (self.obs_logits, self.obs_attn_out_h)
        unrolled: tuple[ObserverBase, ...] = (
            self.obs_logits_raw,
            self.obs_scale,
            self.obs_logits,
            self.obs_softmax,
            self.obs_attn_out,
            self.obs_attn_weights,
            self.obs_attn_out_h,
        )
        return common + unrolled
