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

import copy
from typing import cast, Iterable, Optional, TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionAttention


from tico.quantization.config.ptq import PTQConfig
from tico.quantization.wrapq.observers.mx import MXObserver
from tico.quantization.wrapq.utils.linear_folding import (
    _REUSED_WEIGHT_QPARAM_SCALE_MULTIPLIER_ATTR,
)
from tico.quantization.wrapq.utils.utils import join_name
from tico.quantization.wrapq.wrappers.ptq_wrapper import PTQWrapper
from tico.quantization.wrapq.wrappers.quant_module_base import QuantModuleBase
from tico.quantization.wrapq.wrappers.registry import try_register


@try_register(
    "transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLVisionAttention",
)
class QuantQwen3VLVisionAttention(QuantModuleBase):
    def __init__(
        self,
        attn_fp: nn.Module,
        *,
        qcfg: Optional[PTQConfig] = None,
        fp_name: Optional[str] = None,
    ):
        attn_fp = cast("Qwen3VLVisionAttention", attn_fp)
        super().__init__(qcfg, fp_name=fp_name)
        cfg = attn_fp.config
        self.config = cfg
        self.num_heads = attn_fp.num_heads
        self.head_dim = attn_fp.head_dim

        # ---- Wrap q k v o projections via PTQWrapper ---------------
        qkv_cfg = qcfg.child("qkv") if qcfg else None
        proj_cfg = qcfg.child("proj") if qcfg else None

        assert hasattr(attn_fp, "qkv") and isinstance(attn_fp.qkv, torch.nn.Module)
        assert hasattr(attn_fp, "proj") and isinstance(attn_fp.proj, torch.nn.Module)

        self.qkv = PTQWrapper(
            copy.deepcopy(attn_fp.qkv),
            qcfg=qkv_cfg,
            fp_name=join_name(fp_name, "qkv"),
        )
        self.proj = PTQWrapper(
            attn_fp.proj, qcfg=proj_cfg, fp_name=join_name(fp_name, "proj")
        )

        # Let's fold constant scale (1/√d) to k_proj
        scale_t = torch.tensor(float(getattr(attn_fp, "scaling", self.head_dim**-0.5)))
        with torch.no_grad():
            lin = cast(nn.Linear, self.qkv.wrapped.module)
            k_offset = lin.weight.shape[0] // 3
            k_size = lin.weight.shape[0] // 3
            lin.weight[k_offset : k_offset + k_size, :].mul_(scale_t)
            if lin.bias is not None:
                lin.bias[k_offset : k_offset + k_size].mul_(scale_t)

        # Record the fold so GPTQ -> PTQ weight-qparam reuse can rescale
        # pre-fold weight qparams into the folded domain (see
        # inject_gptq_qparams). Only the K rows absorbed the attention-score
        # scaling; Q and V rows keep factor 1.
        multiplier = torch.ones(lin.weight.shape[0])
        multiplier[k_offset : k_offset + k_size] = float(scale_t)
        setattr(lin, _REUSED_WEIGHT_QPARAM_SCALE_MULTIPLIER_ATTR, multiplier)

        mk = self._make_obs
        self.obs_hidden = mk("hidden")
        self.obs_cos = mk("cos")
        self.obs_sin = mk("sin")

        # rotate_half sub-steps (q)
        self.obs_q_x1 = mk("q_x1")
        self.obs_q_x2 = mk("q_x2")
        self.obs_q_neg = mk("q_neg")
        self.obs_q_cat = mk("q_cat")

        # rotate_half sub-steps (k)
        self.obs_k_x1 = mk("k_x1")
        self.obs_k_x2 = mk("k_x2")
        self.obs_k_neg = mk("k_neg")
        self.obs_k_cat = mk("k_cat")

        # RoPE combine
        self.obs_q_cos = mk("q_cos")
        self.obs_q_sin = mk("q_sin")
        self.obs_q_rot = mk("q_rot")
        self.obs_k_cos = mk("k_cos")
        self.obs_k_sin = mk("k_sin")
        self.obs_k_rot = mk("k_rot")

        # Masking & attention math
        self.obs_logits = mk("logits")
        self.obs_softmax = mk("softmax")
        self.obs_attn_out = mk("attn_out")

    def _rot(self, t, o_x1, o_x2, o_neg, o_cat):
        x1, x2 = torch.chunk(t, 2, dim=-1)
        x1 = self._fq(x1, o_x1)
        x2 = self._fq(x2, o_x2)
        x2n = self._fq(-x2, o_neg)
        return self._fq(torch.cat((x2n, x1), -1), o_cat)

    def _rank3_attention(self) -> bool:
        # Per-tensor grids and a trailing MX axis are independent of the
        # removed singleton head dimension. Keep the original rank for other
        # policies, including frozen checkpoints with rank-specific axes.
        return all(
            not obs.qscheme.is_per_channel()
            and (not isinstance(obs, MXObserver) or obs.axis == -1)
            for obs in (self.obs_logits, self.obs_softmax, self.obs_attn_out)
        )

    def _apply_rope(
        self, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
        q_rot = self._rot(
            q, self.obs_q_x1, self.obs_q_x2, self.obs_q_neg, self.obs_q_cat
        )
        q_cos = self._fq(q * cos, self.obs_q_cos)
        q_sin = self._fq(q_rot * sin, self.obs_q_sin)
        q_embed = self._fq(q_cos + q_sin, self.obs_q_rot)

        k_rot = self._rot(
            k, self.obs_k_x1, self.obs_k_x2, self.obs_k_neg, self.obs_k_cat
        )
        k_cos = self._fq(k * cos, self.obs_k_cos)
        k_sin = self._fq(k_rot * sin, self.obs_k_sin)
        k_embed = self._fq(k_cos + k_sin, self.obs_k_rot)

        return q_embed, k_embed

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_split_sizes: Optional[tuple[int, ...]] = None,
        **kwargs,
    ):
        hidden_states = self._fq(hidden_states, self.obs_hidden)

        seq_length = hidden_states.shape[0]
        query_states, key_states, value_states = (
            self.qkv(hidden_states)
            .reshape(seq_length, 3, self.num_heads, -1)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        cos, sin = position_embeddings  # type: ignore[misc]
        cos = self._fq(cos, self.obs_cos)
        sin = self._fq(sin, self.obs_sin)
        query_states, key_states = self._apply_rope(query_states, key_states, cos, sin)
        query_states = query_states.transpose(0, 1).unsqueeze(0)
        key_states = key_states.transpose(0, 1).unsqueeze(0)
        value_states = value_states.transpose(0, 1).unsqueeze(0)

        # Split into chunks (one per image/video-frame in the batch).
        # For a single image there is 1 chunk; for video there may be
        # multiple chunks (one per frame group).
        #
        # Fixed-grid export passes Python integer sizes so torch.export does not
        # turn `Tensor.tolist()` results into unbacked symbolic integers. Eager
        # execution keeps the original dynamic cu_seqlens behavior.
        if attention_split_sizes is None:
            lengths = cu_seqlens[1:] - cu_seqlens[:-1]
            split_sizes: list[int] = lengths.tolist()
        else:
            split_sizes = list(attention_split_sizes)

        q_splits, k_splits, v_splits = [
            torch.split(tensor, split_sizes, dim=2)
            for tensor in (query_states, key_states, value_states)
        ]
        num_chunks = len(q_splits)
        rep = query_states.size(-3) // key_states.size(-3)
        assert rep == 1  # currently no GQA is supported

        # Process each chunk independently, then concatenate.
        # This handles both single-image (1 chunk) and video (multiple
        # chunks) inputs.
        chunk_outputs = []
        rank3 = self._rank3_attention()
        for chunk_idx in range(num_chunks):
            q_c = q_splits[chunk_idx]
            k_c = k_splits[chunk_idx]
            v_c = v_splits[chunk_idx]

            head_outputs = []
            for n_head in range(self.num_heads):
                # Keep the batch dimension, but remove the selected head axis.
                # Rank-3 BMM avoids matmul's batch flatten/unflatten copies at
                # the MX softmax -> PV boundary.
                if rank3:
                    q_i = q_c[:, n_head, :, :]
                    k_i = k_c[:, n_head, :, :]
                    v_i = v_c[:, n_head, :, :]
                    scores = torch.bmm(q_i, k_i.transpose(-2, -1))
                else:
                    q_i = q_c[:, n_head : n_head + 1, :, :]
                    k_i = k_c[:, n_head : n_head + 1, :, :]
                    v_i = v_c[:, n_head : n_head + 1, :, :]
                    scores = q_i @ k_i.transpose(-2, -1)
                logits_i = self._fq(scores, self.obs_logits)
                # softmax
                attn_i = torch.softmax(logits_i, -1, dtype=torch.float32).to(q_i.dtype)
                attn_i = self._fq(attn_i, self.obs_softmax)
                product = torch.bmm(attn_i, v_i) if rank3 else attn_i @ v_i
                out_i = self._fq(product, self.obs_attn_out)
                if not rank3:
                    out_i = out_i.squeeze(1)
                head_outputs.append(out_i)

            # Each output is [1, chunk_len, head_dim]. Concatenation preserves
            # head order; the existing attn_out grid precedes the head merge.
            chunk_out = torch.cat(head_outputs, dim=0)
            # [chunk_len, num_heads, head_dim] -> [chunk_len, num_heads*head_dim]
            chunk_out = chunk_out.transpose(0, 1).contiguous()
            chunk_len = chunk_out.shape[0]
            chunk_out = chunk_out.reshape(chunk_len, -1).contiguous()
            chunk_outputs.append(chunk_out)

        # Concatenate all chunks back into the full sequence
        attn_output = torch.cat(chunk_outputs, dim=0)

        attn_output = self.proj(attn_output)
        return attn_output

    def observation_sources(self):
        """Declare local observations delivered by this wrapper during forward."""
        return self._runtime_observation_sources()

    def _all_observers(self) -> Iterable:
        yield from (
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
            self.obs_logits,
            self.obs_softmax,
            self.obs_attn_out,
        )
