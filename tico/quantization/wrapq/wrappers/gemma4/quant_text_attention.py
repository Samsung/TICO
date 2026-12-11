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

from collections.abc import MutableMapping
from hashlib import sha256
from typing import Any, cast, Iterable, Literal, Optional, Tuple, TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from tico.quantization.config.gemma4_attention import (
    AttentionLayout,
    get_gemma4_text_attention_options,
    with_prefill_layout,
)
from tico.quantization.config.ptq import ExportMode, PTQConfig
from tico.quantization.wrapq.dtypes import INT16, UINT8
from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.observers.affine_base import AffineObserverBase
from tico.quantization.wrapq.observers.base import ObserverBase
from tico.quantization.wrapq.observers.identity import IdentityObserver
from tico.quantization.wrapq.observers.matmul_context import (
    AttentionKeyContext,
    AttentionValueContext,
)
from tico.quantization.wrapq.utils.utils import get_model_arg, join_name
from tico.quantization.wrapq.wrappers.gemma4.export_adapters import (
    Gemma4TextAttentionDecodeExportAdapter,
    Gemma4TextAttentionPrefillExportAdapter,
)
from tico.quantization.wrapq.wrappers.gemma4.utils import sdpa_logits_absmax
from tico.quantization.wrapq.wrappers.ptq_wrapper import PTQWrapper
from tico.quantization.wrapq.wrappers.quant_module_base import QuantModuleBase
from tico.quantization.wrapq.wrappers.registry import try_register

if TYPE_CHECKING:
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextAttention


LayerKV = Tuple[torch.Tensor, torch.Tensor]
CacheOutputMode = Literal["delta", "present", "full"]


@try_register("transformers.models.gemma4.modeling_gemma4.Gemma4TextAttention")
class QuantGemma4TextAttention(QuantModuleBase):
    """PTQ wrapper for dense Gemma4 E2B/E4B text attention.

    The wrapper keeps projection, RoPE, cache, mask, and shared-KV semantics
    common across two attention layouts:

    - ``batched`` uses a Hugging Face-like batched GQA implementation and is
      intended for reference evaluation.
    - ``unrolled`` groups query rows sharing K/V in rank-3 matmuls and avoids
      head-axis broadcasting for static NPU export.
    - ``sdpa`` (opt-in) emits the fused ``SDPA`` custom operator from
      token-major Q/K/V. Only the calibrated logit range and the output grid
      are quantization state; the mask is the operator's static causal/window
      band plus an optional per-key keep vector.

    ``attn_options.prefill_layout="sdpa"`` selects ``sdpa`` for the static
    prefill export graph only: calibration, eager execution, and the decode
    export keep ``layout``, whose observers already cover the operator.

    The dense Gemma4 scope supports regular K/V-owning layers, global layers where
    ``attention_k_eq_v=True``, and shared-KV consumer layers. Dynamic runtime
    orchestration such as cache writes, shared-KV bookkeeping, mask generation,
    and sampling remains outside this module.

    RoPE domain inheritance
    -----------------------
    With ``rope="pre_negated_sin"`` the half split, reorder, and concatenation
    that precede the sine multiplication preserve the normalized Q/K values.
    When the producing ``q_norm``/``k_norm`` output grid and the local
    ``q_x1/q_x2/q_cat`` (``k_x1/k_x2/k_cat``) sites are all per-tensor affine
    and none of those sites carries an explicit override, the branch inherits
    the frozen norm output domain: calibration collects nothing at the local
    sites and QUANT re-declares the frozen norm grid without deriving or
    modifying any qparams. Q and K are decided independently and never share a
    grid with each other or with another layer; shared-KV consumers only own
    the Q branch. The ``hf`` convention, per-channel, MX, identity, and
    explicitly overridden sites keep their independent observers. The decision
    is fixed at construction and recorded in checkpoints; a checkpoint produced
    under the other policy is rejected instead of being reinterpreted.
    """

    causal_mask_template: torch.Tensor

    _ROPE_DOMAIN_VERSION = 1
    _ROPE_DOMAIN_SITES: dict[str, tuple[str, ...]] = {
        "q": ("q_x1", "q_x2", "q_cat"),
        "k": ("k_x1", "k_x2", "k_cat"),
    }
    _ROPE_POLICY_CHECKPOINT = (
        "Gemma4 checkpoint RoPE domain policy differs from this wrapper: "
        "independent q/k half/concat grids and norm-inherited domains cannot be "
        "converted into each other; reprepare and recalibrate with the current "
        "configuration (explicit q_x1/q_x2/q_cat or k_x1/k_x2/k_cat overrides "
        "keep independent grids)."
    )

    def __init__(
        self,
        fp_attn: nn.Module,
        *,
        qcfg: Optional[PTQConfig] = None,
        fp_name: Optional[str] = None,
    ):
        fp_attn = cast("Gemma4TextAttention", fp_attn)
        super().__init__(qcfg, fp_name=fp_name)
        obsolete = {"past_key", "past_value"}.intersection(self.qcfg.overrides)
        if obsolete:
            raise ValueError(
                "Gemma4 past_key/past_value observer overrides were removed; "
                "configure new_k/new_v for storage and present_key/present_value "
                "for attention computation, then reprepare and recalibrate."
            )
        self._cache_checkpoint_version = 2
        self.attn_options = get_gemma4_text_attention_options(self.qcfg)
        self._sdpa_export_logits_absmax: Optional[float] = None

        self.module = fp_attn
        self.config = fp_attn.config
        self.layer_idx = fp_attn.layer_idx
        self.layer_type = fp_attn.layer_type
        self.is_sliding = bool(getattr(fp_attn, "is_sliding", False))
        self.sliding_window = (
            int(cast(int, fp_attn.sliding_window)) if self.is_sliding else None
        )
        self.is_kv_shared_layer = bool(getattr(fp_attn, "is_kv_shared_layer", False))
        self.store_full_length_kv = bool(
            getattr(fp_attn, "store_full_length_kv", False)
        )
        self.use_alternative_attention = bool(
            getattr(fp_attn, "use_alternative_attention", False)
        )
        self.head_dim = int(fp_attn.head_dim)
        self.num_key_value_groups = int(fp_attn.num_key_value_groups)
        self.scaling = float(getattr(fp_attn, "scaling", 1.0))
        self.attention_dropout = float(
            getattr(fp_attn, "attention_dropout", 0.0) or 0.0
        )
        self.max_seq = self._resolve_max_seq()

        self.q_proj = PTQWrapper(
            fp_attn.q_proj,
            qcfg=qcfg.child("q_proj") if qcfg else None,
            fp_name=join_name(fp_name, "q_proj"),
        )
        self.q_norm = PTQWrapper(
            fp_attn.q_norm,
            qcfg=qcfg.child("q_norm") if qcfg else None,
            fp_name=join_name(fp_name, "q_norm"),
        )
        if not self.is_kv_shared_layer:
            self.k_proj = PTQWrapper(
                fp_attn.k_proj,
                qcfg=qcfg.child("k_proj") if qcfg else None,
                fp_name=join_name(fp_name, "k_proj"),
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
            self.v_proj: Optional[PTQWrapper] = None
            if fp_attn.v_proj is not None:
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

        mk = self._make_obs
        self.obs_hidden = mk("hidden")

        self.obs_cos = mk("cos")
        self.obs_sin = mk("sin")

        self.obs_q_x1 = mk("q_x1")
        self.obs_q_x2 = mk("q_x2")
        self.obs_q_neg = mk("q_neg")
        self.obs_q_cat = mk("q_cat")

        self.obs_k_x1 = mk("k_x1")
        self.obs_k_x2 = mk("k_x2")
        self.obs_k_neg = mk("k_neg")
        self.obs_k_cat = mk("k_cat")

        self.obs_q_cos = mk("q_cos")
        self.obs_q_sin = mk("q_sin")
        self.obs_q_rot = mk("q_rot")
        self.obs_k_cos = mk("k_cos")
        self.obs_k_sin = mk("k_sin")
        self.obs_k_rot = mk("k_rot")

        self.obs_new_k = mk("new_k")
        self.obs_new_v = mk("new_v")
        object.__setattr__(self, "_cache_source", None)
        self.obs_present_key = mk("present_key")
        self.obs_present_value = mk("present_value")
        self.obs_attn_mask = mk("attn_mask")
        self.obs_logits_raw = mk("logits_raw")
        self.obs_scale = mk("scale")
        self.obs_logits = mk("logits")
        self.obs_mask_add = mk("mask_add")
        self.obs_softmax = mk("softmax")
        self.obs_attn_out = mk("attn_out")
        self.obs_attn_weights = mk("attn_weights")
        self.obs_attn_out_h = mk("attn_out_h")

        mask = torch.full(
            (1, 1, self.max_seq, self.max_seq),
            float(self.qcfg.attention_mask_fill_value),
        )
        mask.triu_(1)
        self.register_buffer("causal_mask_template", mask, persistent=False)
        # Decided once from construction-time policy so that _rot(), the
        # active-observer inventory, and the checkpoint record never disagree.
        self._rope_domains = self._resolve_rope_domains()

    _DEFAULT_STATIC_MAX_SEQ = 2048

    @staticmethod
    def _per_tensor_affine(observer: Any) -> bool:
        return (
            isinstance(observer, AffineObserverBase)
            and observer.channel_axis is None
            and not observer.qscheme.is_per_channel()
        )

    def _rope_norm_wrapper(self, branch: str) -> Optional[QuantModuleBase]:
        """Return the norm wrapper that produces this RoPE branch, if owned."""
        if branch == "q":
            return self.q_norm.wrapped
        if branch == "k" and not self.is_kv_shared_layer:
            return self.k_norm.wrapped
        return None

    def _rope_branch_inherits(self, branch: str) -> bool:
        if self.attn_options.rope != "pre_negated_sin":
            return False
        norm = self._rope_norm_wrapper(branch)
        if norm is None or not self._per_tensor_affine(
            getattr(norm, "obs_act_out", None)
        ):
            return False
        sites = self._ROPE_DOMAIN_SITES[branch]
        if any(name in self.qcfg.overrides for name in sites):
            # An explicit site policy is the user's decision; keep it intact.
            return False
        return all(
            self._per_tensor_affine(getattr(self, "obs_" + name)) for name in sites
        )

    def _resolve_rope_domains(self) -> dict[str, bool]:
        """Decide per branch whether split/reorder/concat inherit the norm grid."""
        return {branch: self._rope_branch_inherits(branch) for branch in ("q", "k")}

    def _rope_domain_state(self) -> dict[str, Any]:
        return {
            "version": self._ROPE_DOMAIN_VERSION,
            "inherited": dict(self._rope_domains),
        }

    def _rope_canonical_observers(self) -> dict[str, ObserverBase]:
        """Return borrowed norm output observers for inheriting branches."""
        canonical: dict[str, ObserverBase] = {}
        for branch, inherits in self._rope_domains.items():
            if inherits:
                norm = self._rope_norm_wrapper(branch)
                assert norm is not None
                canonical[branch] = cast(ObserverBase, norm.obs_act_out)
        return canonical

    def _rope_inherited_observer(self, branch: str) -> Optional[ObserverBase]:
        # Dispatch on the branch key, not on observer identity: export tracing
        # hands out fresh module attribute proxies on every access.
        return self._rope_canonical_observers().get(branch)

    def _resolve_max_seq(self) -> int:
        """Resolve the export-mask capacity from configuration and model limits.

        Resolution precedence is ``model_args["text"]["max_seq"]``,
        ``model_args["max_seq"]``, and finally
        ``min(max_position_embeddings, 2048)``. The cap avoids allocating a full
        model-context square mask for a smaller static export profile. Eager
        execution is independent of this capacity and the calibration length.
        """
        configured = get_model_arg(self.qcfg, "text", "max_seq", default=None)
        if configured is None:
            configured = get_model_arg(self.qcfg, "max_seq", default=None)

        model_capacity = int(getattr(self.config, "max_position_embeddings"))
        max_seq = (
            min(model_capacity, self._DEFAULT_STATIC_MAX_SEQ)
            if configured is None
            else int(configured)
        )
        if max_seq <= 0:
            raise ValueError(
                f"Gemma4 attention max_seq must be positive, got {max_seq}."
            )
        if max_seq > model_capacity:
            raise ValueError(
                "Gemma4 attention max_seq exceeds max_position_embeddings: "
                f"max_seq={max_seq}, model_capacity={model_capacity}."
            )
        return max_seq

    @staticmethod
    def _expand_rope_table(table: torch.Tensor) -> torch.Tensor:
        """Return a RoPE table shaped as ``(B, S, 1, H)`` for Gemma4 text."""
        if table.dim() == 2:
            table = table.unsqueeze(0)
        if table.dim() == 3:
            table = table.unsqueeze(2)
        if table.dim() != 4:
            raise RuntimeError(
                "RoPE table must have rank 2, 3, or 4 for Gemma4 text attention, "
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
        *,
        branch: str,
    ) -> torch.Tensor:
        """Rotate halves using the convention of the supplied sine table."""
        x1, x2 = torch.chunk(tensor, 2, dim=-1)
        canonical = self._rope_inherited_observer(branch)
        if canonical is not None:
            # Value-preserving split/reorder/concat inherit the frozen norm
            # output grid. Never call _fq here: CALIB must not recollect the
            # norm statistics and QUANT must not derive or modify any grid.
            if self._mode is Mode.QUANT:
                x1, x2 = canonical.fake_quant(x1), canonical.fake_quant(x2)
                return canonical.fake_quant(torch.cat((x2, x1), dim=-1))
            return torch.cat((x2, x1), dim=-1)
        x1 = self._fq(x1, obs_x1)
        x2 = self._fq(x2, obs_x2)
        if self.attn_options.rope == "hf":
            x2 = self._fq(-x2, obs_neg)
        return self._fq(torch.cat((x2, x1), dim=-1), obs_cat)

    def _apply_rope(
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
        *,
        branch: str,
    ) -> torch.Tensor:
        """Apply rotary position embedding before head transposition."""
        cos = self._expand_rope_table(cos)
        sin = self._expand_rope_table(sin)
        half = self._rot(tensor, obs_x1, obs_x2, obs_neg, obs_cat, branch=branch)
        cos_part = self._fq(tensor * cos, obs_cos)
        sin_part = self._fq(half * sin, obs_sin)
        return self._fq(cos_part + sin_part, obs_rot)

    @staticmethod
    def _normalize_attention_mask_shape(
        mask: torch.Tensor,
        *,
        q_len: int,
        k_len: int,
    ) -> torch.Tensor:
        """Normalize a mask so it broadcasts to ``(B, heads, Q, K)``.

        Supported input shapes are ``(B, K)``, ``(B, Q, K)``, and
        ``(B, 1, Q, K)``. Longer preallocated masks are sliced to the active
        query and key ranges.
        """
        if mask.dim() not in (2, 3, 4):
            raise RuntimeError(
                "Unsupported attention_mask rank for Gemma4 text attention: "
                f"rank={mask.dim()}, shape={tuple(mask.shape)}."
            )

        if mask.size(-1) != k_len:
            if mask.size(-1) > k_len:
                mask = mask[..., :k_len]
            else:
                raise RuntimeError(
                    "attention_mask key length is shorter than key states: "
                    f"mask_k={mask.size(-1)}, k_len={k_len}, "
                    f"shape={tuple(mask.shape)}."
                )

        if mask.dim() == 2:
            return mask[:, None, None, :]

        if mask.size(-2) not in (1, q_len):
            if mask.size(-2) > q_len:
                mask = mask[..., -q_len:, :]
            else:
                raise RuntimeError(
                    "attention_mask query length is incompatible with query states: "
                    f"mask_q={mask.size(-2)}, q_len={q_len}, "
                    f"shape={tuple(mask.shape)}."
                )

        if mask.dim() == 3:
            return mask[:, None, :, :]

        if mask.size(1) != 1:
            raise RuntimeError(
                "Per-head attention masks are not supported by the Gemma4 text "
                "attention wrapper. Expected mask shape (B, 1, Q, K), "
                f"got shape={tuple(mask.shape)}."
            )
        return mask

    def _build_attention_mask(
        self,
        *,
        attention_mask: Optional[torch.Tensor],
        q_len: int,
        k_len: int,
        device: torch.device,
        static_export: bool = False,
    ) -> torch.Tensor:
        """Build an additive attention mask for the active query and key range."""
        fill_val = float(self.qcfg.attention_mask_fill_value)
        assert isinstance(self.causal_mask_template, torch.Tensor)
        use_static_template = static_export or torch.compiler.is_compiling()
        capacity = (
            self.causal_mask_template.size(-1)
            if use_static_template
            else int(self.config.max_position_embeddings)
        )
        if k_len > capacity:
            raise RuntimeError(
                "Key length exceeds causal mask capacity: "
                f"k_len={k_len}, capacity={capacity}."
            )

        q_start = max(k_len - q_len, 0)
        q_end = q_start + q_len
        if q_end > capacity:
            raise RuntimeError(
                "Query range exceeds causal mask capacity: "
                f"q_start={q_start}, q_end={q_end}, "
                f"capacity={capacity}."
            )

        # Model-level masks already contain causality, padding, and the exact
        # cache offset for full or sliding attention. Avoid constructing a
        # second mask when the caller supplies that complete additive mask.
        if attention_mask is not None and torch.is_floating_point(attention_mask):
            attention_mask = self._normalize_attention_mask_shape(
                attention_mask.to(device),
                q_len=q_len,
                k_len=k_len,
            )
            return self._fq(attention_mask, self.obs_attn_mask)

        if use_static_template:
            causal_mask = self.causal_mask_template[..., q_start:q_end, :k_len].to(
                device
            )
        else:
            query = torch.arange(q_start, q_end, device=device).view(-1, 1)
            key = torch.arange(k_len, device=device).view(1, -1)
            keep = key <= query
            if self.is_sliding:
                keep = keep & (key > query - int(cast(int, self.sliding_window)))
            causal_mask = (
                torch.zeros(
                    (q_len, k_len), dtype=self.causal_mask_template.dtype, device=device
                )
                .masked_fill(~keep, fill_val)
                .unsqueeze(0)
                .unsqueeze(0)
            )

        if attention_mask is None:
            return self._fq(causal_mask, self.obs_attn_mask)

        attention_mask = attention_mask.to(device)
        if attention_mask.dtype in (
            torch.bool,
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        ):
            keep_mask = self._normalize_attention_mask_shape(
                attention_mask.bool(),
                q_len=q_len,
                k_len=k_len,
            )
            additive = torch.zeros(
                keep_mask.shape,
                dtype=torch.float32,
                device=device,
            )
            additive = additive.masked_fill(~keep_mask, fill_val)
            mask = torch.clamp(causal_mask + additive, min=fill_val)
            return self._fq(mask, self.obs_attn_mask)

        raise RuntimeError(
            "Unsupported attention_mask dtype for Gemma4 text attention: "
            f"dtype={attention_mask.dtype}, shape={tuple(attention_mask.shape)}."
        )

    def _resolve_shared_key_value(
        self,
        shared_key_value: Optional[LayerKV],
        shared_kv_states: Optional[MutableMapping[str, LayerKV]],
    ) -> LayerKV:
        """Return full shared K/V tensors for a shared-KV consumer layer."""
        if shared_key_value is not None:
            return shared_key_value
        if (
            shared_kv_states is not None
            and self.layer_type is not None
            and self.layer_type in shared_kv_states
        ):
            return shared_kv_states[self.layer_type]
        raise RuntimeError(
            "Gemma4 shared-KV attention requires shared_key_value or "
            f"shared_kv_states[{self.layer_type!r}]."
        )

    def _project_current_key_value(
        self,
        hidden_states: torch.Tensor,
        hidden_shape: tuple[int, ...],
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> LayerKV:
        """Project, normalize, and rotate the current non-shared K/V tensors."""
        key_states_raw = self.k_proj(hidden_states).view(hidden_shape)
        if self.v_proj is None:
            value_states = key_states_raw
        else:
            value_states = self.v_proj(hidden_states).view(hidden_shape)

        key_states = self.k_norm(key_states_raw)
        key_states = self._apply_rope(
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
            branch="k",
        )
        key_states = key_states.transpose(1, 2)

        value_states = self.v_norm(value_states)
        value_states = value_states.transpose(1, 2)

        # Branch to storage and attention only after returning these raw tensors.
        # Computing C from the S-quantized delta would introduce double rounding.
        return key_states, value_states

    def bind_cache_source(self, source: "QuantGemma4TextAttention") -> None:
        """Bind a shared consumer to its storage producer without owning it.

        Bind before calibration. Rebinding an already calibrated consumer is
        allowed only when it retains the same source. This reference is outside
        the module tree, so consumer lifecycle/device traversal never visits the
        producer's weights or observers.
        """
        source._validate_cache_observers()
        if getattr(self, "_external_float_cache", False):
            raise ValueError(
                "Gemma4 external float cache and quantized producer binding are mutually exclusive."
            )
        if not self.is_kv_shared_layer or source.is_kv_shared_layer:
            raise ValueError(
                "Gemma4 cache source must bind a shared consumer to a KV producer."
            )
        if self.layer_type != source.layer_type:
            raise ValueError("Gemma4 cache source and consumer layer types must match.")
        current = getattr(self, "_cache_source", None)
        if current is source:
            return
        if self._mode is not Mode.NO_QUANT:
            raise RuntimeError(
                "Bind the Gemma4 cache producer before prepare/calibration; reprepare and recalibrate this consumer."
            )
        object.__setattr__(self, "_cache_source", source)

    def bind_external_float_cache(self) -> None:
        """Declare FP target KV input for the assistant's external cache.

        This is an explicit float storage contract, not an inferred producer.
        Quantized target-cache tensors need a real producer binding instead.
        """
        if (
            not self.is_kv_shared_layer
            or getattr(self, "_cache_source", None) is not None
        ):
            raise ValueError(
                "Gemma4 external float cache requires an unbound shared-KV consumer."
            )
        if getattr(self, "_external_float_cache", False):
            return
        if self._mode is not Mode.NO_QUANT:
            raise RuntimeError(
                "Declare the Gemma4 external float cache before calibration."
            )
        self._external_float_cache = True
        self.obs_cache_storage_key = IdentityObserver(name="cache_storage_key")
        self.obs_cache_storage_value = IdentityObserver(name="cache_storage_value")

    _OBSOLETE_CACHE_CHECKPOINT = (
        "Gemma4 checkpoint uses an incompatible cache quantization contract; "
        "reprepare and recalibrate the original float model with new_k/new_v "
        "storage and present_key/present_value compute policies. Three-domain "
        "past-KV checkpoints cannot be reused (calibration.decode_steps=0 is supported)."
    )

    def __setstate__(self, state):
        # Full-module recipe checkpoints bypass state-dict loading.
        if state.get("_cache_checkpoint_version") != 2 or any(
            name in state.get("_modules", {})
            for name in ("obs_past_key", "obs_past_value")
        ):
            raise RuntimeError(self._OBSOLETE_CACHE_CHECKPOINT)
        super().__setstate__(state)
        if "_rope_domains" not in state:
            # A wrapper pickled before RoPE domain inheritance calibrated
            # independent half/concat grids. Only a configuration that still
            # resolves to independent grids preserves its original semantics.
            resolved = self._resolve_rope_domains()
            if any(resolved.values()):
                raise RuntimeError(self._ROPE_POLICY_CHECKPOINT)
            self._rope_domains = resolved

    def _validate_cache_observers(self) -> None:
        """Reject old pickled wrappers instead of inventing missing statistics."""
        if getattr(self, "_cache_checkpoint_version", None) != 2 or any(
            name in self._modules for name in ("obs_past_key", "obs_past_value")
        ):
            raise RuntimeError(self._OBSOLETE_CACHE_CHECKPOINT)
        if not isinstance(getattr(self, "_rope_domains", None), dict):
            raise RuntimeError(self._ROPE_POLICY_CHECKPOINT)

    def cache_storage_observers(self) -> tuple[ObserverBase, ObserverBase]:
        """Return the actual producer-owned storage boundaries."""
        self._validate_cache_observers()
        source = getattr(self, "_cache_source", None)
        if self.is_kv_shared_layer:
            if getattr(self, "_external_float_cache", False):
                return self.obs_cache_storage_key, self.obs_cache_storage_value
            if source is None:
                raise RuntimeError(
                    "Gemma4 shared-KV quantization/export requires an explicit cache producer; call bind_cache_source(producer) before calibration."
                )
            return source.obs_new_k, source.obs_new_v
        return self.obs_new_k, self.obs_new_v

    @staticmethod
    def _validate_cache_policy(observer: ObserverBase) -> None:
        """Keep Gemma's supported cache policy subset separate from readiness."""
        if isinstance(observer, IdentityObserver):
            return
        if (
            not isinstance(observer, AffineObserverBase)
            or observer.channel_axis is not None
            or observer.qscheme.is_per_channel()
        ):
            raise ValueError(
                "Gemma4 cache storage/compute currently supports per-tensor affine policies only; MX and per-channel cache conversion are unsupported."
            )
        if not observer.fake_quant_enabled:
            raise ValueError(
                "Gemma4 affine cache boundaries require fake quantization to preserve storage/compute qparams; use an explicit IdentityObserver float policy instead of disabling fake quantization."
            )
        if observer.dtype not in (INT16, UINT8):
            raise ValueError(
                "Gemma4 affine cache conversion currently supports UINT8 and INT16 storage/compute grids only."
            )

    def _validate_cache_conversion(self) -> None:
        storage = self.cache_storage_observers()
        for group in (
            (storage[0], self.obs_present_key),
            (storage[1], self.obs_present_value),
        ):
            for observer in group:
                self._validate_cache_policy(observer)
            identities = [isinstance(observer, IdentityObserver) for observer in group]
            float_input_conversion = identities[0] and not identities[1]
            if any(identities) and not all(identities) and not float_input_conversion:
                raise ValueError(
                    "Gemma4 cache conversion supports per-tensor affine grids, all-identity paths, or explicit float storage converted to an affine compute grid; other identity/affine combinations are unsupported."
                )

    def validate_export_cache(self, mode: str) -> None:
        """Request frozen grids while retaining Gemma's storage/source semantics."""
        self._validate_cache_observers()
        if self._mode is not Mode.QUANT:
            return
        self._validate_loaded_state()
        if not self.is_kv_shared_layer:
            self.require_capability("cache")
        for observer in self.cache_storage_observers():
            observer.require_frozen()
        self._validate_cache_conversion()
        if self.attn_options.export_layout(mode) == "sdpa":
            # Tracing cannot read observer buffers as Python scalars, so the
            # attribute value is resolved here, before the export trace starts.
            self._sdpa_export_logits_absmax = self._sdpa_logits_absmax()

    def observation_sources(self):
        """Declare local observations delivered by this wrapper during forward.

        The attention compute operands additionally supply the `attention_matmul`
        counterpart required by matmul-aware activation observers. Storage
        (`new_*`) and shared-source tensors never advertise that context.
        """
        attention_matmul = frozenset({"attention_matmul"})
        return self._runtime_observation_sources(
            contexts={
                self.obs_present_key: attention_matmul,
                self.obs_present_value: attention_matmul,
            }
        )

    def _prepare_calibration(self) -> None:
        self._validate_cache_observers()

    def local_observer_groups(self) -> dict[str, tuple[ObserverBase, ...]]:
        observers = tuple(self._all_observers())
        if self.is_kv_shared_layer:
            return {"required": observers}
        storage = (self.obs_new_k, self.obs_new_v)
        return {
            "required": tuple(obs for obs in observers if obs not in storage),
            "cache": storage,
        }

    def _freeze_dependencies(self) -> tuple[ObserverBase, ...]:
        borrowed: tuple[ObserverBase, ...] = ()
        if self.is_kv_shared_layer:
            borrowed = self.cache_storage_observers()
        return borrowed + tuple(self._rope_canonical_observers().values())

    def _validate_freeze(self, plan, available: set[str]) -> None:
        self._validate_cache_observers()
        if self.is_kv_shared_layer or "cache" in available:
            self._validate_cache_conversion()
        for branch, canonical in self._rope_canonical_observers().items():
            state = plan.get(canonical)
            if state is None:
                state = canonical.require_frozen()
            if state.kind != "affine" or not state.fake_quant_enabled:
                raise ValueError(
                    f"Gemma4 {branch}_norm output must keep an affine fake-quantized "
                    "grid while its RoPE split/concat inherits that domain; configure "
                    f"{'/'.join(self._ROPE_DOMAIN_SITES[branch])} explicitly to keep "
                    "independent grids instead of bypassing the norm output."
                )

    @staticmethod
    def _source_fingerprint(observer: ObserverBase) -> tuple:
        """Record a borrowed boundary's identity without copying its ownership."""
        state = observer.frozen_state
        policy = observer.policy_signature()
        if state is None:
            return policy, None
        digest = sha256()
        for tensor in (state.scale, state.zero_point):
            if tensor is not None:
                value = tensor.detach().cpu().contiguous()
                digest.update(str(value.dtype).encode())
                digest.update(str(tuple(value.shape)).encode())
                digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
        return policy, digest.hexdigest()

    def get_extra_state(self) -> dict[str, Any]:
        """Persist source binding; common observers own every frozen grid."""
        self._validate_cache_observers()
        state = super().get_extra_state()
        source = getattr(self, "_cache_source", None)
        has_source = source is not None or getattr(self, "_external_float_cache", False)
        state["gemma_cache"] = {
            "version": 3,
            "external_float_cache": bool(getattr(self, "_external_float_cache", False)),
            "source_layer_idx": None if source is None else source.layer_idx,
            "source_layer_type": None if source is None else source.layer_type,
            "source_fingerprints": (
                tuple(
                    self._source_fingerprint(observer)
                    for observer in self.cache_storage_observers()
                )
                if has_source
                else ()
            ),
        }
        state["gemma_rope"] = self._rope_domain_state()
        return state

    def set_extra_state(self, state: dict[str, Any]) -> None:
        binding = state.get("gemma_cache", {})
        if binding.get("version") != 3:
            raise RuntimeError(
                "Gemma4 legacy cache-only state cannot restore exact non-cache frozen grids; reprepare and recalibrate."
            )
        rope = state.get("gemma_rope")
        if rope is None:
            # Saved before RoPE domain inheritance existed: independent grids.
            if any(self._rope_domains.values()):
                raise RuntimeError(self._ROPE_POLICY_CHECKPOINT)
        elif rope != self._rope_domain_state():
            raise RuntimeError(self._ROPE_POLICY_CHECKPOINT)
        if bool(binding.get("external_float_cache", False)) != bool(
            getattr(self, "_external_float_cache", False)
        ):
            raise RuntimeError(
                "Gemma4 checkpoint external float cache contract differs; declare the original cache boundary before loading state_dict."
            )
        source = getattr(self, "_cache_source", None)
        if binding.get("source_layer_idx") != (
            None if source is None else source.layer_idx
        ) or binding.get("source_layer_type") != (
            None if source is None else source.layer_type
        ):
            raise RuntimeError(
                "Gemma4 checkpoint cache producer binding differs; bind the original producer before loading state_dict."
            )
        has_source = source is not None or getattr(self, "_external_float_cache", False)
        fingerprints = binding.get("source_fingerprints", ())
        if len(fingerprints) != (2 if has_source else 0):
            raise RuntimeError(
                "Gemma4 checkpoint cache source contract differs; reprepare and recalibrate."
            )
        self._loaded_source_fingerprints = tuple(fingerprints)
        super().set_extra_state(state)

    def _validate_loaded_state(self) -> None:
        expected = getattr(self, "_loaded_source_fingerprints", None)
        if expected:
            actual = tuple(
                self._source_fingerprint(observer)
                for observer in self.cache_storage_observers()
            )
            if actual != expected:
                raise RuntimeError(
                    "Gemma4 checkpoint producer storage qparams differ; load the original frozen producer before loading the consumer state_dict."
                )
            del self._loaded_source_fingerprints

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
        if prefix + "_extra_state" not in state_dict or any(
            name.startswith((prefix + "obs_past_key.", prefix + "obs_past_value."))
            for name in state_dict
        ):
            error_msgs.append(self._OBSOLETE_CACHE_CHECKPOINT)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def _validate_cache_tensor_pair(self, key_value: LayerKV) -> None:
        """Validate cache layout before treating any slots as actual past."""
        key, value = key_value
        if (
            key.dim() != 4
            or value.dim() != 4
            or key.shape != value.shape
            or key.size(-1) != self.head_dim
        ):
            raise ValueError(
                "Gemma4 cache key/value must have matching rank-4 (B, KV heads, tokens, head_dim) shapes."
            )

    def _read_cache_key_value(self, key_value: LayerKV) -> LayerKV:
        """Declare the source storage grid without collecting or writing it.

        The caller converts these S values directly to its own C grid. During
        calibration the supplied values pass through for compute observation.
        """
        self._validate_cache_tensor_pair(key_value)
        if self._mode is Mode.QUANT:
            if not torch.compiler.is_compiling():
                self.validate_export_cache("decode")
            storage_k, storage_v = self.cache_storage_observers()
            key_value = (
                storage_k.fake_quant(key_value[0]),
                storage_v.fake_quant(key_value[1]),
            )
        return key_value

    def _cache_to_compute(self, key_value: LayerKV) -> LayerKV:
        """Convert the declared storage domain directly into attention's grid."""
        return self._fq_context_gated(
            key_value[0], self.obs_present_key, "attention_matmul"
        ), self._fq_context_gated(
            key_value[1], self.obs_present_value, "attention_matmul"
        )

    def _cache_object_past(self, cache: Any, q_len: int) -> Optional[LayerKV]:
        """Read active slots before update using supported HF Cache layer APIs.

        Static padding is excluded, and sliding layers expose only the existing
        tokens retained for this query span. No read result is written back.
        """
        from transformers.cache_utils import (
            Cache,
            DynamicLayer,
            DynamicSlidingWindowLayer,
            StaticLayer,
            StaticSlidingWindowLayer,
        )

        if not isinstance(cache, Cache) or getattr(cache, "offloading", False):
            raise RuntimeError(
                "Gemma4 cache input supports tuples and non-offloaded HF DynamicCache/StaticCache only."
            )
        if self.layer_idx >= len(cache.layers):
            return None
        layer = cache.layers[self.layer_idx]
        if not isinstance(
            layer,
            (
                DynamicLayer,
                DynamicSlidingWindowLayer,
                StaticLayer,
                StaticSlidingWindowLayer,
            ),
        ):
            raise RuntimeError(
                f"Unsupported Gemma4 HF cache layer: {type(layer).__name__}."
            )
        seen = int(cache.get_seq_length(self.layer_idx))
        if seen == 0:
            return None
        if (
            isinstance(layer, StaticLayer)
            and not isinstance(layer, StaticSlidingWindowLayer)
            and seen + q_len > layer.max_cache_len
        ):
            raise ValueError(
                "Gemma4 StaticCache capacity exceeded; allocate a larger cache before decode."
            )
        keys, values = layer.keys, layer.values
        if keys is None or values is None:
            raise RuntimeError("Initialized Gemma4 HF cache lacks key/value storage.")
        active = min(seen, keys.size(-2))
        kv_length, _ = cache.get_mask_sizes(q_len, self.layer_idx)
        active = min(active, max(int(kv_length) - q_len, 0))
        if active == 0:
            return None
        if isinstance(
            layer, (DynamicSlidingWindowLayer, StaticSlidingWindowLayer)
        ) and seen >= keys.size(-2):
            return keys[..., -active:, :], values[..., -active:, :]
        return keys[..., :active, :], values[..., :active, :]

    def _build_present_key_value(
        self,
        *,
        new_key_value: LayerKV,
        current_key_value: LayerKV,
        past_key_value: Optional[Any],
        use_cache: bool = True,
    ) -> tuple[LayerKV, LayerKV, Optional[Any]]:
        """Combine independent raw-to-C and storage-to-C attention branches.

        ``new_key_value`` is the S delta; ``current_key_value`` is the raw
        projection. Only the former is appended to persistent storage.
        """
        new_k, new_v = new_key_value
        current_k, current_v = current_key_value
        cache_object_out = None
        if past_key_value is None:
            past = None
        elif isinstance(past_key_value, tuple):
            if len(past_key_value) != 2:
                raise ValueError(
                    "Gemma4 tuple cache must contain exactly key and value."
                )
            self._validate_cache_tensor_pair(past_key_value)
            if past_key_value[0].shape[:2] != new_k.shape[:2]:
                raise ValueError(
                    "Gemma4 cache batch/KV-head dimensions must match the new delta."
                )
            past = past_key_value if past_key_value[0].size(-2) > 0 else None
        else:
            past = self._cache_object_past(past_key_value, new_k.size(-2))

        if past is None:
            storage = new_key_value
            compute = (
                self._fq_context_gated(
                    current_k, self.obs_present_key, "attention_matmul"
                ),
                self._fq_context_gated(
                    current_v, self.obs_present_value, "attention_matmul"
                ),
            )
        else:
            past = self._read_cache_key_value(past)
            read_k, read_v = past
            # Both concat inputs must share the actual compute grid. These are
            # value conversions; the original new_* delta branch stays intact.
            if self._mode is Mode.QUANT:
                read_k, read_v = self._cache_to_compute((read_k, read_v))
                current_k = self._fq(current_k, self.obs_present_key)
                current_v = self._fq(current_v, self.obs_present_value)
            compute = (
                self._fq_context_gated(
                    torch.cat((read_k, current_k), dim=-2),
                    self.obs_present_key,
                    "attention_matmul",
                ),
                self._fq_context_gated(
                    torch.cat((read_v, current_v), dim=-2),
                    self.obs_present_value,
                    "attention_matmul",
                ),
            )
            storage = (
                torch.cat((past[0], new_k), dim=-2),
                torch.cat((past[1], new_v), dim=-2),
            )
        if (
            use_cache
            and past_key_value is not None
            and not isinstance(past_key_value, tuple)
        ):
            # HF storage receives only the producer's new_* delta. In particular,
            # never update it with compute-grid tensors or post-concat fake quant.
            past_key_value.update(new_k, new_v, self.layer_idx)
            cache_object_out = past_key_value
        return compute, storage, cache_object_out

    @staticmethod
    def _normalize_cache_output_mode(cache_output_mode: str) -> CacheOutputMode:
        """Normalize cache-output aliases used by static runtime adapters."""
        if cache_output_mode == "full":
            return "present"
        if cache_output_mode not in ("delta", "present"):
            raise ValueError(f"Unsupported cache_output_mode: {cache_output_mode!r}.")
        return cache_output_mode  # type: ignore[return-value]

    def _cache_output(
        self,
        *,
        mode: CacheOutputMode,
        new_key_value: Optional[LayerKV],
        present_key_value: Optional[LayerKV],
        cache_object_out: Optional[Any],
    ) -> Optional[Any]:
        """Return cache data according to the requested output policy."""
        if new_key_value is None:
            return None
        if mode == "delta":
            return new_key_value
        if cache_object_out is not None:
            return cache_object_out
        return present_key_value

    def _validate_attention_shapes(
        self,
        *,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[int, int, int, int]:
        """Validate GQA tensor relationships shared by both attention layouts."""
        if query_states.dim() != 4 or key_states.dim() != 4 or value_states.dim() != 4:
            raise RuntimeError(
                "Gemma4 attention expects rank-4 Q/K/V tensors, got "
                f"Q={tuple(query_states.shape)}, K={tuple(key_states.shape)}, "
                f"V={tuple(value_states.shape)}."
            )
        if attention_mask.dim() != 4 or attention_mask.size(1) != 1:
            raise RuntimeError(
                "Gemma4 attention expects a shared-head mask shaped "
                f"(B, 1, Q, K), got {tuple(attention_mask.shape)}."
            )

        batch_size, num_heads, q_len, head_dim = query_states.shape
        num_kv_heads = key_states.size(1)
        kv_rep = self.num_key_value_groups
        if num_heads != num_kv_heads * kv_rep:
            raise RuntimeError(
                "Invalid Gemma4 GQA head relationship: "
                f"num_heads={num_heads}, num_kv_heads={num_kv_heads}, "
                f"num_key_value_groups={kv_rep}."
            )
        if value_states.size(1) != num_kv_heads:
            raise RuntimeError(
                "Gemma4 key/value head counts differ: "
                f"key_heads={num_kv_heads}, value_heads={value_states.size(1)}."
            )
        if key_states.size(0) != batch_size or value_states.size(0) != batch_size:
            raise RuntimeError("Gemma4 Q/K/V batch dimensions must match.")
        if key_states.size(-1) != head_dim or value_states.size(-1) != head_dim:
            raise RuntimeError(
                "Gemma4 Q/K/V head dimensions must match: "
                f"query={head_dim}, key={key_states.size(-1)}, "
                f"value={value_states.size(-1)}."
            )
        if key_states.size(-2) != value_states.size(-2):
            raise RuntimeError(
                "Gemma4 key/value sequence lengths must match: "
                f"key={key_states.size(-2)}, value={value_states.size(-2)}."
            )
        if attention_mask.size(0) not in (1, batch_size):
            raise RuntimeError(
                "Gemma4 attention-mask batch dimension is incompatible with Q/K/V: "
                f"mask_batch={attention_mask.size(0)}, batch={batch_size}."
            )
        if attention_mask.size(-2) not in (1, q_len):
            raise RuntimeError(
                "Gemma4 attention-mask query length is incompatible with Q: "
                f"mask_q={attention_mask.size(-2)}, q_len={q_len}."
            )
        if attention_mask.size(-1) != key_states.size(-2):
            raise RuntimeError(
                "Gemma4 attention-mask key length is incompatible with K/V: "
                f"mask_k={attention_mask.size(-1)}, k_len={key_states.size(-2)}."
            )
        return batch_size, num_heads, q_len, num_kv_heads

    def _apply_attention_scale(self, logits: torch.Tensor) -> torch.Tensor:
        """Observe logits, apply the Gemma4 attention scale, and observe output."""
        logits = self._fq(logits, self.obs_logits_raw)
        # Keep both logits fake-quant boundaries. Only the identity scale
        # tensor and its multiplication disappear; no Q/K weights are fused.
        if self.scaling == 1.0:
            return self._fq(logits, self.obs_logits)
        scale = self._fq(
            torch.tensor(
                self.scaling,
                device=logits.device,
                dtype=logits.dtype,
            ),
            self.obs_scale,
        )
        return self._fq(logits * scale, self.obs_logits)

    def _forward_unrolled(
        self,
        *,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run grouped rank-3 QK, softmax and PV with head-major query rows."""
        batch_size, _, q_len, num_kv_heads = self._validate_attention_shapes(
            query_states=query_states,
            key_states=key_states,
            value_states=value_states,
            attention_mask=attention_mask,
        )
        kv_rep = self.num_key_value_groups
        # The [B, 1, Tm, S] mask broadcasts over a [B, rep, T, S] view of the
        # grouped logits, so no in-graph mask repeat/concat is materialized. A
        # singleton query row (Tm=1) still broadcasts to every head/token.
        attn_mask = attention_mask

        attn_weights_parts: list[torch.Tensor] = []
        attn_out_parts: list[torch.Tensor] = []

        needs_key_context = self._requires_observation_context(
            self.obs_present_key, "attention_matmul"
        )
        needs_value_context = self._requires_observation_context(
            self.obs_present_value, "attention_matmul"
        )

        for kv_idx in range(num_kv_heads):
            key_i = key_states[:, kv_idx, :, :]
            value_i = value_states[:, kv_idx, :, :]
            query_group = query_states[
                :, kv_idx * kv_rep : (kv_idx + 1) * kv_rep, :, :
            ].reshape(batch_size, kv_rep * q_len, self.head_dim)
            logits = query_group @ key_i.transpose(-2, -1)
            logits = self._apply_attention_scale(logits)
            kv_len = logits.size(-1)
            # Use the head view only for mask broadcasting, then restore the
            # grouped rows before softmax. No repeated mask is materialized.
            logits = logits.reshape(batch_size, kv_rep, q_len, kv_len) + attn_mask
            logits = self._fq(logits, self.obs_mask_add)
            logits = logits.reshape(batch_size, kv_rep * q_len, kv_len)

            attn_group = torch.softmax(logits, dim=-1, dtype=torch.float32).to(
                query_group.dtype
            )
            if self.training and self.attention_dropout > 0.0:
                attn_group = F.dropout(
                    attn_group,
                    p=self.attention_dropout,
                    training=True,
                )
            attn_group = self._fq(attn_group, self.obs_softmax)
            out_group = self._fq(attn_group @ value_i, self.obs_attn_out)

            # Quantization is complete before restoring the original head order.
            weights_heads = attn_group.reshape(batch_size, kv_rep, q_len, kv_len)
            output_heads = out_group.reshape(batch_size, kv_rep, q_len, self.head_dim)
            for rep_idx in range(kv_rep):
                attn_weights_parts.append(weights_heads[:, rep_idx, :, :])
                attn_out_parts.append(output_heads[:, rep_idx, :, :])

            # One canonical KV head and all of its GQA query heads. Deliver the
            # compute-policy operands the two matmuls above consumed, including
            # every past/current column for V. These call-local counterparts are
            # never cached on the wrapper.
            if needs_key_context:
                self._fq(
                    key_states[:, kv_idx : kv_idx + 1, :, :],
                    self.obs_present_key,
                    context={
                        "attention_matmul": AttentionKeyContext(
                            query_states[
                                :, kv_idx * kv_rep : (kv_idx + 1) * kv_rep, :, :
                            ],
                            kv_rep,
                        )
                    },
                )
            if needs_value_context:
                self._fq(
                    value_states[:, kv_idx : kv_idx + 1, :, :],
                    self.obs_present_value,
                    context={
                        "attention_matmul": AttentionValueContext(weights_heads, kv_rep)
                    },
                )

        attn_weights = self._fq(
            torch.stack(attn_weights_parts, dim=1),
            self.obs_attn_weights,
        )
        attn_out_h = self._fq(
            torch.stack(attn_out_parts, dim=2),
            self.obs_attn_out_h,
        )
        attn_output = attn_out_h.reshape(batch_size, q_len, -1)
        return self.o_proj(attn_output), attn_weights

    def _forward_batched(
        self,
        *,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run a Hugging Face-like batched GQA path for reference evaluation."""
        batch_size, _, q_len, _ = self._validate_attention_shapes(
            query_states=query_states,
            key_states=key_states,
            value_states=value_states,
            attention_mask=attention_mask,
        )
        kv_rep = self.num_key_value_groups

        if self._requires_observation_context(self.obs_present_key, "attention_matmul"):
            self._fq(
                key_states,
                self.obs_present_key,
                context={"attention_matmul": AttentionKeyContext(query_states, kv_rep)},
            )

        if kv_rep != 1:
            key_for_attention = key_states.repeat_interleave(kv_rep, dim=1)
            value_for_attention = value_states.repeat_interleave(kv_rep, dim=1)
        else:
            key_for_attention = key_states
            value_for_attention = value_states

        logits = query_states @ key_for_attention.transpose(-2, -1)
        logits = self._apply_attention_scale(logits)
        logits = self._fq(logits + attention_mask, self.obs_mask_add)

        attn_weights = torch.softmax(logits, dim=-1, dtype=torch.float32).to(
            query_states.dtype
        )
        if self.training and self.attention_dropout > 0.0:
            attn_weights = F.dropout(
                attn_weights,
                p=self.attention_dropout,
                training=True,
            )
        attn_weights = self._fq(attn_weights, self.obs_softmax)
        attn_weights = self._fq(attn_weights, self.obs_attn_weights)

        if self._requires_observation_context(
            self.obs_present_value, "attention_matmul"
        ):
            self._fq(
                value_states,
                self.obs_present_value,
                context={
                    "attention_matmul": AttentionValueContext(attn_weights, kv_rep)
                },
            )

        attn_out_h = self._fq(
            attn_weights @ value_for_attention,
            self.obs_attn_out,
        )
        attn_out_h = self._fq(attn_out_h, self.obs_attn_out_h)
        attn_output = (
            attn_out_h.transpose(1, 2).contiguous().reshape(batch_size, q_len, -1)
        )
        return self.o_proj(attn_output), attn_weights

    def _sdpa_logits_absmax(self) -> float:
        """Return the frozen logit range carried as ``logits_absmax``."""
        return sdpa_logits_absmax(self.obs_logits, owner="Gemma4")

    def select_prefill_export_layout(
        self, prefill_layout: Optional[AttentionLayout]
    ) -> None:
        """Select the static prefill export layout of a prepared wrapper.

        The observers calibrated for ``attn_options.layout`` cover the fused
        operator, so a frozen checkpoint can switch its prefill graph to
        ``"sdpa"`` without recalibration. Quantization state is not touched.
        """
        self.attn_options = with_prefill_layout(self.attn_options, prefill_layout)
        self._sdpa_export_logits_absmax = None

    def _forward_sdpa(
        self,
        *,
        query_token_major: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        static_export: bool,
    ) -> tuple[torch.Tensor, None]:
        """Run the fused SDPA operator on token-major ``[B, S, H, D]`` tensors.

        Causality, the cache offset, and the sliding window are operator
        attributes. A ``(B, K)`` bool/uint8 keep mask becomes ``key_valid``. A
        floating additive mask cannot be expressed by the operator: eager
        execution evaluates the same score/softmax/PV definition with it, and
        static export rejects it. Attention weights are internal to the
        operator and are not returned.
        """
        batch_size, q_len, num_heads, head_dim = query_token_major.shape
        num_kv_heads, k_len = key_states.size(1), key_states.size(2)
        if (
            num_heads != num_kv_heads * self.num_key_value_groups
            or tuple(value_states.shape) != tuple(key_states.shape)
            or key_states.size(0) != batch_size
            or key_states.size(-1) != head_dim
        ):
            raise RuntimeError(
                "Invalid Gemma4 SDPA tensor relationship: "
                f"Q={tuple(query_token_major.shape)}, K={tuple(key_states.shape)}, "
                f"V={tuple(value_states.shape)}, "
                f"num_key_value_groups={self.num_key_value_groups}."
            )
        if self.training and self.attention_dropout > 0.0:
            raise RuntimeError("Gemma4 SDPA layout does not support dropout.")

        key_valid: Optional[torch.Tensor] = None
        additive_mask: Optional[torch.Tensor] = None
        if attention_mask is not None:
            if torch.is_floating_point(attention_mask):
                if static_export or torch.compiler.is_compiling():
                    raise RuntimeError(
                        "Gemma4 SDPA layout cannot export an additive attention "
                        "mask: causality and the sliding window are SDPA "
                        "attributes. Pass a (B, K) bool/uint8 keep mask or None."
                    )
                additive_mask = self._normalize_attention_mask_shape(
                    attention_mask.to(query_token_major.device),
                    q_len=q_len,
                    k_len=k_len,
                )
            elif attention_mask.dtype not in (torch.bool, torch.uint8):
                raise RuntimeError(
                    "Gemma4 SDPA layout accepts a bool/uint8 keep mask, got "
                    f"dtype={attention_mask.dtype}."
                )
            elif tuple(attention_mask.shape) != (batch_size, k_len):
                raise RuntimeError(
                    "Gemma4 SDPA keep mask must be shaped (B, K) = "
                    f"({batch_size}, {k_len}), got {tuple(attention_mask.shape)}."
                )
            else:
                key_valid = attention_mask.to(query_token_major.device)
                if key_valid.dtype != torch.uint8:
                    key_valid = key_valid.to(torch.uint8)

        # The cache layout [B, Hkv, K, D] is token-major up to a singleton head
        # axis for one KV head, so that case is a reshape rather than a permute.
        if num_kv_heads == 1:
            key_token_major = key_states.reshape(batch_size, k_len, 1, head_dim)
            value_token_major = value_states.reshape(batch_size, k_len, 1, head_dim)
        else:
            key_token_major = key_states.transpose(1, 2)
            value_token_major = value_states.transpose(1, 2)

        needs_key_context = self._requires_observation_context(
            self.obs_present_key, "attention_matmul"
        )
        needs_value_context = self._requires_observation_context(
            self.obs_present_value, "attention_matmul"
        )
        if needs_key_context:
            self._fq(
                key_states,
                self.obs_present_key,
                context={
                    "attention_matmul": AttentionKeyContext(
                        query_token_major.float().transpose(1, 2),
                        self.num_key_value_groups,
                    )
                },
            )

        logits_absmax = 0.0
        calibration_logits: Optional[torch.Tensor] = None
        if self._mode is Mode.CALIB:
            # The fused operator computes scores in FLOAT32, independently of
            # boundary storage. Reuse these scores only when V calibration
            # actually requires probabilities; ordinary observers need no P.
            query_heads = query_token_major.float().transpose(1, 2)
            keys = key_states.float()
            if self.num_key_value_groups != 1:
                keys = keys.repeat_interleave(self.num_key_value_groups, dim=1)
            calibration_logits = (query_heads @ keys.transpose(-2, -1)) * self.scaling
            self._fq(calibration_logits, self.obs_logits)
        elif self._mode is Mode.QUANT:
            if torch.compiler.is_compiling():
                if self._sdpa_export_logits_absmax is None:
                    raise RuntimeError(
                        "Gemma4 SDPA layout must be exported through "
                        "as_export_module(), which resolves logits_absmax "
                        "before tracing."
                    )
                logits_absmax = self._sdpa_export_logits_absmax
            else:
                logits_absmax = self._sdpa_logits_absmax()

        window = int(cast(int, self.sliding_window)) if self.is_sliding else 0
        weights: Optional[torch.Tensor] = None
        if additive_mask is None:
            if needs_value_context:
                assert calibration_logits is not None
                own = torch.arange(q_len, device=query_token_major.device).unsqueeze(1)
                own = own + k_len - q_len
                columns = torch.arange(
                    k_len, device=query_token_major.device
                ).unsqueeze(0)
                allowed = columns <= own
                if window > 0:
                    allowed = allowed & (columns > own - window)
                allowed = allowed.reshape(1, 1, q_len, k_len)
                if key_valid is not None:
                    allowed = allowed & (key_valid != 0).reshape(
                        batch_size, 1, 1, k_len
                    )
                weights = torch.softmax(
                    calibration_logits.masked_fill(~allowed, float("-inf")), dim=-1
                ).masked_fill(~allowed, 0.0)
            attn_out = torch.ops.circle_custom.sdpa(
                query_token_major,
                key_token_major,
                value_token_major,
                key_valid,
                self.scaling,
                True,
                k_len - q_len,
                window,
                logits_absmax,
            )
        else:
            query_heads = query_token_major.transpose(1, 2)
            keys, values = key_states, value_states
            if self.num_key_value_groups != 1:
                keys = keys.repeat_interleave(self.num_key_value_groups, dim=1)
                values = values.repeat_interleave(self.num_key_value_groups, dim=1)
            logits = (query_heads @ keys.transpose(-2, -1)) * self.scaling
            if logits_absmax > 0:
                logits = logits.clamp(-logits_absmax, logits_absmax)
            weights = torch.softmax(
                logits + additive_mask, dim=-1, dtype=torch.float32
            ).to(query_heads.dtype)
            attn_out = (weights @ values).transpose(1, 2)

        if needs_value_context:
            assert weights is not None
            self._fq(
                value_states,
                self.obs_present_value,
                context={
                    "attention_matmul": AttentionValueContext(
                        weights, self.num_key_value_groups
                    )
                },
            )

        # Prefill selection leaves the calibration/eager layout unchanged.
        # A batched output grid belongs to [B, H, S, D], whereas unrolled and
        # direct SDPA grids belong to [B, S, H, D]. Preserve that semantic axis
        # without modifying the shared frozen observer or its qparams.
        if (
            self.attn_options.layout == "batched"
            and self.obs_attn_out_h.channel_axis is not None
        ):
            attn_out = self._fq(
                attn_out.transpose(1, 2), self.obs_attn_out_h
            ).transpose(1, 2)
        else:
            attn_out = self._fq(attn_out, self.obs_attn_out_h)
        attn_output = attn_out.reshape(batch_size, q_len, -1)
        return self.o_proj(attn_output), None

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        shared_key_value: Optional[LayerKV] = None,
        past_key_value: Optional[Any] = None,
        use_cache: bool = False,
        cache_output_mode: str = "delta",
        static_export: bool = False,
        export_mode: Optional[ExportMode] = None,
        **kwargs,
    ):
        """Run Gemma4 text attention with selectable execution layout.

        Args:
            hidden_states: Input tensor shaped ``(B, S, hidden_size)``.
            position_embeddings: Tuple ``(cos, sin)`` shaped ``(B, S, head_dim)``.
                Sine must already follow ``attn_options.rope``. This wrapper
                does not transform tables or re-rotate shared/cached keys.
            attention_mask: Optional additive or keep mask broadcastable to
                attention logits.
            shared_key_value: Optional full K/V tensors for shared-KV layers.
            past_key_value: Optional tuple or HF-like cache object for non-shared
                layers. Tuple caches are shaped ``(B, num_kv_heads, K, H)``.
            use_cache: Whether to update an HF cache and append cache data to
                the output tuple. Existing cache tensors can be read without
                mutation when this is false.
            cache_output_mode: ``"delta"`` returns newly projected K/V;
                ``"present"`` or ``"full"`` returns full K/V or the updated
                cache object.
            static_export: Enforce the configured static capacity when an
                export adapter runs eagerly for deployment parity checks.
            export_mode: Set by the static export adapters to select the
                layout of that export graph (``attn_options.export_layout``).
                ``None`` uses ``attn_options.layout``.

        Returns:
            ``(attn_output, attn_weights)`` and an optional third cache item when
            ``use_cache=True``. Shared-KV layers return ``cache=None`` because
            they do not own K/V projection weights.
        """
        self._validate_cache_observers()
        self._validate_loaded_state()
        past_key_value = kwargs.pop("past_key_values", past_key_value)
        shared_kv_states = kwargs.pop("shared_kv_states", None)
        cache_output_mode_normalized = self._normalize_cache_output_mode(
            cache_output_mode
        )
        if (
            self._mode is Mode.QUANT
            and not self.is_kv_shared_layer
            and (
                use_cache
                or past_key_value is not None
                or (self.store_full_length_kv and shared_kv_states is not None)
            )
        ):
            self.require_capability("cache")

        hidden = self._fq(hidden_states, self.obs_hidden)
        batch_size, seq_len, _ = hidden.shape
        hidden_shape = (batch_size, seq_len, -1, self.head_dim)

        cos, sin = position_embeddings
        cos = self._fq(cos, self.obs_cos)
        sin = self._fq(sin, self.obs_sin)

        query_states = self.q_proj(hidden).view(hidden_shape)
        query_states = self.q_norm(query_states)
        query_states = self._apply_rope(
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
            branch="q",
        )
        query_token_major = query_states
        query_states = query_states.transpose(1, 2)

        new_key_value: Optional[LayerKV]
        cache_object_out: Optional[Any] = None
        if self.is_kv_shared_layer:
            key_states, value_states = self._resolve_shared_key_value(
                shared_key_value,
                shared_kv_states,
            )
            key_states, value_states = self._read_cache_key_value(
                (
                    key_states.to(device=query_states.device, dtype=query_states.dtype),
                    value_states.to(
                        device=query_states.device, dtype=query_states.dtype
                    ),
                )
            )
            key_states, value_states = self._cache_to_compute(
                (key_states, value_states)
            )
            new_key_value = None
            present_key_value: Optional[LayerKV] = (key_states, value_states)
        else:
            current_key_value = self._project_current_key_value(
                hidden, hidden_shape, cos, sin
            )
            new_key_value = (
                self._fq(current_key_value[0], self.obs_new_k),
                self._fq(current_key_value[1], self.obs_new_v),
            )
            (
                present_key_value,
                storage_key_value,
                cache_object_out,
            ) = self._build_present_key_value(
                new_key_value=new_key_value,
                current_key_value=current_key_value,
                past_key_value=past_key_value,
                use_cache=use_cache,
            )
            key_states, value_states = present_key_value
            if self.store_full_length_kv and shared_kv_states is not None:
                shared_kv_states[self.layer_type] = storage_key_value

        layout = (
            self.attn_options.layout
            if export_mode is None
            else self.attn_options.export_layout(export_mode)
        )
        if layout == "sdpa":
            attn_output, attn_weights = self._forward_sdpa(
                query_token_major=query_token_major,
                key_states=key_states,
                value_states=value_states,
                attention_mask=attention_mask,
                static_export=static_export,
            )
            if use_cache:
                return (
                    attn_output,
                    attn_weights,
                    self._cache_output(
                        mode=cache_output_mode_normalized,
                        new_key_value=new_key_value,
                        present_key_value=(
                            storage_key_value if new_key_value is not None else None
                        ),
                        cache_object_out=cache_object_out,
                    ),
                )
            return attn_output, attn_weights

        attn_mask = self._build_attention_mask(
            attention_mask=attention_mask,
            q_len=query_states.size(-2),
            k_len=key_states.size(-2),
            device=query_states.device,
            static_export=static_export,
        )

        if layout == "batched":
            attn_output, attn_weights = self._forward_batched(
                query_states=query_states,
                key_states=key_states,
                value_states=value_states,
                attention_mask=attn_mask,
            )
        elif layout == "unrolled":
            attn_output, attn_weights = self._forward_unrolled(
                query_states=query_states,
                key_states=key_states,
                value_states=value_states,
                attention_mask=attn_mask,
            )
        else:
            raise RuntimeError(f"Invalid Gemma4 attention layout: {layout!r}.")

        if use_cache:
            return (
                attn_output,
                attn_weights,
                self._cache_output(
                    mode=cache_output_mode_normalized,
                    new_key_value=new_key_value,
                    present_key_value=(
                        storage_key_value if new_key_value is not None else None
                    ),
                    cache_object_out=cache_object_out,
                ),
            )
        return attn_output, attn_weights

    def as_export_module(
        self,
        mode: ExportMode = "prefill",
        *,
        return_kv: bool = True,
        cache_source: Optional["QuantGemma4TextAttention"] = None,
    ) -> nn.Module:
        """Return a static export adapter for the requested attention mode."""
        if cache_source is not None:
            self.bind_cache_source(cache_source)
        self.validate_export_cache(mode)
        if mode == "prefill":
            return Gemma4TextAttentionPrefillExportAdapter(
                self,
                return_kv=return_kv,
            )
        if mode == "decode":
            return Gemma4TextAttentionDecodeExportAdapter(
                self,
                return_kv=return_kv,
            )
        raise ValueError(f"Unsupported Gemma4 export mode: {mode!r}")

    def _all_observers(self) -> Iterable:
        """Return only active observers, retaining dormant module attributes."""
        self._validate_cache_observers()
        common = [
            self.obs_hidden,
            self.obs_cos,
            self.obs_sin,
        ]
        if not self._rope_domains["q"]:
            common.extend([self.obs_q_x1, self.obs_q_x2, self.obs_q_cat])
        common += [
            self.obs_q_cos,
            self.obs_q_sin,
            self.obs_q_rot,
            self.obs_present_key,
            self.obs_present_value,
        ]
        if self.attn_options.layout == "sdpa":
            # Scores and weights are internal to the SDPA operator: only the
            # logit range and the output grid are quantization state.
            common += [self.obs_logits, self.obs_attn_out_h]
        else:
            common += [
                self.obs_attn_mask,
                self.obs_logits_raw,
                self.obs_logits,
                self.obs_mask_add,
                self.obs_softmax,
                self.obs_attn_out,
                self.obs_attn_weights,
                self.obs_attn_out_h,
            ]
        if self.attn_options.rope == "hf":
            common.append(self.obs_q_neg)
        if self.scaling != 1.0 and self.attn_options.layout != "sdpa":
            common.append(self.obs_scale)
        if not self.is_kv_shared_layer:
            if not self._rope_domains["k"]:
                common.extend([self.obs_k_x1, self.obs_k_x2, self.obs_k_cat])
            common.extend(
                [
                    self.obs_k_cos,
                    self.obs_k_sin,
                    self.obs_k_rot,
                    self.obs_new_k,
                    self.obs_new_v,
                ]
            )
            if self.attn_options.rope == "hf":
                common.append(self.obs_k_neg)
        if getattr(self, "_external_float_cache", False):
            common.extend((self.obs_cache_storage_key, self.obs_cache_storage_value))
        return tuple(common)
