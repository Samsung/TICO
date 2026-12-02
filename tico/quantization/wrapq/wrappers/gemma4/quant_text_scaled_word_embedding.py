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
from tico.quantization.wrapq.qscheme import QScheme
from tico.quantization.wrapq.wrappers.gemma4.embedding_scale_fusion import (
    FusedGemma4PLEEmbedding,
)
from tico.quantization.wrapq.wrappers.quant_module_base import QuantModuleBase
from tico.quantization.wrapq.wrappers.registry import register, try_register

if TYPE_CHECKING:
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextScaledWordEmbedding


@register(FusedGemma4PLEEmbedding)
@try_register(
    "transformers.models.gemma4.modeling_gemma4.Gemma4TextScaledWordEmbedding"
)
class QuantGemma4TextScaledWordEmbedding(QuantModuleBase):
    """PTQ wrapper for Gemma4 text embeddings with static scale multiplication."""

    def __init__(
        self,
        fp: nn.Module,
        *,
        qcfg: Optional[PTQConfig] = None,
        fp_name: Optional[str] = None,
    ):
        fp = cast("Gemma4TextScaledWordEmbedding | FusedGemma4PLEEmbedding", fp)
        super().__init__(qcfg, fp_name=fp_name)
        self.module = fp

        # Weight observer with per-channel asymmetric quantization (matches QuantEmbedding)
        self.obs_weight = self._make_obs(
            "weight",
            qscheme=QScheme.PER_CHANNEL_ASYMM,
            channel_axis=0,
        )
        self.obs_embedding = self._make_obs("embedding")
        self.obs_act_out = self._make_obs("act_out")
        self.obs_embed_scale = self._make_obs("embed_scale")

    def observation_sources(self):
        static = (
            self._static_observation_source(
                "weight", self.obs_weight, lambda: self.module.weight
            ),
            self._static_observation_source(
                "embed_scale", self.obs_embed_scale, lambda: self.module.embed_scale
            ),
        )
        static_observers = {self.obs_weight, self.obs_embed_scale}
        return static + self._runtime_observation_sources(
            observer
            for observer in self._all_observers()
            if observer not in static_observers
        )

    def _prepare_calibration(self) -> None:
        """Capture static weight and scale ranges after the common reset."""
        self._collect_static(self.obs_weight, self.module.weight)
        self._collect_static(self.obs_embed_scale, self.module.embed_scale)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return scaled token embeddings."""
        weight = self.module.weight
        if self._mode is Mode.QUANT:
            weight = self.obs_weight.fake_quant(weight)

        hidden_states = F.embedding(
            input_ids,
            weight,
            padding_idx=self.module.padding_idx,
            max_norm=self.module.max_norm,
            norm_type=self.module.norm_type,
            scale_grad_by_freq=self.module.scale_grad_by_freq,
            sparse=self.module.sparse,
        )
        hidden_states = self._fq(hidden_states, self.obs_embedding)

        # The raw-model transform has already scaled the FP weight before any
        # observer is created. Do not export even a redundant MUL by one.
        if not isinstance(self.module, FusedGemma4PLEEmbedding):
            scale: torch.Tensor = self.module.embed_scale
            if self._mode is Mode.QUANT:
                scale = self.obs_embed_scale.fake_quant(scale)
            hidden_states = hidden_states * scale.to(
                dtype=hidden_states.dtype, device=hidden_states.device
            )

        return self._fq(hidden_states, self.obs_act_out)

    def as_export_module(self, mode: str, **kwargs) -> nn.Module:
        """Return self for export (this wrapper is already exportable)."""
        assert self._mode is Mode.QUANT, "Must be in QUANT mode for export"
        return self

    def _all_observers(self) -> Iterable:
        """Return observers owned directly by this wrapper."""
        return (
            self.obs_weight,
            self.obs_embedding,
            self.obs_embed_scale,
            self.obs_act_out,
        )

    def _export_execution_sites(self, example_inputs, kwargs):
        """Describe active lookup sites without entering the embedding table."""
        if self._mode is not Mode.QUANT:
            return
        device = self.module.weight.device
        yield "obs_weight", self.obs_weight, device
        yield "obs_embedding", self.obs_embedding, device
        if not isinstance(self.module, FusedGemma4PLEEmbedding):
            yield "obs_embed_scale", self.obs_embed_scale, self.module.embed_scale.device
        yield "obs_act_out", self.obs_act_out, device
