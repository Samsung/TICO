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
from tico.quantization.wrapq.utils.utils import join_name
from tico.quantization.wrapq.wrappers.ptq_wrapper import PTQWrapper
from tico.quantization.wrapq.wrappers.quant_module_base import QuantModuleBase
from tico.quantization.wrapq.wrappers.registry import try_register

if TYPE_CHECKING:
    from transformers.models.gemma4.modeling_gemma4 import Gemma4MultimodalEmbedder


@try_register("transformers.models.gemma4.modeling_gemma4.Gemma4MultimodalEmbedder")
class QuantGemma4MultimodalEmbedder(QuantModuleBase):
    """PTQ wrapper for the multimodal-to-text projection block."""

    def __init__(
        self,
        fp_embedder: nn.Module,
        *,
        qcfg: Optional[PTQConfig] = None,
        fp_name: Optional[str] = None,
    ):
        fp_embedder = cast("Gemma4MultimodalEmbedder", fp_embedder)
        super().__init__(qcfg, fp_name=fp_name)
        self.embedding_pre_projection_norm = PTQWrapper(
            fp_embedder.embedding_pre_projection_norm,
            qcfg=qcfg.child("embedding_pre_projection_norm") if qcfg else None,
            fp_name=join_name(fp_name, "embedding_pre_projection_norm"),
        )
        self.embedding_projection = PTQWrapper(
            fp_embedder.embedding_projection,
            qcfg=qcfg.child("embedding_projection") if qcfg else None,
            fp_name=join_name(fp_name, "embedding_projection"),
        )

    def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        """Project multimodal embeddings into text hidden space."""
        return self.embedding_projection(
            self.embedding_pre_projection_norm(inputs_embeds)
        )

    def as_export_module(self, mode: str = "prefill", **kwargs) -> nn.Module:
        """Return self for export (this wrapper is already exportable)."""
        return self

    def observation_sources(self):
        """Declare local observations delivered by this wrapper during forward."""
        return self._runtime_observation_sources()

    def _all_observers(self) -> Iterable:
        """Return observers owned directly by this wrapper."""
        return ()
