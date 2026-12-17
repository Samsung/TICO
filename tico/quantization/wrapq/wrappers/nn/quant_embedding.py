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

from typing import Optional

import torch
import torch.nn as nn

from tico.quantization.config.ptq import PTQConfig

from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.qscheme import QScheme
from tico.quantization.wrapq.wrappers.nn.quant_embedding_base import QuantEmbeddingBase
from tico.quantization.wrapq.wrappers.registry import try_register


@try_register("torch.nn.Embedding")
class QuantEmbedding(QuantEmbeddingBase):
    """Per-channel weight fake-quant, eager-output activation fake-quant."""

    def __init__(
        self,
        fp: nn.Embedding,
        *,
        qcfg: Optional[PTQConfig] = None,
        fp_name: Optional[str] = None,
    ):
        super().__init__(fp, qcfg=qcfg, fp_name=fp_name)
        self.weight_obs = self._make_obs(
            "weight",
            qscheme=QScheme.PER_CHANNEL_ASYMM,  # tensorwise quantization breaks the model
            channel_axis=0,  # weight ~ (vocab_size, inner_dim) so that weight_scales ~ (1, vocab_size)
        )
        self.act_out_obs = self._make_obs("act_out")

    def observation_sources(self):
        return (
            self._embedding_weight_source(self.weight_obs),
        ) + self._runtime_observation_sources(
            observer
            for observer in self._all_observers()
            if observer is not self.weight_obs
        )

    def _prepare_calibration(self) -> None:
        self._prepare_embedding_calibration(self.weight_obs)

    def forward(self, x: torch.Tensor):
        # Token IDs are integer indices; only the table and output are quantized.
        y = self._embedding_lookup(x, self.weight_obs)
        return self._fq(y, self.act_out_obs)

    def _all_observers(self):
        return (self.act_out_obs, self.weight_obs)

    def _export_execution_sites(self, example_inputs, kwargs):
        """Embedding fake quantization executes on the actual weight device."""
        if self._mode is not Mode.QUANT:
            return
        device = self.module.weight.device
        yield "weight_obs", self.weight_obs, device
        yield "act_out_obs", self.act_out_obs, device
