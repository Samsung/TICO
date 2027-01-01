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

"""Shared effective-weight semantics for embedding wrappers."""

import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from tico.quantization.config.ptq import PTQConfig
from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.observers.affine_base import AffineObserverBase
from tico.quantization.wrapq.observers.base import ObserverBase
from tico.quantization.wrapq.wrappers.quant_module_base import (
    QuantModuleBase,
    RuntimeObservationSource,
    StaticObservationSource,
)


class QuantEmbeddingBase(QuantModuleBase):
    """Observe and quantize the table that a native embedding lookup consumes."""

    # Only opt in for eager inference. Export keeps the full weight site.
    eager_embedding_rows: bool = False

    def __init__(
        self,
        fp: nn.Embedding,
        *,
        qcfg: Optional[PTQConfig] = None,
        fp_name: Optional[str] = None,
    ):
        super().__init__(qcfg, fp_name=fp_name)
        self.module = fp
        self._embedding_weight_policy = self._current_embedding_weight_policy()

    def _current_embedding_weight_policy(self) -> Optional[tuple[float, float]]:
        bound = self.module.max_norm
        if bound is None:
            return None
        norm = self.module.norm_type
        if not math.isfinite(bound) or bound < 0 or math.isnan(norm) or norm == 0:
            raise ValueError(
                "Embedding quantization requires finite nonnegative max_norm and "
                "nonzero norm_type; zero norms and negative bounds require "
                "different stateful renormalization semantics."
            )
        return float(bound), float(norm)

    def _validate_embedding_weight_policy(self) -> None:
        if (
            getattr(self, "_embedding_weight_policy", None)
            != self._current_embedding_weight_policy()
        ):
            raise RuntimeError(
                "Embedding max_norm/norm_type changed or legacy max_norm state was "
                "loaded; reprepare and recalibrate."
            )

    def __setstate__(self, state):
        super().__setstate__(state)
        if (
            "_embedding_weight_policy" not in self.__dict__
            and self.module.max_norm is None
        ):
            # Older ordinary embeddings use the same raw-weight domain.
            self._embedding_weight_policy = None

    def get_extra_state(self):
        self._validate_embedding_weight_policy()
        state = super().get_extra_state()
        state["embedding_weight_policy"] = self._embedding_weight_policy
        return state

    def set_extra_state(self, state):
        if (
            not isinstance(state, dict)
            or state.get("embedding_weight_policy") != self._embedding_weight_policy
        ):
            raise RuntimeError(
                "Embedding checkpoint max_norm/norm_type does not match normalized "
                "weight quantization; reprepare and recalibrate."
            )
        super().set_extra_state(state)

    def _validate_loaded_state(self) -> None:
        super()._validate_loaded_state()
        self._validate_embedding_weight_policy()

    def _validate_freeze(self, plan, available: set[str]) -> None:
        self._validate_embedding_weight_policy()
        super()._validate_freeze(plan, available)

    def _embedding_weight_source(
        self, observer: ObserverBase
    ) -> StaticObservationSource | RuntimeObservationSource:
        self._validate_embedding_weight_policy()
        if self._embedding_weight_policy is None:
            return self._static_observation_source(
                "weight", observer, lambda: self.module.weight
            )
        # Native max_norm mutates selected rows during calibration. Even normal
        # floating-point norms can drift on repeated normalization, so this is
        # runtime work rather than a replayable static source.
        return RuntimeObservationSource("weight", observer)

    def _prepare_embedding_calibration(self, observer: ObserverBase) -> None:
        self._validate_embedding_weight_policy()
        if self._embedding_weight_policy is None:
            self._collect_static(observer, self.module.weight)
        else:
            # The effective table's geometry is known before runtime statistics;
            # imported per-channel grids must be checked against that geometry.
            observer.observe_shape(tuple(self.module.weight.shape))

    def _effective_embedding_weight(self) -> torch.Tensor:
        weight = self.module.weight
        if self._embedding_weight_policy is None:
            return weight
        bound, norm = self._embedding_weight_policy
        indices = torch.arange(weight.shape[0], device=weight.device)
        # The functional native op keeps its exact epsilon/opmath behavior and
        # includes unvisited and padding rows without mutating tied parameters.
        return torch.ops.aten.embedding_renorm.default(weight, indices, bound, norm)

    def _embedding_lookup(
        self, input_ids: torch.Tensor, observer: ObserverBase
    ) -> torch.Tensor:
        self._validate_embedding_weight_policy()
        weight = self.module.weight
        max_norm = self.module.max_norm
        if self._mode is Mode.QUANT:
            if max_norm is not None:
                state = observer.require_frozen()
                if state.fake_quant_enabled and state.kind not in {
                    "identity",
                    "bypass",
                }:
                    weight = self._effective_embedding_weight()
                    # Renormalizing after fake quantization leaves its grid.
                    max_norm = None
                # A bypassed table retains native access-only mutation.
            if (
                self.eager_embedding_rows
                and not self.training
                and not torch.is_grad_enabled()
                and not torch.compiler.is_compiling()
                and self.module.max_norm is None
                and isinstance(observer, AffineObserverBase)
                and observer.fake_quant_enabled
                and observer.channel_axis == 0
            ):
                # For a row-wise grid, gather commutes with fake quantization.
                # Avoid a full dequantized copy of a multi-GiB vocabulary.
                state = observer.require_frozen()
                observer.validate_execution(weight.device)
                scale, zero = state.scale, state.zero_point
                if scale is None or zero is None or scale.numel() != weight.size(0):
                    raise ValueError("Embedding rows require a matching frozen grid")
                ids = input_ids.reshape(-1)
                rows = F.embedding(ids, weight, self.module.padding_idx)
                result = torch.fake_quantize_per_channel_affine(
                    rows,
                    scale.to(weight.device).index_select(0, ids),
                    zero.to(weight.device, dtype=torch.int).index_select(0, ids),
                    0,
                    observer.dtype.qmin,
                    observer.dtype.qmax,
                )
                return result.reshape(*input_ids.shape, weight.size(1))
            weight = observer.fake_quant(weight)
        elif self._mode is Mode.CALIB and max_norm is not None:
            # Observe before native lookup mutates accessed rows. A full table
            # gives unvisited vocabulary rows the same effective-weight domain.
            # Shape-only delivery can borrow the original table without copying
            # or normalizing it, while retaining all observer lifecycle gates.
            observed_weight = (
                self._effective_embedding_weight()
                if observer._needs_observation_values
                else weight
            )
            self._fq(observed_weight, observer, site="weight")
        return F.embedding(
            input_ids,
            weight,
            self.module.padding_idx,
            max_norm,
            self.module.norm_type,
            self.module.scale_grad_by_freq,
            self.module.sparse,
        )
