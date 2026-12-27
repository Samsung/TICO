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


"""Fit a separate row-wise UINT4 output projection after activation PTQ."""

from typing import Any, Mapping

import torch
from torch import nn

from tico.quantization.algorithm.gemma4_gptq.gptq import GPTQ
from tico.quantization.recipes.context import RecipeContext
from tico.quantization.recipes.stages.base import Stage
from tico.quantization.recipes.utils import move_to_device
from tico.quantization.wrapq.dtypes import UINT4
from tico.quantization.wrapq.lifecycle import validate_frozen_model
from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.observers.affine_base import AffineObserverBase
from tico.quantization.wrapq.wrappers.nn.quant_linear import QuantLinear


class _HeadReached(Exception):
    """Stop the prefill before allocating the vocabulary logits."""


def _linear(rows: torch.Tensor) -> nn.Linear:
    layer = nn.Linear(rows.size(1), rows.size(0), bias=False, device="meta")
    layer.weight = nn.Parameter(rows.clone(), requires_grad=False)
    return layer


def _collect(ctx: RecipeContext, head: QuantLinear, counts: list[int]) -> torch.Tensor:
    datasets = ctx.cfg["calibration"]["datasets"]
    if not isinstance(datasets, list) or any(
        not isinstance(entry, Mapping) or type(entry.get("n_samples")) is not int
        for entry in datasets
    ):
        raise ValueError(
            "lm_head_gptq requires an ordered list of datasets with n_samples"
        )
    sizes = [entry["n_samples"] for entry in datasets]
    if (
        not isinstance(counts, list)
        or len(counts) != len(sizes)
        or any(
            type(n) is not int or not 0 <= n <= size for n, size in zip(counts, sizes)
        )
        or not sum(counts)
        or sum(sizes) != len(ctx.calibration_inputs)
    ):
        raise ValueError(
            "lm_head_gptq requires valid sample counts and complete calibration inputs"
        )

    weight = head.module.weight
    total = weight.new_zeros(weight.size(1), weight.size(1))
    offset = 0
    for size, count in zip(sizes, counts):
        batches = ctx.calibration_inputs[offset : offset + count]
        offset += size
        if not count:
            continue
        # Accumulate each dataset separately. One output row is enough
        # to compute the input Gram matrix.
        stats = GPTQ(_linear(weight[:1]), normalize_H=False)

        def capture(module, args):
            stats.add_batch(module.obs_act_in.fake_quant(args[0]), None)
            raise _HeadReached

        with head.register_forward_pre_hook(capture):
            for batch in batches:
                inputs = move_to_device(dict(batch), ctx.device)
                try:
                    ctx.require_model()(**inputs, use_cache=False)
                except _HeadReached:
                    continue
                raise RuntimeError("LM head was not executed during prefill")
        if stats.H is None or stats.nsamples != count:
            raise ValueError("Expected one example per LM head prefill")
        total.add_(stats.H)
    if not torch.isfinite(total).all() or not (total.diagonal() > 0).any():
        raise ValueError("Invalid LM head input statistics")
    return total


class LMHeadGPTQStage(Stage):
    """Refit a frozen output head without writing through a tied embedding."""

    name = "lm_head_gptq"
    requires_calibration_inputs = True

    @torch.no_grad()
    def run(self, ctx: RecipeContext, stage_cfg: Mapping[str, Any]) -> RecipeContext:
        model = ctx.require_model().eval()
        heads = [
            m
            for m in model.modules()
            if isinstance(m, QuantLinear) and m.fp_name == "lm_head"
        ]
        if len(heads) != 1 or heads[0]._mode is not Mode.QUANT:
            raise ValueError("lm_head_gptq requires one converted PTQ lm_head")
        validate_frozen_model(model)
        head = heads[0]
        obs = head.obs_weight
        weight = head.module.weight.detach()
        if (
            not isinstance(obs, AffineObserverBase)
            or obs.dtype != UINT4
            or obs.channel_axis != 0
            or not obs.fake_quant_enabled
            or obs.require_frozen().locked
            or weight.dtype != torch.float32
        ):
            raise ValueError("Expected an unlocked row-wise UINT4 LM head in FP32")
        chunk = stage_cfg["rows_per_chunk"]
        if type(chunk) is not int or chunk < 1:
            raise ValueError("rows_per_chunk must be a positive integer")
        damping = stage_cfg["percdamp"]
        if type(damping) not in (int, float) or not 0 < damping <= 1:
            raise ValueError("percdamp must be in (0, 1]")
        if not isinstance(stage_cfg["actorder"], bool) or stage_cfg["mse"] not in (
            "mse",
            "mse_for_gptq",
        ):
            raise ValueError("Expected boolean actorder and mse or mse_for_gptq")
        print(f"Fitting UINT4 LM head with dataset counts {stage_cfg['samples']}")
        hessian = _collect(ctx, head, stage_cfg["samples"])
        result = torch.empty_like(weight)
        scales, zeros = [], []
        for start in range(0, weight.size(0), chunk):
            layer = _linear(weight[start : start + chunk])
            solver = GPTQ(layer, normalize_H=False)
            solver.H = hessian.clone()
            solver.quantizer.configure(
                bits=4, perchannel=True, sym=False, mse=stage_cfg["mse"]
            )
            solver.fasterquant(
                percdamp=damping, actorder=stage_cfg["actorder"], groupsize=-1
            )
            scale = solver.quantizer.scale.flatten()
            zero = solver.quantizer.zero.flatten().int()
            quantized = torch.fake_quantize_per_channel_affine(
                layer.weight, scale, zero, 0, 0, 15
            )
            if not torch.equal(quantized, layer.weight):
                raise ValueError("GPTQ output does not match the fitted UINT4 grid")
            result[start : start + chunk].copy_(quantized)
            scales.append(scale)
            zeros.append(zero)

        # Keep fake quantization enabled and serialize the fitted grid. An
        # in-place copy here would corrupt the input table of a tied model.
        obs.load_qparams(torch.cat(scales), torch.cat(zeros), lock=True)
        head.module.weight = nn.Parameter(result, requires_grad=False)
        validate_frozen_model(model)
        return ctx
