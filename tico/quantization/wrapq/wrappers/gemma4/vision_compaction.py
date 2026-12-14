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

"""Compact eager vision for the raw HF model used by GPTQ and FP evaluation."""

from functools import partial
from typing import Any, cast

import torch
from torch import nn

from tico.quantization.wrapq.wrappers.gemma4.utils import compact_gemma4_vision_inputs


def _compact_hf_encoder_forward(
    encoder, inputs_embeds, attention_mask=None, pixel_position_ids=None, **kwargs
):
    from transformers.modeling_outputs import BaseModelOutputWithPast

    if attention_mask is not None:
        raise ValueError(
            "Compact Gemma4 vision encoder does not accept an attention mask."
        )
    hidden_states = inputs_embeds
    position_embeddings = encoder.rotary_emb(hidden_states, pixel_position_ids)
    for layer in encoder.layers[: encoder.config.num_hidden_layers]:
        hidden_states = layer(
            hidden_states,
            attention_mask=None,
            position_embeddings=position_embeddings,
            position_ids=pixel_position_ids,
            **kwargs,
        )
    return BaseModelOutputWithPast(last_hidden_state=hidden_states)


def _compact_hf_vision_forward(vision, pixel_values, pixel_position_ids, **kwargs):
    from transformers.modeling_outputs import BaseModelOutputWithPooling

    config = vision.config
    pairs = compact_gemma4_vision_inputs(
        pixel_values,
        pixel_position_ids,
        patch_size=config.patch_size,
        pooling_kernel_size=config.pooling_kernel_size,
        position_embedding_size=config.position_embedding_size,
    )
    features = []
    for pixels, positions in pairs:
        padding = torch.zeros(
            positions.shape[:-1], dtype=torch.bool, device=positions.device
        )
        inputs_embeds = vision.patch_embedder(pixels, positions, padding)
        output = vision.encoder(
            inputs_embeds=inputs_embeds,
            attention_mask=None,
            pixel_position_ids=positions,
            **kwargs,
        )
        hidden_states, valid = vision.pooler(
            hidden_states=output.last_hidden_state,
            pixel_position_ids=positions,
            padding_positions=padding,
            output_length=pixels.shape[1] // config.pooling_kernel_size**2,
        )
        hidden_states = hidden_states[valid]
        if config.standardize:
            hidden_states = (
                hidden_states - vision.std_bias.float()
            ) * vision.std_scale.float()
        features.append(hidden_states.to(inputs_embeds.dtype))
    return BaseModelOutputWithPooling(
        last_hidden_state=cast(torch.FloatTensor, torch.cat(features, dim=0))
    )


def install_gemma4_compact_vision(model: nn.Module) -> None:
    """Keep raw HF topology while using compact vision in calibration/replay.

    Module-local partials are pickle-safe and avoid changing HF classes globally.
    Calling this repeatedly is harmless. PTQ wrappers retain their own forward.
    """
    from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionModel

    if not isinstance(model, nn.Module):
        return
    for vision in model.modules():
        if isinstance(vision, Gemma4VisionModel):
            vision.forward = partial(_compact_hf_vision_forward, vision)
            cast(Any, vision.encoder).forward = partial(
                _compact_hf_encoder_forward, vision.encoder
            )
