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

from contextlib import contextmanager
from functools import partial
from typing import Any, Callable, cast, Iterator

import torch
from torch import nn

from tico.quantization.wrapq.wrappers.gemma4.utils import compact_gemma4_vision_inputs


def forward_computation_slot(module: nn.Module) -> tuple[str, Callable[..., Any]]:
    """Locate computation without bypassing an attached Accelerate hook.

    Accelerate's supported outer partial dynamically calls ``_old_forward``.
    Validate its installed implementation before touching that slot; a custom
    outer wrapper may have captured a different computation in its closure.
    Unhooked models require no Accelerate dependency.
    """
    has_hook = hasattr(module, "_hf_hook")
    has_old = hasattr(module, "_old_forward")
    if not has_hook and not has_old:
        return "forward", module.forward
    message = (
        "Unsupported Accelerate forward configuration on "
        f"{type(module).__name__}. Preserve the standard add_hook_to_module "
        "wrapper, or remove/reapply custom forward wrappers before Gemma4 preparation."
    )
    if not has_hook or not has_old:
        raise RuntimeError(message)
    try:
        from accelerate.hooks import add_hook_to_module, ModelHook
    except ImportError as exc:
        raise RuntimeError(
            message + " Accelerate is required for this hooked module."
        ) from exc
    outer = module.forward
    hook = getattr(module, "_hf_hook")
    computation = getattr(module, "_old_forward")
    if (
        not isinstance(hook, ModelHook)
        or not isinstance(outer, partial)
        or outer.args != (module,)
        or outer.keywords
        or getattr(outer.func, "__code__", None) is None
        or outer.func.__code__
        not in getattr(getattr(add_hook_to_module, "__code__", None), "co_consts", ())
        or not callable(computation)
        or computation is outer
        or (
            isinstance(computation, partial)
            and getattr(computation.func, "__code__", None)
            == getattr(outer.func, "__code__", None)
        )
    ):
        raise RuntimeError(message)
    return "_old_forward", computation


def validate_gemma4_gptq_hooks(model: nn.Module) -> None:
    """Reject unsupported hooks/offloaded weights before GPTQ changes state.

    Compact eager inference can retain Accelerate offload hooks. GPTQ rewrites
    weights and uses controlled early exits, which cannot safely update an
    offload weights_map or guarantee Accelerate's normal post-forward cleanup.
    """
    for module in model.modules():
        if hasattr(module, "_hf_hook") or hasattr(module, "_old_forward"):
            forward_computation_slot(module)
            from accelerate.hooks import CpuOffload, SequentialHook

            pending = [module._hf_hook]
            seen = set()
            while pending:
                hook = pending.pop()
                if id(hook) in seen:
                    continue
                seen.add(id(hook))
                if isinstance(hook, CpuOffload) or bool(
                    getattr(hook, "offload", False)
                ):
                    raise RuntimeError(
                        "Gemma4 GPTQ does not support Accelerate weight offloading. "
                        "Materialize weights and remove offload hooks before preparation."
                    )
                if isinstance(hook, SequentialHook):
                    pending.extend(hook.hooks)
        if any(
            tensor.device.type == "meta"
            for tensor in (
                *module.parameters(recurse=False),
                *module.buffers(recurse=False),
            )
        ):
            raise RuntimeError(
                "Gemma4 GPTQ requires materialized weights and buffers; load meta/offloaded tensors "
                "onto their execution devices before preparation."
            )


@contextmanager
def temporary_forward_computation(
    module: nn.Module, replacement: Callable[..., Any]
) -> Iterator[None]:
    """Temporarily intercept computation and restore exact attribute ownership."""
    attribute, original = forward_computation_slot(module)
    if not callable(replacement):
        raise TypeError("Gemma4 forward computation replacement must be callable.")
    owned = attribute in module.__dict__
    setattr(module, attribute, replacement)
    try:
        yield
    finally:
        if owned:
            setattr(module, attribute, original)
        else:
            delattr(module, attribute)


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
    Hooked modules keep their forward wrapper and hook object. Calling this
    repeatedly is harmless. PTQ wrappers retain their own forward.
    """
    from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionModel

    if not isinstance(model, nn.Module):
        return
    # Preflight the complete set before installing either tower or encoder:
    # an unsupported later hook must not leave earlier modules partly rewritten.
    replacements = []
    for vision in model.modules():
        if isinstance(vision, Gemma4VisionModel):
            for target, implementation in (
                (vision, _compact_hf_vision_forward),
                (vision.encoder, _compact_hf_encoder_forward),
            ):
                attribute, current = forward_computation_slot(target)
                if (
                    isinstance(current, partial)
                    and current.func is implementation
                    and current.args == (target,)
                    and not current.keywords
                ):
                    continue
                replacements.append(
                    (target, attribute, partial(implementation, target))
                )
    for target, attribute, computation in replacements:
        setattr(target, attribute, computation)
