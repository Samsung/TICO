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

"""Export adapters for dense Gemma4 E2B/E4B static-shape runtime.

The adapters define the contracts that should be exported to NPU-friendly static
graphs. CPU runtime code owns dynamic orchestration, cache writes, sampling, and
processor/tokenizer logic.
"""

from typing import Any, Callable, cast, Iterable, Optional, Tuple, TYPE_CHECKING

import torch
import torch.nn as nn

from tico.quantization.config.ptq import PTQConfig
from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.observers.base import ObserverBase
from tico.quantization.wrapq.utils.static_export import (
    ExportCapabilityGuard,
    iter_export_execution_sites,
    require_static_decoder_inputs,
)
from tico.quantization.wrapq.wrappers.gemma4.utils import (
    fixed_slot_fuse,
    lookup_gemma4_per_layer_token_inputs,
    project_gemma4_per_layer_inputs,
    validate_gemma4_ple_projection_slicing,
    validate_gemma4_ple_projection_state,
)
from tico.quantization.wrapq.wrappers.quant_module_base import QuantModuleBase

if TYPE_CHECKING:
    from tico.quantization.wrapq.wrappers.gemma4.quant_for_conditional_generation import (
        QuantGemma4ForConditionalGeneration,
    )
    from tico.quantization.wrapq.wrappers.gemma4.quant_model import QuantGemma4Model
    from tico.quantization.wrapq.wrappers.gemma4.quant_text_attention import (
        QuantGemma4TextAttention,
    )
    from tico.quantization.wrapq.wrappers.gemma4.quant_text_decoder_layer import (
        QuantGemma4TextDecoderLayer,
    )
    from tico.quantization.wrapq.wrappers.gemma4.quant_text_model import (
        QuantGemma4TextModel,
    )
    from tico.quantization.wrapq.wrappers.gemma4.quant_vision_encoder import (
        QuantGemma4VisionEncoder,
    )
    from tico.quantization.wrapq.wrappers.gemma4.quant_vision_model import (
        QuantGemma4VisionModel,
    )
    from tico.quantization.wrapq.wrappers.gemma4.quant_vision_patch_embedder import (
        QuantGemma4VisionPatchEmbedder,
    )
    from tico.quantization.wrapq.wrappers.gemma4.quant_vision_pooler import (
        QuantGemma4VisionPooler,
    )
    from tico.quantization.wrapq.wrappers.gemma4.static_vision_profile import (
        Gemma4StaticVisionProfile,
    )
    from tico.quantization.wrapq.wrappers.ptq_wrapper import PTQWrapper


LayerKV = Tuple[torch.Tensor, torch.Tensor]


def _quantized_export(mode: Mode, *, stage_name: str) -> bool:
    """Validate an export mode and return whether fake quantization is active."""
    if mode is Mode.QUANT:
        return True
    if mode is Mode.NO_QUANT:
        return False
    raise RuntimeError(
        f"{stage_name} export requires NO_QUANT or QUANT mode, got {mode}."
    )


def _apply_export_boundary_observer(
    tensor: Optional[torch.Tensor],
    observer: Optional[ObserverBase],
    *,
    quantized: bool,
) -> Optional[torch.Tensor]:
    """Apply a producer-owned frozen observer at an optional split boundary."""
    if tensor is None or observer is None or not quantized:
        return tensor
    return observer.fake_quant(tensor)


def _sdpa_prefill_export(attention: Optional[nn.Module]) -> bool:
    """Return whether the attention's static prefill graph uses ``SDPA``.

    That graph carries causality and the sliding window as operator
    attributes, so it takes no additive mask: ``attention_mask`` is ``None``
    or a ``(B, K)`` keep vector.
    """
    options = getattr(attention, "attn_options", None)
    return options is not None and options.export_layout("prefill") == "sdpa"


def _flatten_hidden_and_kv(output: Any, *, return_kv: bool) -> Any:
    """Return ``hidden`` or ``(hidden, key, value)`` from a layer-wrapper output."""
    if isinstance(output, tuple):
        if not output:
            raise RuntimeError("Gemma4 decoder export adapter received an empty tuple.")
        hidden_states = output[0]
        key_value = output[1] if len(output) > 1 else None
    else:
        hidden_states = output
        key_value = None

    if not return_kv:
        return hidden_states
    if key_value is None:
        return hidden_states
    if not isinstance(key_value, tuple) or len(key_value) != 2:
        raise RuntimeError(
            "Gemma4 decoder export adapter expected cache output to be a "
            "``(key, value)`` tuple."
        )
    key, value = key_value
    return hidden_states, key, value


def _flatten_attention_and_kv(output: Any, *, return_kv: bool) -> Any:
    """Return attention hidden states and optional K/V delta tensors."""
    if not isinstance(output, tuple) or not output:
        raise RuntimeError(
            "Gemma4 attention export adapter expected a non-empty tuple output."
        )

    hidden_states = output[0]
    if not return_kv:
        return hidden_states

    key_value = output[2] if len(output) > 2 else None
    if key_value is None:
        return hidden_states
    if not isinstance(key_value, tuple) or len(key_value) != 2:
        raise RuntimeError(
            "Gemma4 attention export adapter expected cache output to be a "
            "``(key, value)`` tuple."
        )
    key, value = key_value
    return hidden_states, key, value


class Gemma4TokenEmbeddingExportAdapter(nn.Module):
    """Export adapter for Gemma4 token embeddings.

    Input contract:
        ``input_ids`` has shape ``(1, S)`` for prefill or ``(1, 1)`` for decode.

    Output contract:
        ``hidden_states`` has shape ``(1, S, hidden_size)``.
    """

    def __init__(self, wrapped_text_model: nn.Module):
        super().__init__()
        self._capability_guard = ExportCapabilityGuard(
            wrapped_text_model, "token_embeddings"
        )
        self.embed_tokens = cast(
            "QuantGemma4TextModel", wrapped_text_model
        ).embed_tokens

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return token embeddings for static runtime execution."""
        self._capability_guard.require()
        return self.embed_tokens(input_ids)

    def _export_execution_sites(self, example_inputs, kwargs):
        """Lookup executes independently of unused branches in the text owner."""
        yield from iter_export_execution_sites(
            self.embed_tokens, example_inputs, kwargs=kwargs, module_path="embed_tokens"
        )


def _resolve_ple_export_mode(
    wrapped_text_model: nn.Module, mode: Optional[Mode]
) -> Mode:
    """Return the explicit export mode or the text-model wrapper's current mode."""
    if mode is not None:
        return mode
    resolved = getattr(wrapped_text_model, "_mode", None)
    if not isinstance(resolved, Mode):
        raise TypeError(
            "Gemma4 PLE export adapters require an explicit ``mode`` when the "
            "text model does not expose a wrapper ``_mode``."
        )
    return resolved


def _require_ple_attribute(wrapped_text_model: nn.Module, name: str) -> Any:
    """Return a PLE module or observer that must exist on the text wrapper."""
    value = getattr(wrapped_text_model, name, None)
    if value is None:
        raise RuntimeError(
            "Gemma4 PLE export requires the text-model attribute "
            f"{name!r}; Per-Layer Embeddings appear to be disabled."
        )
    return value


class Gemma4PLEEmbeddingExportAdapter(nn.Module):
    """Export adapter for the shared, CPU-executed PLE token-identity lookup.

    This stage owns ``embed_tokens_per_layer``, the very large per-layer
    embedding table, and no other registered text-model tensor state. A live
    readiness owner is retained outside the registered stage tree, so capability
    checks do not register unused weights or copy the source model. It is exported once
    as a dynamic-sequence Circle graph (``ple_embedding``) and reused by both
    prefill (``S = max_seq_len``) and decode (``S = 1``).

    Input contract:
        ``input_ids`` has shape ``(1, S)`` with ``1 <= S <= max_seq_len``
        following ``make_token_embedding_dynamic_shapes``.

    Output contract:
        ``per_layer_token_inputs`` has shape
        ``(1, S, num_hidden_layers, hidden_size_per_layer_input)`` and is
        observed by the text-model ``per_layer_token_inputs`` observer in
        ``QUANT`` mode.
    """

    def __init__(
        self,
        wrapped_text_model: nn.Module,
        *,
        mode: Optional[Mode] = None,
        layer_start: int = 0,
        layer_end: Optional[int] = None,
        selective: bool = False,
    ):
        super().__init__()
        hidden_size_per_layer_input = int(
            getattr(wrapped_text_model, "hidden_size_per_layer_input", 0) or 0
        )
        if hidden_size_per_layer_input <= 0:
            raise RuntimeError(
                "Gemma4 PLE embedding export requires hidden_size_per_layer_input > 0."
            )
        self._capability_guard = ExportCapabilityGuard(
            wrapped_text_model,
            "token_ple",
            mode=_resolve_ple_export_mode(wrapped_text_model, mode),
        )
        self.embed_tokens_per_layer = _require_ple_attribute(
            wrapped_text_model, "embed_tokens_per_layer"
        )
        self.num_hidden_layers = int(
            _require_ple_attribute(wrapped_text_model, "config").num_hidden_layers
        )
        from tico.quantization.wrapq.wrappers.gemma4.ple_embedding_host import (
            resolve_gemma4_ple_layer_range,
        )

        self.layer_start, self.layer_end = resolve_gemma4_ple_layer_range(
            self.num_hidden_layers, layer_start, layer_end
        )
        self.selective = (
            selective
            or self.layer_start != 0
            or self.layer_end != self.num_hidden_layers
        )
        self.hidden_size_per_layer_input = hidden_size_per_layer_input
        self.per_layer_token_inputs_observer: ObserverBase = _require_ple_attribute(
            wrapped_text_model, "obs_per_layer_token_inputs"
        )
        self.quantized = _quantized_export(
            _resolve_ple_export_mode(wrapped_text_model, mode),
            stage_name="Gemma4 PLE embedding",
        )

        if self.selective:
            self.require_available()
            from tico.quantization.wrapq.wrappers.gemma4.ple_embedding_host import (
                validate_gemma4_ple_embedding_slicing,
            )

            validate_gemma4_ple_embedding_slicing(
                self.embed_tokens_per_layer,
                self.per_layer_token_inputs_observer,
                quantized=self.quantized,
            )

    def require_available(self) -> None:
        """Validate the lookup route before executing or serializing its table."""
        self._capability_guard.require()

    def _export_execution_sites(self, example_inputs, kwargs):
        """Declare the selected lookup without traversing its text-model owner."""
        if not self.quantized:
            return
        yield from iter_export_execution_sites(
            self.embed_tokens_per_layer,
            example_inputs,
            kwargs=kwargs,
            module_path="embed_tokens_per_layer",
        )
        embedding = getattr(
            self.embed_tokens_per_layer, "wrapped", self.embed_tokens_per_layer
        )
        table = getattr(embedding, "module", embedding)
        yield (
            "per_layer_token_inputs_observer",
            self.per_layer_token_inputs_observer,
            table.weight.device,
        )

    def _fq(self, tensor: torch.Tensor, observer: ObserverBase) -> torch.Tensor:
        """Apply the frozen producer observer in QUANT mode only."""
        return observer.fake_quant(tensor) if self.quantized else tensor

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return observed token-identity PLE with shape ``(1, S, L, P)``."""
        self.require_available()
        if self.selective:
            from tico.quantization.wrapq.wrappers.gemma4.ple_embedding_host import (
                lookup_gemma4_selected_token_inputs,
            )

            return lookup_gemma4_selected_token_inputs(
                input_ids,
                embed_tokens_per_layer=self.embed_tokens_per_layer,
                num_hidden_layers=self.num_hidden_layers,
                hidden_size_per_layer_input=self.hidden_size_per_layer_input,
                token_inputs_observer=self.per_layer_token_inputs_observer,
                quantized=self.quantized,
                layer_start=self.layer_start,
                layer_end=self.layer_end,
            )
        return lookup_gemma4_per_layer_token_inputs(
            input_ids,
            embed_tokens_per_layer=self.embed_tokens_per_layer,
            num_hidden_layers=self.num_hidden_layers,
            hidden_size_per_layer_input=self.hidden_size_per_layer_input,
            fq=self._fq,
            token_inputs_observer=self.per_layer_token_inputs_observer,
        )


class Gemma4PLEProjectionExportAdapter(nn.Module):
    """Export adapter for the complete NPU PLE projection/combine stage.

    The adapter reproduces ``QuantGemma4TextModel.project_per_layer_inputs``
    through the shared ``project_gemma4_per_layer_inputs`` helper while owning
    only the projection modules, their scales, and the existing text-model PLE
    observers. It never registers ``embed_tokens``, ``embed_tokens_per_layer``,
    decoder layers, or the LM head, so the packed lookup table is not
    duplicated into the prefill and decode projection artifacts.

    The default layer range serves full prefill and normal single-token decode.
    A bounded ``[layer_start, layer_end)`` adapter selects Linear output rows
    before computation and serves either all prefix tokens or one suffix token.
    Its local layer axis maps back to the original decoder index by adding
    ``layer_start``. It shares the source projection and its frozen grids.

    Input contract:
        ``inputs_embeds`` has shape ``(1, S, hidden_size)`` and is the initial
        decoder input (``mm_fusion`` output for multimodal prefill, token
        embedding for decode).
        ``per_layer_token_inputs`` has shape
        ``(1, S, layer_end-layer_start, hidden_size_per_layer_input)`` and is the
        selected shared lookup output. In ``QUANT`` mode it is re-observed with the
        producer's ``per_layer_token_inputs`` observer so the Circle input keeps
        the producer qparams; the frozen affine fake-quant is idempotent.

    Output contract:
        ``per_layer_inputs`` has shape
        ``(1, S, layer_end-layer_start, hidden_size_per_layer_input)`` observed by
        the text-model ``per_layer_inputs`` observer. Decoder layer ``i``
        consumes ``per_layer_inputs[:, :, i-layer_start, :]``.
    """

    per_layer_model_projection_scale_tensor: torch.Tensor
    per_layer_input_scale_tensor: torch.Tensor

    def __init__(
        self,
        wrapped_text_model: nn.Module,
        *,
        mode: Optional[Mode] = None,
        layer_start: int = 0,
        layer_end: Optional[int] = None,
    ):
        super().__init__()
        hidden_size_per_layer_input = int(
            getattr(wrapped_text_model, "hidden_size_per_layer_input", 0) or 0
        )
        if hidden_size_per_layer_input <= 0:
            raise RuntimeError(
                "Gemma4 PLE projection export requires "
                "hidden_size_per_layer_input > 0."
            )
        self._capability_guard = ExportCapabilityGuard(
            wrapped_text_model,
            "required",
            mode=_resolve_ple_export_mode(wrapped_text_model, mode),
        )
        validate_gemma4_ple_projection_state(wrapped_text_model)
        self.per_layer_model_projection = _require_ple_attribute(
            wrapped_text_model, "per_layer_model_projection"
        )
        self.per_layer_projection_norm = _require_ple_attribute(
            wrapped_text_model, "per_layer_projection_norm"
        )
        self.per_layer_model_projection_scale = float(
            _require_ple_attribute(
                wrapped_text_model, "per_layer_model_projection_scale"
            )
        )
        self.per_layer_input_scale = float(
            _require_ple_attribute(wrapped_text_model, "per_layer_input_scale")
        )
        self.register_buffer(
            "per_layer_model_projection_scale_tensor",
            _require_ple_attribute(
                wrapped_text_model, "per_layer_model_projection_scale_tensor"
            ),
        )
        self.register_buffer(
            "per_layer_input_scale_tensor",
            _require_ple_attribute(wrapped_text_model, "per_layer_input_scale_tensor"),
        )
        self.num_hidden_layers = int(
            _require_ple_attribute(wrapped_text_model, "config").num_hidden_layers
        )
        self.layer_start = int(layer_start)
        self.layer_end = self.num_hidden_layers if layer_end is None else int(layer_end)
        if not 0 <= self.layer_start < self.layer_end <= self.num_hidden_layers:
            raise ValueError(
                f"Invalid Gemma4 PLE layer range [{self.layer_start}, {self.layer_end})."
            )
        if self.layer_start != 0 or self.layer_end != self.num_hidden_layers:
            validate_gemma4_ple_projection_slicing(wrapped_text_model)
        self.hidden_size_per_layer_input = hidden_size_per_layer_input
        self.per_layer_token_inputs_observer: ObserverBase = _require_ple_attribute(
            wrapped_text_model, "obs_per_layer_token_inputs"
        )
        self.per_layer_projection_observer: ObserverBase = _require_ple_attribute(
            wrapped_text_model, "obs_per_layer_projection"
        )
        self.per_layer_inputs_observer: ObserverBase = _require_ple_attribute(
            wrapped_text_model, "obs_per_layer_inputs"
        )
        self.per_layer_model_projection_scale_observer: ObserverBase = (
            _require_ple_attribute(
                wrapped_text_model, "obs_per_layer_model_projection_scale"
            )
        )
        self.per_layer_input_scale_observer: ObserverBase = _require_ple_attribute(
            wrapped_text_model, "obs_per_layer_input_scale"
        )
        self.per_layer_sum_observer: ObserverBase = _require_ple_attribute(
            wrapped_text_model, "obs_per_layer_sum"
        )
        self.quantized = _quantized_export(
            _resolve_ple_export_mode(wrapped_text_model, mode),
            stage_name="Gemma4 PLE projection",
        )

    def _fq(self, tensor: torch.Tensor, observer: ObserverBase) -> torch.Tensor:
        """Apply a frozen text-model observer in QUANT mode only."""
        return observer.fake_quant(tensor) if self.quantized else tensor

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        per_layer_token_inputs: torch.Tensor,
    ) -> torch.Tensor:
        """Return packed per-layer inputs with shape ``(1, S, L, P)``."""
        self._capability_guard.require()
        per_layer_token_inputs = self._fq(
            per_layer_token_inputs, self.per_layer_token_inputs_observer
        )
        projection_scale: float | torch.Tensor = self.per_layer_model_projection_scale
        input_scale: float | torch.Tensor = self.per_layer_input_scale
        if self.quantized:
            projection_scale = self._fq(
                self.per_layer_model_projection_scale_tensor,
                self.per_layer_model_projection_scale_observer,
            )
            input_scale = self._fq(
                self.per_layer_input_scale_tensor, self.per_layer_input_scale_observer
            )
        return project_gemma4_per_layer_inputs(
            inputs_embeds,
            per_layer_token_inputs,
            projection=self.per_layer_model_projection,
            projection_norm=self.per_layer_projection_norm,
            projection_scale=projection_scale,
            input_scale=input_scale,
            num_hidden_layers=self.num_hidden_layers,
            hidden_size_per_layer_input=self.hidden_size_per_layer_input,
            fq=self._fq,
            projection_observer=self.per_layer_projection_observer,
            sum_observer=self.per_layer_sum_observer,
            inputs_observer=self.per_layer_inputs_observer,
            layer_start=self.layer_start,
            layer_end=self.layer_end,
        )


class Gemma4VisionPatchEmbedderPrefillExportAdapter(nn.Module):
    """Export a patch embedder specialized for one fixed position profile.

    The construction-time position IDs and padding mask are folded into a
    positional-embedding template before export. The resulting runtime ABI
    accepts only pixel values.
    """

    position_embeddings_template: torch.Tensor

    def __init__(
        self,
        wrapped: nn.Module,
        *,
        position_embeddings: torch.Tensor,
    ) -> None:
        wrapped = cast("QuantGemma4VisionPatchEmbedder", wrapped)
        super().__init__()
        self._capability_guard = ExportCapabilityGuard(
            wrapped, "required", mode=wrapped._mode
        )
        self.wrapped = wrapped
        self.register_buffer(
            "position_embeddings_template",
            position_embeddings.detach().clone(),
            persistent=False,
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Project pixels and add the baked positional-embedding template."""
        self._capability_guard.require()
        return self.wrapped.forward_export(
            pixel_values,
            position_embeddings=self.position_embeddings_template,
        )


class Gemma4VisionPrefillExportAdapter(nn.Module):
    """Export the complete static Gemma4 vision-prefill stage.

    ``vision_model`` is specialized for one fixed ``pixel_position_ids`` profile
    through ``QuantGemma4VisionModel.as_export_module``. All profile-dependent
    tensors are owned by nested export adapters, and this stage then applies the
    multimodal projection that maps vision hidden states to text width.

    Input contract:
        ``pixel_values`` has the fixed patch layout selected at construction.

    Output contract:
        Returns visual soft tokens with shape ``(V, text_hidden_size)``. The
        fixed batch dimension is flattened by the static vision-model export.
    """

    def __init__(
        self,
        vision_model: nn.Module,
        vision_projection: nn.Module,
        capability_owner: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self._capability_guard = ExportCapabilityGuard(
            (
                capability_owner
                if capability_owner is not None
                else getattr(
                    vision_model,
                    "wrapped_model",
                    getattr(vision_model, "wrapped", vision_model),
                )
            ),
            "vision" if capability_owner is not None else "required",
        )
        self.vision_model = vision_model
        self.vision_projection = vision_projection

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Run the static vision model and project its soft tokens."""
        self._capability_guard.require()
        vision_outputs = self.vision_model(pixel_values)
        hidden_states = (
            vision_outputs
            if isinstance(vision_outputs, torch.Tensor)
            else vision_outputs.last_hidden_state
        )
        return self.vision_projection(hidden_states)


def build_gemma4_vision_prefill_export_module(
    wrapped_model: nn.Module,
    *,
    pixel_position_ids: torch.Tensor,
    mode: str = "prefill",
    spatial_pooling: bool = False,
    static_profile: Optional["Gemma4StaticVisionProfile"] = None,
) -> Gemma4VisionPrefillExportAdapter:
    """Build a pixel-values-only Gemma4 vision-prefill export module.

    ``pixel_position_ids`` is construction-time specialization data. Both the
    Circle exporter and static runtime pass the canonical profile to this helper,
    but the returned module exposes only ``pixel_values`` as a runtime input.
    """
    if pixel_position_ids.dim() != 3 or pixel_position_ids.shape[0] != 1:
        raise ValueError(
            "Gemma4 vision export requires pixel_position_ids with shape "
            "(1, num_patches, 2), got "
            f"{tuple(pixel_position_ids.shape)}."
        )
    if pixel_position_ids.shape[-1] != 2:
        raise ValueError(
            "Gemma4 vision export requires two-dimensional patch coordinates, "
            f"got trailing dimension {pixel_position_ids.shape[-1]}."
        )

    ExportCapabilityGuard(wrapped_model, "vision")
    vision_tower = getattr(wrapped_model, "vision_tower", None)
    if vision_tower is None:
        raise ValueError("Gemma4 vision prefill requires a vision tower.")
    quant_vision_model = getattr(vision_tower, "wrapped", vision_tower)
    as_export_module = getattr(quant_vision_model, "as_export_module", None)
    if not callable(as_export_module):
        raise TypeError("Gemma4 vision tower does not expose as_export_module().")

    vision_projection = getattr(wrapped_model, "embed_vision", None)
    if vision_projection is None:
        raise ValueError("Gemma4 vision prefill requires embed_vision.")

    profile_kwargs = (
        {"static_profile": static_profile} if static_profile is not None else {}
    )
    vision_model = as_export_module(
        mode=mode,
        pixel_position_ids=pixel_position_ids,
        spatial_pooling=spatial_pooling,
        **profile_kwargs,
    )
    return Gemma4VisionPrefillExportAdapter(
        vision_model=vision_model,
        vision_projection=vision_projection,
        capability_owner=wrapped_model,
    )


class Gemma4MMFusionExportAdapter(nn.Module):
    """Export adapter for fixed-slot multimodal fusion."""

    def __init__(self, *, visual_start_idx: int, num_visual_tokens: int):
        super().__init__()
        self.visual_start_idx = int(visual_start_idx)
        self.num_visual_tokens = int(num_visual_tokens)

    def forward(
        self, text_embeds: torch.Tensor, visual_embeds: torch.Tensor
    ) -> torch.Tensor:
        """Insert visual embeddings into a fixed contiguous slot range."""
        return fixed_slot_fuse(
            text_embeds,
            visual_embeds,
            visual_start_idx=self.visual_start_idx,
            num_visual_tokens=self.num_visual_tokens,
        )


class Gemma4VisionEncoderLayerPrefillExportAdapter(nn.Module):
    """Export adapter for one Gemma4 vision encoder layer.

    Input contract:
        ``hidden_states`` has shape ``(1, S, vision_hidden_size)``.
        ``position_embeddings`` is the
        ``(cos, sin)`` tuple for the fixed compact patch layout.

    Output contract:
        Returns output patch states with shape ``(1, S, vision_hidden_size)``.
    """

    def __init__(self, wrapped_layer: nn.Module):
        super().__init__()
        self.wrapped = wrapped_layer

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Run a static vision encoder-layer prefill graph."""
        return self.wrapped(
            hidden_states,
            attention_mask=None,
            position_embeddings=position_embeddings,
        )


class Gemma4VisionEncoderPrefillExportAdapter(nn.Module):
    """Export adapter for the full Gemma4 vision encoder in prefill mode.

    The adapter retains its own precomputed RoPE snapshots and shares the
    original encoder layers and frozen observers. Every geometry uses compact,
    mask-free vision execution.

    Input contract:
        ``inputs_embeds`` has shape ``(1, S, vision_hidden_size)``.

    Output contract:
        Returns output hidden states with shape ``(1, S, vision_hidden_size)``.
    """

    position_cos: torch.Tensor
    position_sin: torch.Tensor

    def __init__(self, wrapped_encoder: nn.Module):
        wrapped_encoder = cast("QuantGemma4VisionEncoder", wrapped_encoder)
        super().__init__()
        self._capability_guard = ExportCapabilityGuard(
            wrapped_encoder, "required", mode=wrapped_encoder._mode
        )
        self.wrapped = wrapped_encoder
        self.register_buffer(
            "position_cos",
            wrapped_encoder.position_embeddings_cos_template.detach().clone(),
            persistent=False,
        )
        self.register_buffer(
            "position_sin",
            wrapped_encoder.position_embeddings_sin_template.detach().clone(),
            persistent=False,
        )

    def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        """Run with this artifact's RoPE snapshots and shared frozen weights."""
        self._capability_guard.require()
        encoder = self.wrapped
        cos = encoder._fq(self.position_cos, encoder.obs_position_cos)
        sin = encoder._fq(self.position_sin, encoder.obs_position_sin)
        hidden = encoder._fq(inputs_embeds, encoder.obs_act_in)
        for layer in encoder.layers:
            hidden = layer(hidden, attention_mask=None, position_embeddings=(cos, sin))
        return encoder._fq(hidden, encoder.obs_encoder_out)


class Gemma4TextAttentionPrefillExportAdapter(nn.Module):
    """Export adapter for Gemma4 text attention in prefill mode.

    Input contract:
        ``hidden_states`` has shape ``(1, S, hidden_size)``.
        ``attention_mask`` is broadcastable to ``(1, heads, S, S)``. When the
        prefill graph uses ``SDPA`` it is ``None`` or a ``(1, S)`` keep vector.
        ``position_embeddings`` is a ``(cos, sin)`` tuple for ``S`` tokens.
        ``shared_key_value`` is optional and is used only by shared-KV consumers.

    Output contract:
        Non-shared layers return ``(hidden_states, new_key, new_value)`` when
        ``return_kv=True`` and only ``hidden_states`` otherwise. Shared-KV
        consumer layers always return only ``hidden_states`` because they do not
        own K/V projection weights.
    """

    def __init__(self, wrapped: nn.Module, *, return_kv: bool = True):
        """Store the wrapped attention module and cache-output policy."""
        super().__init__()
        self.wrapped = wrapped
        self.return_kv = bool(return_kv)
        self.mask_optional = _sdpa_prefill_export(wrapped)
        # Only a prefill-specific layout is announced to the wrapper, so the
        # default call contract is unchanged.
        self.layout_kwargs = {"export_mode": "prefill"} if self.mask_optional else {}

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        shared_key_value: Optional[LayerKV] = None,
    ) -> Any:
        """Run the fixed-shape prefill graph and return an optional K/V delta."""
        require_static_decoder_inputs(
            attention_mask, position_embeddings, mask_optional=self.mask_optional
        )
        output = self.wrapped(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
            shared_key_value=shared_key_value,
            past_key_value=None,
            use_cache=self.return_kv,
            cache_output_mode="delta",
            static_export=True,
            **self.layout_kwargs,
        )
        return _flatten_attention_and_kv(output, return_kv=self.return_kv)


class Gemma4TextAttentionDecodeExportAdapter(nn.Module):
    """Export adapter for Gemma4 text attention in single-token decode mode.

    Input contract:
        ``hidden_states`` has shape ``(1, 1, hidden_size)``.
        ``attention_mask`` is broadcastable to ``(1, heads, 1, K)``.
        ``position_embeddings`` is a ``(cos, sin)`` tuple for one token.
        ``past_key_value`` contains ``K - 1`` cached tokens for non-shared
        layers. ``shared_key_value`` contains the full ``K`` tokens for a
        shared-KV consumer layer.

    Output contract:
        Non-shared layers return ``(hidden_states, new_key, new_value)`` when
        ``return_kv=True``. The K/V tensors contain only the current-token delta.
        Shared-KV consumer layers return only ``hidden_states``.
    """

    def __init__(self, wrapped: nn.Module, *, return_kv: bool = True):
        """Store the wrapped attention module and cache-output policy."""
        super().__init__()
        self.wrapped = wrapped
        self.return_kv = bool(return_kv)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        past_key_value: Optional[LayerKV] = None,
        shared_key_value: Optional[LayerKV] = None,
    ) -> Any:
        """Run the fixed-shape decode graph and return an optional K/V delta."""
        require_static_decoder_inputs(attention_mask, position_embeddings)
        output = self.wrapped(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
            past_key_value=past_key_value,
            shared_key_value=shared_key_value,
            use_cache=self.return_kv,
            cache_output_mode="delta",
            static_export=True,
        )
        return _flatten_attention_and_kv(output, return_kv=self.return_kv)


class Gemma4TextDecoderLayerPrefillExportAdapter(nn.Module):
    """Export adapter for a Gemma4 text decoder layer in prefill mode.

    Input contract:
        ``hidden_states`` has shape ``(1, S, hidden_size)``. ``attention_mask``
        is a static additive or keep mask; when the prefill graph uses ``SDPA``
        it is ``None`` or a ``(1, S)`` keep vector. ``position_embeddings`` is
        ``(cos, sin)`` for the current layer type.

    Output contract:
        If ``return_kv=True`` and the wrapped layer owns K/V projection weights,
        returns ``(hidden_states, new_key, new_value)``. Shared-KV consumer layers
        return only ``hidden_states`` because they do not produce new K/V states.
    """

    def __init__(
        self,
        wrapped_layer: nn.Module,
        *,
        return_kv: bool = True,
        mode: Mode = Mode.NO_QUANT,
        per_layer_input_observer: Optional[ObserverBase] = None,
    ):
        super().__init__()
        self.wrapped = wrapped_layer
        self.return_kv = bool(return_kv)
        self.per_layer_input_observer = per_layer_input_observer
        self.quantized = _quantized_export(
            mode,
            stage_name="Gemma4 text decoder-layer prefill",
        )
        self.mask_optional = _sdpa_prefill_export(
            getattr(getattr(wrapped_layer, "self_attn", None), "wrapped", None)
        )
        self.layout_kwargs = {"export_mode": "prefill"} if self.mask_optional else {}
        self._capability_guard = ExportCapabilityGuard(
            wrapped_layer, "required", mode=mode
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        per_layer_input: Optional[torch.Tensor] = None,
        shared_key_value: Optional[LayerKV] = None,
    ):
        """Run a static prefill layer graph."""
        self._capability_guard.require()
        per_layer_input = _apply_export_boundary_observer(
            per_layer_input,
            self.per_layer_input_observer,
            quantized=self.quantized,
        )
        require_static_decoder_inputs(
            attention_mask, position_embeddings, mask_optional=self.mask_optional
        )
        output = self.wrapped(
            hidden_states,
            per_layer_input=per_layer_input,
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
            shared_key_value=shared_key_value,
            past_key_value=None,
            use_cache=self.return_kv,
            cache_output_mode="delta",
            static_export=True,
            **self.layout_kwargs,
        )
        return _flatten_hidden_and_kv(output, return_kv=self.return_kv)


class Gemma4TextDecoderLayerDecodeExportAdapter(nn.Module):
    """Export adapter for a Gemma4 text decoder layer in single-token decode mode.

    Input contract:
        ``hidden_states`` has shape ``(1, 1, hidden_size)``. ``past_key_value``
        is a fixed-size cache tuple for non-shared layers, and
        ``shared_key_value`` is a fixed-size full K/V tuple for shared-KV layers.

    Output contract:
        If ``return_kv=True`` and the wrapped layer owns K/V projection weights,
        returns ``(hidden_states, new_key, new_value)`` where ``new_key`` and
        ``new_value`` contain only the single-token delta. Shared-KV consumer
        layers return only ``hidden_states``.
    """

    def __init__(
        self,
        wrapped_layer: nn.Module,
        *,
        return_kv: bool = True,
        mode: Mode = Mode.NO_QUANT,
        per_layer_input_observer: Optional[ObserverBase] = None,
    ):
        super().__init__()
        self.wrapped = wrapped_layer
        self.return_kv = bool(return_kv)
        self.per_layer_input_observer = per_layer_input_observer
        self.quantized = _quantized_export(
            mode,
            stage_name="Gemma4 text decoder-layer decode",
        )
        self._capability_guard = ExportCapabilityGuard(
            wrapped_layer, "required", mode=mode
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        past_key_value: Optional[LayerKV] = None,
        per_layer_input: Optional[torch.Tensor] = None,
        shared_key_value: Optional[LayerKV] = None,
    ):
        """Run a static decode layer graph and optionally return the K/V delta."""
        self._capability_guard.require()
        per_layer_input = _apply_export_boundary_observer(
            per_layer_input,
            self.per_layer_input_observer,
            quantized=self.quantized,
        )
        require_static_decoder_inputs(attention_mask, position_embeddings)
        output = self.wrapped(
            hidden_states,
            per_layer_input=per_layer_input,
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
            past_key_value=past_key_value,
            shared_key_value=shared_key_value,
            use_cache=self.return_kv,
            cache_output_mode="delta",
            static_export=True,
        )
        return _flatten_hidden_and_kv(output, return_kv=self.return_kv)


class Gemma4VisionPoolerPrefillExportAdapter(nn.Module):
    """Export adapter for Gemma4 vision pooling with a static input contract.

    ``QuantGemma4VisionPooler.as_export_module`` precomputes the pooling weight
    matrix from ``pixel_position_ids`` and ``output_length``. Padding columns are
    zeroed before tracing, so the wrapped export path consumes no Boolean mask
    at runtime.

    Input contract:
        ``hidden_states`` has shape ``(1, S, D)`` where ``S`` is the fixed
        vision encoder sequence length.

    Output contract:
        Returns ``pooled_features`` with shape ``(1, V, D)`` in float32, where
        ``V`` is the fixed ``output_length``. Any invalid suffix rows are zero.
        ``num_valid_outputs`` records the static valid-prefix length for the
        enclosing vision-model export.
    """

    wrapped: "QuantGemma4VisionPooler"

    def __init__(
        self,
        wrapped_pooler: nn.Module,
        *,
        capability_owner: nn.Module | None = None,
    ):
        wrapped_pooler = cast("QuantGemma4VisionPooler", wrapped_pooler)
        super().__init__()
        self._capability_guard = ExportCapabilityGuard(
            capability_owner if capability_owner is not None else wrapped_pooler,
            "required",
            mode=wrapped_pooler._mode,
        )
        self.wrapped = cast("QuantGemma4VisionPooler", wrapped_pooler)
        self.num_valid_outputs = self.wrapped.num_valid_outputs

    def forward(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        self._capability_guard.require()
        return self.wrapped.forward_export(hidden_states=hidden_states)


class Gemma4TextLogitsPrefillExportAdapter(nn.Module):
    """Export the complete external-embedding text core and vocabulary logits.

    Token/vision lookup, fusion and PLE projection are host/staged operations.
    This composes the production decoder adapters, final norm, LM head and the
    top-level model's logit softcapping, without calling an HF positional ABI.
    Shared-KV models require the per-layer staged orchestration instead.

    ``attention_masks`` retains additive tensors for explicit attention. For
    SDPA prefill supply ``None`` or a ``(B, S)`` bool/UINT8 keep vector; arbitrary
    additive restrictions and biases cannot be represented by the fused graph.
    Layers of the same type share one dictionary entry and must have the same
    resolved prefill mask contract. Different layer types may use different
    contracts; export per-layer stages when one type needs both contracts.
    """

    def __init__(self, wrapped_lm: nn.Module, wrapped_text_model: nn.Module):
        super().__init__()
        text = cast("QuantGemma4TextModel", wrapped_text_model)
        self._capability_guard = ExportCapabilityGuard(
            text, "external_embeddings", mode=text._mode
        )
        self._logits_guard = ExportCapabilityGuard(
            wrapped_lm, "required", mode=text._mode
        )
        decoders = [
            cast("QuantGemma4TextDecoderLayer", cast("PTQWrapper", layer).wrapped)
            for layer in text.layers
        ]
        if any(
            cast("QuantGemma4TextAttention", layer.self_attn.wrapped).is_kv_shared_layer
            for layer in decoders
        ):
            raise ValueError("Shared-KV text logits export requires per-layer stages.")
        self.layers = nn.ModuleList(
            [layer.as_export_module("prefill", return_kv=False) for layer in decoders]
        )
        self.layer_types = tuple(cast(list[str], text.config.layer_types))
        self.mask_optional_by_layer_type: dict[str, bool] = {}
        first_layer_by_type: dict[str, int] = {}
        for index, (layer_type, layer) in enumerate(zip(self.layer_types, self.layers)):
            mask_optional = cast(
                Gemma4TextDecoderLayerPrefillExportAdapter, layer
            ).mask_optional
            if (
                layer_type in self.mask_optional_by_layer_type
                and self.mask_optional_by_layer_type[layer_type] != mask_optional
            ):
                raise ValueError(
                    f"Gemma4 text logits prefill attention_masks[{layer_type!r}] cannot "
                    f"serve layers {first_layer_by_type[layer_type]} and {index} with "
                    "incompatible SDPA keep-vector/None and explicit additive-mask "
                    "contracts. Select one prefill mask contract for each layer type "
                    "or export per-layer stages."
                )
            self.mask_optional_by_layer_type[layer_type] = mask_optional
            first_layer_by_type.setdefault(layer_type, index)
        self.norm = text.norm
        lm = cast("QuantGemma4ForConditionalGeneration", wrapped_lm)
        self.lm_head = lm.lm_head
        self.inputs_observer = text.obs_inputs_embeds
        self.cos_observers = text.obs_position_cos
        self.sin_observers = text.obs_position_sin
        self.mask_observers = text.obs_attention_masks
        self.ple_observer = text.obs_per_layer_inputs
        self.quantized = _quantized_export(text._mode, stage_name="Gemma4 text logits")
        # Keep the live owner unregistered, just like ExportCapabilityGuard.
        self._apply_softcap: Callable[[torch.Tensor], torch.Tensor] = (
            lm._apply_logit_softcapping
        )

    def _fq(self, value: torch.Tensor, observer: ObserverBase) -> torch.Tensor:
        return observer.fake_quant(value) if self.quantized else value

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        per_layer_inputs: Optional[torch.Tensor],
        attention_masks: dict[str, Optional[torch.Tensor]],
        position_embeddings: dict[str, tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        """Return all token logits, including the frozen softcapping path."""
        self._capability_guard.require()
        self._logits_guard.require()
        hidden = self._fq(inputs_embeds, self.inputs_observer)
        if per_layer_inputs is not None:
            if self.ple_observer is None:
                raise ValueError("per_layer_inputs requires enabled PLE.")
            per_layer_inputs = self._fq(per_layer_inputs, self.ple_observer)
        for index, layer in enumerate(self.layers):
            layer_type = self.layer_types[index]
            mask = attention_masks[layer_type]
            # SDPA's keep vector is an unquantized UINT8 control input. It
            # must never pass through the additive-mask activation observer.
            if mask is not None and not layer.mask_optional:
                mask = self._fq(
                    mask, cast(ObserverBase, self.mask_observers[layer_type])
                )
            cos, sin = position_embeddings[layer_type]
            rope = (
                self._fq(cos, cast(ObserverBase, self.cos_observers[layer_type])),
                self._fq(sin, cast(ObserverBase, self.sin_observers[layer_type])),
            )
            hidden = layer(
                hidden,
                per_layer_input=(
                    per_layer_inputs[:, :, index, :]
                    if per_layer_inputs is not None
                    else None
                ),
                attention_mask=mask,
                position_embeddings=rope,
            )
        return self._apply_softcap(self.lm_head(self.norm(hidden)))


class Gemma4LMHeadExportAdapter(nn.Module):
    """Export adapter for final normalization and LM head."""

    def __init__(self, wrapped_conditional_generation_model: nn.Module):
        wrapped_conditional_generation_model = cast(
            "QuantGemma4ForConditionalGeneration", wrapped_conditional_generation_model
        )
        super().__init__()
        wrapped_model = cast(
            "QuantGemma4Model", wrapped_conditional_generation_model.model.wrapped
        )
        self.norm = cast(
            "QuantGemma4TextModel", wrapped_model.language_model.wrapped
        ).norm
        self.lm_head = wrapped_conditional_generation_model.lm_head

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return vocabulary logits for the final hidden state."""
        return self.lm_head(self.norm(hidden_states))


class Gemma4ModelPrefillExportAdapter(nn.Module):
    """Export adapter for the Gemma4Model (image-text) with static-shape contract.

    This adapter wraps a ``QuantGemma4Model`` that has been prepared for export
    via ``as_export_module()``.  Calling ``forward()`` delegates to the wrapped
    model's ``forward_export()`` method, which runs only the text decoder layers
    and final norm on pre-fused ``inputs_embeds``.

    The CPU runtime is responsible for:
    - Token embedding (with placeholder replacement)
    - Vision tower + projection
    - Multimodal fusion (fixed-slot)
    - PLE orchestration (shared ``ple_embedding`` lookup feeding the exported
      ``ple_projection`` stage) when enabled
    - Mask and RoPE generation per layer type
    - KV cache management

    Input contract:
        ``inputs_embeds`` has shape ``(1, S, hidden_size)`` — pre-fused.
        ``per_layer_inputs`` has shape ``(1, S, num_layers, ple_dim)`` or None.
        ``attention_masks`` is a dict mapping layer type to additive masks.
        ``position_embeddings`` is a dict mapping layer type to (cos, sin).

    Output contract:
        Returns the final hidden states with shape ``(1, S, hidden_size)``.
    """

    def __init__(self, wrapped_model: nn.Module):
        wrapped_model = cast("QuantGemma4Model", wrapped_model)
        super().__init__()
        self.wrapped_model = wrapped_model

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        per_layer_inputs: Optional[torch.Tensor] = None,
        attention_masks: Optional[dict] = None,
        position_embeddings: Optional[dict] = None,
    ) -> torch.Tensor:
        """Run the model export path via the wrapped model's forward_export."""
        return self.wrapped_model.forward_export(
            inputs_embeds=inputs_embeds,
            per_layer_inputs=per_layer_inputs,
            attention_masks=attention_masks,
            position_embeddings=position_embeddings,
        )


class Gemma4VisionModelPrefillExportAdapter(nn.Module):
    """Own one fixed vision graph while sharing the checkpoint's frozen weights.

    Geometry belongs to the adapter. Constructing a second specialization does
    not redirect an existing graph or add geometry to the source state dict.
    """

    std_bias: torch.Tensor
    std_scale: torch.Tensor

    def __init__(self, wrapped_model: nn.Module):
        wrapped_model = cast("QuantGemma4VisionModel", wrapped_model)
        super().__init__()
        self._capability_guard = ExportCapabilityGuard(
            wrapped_model, "required", mode=wrapped_model._mode
        )
        object.__setattr__(self, "wrapped_model", wrapped_model)
        self.patch_embedder = wrapped_model.patch_embedder_export
        self.encoder = wrapped_model.encoder_export
        self.pooler = wrapped_model.pooler_export
        self.output_length = wrapped_model.output_length
        self.num_valid_pool_outputs = wrapped_model.num_valid_pool_outputs
        self.hidden_size = wrapped_model.config.hidden_size
        self.standardize = wrapped_model.config.standardize
        self.quantized = _quantized_export(
            wrapped_model._mode, stage_name="Gemma4 vision model"
        )
        self.obs_strip_padding = wrapped_model.obs_strip_padding
        self.obs_last_hidden_state = wrapped_model.obs_last_hidden_state
        self.obs_minus_bias = wrapped_model.obs_minus_bias
        self.obs_std_bias = wrapped_model.obs_std_bias
        self.obs_std_scale = wrapped_model.obs_std_scale
        if self.standardize:
            self.register_buffer(
                "std_bias", wrapped_model.std_bias.detach().clone(), persistent=False
            )
            self.register_buffer(
                "std_scale", wrapped_model.std_scale.detach().clone(), persistent=False
            )

    def _fq(self, tensor: torch.Tensor, observer: ObserverBase) -> torch.Tensor:
        result = _apply_export_boundary_observer(
            tensor, observer, quantized=self.quantized
        )
        assert result is not None
        return result

    def forward(self, pixel_values: torch.FloatTensor):
        """Run this pixel-values-only geometry specialization."""
        from transformers.models.gemma4.modeling_gemma4 import BaseModelOutputWithPast

        self._capability_guard.require()
        inputs_embeds = self.patch_embedder(pixel_values)
        hidden = self.pooler(self.encoder(inputs_embeds))
        if self.num_valid_pool_outputs != self.output_length:
            hidden = hidden[:, : self.num_valid_pool_outputs, :]
        hidden = self._fq(hidden.reshape(-1, self.hidden_size), self.obs_strip_padding)
        if self.standardize:
            assert self.obs_std_bias is not None and self.obs_std_scale is not None
            hidden = hidden - self._fq(self.std_bias, self.obs_std_bias).float()
            hidden = self._fq(hidden, self.obs_minus_bias)
            hidden = hidden * self._fq(self.std_scale, self.obs_std_scale).float()
        hidden = self._fq(hidden.to(inputs_embeds.dtype), self.obs_last_hidden_state)
        return BaseModelOutputWithPast(
            last_hidden_state=cast(torch.FloatTensor, hidden)
        )
