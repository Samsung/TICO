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

from dataclasses import dataclass

from typing import ClassVar

import torch

from tico.quantization.config.gptq import GPTQConfig


@dataclass
class Gemma4GPTQConfig(GPTQConfig):
    """
    Configuration for GPTQ on dense Gemma4 E2B/E4B.

    This config extends the generic GPTQ configuration with Gemma4 specific
    switches so that the quantizer can process the model in stage order:

        1) vision patch embedder (Linear ``input_proj``)
        2) vision encoder blocks
        3) vision pooler  (currently a no-op — no trainable Linear weights)
        4) multimodal embedder (``embed_vision`` projection)
        5) text decoder layers
        6) lm_head (optional)

    The main purpose of this configuration is to support layerwise/stagewise
    GPTQ for Gemma4 multimodal models (Gemma4ForConditionalGeneration) and
    text-only models (Gemma4ForCausalLM).

    Gemma4 vs Qwen3-VL architectural differences that affect GPTQ:

    - **Patch embedding**: Gemma4 uses a ``Linear`` (``input_proj``) inside
      ``patch_embedder``; Qwen3-VL uses a ``Conv3d``.
    - **Vision merger**: Gemma4 has a ``pooler`` (spatial pooling, no Linear
      weights) and a separate ``embed_vision`` multimodal embedder (Linear
      ``embedding_projection``); Qwen3-VL has a ``merger`` and
      ``deepstack_merger_list``.
    - **Deepstack**: Qwen3-VL injects deepstack visual embeddings into early
      text decoder layers and replays ``_deepstack_process`` after each layer.
      Gemma4 has no deepstack; instead it uses Per-Layer Embeddings (PLE) which
      are handled internally by each text decoder layer.
    - **Text layer re-forward**: Gemma4 text decoder layers return plain
      ``hidden_states`` (when ``use_cache=False``) and need no special
      post-processing; Qwen3-VL requires ``_deepstack_process``.
    """

    # ------------------------------------------------------------------
    # Model identity
    # ------------------------------------------------------------------
    # The Gemma4 quantizer drops sample_weights (rejected in validate());
    # see the base-class flag.
    supports_sample_weights: ClassVar[bool] = False

    model_type: str = "gemma4"

    # ------------------------------------------------------------------
    # Stage-level enable/disable switches
    # ------------------------------------------------------------------
    quantize_vision: bool = True
    quantize_text: bool = True
    quantize_lm_head: bool = False

    # ------------------------------------------------------------------
    # Vision-side stage switches
    # ------------------------------------------------------------------
    quantize_vision_patch_embed: bool = True
    quantize_vision_blocks: bool = True
    quantize_vision_pooler: bool = True
    quantize_multimodal_embedder: bool = True

    # ------------------------------------------------------------------
    # Text-side stage switches
    # ------------------------------------------------------------------
    quantize_text_layers: bool = True

    # ------------------------------------------------------------------
    # Cache behavior
    # ------------------------------------------------------------------
    move_cache_to_cpu: bool = False
    cache_dtype: torch.dtype | None = None

    # ------------------------------------------------------------------
    # Auto damping options
    # ------------------------------------------------------------------
    # ``static`` preserves the generic GPTQ behavior and uses ``percdamp``
    # unchanged. ``auto`` derives a per-layer starting value from the Gemma4
    # stage type, calibration batch count, effective token/patch observations,
    # and Hessian diagonal spread. Auto mode may retry factorization up to
    # ``auto_percdamp_retry_max`` if Cholesky succeeds poorly or fails.
    percdamp_mode: str = "static"
    auto_percdamp_min: float = 0.002
    auto_percdamp_max: float = 0.08
    # Independent retry ceiling: layers clamped to auto_percdamp_max can still
    # be rescued by retries with larger damping.
    auto_percdamp_retry_max: float = 0.5
    # Zero means "auto": use the actual total calibration batch count for this
    # run, so the batch factor primarily corrects reduced per-stage coverage.
    auto_percdamp_ref_batches: int = 0
    # Zero means "auto": the GPTQ recipe derives the reference from calibration
    # sample counts and sequence length. Programmatic use falls back to
    # 128 * 2048 when no reference is supplied.
    auto_percdamp_ref_observations: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.percdamp_mode, str):
            self.percdamp_mode = self.percdamp_mode.strip().lower()

    # ------------------------------------------------------------------
    # Optional attribute paths for architecture lookup
    # These defaults follow the Gemma4ForConditionalGeneration HF structure.
    #
    # For Gemma4ForCausalLM (text-only), override:
    #   language_model_attr = "model"
    #   text_layers_attr     = "model.layers"
    #   lm_head_attr          = "lm_head"
    #   and set quantize_vision = False
    # ------------------------------------------------------------------
    vision_tower_attr: str = "model.vision_tower"
    vision_patch_embed_attr: str = "model.vision_tower.patch_embedder"
    vision_encoder_attr: str = "model.vision_tower.encoder"
    vision_encoder_layers_attr: str = "model.vision_tower.encoder.layers"
    vision_pooler_attr: str = "model.vision_tower.pooler"
    multimodal_embedder_attr: str = "model.embed_vision"

    language_model_attr: str = "model.language_model"
    text_layers_attr: str = "model.language_model.layers"
    lm_head_attr: str = "lm_head"

    @property
    def name(self) -> str:
        return "gemma4_gptq"

    def validate(self) -> None:
        """
        Validate Gemma4 specific GPTQ settings.

        Raises:
            ValueError: If a numeric or logical option is invalid.
            TypeError: If a field has an unexpected type.
        """
        super().validate()

        # The stage-walking Gemma4 quantizer runs its own vendored GPTQ
        # implementation and never forwards the stabilizer knobs, chunk_size
        # or sample_weights to configure()/fasterquant()/add_batch(), so a
        # non-default value would be silently ignored. Reject instead of
        # silently ignoring.
        self._reject_unsupported_knobs(
            "Gemma4 GPTQ",
            "These options are only applied by the classic GPTQConfig " "quantizer.",
            knobs=self._STABILIZER_AND_PERF_KNOBS + ("sample_weights",),
        )

        if self.model_type != "gemma4":
            raise ValueError(f"model_type must be 'gemma4'. got {self.model_type!r}")

        if not isinstance(self.quantize_lm_head, bool):
            raise TypeError(
                f"quantize_lm_head must be bool. got {type(self.quantize_lm_head)}"
            )

        if not (self.quantize_vision or self.quantize_text or self.quantize_lm_head):
            raise ValueError(
                "At least one of quantize_vision, quantize_text, or "
                "quantize_lm_head must be True."
            )

        if not self.quantize_vision:
            if self.quantize_vision_patch_embed:
                raise ValueError(
                    "quantize_vision_patch_embed=True requires quantize_vision=True."
                )
            if self.quantize_vision_blocks:
                raise ValueError(
                    "quantize_vision_blocks=True requires quantize_vision=True."
                )
            if self.quantize_vision_pooler:
                raise ValueError(
                    "quantize_vision_pooler=True requires quantize_vision=True."
                )
            if self.quantize_multimodal_embedder:
                raise ValueError(
                    "quantize_multimodal_embedder=True requires "
                    "quantize_vision=True."
                )

        if not self.quantize_text and self.quantize_text_layers:
            raise ValueError("quantize_text_layers=True requires quantize_text=True.")

        if self.cache_dtype is not None and not isinstance(
            self.cache_dtype, torch.dtype
        ):
            raise TypeError(
                f"cache_dtype must be torch.dtype or None. got {type(self.cache_dtype)}"
            )

        if self.percdamp_mode not in {"static", "auto"}:
            raise ValueError(
                "percdamp_mode must be 'static' or 'auto'. "
                f"got {self.percdamp_mode!r}"
            )

        for field_name in (
            "auto_percdamp_min",
            "auto_percdamp_max",
            "auto_percdamp_retry_max",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, (float, int)):
                raise TypeError(f"{field_name} must be numeric. got {type(value)}")
            if not (0.0 < float(value) <= 1.0):
                raise ValueError(f"{field_name} must be in (0, 1]. got {value}")

        if float(self.auto_percdamp_min) > float(self.auto_percdamp_max):
            raise ValueError(
                "auto_percdamp_min must be <= auto_percdamp_max. "
                f"got {self.auto_percdamp_min} > {self.auto_percdamp_max}"
            )

        if float(self.auto_percdamp_retry_max) < float(self.auto_percdamp_max):
            raise ValueError(
                "auto_percdamp_retry_max must be >= auto_percdamp_max, otherwise "
                "layers clamped to auto_percdamp_max could not retry with "
                "larger damping. "
                f"got {self.auto_percdamp_retry_max} < {self.auto_percdamp_max}"
            )

        if not isinstance(self.auto_percdamp_ref_batches, int):
            raise TypeError(
                "auto_percdamp_ref_batches must be int. "
                f"got {type(self.auto_percdamp_ref_batches)}"
            )
        if self.auto_percdamp_ref_batches < 0:
            raise ValueError(
                "auto_percdamp_ref_batches must be >= 0 (0 = auto). "
                f"got {self.auto_percdamp_ref_batches}"
            )

        if not isinstance(self.auto_percdamp_ref_observations, int):
            raise TypeError(
                "auto_percdamp_ref_observations must be int. "
                f"got {type(self.auto_percdamp_ref_observations)}"
            )
        if self.auto_percdamp_ref_observations < 0:
            raise ValueError(
                "auto_percdamp_ref_observations must be >= 0 (0 = auto). "
                f"got {self.auto_percdamp_ref_observations}"
            )

        attr_fields = {
            "vision_tower_attr": self.vision_tower_attr,
            "vision_patch_embed_attr": self.vision_patch_embed_attr,
            "vision_encoder_attr": self.vision_encoder_attr,
            "vision_encoder_layers_attr": self.vision_encoder_layers_attr,
            "vision_pooler_attr": self.vision_pooler_attr,
            "multimodal_embedder_attr": self.multimodal_embedder_attr,
            "language_model_attr": self.language_model_attr,
            "text_layers_attr": self.text_layers_attr,
            "lm_head_attr": self.lm_head_attr,
        }

        for field_name, field_value in attr_fields.items():
            if not isinstance(field_value, str) or not field_value:
                raise ValueError(
                    f"{field_name} must be a non-empty string. got {field_value!r}"
                )
