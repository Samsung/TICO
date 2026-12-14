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

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import torch
import tqdm
from transformers import AutoProcessor

from tico.quantization import calibrate, CalibrationReport, convert, prepare
from tico.quantization.config.gemma4_builders import build_gemma4_ptq_config
from tico.quantization.config.gemma4_gptq import Gemma4GPTQConfig
from tico.quantization.recipes.adapters.base import ModelAdapter
from tico.quantization.recipes.config import stage_name_matches
from tico.quantization.recipes.context import RecipeContext
from tico.quantization.recipes.data.vlm import build_vlm_calibration_inputs
from tico.quantization.recipes.evaluation.cached_nll import (
    CachedNLLProtocol,
    evaluate_text_cached_nll,
    print_cached_nll_results,
)
from tico.quantization.recipes.evaluation.eager import prepare_eager_evaluation
from tico.quantization.recipes.evaluation.hellaswag import evaluate_and_print_hellaswag
from tico.quantization.recipes.evaluation.llava_bench import run_llava_bench_evaluation
from tico.quantization.recipes.evaluation.mmlu import evaluate_and_print_mmlu
from tico.quantization.recipes.evaluation.mmmu import (
    run_mmmu_evaluation,
    validate_mmmu_recipe_config,
)
from tico.quantization.recipes.evaluation.selection import (
    get_mapping_evaluation_config,
    should_run_evaluation,
    should_run_mapping_evaluation,
)
from tico.quantization.recipes.evaluation.video_mme import evaluate_and_print_video_mme
from tico.quantization.recipes.evaluation.vlm import (
    evaluate_coco,
    evaluate_vlm_text_ppl,
    evaluate_vlm_text_ppl_chat_prefix,
    print_coco_score_results,
    run_vqa_evaluation,
)
from tico.quantization.recipes.export.checkpoint import save_checkpoint
from tico.quantization.recipes.export.circle import resolve_compile_config
from tico.quantization.recipes.export.gemma4 import export_gemma4_per_layer
from tico.quantization.recipes.override_policies import (
    COMMON_LINEAR_MODULES,
    ComponentQuantTargetInfo,
    QuantTargetResolverContext,
)
from tico.quantization.recipes.sequence_length import (
    model_context_length,
    resolve_export_max_seq_len,
    resolve_ppl_max_seq_len,
)
from tico.quantization.recipes.utils import (
    move_to_device,
    quant_spec_from_config,
    torch_dtype_from_name,
)
from tico.quantization.wrapq.wrappers.gemma4.embedding_scale_fusion import (
    fuse_gemma4_ple_embedding_scale,
    gemma4_ple_scale_fusion_enabled,
)
from tico.quantization.wrapq.wrappers.gemma4.static_vision_profile import (
    build_gemma4_static_vision_profile,
    canonicalize_gemma4_static_vision_model_args,
    Gemma4StaticVisionProfile,
    get_gemma4_static_vision_profile,
)
from tico.quantization.wrapq.wrappers.gemma4.utils import (
    assert_gemma4_dense_no_moe,
    resolve_gemma4_finalize_compatibility,
)

_TEXT_LINEAR_MODULES = COMMON_LINEAR_MODULES + (
    "per_layer_input_gate",
    "per_layer_projection",
)
# Selector overrides target every known placement of the Gemma4 text decoder
# and vision encoder layers; prefixes that a given checkpoint does not contain
# simply produce unused override paths.
_TEXT_LAYER_PREFIXES = (
    ("layers",),
    ("model", "layers"),
    ("language_model", "layers"),
    ("model", "language_model", "layers"),
)
_VISION_LAYER_PREFIXES = (
    ("vision_tower", "encoder", "layers"),
    ("model", "vision_tower", "encoder", "layers"),
)


class Gemma4Adapter(ModelAdapter):
    """Model adapter for Gemma4 E2B/E4B PTQ and static runtime experiments."""

    family = "gemma4"
    evaluation_targets = frozenset(
        {
            "vqa",
            "coco",
            "llava_bench",
            "videomme",
            "mmlu",
            "hellaswag",
            "mmmu",
            "ppl",
            "cached_nll",
        }
    )
    evaluation_target_requirements = {"vqa": "vlm_tasks"}

    def validate_evaluation_config(self, cfg: Mapping[str, Any]) -> None:
        super().validate_evaluation_config(cfg)
        validate_mmmu_recipe_config(cfg)

    def get_gptq_config_class(self) -> type[Gemma4GPTQConfig]:
        """Select the stagewise vision + text GPTQ config for Gemma4."""
        return Gemma4GPTQConfig

    def load_model(self, ctx: RecipeContext) -> RecipeContext:
        """Load the Gemma4 E2B/E4B model and processor."""
        cfg = ctx.cfg
        model_cfg = cfg.get("model", {})
        runtime_cfg = cfg.get("runtime", {})
        fuse_ple_scale = gemma4_ple_scale_fusion_enabled(cfg.get("model_args", {}))

        ctx.device = torch.device(
            runtime_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        )
        ctx.dtype = torch_dtype_from_name(runtime_cfg.get("dtype", "float32"))

        name = model_cfg["name_or_path"]
        trust_remote_code = bool(model_cfg.get("trust_remote_code", True))
        hf_token = model_cfg.get("hf_token")
        cache_dir = model_cfg.get("cache_dir")
        device_map = runtime_cfg.get("device_map")
        if device_map is None:
            if ctx.device.type == "cpu":
                device_map = "cpu"
            else:
                # Use specific device index instead of "auto" to avoid
                # multi-GPU model split during PTQ calibration.
                device_map = str(ctx.device)

        ctx.processor = AutoProcessor.from_pretrained(
            name,
            trust_remote_code=trust_remote_code,
            token=hf_token,
            cache_dir=cache_dir,
        )

        # Every Transformers release that ships Gemma4 also exports this auto
        # class, so load with it directly and let any failure propagate as-is.
        from transformers import AutoModelForImageTextToText

        ctx.model = AutoModelForImageTextToText.from_pretrained(
            name,
            dtype=ctx.dtype,
            trust_remote_code=trust_remote_code,
            token=hf_token,
            cache_dir=cache_dir,
            device_map=device_map,
        )

        ctx.model.eval()
        self._disable_cache(ctx.model)
        assert_gemma4_dense_no_moe(ctx.model)
        # Load-time preprocessing: this must precede every algorithm stage,
        # including weight-only GPTQ and activation calibration.
        if fuse_ple_scale:
            ctx.artifacts["gemma4_ple_scale_fused_modules"] = (
                fuse_gemma4_ple_embedding_scale(ctx.model)
            )

        ctx.artifacts["pretrained_context_length"] = model_context_length(ctx.model)

        model_args = ctx.cfg.get("model_args", {})
        if isinstance(model_args, Mapping):
            vision_args = model_args.get("vision", {})
            if (
                isinstance(vision_args, Mapping)
                and vision_args.get("profile") is not None
            ):
                normalized_model_args = canonicalize_gemma4_static_vision_model_args(
                    model_args
                )
                max_seq_len = resolve_export_max_seq_len(ctx)
                profile = build_gemma4_static_vision_profile(
                    normalized_model_args,
                    vision_config=ctx.model.config.vision_config,
                    max_seq_len=max_seq_len,
                )
                profile.validate_processor(ctx.processor)
                ctx.cfg["model_args"] = normalized_model_args
                ctx.artifacts["gemma4_static_vision_profile"] = profile
        return ctx

    @staticmethod
    def _disable_cache(model: Any) -> None:
        """Default to no-cache calibration; cached PTQ opts in per forward."""
        if hasattr(model, "config") and hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        text_config = getattr(getattr(model, "config", None), "text_config", None)
        if text_config is not None and hasattr(text_config, "use_cache"):
            text_config.use_cache = False

    @staticmethod
    def _enable_cache(model: Any) -> None:
        """Re-enable HF dynamic cache for autoregressive generation."""
        if hasattr(model, "config") and hasattr(model.config, "use_cache"):
            model.config.use_cache = True
        text_config = getattr(getattr(model, "config", None), "text_config", None)
        if text_config is not None and hasattr(text_config, "use_cache"):
            text_config.use_cache = True

    @staticmethod
    def _static_calibration_image_size(
        cfg: Mapping[str, Any],
    ) -> tuple[int, int] | None:
        """Return the configured static image size for calibration samples."""
        model_args = cfg.get("model_args", {})
        if not isinstance(model_args, Mapping):
            return None

        vision_cfg = model_args.get("vision", {})
        if not isinstance(vision_cfg, Mapping):
            return None

        height = vision_cfg.get("image_height")
        width = vision_cfg.get("image_width")
        if height is None and width is None:
            return None
        if height is None or width is None:
            raise ValueError(
                "Both model_args.vision.image_height and "
                "model_args.vision.image_width must be set for static Gemma4 "
                "calibration resizing."
            )

        parsed_height = int(height)
        parsed_width = int(width)
        if parsed_height <= 0 or parsed_width <= 0:
            raise ValueError(
                "Gemma4 static calibration image dimensions must be positive: "
                f"image_height={parsed_height}, image_width={parsed_width}."
            )
        return parsed_height, parsed_width

    @staticmethod
    def _calibration_vision_profile(
        ctx: RecipeContext,
    ) -> Gemma4StaticVisionProfile | None:
        """Resolve the same fixed geometry used by static vision execution."""
        profile = ctx.artifacts.get("gemma4_static_vision_profile")
        if profile is not None:
            return profile
        model_args = ctx.cfg.get("model_args", {})
        if not isinstance(model_args, Mapping):
            return None
        vision = model_args.get("vision", {})
        if not isinstance(vision, Mapping):
            return None
        if vision.get("profile") is not None:
            canonicalize_gemma4_static_vision_model_args(model_args)
            return get_gemma4_static_vision_profile(str(vision["profile"]))
        required = (
            "visual_start_idx",
            "num_visual_tokens",
            "max_soft_tokens",
            "patch_grid_height",
            "patch_grid_width",
        )
        if not all(key in vision for key in required):
            return None
        return build_gemma4_static_vision_profile(
            model_args,
            vision_config=ctx.require_model().config.vision_config,
            max_seq_len=resolve_export_max_seq_len(ctx),
        )

    @classmethod
    def _compact_calibration_inputs(
        cls, ctx: RecipeContext, batch: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Validate and slice image patches on the host before statistics collection.

        Text tensors and image placeholders keep their processor values. Replays
        may already contain compact tensors; the profile validates those too.
        """
        inputs = dict(batch)
        if (
            inputs.get("pixel_values") is None
            and inputs.get("image_position_ids") is None
        ):
            return inputs
        profile = cls._calibration_vision_profile(ctx)
        if profile is None:
            return inputs
        pixel_values = inputs.get("pixel_values")
        image_position_ids = inputs.get("image_position_ids")
        if not isinstance(pixel_values, torch.Tensor) or not isinstance(
            image_position_ids, torch.Tensor
        ):
            raise ValueError(
                "Static Gemma4 calibration requires tensor pixel_values and "
                "image_position_ids together."
            )
        pixel_values, image_position_ids = profile.compact_inputs(
            pixel_values, image_position_ids
        )
        inputs.update(pixel_values=pixel_values, image_position_ids=image_position_ids)
        return inputs

    @staticmethod
    @contextmanager
    def _fixed_image_processor_size(
        processor: Any,
        image_size: tuple[int, int] | None,
    ) -> Iterator[Callable[[Any], Any] | None]:
        """Resize source images explicitly and suspend HF's adaptive resize.

        Gemma4 derives its resize from image aspect ratio and patch budget;
        assigning ``image_processor.size`` does not constrain that operation.
        HF's RGB conversion precedes resizing; normalization and patchification
        remain in the processor.
        """
        if image_size is None:
            yield None
            return

        from PIL import Image
        from transformers.image_transforms import convert_to_rgb

        image_processor = getattr(processor, "image_processor", None)
        height, width = image_size
        resample = getattr(image_processor, "resample", Image.Resampling.BICUBIC)
        processor_defaults = getattr(
            getattr(processor, "valid_processor_kwargs", None), "_defaults", {}
        )
        # Match the effective default passed by ProcessorMixin.__call__ to
        # the image processor, including Gemma4Processor's RGB default.
        do_convert_rgb = processor_defaults.get("images_kwargs", {}).get(
            "do_convert_rgb", getattr(image_processor, "do_convert_rgb", False)
        )

        def resize_image(image):
            if not isinstance(image, Image.Image):
                raise TypeError(
                    "Static Gemma4 calibration requires PIL images before preprocessing."
                )
            if do_convert_rgb:
                image = convert_to_rgb(image)
            if image.size == (width, height):
                return image
            return image.resize((width, height), resample=resample)

        had_resize = hasattr(image_processor, "do_resize")
        original_resize = getattr(image_processor, "do_resize", None)
        if image_processor is None:
            raise ValueError(
                "Static Gemma4 calibration requires processor.image_processor."
            )
        image_processor.do_resize = False
        try:
            yield resize_image
        finally:
            if had_resize:
                image_processor.do_resize = original_resize
            else:
                delattr(image_processor, "do_resize")

    @classmethod
    @contextmanager
    def _calibration_execution(
        cls, ctx: RecipeContext, model: torch.nn.Module, batch: Mapping[str, Any]
    ) -> Iterator[dict[str, Any]]:
        """Validate static vision once on the host and bind its exact graph input."""
        from tico.quantization.wrapq.wrappers.gemma4.quant_vision_model import (
            QuantGemma4VisionModel,
        )

        profile = cls._calibration_vision_profile(ctx)
        if profile is None or (
            batch.get("pixel_values") is None
            and batch.get("image_position_ids") is None
        ):
            yield move_to_device(dict(batch), ctx.device)
            return
        owners = [
            module
            for module in model.modules()
            if isinstance(module, QuantGemma4VisionModel)
        ]
        if len(owners) > 1:
            raise ValueError(
                "Static Gemma4 calibration requires one vision model owner."
            )
        if not owners:
            # Original HF/GPTQ replay has no wrapped execution scope. Its native
            # pooler derives output length from the compact patch sequence.
            yield move_to_device(
                cls._compact_calibration_inputs(ctx, batch), ctx.device
            )
            return
        if getattr(owners[0], "static_vision_profile", None) != profile:
            raise ValueError(
                "Calibration static vision profile does not match the wrapped vision model."
            )
        pixels = batch.get("pixel_values")
        positions = batch.get("image_position_ids")
        if not isinstance(pixels, torch.Tensor) or not isinstance(
            positions, torch.Tensor
        ):
            raise ValueError(
                "Static Gemma4 calibration requires tensor pixel_values and "
                "image_position_ids together."
            )
        with owners[0].static_execution(pixels, positions, device=ctx.device) as pair:
            inputs = move_to_device(
                {
                    key: value
                    for key, value in batch.items()
                    if key not in ("pixel_values", "image_position_ids")
                },
                ctx.device,
            )
            inputs.update(pixel_values=pair[0], image_position_ids=pair[1])
            yield inputs

    def build_calibration_inputs(self, ctx: RecipeContext) -> list[dict]:
        """Build VLM calibration inputs for fixed image-text PTQ."""
        calib = ctx.cfg.get("calibration", {})
        runtime = ctx.cfg.get("runtime", {})
        decode_steps = self._ptq_decode_calibration_steps(ctx)
        max_seq_len = calib.get("seq_len")
        if decode_steps:
            max_seq_len = self._decode_calibration_capacity(ctx) - decode_steps
            if max_seq_len <= 0:
                raise ValueError(
                    "Gemma4 calibration context capacity / calibration.seq_len "
                    "must be larger than decode calibration steps."
                )
        profile = self._calibration_vision_profile(ctx)
        image_size = (
            (profile.image_height, profile.image_width)
            if profile is not None
            else self._static_calibration_image_size(ctx.cfg)
        )
        with self._fixed_image_processor_size(
            ctx.processor, image_size
        ) as image_transform:
            inputs = build_vlm_calibration_inputs(
                processor=ctx.processor,
                dataset=calib.get("dataset", "vqav2"),
                datasets=calib.get("datasets"),
                n_samples=int(calib.get("n_samples", 128)),
                split=calib.get("split"),
                max_seq_len=max_seq_len,
                seed=int(runtime.get("seed", 42)),
                allow_benchmark_overlap=bool(
                    calib.get("allow_benchmark_overlap", False)
                ),
                allow_unregistered_dataset=bool(
                    calib.get("allow_unregistered_dataset", False)
                ),
                text_format=calib.get("text_format"),
                image_transform=image_transform,
            )
        if decode_steps:
            for batch in inputs:
                self._decode_calibration_inputs(ctx, batch, decode_steps)
        return inputs

    @staticmethod
    def _ptq_decode_calibration_steps(
        ctx: RecipeContext, stage_cfg: Mapping[str, Any] | None = None
    ) -> int:
        """Resolve the active PTQ override, including an explicit zero."""
        if stage_cfg is None:
            stages = [
                stage
                for stage in ctx.cfg.get("pipeline", [])
                if stage_name_matches(stage.get("name"), "ptq")
                and stage.get("enabled", True)
            ]
            if len(stages) > 1:
                counts = {
                    Gemma4Adapter._ptq_decode_calibration_steps(ctx, stage)
                    for stage in stages
                }
                if len(counts) != 1:
                    raise ValueError(
                        "Gemma4 enabled PTQ stages must use the same decode "
                        "calibration steps to share a prompt budget."
                    )
            if not stages:
                return 0
            stage_cfg = stages[0]
        if not stage_cfg.get("enabled", True):
            return 0
        field = "decode_calibration_steps"
        if field in stage_cfg:
            value = stage_cfg[field]
            location = "ptq.decode_calibration_steps"
        else:
            value = ctx.cfg.get("calibration", {}).get("decode_steps", 0)
            location = "calibration.decode_steps"
        if isinstance(value, bool) or not isinstance(value, (int, str)):
            raise ValueError(
                f"{location} must be a non-negative integer, got {value!r}."
            )
        try:
            steps = int(value)
        except ValueError as exc:
            raise ValueError(
                f"{location} must be a non-negative integer, got {value!r}."
            ) from exc
        if steps < 0:
            raise ValueError(
                f"{location} must be a non-negative integer, got {value!r}."
            )
        return steps

    @staticmethod
    def _decode_calibration_capacity(ctx: RecipeContext, model: Any = None) -> int:
        """Resolve the eager budget while retaining real static execution limits."""
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

        from tico.quantization.wrapq.wrappers.gemma4.quant_text_attention import (
            QuantGemma4TextAttention,
        )
        from tico.quantization.wrapq.wrappers.gemma4.quant_text_model import (
            QuantGemma4TextModel,
        )

        model = ctx.model if model is None else model
        config = getattr(getattr(model, "wrapped", model), "config", None)
        text_config = (
            config.get_text_config()
            if config is not None and hasattr(config, "get_text_config")
            else getattr(config, "text_config", config)
        )
        limits = [
            ctx.cfg.get("calibration", {}).get("seq_len"),
            getattr(text_config, "max_position_embeddings", None),
        ]
        modules = list(model.modules()) if isinstance(model, torch.nn.Module) else []
        text_wrappers = [
            module for module in modules if isinstance(module, QuantGemma4TextModel)
        ]
        dynamic_eager = (
            all(not module._requires_static_inputs() for module in text_wrappers)
            if text_wrappers
            else any(isinstance(module, Gemma4TextModel) for module in modules)
        )
        # Static profiles do not constrain native eager calibration. Keep the
        # conservative profile limits for explicit static and unknown/legacy
        # execution, whose dynamic mask/RoPE contract is not established here.
        if not dynamic_eager:
            model_args = ctx.cfg.get("model_args", {})
            configured = model_args.get("text", {}).get("max_seq")
            if configured is None:
                configured = model_args.get("max_seq")
            limits.append(
                configured
                if configured is not None
                else QuantGemma4TextModel._DEFAULT_STATIC_MAX_SEQ
            )
            for module in modules:
                if isinstance(module, QuantGemma4TextModel):
                    limits.append(module.static_max_seq)
                elif isinstance(module, QuantGemma4TextAttention):
                    limits.append(module.max_seq)
        capacities = [int(value) for value in limits if value is not None]
        if not capacities or min(capacities) <= 0:
            raise ValueError("Gemma4 calibration context capacity must be positive.")
        return min(capacities)

    def _decode_calibration_inputs(
        self,
        ctx: RecipeContext,
        batch: Mapping[str, Any],
        decode_steps: int,
        model: Any = None,
    ) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
        """Validate processed VLM inputs without slicing multimodal tokens."""
        inputs = dict(batch)
        for key in (
            "past_key_values",
            "shared_kv_states",
            "cache_position",
            "inputs_embeds",
            "per_layer_inputs",
        ):
            if inputs.get(key) is not None:
                raise ValueError(
                    f"Gemma4 cached decode calibration does not accept {key}; "
                    "each sample must start with fresh input_ids."
                )
            inputs.pop(key, None)
        input_ids = inputs.get("input_ids")
        if (
            not isinstance(input_ids, torch.Tensor)
            or input_ids.ndim != 2
            or input_ids.dtype not in (torch.int32, torch.int64)
            or input_ids.shape[0] == 0
            or input_ids.shape[1] == 0
        ):
            raise ValueError(
                "Gemma4 cached decode calibration requires nonempty 2D integer input_ids."
            )
        capacity = self._decode_calibration_capacity(ctx, model)
        if input_ids.shape[1] + decode_steps > capacity:
            raise ValueError(
                "Gemma4 processed sequence exceeds the calibration context budget: "
                f"prefill={input_ids.shape[1]}, decode_steps={decode_steps}, "
                f"capacity={capacity}. Reduce the prompt or model-specific visual budget."
            )
        mask = inputs.get("attention_mask")
        if mask is None:
            mask = torch.ones_like(input_ids)
        if (
            not isinstance(mask, torch.Tensor)
            or mask.shape != input_ids.shape
            or not bool(((mask == 0) | (mask == 1)).all())
        ):
            raise ValueError(
                "Gemma4 cached decode requires a binary 2D attention_mask matching input_ids."
            )
        valid = mask.bool()
        lengths = valid.sum(-1, keepdim=True)
        indices = torch.arange(input_ids.shape[1], device=input_ids.device).expand_as(
            input_ids
        )
        first = indices.masked_fill(~valid, input_ids.shape[1]).amin(-1, keepdim=True)
        last = indices.masked_fill(~valid, -1).amax(-1, keepdim=True)
        if bool((lengths == 0).any()) or not bool((last - first + 1 == lengths).all()):
            raise ValueError(
                "Gemma4 cached decode attention_mask requires nonempty contiguous tokens (left/right padding is supported)."
            )
        config_model = ctx.model if model is None else model
        config = getattr(getattr(config_model, "wrapped", config_model), "config", None)
        text_config = (
            config.get_text_config()
            if config is not None and hasattr(config, "get_text_config")
            else getattr(config, "text_config", config)
        )
        if "sliding_attention" in getattr(text_config, "layer_types", ()) and bool(
            (last != input_ids.shape[1] - 1).any()
        ):
            raise ValueError(
                "Gemma4 cached decode with sliding attention requires left padding; "
                "right padding would insert gaps in the sliding cache window."
            )
        positions = (valid.long().cumsum(-1) - 1).masked_fill(~valid, 0)
        supplied_positions = inputs.get("position_ids")
        if supplied_positions is not None:
            if (
                not isinstance(supplied_positions, torch.Tensor)
                or supplied_positions.ndim not in (1, 2)
                or supplied_positions.shape[-1] != input_ids.shape[1]
                or (
                    supplied_positions.ndim == 2
                    and supplied_positions.shape[0] not in (1, input_ids.shape[0])
                )
            ):
                raise ValueError(
                    "Gemma4 cached decode position_ids must match input_ids shape."
                )
            if supplied_positions.ndim == 1:
                supplied_positions = supplied_positions.unsqueeze(0)
            if not torch.equal(supplied_positions.expand_as(positions), positions):
                raise ValueError(
                    "Gemma4 cached decode position_ids must match attention_mask positions."
                )
        for key in ("mm_token_type_ids", "token_type_ids"):
            metadata = inputs.get(key)
            if metadata is not None and (
                not isinstance(metadata, torch.Tensor)
                or metadata.shape != input_ids.shape
            ):
                raise ValueError(
                    f"Gemma4 {key} must match input_ids for cached decode."
                )
        inputs.update(
            attention_mask=mask,
            position_ids=positions,
            use_cache=True,
            return_dict=True,
            logits_to_keep=0,
        )
        return inputs, lengths, last

    @staticmethod
    def _calibration_cache(outputs: Any, expected_length: int) -> Any:
        """Require a real growing cache; never recompute an uncached prefix."""
        cache = getattr(outputs, "past_key_values", None)
        get_length = getattr(cache, "get_seq_length", None)
        if not callable(get_length) or int(get_length()) != expected_length:
            raise RuntimeError(
                "Gemma4 cached decode calibration requires past_key_values "
                f"with cache length {expected_length}; the model did not return a valid cache."
            )
        return cache

    def forward_calibration(
        self,
        ctx: RecipeContext,
        model: torch.nn.Module,
        calibration_inputs: Sequence[Any],
        *,
        desc: str,
    ) -> None:
        """Run calibration samples through the prepared Gemma4 model."""
        show_progress = bool(ctx.cfg.get("runtime", {}).get("show_progress", True))
        iterator = tqdm.tqdm(calibration_inputs, desc=desc, disable=not show_progress)
        model.eval()
        with torch.no_grad():
            for batch in iterator:
                with self._calibration_execution(ctx, model, batch) as inputs:
                    model(**inputs)

    def calibrate_prepared_model(
        self,
        ctx: RecipeContext,
        prepared_model: torch.nn.Module,
        stage_cfg: Mapping[str, Any],
    ) -> CalibrationReport:
        """Collect PTQ statistics, replaying each connected prefill/decode sample."""
        decode_steps = self._ptq_decode_calibration_steps(ctx, stage_cfg)
        prepared_model.eval()
        iterator = None

        def data_factory():
            nonlocal iterator
            if iterator is not None:
                iterator.close()
            iterator = tqdm.tqdm(
                ctx.calibration_inputs,
                desc="Gemma4 PTQ calibration",
                disable=not ctx.cfg.get("runtime", {}).get("show_progress", True),
            )
            return iter(iterator)

        def forward_fn(prepared, batch):
            with self._calibration_execution(ctx, prepared, batch) as inputs:
                run_batch(prepared, inputs)

        def run_batch(prepared, batch):
            if not decode_steps:
                # Retain the prefill-only input/cache policy from the raw hook.
                prepared(**batch)
                return
            inputs, lengths, last = self._decode_calibration_inputs(
                ctx, batch, decode_steps, prepared
            )
            outputs = prepared(**inputs)
            prefill_length = inputs["input_ids"].shape[1]
            cache = self._calibration_cache(outputs, prefill_length)
            rows = torch.arange(lengths.shape[0], device=lengths.device)
            next_ids = outputs.logits[rows, last.squeeze(-1)].argmax(-1, keepdim=True)
            mask = inputs["attention_mask"]
            # Decode only text IDs: the wrapper recomputes new-token PLE.
            # Vision inputs and shared-KV scratch state belong to prefill/
            # one forward respectively and must not cross these calls.
            for step in range(decode_steps):
                mask = torch.cat((mask, torch.ones_like(mask[:, :1])), dim=-1)
                decode_inputs: dict[str, Any] = {
                    "input_ids": next_ids,
                    "attention_mask": mask,
                    "position_ids": lengths + step,
                    "past_key_values": cache,
                    "use_cache": True,
                    "return_dict": True,
                }
                for key in ("mm_token_type_ids", "token_type_ids"):
                    if inputs.get(key) is not None:
                        decode_inputs[key] = torch.zeros_like(inputs[key][:, :1])
                outputs = prepared(**decode_inputs)
                cache = self._calibration_cache(outputs, prefill_length + step + 1)
                next_ids = outputs.logits[:, -1].argmax(-1, keepdim=True)

        try:
            return calibrate(
                prepared_model, data_factory=data_factory, forward_fn=forward_fn
            )
        finally:
            if iterator is not None:
                iterator.close()

    def build_ptq_config(self, ctx: RecipeContext, stage_cfg: Mapping[str, Any]):
        """Build the Gemma4 E2B/E4B PTQConfig from recipe stage settings."""
        text_config = ctx.model.config.get_text_config()
        vision_config = ctx.model.config.vision_config
        model_args = dict(ctx.cfg.get("model_args", {}))

        return build_gemma4_ptq_config(
            num_text_layers=int(text_config.num_hidden_layers),
            num_vision_layers=int(vision_config.num_hidden_layers),
            model_args=model_args,
            activation=quant_spec_from_config(stage_cfg.get("activation", "int16")),
            weight=quant_spec_from_config(stage_cfg.get("weight")),
            linear_weight=quant_spec_from_config(stage_cfg.get("linear_weight")),
            embedding_weight=quant_spec_from_config(stage_cfg.get("embedding_weight")),
            lm_head_weight=quant_spec_from_config(stage_cfg.get("lm_head_weight")),
            vision_patch_embed_weight=quant_spec_from_config(
                stage_cfg.get("vision_patch_embed_weight")
            ),
            norm_weight=quant_spec_from_config(stage_cfg.get("norm_weight")),
            strict_wrap=bool(stage_cfg.get("strict_wrap", True)),
        )

    def build_quant_target_context(self, model: Any) -> QuantTargetResolverContext:
        """Declare Gemma4 text and vision components for selector overrides.

        Layer counts come from ``config.get_text_config()`` (falling back to
        ``config.text_config``) and ``config.vision_config``; both must expose
        ``num_hidden_layers``.
        """
        config = getattr(model, "config", None)
        text_config = None
        if config is not None and hasattr(config, "get_text_config"):
            text_config = config.get_text_config()
        elif config is not None and hasattr(config, "text_config"):
            text_config = config.text_config
        if text_config is None or not hasattr(text_config, "num_hidden_layers"):
            raise ValueError("Cannot determine Gemma4 text layer count.")

        vision_config = getattr(config, "vision_config", None)
        if vision_config is None or not hasattr(vision_config, "num_hidden_layers"):
            raise ValueError("Cannot determine Gemma4 vision layer count.")

        return QuantTargetResolverContext(
            components={
                "text": ComponentQuantTargetInfo(
                    name="text",
                    layer_path_prefixes=_TEXT_LAYER_PREFIXES,
                    num_layers=int(text_config.num_hidden_layers),
                    op_aliases={"linear": _TEXT_LINEAR_MODULES},
                ),
                "vision": ComponentQuantTargetInfo(
                    name="vision",
                    layer_path_prefixes=_VISION_LAYER_PREFIXES,
                    num_layers=int(vision_config.num_hidden_layers),
                    op_aliases={"linear": COMMON_LINEAR_MODULES},
                ),
            }
        )

    def apply_ptq(
        self, ctx: RecipeContext, stage_cfg: Mapping[str, Any]
    ) -> torch.nn.Module:
        """Prepare, calibrate, and convert Gemma4 E2B/E4B with PTQ."""
        qcfg = self.build_ptq_config(ctx, stage_cfg)
        prepared = prepare(
            ctx.require_model(), qcfg, inplace=bool(stage_cfg.get("inplace", True))
        )
        self.calibrate_prepared_model(ctx, prepared, stage_cfg)
        return convert(prepared, inplace=True)

    def evaluate(self, ctx: RecipeContext) -> None:
        """Evaluate Gemma4 E2B/E4B with the configured top-level targets."""
        eval_cfg = ctx.cfg.get("evaluation", {})
        if not eval_cfg.get("enabled", False):
            return

        self.validate_evaluation_config(ctx.cfg)

        max_seq_len = prepare_eager_evaluation(ctx)
        n_samples = int(eval_cfg.get("n_samples", 50))
        verbose = bool(eval_cfg.get("verbose", False))
        show_progress = bool(ctx.cfg.get("runtime", {}).get("show_progress", True))

        run_vqa_evaluation(
            eval_cfg=eval_cfg,
            model=ctx.model,
            processor=ctx.processor,
            device=str(ctx.device),
            n_samples=n_samples,
            max_seq_len=max_seq_len,
            verbose=verbose,
            show_progress=show_progress,
        )

        if should_run_evaluation(
            eval_cfg,
            "coco",
            default_enabled=bool(eval_cfg.get("coco", False)),
        ):
            coco_results = evaluate_coco(
                model=ctx.model,
                processor=ctx.processor,
                device=str(ctx.device),
                dataset_name="coco",
                n_samples=n_samples,
                max_seq_len=max_seq_len,
            )
            print_coco_score_results("\n=== COCO Evaluation ===", coco_results)

        run_llava_bench_evaluation(
            eval_cfg=eval_cfg,
            model=ctx.model,
            processor=ctx.processor,
            device=str(ctx.device),
            model_cfg=ctx.cfg.get("model", {}),
            runtime_cfg=ctx.cfg.get("runtime", {}),
            default_n_samples=n_samples,
            default_max_seq_len=max_seq_len,
        )

        if should_run_mapping_evaluation(eval_cfg, "videomme"):
            videomme = get_mapping_evaluation_config(eval_cfg, "videomme")
            video_n_samples = int(videomme.get("n_samples", -1))
            # Gemma4 uses at least 70 soft tokens per frame at this profile.
            max_num_frames = int(videomme.get("max_num_frames", 21))
            if max_num_frames <= 0:
                raise ValueError(
                    "evaluation.videomme.max_num_frames must be a positive integer."
                )

            evaluate_and_print_video_mme(
                model=ctx.model,
                processor=ctx.processor,
                device=str(ctx.device),
                batch_size=int(videomme.get("batch_size", 1)),
                max_new_tokens=int(videomme.get("max_new_tokens", 30)),
                n_samples=video_n_samples if video_n_samples > 0 else None,
                max_num_frames=max_num_frames,
                max_seq_len=max_seq_len,
                kv_cache=eval_cfg.get("use_cache", True),
                use_cache=videomme.get("use_cache", None),
                verbose=bool(videomme.get("verbose", verbose)),
            )

        # The Gemma4 tokenizer adds BOS only through its chat template, so the
        # raw-text lm_eval benchmarks below must prepend it explicitly.
        if should_run_mapping_evaluation(eval_cfg, "mmlu"):
            mmlu = get_mapping_evaluation_config(eval_cfg, "mmlu")
            evaluate_and_print_mmlu(
                model=ctx.model,
                tokenizer=ctx.processor.tokenizer,
                subjects=mmlu.get("subjects") or ["mmlu"],
                device=str(ctx.device),
                n_shots=int(mmlu.get("n_shots", 5)),
                n_samples=int(mmlu.get("n_samples", -1)),
                batch_size=int(mmlu.get("batch_size", 1)),
                max_seq_len=max_seq_len,
                prepend_bos=True,
            )

        if should_run_mapping_evaluation(eval_cfg, "hellaswag"):
            hellaswag = get_mapping_evaluation_config(eval_cfg, "hellaswag")
            evaluate_and_print_hellaswag(
                model=ctx.model,
                tokenizer=ctx.processor.tokenizer,
                device=str(ctx.device),
                n_shots=int(hellaswag.get("n_shots", 10)),
                n_samples=int(hellaswag.get("n_samples", -1)),
                batch_size=int(hellaswag.get("batch_size", 1)),
                max_seq_len=max_seq_len,
                prepend_bos=True,
            )

        run_mmmu_evaluation(
            eval_cfg=eval_cfg,
            model=ctx.model,
            processor=ctx.processor,
            device=str(ctx.device),
            max_seq_len=max_seq_len,
            verbose=verbose,
        )

        if should_run_mapping_evaluation(eval_cfg, "ppl"):
            ppl_cfg = get_mapping_evaluation_config(eval_cfg, "ppl")
            ppl_mode = str(ppl_cfg.get("mode", "raw")).lower()

            valid_ppl_modes = {"raw", "chat-prefix"}
            if ppl_mode not in valid_ppl_modes:
                raise ValueError(
                    f"Unsupported ppl mode: {ppl_mode!r}. "
                    f"Must be one of {sorted(valid_ppl_modes)}."
                )

            eval_fn = (
                evaluate_vlm_text_ppl_chat_prefix
                if ppl_mode == "chat-prefix"
                else evaluate_vlm_text_ppl
            )
            ppl_value = eval_fn(
                model=ctx.model,
                processor=ctx.processor,
                dataset_name=ppl_cfg.get("dataset", "wikitext2"),
                split=ppl_cfg.get("split", "test"),
                device=str(ctx.device),
                stride=int(ppl_cfg.get("stride", 512)),
                max_seq_len=resolve_ppl_max_seq_len(
                    ppl_cfg, evaluation_max_seq_len=max_seq_len
                ),
                show_progress=show_progress,
            )
            print(
                f"\nPPL[{ppl_mode}]"
                f"({ppl_cfg.get('dataset', 'wikitext2')}): {ppl_value:.2f}"
            )

        if should_run_mapping_evaluation(eval_cfg, "cached_nll"):
            self._evaluate_cached_nll(ctx, max_seq_len=max_seq_len)

    def _evaluate_cached_nll(self, ctx: RecipeContext, *, max_seq_len: int) -> None:
        """Score held-out chunks through real prefill and cached decode."""
        eval_cfg = ctx.cfg.get("evaluation", {})
        cfg = get_mapping_evaluation_config(eval_cfg, "cached_nll")
        mode = str(cfg.get("mode", "chat-prefix")).lower()
        if mode not in {"raw", "chat-prefix"}:
            raise ValueError(
                f"Unsupported cached_nll mode: {mode!r}. Must be 'raw' or 'chat-prefix'."
            )
        protocol = CachedNLLProtocol(
            prefix_tokens=int(cfg.get("prefix_tokens", 512)),
            target_tokens=int(cfg.get("target_tokens", 256)),
            n_chunks=int(cfg.get("n_chunks", 16)),
            start_offset=int(cfg.get("start_offset", 0)),
            chat_prefix=mode == "chat-prefix",
        )
        # The helper checks H + P + T <= max_seq_len with the actual chat-prefix
        # token count before the first forward; no separate P + T check here.
        results = evaluate_text_cached_nll(
            model=ctx.model,
            processor_or_tokenizer=ctx.processor,
            dataset_name=str(cfg.get("dataset", "wikitext2")),
            split=str(cfg.get("split", "test")),
            protocol=protocol,
            device=str(ctx.device),
            max_seq_len=int(max_seq_len),
            show_progress=bool(ctx.cfg.get("runtime", {}).get("show_progress", True)),
        )
        print_cached_nll_results(results)
        ctx.artifacts["cached_nll"] = results
        output_json = cfg.get("output_json")
        if output_json:
            import json

            path = Path(str(output_json))
            path.parent.mkdir(parents=True, exist_ok=True)
            # Exclusive creation: FP and each quantized variant get their own file.
            with path.open("x", encoding="utf-8") as handle:
                json.dump(results, handle, indent=2, sort_keys=True)
            print(f"Saved cached NLL results to {path.resolve()}")

    def export(self, ctx: RecipeContext) -> None:
        """Export configured Gemma4 E2B/E4B artifacts."""
        export_cfg = ctx.cfg.get("export", {})
        if not export_cfg.get("enabled", False):
            return

        finalize_compatibility = resolve_gemma4_finalize_compatibility(
            export_cfg.get("finalize_compatibility", "strict"),
            field_name="export.finalize_compatibility",
        )
        # The standalone export command saves this resolved configuration after
        # artifact generation, including defaults omitted from older recipes.
        export_cfg["finalize_compatibility"] = finalize_compatibility.value
        output_dir = Path(export_cfg.get("output_dir", "./out/gemma4"))
        artifacts = set(export_cfg.get("artifacts", []))
        if "ptq_checkpoint" in artifacts or "checkpoint" in artifacts:
            save_checkpoint(ctx.require_model(), output_dir)

        if "circle_per_layer" in artifacts:
            max_seq_len = resolve_export_max_seq_len(ctx)
            model_args = ctx.cfg.get("model_args", {})
            if not isinstance(model_args, Mapping):
                raise TypeError("model_args must be a mapping for Gemma4 export.")

            vision_export_cfg = export_cfg.get("vision", {})
            if vision_export_cfg is None:
                vision_export_cfg = {}
            if not isinstance(vision_export_cfg, Mapping):
                raise TypeError("export.vision must be a mapping for Gemma4 export.")

            export_gemma4_per_layer(
                q_model=ctx.require_model(),
                max_seq_len=max_seq_len,
                output_dir=output_dir,
                model_args=model_args,
                prefill_decode=bool(export_cfg.get("prefill_decode", True)),
                decode_kv_policy=export_cfg.get(
                    "decode_kv_policy", "compact_sliding_v1"
                ),
                strict=bool(export_cfg.get("strict", False)),
                spatial_pooling=vision_export_cfg.get("spatial_pooling", True),
                vision_granularity=str(
                    vision_export_cfg.get("granularity", "monolithic")
                ),
                ple_embedding_format=str(
                    export_cfg.get("ple_embedding_format", "auto")
                ),
                ple_prefill_split=export_cfg.get("ple_prefill_split", False),
                finalize_compatibility=finalize_compatibility,
                compile_config=resolve_compile_config(export_cfg),
            )
