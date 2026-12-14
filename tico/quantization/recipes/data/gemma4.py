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

"""Explicit fixed-image Gemma4 preprocessing for deployment inputs."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Callable

import torch

from tico.quantization.wrapq.wrappers.gemma4.static_vision_profile import (
    Gemma4StaticVisionProfile,
)


@contextmanager
def fixed_gemma4_image_processor_size(
    processor: Any,
    image_size: tuple[int, int] | None,
) -> Iterator[Callable[[Any], Any] | None]:
    """Use #1191's RGB/PIL resize, retaining HF normalization and patchification.

    HF's adaptive resize uses patch budgets rather than ``size``. Suspend it
    only while processing fixed images, restoring its state even on failure.
    """
    if image_size is None:
        yield None
        return

    from PIL import Image
    from transformers.image_transforms import convert_to_rgb

    image_processor = getattr(processor, "image_processor", None)
    if image_processor is None:
        raise ValueError(
            "Static Gemma4 preprocessing requires processor.image_processor."
        )
    height, width = image_size
    resample = getattr(image_processor, "resample", Image.Resampling.BICUBIC)
    defaults = getattr(
        getattr(processor, "valid_processor_kwargs", None), "_defaults", {}
    )
    do_convert_rgb = defaults.get("images_kwargs", {}).get(
        "do_convert_rgb", getattr(image_processor, "do_convert_rgb", False)
    )

    def resize_image(image):
        if not isinstance(image, Image.Image):
            raise TypeError(
                "Static Gemma4 preprocessing requires PIL images before preprocessing."
            )
        if do_convert_rgb:
            image = convert_to_rgb(image)
        if image.size == (width, height):
            return image
        return image.resize((width, height), resample=resample)

    had_resize = hasattr(image_processor, "do_resize")
    original_resize = getattr(image_processor, "do_resize", None)
    image_processor.do_resize = False
    try:
        yield resize_image
    finally:
        if had_resize:
            image_processor.do_resize = original_resize
        else:
            delattr(image_processor, "do_resize")


class Gemma4StaticProcessor:
    """Prepare fixed deployment images without changing native HF processing.

    Ordinary eager evaluation uses the original processor. This adapter is only
    for callers explicitly preparing fixed-geometry image inputs, including the
    deployment runtime. ``compact=False`` retains padded references for runtime
    verification. Video inputs retain the native HF video processor behavior.
    """

    _processor: Any
    static_vision_profile: Gemma4StaticVisionProfile
    _compact: bool

    def __init__(
        self,
        processor: Any,
        profile: Gemma4StaticVisionProfile,
        *,
        compact: bool = True,
    ):
        if isinstance(processor, Gemma4StaticProcessor):
            if processor.static_vision_profile != profile:
                raise ValueError("Conflicting Gemma4 static preprocessing profiles.")
            processor = processor._processor
        profile.validate_processor(processor)
        self._processor = processor
        self.static_vision_profile = profile
        self._compact = compact

    def __getattr__(self, name: str) -> Any:
        processor = self.__dict__.get("_processor")
        if processor is None:
            raise AttributeError(name)
        return getattr(processor, name)

    def _prepare_images(self, images, transform):
        if isinstance(images, (list, tuple)):
            return [self._prepare_images(image, transform) for image in images]
        return transform(images)

    def _finish(self, inputs):
        pixels = inputs.get("pixel_values")
        positions = inputs.get("image_position_ids")
        if pixels is None and positions is None:
            return inputs
        if not isinstance(pixels, torch.Tensor) or not isinstance(
            positions, torch.Tensor
        ):
            raise ValueError(
                "Static Gemma4 preprocessing requires return_tensors='pt'."
            )
        if (
            pixels.dim() != 3
            or positions.dim() != 3
            or pixels.shape[0] != positions.shape[0]
        ):
            raise ValueError(
                "Static Gemma4 preprocessing requires matching image and position batches."
            )
        pairs = [
            self.static_vision_profile.compact_inputs(
                pixels[i : i + 1], positions[i : i + 1]
            )
            for i in range(pixels.shape[0])
        ]
        counts = inputs.get("num_soft_tokens_per_image")
        expected_count = self.static_vision_profile.num_visual_tokens
        if counts is not None:
            counts = torch.as_tensor(counts).reshape(-1)
            if counts.numel() != len(pairs) or not bool(
                torch.all(counts == expected_count)
            ):
                raise ValueError(
                    f"Static Gemma4 requires {expected_count} visual tokens per image."
                )
        token_id = getattr(self._processor, "image_token_id", None)
        input_ids = inputs.get("input_ids")
        if token_id is not None and isinstance(input_ids, torch.Tensor):
            expected_total = len(pairs) * expected_count
            if int((input_ids == token_id).sum()) != expected_total:
                raise ValueError(
                    f"Static Gemma4 image placeholder count must be {expected_total}; do not truncate multimodal inputs."
                )
        if self._compact:
            inputs["pixel_values"] = torch.cat([pair[0] for pair in pairs], dim=0)
            inputs["image_position_ids"] = torch.cat([pair[1] for pair in pairs], dim=0)
        return inputs

    def __call__(self, *args, **kwargs):
        images = args[0] if args else kwargs.get("images")
        if images is None:
            return self._processor(*args, **kwargs)
        profile = self.static_vision_profile
        with fixed_gemma4_image_processor_size(
            self._processor, (profile.image_height, profile.image_width)
        ) as transform:
            assert transform is not None
            prepared = self._prepare_images(images, transform)
            if args:
                args = (prepared, *args[1:])
            else:
                kwargs["images"] = prepared
            return self._finish(self._processor(*args, **kwargs))

    def apply_chat_template(self, conversation, **kwargs):
        if not kwargs.get("tokenize", False):
            return self._processor.apply_chat_template(conversation, **kwargs)
        profile = self.static_vision_profile
        with fixed_gemma4_image_processor_size(
            self._processor, (profile.image_height, profile.image_width)
        ) as transform:
            assert transform is not None

            def prepare(value):
                if isinstance(value, dict):
                    return {
                        key: (
                            self._prepare_images(item, transform)
                            if key == "image"
                            else prepare(item)
                        )
                        for key, item in value.items()
                    }
                if isinstance(value, (list, tuple)):
                    return [prepare(item) for item in value]
                return value

            inputs = self._processor.apply_chat_template(
                prepare(conversation), **kwargs
            )
            if hasattr(inputs, "get"):
                return self._finish(inputs)
            return inputs
