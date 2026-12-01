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

import importlib
import json
import os
import random
import re
import string
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, TypedDict

import torch
from datasets import Dataset, IterableDataset, load_dataset

from tico.quantization.evaluation.vlm_generation_utils import (
    record_generation_inputs,
    record_generation_output,
    resolve_generation_input_budget,
)
from tico.quantization.recipes.data.dataset_usage import (
    CALIBRATION_ROLE,
    resolve_dataset_usage,
    validate_single_dataset_usage,
)


@dataclass
class CalibFilterConfig:
    """Configuration for per-class calibration sample filtering.

    When ``n_per_class > 0``, the dataset is loaded in non-streaming mode and
    filtered to select up to ``n_per_class`` samples per class (as determined
    by ``filter_field``, default ``image_classes``), instead of taking the
    first ``n_samples``.  Only selected rows are materialized (decoded).

    Attributes:
        n_per_class: Maximum number of samples to keep per class.  When ``0``
            or negative, filtering is disabled.
        classes: Optional list of class names to include.  If ``None``, all
            classes found in the data are used.
        max_classes: Optional cap on the total number of classes when
            ``classes`` is ``None``.  The most frequent classes are kept.
        distinct_images: If ``True``, each unique image (by ``image_id``)
            appears at most once in the calibration set.
        filter_field: Name of the dataset field that holds the list of
            classes for each example.  Defaults to ``"image_classes"``.
        question_ids: Optional explicit list of ``question_id`` values.  When
            provided, exactly the rows whose ``question_id`` is in this list
            are selected (ids missing from the dataset are skipped with a
            warning; if none of the pinned ids match any row, a ``ValueError``
            is raised).  The pin fully defines the selection, so class quotas
            (``n_per_class``, ``max_classes``) and image deduplication
            (``distinct_images``) are bypassed for the pinned rows and can
            never silently drop one; combining ``classes`` with the pin
            raises a configuration error.  Id matching tolerates int/str
            formatting (pinned ``7`` also matches a stored ``"007"``).  Activates the filter path
            even when ``n_per_class`` is ``0``.
        verbose: When ``True``, print progress information about discovered
                    classes, selected samples, and per-class counts.  Defaults to
                    ``False`` (silent).
    """

    n_per_class: int = 0
    classes: Optional[List[str]] = None
    max_classes: Optional[int] = None
    distinct_images: bool = True
    filter_field: str = "image_classes"
    question_ids: Optional[List[Any]] = None
    verbose: bool = False

    @property
    def is_active(self) -> bool:
        """Return ``True`` when class filtering should be applied."""
        return self.n_per_class > 0 or bool(self.question_ids)


def normalize_answer(s: str) -> str:
    """
    Normalize an answer string for more stable exact-match evaluation.

    The normalization intentionally removes superficial formatting differences
    that should not count as semantic mismatches.

    Applied steps:
    - lowercase conversion
    - replacement of some separators with spaces
    - punctuation removal
    - article removal ("a", "an", "the")
    - whitespace collapsing

    Args:
        s: Raw answer string.

    Returns:
        A normalized answer string.
    """
    s = s.lower().strip()

    # Treat some punctuation as word separators
    s = s.replace("-", " ").replace("/", " ")

    # Remove punctuation
    s = "".join(ch for ch in s if ch not in string.punctuation)

    # Remove articles
    s = re.sub(r"\b(a|an|the)\b", " ", s)

    # Collapse whitespace
    s = " ".join(s.split())
    return s


def exact_match(pred: str, golds: List[str]) -> Tuple[bool, Optional[str]]:
    """
    Check whether a prediction matches any gold answer after normalization.

    Args:
        pred: Model prediction.
        golds: List of reference answers.

    Returns:
        A tuple of:
        - whether an exact match was found
        - the matched gold answer, or ``None`` if no match was found
    """
    pred_norm = normalize_answer(pred)
    for gold in golds:
        if pred_norm == normalize_answer(gold):
            return True, gold
    return False, None


def _extract_golds(answers: Any) -> List[str]:
    """
    Convert dataset-specific answer fields into a list of strings.

    Supported input patterns include:
    - None
    - a dictionary with an "answer" field
    - a list of dictionaries each containing "answer"
    - a list of plain values
    - a single scalar value

    Args:
        answers: Raw answer field from a dataset example.

    Returns:
        A list of answer strings.
    """
    if answers is None:
        return []

    if isinstance(answers, dict) and "answer" in answers:
        return [str(a) for a in answers["answer"]]

    if isinstance(answers, list):
        if answers and isinstance(answers[0], dict) and "answer" in answers[0]:
            return [str(a["answer"]) for a in answers]
        return [str(a) for a in answers]

    return [str(answers)]


# ============================================================
# Dataset adapters
# - Different VQA datasets expose answers in different formats
# - These adapters convert raw samples into a unified format:
#   { image, question, golds }
# ============================================================
def get_item_vqav2(ex: Dict[str, Any]) -> Dict[str, Any]:
    """
    Adapt a VQAv2-style sample to a common evaluation format.

    The returned schema is:

    `{"image": image, "question": question, "golds": gold_answers}`

    Args:
        ex: Raw dataset example.

    Returns:
        A normalized evaluation item.
    """
    return {
        "image": ex["image"],
        "question": ex.get("question", ""),
        "golds": _extract_golds(ex.get("answers")),
    }


def get_item_textvqa(ex: Dict[str, Any]) -> Dict[str, Any]:
    """
    Adapt a TextVQA-style sample to a common evaluation format.

    TextVQA is often more sensitive to OCR degradation than generic VQA tasks,
    but the unified output schema is the same as for other supported datasets.

    The ``image_classes`` field (a list of detected object class names per
    image) is also carried through so that downstream calibration code can
    filter samples by class.

    Args:
        ex: Raw dataset example.

    Returns:
        A normalized evaluation item.
    """
    return {
        "image": ex["image"],
        "question": ex.get("question", ""),
        "golds": _extract_golds(ex.get("answers")),
        "image_classes": ex.get("image_classes", []),
    }


def get_item_coco(ex: dict[str, Any]) -> dict[str, Any]:
    """
    Adapt a COCO Captioning-style sample to a common evaluation format.

    COCO Captioning differs from VQA datasets:
    - There is no question; the task is to describe the image.
    - Each image has multiple reference captions (typically 5).

    The returned schema is:

    `{"image": image, "question": question, "golds": gold_answers}`

    Args:
        ex: Raw dataset example.

    Returns:
        A normalized evaluation item.
    """
    return {
        "image": ex["image"],
        "question": ex["question"],
        "id": ex["id"],
        "image_id": ex["question_id"],
        "file_name": ex["file_name"],
        "golds": ex["answer"],
    }


def get_item_llava_bench_in_the_wild(ex: dict[str, Any]) -> dict[str, Any]:
    return {
        "image": ex["image"],
        "question": ex["question"],
        "id": ex["question_id"],
        "image_id": ex["question_id"],  # unique evaluation key
        "file_name": ex["image_id"],  # original image filename
        "golds": [ex["gpt_answer"]],
    }


def get_item_wikitext2(ex: dict[str, Any]) -> dict[str, Any]:
    """
    Adapt a Wikitext2 sample to a common format for text-only calibration.

    The returned schema is:

    `{"text": text}`

    Args:
        ex: Raw dataset example.

    Returns:
        A normalized text item.
    """
    return {"text": ex.get("text", "")}


def get_item_alpaca(ex: dict[str, Any]) -> dict[str, Any]:
    """
    Adapt an Alpaca-style sample to a common format for text-only calibration.

    Alpaca format has "instruction", "input", and "output" fields.
    The instruction and input are combined for the text.

    The returned schema is:

    `{"text": text}`

    Args:
        ex: Raw dataset example.

    Returns:
        A normalized text item.
    """
    instruction = ex.get("instruction", "")
    input_text = ex.get("input", "")
    if input_text:
        text = f"{instruction}\n{input_text}"
    else:
        text = instruction
    return {"text": text}


def get_item_mmlu_calib(ex: dict[str, Any]) -> dict[str, Any]:
    """Render an MMLU calibration sample without the benchmark target."""
    question = str(ex.get("question", ""))
    choices = ex.get("choices") or []

    lines = [question]
    for index, choice in enumerate(choices):
        label = chr(ord("A") + index)
        lines.append(f"{label}. {choice}")

    return {"text": "\n".join(lines)}


def get_item_mmmu_calib(ex: dict[str, Any]) -> dict[str, Any]:
    """
    Adapt an MMMU/MMMU_Pro sample for VLM calibration.

    MMMU samples may contain multiple images (image_1, image_2, ...).
    Only single-image samples are used; multi-image samples are skipped
    by returning ``None`` for the image field, which the caller filters out.

    The returned schema is:

    `{"image": image, "question": question, "golds": gold_answers}`

    Args:
        ex: Raw dataset example.

    Returns:
        A normalized calibration item.
    """
    # Skip multi-image samples
    if ex.get("image_2") is not None:
        return {"image": None, "question": "", "golds": []}

    image = ex.get("image_1") or ex.get("image")
    question = ex.get("question", "")
    answer = ex.get("answer", "")
    golds = [str(answer)] if answer else []

    return {
        "image": image,
        "question": question,
        "golds": golds,
    }


DATASETS: dict[str, dict[str, Any]] = {
    "vqav2": {
        "default_split": "validation",
        "adapter": get_item_vqav2,
        "candidates": ["lmms-lab/VQAv2-FewShot"],
        "config": "full",
        "is_text_only": False,
    },
    "textvqa": {
        "default_split": "validation",
        "adapter": get_item_textvqa,
        "candidates": ["textvqa", "HuggingFaceM4/TextVQA", "lmms-lab/textvqa"],
        "is_text_only": False,
    },
    "coco": {
        "default_split": "val",
        "adapter": get_item_coco,
        "candidates": [
            "lmms-lab/COCO-Caption2017",
        ],
        "is_text_only": False,
    },
    "llava_bench": {
        "default_split": "train",
        "adapter": get_item_llava_bench_in_the_wild,
        "candidates": [
            "lmms-lab/llava-bench-in-the-wild",
        ],
    },
    "wikitext2": {
        "default_split": "test",
        "adapter": get_item_wikitext2,
        "candidates": ["Salesforce/wikitext"],
        "config": "wikitext-2-raw-v1",
        "is_text_only": True,
    },
    "alpaca": {
        "default_split": "train",
        "adapter": get_item_alpaca,
        "candidates": ["tatsu-lab/alpaca"],
        "is_text_only": True,
    },
    "mmlu": {
        "default_split": "auxiliary_train",
        "adapter": get_item_mmlu_calib,
        "candidates": ["cais/mmlu"],
        "config": "all",
        "is_text_only": True,
    },
    "mmmu_pro_vision": {
        "default_split": "test",
        "adapter": get_item_mmmu_calib,
        "candidates": ["MMMU/MMMU_Pro"],
        "config": "vision",
        "is_text_only": False,
    },
}


def build_messages(question: str) -> List[Dict[str, Any]]:
    """
    Build a chat-style multimodal message payload for a VLM prompt.

    The prompt includes:
    - one image placeholder
    - one text instruction containing the question
    - a short instruction asking for only the final answer

    Args:
        question: User question associated with the image.

    Returns:
        A list of chat-format messages compatible with processor chat templates.
    """
    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {
                    "type": "text",
                    "text": (
                        f"{question}\n"
                        "Return ONLY the final answer with no extra words."
                    ),
                },
            ],
        }
    ]


def build_prompt(processor, question: str) -> str:
    """
    Render a text prompt from a multimodal chat template.

    Args:
        processor: Hugging Face processor with `apply_chat_template` support.
        question: User question associated with the image.

    Returns:
        A rendered prompt string containing image placeholder tokens.
    """
    messages = build_messages(question)
    return processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def _coerce_int_attr(value: Any, default: int) -> int:
    """Convert scalar or one-element processor attributes to an integer."""
    if value is None:
        return default
    if isinstance(value, (list, tuple)):
        if not value:
            return default
        return int(value[0])
    return int(value)


def _processor_vision_factor(processor: Any) -> int:
    """Return the pixel stride of one merged visual token step.

    For Qwen3-VL the vision factor is ``patch_size × merge_size`` (default
    ``16 × 2 = 32``). Each visual token covers a ``vision_factor ×
    vision_factor`` pixel region, so ``tokens = pixels / vision_factor²``.
    """
    image_processor = getattr(processor, "image_processor", None)
    patch_size = _coerce_int_attr(getattr(image_processor, "patch_size", None), 16)
    merge_size = _coerce_int_attr(getattr(image_processor, "merge_size", None), 2)
    return max(1, patch_size * merge_size)


def _supports_qwen_style_pixel_budget(processor: Any) -> bool:
    """Return whether the image processor accepts Qwen-style pixel budgets."""
    image_processor = getattr(processor, "image_processor", None)
    valid_kwargs = getattr(image_processor, "valid_kwargs", None)
    annotations = getattr(valid_kwargs, "__annotations__", {}) or {}
    return (
        "max_pixels" in annotations
        and "min_pixels" in annotations
        and getattr(image_processor, "merge_size", None) is not None
    )


def _processor_size_value(processor: Any, key: str) -> Any:
    """Read one value from a dict-like or attribute-based processor size."""
    image_processor = getattr(processor, "image_processor", None)
    size = getattr(image_processor, "size", None)
    if isinstance(size, dict):
        return size.get(key)
    return getattr(size, key, None)


def _processor_min_pixels(processor: Any, default: int) -> int:
    """Return the processor's configured minimum image area."""
    image_processor = getattr(processor, "image_processor", None)
    value = getattr(image_processor, "min_pixels", None)
    if value is None:
        value = _processor_size_value(processor, "shortest_edge")
    return max(1, _coerce_int_attr(value, default))


def _processor_max_pixels(processor: Any, default: int) -> int:
    """Return the processor's configured maximum image area."""
    image_processor = getattr(processor, "image_processor", None)
    value = getattr(image_processor, "max_pixels", None)
    if value is None:
        value = _processor_size_value(processor, "longest_edge")
    return max(1, _coerce_int_attr(value, default))


def _prompt_non_visual_token_count(processor: Any, prompt: str) -> int:
    """Count tokens left after one-token image placeholders are expanded."""
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise ValueError("Processor must expose a tokenizer to compute image budget.")

    encoded = tokenizer(prompt)
    try:
        input_ids = encoded["input_ids"]
    except (KeyError, TypeError):
        input_ids = encoded.input_ids

    if hasattr(input_ids, "tolist"):
        input_ids = input_ids.tolist()
    if input_ids and isinstance(input_ids[0], (list, tuple)):
        if len(input_ids) != 1:
            raise ValueError("Image budget computation expects a single prompt.")
        input_ids = input_ids[0]

    image_token_id = getattr(processor, "image_token_id", None)
    if image_token_id is None:
        image_token = getattr(processor, "image_token", None)
        if image_token is not None and hasattr(tokenizer, "convert_tokens_to_ids"):
            image_token_id = tokenizer.convert_tokens_to_ids(image_token)
    if image_token_id is None:
        raise ValueError("Processor does not expose an image placeholder token ID.")

    image_token_count = sum(
        int(token_id) == int(image_token_id) for token_id in input_ids
    )
    if image_token_count <= 0:
        raise ValueError(
            "Rendered prompt does not contain an image placeholder token; "
            "cannot compute image budget."
        )
    return len(input_ids) - image_token_count


def _compute_image_max_pixels_for_budget(
    *,
    max_seq_len: int,
    processor: Any,
    prompt: str,
) -> tuple[int, int]:
    """Compute a Qwen-style image budget from the actual prompt length.

    Args:
        max_seq_len: Maximum allowed processed sequence length.
        processor: Hugging Face processor with a Qwen-style image processor.
        prompt: Rendered prompt before image placeholder expansion.

    Returns:
        A ``(max_pixels, min_pixels)`` tuple to pass to the processor.
    """
    vision_factor = _processor_vision_factor(processor)
    non_visual_tokens = _prompt_non_visual_token_count(processor, prompt)
    visual_budget = max_seq_len - non_visual_tokens
    if visual_budget <= 0:
        raise ValueError(
            "Not enough context budget for image: "
            f"max_seq_len={max_seq_len}, "
            f"non_visual_tokens={non_visual_tokens}, "
            f"visual_budget={visual_budget}."
        )

    budget_max_pixels = visual_budget * vision_factor * vision_factor
    max_pixels = min(
        budget_max_pixels,
        _processor_max_pixels(processor, budget_max_pixels),
    )
    min_pixels = min(
        _processor_min_pixels(processor, vision_factor * vision_factor),
        max_pixels,
    )
    return max_pixels, min_pixels


def _input_sequence_length(inputs: Any) -> Optional[int]:
    """Return the sequence length of a processor output when available."""
    try:
        input_ids = inputs["input_ids"]
    except (KeyError, TypeError):
        input_ids = getattr(inputs, "input_ids", None)
    if input_ids is None:
        return None

    shape = getattr(input_ids, "shape", None)
    if shape is not None:
        try:
            if len(shape) > 0:
                return int(shape[-1])
        except TypeError:
            pass

    if hasattr(input_ids, "tolist"):
        input_ids = input_ids.tolist()
    if not input_ids:
        return 0
    if isinstance(input_ids[0], (list, tuple)):
        return len(input_ids[0])
    return len(input_ids)


def _validate_input_sequence_length(
    inputs: Any,
    *,
    max_seq_len: Optional[int],
    processor: Any,
) -> None:
    """Validate the final processor output against the sequence budget."""
    if max_seq_len is None or max_seq_len <= 0:
        return

    sequence_length = _input_sequence_length(inputs)
    if sequence_length is not None and sequence_length > max_seq_len:
        raise ValueError(
            "Processed sequence exceeds the configured context budget: "
            f"sequence_length={sequence_length}, max_seq_len={max_seq_len}, "
            f"processor={type(processor).__name__}. "
            "Reduce the prompt length or configure a smaller model-specific "
            "visual budget."
        )


def _build_processor_inputs(
    *,
    processor: Any,
    prompt: str,
    image: Any,
    return_tensors: str,
    max_seq_len: Optional[int],
):
    """Build inputs with processor-specific visual budgeting and validation."""
    processor_kwargs: Dict[str, Any] = {
        "text": prompt,
        "images": image,
        "return_tensors": return_tensors,
    }

    if image is not None:
        # Tokenizer truncation is unsafe after multimodal placeholder expansion.
        # Only pass pixel kwargs to processors that explicitly support them.
        if (
            max_seq_len is not None
            and max_seq_len > 0
            and _supports_qwen_style_pixel_budget(processor)
        ):
            image_max_pixels, image_min_pixels = _compute_image_max_pixels_for_budget(
                max_seq_len=max_seq_len,
                processor=processor,
                prompt=prompt,
            )
            processor_kwargs["max_pixels"] = int(image_max_pixels)
            processor_kwargs["min_pixels"] = int(image_min_pixels)
    elif max_seq_len is not None and max_seq_len > 0:
        processor_kwargs["truncation"] = True
        processor_kwargs["max_length"] = max_seq_len

    inputs = processor(**processor_kwargs)
    _validate_input_sequence_length(
        inputs,
        max_seq_len=max_seq_len,
        processor=processor,
    )
    return inputs


def _generation_input_max_seq_len(
    max_seq_len: Optional[int],
    max_new_tokens: int,
    input_max_seq_len: Optional[int] = None,
) -> Optional[int]:
    """Reserve output space, or validate an explicitly fixed input cap."""
    return resolve_generation_input_budget(
        max_seq_len, max_new_tokens, input_max_seq_len
    )


def build_vlm_inputs(
    processor,
    image,
    question: str,
    return_tensors: str = "pt",
    max_seq_len: Optional[int] = None,
):
    """
    Build processor inputs for a single image-question example.

    Args:
        processor: Hugging Face multimodal processor.
        image: Input image object accepted by the processor.
        question: User question associated with the image.
        return_tensors: Tensor format requested from the processor.
        max_seq_len: Optional maximum processed sequence length. Qwen-style
            processors use it to compute an image pixel budget; other
            processors retain their model-specific visual settings. The final
            sequence length is always validated when ``input_ids`` are present.

    Returns:
        A processor output object containing model-ready multimodal inputs.
    """
    prompt = build_prompt(processor, question)
    return _build_processor_inputs(
        processor=processor,
        prompt=prompt,
        image=image,
        return_tensors=return_tensors,
        max_seq_len=max_seq_len,
    )


def move_inputs_to_device(inputs, device: str | torch.device):
    """
    Move tensor-valued processor inputs to the target device in-place.

    Non-tensor entries are preserved unchanged.

    Args:
        inputs: Mapping-like processor outputs.
        device: Target device.

    Returns:
        The same input container with tensor values moved to the target device.
    """
    for key, value in list(inputs.items()):
        if torch.is_tensor(value):
            inputs[key] = value.to(device)
    return inputs


@torch.no_grad()
def generate_answer(
    model,
    processor,
    image,
    question: str,
    device: str | torch.device,
    max_new_tokens: int = 16,
    temperature: float = 0.0,
    max_seq_len: Optional[int] = None,
    *,
    input_max_seq_len: int | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> str:
    """
    Generate an answer for a single image-question example.

    Args:
        model: Vision-language generation model.
        processor: Matching processor for the model.
        image: Input image.
        question: Text question for the image.
        device: Device on which generation should run.
        max_new_tokens: Maximum number of generated tokens.
        temperature: Sampling temperature. Greedy decoding is used when this
                     value is less than or equal to zero.
        max_seq_len: Optional total input-plus-output sequence budget.
        input_max_seq_len: Optional fixed input cap; must fit with the output
            budget inside max_seq_len. None preserves automatic budgeting.
        diagnostics: Optional caller-owned dict populated with input tensor
            hashes, generated token IDs, observed length and EOS information.
            No diagnostic tensor copies are made when this is None.

    Returns:
        The decoded model answer string.
    """
    effective_input_max_seq_len = _generation_input_max_seq_len(
        max_seq_len, max_new_tokens, input_max_seq_len
    )
    inputs = build_vlm_inputs(
        processor=processor,
        image=image,
        question=question,
        return_tensors="pt",
        max_seq_len=effective_input_max_seq_len,
    )
    record_generation_inputs(
        diagnostics, inputs, input_max_seq_len=effective_input_max_seq_len
    )
    inputs = move_inputs_to_device(inputs, device)

    # Generate kwargs
    do_sample = temperature > 0.0
    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature

    out_ids = model.generate(**inputs, **gen_kwargs)
    out_ids = getattr(out_ids, "sequences", out_ids)

    input_len = inputs["input_ids"].shape[1]
    gen_ids = out_ids[0, input_len:]
    record_generation_output(
        diagnostics, gen_ids, model=model, max_new_tokens=max_new_tokens
    )

    return processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


@torch.no_grad()
def generate_image_only_answer(
    model,
    processor,
    image,
    device: str | torch.device,
    question: str | None = None,
    max_new_tokens: int = 16,
    temperature: float = 0.0,
    max_seq_len: int | None = None,
    *,
    input_max_seq_len: int | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> str:
    """
    Generate an answer from the image only.

    Args:
        model: Vision-language generation model.
        processor: Matching processor for the model.
        image: Input image.
        question: Optional text question.
        device: Device on which generation should run.
        max_new_tokens: Maximum number of generated tokens.
        temperature: Sampling temperature. Greedy decoding is used when this
                     value is less than or equal to zero.
        max_seq_len: Optional total input-plus-output sequence budget.
        input_max_seq_len: Optional fixed input cap; must fit with the output
            budget inside max_seq_len. None preserves automatic budgeting.
        diagnostics: Optional caller-owned dict populated with input tensor
            hashes, generated token IDs, observed length and EOS information.
            No diagnostic tensor copies are made when this is None.

    Returns:
        The decoded model answer string.
    """
    content: list = [{"type": "image"}]

    if question is not None:
        content.append(
            {
                "type": "text",
                "text": question,
            }
        )

    messages = [
        {
            "role": "user",
            "content": content,
        }
    ]

    prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    effective_input_max_seq_len = _generation_input_max_seq_len(
        max_seq_len, max_new_tokens, input_max_seq_len
    )
    inputs = _build_processor_inputs(
        processor=processor,
        prompt=prompt,
        image=image,
        return_tensors="pt",
        max_seq_len=effective_input_max_seq_len,
    )
    record_generation_inputs(
        diagnostics, inputs, input_max_seq_len=effective_input_max_seq_len
    )
    inputs = move_inputs_to_device(inputs, device)

    do_sample = temperature > 0.0
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature

    out_ids = model.generate(**inputs, **gen_kwargs)
    out_ids = getattr(out_ids, "sequences", out_ids)
    input_len = inputs["input_ids"].shape[1]
    gen_ids = out_ids[0, input_len:]
    record_generation_output(
        diagnostics, gen_ids, model=model, max_new_tokens=max_new_tokens
    )

    return processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


class CocoResult(TypedDict):
    image_id: str
    caption: str


class CocoAnnotation(TypedDict):
    id: int
    image_id: str
    caption: str


class CocoImage(TypedDict):
    id: str
    file_name: str


# ============================================================
# Metric computation functions
# - Each function computes a specific captioning metric
# - These can be used independently or via get_coco_scores_on_dataset
# ============================================================
def _get_required_coco_eval_modules(metrics: Iterable[str]) -> list[str]:
    """Return optional Python modules needed for requested COCO metrics."""
    modules = ["pycocotools.coco"]
    metric_modules = {
        "CIDEr": "pycocoevalcap.cider.cider",
        "METEOR": "pycocoevalcap.meteor.meteor",
        "ROUGE_L": "pycocoevalcap.rouge.rouge",
    }

    for metric in metrics:
        if metric.startswith("Bleu_"):
            modules.append("pycocoevalcap.bleu.bleu")
        elif metric in metric_modules:
            modules.append(metric_modules[metric])

    return list(dict.fromkeys(modules))


def _require_coco_eval_dependencies(metrics: Iterable[str]) -> None:
    """
    Validate optional COCO evaluation dependencies before running inference.

    COCO scoring is executed after all samples have been generated. Importing
    the optional evaluation modules up front lets a missing dependency fail fast
    before expensive benchmark samples are processed.
    """
    missing: list[str] = []
    first_error: ImportError | None = None

    for module_name in _get_required_coco_eval_modules(metrics):
        try:
            importlib.import_module(module_name)
        except ImportError as exc:
            if first_error is None:
                first_error = exc
            missing.append(f"{module_name}: {exc}")

    if missing:
        missing_lines = "\n".join(f"- {item}" for item in missing)
        raise RuntimeError(
            "COCO evaluation dependencies are missing for the requested metrics. "
            "Install the optional COCO evaluation packages before running the "
            "benchmark, for example: "
            "`pip install pycocotools pycocoevalcap`.\n"
            f"Missing imports:\n{missing_lines}"
        ) from first_error


def compute_bleu_scores(
    ground_truths: dict[str, list[str]],
    predictions: dict[str, list[str]],
    bleu_metrics: list[str] = ["Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4"],
) -> dict[str, float]:
    """
    Compute BLEU scores (Bleu_1 through Bleu_4) for image captioning.

    Args:
        ground_truths: Dictionary mapping image_id to list of reference captions.
        predictions: Dictionary mapping image_id to list of predicted captions.
        bleu_metrics: List of BLEU metrics to compute. Supported: "Bleu_1", "Bleu_2",
                      "Bleu_3", "Bleu_4".

    Returns:
        Dictionary mapping metric names to scores.
    """
    from pycocoevalcap.bleu.bleu import Bleu

    bleu_scorer = Bleu(4)
    bleu_scores, _ = bleu_scorer.compute_score(ground_truths, predictions)
    bleu_map = {
        "Bleu_1": 0,
        "Bleu_2": 1,
        "Bleu_3": 2,
        "Bleu_4": 3,
    }
    result: dict[str, float] = {}
    for m in bleu_metrics:
        idx = bleu_map[m]
        result[m] = float(bleu_scores[idx])
    return result


def get_coco_scores_on_dataset(
    model,
    processor,
    dataset_name: str,
    ds: Iterable[dict[str, Any]],
    device: str | torch.device,
    max_new_tokens: int = 30,
    temperature: float = 0.0,
    max_seq_len: int | None = None,
    verbose: bool = True,
    log_first_n: int = 5,
    log_every_n: int = 50,
    metrics: list[str] = [
        "CIDEr",
        "Bleu_1",
        "Bleu_2",
        "Bleu_3",
        "Bleu_4",
    ],
) -> dict[str, float]:
    """
    Compute CIDEr, BLEU, and other captioning metrics on a dataset iterator.

    This function uses the pycocoevalcap package to compute standard captioning
    metrics including CIDEr, BLEU-1 through BLEU-4, METEOR, ROUGE-L.

    Args:
        model: Vision-language generation model.
        processor: Matching processor for the model.
        ds: Iterable dataset yielding raw examples.
        device: Device used for inference.
        max_new_tokens: Maximum number of generated tokens.
        temperature: Sampling temperature.
        max_seq_len: Optional maximum text sequence length.
        verbose: Whether to print sample predictions and progress logs.
        log_first_n: Number of early examples to print.
        log_every_n: Logging interval after the initial examples.
        metrics: List of metrics to compute. Supported values: "CIDEr", "Bleu_1",
                 "Bleu_2", "Bleu_3", "Bleu_4", "METEOR", "ROUGE_L".
                 Defaults to CIDEr and BLEU metrics.

    Returns:
        A dictionary mapping metric names to scores (e.g., "CIDEr", "Bleu_4").
    """
    # Validate metrics
    supported_metrics = {
        "CIDEr",
        "Bleu_1",
        "Bleu_2",
        "Bleu_3",
        "Bleu_4",
        "METEOR",
        "ROUGE_L",
    }
    for m in metrics:
        if m not in supported_metrics:
            raise ValueError(
                f"Unsupported metric '{m}'. Supported metrics: {supported_metrics}"
            )

    _require_coco_eval_dependencies(metrics)

    # Collect predictions and ground truth
    results: list[CocoResult] = []
    images: list[CocoImage] = []
    annotations: list[CocoAnnotation] = []

    if "coco" in dataset_name.lower():
        get_item = get_item_coco
    elif "llava_bench" in dataset_name.lower():
        get_item = get_item_llava_bench_in_the_wild
    else:
        raise ValueError(f"Invalid dataset_name={dataset_name}")

    total_count = 0
    skipped_count = 0
    annotation_id = 0
    for i, ex in enumerate(ds, 1):
        sample: dict[str, Any] = get_item(ex)

        image: Any = sample["image"]
        question: str = sample["question"]
        sample_id: int = sample["id"]
        image_id: str = sample["image_id"]
        file_name: str = sample["file_name"]
        gold_answers: list[str] = sample["golds"]

        total_count += 1
        try:
            pred = generate_answer(
                model=model,
                processor=processor,
                image=image,
                question=question,
                device=device,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                max_seq_len=max_seq_len,
            )
        except (ValueError, RuntimeError) as error:
            message = str(error).lower()
            if not any(
                marker in message
                for marker in (
                    "too long",
                    "max_position_embeddings",
                    "maximum context length",
                    "sequence length",
                    "truncation",
                )
            ):
                raise

            print("[WARNING] The prompt was too long. Skipping.")
            print(f"{type(error).__name__}: {error}")
            skipped_count += 1
            continue

        # Store result
        result: CocoResult = {"image_id": image_id, "caption": pred}
        results.append(result)

        # Store ground truth
        img: CocoImage = {"id": image_id, "file_name": file_name}
        images.append(img)

        for answer in gold_answers:
            annotation_id += 1
            annotation: CocoAnnotation = {
                "id": annotation_id,
                "image_id": image_id,
                "caption": answer,
            }
            annotations.append(annotation)

        should_log = verbose and (
            i <= log_first_n or (log_every_n > 0 and i % log_every_n == 0)
        )
        if should_log:
            print("id:", sample_id)
            print("image_id:", image_id)
            print("Q:", question)
            print("pred:", repr(pred))
            print("pred_norm:", repr(normalize_answer(pred)))
            print("golds[:10]:", [repr(x) for x in gold_answers[:10]])
            print("-" * 60)

    if not results:
        raise RuntimeError(
            "No evaluation results were collected. "
            "All samples may have been skipped due to prompt length errors."
        )
    assert images
    assert annotations

    # Create temporary files for COCO evaluation
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False
    ) as annotations_file:
        json.dump(
            {
                "images": images,
                "annotations": annotations,
            },
            annotations_file,
        )
        annotations_file.flush()
        annotation_path = annotations_file.name

    # Run COCO evaluation
    try:
        from pycocotools.coco import COCO

        coco = COCO(annotation_path)

        # Convert COCO objects to dictionaries expected by Cider and Bleu
        # Format: {image_id: [caption1, caption2, ...]}
        ground_truths: dict[str, list[str]] = {}
        ann_ids = coco.getAnnIds()
        anns = coco.loadAnns(ann_ids)
        for a in anns:
            img_id = str(a["image_id"])
            if img_id not in ground_truths:
                ground_truths[img_id] = []
            ground_truths[img_id].append(a["caption"])

        # Format: {image_id: [caption]}
        res: dict[str, list[str]] = {}
        for r in results:
            img_id = str(r["image_id"])
            res[img_id] = [r["caption"]]

        all_scores: dict[str, float] = {}
        all_scores["total_count"] = total_count
        all_scores["skipped_count"] = skipped_count

        # Compute CIDEr if needed
        if "CIDEr" in metrics:
            from pycocoevalcap.cider.cider import Cider

            cider_scorer = Cider()
            cider_score, _ = cider_scorer.compute_score(ground_truths, res)
            all_scores["CIDEr"] = float(cider_score)
            if verbose:
                print(f"CIDEr: {cider_score:.4f}")

        # Compute BLEU scores if needed
        bleu_metrics = [m for m in metrics if m.startswith("Bleu_")]
        if bleu_metrics:
            bleu_scores = compute_bleu_scores(
                ground_truths, res, bleu_metrics=bleu_metrics
            )
            all_scores.update(bleu_scores)
            if verbose:
                for m, score in bleu_scores.items():
                    print(f"{m}: {score:.4f}")

        # Compute METEOR if needed
        if "METEOR" in metrics:
            from pycocoevalcap.meteor.meteor import Meteor

            meteor_scorer = Meteor()
            meteor_score, _ = meteor_scorer.compute_score(ground_truths, res)
            all_scores["METEOR"] = float(meteor_score)
            if verbose:
                print(f"METEOR: {meteor_score:.4f}")

        # Compute ROUGE_L if needed
        if "ROUGE_L" in metrics:
            from pycocoevalcap.rouge.rouge import Rouge

            rouge_scorer = Rouge()
            rouge_score, _ = rouge_scorer.compute_score(ground_truths, res)
            all_scores["ROUGE_L"] = float(rouge_score)
            if verbose:
                print(f"ROUGE_L: {rouge_score:.4f}")

        return all_scores
    finally:
        os.unlink(annotation_path)


def get_accuracy_on_dataset(
    model,
    processor,
    ds: Iterable[Dict[str, Any]],
    adapter,
    device: str | torch.device,
    max_new_tokens: int = 16,
    temperature: float = 0.0,
    max_seq_len: Optional[int] = None,
    verbose: bool = True,
    log_first_n: int = 5,
    log_every_n: int = 50,
) -> Tuple[int, int]:
    """
    Compute exact-match accuracy on a dataset iterator.

    Args:
        model: Vision-language generation model.
        processor: Matching processor for the model.
        ds: Iterable dataset yielding raw examples.
        adapter: Function that converts raw examples into the common schema
            ``{"image", "question", "golds"}``.
        device: Device used for inference.
        max_new_tokens: Maximum number of generated tokens.
        temperature: Sampling temperature.
        max_seq_len: Optional maximum text sequence length.
        verbose: Whether to print sample predictions and progress logs.
        log_first_n: Number of early examples to print.
        log_every_n: Logging interval after the initial examples.

    Returns:
        A tuple of:
        - number of exact-match hits
        - total number of evaluated examples
    """
    em_cnt = 0
    total = 0

    for i, ex in enumerate(ds, 1):
        item = adapter(ex)

        pred = generate_answer(
            model=model,
            processor=processor,
            image=item["image"],
            question=item["question"],
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            max_seq_len=max_seq_len,
        )

        ok, hit = exact_match(pred, item["golds"])
        em_cnt += int(ok)
        total += 1

        should_log = verbose and (
            i <= log_first_n or (log_every_n > 0 and i % log_every_n == 0)
        )
        if should_log:
            print("Q:", item["question"])
            print("pred:", repr(pred))
            print("pred_norm:", repr(normalize_answer(pred)))
            print("gold0:", repr(item["golds"][0] if item["golds"] else ""))
            print("golds[:10]:", [repr(x) for x in item["golds"][:10]])
            print("hit:", repr(hit))
            print("ok:", ok)
            print("-" * 60)

    return em_cnt, total


def get_dataset(
    dataset: str,
    *,
    role: str,
    n: int = 50,
    split: Optional[str] = None,
    streaming: bool = True,
    allow_benchmark_overlap: bool = False,
    allow_unregistered_dataset: bool = False,
):
    """Load a supported dataset using an explicit semantic data-use role.

    Args:
        dataset: Dataset key defined in ``DATASETS``.
        role: Semantic use such as ``calibration`` or ``evaluation``.
        n: Number of examples to take. A negative value keeps the full source.
        split: Optional explicit split. Role-specific policy supplies the default.
        streaming: Whether to request streaming mode from ``load_dataset``.
        allow_benchmark_overlap: Permit an explicitly transductive calibration use.
        allow_unregistered_dataset: Permit calibration with a source that has no
            registered safety policy.

    Returns:
        A tuple containing the dataset iterable and its adapter.

    Raises:
        KeyError: If the dataset key is unsupported.
        DatasetUsageError: If the requested role or split is unsafe.
        RuntimeError: If none of the candidate dataset names can be loaded.
    """
    if dataset not in DATASETS:
        raise KeyError(
            f"Unsupported dataset '{dataset}'. Available datasets: {list(DATASETS.keys())}"
        )

    meta: dict[str, Any] = DATASETS[dataset]
    adapter = meta["adapter"]
    usage = resolve_dataset_usage(
        dataset=meta.get("policy", dataset),
        role=role,
        split=split,
        config=meta.get("config"),
        consumer=f"get_dataset:{dataset}",
        n_samples=n,
    )
    validate_single_dataset_usage(
        usage,
        allow_benchmark_overlap=allow_benchmark_overlap,
        allow_unregistered_dataset=allow_unregistered_dataset,
    )

    resolved_split = usage.split
    config = usage.config
    candidates = meta["candidates"]
    assert isinstance(candidates, list)

    ds = None
    last_err: Optional[Exception] = None

    for name in candidates:
        try:
            if config:
                ds = load_dataset(
                    path=name, name=config, split=resolved_split, streaming=streaming
                )
            else:
                ds = load_dataset(path=name, split=resolved_split, streaming=streaming)
            if n >= 0:
                ds = ds.take(n)

            size_str = str(n) if n >= 0 else "all"
            stream_str = "streaming" if streaming else "non-streaming"
            config_str = f"config={config}, " if config else ""
            print(
                f"[info] Loaded dataset: {name} "
                f"({config_str}{resolved_split}, role={role}, {stream_str}), "
                f"size={size_str}"
            )
            break
        except Exception as exc:
            last_err = exc

    if ds is None:
        raise RuntimeError(
            f"Failed to load dataset='{dataset}', role='{role}', "
            f"split='{resolved_split}', candidates={candidates}. "
            f"Last error: {last_err}"
        )

    return ds, adapter


def evaluate_ppl(
    model,
    tokenizer,
    ds: Dataset | IterableDataset,
    device: str | torch.device,
    stride: int = 512,
    max_seq_len: Optional[int] = None,
    show_progress: bool = True,
) -> float:
    """
    Evaluate perplexity on a text dataset.

    This function computes perplexity using a strided sliding-window approach.
    It expects a dataset that yields examples with a "text" field (e.g., wikitext2).

    Args:
        model: Language model to evaluate.
        tokenizer: Tokenizer for encoding text.
        ds: Iterable dataset yielding examples with a "text" field.
        device: Device used for evaluation.
        stride: Sliding window stride for perplexity calculation.
        max_seq_len: Maximum sequence length. Defaults to model's max_position_embeddings.
        show_progress: Whether to show progress bar.

    Returns:
        Perplexity score.
    """
    from tico.quantization.wrapq.utils.metrics import perplexity

    # Concatenate all text from the dataset
    full_text = "\n\n".join(ds["text"])

    # Encode the full text
    encodings = tokenizer(full_text, return_tensors="pt")

    # Compute perplexity
    ppl = perplexity(
        model=model,
        encodings=encodings,
        device=device,
        max_length=max_seq_len,
        stride=stride,
        show_progress=show_progress,
    )
    return ppl


def evaluate_ppl_chat_prefix(
    model,
    processor,
    ds: Dataset | IterableDataset,
    device: str | torch.device,
    stride: int,
    max_seq_len: int,
    show_progress: bool = True,
) -> float:
    """
    Evaluate conditional perplexity on a text dataset using chat-prefix.

    This function computes conditional perplexity by placing a preceding text
    span in a user prompt via ``apply_chat_template`` and scoring only the
    reference assistant continuation tokens.  It expects a dataset that yields
    examples with a "text" field (e.g., wikitext2).

    This is the natural evaluation protocol for instruction-tuned models
    (e.g. Gemma 4 IT), where the raw token-stream PPL from ``evaluate_ppl``
    is not directly comparable because the model expects chat-formatted input.

    Args:
        model: Language model to evaluate.
        processor: Hugging Face processor with ``apply_chat_template`` and
            a ``.tokenizer`` attribute.
        ds: Iterable dataset yielding examples with a "text" field.
        device: Device used for evaluation.
        stride: stride for evaluation.
        max_seq_len: max seq_len for evaluation.
        show_progress: Whether to show progress bar.

    Returns:
        Conditional perplexity score.
    """
    from tico.quantization.wrapq.utils.metrics import perplexity_chat_prefix

    ppl = perplexity_chat_prefix(
        model=model,
        processor_or_tokenizer=processor,
        dataset=ds,
        device=device,
        stride=stride,
        max_seq_len=max_seq_len,
        show_progress=show_progress,
    )

    return ppl


def get_calib_inputs(
    dataset: str,
    processor,
    n_samples: int = 28,
    split: Optional[str] = None,
    max_seq_len: Optional[int] = None,
    allow_benchmark_overlap: bool = False,
    allow_unregistered_dataset: bool = False,
    filter_config: Optional[CalibFilterConfig] = None,
):
    """
    Build calibration inputs by preprocessing image-question pairs.

    This helper uses the same prompt and processor-input construction logic as
    evaluation so that calibration and inference stay aligned.

    When ``filter_config`` is provided and ``filter_config.is_active`` is ``True``,
    the dataset is loaded in non-streaming mode and filtered to select up to
    ``filter_config.n_per_class`` samples per class (as determined by
    ``filter_config.filter_field``, default ``image_classes``), instead of
    taking the first ``n_samples``.  Only the lightweight label/id columns are
    scanned for selection; images are decoded only for the selected rows.

    Args:
        dataset: Dataset key defined in ``DATASETS``.
        processor: Hugging Face multimodal processor.
        n_samples: Number of calibration examples to prepare.  Ignored when
            ``filter_config`` is active.
        split: Optional dataset split. If omitted, the registry default is used.
        max_seq_len: Optional maximum text sequence length.
        allow_benchmark_overlap: Permit an explicitly transductive calibration use.
        allow_unregistered_dataset: Permit calibration with a source that has no
            registered safety policy.
        filter_config: Optional :class:`CalibFilterConfig` for per-class
            sample filtering.  When active, ``n_samples`` is ignored.

    Returns:
        A list of processor output objects, one per example.
    """
    adapter = DATASETS[dataset]["adapter"]

    # --- Class-filtering path ---
    if filter_config is not None and filter_config.is_active:
        ds, _ = get_dataset(
            dataset=dataset,
            role=CALIBRATION_ROLE,
            n=-1,
            split=split,
            streaming=False,
            allow_benchmark_overlap=allow_benchmark_overlap,
            allow_unregistered_dataset=allow_unregistered_dataset,
        )
        # Select rows using only the lightweight label/id columns — the full
        # dataset (in particular decoded images) is never materialized; only
        # the selected rows are decoded below.
        if filter_config.filter_field not in ds.column_names:
            raise ValueError(
                f"Filter field '{filter_config.filter_field}' was not found in any "
                f"sample of dataset '{dataset}'. This usually means the field "
                f"name is misspelled or the dataset does not contain it. "
                f"Please check the 'filter.field' configuration."
            )
        selected_indices = dataset_filter_indices(
            class_values=ds[filter_config.filter_field],
            image_ids=ds["image_id"] if "image_id" in ds.column_names else None,
            filter_config=filter_config,
            dataset_name=dataset,
            question_ids=(
                ds["question_id"] if "question_id" in ds.column_names else None
            ),
            questions=ds["question"] if "question" in ds.column_names else None,
        )
        selected = ds.select(selected_indices)

        calib_inputs = []
        for ex in selected:
            item = adapter(ex)
            if item.get("image") is None:
                continue
            inputs = build_vlm_inputs(
                processor=processor,
                image=item["image"],
                question=item["question"],
                return_tensors="pt",
                max_seq_len=max_seq_len,
            )
            calib_inputs.append(inputs)

        print(f"[info] Built {len(calib_inputs)} calibration inputs from {dataset}")
        return calib_inputs

    # --- Default streaming path ---
    ds, adapter = get_dataset(
        dataset=dataset,
        role=CALIBRATION_ROLE,
        n=n_samples,
        split=split,
        allow_benchmark_overlap=allow_benchmark_overlap,
        allow_unregistered_dataset=allow_unregistered_dataset,
    )

    calib_inputs = []
    for ex in ds:
        item = adapter(ex)
        # Skip samples without a valid image (e.g. multi-image MMMU samples)
        if item.get("image") is None:
            continue
        inputs = build_vlm_inputs(
            processor=processor,
            image=item["image"],
            question=item["question"],
            return_tensors="pt",
            max_seq_len=max_seq_len,
        )
        calib_inputs.append(inputs)

    return calib_inputs


def build_text_only_inputs(
    processor,
    text: str,
    return_tensors: str = "pt",
    max_seq_len: Optional[int] = None,
):
    """
    Build processor inputs for text-only data (no image).

    Args:
        processor: Hugging Face processor.
        text: Input text.
        return_tensors: Tensor format requested from the processor.
        max_seq_len: Optional maximum text sequence length. If provided,
                     text inputs are truncated to this length.

    Returns:
        A processor output object containing model-ready text inputs.
    """
    processor_kwargs: Dict[str, Any] = {
        "text": text,
        "return_tensors": return_tensors,
    }
    if max_seq_len is not None and max_seq_len > 0:
        processor_kwargs["truncation"] = True
        processor_kwargs["max_length"] = max_seq_len

    return processor(**processor_kwargs)


def _build_text_calib_inputs(
    processor,
    text: str,
    n_samples: int,
    max_seq_len: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """
    Build calibration inputs from text by sampling random fixed-length sequences.

    Tokenize all text, then sample random fixed-length sequences.

    Args:
        processor: Hugging Face processor with tokenizer.
        text: Full text to sample from.
        n_samples: Number of calibration samples to generate.
        max_seq_len: Sequence length for each sample.
        seed: Random seed for reproducible sampling.

    Returns:
        A list of processor output objects, each containing input_ids.
    """
    # Tokenize the full text
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    input_ids = tokenizer(text, return_tensors="pt").input_ids

    calib_inputs = []
    rng = random.Random(seed)

    for _ in range(n_samples):
        # Sample a random starting position
        max_start = input_ids.shape[1] - max_seq_len - 1
        if max_start <= 0:
            # If text is too short, use what we have
            start = 0
            end = input_ids.shape[1]
        else:
            start = rng.randint(0, max_start)
            end = start + max_seq_len

        sample_ids = input_ids[:, start:end]

        # Build inputs dict similar to processor output
        inputs = {"input_ids": sample_ids}
        calib_inputs.append(inputs)

    return calib_inputs


def get_mixed_calib_inputs(
    processor,
    dataset_config: Dict[str, Dict[str, Any]],
    max_seq_len: int,
    seed: int = 42,
    allow_benchmark_overlap: bool = False,
    allow_unregistered_dataset: bool = False,
) -> List[Dict[str, Any]]:
    """
    Build calibration inputs from multiple datasets.

    This function loads samples from multiple datasets and combines them into
    a single calibration set. It handles both image-text datasets (e.g. VQAv2, COCO)
    and text-only datasets (e.g. Wikitext2, Alpaca).

    For text-only datasets, it concatenates all text and samples random
    fixed-length sequences.

    For image-text datasets, it takes the first n_samples directly.

    Per-dataset filtering
    ---------------------
    When a dataset entry contains a ``filter`` block with ``n_per_class > 0``,
    that dataset is loaded in non-streaming mode and filtered to select up to
    ``n_per_class`` samples per class (as determined by ``filter.field``,
    default ``image_classes``), instead of taking the first ``n_samples``.

    Example ``filter`` block::

        filter:
          field: image_classes   # optional, defaults to "image_classes"
          n_per_class: 5
          classes: null           # optional list of class names
          max_classes: null        # optional cap
          distinct_images: true    # dedup by image_id
          question_ids: null       # optional list of question_id values pinning exact rows
          verbose: true

    Args:
        processor: Hugging Face processor.
        max_seq_len: maximum text sequence length.
        dataset_config: Dictionary mapping dataset names (with optional split and filter block (see above)) to
            number of samples. Format: {"dataset": {"n_samples": n_samples}} or
                                       {"dataset": {"split":"split","n_samples": n_samples}}.
            Example: {
                      "wikitext2": {"n_samples": 128},
                      "alpaca": {"split": "train", "n_samples": 32}
                      }
        dataset_config: Dictionary mapping dataset names to config dicts.
            Each config dict may contain ``n_samples``, ``split``, and an
            optional ``filter`` block (see above).
        seed: Random seed for reproducible sampling (used only for text-only
            datasets).
        allow_benchmark_overlap: Permit explicitly transductive calibration data.
        allow_unregistered_dataset: Permit calibration with a source that has no
            registered safety policy.

    Returns:
        A list of processor output objects from all datasets.
    """
    calib_inputs = []

    for dataset, config in dataset_config.items():
        n_samples = config.get("n_samples", None)
        split = config.get("split", None)
        if n_samples is None or n_samples <= 0:
            continue

        if dataset not in DATASETS:
            print(f"[warn] Unknown dataset '{dataset}', skipping")
            continue

        is_text_only = DATASETS[dataset].get("is_text_only", False)

        # --- Per-dataset filter block (e.g. TextVQA class filtering) ---
        filter_dict: Optional[Dict[str, Any]] = config.get("filter")
        if filter_dict and (
            (filter_dict.get("n_per_class") or 0) > 0 or filter_dict.get("question_ids")
        ):
            fc = CalibFilterConfig(
                n_per_class=int(filter_dict.get("n_per_class", 0) or 0),
                classes=filter_dict.get("classes"),
                max_classes=filter_dict.get("max_classes"),
                distinct_images=filter_dict.get("distinct_images", True),
                filter_field=filter_dict.get("field", "image_classes"),
                question_ids=filter_dict.get("question_ids"),
                verbose=filter_dict.get("verbose", True),
            )

            if fc.question_ids is not None:
                print(
                    f"[info] Filtering '{dataset}' by {fc.filter_field} "
                    f"(n_per_class={fc.n_per_class}, "
                    f"{len(fc.question_ids)} pinned question_ids) in mixed mode"
                )
            else:
                print(
                    f"[info] Filtering '{dataset}' by {fc.filter_field} "
                    f"(n_per_class={fc.n_per_class}) in mixed mode"
                )
            class_inputs = get_calib_inputs(
                dataset=dataset,
                processor=processor,
                n_samples=n_samples,
                split=split,
                max_seq_len=max_seq_len,
                allow_benchmark_overlap=allow_benchmark_overlap,
                allow_unregistered_dataset=allow_unregistered_dataset,
                filter_config=fc,
            )

            calib_inputs.extend(class_inputs)
            continue

        if is_text_only:
            # TODO: text only inputs should be changed with chat template

            # Loading whole dataset
            ds, adapter = get_dataset(
                dataset=dataset,
                role=CALIBRATION_ROLE,
                n=-1,
                split=split,
                allow_benchmark_overlap=allow_benchmark_overlap,
                allow_unregistered_dataset=allow_unregistered_dataset,
            )

            # For text-only datasets: use adapter to extract text, then sample random sequences
            if adapter is None:
                print(f"[warn] No adapter for dataset '{dataset}', skipping")
                continue

            all_texts = []
            for ex in ds:
                item = adapter(ex)
                text = item.get("text", "")
                if text.strip():
                    all_texts.append(text)

            if not all_texts:
                print(f"[warn] No text found in dataset '{dataset}', skipping")
                continue

            # Concatenate all text
            full_text = "\n\n".join(all_texts)
            print(f"[info] Tokenizing {len(full_text)} chars from '{dataset}'")

            # Sample random fixed-length sequences
            text_inputs = _build_text_calib_inputs(
                processor=processor,
                text=full_text,
                n_samples=n_samples,
                max_seq_len=max_seq_len,
                seed=seed,
            )
            calib_inputs.extend(text_inputs)
        else:
            # Loading whole dataset
            ds, adapter = get_dataset(
                dataset=dataset,
                role=CALIBRATION_ROLE,
                n=n_samples,
                split=split,
                allow_benchmark_overlap=allow_benchmark_overlap,
                allow_unregistered_dataset=allow_unregistered_dataset,
            )

            # For image-text datasets: take first n_samples directly
            if adapter is None:
                print(f"[warn] No adapter for dataset '{dataset}', skipping")
                continue

            for ex in ds:
                item = adapter(ex)
                # Skip samples without a valid image (e.g. multi-image MMMU samples)
                if item.get("image") is None:
                    continue
                inputs = build_vlm_inputs(
                    processor=processor,
                    image=item["image"],
                    question=item["question"],
                    return_tensors="pt",
                    max_seq_len=max_seq_len,
                )
                calib_inputs.append(inputs)

    if not calib_inputs:
        raise ValueError(
            "No calibration inputs were loaded. "
            "Please check --nsamples_for_qcalibration."
        )

    print(f"[info] Total calibration samples: {len(calib_inputs)}")
    return calib_inputs


# ============================================================
# Dataset filteration for calibration
# ============================================================


def _pin_id_keys(qid: Any) -> Set[str]:
    """String keys under which a question_id can match a pinned id.

    Matching tolerates int/str formatting differences: the pinned id ``7``
    also matches a stored ``"007"`` (and vice versa) because both the raw
    and the canonical integer string form are accepted.
    """
    keys = {str(qid)}
    try:
        keys.add(str(int(str(qid).strip())))
    except (TypeError, ValueError):
        pass
    return keys


def _pin_id_matches(row_qid: Any, allowed_keys: Set[str]) -> bool:
    """Return True when a row id matches any key of the pinned ids."""
    return bool(_pin_id_keys(row_qid) & allowed_keys)


def dataset_filter_indices(
    class_values: List[Any],
    image_ids: Optional[List[Any]] = None,
    filter_config: Optional[CalibFilterConfig] = None,
    dataset_name: str = "",
    question_ids: Optional[List[Any]] = None,
    questions: Optional[List[str]] = None,
) -> List[int]:
    """
    Index-based core of :func:`dataset_filter`.

    Applies the same per-class quota selection (see :func:`dataset_filter`
    for the full algorithm description) but operates on lightweight per-row
    columns instead of example dicts and returns the selected row indices.
    This lets callers keep the dataset lazy (e.g. a HuggingFace ``Dataset``)
    and materialize only the selected rows via ``ds.select(indices)``.

    Args:
        class_values: Per-row values of ``filter_config.filter_field`` (a
            list of class names, possibly empty).
        image_ids: Optional per-row ``image_id`` values used for
            deduplication when ``filter_config.distinct_images`` is True.
            Pass None when the dataset has no ``image_id`` column.
        filter_config: Filtering configuration.  When None or inactive
            (``n_per_class <= 0`` and no ``question_ids``), all indices are
            returned.
        dataset_name: Dataset name for log/error messages.
        question_ids: Optional per-row ``question_id`` values.  When
            ``filter_config.question_ids`` is set, exactly the rows with a
            matching id are selected and quotas/image-dedup do not apply to
            them; if none of the pinned ids match any row, a ``ValueError``
            is raised. Otherwise they are used for verbose logging only.
        questions: Optional per-row question texts (verbose logging only).

    Returns:
        Selected row indices, in dataset order.
    """
    n_rows = len(class_values)
    if filter_config is None or not filter_config.is_active:
        return list(range(n_rows))

    # --- Question-id pinning: restrict the candidate pool to exact rows ---
    if filter_config.question_ids is not None and question_ids is None:
        raise ValueError(
            f"filter.question_ids was set for dataset '{dataset_name}' but "
            f"the dataset has no 'question_id' column. Please remove "
            f"'question_ids' from the filter configuration."
        )
    allowed_question_ids: Optional[Set[str]] = None
    row_question_ids: List[Any] = question_ids if question_ids is not None else []
    if filter_config.question_ids is not None:
        allowed_question_ids = set()
        for q in filter_config.question_ids:
            allowed_question_ids |= _pin_id_keys(q)
        present: Set[str] = set()
        for rq in row_question_ids:
            present |= _pin_id_keys(rq)
        missing_pinned = [
            q for q in filter_config.question_ids if not (_pin_id_keys(q) & present)
        ]
        if len(missing_pinned) == len(filter_config.question_ids):
            # A pin is an explicit user assertion about exact rows: zero
            # matches mean a configuration error (typo, wrong split or wrong
            # dataset), not something to degrade silently into an empty
            # calibration contribution.
            raise ValueError(
                f"filter.question_ids for dataset '{dataset_name}' matched no "
                f"rows (pinned: {sorted(allowed_question_ids)[:20]}). Check "
                f"the ids and the dataset/split."
            )
        if filter_config.classes is not None:
            # Same contract as _normalize_filter_config: 'classes' plus a pin
            # would silently degrade the class restriction to a no-op.
            raise ValueError(
                f"filter.classes cannot be combined with filter.question_ids "
                f"for dataset '{dataset_name}': the pin selects exactly the "
                f"listed rows, so a class restriction would be silently "
                f"ignored. Remove one of them."
            )
        if missing_pinned:
            # Partial misses are always reported, verbose or not: the user
            # asserted exact rows, so every unresolved id matters.
            print(
                f"[warn] {len(missing_pinned)} pinned question_ids were not "
                f"found in dataset '{dataset_name}': "
                f"{sorted(str(q) for q in missing_pinned)[:20]}"
            )

    # --- Phase 1: discover classes and their frequencies ---
    # When question_ids are pinned, class discovery is restricted to the pinned
    # rows so that the pin fully defines the candidate pool (classes that only
    # occur outside the pinned rows must not affect selection).
    class_freq: Dict[str, int] = {}
    for idx, filter_classes in enumerate(class_values):
        if allowed_question_ids is not None and (
            not _pin_id_matches(row_question_ids[idx], allowed_question_ids)
        ):
            continue
        if not filter_classes:
            continue
        for cls in filter_classes:
            cls_str = str(cls)
            class_freq[cls_str] = class_freq.get(cls_str, 0) + 1

    if not class_freq:
        # The field exists but no (pinned) sample carries any class value.
        if allowed_question_ids is not None:
            # Pinning alone still selects the pinned rows.
            pinned = [
                idx
                for idx in range(n_rows)
                if _pin_id_matches(row_question_ids[idx], allowed_question_ids)
            ]
            if filter_config.verbose:
                print(
                    f"[warn] Filter field '{filter_config.filter_field}' contains no "
                    f"class values among pinned samples of dataset '{dataset_name}'; "
                    f"returning all {len(pinned)} pinned samples."
                )
            return pinned
        # There is nothing to filter by, so keep the data as-is.
        if filter_config.verbose:
            print(
                f"[warn] Filter field '{filter_config.filter_field}' contains no "
                f"class values in dataset '{dataset_name}'; returning "
                f"{n_rows} samples unchanged."
            )
        return list(range(n_rows))

    # Determine target classes
    if filter_config.classes is not None:
        target_classes = [str(c) for c in filter_config.classes]
        # Warn about requested classes not present in data
        missing = [c for c in target_classes if c not in class_freq]
        if missing and filter_config.verbose:
            print(f"[warn] Requested classes not found in data: {missing}")
    else:
        # Sort by frequency (descending) and optionally cap
        sorted_classes = sorted(class_freq.keys(), key=lambda c: -class_freq[c])
        if filter_config.max_classes is not None and filter_config.max_classes > 0:
            target_classes = sorted_classes[: filter_config.max_classes]
        else:
            target_classes = sorted_classes

    if filter_config.verbose:
        print(
            f"[info] {len(class_freq)} unique filter classes discovered, "
            f"using {len(target_classes)} classes"
        )
        if allowed_question_ids is not None:
            print(
                f"[info] Pinning active: selecting exactly the "
                f"{len(filter_config.question_ids or [])} pinned question_ids "
                f"(class quotas and image dedup are bypassed)"
            )
        else:
            print(
                f"[info] Selecting up to {filter_config.n_per_class} samples per class "
                f"→ up to {len(target_classes) * filter_config.n_per_class} total samples"
            )

    # --- Phase 2: select samples ---
    class_counts: Dict[str, int] = {c: 0 for c in target_classes}
    target_set = set(target_classes)
    selected_indices: List[int] = []
    seen_image_ids: set = set()
    skipped_dup_images = 0
    # Strict per-class quotas apply only to quota-driven selection.  When
    # question_ids pinning is active, the pin promises the exact set of rows,
    # so quotas and image dedup must never silently drop a pinned row.
    pin_active = allowed_question_ids is not None
    per_class_quota: Optional[int] = (
        filter_config.n_per_class
        if filter_config.n_per_class > 0 and not pin_active
        else None
    )

    if pin_active and (
        filter_config.n_per_class > 0
        or filter_config.max_classes is not None
        or filter_config.distinct_images
    ):
        print(
            "[warn] filter.question_ids is set: class quotas (n_per_class, "
            "max_classes) and image deduplication are bypassed for pinned "
            "samples (the pin selects exactly the listed rows)."
        )

    for idx, filter_classes in enumerate(class_values):
        if allowed_question_ids is not None and (
            not _pin_id_matches(row_question_ids[idx], allowed_question_ids)
        ):
            continue

        if not filter_classes:
            if allowed_question_ids is None:
                continue
            # A pinned row without class values is kept as-is: the pin fully
            # defines the candidate pool and quotas cannot apply to it.
            if filter_config.verbose:
                qid = row_question_ids[idx]
                print(f"  [selected] question_id={qid}  classes=[]  Q: (pinned row)")
            selected_indices.append(idx)
            continue

        # Deduplicated target classes carried by this sample (order preserved).
        sample_classes = list(
            dict.fromkeys(str(c) for c in filter_classes if str(c) in target_set)
        )
        if not sample_classes:
            if allowed_question_ids is None:
                continue
            # A pinned row without any target class is kept as-is: the pin
            # fully defines the candidate pool and quotas cannot apply to it.
            if filter_config.verbose:
                qid = row_question_ids[idx]
                print(f"  [selected] question_id={qid}  classes=[]  Q: (pinned row)")
            selected_indices.append(idx)
            continue

        # Strict per-class cap: a multi-label sample is selected only when ALL
        # of its target classes are still under quota.  This keeps class_counts
        # equal to the actual selected-set distribution.
        if per_class_quota is not None and any(
            class_counts[cls] >= per_class_quota for cls in sample_classes
        ):
            continue

        # When distinct_images is enabled, skip samples whose image has
        # already been selected. Deduplicating by image_id ensures each calibration
        # sample comes from a distinct image.
        if filter_config.distinct_images and image_ids is not None and not pin_active:
            image_id = image_ids[idx]
            if image_id is not None:
                if image_id in seen_image_ids:
                    skipped_dup_images += 1
                    continue
                seen_image_ids.add(image_id)

        selected_indices.append(idx)
        for cls in sample_classes:
            class_counts[cls] += 1

        # Print selected sample info: question_id and truncated question
        if filter_config.verbose:
            qid = question_ids[idx] if question_ids is not None else "?"
            question = questions[idx] if questions is not None else ""
            question = question if isinstance(question, str) else str(question)
            question_preview = question[:80] + ("..." if len(question) > 80 else "")
            print(
                f"  [selected] question_id={qid}  classes={sample_classes}  "
                f"Q: {question_preview}"
            )

    # Print summary
    print(f"[info] Selected {len(selected_indices)} unique samples")
    if filter_config.distinct_images:
        print(f"[info] Skipped {skipped_dup_images} samples with duplicate images")
    print(f"[info] Per-class counts (first 20):")
    for cls in target_classes[:20]:
        print(f"  {cls}: {class_counts[cls]}")

    return selected_indices


def dataset_filter(
    examples: List[Dict[str, Any]],
    filter_config: Optional[CalibFilterConfig] = None,
    dataset_name: str = "",
) -> List[Dict[str, Any]]:
    """
    Filter dataset examples by per-class quota or exact question-id pinning.

    All filtering parameters (``n_per_class``, ``classes``, ``max_classes``,
    ``distinct_images``, ``filter_field``, ``question_ids``) are read from
    *filter_config*.

    **Selection algorithm**

    0.  **Question-id pinning** — when ``filter_config.question_ids`` is
        provided, selection is restricted to exactly the rows whose
        ``question_id`` matches a pinned id (matching tolerates int/str
        formatting, e.g. ``7`` vs ``"007"``).  The pin fully defines the
        selection: class quotas and image deduplication can never drop a
        pinned row, ids missing from the data are reported, and if none of
        the pinned ids match any row, a :class:`ValueError` is raised.

    1.  **Discover classes** — scan every example and collect the set of
        classes found in ``filter_config.filter_field`` (default
        ``"image_classes"``) along with their frequencies.

    2.  **Determine target classes** —
        * If ``filter_config.classes`` is provided, only those classes are
          used (a warning is printed for any requested class not present in
          the data).
        * Otherwise all discovered classes are used, optionally capped to
          the top-``filter_config.max_classes`` most frequent ones.

    3.  **Select samples** — iterate over *examples* in order.  A sample is
        kept only when **all** of its target classes are still under the
        per-class quota (``filter_config.n_per_class``).  The counter for
        every target class of the sample is then incremented, so no class
        appears in more than ``n_per_class`` selected samples (even for
        multi-label examples) and the reported per-class counts match the
        actual selected-set distribution.  Rows pinned via ``question_ids``
        are always kept (see step 0).

    4.  **Image deduplication** — when ``filter_config.distinct_images`` is
        ``True`` (the default), each unique ``image_id`` appears at most once
        in the output, ensuring maximum image diversity.

    If the configured ``filter_field`` is absent from every sample (e.g. a
    misspelled field name), a :class:`ValueError` is raised so that
    configuration errors are detected early instead of silently returning the
    entire dataset.  When the field is present but no sample carries any class
    value, there is nothing to filter by and *examples* is returned unchanged.

    Args:
        examples: List of raw dataset examples.  Each example is expected to
            contain a ``filter_config.filter_field`` entry (a list of class
            names).  When ``filter_config.distinct_images`` is ``True``, the
            ``image_id`` field is used for deduplication.  When a
            ``question_ids`` pin is configured, every example must carry a
            ``question_id`` field.
        filter_config: A :class:`CalibFilterConfig` that controls the
            filtering behaviour.  When ``None`` or inactive
            (``n_per_class <= 0`` and no ``question_ids``), *examples* is
            returned unchanged.
        dataset_name: Name of the dataset being filtered, used in error
            messages for easier debugging.  Defaults to an empty string.

    Returns:
        A list of selected raw examples.

    Raises:
        ValueError: If the configured ``filter_field`` is not found in any
            example.  This prevents a silent fallback that would return the
            entire dataset, which can be very expensive in time and memory.
            Also raised when ``question_ids`` is set but the examples have no
            ``question_id`` field, or none of the pinned ids match any row.
    """

    if filter_config is None or not filter_config.is_active:
        return examples

    # A misspelled ``filter_field`` (e.g. ``image_class`` instead of the
    # default ``image_classes``) must not silently fall back to returning the
    # entire dataset: the filtered path loads with ``n=-1`` and ignores
    # ``n_samples``, so a typo would unexpectedly turn a small calibration run
    # into full-dataset preprocessing.  Detect it by requiring the configured
    # field to be present in at least one sample.
    if examples and not any(filter_config.filter_field in ex for ex in examples):
        raise ValueError(
            f"Filter field '{filter_config.filter_field}' was not found in any "
            f"sample of dataset '{dataset_name}'. This usually means the field "
            f"name is misspelled or the dataset does not contain it. "
            f"Please check the 'filter.field' configuration."
        )

    indices = dataset_filter_indices(
        class_values=[ex.get(filter_config.filter_field, []) for ex in examples],
        image_ids=[ex.get("image_id") for ex in examples],
        filter_config=filter_config,
        dataset_name=dataset_name,
        question_ids=(
            [ex["question_id"] for ex in examples]
            if examples and all("question_id" in ex for ex in examples)
            else None
        ),
        questions=[ex.get("question", "") for ex in examples],
    )
    return [examples[i] for i in indices]
