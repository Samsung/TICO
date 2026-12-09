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

"""
Pure calibration-dataset configuration normalization.

Shared by the calibration loader (``recipes.data.vlm``) and by cache-identity
code that must mirror the loader defaults (``recipes.stages.gptq``).

This module is intentionally free of heavy dependencies: do NOT import torch,
Hugging Face ``datasets``/``transformers``, or ``tico.quantization.evaluation``
here, so that configuration handling stays importable in minimal environments
(e.g. algorithm-only CI jobs).
"""

from collections.abc import Mapping, Sequence
from typing import Any

DatasetConfig = dict[str, dict[str, Any]]

# Single source of calibration defaults.
DEFAULT_CALIBRATION_DATASET = "vqav2"
DEFAULT_CALIBRATION_N_SAMPLES = 128
DEFAULT_CALIBRATION_SEED = 42

# How text-only calibration windows are presented to the model.
#   raw:         the sampled corpus tokens as they are (historical behavior)
#   bos:         BOS followed by the sampled corpus tokens
#   chat_prefix: the chat-template continuation prefix used by chat-prefix
#                perplexity, followed by the sampled corpus tokens
TEXT_CALIBRATION_FORMATS = ("raw", "bos", "chat_prefix")
DEFAULT_TEXT_CALIBRATION_FORMAT = "raw"


def validate_text_calibration_format(value: Any) -> str:
    """Return a supported ``calibration.text_format`` value or raise."""
    if value is None:
        return DEFAULT_TEXT_CALIBRATION_FORMAT
    if not isinstance(value, str) or value not in TEXT_CALIBRATION_FORMATS:
        raise ValueError(
            "calibration.text_format must be one of "
            f"{list(TEXT_CALIBRATION_FORMATS)}, got {value!r}."
        )
    return value


def _coerce_positive_int(value: Any, *, context: str) -> int:
    """Convert a configuration value to a positive integer."""
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context} must be an integer, got {value!r}.") from exc

    if parsed <= 0:
        raise ValueError(f"{context} must be positive, got {parsed}.")
    return parsed


def _parse_dataset_spec(
    spec: str, default_n_samples: int
) -> tuple[str, dict[str, Any]]:
    """
    Parse one mixed calibration dataset specification string.

    Supported forms are:
      - ``dataset``
      - ``dataset:n_samples``
      - ``dataset:split:n_samples``
    """
    parts = [part.strip() for part in spec.split(":")]
    if not parts or not parts[0]:
        raise ValueError(f"Invalid calibration dataset spec: {spec!r}.")

    dataset = parts[0]
    config: dict[str, Any] = {}

    if len(parts) == 1:
        config["n_samples"] = default_n_samples
    elif len(parts) == 2:
        config["n_samples"] = _coerce_positive_int(
            parts[1], context=f"{dataset}.n_samples"
        )
    elif len(parts) == 3:
        split = parts[1]
        if not split:
            raise ValueError(f"{dataset}.split must not be empty.")
        config["split"] = split
        config["n_samples"] = _coerce_positive_int(
            parts[2], context=f"{dataset}.n_samples"
        )
    else:
        raise ValueError(
            f"Invalid calibration dataset spec {spec!r}. Expected 'dataset', "
            "'dataset:n_samples', or 'dataset:split:n_samples'."
        )

    return dataset, config


def _normalize_filter_config(filter_cfg: Any, *, context: str) -> dict[str, Any]:
    """Normalize a per-dataset ``filter`` block.

    Selection uses either question IDs or class quotas independently. ID
    selection requires no class field or quota; without IDs, a positive
    ``n_per_class`` activates class selection.

    Expected keys (all optional):
      - ``n_per_class`` (int, >= 0, default 0; class selection only)
      - ``field`` (str, default ``"image_classes"``)
      - ``classes`` (list[str] | None)
      - ``max_classes`` (int | None)
      - ``distinct_images`` (bool, default True)
      - ``verbose`` (bool, default True)
      - ``question_ids`` (list/tuple[int | str] | None; normalized to a list
        preserving string IDs; bool and float elements are rejected)

    Non-null ``question_ids`` must be non-empty and cannot be combined with
    non-null ``classes`` (including an empty class list). Other options still
    undergo normalization even when ID selection does not use them.
    """
    if not isinstance(filter_cfg, Mapping):
        raise TypeError(
            f"{context}.filter must be a mapping, got {type(filter_cfg).__name__}."
        )

    normalized: dict[str, Any] = {}
    n_per_class = filter_cfg.get("n_per_class", 0)
    if n_per_class is not None:
        n_per_class = int(n_per_class)
    normalized["n_per_class"] = n_per_class or 0
    if normalized["n_per_class"] < 0:
        raise ValueError(
            f"{context}.filter.n_per_class must be >= 0, "
            f"got {normalized['n_per_class']}."
        )

    field = filter_cfg.get("field", "image_classes")
    normalized["field"] = str(field)

    classes = filter_cfg.get("classes")
    if classes is not None:
        if not isinstance(classes, (list, tuple)):
            raise TypeError(
                f"{context}.filter.classes must be a list or null, "
                f"got {type(classes).__name__}."
            )
        normalized["classes"] = [str(c) for c in classes]
    else:
        normalized["classes"] = None

    max_classes = filter_cfg.get("max_classes")
    if max_classes is not None:
        max_classes = int(max_classes)
    normalized["max_classes"] = max_classes

    normalized["distinct_images"] = bool(filter_cfg.get("distinct_images", True))
    normalized["verbose"] = bool(filter_cfg.get("verbose", True))

    question_ids = filter_cfg.get("question_ids")
    if question_ids is not None:
        if not isinstance(question_ids, (list, tuple)):
            raise TypeError(
                f"{context}.filter.question_ids must be a list or null, "
                f"got {type(question_ids).__name__}."
            )
        if not question_ids:
            raise ValueError(
                f"{context}.filter.question_ids must be a non-empty list or "
                f"null, got an empty list."
            )
        normalized_pin_ids = []
        for q in question_ids:
            # bool is an int subclass and float would be silently truncated
            # by int(): both are configuration mistakes, reject them.
            if isinstance(q, (bool, float)):
                raise ValueError(
                    f"{context}.filter.question_ids must contain ints or "
                    f"strings, got {type(q).__name__}: {q!r}."
                )
            normalized_pin_ids.append(q if isinstance(q, str) else int(q))
        normalized["question_ids"] = normalized_pin_ids
    else:
        normalized["question_ids"] = None

    if normalized["question_ids"] is not None and normalized["classes"] is not None:
        # The pin selects exactly the listed rows, so a class restriction
        # would be a silent no-op; reject the combination instead.
        raise ValueError(
            f"{context}.filter: 'classes' cannot be combined with "
            f"'question_ids'. The pin selects exactly the listed rows, so a "
            f"class restriction would be silently ignored; remove one of them."
        )

    return normalized


def _normalize_mapping_dataset_config(
    datasets: Mapping[str, Any],
    default_n_samples: int,
) -> DatasetConfig:
    """Normalize a mapping-style mixed dataset configuration."""
    normalized: DatasetConfig = {}

    for dataset, config in datasets.items():
        if not dataset:
            raise ValueError("Calibration dataset name must not be empty.")

        if isinstance(config, Mapping):
            entry: dict[str, Any] = {
                "n_samples": _coerce_positive_int(
                    config.get("n_samples", default_n_samples),
                    context=f"{dataset}.n_samples",
                )
            }
            split = config.get("split")
            if split is not None:
                entry["split"] = str(split)

            # Pass through per-dataset filter block
            filter_cfg = config.get("filter")
            if filter_cfg is not None:
                entry["filter"] = _normalize_filter_config(
                    filter_cfg, context=f"{dataset}"
                )
        else:
            entry = {
                "n_samples": _coerce_positive_int(
                    config, context=f"{dataset}.n_samples"
                )
            }

        normalized[str(dataset)] = entry

    return normalized


def _normalize_sequence_dataset_config(
    datasets: Sequence[Any],
    default_n_samples: int,
) -> DatasetConfig:
    """Normalize a sequence-style mixed dataset configuration."""
    normalized: DatasetConfig = {}

    for index, item in enumerate(datasets):
        if isinstance(item, str):
            dataset, config = _parse_dataset_spec(item, default_n_samples)
        elif isinstance(item, Mapping):
            dataset = item.get("dataset", item.get("name"))
            if not dataset:
                raise ValueError(
                    f"calibration.datasets[{index}] must define 'dataset' or 'name'."
                )
            config = {
                "n_samples": _coerce_positive_int(
                    item.get("n_samples", default_n_samples),
                    context=f"calibration.datasets[{index}].n_samples",
                )
            }
            split = item.get("split")
            if split is not None:
                config["split"] = str(split)

            # Pass through per-dataset filter block
            filter_cfg = item.get("filter")
            if filter_cfg is not None:
                config["filter"] = _normalize_filter_config(
                    filter_cfg, context=f"calibration.datasets[{index}]"
                )
        else:
            raise TypeError(
                "Each calibration dataset entry must be a string or mapping, "
                f"got {type(item).__name__}."
            )

        normalized[str(dataset)] = config

    return normalized


def normalize_mixed_dataset_config(
    datasets: str | Mapping[str, Any] | Sequence[Any],
    default_n_samples: int,
) -> DatasetConfig:
    """Normalize mixed calibration dataset settings for VLM recipes."""
    if isinstance(datasets, str):
        entries = [entry.strip() for entry in datasets.split(",") if entry.strip()]
        normalized = _normalize_sequence_dataset_config(entries, default_n_samples)
    elif isinstance(datasets, Mapping):
        normalized = _normalize_mapping_dataset_config(datasets, default_n_samples)
    else:
        normalized = _normalize_sequence_dataset_config(datasets, default_n_samples)

    if not normalized:
        raise ValueError("At least one calibration dataset must be configured.")
    return normalized
