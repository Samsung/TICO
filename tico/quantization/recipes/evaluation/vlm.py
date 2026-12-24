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

import contextlib
import io
from pathlib import Path
from typing import Any, Mapping, Sequence

import tqdm

from tico.quantization.evaluation.vlm_eval_utils import (
    evaluate_ppl,
    evaluate_ppl_chat_prefix,
    get_accuracy_on_dataset,
    get_coco_scores_on_dataset,
    get_dataset,
    iter_vqa_predictions,
    TICO_INSTRUCTION,
)
from tico.quantization.evaluation.vqav2_records import (
    EM_VERSION,
    report_predictions,
    SCHEMA_VERSION,
)
from tico.quantization.evaluation.vqav2_score import DEFAULT_PROFILE, PROFILES
from tico.quantization.recipes.data.dataset_usage import (
    EVALUATION_ROLE,
    resolve_dataset_usage,
)
from tico.quantization.recipes.evaluation.selection import should_run_evaluation

VQA_TARGET = "vqa"
VQAResults = dict[str, tuple[int, int] | dict[str, Any]]
_PROMPTS = {
    "tico": TICO_INSTRUCTION,
    "lmms": "Answer the question using a single word or phrase.",
}


def _selected_vqa_tasks(eval_cfg: Mapping[str, Any]) -> list[str]:
    raw_vqa_tasks = eval_cfg.get("vlm_tasks") or []
    if not should_run_evaluation(
        eval_cfg,
        VQA_TARGET,
        default_enabled=bool(raw_vqa_tasks),
    ):
        return []

    if isinstance(raw_vqa_tasks, str):
        vqa_tasks = [task.strip() for task in raw_vqa_tasks.split(",") if task.strip()]
    elif isinstance(raw_vqa_tasks, Sequence):
        vqa_tasks = []
        for task in raw_vqa_tasks:
            if not isinstance(task, str):
                raise TypeError("evaluation.vlm_tasks must contain only strings.")
            normalized_task = task.strip()
            if normalized_task:
                vqa_tasks.append(normalized_task)
    else:
        raise TypeError(
            "evaluation.vlm_tasks must be a sequence or comma-separated string."
        )

    if not vqa_tasks:
        raise ValueError("evaluation.vlm_tasks must be non-empty when vqa runs.")

    return vqa_tasks


def _vqav2_settings(eval_cfg: Mapping[str, Any]) -> Mapping[str, Any] | None:
    settings = eval_cfg.get("vqav2")
    if settings is None:
        return None
    if not isinstance(settings, Mapping):
        raise TypeError("evaluation.vqav2 must be a mapping.")
    if not isinstance(settings.get("enabled", True), bool):
        raise TypeError("evaluation.vqav2.enabled must be a boolean.")
    if not settings.get("enabled", True):
        return None
    unknown = set(settings) - {"enabled", "output_dir", "profile", "prompt_mode"}
    if unknown:
        raise ValueError(f"Unknown evaluation.vqav2 keys: {unknown}")
    if settings.get("profile", DEFAULT_PROFILE) not in PROFILES:
        raise ValueError(f"evaluation.vqav2.profile must be one of {PROFILES}")
    if settings.get("prompt_mode", "tico") not in tuple(_PROMPTS):
        raise ValueError("evaluation.vqav2.prompt_mode must be tico or lmms.")
    directory = settings.get("output_dir")
    if directory is not None:
        if not isinstance(directory, str) or not directory.strip():
            raise ValueError(
                "evaluation.vqav2.output_dir must be a non-empty string or null."
            )
        if Path(directory).exists():
            raise FileExistsError(f"VQAv2 output already exists: {directory}")
        if eval_cfg.get("output_dir") and Path(
            eval_cfg["output_dir"]
        ).resolve().is_relative_to(Path(directory).resolve()):
            raise ValueError(
                "Keep evaluation.output_dir outside evaluation.vqav2.output_dir."
            )
    return settings


def validate_vqav2_recipe_config(cfg: Mapping[str, Any]) -> None:
    """Validate only active VQAv2 options before loading a checkpoint."""
    evaluation = cfg.get("evaluation") or {}
    if (
        evaluation.get("enabled")
        and "vqav2" in evaluation
        and "vqav2" in _selected_vqa_tasks(evaluation)
    ):
        _vqav2_settings(evaluation)


def _vqav2_protocol(
    settings: Mapping[str, Any],
    eager: Mapping[str, Any],
    n_samples: int,
    max_seq_len: int | None,
) -> dict[str, Any]:
    usage = resolve_dataset_usage(
        dataset="vqav2",
        role=EVALUATION_ROLE,
        consumer="evaluation.vlm_tasks:vqav2",
        n_samples=n_samples,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": usage.canonical_id,
        "config": usage.config,
        "split": usage.split,
        "role": usage.role,
        "selection": "full_split" if n_samples < 0 else "first_n",
        "n_samples": n_samples,
        "profile": settings.get("profile", DEFAULT_PROFILE),
        "exact_match_version": EM_VERSION,
        "prompt": _PROMPTS[settings.get("prompt_mode", "tico")],
        "generation": {
            "max_seq_len": max_seq_len,
            "max_new_tokens": 16,
            "temperature": 0.0,
            "do_sample": False,
            "use_cache": eager.get("use_cache"),
            "seed": eager.get("seed"),
        },
        **{
            key: eager.get(key)
            for key in (
                "model",
                "checkpoint",
                "processor",
                "tokenizer",
                "device",
                "parameter_dtypes",
                "quantization_modes",
                "configured_dtype",
                "versions",
            )
        },
    }


def run_vqa_evaluation(
    *,
    eval_cfg: Mapping[str, Any],
    model: Any,
    processor: Any,
    device: str,
    n_samples: int,
    max_seq_len: int | None,
    verbose: bool,
    show_progress: bool,
    eager_protocol: Mapping[str, Any] | None = None,
) -> VQAResults | None:
    """Select, normalize, run, and print the ``vqa`` evaluation target.

    VLM adapters call this at their VQA position so that the selection and
    ``evaluation.vlm_tasks`` interpretation policy is edited once instead of
    once per model family. The evaluator itself stays in ``evaluate_vqa_tasks``.

    Selection follows ``should_run_evaluation``: ``evaluation.selected_tasks``
    is an exclusive allow-list when present; otherwise the truthiness of the
    raw ``evaluation.vlm_tasks`` value decides. Normalization and validation
    only happen when the target is selected:

    - a string is split on commas and each entry is stripped;
    - a sequence must contain only strings, each of which is stripped but
      never re-split;
    - empty entries are dropped while order and duplicates are preserved;
    - a selected target whose normalized list is empty is an error.

    The caller supplies the already-resolved evaluation arguments; this helper
    does not read other config sections or substitute defaults for them.

    Returns the evaluator result, or ``None`` when the target did not run.
    """
    vqa_tasks = _selected_vqa_tasks(eval_cfg)
    if not vqa_tasks:
        return None
    options: dict[str, Any] = {}
    if "vqav2" in vqa_tasks and (settings := _vqav2_settings(eval_cfg)) is not None:
        options.update(vqav2=settings, eager_protocol=eager_protocol)
    vqa_results = evaluate_vqa_tasks(
        model=model,
        processor=processor,
        tasks=vqa_tasks,
        device=device,
        n_samples=n_samples,
        max_seq_len=max_seq_len,
        verbose=verbose,
        show_progress=show_progress,
        **options,
    )
    print_vqa_results("VQA evaluation", vqa_results)
    return vqa_results


def evaluate_vqa_tasks(
    *,
    model: Any,
    processor: Any,
    tasks: list[str],
    device: str,
    n_samples: int,
    max_seq_len: int | None,
    verbose: bool = False,
    show_progress: bool = True,
    vqav2: Mapping[str, Any] | None = None,
    eager_protocol: Mapping[str, Any] | None = None,
) -> VQAResults:
    results: VQAResults = {}
    occurrence = 0
    for task in tasks:
        if "vqa" not in task:
            continue

        with contextlib.ExitStack() as stack:
            # Keep the default VQA path quiet, but leave stderr visible when
            # progress bars are enabled because tqdm writes there by default.
            if not verbose:
                stdout_buffer = stack.enter_context(io.StringIO())
                stack.enter_context(contextlib.redirect_stdout(stdout_buffer))
                if not show_progress:
                    stderr_buffer = stack.enter_context(io.StringIO())
                    stack.enter_context(contextlib.redirect_stderr(stderr_buffer))

            dataset, adapter = get_dataset(task, role=EVALUATION_ROLE, n=n_samples)
            total_for_progress = n_samples if n_samples >= 0 else None
            dataset_iter = tqdm.tqdm(
                dataset,
                desc=f"{task} eval",
                total=total_for_progress,
                disable=not show_progress,
            )
            if task == "vqav2" and vqav2 is not None:
                occurrence += 1
                protocol = _vqav2_protocol(
                    vqav2, eager_protocol or {}, n_samples, max_seq_len
                )
                directory = (
                    Path(vqav2["output_dir"]) if vqav2.get("output_dir") else None
                )
                if directory and occurrence > 1:
                    directory = directory.with_name(f"{directory.name}.{occurrence}")
                rows = iter_vqa_predictions(
                    model,
                    processor,
                    dataset_iter,
                    adapter,
                    device,
                    max_seq_len=max_seq_len,
                    verbose=verbose,
                    max_new_tokens=protocol["generation"]["max_new_tokens"],
                    temperature=protocol["generation"]["temperature"],
                    vqav2_protocol=protocol,
                )
                results[task] = report_predictions(rows, directory)
            else:
                results[task] = get_accuracy_on_dataset(
                    model,
                    processor,
                    dataset_iter,
                    adapter,
                    device,
                    max_seq_len=max_seq_len,
                    verbose=verbose,
                )
    return results


def print_vqa_results(title: str, results: VQAResults) -> None:
    print(title)
    for task, result in results.items():
        if isinstance(result, tuple):
            correct, total = result
            print(f"{task}: EM={correct / total:.4f}  (n={total})")
            continue
        protocol = result["protocol"]
        print(
            f"{task}: {protocol['split']} {protocol['selection']} ({protocol['profile']})"
        )
        for group, stats in (
            ("overall", result["overall"]),
            *result["by_type"].items(),
        ):
            if stats["count"]:
                print(
                    f"  {group}: VQA Accuracy={stats['vqa_accuracy']:.4f}  EM={stats['exact_match']:.4f}  (n={stats['count']})"
                )
        stats = result["overall"]
        print(f"  mean_words={stats['mean_words']:.4f}")
        for metric in (
            "mean_generated_tokens",
            "reached_max_new_tokens_rate",
            "length_limited_rate",
        ):
            value = stats[metric]
            display = "n/a" if value is None else f"{value:.4f}"
            print(f"  {metric}={display}  (n={stats[metric + '_count']})")


def evaluate_coco_score_dataset(
    *,
    model: Any,
    processor: Any,
    dataset_name: str,
    device: str,
    n_samples: int,
    max_seq_len: int | None,
) -> dict[str, float]:
    """
    Evaluate a COCO-score-compatible VLM dataset.

    Args:
        model: Model to evaluate.
        processor: Hugging Face processor paired with the model.
        dataset_name: Dataset key accepted by the shared VLM evaluation helper.
        device: Device string used for inference.
        n_samples: Number of samples to evaluate. -1 means the full dataset.
        max_seq_len: Optional maximum text sequence length.

    Returns:
        COCO-style metric values returned by the shared evaluation helper.
    """
    dataset, _ = get_dataset(dataset_name, role=EVALUATION_ROLE, n=n_samples)
    return get_coco_scores_on_dataset(
        model=model,
        processor=processor,
        dataset_name=dataset_name,
        ds=dataset,
        device=device,
        max_seq_len=max_seq_len,
    )


def evaluate_coco(
    *,
    model: Any,
    processor: Any,
    device: str,
    n_samples: int,
    max_seq_len: int | None,
    dataset_name: str = "coco",
) -> dict[str, float]:
    """
    Evaluate a COCO-score-compatible captioning dataset.

    Args:
        model: Model to evaluate.
        processor: Hugging Face processor paired with the model.
        device: Device string used for inference.
        n_samples: Number of samples to evaluate. -1 means the full dataset.
        max_seq_len: Optional maximum text sequence length.
        dataset_name: Dataset key accepted by the shared COCO-score helper.

    Returns:
        COCO-style metric values.
    """
    return evaluate_coco_score_dataset(
        model=model,
        processor=processor,
        dataset_name=dataset_name,
        device=device,
        n_samples=n_samples,
        max_seq_len=max_seq_len,
    )


def evaluate_llava_bench(
    *,
    model: Any,
    processor: Any,
    device: str,
    n_samples: int,
    max_seq_len: int | None,
) -> dict[str, float]:
    """
    Evaluate LLaVA-Bench-in-the-Wild with legacy COCO-style metrics.

    LLaVA-Bench is open-ended natural QA, so CIDEr/BLEU should only be used as
    a legacy diagnostic signal. Use the judge-based LLaVA-Bench path for
    benchmark-style scoring.

    Args:
        model: Model to evaluate.
        processor: Hugging Face processor paired with the model.
        device: Device used for inference.
        n_samples: Number of samples to evaluate. -1 means the full dataset.
        max_seq_len: Optional maximum text sequence length.

    Returns:
        COCO-style metric values.
    """
    return evaluate_coco_score_dataset(
        model=model,
        processor=processor,
        dataset_name="llava_bench",
        device=device,
        n_samples=n_samples,
        max_seq_len=max_seq_len,
    )


def print_coco_score_results(title: str, results: dict[str, float]) -> None:
    """
    Print COCO-style score results while keeping count fields readable.

    Args:
        title: Section title to print before metrics.
        results: Metric mapping returned by a COCO-style evaluation helper.
    """
    print(title)
    for metric, value in results.items():
        if isinstance(value, int):
            print(f"{metric:<14} {value:d}")
        else:
            print(f"{metric:<14} {float(value):.3f}")


def evaluate_vlm_text_ppl(
    *,
    model: Any,
    processor: Any,
    dataset_name: str,
    split: str,
    device: str,
    stride: int,
    max_seq_len: int,
    show_progress: bool,
) -> float:
    dataset, _ = get_dataset(dataset_name, role=EVALUATION_ROLE, split=split, n=-1)
    return float(
        evaluate_ppl(
            model=model,
            tokenizer=processor.tokenizer,
            ds=dataset,
            device=device,
            stride=stride,
            max_seq_len=max_seq_len,
            show_progress=show_progress,
        )
    )


def evaluate_vlm_text_ppl_chat_prefix(
    *,
    model: Any,
    processor: Any,
    dataset_name: str,
    split: str,
    device: str,
    stride: int,
    max_seq_len: int,
    show_progress: bool = True,
) -> float:
    """Evaluate conditional perplexity using chat-prefix protocol.

    A preceding text span is placed in a user prompt via
    ``apply_chat_template``.  Only the reference assistant continuation is
    scored; chat/control/prompt tokens are context and are not scored.

    This is the natural evaluation for instruction-tuned models (e.g. Gemma 4
    IT) where the raw token-stream PPL is not directly comparable because the
    model expects chat-formatted input.

    Args:
        model: Model to evaluate.
        processor: Hugging Face processor paired with the model.
        dataset_name: Dataset key accepted by the shared VLM evaluation helper.
        split: Dataset split to load.
        device: Device string used for inference.
        stride: stride for evaluation.
        max_seq_len: max seq_len for evaluation.
        show_progress: Whether to show a progress bar.

    Returns:
        Conditional perplexity score.
    """
    dataset, _ = get_dataset(dataset_name, role=EVALUATION_ROLE, split=split, n=-1)
    return float(
        evaluate_ppl_chat_prefix(
            model=model,
            processor=processor,
            ds=dataset,
            device=device,
            stride=stride,
            max_seq_len=max_seq_len,
            show_progress=show_progress,
        )
    )
