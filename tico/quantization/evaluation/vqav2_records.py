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

"""Shared VQAv2 sample schema, streaming summaries and local file handling."""

import json
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from tico.quantization.evaluation.vqav2_score import (
    DEFAULT_PROFILE,
    extract_answers,
    score,
)

Row = dict[str, Any]
GROUPS = ("yes/no", "number", "other", "unknown")
SCHEMA_VERSION = 1
EM_VERSION = "tico_v1"
_SOURCE_FIELDS = ("dataset", "config", "split")
_SPLIT_ALIASES = {"train2014": "train", "val2014": "validation"}


def source_key(field: str, value: str) -> str:
    """Compare known VQAv2 split aliases without rewriting the recorded names."""
    return _SPLIT_ALIASES.get(value, value) if field == "split" else value


def _merge_source(source: Row, other: Row, location: str) -> None:
    """Fill missing source fields and reject contradictory evidence."""
    for field in _SOURCE_FIELDS:
        value = other.get(field)
        if value is None:
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Invalid {field} at {location}")
        previous = source.get(field)
        if previous is None:
            source[field] = value
        elif source_key(field, previous) != source_key(field, value):
            raise ValueError(
                f"Conflicting {field} at {location}: {previous!r} vs {value!r}"
            )


def validate_public_metadata(value: Any) -> None:
    """Reject common private fields before re-emitting imported protocols."""
    if isinstance(value, dict):
        for key, child in value.items():
            if key.lower() in {
                "image",
                "images",
                "pixel_values",
                "authorization",
                "api_key",
                "token",
                "hf_token",
                "access_token",
                "password",
                "secret",
                "credentials",
            }:
                raise ValueError(
                    f"Private field {key!r} is not allowed in VQAv2 metadata"
                )
            validate_public_metadata(child)
    elif isinstance(value, list):
        for child in value:
            validate_public_metadata(child)


def id_key(value: Any, name: str = "question_id") -> str:
    if type(value) not in (int, str) or not str(value).strip():
        raise ValueError(f"Missing or invalid {name}: {value!r}")
    return str(value)


def answer_group(row: Row) -> str:
    kind = row.get("answer_type")
    return kind if kind in GROUPS else "unknown"


# Missing observations (in particular an unknown stopping rule) never count as False.
_DIAGNOSTICS = {
    "generated_tokens": "mean_generated_tokens",
    "reached_max_new_tokens": "reached_max_new_tokens_rate",
    "length_limited": "length_limited_rate",
}
_OUTPUT_FIELDS = frozenset(_DIAGNOSTICS).union(
    {
        "stop_reason",
        "eos_observed",
        "max_new_tokens",
        "eos_token_ids",
        "generated_token_ids",
    }
)


def score_row(
    example: Row, prediction: str, protocol: Row, diagnostics: Row | None = None
) -> Row:
    """Recompute every score from raw values. Never copy arbitrary example fields."""
    qid = example.get("question_id")
    id_key(qid)
    if example.get("image_id") is not None:
        id_key(example["image_id"], f"image_id for question_id={qid}")
    for field in ("question", "answer_type", "question_type"):
        if example.get(field) is not None and not isinstance(example[field], str):
            raise ValueError(f"Invalid {field} for question_id={qid}")
    if diagnostics:
        validate_public_metadata(diagnostics)
    result = score(prediction, example.get("answers"), qid, protocol["profile"])
    return {
        "protocol": protocol,
        "question_id": qid,
        "image_id": example.get("image_id"),
        "question": example.get("question"),
        "answer_type": example.get("answer_type"),
        "question_type": example.get("question_type"),
        "prediction": prediction,
        **result,
        "diagnostics": {
            key: value
            for key, value in (diagnostics or {}).items()
            if key in _OUTPUT_FIELDS
        },
    }


def _metrics(sums: Counter) -> Row:
    count = sums["count"]
    metrics: Row = {"count": count}
    for key in ("vqa_accuracy", "exact_match", "mean_words", *_DIAGNOSTICS.values()):
        n = sums[key + "_count"] if key in _DIAGNOSTICS.values() else count
        metrics[key] = sums[key] / n if n else None
        if key in _DIAGNOSTICS.values():
            metrics[key + "_count"] = n
    return metrics


def summarize(rows: Iterable[Row]) -> Row:
    """Consume a scored stream once without retaining images or per-sample results."""
    totals: Counter = Counter()
    groups: dict[str, Counter] = {key: Counter() for key in GROUPS}
    for row in rows:
        values = {
            "count": 1,
            "vqa_accuracy": row["vqa_accuracy"],
            "exact_match": int(row["exact_match"]),
            "mean_words": len(row["prediction"].split()),
        }
        for key, metric in _DIAGNOSTICS.items():
            value = row.get("diagnostics", {}).get(key)
            if value is None:
                continue
            valid = type(value) is bool
            if key == "generated_tokens":
                valid = type(value) is int and value >= 0
            if not valid:
                raise ValueError(f"Invalid {key} for question_id={row['question_id']}")
            values[metric] = int(value)
            values[metric + "_count"] = 1
        totals.update(values)
        groups[answer_group(row)].update(values)
    return {
        "overall": _metrics(totals),
        "by_type": {key: _metrics(sums) for key, sums in groups.items()},
    }


def parse_json(text: str, *, location: str | None = None) -> Any:
    """Reject duplicate keys in each object before decoding discards them."""

    def unique_object(pairs: list[tuple[str, Any]]) -> Row:
        obj: Row = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"Duplicate JSON key {key!r}")
            obj[key] = value
        return obj

    try:
        return json.loads(text, object_pairs_hook=unique_object)
    except ValueError as exc:
        if location is None:
            raise
        raise ValueError(f"{location}: {exc}") from None


def read_jsonl(path: Path) -> Iterator[Row]:
    if path.name.endswith(".partial"):
        raise ValueError(f"Refusing incomplete run: {path}")
    with path.open(encoding="utf-8") as src:
        for number, line in enumerate(src, 1):
            if line.strip():
                row = parse_json(line, location=f"{path}:{number}")
                if not isinstance(row, dict):
                    raise ValueError(f"Expected object at {path}:{number}")
                yield row


def _read_rows(path: Path) -> tuple[Iterator[Row], Row]:
    if path.suffix != ".json":
        return read_jsonl(path), {}
    data = parse_json(path.read_text(encoding="utf-8"), location=str(path))
    source = {}
    if isinstance(data, dict):
        # The official data_type names the image collection, not the VQA dataset.
        source["split"] = data.get("data_subtype")
        data = data.get("annotations")
    if not isinstance(data, list) or not all(isinstance(x, dict) for x in data):
        raise ValueError(f"Expected a JSON list or annotations array in {path}")
    return iter(data), source


def _index(rows: Iterable[Row]) -> dict[str, Row]:
    index = {}
    for row in rows:
        key = id_key(row.get("question_id"))
        if key in index:
            raise ValueError(f"Duplicate question_id={key}")
        index[key] = row
    if not index:
        raise ValueError("No VQAv2 rows")
    return index


class Annotations:
    """Index the labels once, even when joining two runs for comparison."""

    def __init__(self, path: Path):
        self.path = path
        rows, self.source = _read_rows(path)
        self.rows = _index(rows)


def _annotate(row: Row, annotations: dict[str, Row], source: Row) -> Row:
    key = id_key(row.get("question_id"))
    if key not in annotations:
        raise ValueError(f"No annotation for question_id={key}")
    result = row.copy()
    annotation = annotations[key]
    protocol = annotation.get("protocol", {})
    if not isinstance(protocol, dict):
        raise ValueError(f"Invalid annotation protocol for question_id={key}")
    _merge_source(source, protocol, f"question_id={key}")
    for field in ("question", "image_id", "answers", "answer_type", "question_type"):
        if annotation.get(field) is None:
            continue
        if row.get(field) is not None:
            if field == "answers":
                same = Counter(extract_answers(row[field], key)) == Counter(
                    extract_answers(annotation[field], key)
                )
            elif field == "image_id":
                name = f"image_id for question_id={key}"
                same = id_key(row[field], name) == id_key(annotation[field], name)
            else:
                same = row[field] == annotation[field]
            if not same:
                raise ValueError(f"Conflicting {field} for question_id={key}")
        else:
            result[field] = annotation[field]
    return result


def _effective_protocol(original: Row, source: Row, profile: str | None) -> Row:
    """Keep the original spelling of each validated source field on rescoring."""
    validate_public_metadata(original)
    if original.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
        raise ValueError("Unsupported VQAv2 prediction schema")
    effective = {"schema_version": SCHEMA_VERSION, "selection": "imported", **original}
    for field, value in source.items():
        if effective.get(field) is None:
            effective[field] = value
    previous = original.get("profile")
    if previous and profile and profile != previous:
        effective["source_profile"] = previous
    effective["profile"] = profile or previous or DEFAULT_PROFILE
    if original.get("exact_match_version", EM_VERSION) != EM_VERSION:
        effective["source_exact_match_version"] = original["exact_match_version"]
    effective["exact_match_version"] = EM_VERSION
    return effective


def iter_predictions(
    path: Path,
    *,
    annotations: Path | Annotations | None = None,
    profile: str | None = None,
    dataset: str | None = None,
    config: str | None = None,
    split: str | None = None,
) -> Iterator[Row]:
    """Stream native JSONL or join external predictions with local annotations."""
    predictions, header = _read_rows(path)
    source: Row = {}
    _merge_source(source, header, str(path))
    if isinstance(annotations, Path):
        annotations = Annotations(annotations)
    if annotations is not None:
        _merge_source(source, annotations.source, str(annotations.path))
    options = {"dataset": dataset, "config": config, "split": split}
    _merge_source(source, options, str(annotations.path if annotations else path))
    # Only file headers and CLI options supply defaults for every question.
    defaults = source.copy()
    protocol = None
    effective = None
    for raw in predictions:
        row_source = defaults.copy()
        row = _annotate(raw, annotations.rows, row_source) if annotations else raw
        qid = id_key(row.get("question_id"))
        if (
            "prediction" in row
            and "answer" in row
            and row["prediction"] != row["answer"]
        ):
            raise ValueError(f"Conflicting predictions for question_id={qid}")
        prediction = row.get("prediction", row.get("answer"))
        if not isinstance(prediction, str):
            raise ValueError(f"Missing or invalid prediction for question_id={qid}")
        original = row.get("protocol", {})
        if not isinstance(original, dict):
            raise ValueError(f"Invalid VQAv2 protocol for question_id={qid}")
        location = f"question_id={qid}"
        _merge_source(source, row_source, location)
        _merge_source(source, original, location)
        # Check consistency across rows without inheriting a previous row's
        # source. Preserve the prediction's spelling in the published protocol.
        signature = {**original, **row_source}
        for field in _SOURCE_FIELDS:
            value = signature.get(field)
            signature[field] = source_key(field, value) if value is not None else None
        if effective is None:
            protocol = signature
            effective = _effective_protocol(original, row_source, profile)
        elif signature != protocol:
            raise ValueError(f"Mixed protocols at question_id={qid}")
        diagnostics = row.get("diagnostics")
        if diagnostics is not None and not isinstance(diagnostics, dict):
            raise ValueError(f"Invalid diagnostics for question_id={qid}")
        yield score_row(row, prediction, effective, diagnostics)


def load_predictions(path: Path, **kwargs: Any) -> dict[str, Row]:
    """Index by question ID for paired comparison or review."""
    return _index(iter_predictions(path, **kwargs))


@contextmanager
def output_run(
    directory: Path | None, filename: str | None
) -> Iterator[tuple[Callable[[Row], None], Row]]:
    """Reserve a new directory exclusively. Publish reusable data only on success."""
    summary: Row = {}
    if directory is None:
        yield lambda row: None, summary
        return
    directory.mkdir(parents=True, exist_ok=False)
    summary_tmp = directory / "summary.json.partial"
    data_tmp = directory / f"{filename}.partial"
    try:
        if filename:
            with data_tmp.open("x", encoding="utf-8") as dst:

                def emit(row: Row) -> None:
                    dst.write(
                        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                    )

                yield emit, summary
        else:
            yield lambda row: None, summary
        summary_tmp.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        summary_tmp.rename(directory / "summary.json")
        if filename:
            data_tmp.rename(directory / filename)
    finally:
        data_tmp.unlink(missing_ok=True)
        summary_tmp.unlink(missing_ok=True)


def report_predictions(rows: Iterable[Row], directory: Path | None) -> Row:
    """Summarize and optionally save a complete prediction run."""
    with output_run(directory, "predictions.jsonl") as (emit, summary):

        def records() -> Iterator[Row]:
            seen: set[str] = set()
            for row in rows:
                key = id_key(row["question_id"])
                if key in seen:
                    raise ValueError(f"Duplicate question_id={key}")
                seen.add(key)
                if "protocol" not in summary:
                    validate_public_metadata(row["protocol"])
                    summary["protocol"] = row["protocol"]
                elif summary["protocol"] != row["protocol"]:
                    raise ValueError(f"Mixed protocols at question_id={key}")
                emit(row)
                yield row
            if not seen:
                raise ValueError("No VQAv2 rows")

        summary.update(summarize(records()))
    return summary
