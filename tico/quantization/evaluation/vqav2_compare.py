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

"""Compare rescored VQAv2 runs by question ID, with optional independent judgments."""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Protocol

from tico.quantization.evaluation.vqav2_records import (
    answer_group,
    GROUPS,
    id_key,
    Row,
    source_key,
    summarize,
)

Rows = dict[str, Row]


class SemanticJudge(Protocol):
    @property
    def protocol(self) -> Row: ...

    def judge(self, row: Row) -> Row: ...


def _validate(rows: Rows) -> Row:
    if not rows:
        raise ValueError("Expected a non-empty VQAv2 run.")
    protocol = next(iter(rows.values()))["protocol"]
    for key, row in rows.items():
        if id_key(row.get("question_id")) != key:
            raise ValueError(f"Invalid question_id for key {key!r}.")
        if row["protocol"] != protocol:
            raise ValueError(f"Mixed protocols at question_id={key}.")
        id_key(row.get("image_id"), f"image_id for question_id={key}")
        if not isinstance(row.get("question"), str) or not row["question"].strip():
            raise ValueError(f"Missing question for question_id={key}.")
    return protocol


def _validate_pair(a: Rows, b: Rows, pa: Row, pb: Row) -> None:
    for field in ("dataset", "split", "config", "profile"):
        value = pa.get(field)
        other = pb.get(field)
        if field == "config" and value is None and other is None:
            continue
        if (
            not isinstance(value, str)
            or not value.strip()
            or not isinstance(other, str)
            or not other.strip()
            or source_key(field, value) != source_key(field, other)
        ):
            raise ValueError(
                f"Incompatible {field}: A={value!r} (question_id={next(iter(a))}), "
                f"B={other!r} (question_id={next(iter(b))})."
            )
    if a.keys() != b.keys():
        raise ValueError(
            f"Unmatched question_id values: A only={sorted(a.keys() - b.keys())[:5]}, "
            f"B only={sorted(b.keys() - a.keys())[:5]}."
        )
    for key, left in a.items():
        right = b[key]
        if id_key(left["image_id"]) != id_key(right["image_id"]):
            raise ValueError(f"Mismatched image_id for question_id={key}.")
        for field in ("question", "answer_type"):
            if left.get(field) != right.get(field):
                raise ValueError(f"Mismatched {field} for question_id={key}.")
        if Counter(left["answers"]) != Counter(right["answers"]):
            raise ValueError(
                f"Mismatched answers or frequencies for question_id={key}."
            )


def _grouped(rows: Rows, report: Callable[[list[str]], Row]) -> Row:
    groups: dict[str, list[str]] = {name: [] for name in GROUPS}
    for key, row in rows.items():
        groups[answer_group(row)].append(key)
    return {
        "overall": report(list(rows)),
        "by_type": {name: report(ids) for name, ids in groups.items()},
    }


def _pairs(counts: Counter[tuple[bool, bool]]) -> Row:
    return {
        "both_correct": counts[True, True],
        "a_only": counts[True, False],
        "b_only": counts[False, True],
        "neither": counts[False, False],
    }


class _Run:
    """Keep only verdicts in memory. Absence means skipped, None means failed."""

    def __init__(self, rows: Rows, judge: SemanticJudge | None):
        self.rows = rows
        self.protocol = _validate(rows)
        self.judge = judge
        self.verdicts: dict[str, str | None] = {}

    def evaluate(self, key: str, emit: Callable[[Row], None] | None) -> None:
        assert self.judge is not None
        result = self.judge.judge(self.rows[key])
        self.verdicts[key] = result["verdict"]
        if emit is not None:
            emit(result)

    def review(self) -> Row:
        review: dict[str, list[Any]] = {
            "failed": [],
            "ambiguous": [],
            "em_only": [],
            "judge_only": [],
        }
        for key, verdict in self.verdicts.items():
            row = self.rows[key]
            qid = row["question_id"]
            if verdict is None:
                review["failed"].append(qid)
                continue
            if verdict == "ambiguous":
                review["ambiguous"].append(qid)
            if row["exact_match"] != (verdict == "correct"):
                review["em_only" if row["exact_match"] else "judge_only"].append(qid)
        return review

    def metrics(self, ids: list[str]) -> Row:
        count = len(ids)
        stats = summarize(self.rows[key] for key in ids)["overall"]
        if self.judge is not None:
            counts = Counter(self.verdicts[key] for key in ids if key in self.verdicts)
            valid = sum(counts.values()) - counts[None]
            score = counts["correct"] / valid if valid else None
            stats.update(
                correct=counts["correct"],
                incorrect=counts["incorrect"],
                ambiguous=counts["ambiguous"],
                valid=valid,
                failed=counts[None],
                skipped=count - sum(counts.values()),
                coverage=valid / count if count else None,
                semantic_accuracy_valid=score,
                semantic_accuracy=score if valid == count else None,
            )
        return stats


def judge_run(
    a: Rows, *, judge: SemanticJudge, emit: Callable[[Row], None] | None = None
) -> Row:
    """Judge one prediction per question and report both directions of EM changes."""
    run = _Run(a, judge)
    for key in a:
        run.evaluate(key, emit)
    return {
        "protocol": run.protocol,
        "judge_protocol": judge.protocol,
        **_grouped(a, run.metrics),
        "review": run.review(),
    }


def _paired_metrics(a: _Run, b: _Run, ids: list[str], different: set[str]) -> Row:
    left, right = a.metrics(ids), b.metrics(ids)
    delta = {
        metric: right[metric] - left[metric] if ids else None
        for metric in ("exact_match", "vqa_accuracy")
    }
    report = {
        "count": len(ids),
        "a": left,
        "b": right,
        "delta": delta,
        "em_pairs": _pairs(
            Counter(
                (a.rows[key]["exact_match"], b.rows[key]["exact_match"]) for key in ids
            )
        ),
    }
    if a.judge is not None:
        pairs: Counter[tuple[bool, bool]] = Counter()
        complete = True
        for key in ids:
            va, vb = a.verdicts.get(key), b.verdicts.get(key)
            if va is not None and vb is not None:
                pairs[va == "correct", vb == "correct"] += 1
            elif key in different:
                complete = False
        matrix = _pairs(pairs)
        valid = sum(pairs.values())
        report["semantic_pairs"] = {
            **matrix,
            "valid": valid,
            "skipped": left["skipped"],
            "failed": len(ids) - valid - left["skipped"],
            "coverage": valid / len(ids) if ids else None,
        }
        # Identical inputs contribute zero even if omitted. Never extrapolate
        # from a partially judged set of differing predictions.
        delta["semantic_accuracy"] = (
            (matrix["b_only"] - matrix["a_only"]) / len(ids)
            if ids and complete
            else None
        )
    return report


def compare(
    a: Rows,
    b: Rows,
    *,
    judge: SemanticJudge | None = None,
    scope: str = "all",
    emit: Callable[[Row], None] | None = None,
) -> Row:
    """Strictly pair two runs and report B minus A on each stated denominator."""
    if scope not in ("all", "different_predictions"):
        raise ValueError(f"Invalid comparison scope {scope!r}.")
    left, right = _Run(a, judge), _Run(b, judge)
    _validate_pair(a, b, left.protocol, right.protocol)
    different = {key for key in a if a[key]["prediction"] != b[key]["prediction"]}
    em_diff = [key for key in a if a[key]["exact_match"] != b[key]["exact_match"]]
    review: Row = {"em_disagreements": [a[key]["question_id"] for key in em_diff]}
    if judge is not None:
        for key in a:
            if key not in different and scope == "different_predictions":
                continue
            left.evaluate(key, emit)
            if key in different:
                right.evaluate(key, emit)
            else:
                right.verdicts[key] = left.verdicts[key]
        review.update(
            a=left.review(),
            b=right.review(),
            semantic_disagreements=[
                a[key]["question_id"]
                for key, va in left.verdicts.items()
                if va is not None
                and right.verdicts[key] is not None
                and (va == "correct") != (right.verdicts[key] == "correct")
            ],
        )

    em_ids = set(em_diff)

    def report(ids: list[str]) -> Row:
        return {
            **_paired_metrics(left, right, ids, different),
            "different_predictions": _paired_metrics(
                left, right, [key for key in ids if key in different], different
            ),
            "em_disagreements": _paired_metrics(
                left, right, [key for key in ids if key in em_ids], different
            ),
        }

    return {
        "scope": scope,
        "a_protocol": left.protocol,
        "b_protocol": right.protocol,
        "protocol_differences": sorted(
            name
            for name in left.protocol.keys() | right.protocol.keys()
            if left.protocol.get(name) != right.protocol.get(name)
        ),
        "judge_protocol": judge.protocol if judge is not None else None,
        **_grouped(a, report),
        "review": review,
    }
