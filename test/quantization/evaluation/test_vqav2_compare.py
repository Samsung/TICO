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

import unittest

from tico.quantization.evaluation.vqav2_compare import compare, judge_run
from tico.quantization.evaluation.vqav2_records import Row, score_row
from tico.quantization.evaluation.vqav2_score import DEFAULT_PROFILE


class FakeJudge:
    protocol: Row = {"modality": "image", "revision": "synthetic"}

    def __init__(self, **overrides: str | None):
        self.calls: list[tuple[int, str]] = []
        self.overrides = overrides

    def judge(self, row: Row) -> Row:
        candidate = row["prediction"]
        self.calls.append((row["question_id"], candidate))
        expected = "incorrect" if candidate in ("no", "chair", "blue") else "correct"
        return {"verdict": self.overrides.get(candidate, expected)}


class TestVQAv2Compare(unittest.TestCase):
    def setUp(self):
        data = [
            (1, 10, "yes/no", ["yes"] * 9 + ["no"], "no", "yes"),
            (2, 10, "other", ["sofa"] * 10, "chair", "couch"),
            (3, 11, "number", ["2"] * 10, "2", "Two."),
            (4, 12, "other", ["red"] * 10, "blue", "red"),
            (5, 13, None, ["cat"] * 10, "cat", "cat"),
        ]
        self.a: dict[str, Row] = {}
        self.b: dict[str, Row] = {}
        protocol = {
            "dataset": "synthetic",
            "split": "validation",
            "prompt": "tico",
            "profile": DEFAULT_PROFILE,
        }
        for qid, image_id, kind, answers, a, b in data:
            example = dict(
                question_id=qid,
                image_id=image_id,
                question=f"Q{qid}",
                answer_type=kind,
                answers=answers,
            )
            self.a[str(qid)] = score_row(example, a, protocol)
            self.b[str(qid)] = score_row(example, b, dict(protocol))
        self.b = dict(reversed(self.b.items()))
        self.judge = FakeJudge()

    def test_all(self):
        emitted: list[Row] = []
        result = compare(self.a, self.b, judge=self.judge, emit=emitted.append)
        self.assertEqual(len(emitted), 9)
        self.assertEqual(self.judge.calls.count((5, "cat")), 1)
        scores = result["overall"]
        for name, vqa, semantic in (("a", 0.46, 0.40), ("b", 0.80, 1.0)):
            self.assertEqual(scores[name]["exact_match"], 0.60)
            self.assertAlmostEqual(scores[name]["vqa_accuracy"], vqa)
            self.assertEqual(scores[name]["semantic_accuracy"], semantic)
        self.assertEqual(scores["delta"]["semantic_accuracy"], 0.6)
        self.assertAlmostEqual(scores["delta"]["vqa_accuracy"], 0.34)
        self.assertEqual(
            scores["em_pairs"],
            {"both_correct": 2, "a_only": 1, "b_only": 1, "neither": 1},
        )
        self.assertEqual(
            scores["semantic_pairs"],
            {
                "valid": 5,
                "both_correct": 2,
                "a_only": 0,
                "b_only": 3,
                "neither": 0,
                "coverage": 1.0,
                "failed": 0,
                "skipped": 0,
            },
        )
        self.assertEqual(scores["em_disagreements"]["count"], 2)
        self.assertEqual(scores["em_disagreements"]["delta"]["semantic_accuracy"], 0.5)
        review = result["review"]
        self.assertEqual(review["a"]["em_only"], [1])
        self.assertEqual(review["b"]["judge_only"], [2, 3])
        self.assertEqual(review["em_disagreements"], [3, 4])
        self.assertEqual(review["semantic_disagreements"], [1, 2, 4])

    def test_different_predictions(self):
        result = compare(
            self.a, self.b, judge=self.judge, scope="different_predictions"
        )
        self.assertEqual(len(self.judge.calls), 8)
        scores = result["overall"]
        subset = scores["different_predictions"]
        self.assertEqual(subset["count"], 4)
        self.assertEqual(subset["semantic_pairs"]["coverage"], 1)
        self.assertEqual(scores["semantic_pairs"]["skipped"], 1)
        self.assertEqual(subset["delta"]["semantic_accuracy"], 0.75)
        self.assertEqual(scores["delta"]["semantic_accuracy"], 0.6)
        for run in ("a", "b"):
            self.assertIsNone(scores[run]["semantic_accuracy"])
            self.assertEqual(scores[run]["skipped"], 1)
            self.assertEqual(scores[run]["failed"], 0)
            self.assertEqual(scores[run]["coverage"], 0.8)
        by_type = result["by_type"]
        self.assertEqual(by_type["unknown"]["count"], 1)
        self.assertEqual(by_type["unknown"]["delta"]["semantic_accuracy"], 0)
        self.assertEqual(by_type["other"]["delta"]["semantic_accuracy"], 1)
        self.assertEqual(by_type["other"]["count"], 2)
        self.assertEqual(by_type["other"]["em_disagreements"]["count"], 1)
        self.assertEqual(by_type["number"]["semantic_pairs"]["both_correct"], 1)
        self.assertEqual(by_type["yes/no"]["semantic_pairs"]["b_only"], 1)
        reverse = compare(self.b, self.a, judge=self.judge)
        self.assertEqual(reverse["overall"]["delta"]["semantic_accuracy"], -0.6)

    def test_all_identical(self):
        report = compare(
            self.a, self.a, judge=self.judge, scope="different_predictions"
        )
        self.assertEqual(self.judge.calls, [])
        self.assertEqual(report["overall"]["delta"]["semantic_accuracy"], 0)
        self.assertIsNone(report["overall"]["a"]["semantic_accuracy"])
        self.assertIsNone(
            report["overall"]["different_predictions"]["delta"]["semantic_accuracy"]
        )

    def test_different_raw_strings_even_if_em_matches(self):
        self.b["5"]["prediction"] = "cat "
        report = compare(
            self.a, self.b, judge=self.judge, scope="different_predictions"
        )
        self.assertIn((5, "cat "), self.judge.calls)
        self.assertIn((5, "cat"), self.judge.calls)
        self.assertEqual(report["overall"]["different_predictions"]["count"], 5)

    def test_single_run_ambiguous_and_failed(self):
        result = judge_run(self.b, judge=FakeJudge(couch=None, red="ambiguous"))
        scores = result["overall"]
        self.assertEqual(scores["correct"], 3)
        self.assertEqual(scores["ambiguous"], 1)
        self.assertEqual(scores["valid"], 4)
        self.assertEqual(scores["failed"], 1)
        self.assertEqual(scores["coverage"], 0.8)
        self.assertEqual(scores["semantic_accuracy_valid"], 0.75)
        self.assertIsNone(scores["semantic_accuracy"])
        self.assertEqual(result["review"]["failed"], [2])
        self.assertEqual(result["review"]["ambiguous"], [4])
        self.assertEqual(result["review"]["judge_only"], [3])

    def test_failed_difference_has_no_full_delta(self):
        result = compare(self.a, self.b, judge=FakeJudge(chair=None))
        self.assertEqual(result["overall"]["semantic_pairs"]["valid"], 4)
        self.assertEqual(result["overall"]["semantic_pairs"]["failed"], 1)
        self.assertEqual(result["overall"]["semantic_pairs"]["coverage"], 0.8)
        self.assertIsNone(result["overall"]["delta"]["semantic_accuracy"])
        self.assertIsNone(result["by_type"]["other"]["delta"]["semantic_accuracy"])
        self.assertEqual(result["by_type"]["yes/no"]["delta"]["semantic_accuracy"], 1)
        self.assertEqual(result["overall"]["b"]["semantic_accuracy"], 1)

    def test_failed_identical_does_not_change_delta(self):
        result = compare(self.a, self.b, judge=FakeJudge(cat=None))
        overall = result["overall"]
        self.assertIsNone(overall["a"]["semantic_accuracy"])
        self.assertIsNone(overall["b"]["semantic_accuracy"])
        self.assertEqual(overall["semantic_pairs"]["failed"], 1)
        self.assertEqual(overall["delta"]["semantic_accuracy"], 0.6)

    def test_no_judge_and_protocol_differences(self):
        self.b["1"]["answers"].reverse()
        for row in self.b.values():
            row["protocol"].update(prompt="lmms", generation={"max_new_tokens": 100})
        result = compare(self.a, self.b)
        self.assertIsNone(result["judge_protocol"])
        self.assertEqual(result["protocol_differences"], ["generation", "prompt"])
        self.assertNotIn("semantic_accuracy", result["overall"]["delta"])

    def _set_splits(self, left: str, right: str) -> None:
        for row in self.a.values():
            row["protocol"]["split"] = left
        for row in self.b.values():
            row["protocol"]["split"] = right

    def test_known_split_aliases_preserve_both_protocols(self):
        for left, right in (("validation", "val2014"), ("train2014", "train")):
            with self.subTest(left=left, right=right):
                self._set_splits(left, right)
                result = compare(self.a, self.b)
                self.assertEqual(result["a_protocol"]["split"], left)
                self.assertEqual(result["b_protocol"]["split"], right)
                self.assertEqual(result["protocol_differences"], ["split"])

    def test_split_conflicts_before_judging(self):
        for left, right in (
            ("train2014", "val2014"),
            ("train", "train2017"),
            ("custom2014", "custom"),
        ):
            with self.subTest(left=left, right=right):
                self._set_splits(left, right)
                with self.assertRaisesRegex(ValueError, f"split.*{left!r}.*{right!r}"):
                    compare(self.a, self.b, judge=self.judge)
        self.assertEqual(self.judge.calls, [])

    def test_image_id_keys_preserve_original_types(self):
        self.a["5"]["image_id"] = 17
        self.b["5"]["image_id"] = "17"
        result = compare(self.a, self.b, judge=self.judge)
        self.assertEqual(result["overall"]["delta"]["semantic_accuracy"], 0.6)
        self.assertEqual(self.judge.calls.count((5, "cat")), 1)
        self.assertEqual(self.a["5"]["image_id"], 17)
        self.assertEqual(self.b["5"]["image_id"], "17")

    def test_invalid_or_different_image_ids_before_judging(self):
        self.a["5"]["image_id"] = 17
        for image_id in ("18", "017", True, "", " "):
            with self.subTest(image_id=image_id):
                self.b["5"]["image_id"] = image_id
                with self.assertRaisesRegex(ValueError, "image_id.*question_id=5"):
                    compare(self.a, self.b, judge=self.judge)
        self.assertEqual(self.judge.calls, [])

    def test_strict_validation_before_any_judgment(self):
        for field, value in (
            ("question", "Q"),
            ("image_id", 100),
            ("image_id", None),
            ("answer_type", "other"),
            ("question_id", 2),
            ("answers", ["yes"] * 8 + ["no"] * 2),
        ):
            with (
                self.subTest(field=field, value=value),
                self.assertRaisesRegex(ValueError, field),
            ):
                b = {**self.b, "1": {**self.b["1"], field: value}}
                compare(self.a, b, judge=self.judge)
        for field in ("dataset", "config", "split", "profile"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                b = {
                    key: {**row, "protocol": {**row["protocol"], field: "changed"}}
                    for key, row in self.b.items()
                }
                compare(self.a, b, judge=self.judge)
        with self.assertRaisesRegex(ValueError, "scope"):
            compare(self.a, self.b, judge=self.judge, scope="em_only")
        self.b.pop("1")
        with self.assertRaisesRegex(ValueError, "A only=.*1"):
            compare(self.a, self.b, judge=self.judge)
        self.assertEqual(self.judge.calls, [])
