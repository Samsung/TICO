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

import copy
import unittest

from tico.quantization.evaluation.vqav2_score import score


class TestVQAv2Score(unittest.TestCase):
    def test_consensus_excludes_one_annotator_by_index(self):
        for matches in range(11):
            with self.subTest(matches=matches):
                references = ["yes"] * matches + ["no"] * (10 - matches)
                scores = []
                for i in range(10):
                    votes = sum(
                        answer == "yes" for j, answer in enumerate(references) if j != i
                    )
                    scores.append(min(1.0, votes / 3))
                result = score("yes", references, 7)
                self.assertEqual(result["matches"], matches)
                self.assertAlmostEqual(result["vqa_accuracy"], sum(scores) / 10)
                self.assertIs(result["exact_match"], matches > 0)

    def test_preserves_all_raw_references_and_ignores_confidence(self):
        references = ["\tA Cat ", "CAT!"] + ["dog"] * 8
        records = [{"answer": text, "answer_confidence": "no"} for text in references]
        for answers in (references, records, {"answer": references}):
            original = copy.deepcopy(answers)
            result = score("cat", answers, 9)
            self.assertEqual(answers, original)
            self.assertEqual(result["answers"], references)
            self.assertIsNot(result["answers"], references)
            self.assertEqual(result["normalized_answers"], ["cat"] * 2 + ["dog"] * 8)
            self.assertEqual(result["vqa_accuracy"], 0.6)

    def test_task_normalization(self):
        for raw, expected in (
            (" \nThe\tTWO  dogs. ", "2 dogs"),
            ("a CAT an owl", "cat owl"),
            ("NONE ten zero eleven", "0 10 0 eleven"),
            ("DONT", "don't"),
            ("cant", "can't"),
            ("the girl's", "girl's"),
            ("2:50 PM", "2:50 pm"),
            ("12.50.", "12.50"),
            (".7", ".7"),
            ("U.S.A.", "usa"),
            ("100,978", "100978"),
            ("red,blue", "red blue"),
            ("red-blue", "red blue"),
            ("red-blue 1,000", "redblue 1000"),
            ("red/blue", "red blue"),
        ):
            with self.subTest(raw=raw):
                result = score(raw, [expected] * 10, 2)
                self.assertEqual(result["normalized_prediction"], expected)
                self.assertEqual(result["vqa_accuracy"], 1.0)

    def test_only_full_normalized_answers_match(self):
        for prediction, reference in (
            ("cat on mat", "cat"),
            ("couch", "sofa"),
            ("girl's", "girls"),
            ("2:50", "250"),
            ("1.5", "15"),
            ("", "no"),
        ):
            with self.subTest(prediction=prediction):
                result = score(prediction, [reference] * 10, 8)
                self.assertEqual(result["vqa_accuracy"], 0.0)

    def test_legacy_skips_normalization_only_for_unanimous_clean_references(self):
        answers = ["2"] * 9 + ["\n2\t"]
        default = score("Two.", answers, 3)
        legacy = score("Two.", answers, 3, "gt_legacy")
        self.assertFalse(default["exact_match"])
        self.assertFalse(legacy["exact_match"])
        self.assertEqual(default["vqa_accuracy"], 1.0)
        self.assertEqual(legacy["vqa_accuracy"], 0.0)
        self.assertEqual(legacy["normalized_prediction"], "Two.")
        self.assertEqual(legacy["normalized_answers"], ["2"] * 10)
        mixed = score("Two.", ["2"] * 9 + ["two"], 3, "gt_legacy")
        self.assertEqual(mixed["matches"], 10)

    def test_repeated_numeric_commas_are_profile_specific(self):
        answers = ["12"] * 9 + ["other"]
        self.assertEqual(score("1,,2", answers, 9)["vqa_accuracy"], 1.0)
        legacy = score("1,,2", answers, 9, "gt_legacy")
        self.assertEqual(legacy["normalized_prediction"], "1 2")
        self.assertEqual(legacy["vqa_accuracy"], 0.0)

    def test_rejects_invalid_annotation_instead_of_coercion(self):
        for invalid in (
            None,
            [],
            ["x"] * 9,
            ["x"] * 11,
            {"multiple_choice_answer": "x"},
            {"answer": "0123456789"},
            ["x"] * 9 + [" \t"],
            ["x"] * 9 + [None],
            ["x"] * 9 + [2],
            [{"answer": "x"}] * 9 + [{}],
            [{"answer": "x"}] * 9 + ["x"],
        ):
            with self.subTest(answers=invalid):
                with self.assertRaisesRegex(ValueError, "question_id=123: .*answer"):
                    score("x", invalid, 123)

    def test_invalid_profile_or_prediction(self):
        with self.assertRaisesRegex(ValueError, "profile"):
            score("yes", ["yes"] * 10, 3, "unknown")
        with self.assertRaisesRegex(ValueError, "question_id=123: prediction"):
            score(None, ["yes"] * 10, 123)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
