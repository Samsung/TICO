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

"""Unit tests for class-quota and question-ID calibration sample selection."""

try:
    from quantization.recipes.optional_dependency_stubs import (
        install_optional_dependency_stubs,
    )
except ModuleNotFoundError:
    from test.quantization.recipes.optional_dependency_stubs import (
        install_optional_dependency_stubs,
    )

install_optional_dependency_stubs()

import contextlib
import io
import unittest
from typing import Any, Dict, Iterator, List
from unittest.mock import MagicMock, patch

import tico.quantization.recipes.data.vlm as vlm_data
from tico.quantization.evaluation.vlm_eval_utils import (
    CalibFilterConfig,
    dataset_filter,
    dataset_filter_indices,
    get_mixed_calib_inputs,
)


def _make_example(image_classes):
    return {
        "image": None,
        "question": "What is this?",
        "answers": ["cat"],
        "image_classes": image_classes,
    }


def _class_occurrences(examples):
    """Count in how many of the *selected* examples each class appears."""
    occurrences: Dict[str, int] = {}
    for ex in examples:
        for cls in ex.get("image_classes", []):
            occurrences[cls] = occurrences.get(cls, 0) + 1
    return occurrences


class TestDatasetFilter(unittest.TestCase):
    def test_basic_quota(self):
        """Each class should get at most n_per_class samples."""
        examples = [
            _make_example(["cat", "dog"]),
            _make_example(["cat"]),
            _make_example(["cat"]),
            _make_example(["dog"]),
            _make_example(["bird"]),
        ]
        result = dataset_filter(examples, CalibFilterConfig(n_per_class=2))
        self.assertEqual(len(result), 4)

    def test_no_image_classes(self):
        """Samples without image_classes should be kept as-is."""
        examples: list[dict] = [
            {"image_classes": []},
            {"image_classes": []},
        ]
        result = dataset_filter(examples, CalibFilterConfig(n_per_class=5))
        self.assertEqual(len(result), 2)

    def test_n_per_class_one(self):
        """With n_per_class=1, each class can only appear once."""
        examples = [
            _make_example(["cat"]),
            _make_example(["cat"]),
            _make_example(["dog"]),
        ]
        result = dataset_filter(examples, CalibFilterConfig(n_per_class=1))
        self.assertEqual(len(result), 2)

    def test_multi_class_sample(self):
        """A sample with multiple classes counts for all of them."""
        examples = [
            _make_example(["cat", "dog", "bird"]),
            _make_example(["cat"]),
            _make_example(["dog"]),
            _make_example(["bird"]),
        ]
        result = dataset_filter(examples, CalibFilterConfig(n_per_class=1))
        self.assertEqual(len(result), 1)

    def test_empty_input(self):
        result = dataset_filter([], CalibFilterConfig(n_per_class=5))
        self.assertEqual(result, [])

    def test_large_n_per_class(self):
        """n_per_class larger than available samples keeps everything."""
        examples = [
            _make_example(["cat"]),
            _make_example(["cat"]),
            _make_example(["dog"]),
        ]
        result = dataset_filter(examples, CalibFilterConfig(n_per_class=100))
        self.assertEqual(len(result), 3)

    def test_missing_filter_field_raises(self):
        """A misspelled filter_field raises ValueError naming dataset and field.

        The filtered path loads the full dataset (``n=-1``) and ignores
        ``n_samples``; silently returning everything on a typo like
        ``image_class`` instead of ``image_classes`` would turn a small
        calibration run into full-dataset preprocessing.
        """
        examples = [
            _make_example(["cat"]),
            _make_example(["dog"]),
        ]
        with self.assertRaises(ValueError) as ctx:
            dataset_filter(
                examples,
                CalibFilterConfig(n_per_class=1, filter_field="image_class"),
                dataset_name="textvqa",
            )
        msg = str(ctx.exception)
        self.assertIn("image_class", msg)
        self.assertIn("textvqa", msg)

    def test_inactive_config_returns_unchanged(self):
        """Filtering is disabled for n_per_class <= 0 or a missing config."""
        examples = [_make_example(["cat"])]
        self.assertIs(
            dataset_filter(examples, CalibFilterConfig(n_per_class=0)), examples
        )
        self.assertIs(dataset_filter(examples, None), examples)

    def test_strict_multilabel_cap(self):
        """A multi-label sample is kept only when ALL its classes are under quota.

        With ``n_per_class=1`` and ``[cat]`` followed by ``[cat, dog]``, the
        second sample must be skipped because ``cat`` is already at quota;
        otherwise ``cat`` would appear in two selected samples while the
        internal counter reports one.
        """
        examples = [
            _make_example(["cat"]),
            _make_example(["cat", "dog"]),
        ]
        result = dataset_filter(examples, CalibFilterConfig(n_per_class=1))
        occurrences = _class_occurrences(result)
        self.assertEqual(len(result), 1)
        self.assertEqual(occurrences, {"cat": 1})
        self.assertTrue(all(n <= 1 for n in occurrences.values()))

    def test_class_occurrences_never_exceed_quota(self):
        """Class occurrences in the selected set never exceed n_per_class."""
        examples = [
            _make_example(["cat", "dog"]),
            _make_example(["cat", "dog"]),
            _make_example(["cat"]),
            _make_example(["dog"]),
            _make_example(["bird"]),
            _make_example(["cat", "bird"]),
        ]
        result = dataset_filter(examples, CalibFilterConfig(n_per_class=2))
        occurrences = _class_occurrences(result)
        self.assertEqual(occurrences, {"cat": 2, "dog": 2, "bird": 1})
        self.assertTrue(all(n <= 2 for n in occurrences.values()))
        self.assertEqual(len(result), 3)


class TestDistinctImages(unittest.TestCase):
    """Tests for the distinct_images deduplication feature."""

    def test_distinct_images_dedup(self):
        """When distinct_images=True, same image_id appears only once."""
        examples = [
            {**_make_example(["cat"]), "image_id": "img_001", "question_id": 1},
            {**_make_example(["cat"]), "image_id": "img_001", "question_id": 2},
            {**_make_example(["cat"]), "image_id": "img_002", "question_id": 3},
        ]
        result = dataset_filter(
            examples, CalibFilterConfig(n_per_class=10, distinct_images=True)
        )
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["question_id"], 1)
        self.assertEqual(result[1]["question_id"], 3)

    def test_distinct_images_false_allows_duplicates(self):
        """When distinct_images=False, same image_id can appear multiple times."""
        examples = [
            {**_make_example(["cat"]), "image_id": "img_001", "question_id": 1},
            {**_make_example(["cat"]), "image_id": "img_001", "question_id": 2},
        ]
        result = dataset_filter(
            examples, CalibFilterConfig(n_per_class=10, distinct_images=False)
        )
        self.assertEqual(len(result), 2)

    def test_distinct_images_default_true(self):
        """distinct_images defaults to True."""
        examples = [
            {**_make_example(["cat"]), "image_id": "img_001", "question_id": 1},
            {**_make_example(["cat"]), "image_id": "img_001", "question_id": 2},
        ]
        result = dataset_filter(examples, CalibFilterConfig(n_per_class=10))
        self.assertEqual(len(result), 1)

    def test_distinct_images_no_image_id(self):
        """Samples without image_id are not deduplicated."""
        examples = [
            _make_example(["cat"]),
            _make_example(["cat"]),
        ]
        result = dataset_filter(
            examples, CalibFilterConfig(n_per_class=10, distinct_images=True)
        )
        self.assertEqual(len(result), 2)


class TestFilterConfigNormalization(unittest.TestCase):
    """_normalize_filter_config must preserve every supported filter key."""

    @staticmethod
    def _normalize_verbose(verbose_value):
        config = vlm_data.normalize_mixed_dataset_config(
            {
                "textvqa": {
                    "n_samples": 8,
                    "filter": {"n_per_class": 2, "verbose": verbose_value},
                }
            },
            default_n_samples=8,
        )
        return config["textvqa"]["filter"]["verbose"]

    def test_verbose_true_preserved(self):
        self.assertIs(self._normalize_verbose(True), True)

    def test_verbose_false_preserved(self):
        """A YAML ``verbose: false`` must not be discarded by normalization."""
        self.assertIs(self._normalize_verbose(False), False)

    def test_verbose_defaults_true(self):
        """Without an explicit key, verbose falls back to True."""
        config = vlm_data.normalize_mixed_dataset_config(
            {"textvqa": {"n_samples": 8, "filter": {"n_per_class": 2}}},
            default_n_samples=8,
        )
        self.assertIs(config["textvqa"]["filter"]["verbose"], True)

    def test_negative_n_per_class_raises(self):
        """A negative n_per_class is a configuration error, not 'disabled'."""
        with self.assertRaises(ValueError) as ctx:
            vlm_data.normalize_mixed_dataset_config(
                {"textvqa": {"n_samples": 8, "filter": {"n_per_class": -1}}},
                default_n_samples=8,
            )
        msg = str(ctx.exception)
        self.assertIn("n_per_class", msg)
        self.assertIn(">= 0", msg)

    def test_n_per_class_none_and_zero_allowed(self):
        """null and 0 mean the filter is disabled; they are not errors."""
        for value in (None, 0):
            config = vlm_data.normalize_mixed_dataset_config(
                {"textvqa": {"n_samples": 8, "filter": {"n_per_class": value}}},
                default_n_samples=8,
            )
            self.assertEqual(config["textvqa"]["filter"]["n_per_class"], 0)

    def _normalize_qids(self, question_ids):
        config = vlm_data.normalize_mixed_dataset_config(
            {
                "textvqa": {
                    "n_samples": 8,
                    "filter": {"n_per_class": 0, "question_ids": question_ids},
                }
            },
            default_n_samples=8,
        )
        return config["textvqa"]["filter"]["question_ids"]

    def test_question_ids_preserved(self):
        """Every supported filter key must survive normalization verbatim."""
        self.assertEqual(self._normalize_qids([1, "2", 3]), [1, "2", 3])
        self.assertEqual(self._normalize_qids([7]), [7])

    def test_question_ids_tuple_and_zero_padding_preserved(self):
        self.assertEqual(self._normalize_qids((120, "007")), [120, "007"])

    def test_pin_does_not_relax_quota_validation(self):
        with self.assertRaisesRegex(ValueError, "n_per_class"):
            vlm_data.normalize_mixed_dataset_config(
                {"textvqa": {"filter": {"question_ids": [120], "n_per_class": -1}}},
                default_n_samples=1,
            )

    def test_question_ids_null_allowed(self):
        self.assertIsNone(self._normalize_qids(None))

    def test_question_ids_empty_list_raises(self):
        with self.assertRaises(ValueError):
            self._normalize_qids([])

    def test_question_ids_non_list_raises(self):
        with self.assertRaises(TypeError):
            self._normalize_qids("12")

    def test_question_ids_bool_raises(self):
        # bool is an int subclass: True would silently coerce to 1.
        with self.assertRaises(ValueError):
            self._normalize_qids([1, True])

    def test_question_ids_float_raises(self):
        # 1.5 would silently truncate to 1 under int() coercion.
        with self.assertRaises(ValueError):
            self._normalize_qids([1.5])


class TestMixedModeClassFiltering(unittest.TestCase):
    """Tests that get_mixed_calib_inputs routes textvqa through class filtering
    when a per-dataset ``filter`` block is present."""

    def test_textvqa_filter_verbose_flows_to_calib_config(self):
        """A normalized ``verbose: false`` must reach the CalibFilterConfig.

        Regression test: _normalize_filter_config used to drop the ``verbose``
        key, so ``filter_dict.get("verbose", True)`` in get_mixed_calib_inputs
        always fell back to True regardless of the configured value.
        """
        dataset_config = vlm_data.normalize_mixed_dataset_config(
            {
                "textvqa": {
                    "n_samples": 50,
                    "filter": {"n_per_class": 5, "verbose": False},
                }
            },
            default_n_samples=8,
        )

        processor = MagicMock()

        with patch(
            "tico.quantization.evaluation.vlm_eval_utils.get_calib_inputs"
        ) as mock_calib:
            mock_calib.return_value = [{"input_ids": "textvqa_filtered"}]

            get_mixed_calib_inputs(
                processor=processor,
                dataset_config=dataset_config,
                max_seq_len=2048,
            )

        mock_calib.assert_called_once()
        fc = mock_calib.call_args.kwargs["filter_config"]
        self.assertIsInstance(fc, CalibFilterConfig)
        self.assertIs(fc.verbose, False)

    def test_question_ids_flow_to_calib_config(self):
        """A normalized ``question_ids`` pin must reach the CalibFilterConfig.

        Regression test for the same pass-through class of bug as the
        ``verbose`` one: the pin must survive normalize -> mixed-config ->
        CalibFilterConfig unchanged, and a pin-only filter (without
        ``n_per_class``) must still activate the filtered branch.
        """
        dataset_config = vlm_data.normalize_mixed_dataset_config(
            {
                "textvqa": {
                    "n_samples": 50,
                    "filter": {"question_ids": [120, 7]},
                }
            },
            default_n_samples=8,
        )

        processor = MagicMock()

        with patch(
            "tico.quantization.evaluation.vlm_eval_utils.get_calib_inputs"
        ) as mock_calib:
            mock_calib.return_value = [{"input_ids": "textvqa_pinned"}]

            get_mixed_calib_inputs(
                processor=processor,
                dataset_config=dataset_config,
                max_seq_len=2048,
            )

        mock_calib.assert_called_once()
        fc = mock_calib.call_args.kwargs["filter_config"]
        self.assertIsInstance(fc, CalibFilterConfig)
        self.assertEqual(fc.question_ids, [120, 7])
        self.assertEqual(fc.n_per_class, 0)
        self.assertEqual(fc.filter_field, "image_classes")
        self.assertTrue(fc.is_active)

    def test_pin_does_not_enable_disabled_dataset_entry(self):
        """Mixed datasets still require a positive n_samples to be enabled."""
        dataset_config = {
            "textvqa": {"n_samples": 0, "filter": {"question_ids": [120, 7]}},
            "vqav2": {"n_samples": 1, "filter": {"question_ids": [900]}},
        }
        with patch(
            "tico.quantization.evaluation.vlm_eval_utils.get_calib_inputs",
            return_value=[{"input_ids": "enabled"}],
        ) as mock_calib:
            result = get_mixed_calib_inputs(
                processor=None, dataset_config=dataset_config, max_seq_len=64
            )
        mock_calib.assert_called_once()
        self.assertEqual(mock_calib.call_args.kwargs["dataset"], "vqav2")
        self.assertEqual(result, [{"input_ids": "enabled"}])

    def test_filtered_branch_forwards_dataset_policy_flags(self):
        """The filtered branch must forward dataset-usage policy flags.

        ``allow_benchmark_overlap`` / ``allow_unregistered_dataset`` must reach
        get_calib_inputs so that adding a ``filter`` block changes only sample
        selection, not dataset-usage validation.
        """
        dataset_config: Dict[str, Dict[str, Any]] = {
            "textvqa": {
                "n_samples": 50,
                "filter": {"n_per_class": 5},
            },
        }

        processor = MagicMock()

        def _call_and_get_kwargs(**flag_kwargs):
            with patch(
                "tico.quantization.evaluation.vlm_eval_utils.get_calib_inputs"
            ) as mock_calib:
                mock_calib.return_value = [{"input_ids": "textvqa_filtered"}]
                get_mixed_calib_inputs(
                    processor=processor,
                    dataset_config=dataset_config,
                    max_seq_len=2048,
                    **flag_kwargs,
                )
            mock_calib.assert_called_once()
            return mock_calib.call_args.kwargs

        kwargs = _call_and_get_kwargs(
            allow_benchmark_overlap=True, allow_unregistered_dataset=True
        )
        self.assertIs(kwargs["allow_benchmark_overlap"], True)
        self.assertIs(kwargs["allow_unregistered_dataset"], True)

        # Defaults must be forwarded explicitly as False, not omitted.
        kwargs = _call_and_get_kwargs()
        self.assertIs(kwargs["allow_benchmark_overlap"], False)
        self.assertIs(kwargs["allow_unregistered_dataset"], False)

    def test_inactive_filter_falls_through_to_normal_path(self):
        """A non-positive n_per_class must not enter the filtered branch.

        The filter is disabled, so the dataset uses the normal loading path
        with the configured n_samples (not get_calib_inputs' default of 28).
        """
        for n_per_class in (-1, 0):
            dataset_config: Dict[str, Dict[str, Any]] = {
                "textvqa": {
                    "n_samples": 7,
                    "filter": {"n_per_class": n_per_class},
                },
            }

            processor = MagicMock()

            with (
                patch(
                    "tico.quantization.evaluation.vlm_eval_utils.get_calib_inputs"
                ) as mock_calib,
                patch(
                    "tico.quantization.evaluation.vlm_eval_utils.get_dataset"
                ) as mock_get_dataset,
                patch(
                    "tico.quantization.evaluation.vlm_eval_utils.build_vlm_inputs"
                ) as mock_build,
            ):
                ds = MagicMock()
                adapter = MagicMock(
                    return_value={"image": MagicMock(), "question": "q", "golds": []}
                )
                mock_get_dataset.return_value = (ds, adapter)
                ds.__iter__ = MagicMock(return_value=iter([{"image": MagicMock()}]))
                mock_build.return_value = {"input_ids": "input"}

                get_mixed_calib_inputs(
                    processor=processor,
                    dataset_config=dataset_config,
                    max_seq_len=2048,
                )

            mock_calib.assert_not_called()
            self.assertEqual(mock_get_dataset.call_args.kwargs["n"], 7)

    def test_textvqa_uses_class_filter_when_filter_block_set(self):
        """When a filter block with n_per_class > 0 is set, textvqa should use
        get_calib_inputs with a CalibFilterConfig."""
        dataset_config: Dict[str, Dict[str, Any]] = {
            "vqav2": {"n_samples": 10},
            "textvqa": {
                "n_samples": 50,
                "filter": {
                    "field": "image_classes",
                    "n_per_class": 5,
                },
            },
            "wikitext2": {"n_samples": 128},
        }

        processor = MagicMock()

        with (
            patch(
                "tico.quantization.evaluation.vlm_eval_utils.get_calib_inputs"
            ) as mock_calib,
            patch(
                "tico.quantization.evaluation.vlm_eval_utils.get_dataset"
            ) as mock_get_dataset,
            patch(
                "tico.quantization.evaluation.vlm_eval_utils._build_text_calib_inputs"
            ) as mock_text,
        ):
            # textvqa class-filtering returns dummy inputs
            mock_calib.return_value = [{"input_ids": "textvqa_filtered"}]

            # vqav2 streaming returns 2 samples with images
            vqav2_ds = MagicMock()
            vqav2_adapter = MagicMock(
                return_value={"image": MagicMock(), "question": "q", "golds": []}
            )
            mock_get_dataset.return_value = (vqav2_ds, vqav2_adapter)
            vqav2_ds.__iter__ = MagicMock(
                return_value=iter([{"image": MagicMock()}, {"image": MagicMock()}])
            )

            # wikitext2 text inputs
            mock_text.return_value = [{"input_ids": "wikitext"}]

            with patch(
                "tico.quantization.evaluation.vlm_eval_utils.build_vlm_inputs"
            ) as mock_build:
                mock_build.return_value = {"input_ids": "vqav2_input"}

                result = get_mixed_calib_inputs(
                    processor=processor,
                    dataset_config=dataset_config,
                    max_seq_len=2048,
                )

            # textvqa should have been routed through get_calib_inputs with filter_config
            mock_calib.assert_called_once()
            call_kwargs = mock_calib.call_args.kwargs
            self.assertEqual(call_kwargs["dataset"], "textvqa")
            self.assertEqual(call_kwargs["n_samples"], 50)
            fc = call_kwargs["filter_config"]
            self.assertIsInstance(fc, CalibFilterConfig)
            self.assertEqual(fc.n_per_class, 5)
            self.assertEqual(fc.filter_field, "image_classes")

            # Result should contain textvqa filtered + vqav2 + wikitext inputs
            self.assertGreaterEqual(len(result), 1)

    def test_textvqa_not_filtered_when_no_filter_block(self):
        """When no filter block is present, textvqa uses the default streaming path."""
        dataset_config: Dict[str, Dict[str, Any]] = {
            "textvqa": {"n_samples": 5},
        }

        processor = MagicMock()

        with (
            patch(
                "tico.quantization.evaluation.vlm_eval_utils.get_calib_inputs"
            ) as mock_calib,
            patch(
                "tico.quantization.evaluation.vlm_eval_utils.get_dataset"
            ) as mock_get_dataset,
            patch(
                "tico.quantization.evaluation.vlm_eval_utils.build_vlm_inputs"
            ) as mock_build,
        ):
            ds = MagicMock()
            adapter = MagicMock(
                return_value={"image": MagicMock(), "question": "q", "golds": []}
            )
            mock_get_dataset.return_value = (ds, adapter)
            ds.__iter__ = MagicMock(return_value=iter([{"image": MagicMock()}] * 5))
            mock_build.return_value = {"input_ids": "input"}

            get_mixed_calib_inputs(
                processor=processor,
                dataset_config=dataset_config,
                max_seq_len=2048,
            )

            # get_calib_inputs (class filtering path) should NOT have been called
            mock_calib.assert_not_called()


class TestDatasetFilterIndices(unittest.TestCase):
    """dataset_filter_indices must match dataset_filter's selection exactly."""

    def _examples(self) -> List[Dict[str, Any]]:
        return [
            {
                "image_classes": ["cat"],
                "image_id": 1,
                "question_id": 11,
                "question": "q1",
            },
            {
                "image_classes": ["dog"],
                "image_id": 2,
                "question_id": 12,
                "question": "q2",
            },
            {
                "image_classes": ["cat"],
                "image_id": 3,
                "question_id": 13,
                "question": "q3",
            },
            {
                "image_classes": ["cat", "dog"],
                "image_id": 1,
                "question_id": 14,
                "question": "q4",
            },
            {"image_classes": [], "image_id": 4, "question_id": 15, "question": "q5"},
            {
                "image_classes": ["dog"],
                "image_id": 5,
                "question_id": 16,
                "question": "q6",
            },
        ]

    def _assert_parity(self, filter_config):
        examples = self._examples()
        selected = dataset_filter(examples, filter_config, dataset_name="toy")
        indices = dataset_filter_indices(
            class_values=[ex["image_classes"] for ex in examples],
            image_ids=[ex["image_id"] for ex in examples],
            filter_config=filter_config,
            dataset_name="toy",
            question_ids=[ex["question_id"] for ex in examples],
            questions=[ex["question"] for ex in examples],
        )
        self.assertEqual(indices, [examples.index(ex) for ex in selected])
        return indices

    def test_parity_quota_one(self):
        indices = self._assert_parity(CalibFilterConfig(n_per_class=1, verbose=False))
        # first cat + first dog; later rows capped / duplicate image / empty
        self.assertEqual(indices, [0, 1])

    def test_parity_quota_two(self):
        self._assert_parity(CalibFilterConfig(n_per_class=2, verbose=False))

    def test_parity_distinct_images_off(self):
        self._assert_parity(
            CalibFilterConfig(n_per_class=2, distinct_images=False, verbose=False)
        )

    def test_parity_classes_allowlist(self):
        indices = self._assert_parity(
            CalibFilterConfig(n_per_class=2, classes=["dog"], verbose=False)
        )
        self.assertEqual(indices, [1, 3])

    def test_parity_max_classes(self):
        indices = self._assert_parity(
            CalibFilterConfig(n_per_class=1, max_classes=1, verbose=False)
        )
        # Cat and dog have equal frequency; first discovery breaks the tie.
        self.assertEqual(indices, [0])

    def test_max_classes_prefers_most_frequent_class(self):
        indices = dataset_filter_indices(
            [["rare"], ["common"], ["common"]],
            filter_config=CalibFilterConfig(n_per_class=1, max_classes=1),
        )
        self.assertEqual(indices, [1])

    def test_inactive_returns_all_indices(self):
        indices = dataset_filter_indices([["cat"], ["dog"]], filter_config=None)
        self.assertEqual(indices, [0, 1])

    def test_empty_field_returns_all_indices(self):
        indices = dataset_filter_indices(
            [[], []], filter_config=CalibFilterConfig(n_per_class=1, verbose=False)
        )
        self.assertEqual(indices, [0, 1])


class TestQuestionIdPinning(unittest.TestCase):
    """filter.question_ids selects matching rows independently of class data."""

    def test_pin_without_class_field_preserves_dataset_order(self):
        examples: List[Dict[str, Any]] = [
            {"question_id": 120, "image_id": 5},
            {"question_id": "007", "image_id": 5},
            {"question_id": 900, "image_id": 6},
        ]
        for field in ("image_classes", "nonexistent_field"):
            with self.subTest(filter_field=field):
                config = CalibFilterConfig(
                    question_ids=[7, 120],
                    filter_field=field,
                    n_per_class=1,
                    max_classes=1,
                    distinct_images=True,
                )
                indices = dataset_filter_indices(
                    filter_config=config,
                    question_ids=[ex["question_id"] for ex in examples],
                    dataset_name="toy",
                )
                self.assertEqual(indices, [0, 1])
                self.assertEqual(
                    dataset_filter(examples, config, dataset_name="toy"),
                    [examples[i] for i in indices],
                )

    def test_repeated_pin_keeps_each_matching_dataset_row_once(self):
        examples: List[Dict[str, Any]] = [
            {"question_id": "007", "marker": "first"},
            {"question_id": 900},
            {"question_id": 7, "marker": "second"},
        ]
        config = CalibFilterConfig(question_ids=[7, "007", 7])
        self.assertEqual(
            dataset_filter_indices(question_ids=["007", 900, 7], filter_config=config),
            [0, 2],
        )
        self.assertEqual(dataset_filter(examples, config), [examples[0], examples[2]])

    def test_pin_logs_do_not_depend_on_class_values(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            result = dataset_filter(
                [{"question_id": 120}],
                CalibFilterConfig(
                    question_ids=[120], n_per_class=1, max_classes=1, verbose=True
                ),
            )
        self.assertEqual(result, [{"question_id": 120}])
        output = buf.getvalue()
        self.assertIn("bypassed", output)
        self.assertNotIn("Per-class counts", output)
        self.assertNotIn("unique filter classes", output)

    def test_missing_question_id_in_one_example_raises(self):
        with self.assertRaisesRegex(ValueError, "question_id"):
            dataset_filter(
                [{"question_id": 120}, {"image_id": 5}],
                CalibFilterConfig(question_ids=[120]),
            )

    def _indices_with_pin(self, filter_config) -> List[int]:
        examples: List[Dict[str, Any]] = [
            {
                "image_classes": ["cat"],
                "image_id": 1,
                "question_id": 11,
                "question": "q1",
            },
            {
                "image_classes": ["dog"],
                "image_id": 2,
                "question_id": 12,
                "question": "q2",
            },
            {
                "image_classes": ["cat"],
                "image_id": 3,
                "question_id": 13,
                "question": "q3",
            },
            {
                "image_classes": ["cat", "dog"],
                "image_id": 4,
                "question_id": 14,
                "question": "q4",
            },
            {
                "image_classes": [],
                "image_id": 5,
                "question_id": 15,
                "question": "q5",
            },
        ]
        selected = dataset_filter(examples, filter_config, dataset_name="toy")
        indices = dataset_filter_indices(
            class_values=[ex["image_classes"] for ex in examples],
            image_ids=[ex["image_id"] for ex in examples],
            filter_config=filter_config,
            dataset_name="toy",
            question_ids=[ex["question_id"] for ex in examples],
            questions=[ex["question"] for ex in examples],
        )
        self.assertEqual(indices, [examples.index(ex) for ex in selected])
        return indices

    def test_pin_with_quota_selects_exact_rows(self):
        indices = self._indices_with_pin(
            CalibFilterConfig(
                n_per_class=2,
                max_classes=50,
                distinct_images=True,
                question_ids=[11, 12, 14],
                verbose=False,
            )
        )
        # Under pinning, quotas and image-dedup are bypassed: the pin
        # selects exactly the listed rows and can never drop one.
        self.assertEqual(indices, [0, 1, 3])

    def test_pin_bypasses_class_quota(self):
        # 3 pinned rows carry the class "cat" while n_per_class=2: no pinned
        # row may be silently dropped by the quota.
        indices = self._indices_with_pin(
            CalibFilterConfig(
                n_per_class=2,
                max_classes=50,
                distinct_images=False,
                question_ids=[11, 12, 13, 14],
                verbose=False,
            )
        )
        self.assertEqual(indices, [0, 1, 2, 3])

    def test_pin_bypasses_image_dedup(self):
        # Two pinned rows share an image_id: both must be kept even with
        # distinct_images=True, regardless of whether the rows carry class
        # labels or not (the dedup contract is uniform for pinned rows).
        examples = [
            {
                "image_classes": ["cat"],
                "image_id": 1,
                "question_id": 21,
                "question": "q1",
            },
            {
                "image_classes": ["cat"],
                "image_id": 1,
                "question_id": 22,
                "question": "q2",
            },
            # Pinned class-less rows sharing an image (reviewer scenario).
            {
                "image_classes": [],
                "image_id": 99,
                "question_id": 23,
                "question": "q3",
            },
            {
                "image_classes": [],
                "image_id": 99,
                "question_id": 24,
                "question": "q4",
            },
        ]
        selected = dataset_filter(
            examples,
            CalibFilterConfig(
                n_per_class=2,
                distinct_images=True,
                question_ids=[21, 22, 23, 24],
                verbose=False,
            ),
            dataset_name="toy",
        )
        self.assertEqual([ex["question_id"] for ex in selected], [21, 22, 23, 24])

    def test_pin_without_quota_selects_all_pinned_rows(self):
        indices = self._indices_with_pin(
            CalibFilterConfig(
                n_per_class=0,
                distinct_images=True,
                question_ids=[12, 14, 15],
                verbose=False,
            )
        )
        self.assertEqual(indices, [1, 3, 4])

    def test_pin_ignores_rows_outside_pin(self):
        indices = self._indices_with_pin(
            CalibFilterConfig(
                n_per_class=1,
                distinct_images=True,
                question_ids=[13],
                verbose=False,
            )
        )
        self.assertEqual(indices, [2])

    def test_pin_missing_ids_are_skipped(self):
        indices = self._indices_with_pin(
            CalibFilterConfig(
                n_per_class=2,
                distinct_images=True,
                question_ids=[11, 999],
                verbose=False,
            )
        )
        self.assertEqual(indices, [0])

    def test_pin_activates_filter_without_quota(self):
        self.assertTrue(CalibFilterConfig(n_per_class=0, question_ids=[1]).is_active)
        self.assertFalse(CalibFilterConfig(n_per_class=0).is_active)

    def test_empty_pin_cannot_fall_back_to_unfiltered_selection(self):
        config = CalibFilterConfig(question_ids=[])
        self.assertTrue(config.is_active)
        with self.assertRaisesRegex(ValueError, "question_ids"):
            dataset_filter_indices(question_ids=[120], filter_config=config)
        with self.assertRaisesRegex(ValueError, "question_ids"):
            dataset_filter([{"question_id": 120}], config)

    def test_pin_matching_no_rows_raises(self):
        # A pin is an explicit assertion about exact rows: a pin set that
        # matches no rows (typo, wrong split/dataset) is a configuration
        # error and must fail fast instead of silently yielding an empty
        # calibration contribution.
        with self.assertRaises(ValueError):
            self._indices_with_pin(
                CalibFilterConfig(
                    n_per_class=2,
                    distinct_images=True,
                    question_ids=[997, 998, 999],
                    verbose=False,
                )
            )

    def test_pin_partial_miss_warns_without_verbose(self):
        # Partial misses are reported even when verbose=False.
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self._indices_with_pin(
                CalibFilterConfig(
                    n_per_class=2,
                    distinct_images=True,
                    question_ids=[11, 999],
                    verbose=False,
                )
            )
        self.assertIn("[warn]", buf.getvalue())
        self.assertIn("999", buf.getvalue())

    def test_pin_with_classes_raises(self):
        # 'classes' plus a pin would silently degrade the class restriction
        # to a no-op: the combination is a configuration error.
        for classes in (["dog"], []):
            with self.subTest(classes=classes), self.assertRaises(ValueError):
                self._indices_with_pin(
                    CalibFilterConfig(
                        n_per_class=2,
                        classes=classes,
                        distinct_images=True,
                        question_ids=[11],
                        verbose=False,
                    )
                )

    def test_normalize_rejects_classes_with_question_ids(self):
        from tico.quantization.recipes.data.dataset_config import (
            _normalize_filter_config,
        )

        for classes in (["dog"], []):
            with self.subTest(classes=classes), self.assertRaises(ValueError):
                _normalize_filter_config(
                    {
                        "field": "image_classes",
                        "classes": classes,
                        "question_ids": [1, 2],
                    },
                    context="calibration.datasets.0",
                )
        # Without the pin the same filter normalizes fine.
        normalized = _normalize_filter_config(
            {"field": "image_classes", "classes": ["dog"], "n_per_class": 2},
            context="calibration.datasets.0",
        )
        self.assertEqual(normalized["classes"], ["dog"])

    def test_dataset_filter_missing_question_id_column_raises(self):
        # The examples path must surface the missing-column configuration
        # error instead of silently passing placeholder ids and selecting
        # nothing.
        examples = [
            {"image_classes": ["cat"], "image_id": 1, "question": "q1"},
        ]
        with self.assertRaises(ValueError):
            dataset_filter(
                examples,
                CalibFilterConfig(
                    n_per_class=2,
                    distinct_images=True,
                    question_ids=[11],
                    verbose=False,
                ),
                dataset_name="toy",
            )

    def test_normalize_rejects_bool_question_ids(self):
        # bool is an int subclass: True would silently coerce to 1.
        from tico.quantization.recipes.data.dataset_config import (
            _normalize_filter_config,
        )

        with self.assertRaises(ValueError):
            _normalize_filter_config(
                {"field": "image_classes", "n_per_class": 2, "question_ids": [1, True]},
                context="calibration.datasets.0",
            )

    def test_normalize_rejects_float_question_ids(self):
        # 1.5 would silently truncate to 1 under int() coercion.
        from tico.quantization.recipes.data.dataset_config import (
            _normalize_filter_config,
        )

        with self.assertRaises(ValueError):
            _normalize_filter_config(
                {"field": "image_classes", "n_per_class": 2, "question_ids": [1.5]},
                context="calibration.datasets.0",
            )

    def test_pin_matches_int_and_zero_padded_str_forms(self):
        # Id matching tolerates int/str formatting: pinned 7 matches a stored
        # "007" and pinned "007" matches a stored 7.
        cfg_int_pin = CalibFilterConfig(
            n_per_class=0,
            distinct_images=True,
            question_ids=[7],
            verbose=False,
        )
        self.assertEqual(
            dataset_filter_indices(
                class_values=[["cat"], ["dog"]],
                image_ids=[1, 2],
                filter_config=cfg_int_pin,
                dataset_name="toy",
                question_ids=["007", 12],
            ),
            [0],
        )
        cfg_str_pin = CalibFilterConfig(
            n_per_class=0,
            distinct_images=True,
            question_ids=["007"],
            verbose=False,
        )
        self.assertEqual(
            dataset_filter_indices(
                class_values=[["cat"], ["dog"]],
                image_ids=[1, 2],
                filter_config=cfg_str_pin,
                dataset_name="toy",
                question_ids=[7, 12],
            ),
            [0],
        )

    def test_pin_without_question_id_column_raises(self):
        with self.assertRaises(ValueError):
            dataset_filter_indices(
                class_values=[["cat"]],
                image_ids=[1],
                filter_config=CalibFilterConfig(
                    n_per_class=1, question_ids=[11], verbose=False
                ),
                dataset_name="toy",
                question_ids=None,
            )


class _QuestionIdDataset:
    """Expose only ID metadata until select() materializes the chosen rows."""

    def __init__(
        self,
        examples: List[Dict[str, Any]],
        *,
        extra_columns: tuple[str, ...] = (),
    ) -> None:
        self.examples = examples
        self.column_names = ["question_id", "image", *extra_columns]
        self.column_reads: List[str] = []
        self.selected_indices: List[int] = []
        self.materialized_indices: List[int] = []

    def __getitem__(self, column: str) -> List[Any]:
        if column != "question_id":
            raise AssertionError(f"ID selection accessed unnecessary column: {column}")
        self.column_reads.append(column)
        return [ex[column] for ex in self.examples]

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        raise AssertionError("Selection iterated the entire dataset")

    def select(self, indices: List[int]) -> Iterator[Dict[str, Any]]:
        self.selected_indices = list(indices)

        def selected_rows() -> Iterator[Dict[str, Any]]:
            for index in self.selected_indices:
                self.materialized_indices.append(index)
                yield self.examples[index]

        return selected_rows()


class TestGetCalibInputsLazyFilter(unittest.TestCase):
    """get_calib_inputs filter path selects rows via lazy columns only."""

    def test_id_selection_reads_only_ids_and_processes_selected_rows(self):
        import tico.quantization.evaluation.vlm_eval_utils as vlm

        examples: List[Dict[str, Any]] = [
            {"question_id": 120, "image": "img0"},
            {"question_id": "007", "image": "img1"},
            {"question_id": 900, "image": "img2"},
        ]
        # Optional metadata is neither required nor read in silent ID mode.
        for extra_columns, verbose in (((), True), (("image_id", "question"), False)):
            with self.subTest(extra_columns=extra_columns, verbose=verbose):
                ds = _QuestionIdDataset(examples, extra_columns=extra_columns)
                adapter = MagicMock(
                    side_effect=lambda ex: {
                        "image": ex["image"],
                        "question": f"Question {ex['question_id']}",
                    }
                )
                processor = MagicMock(spec=["apply_chat_template"])
                processor.apply_chat_template.return_value = "prompt"
                processor.side_effect = lambda **kwargs: {
                    "input_ids": [[1, 2]],
                    "image": kwargs["images"],
                }
                with (
                    patch.dict(vlm.DATASETS, {"toy": {"adapter": adapter}}),
                    patch.object(
                        vlm, "get_dataset", return_value=(ds, adapter)
                    ) as load,
                ):
                    result = vlm.get_calib_inputs(
                        "toy",
                        processor=processor,
                        n_samples=1,
                        split="train",
                        max_seq_len=64,
                        allow_benchmark_overlap=True,
                        allow_unregistered_dataset=True,
                        filter_config=CalibFilterConfig(
                            question_ids=[7, 120],
                            filter_field="nonexistent_field",
                            n_per_class=1,
                            max_classes=1,
                            distinct_images=True,
                            verbose=verbose,
                        ),
                    )
                self.assertEqual(ds.column_reads, ["question_id"])
                self.assertEqual(ds.selected_indices, [0, 1])
                self.assertEqual(ds.materialized_indices, [0, 1])
                self.assertEqual(
                    [call.args[0] for call in adapter.call_args_list], examples[:2]
                )
                self.assertEqual(
                    [call.kwargs["images"] for call in processor.call_args_list],
                    ["img0", "img1"],
                )
                self.assertEqual([item["image"] for item in result], ["img0", "img1"])
                load.assert_called_once_with(
                    dataset="toy",
                    role=vlm.CALIBRATION_ROLE,
                    n=-1,
                    split="train",
                    streaming=False,
                    allow_benchmark_overlap=True,
                    allow_unregistered_dataset=True,
                )

    def test_mixed_pin_only_config_reaches_real_loader(self):
        import tico.quantization.evaluation.vlm_eval_utils as vlm

        examples: List[Dict[str, Any]] = [
            {"question_id": 120, "image": "img0"},
            {"question_id": "007", "image": "img1"},
            {"question_id": 900, "image": "img2"},
        ]
        ds = _QuestionIdDataset(examples)
        adapter = MagicMock(
            side_effect=lambda ex: {"image": ex["image"], "question": "q"}
        )
        config = vlm_data.normalize_mixed_dataset_config(
            {"textvqa": {"n_samples": 1, "filter": {"question_ids": [120, 7]}}},
            default_n_samples=1,
        )
        with (
            patch.dict(vlm.DATASETS, {"textvqa": {"adapter": adapter}}),
            patch.object(vlm, "get_dataset", return_value=(ds, adapter)),
            patch.object(
                vlm,
                "build_vlm_inputs",
                side_effect=lambda **kwargs: {"image": kwargs["image"]},
            ),
        ):
            result = get_mixed_calib_inputs(
                processor=None, dataset_config=config, max_seq_len=64
            )
        self.assertEqual(ds.selected_indices, [0, 1])
        self.assertEqual(result, [{"image": "img0"}, {"image": "img1"}])

    def test_id_selection_still_skips_invalid_images_after_selection(self):
        import tico.quantization.evaluation.vlm_eval_utils as vlm

        ds = _QuestionIdDataset(
            [{"question_id": 120, "image": None}, {"question_id": 7, "image": "img1"}]
        )
        adapter = MagicMock(
            side_effect=lambda ex: {"image": ex["image"], "question": "q"}
        )
        with (
            patch.dict(vlm.DATASETS, {"toy": {"adapter": adapter}}),
            patch.object(vlm, "get_dataset", return_value=(ds, adapter)),
            patch.object(
                vlm, "build_vlm_inputs", return_value={"image": "img1"}
            ) as build,
        ):
            result = vlm.get_calib_inputs(
                "toy",
                processor=None,
                filter_config=CalibFilterConfig(question_ids=[120, 7]),
            )
        self.assertEqual(ds.materialized_indices, [0, 1])
        self.assertEqual(adapter.call_count, 2)
        build.assert_called_once()
        self.assertEqual(result, [{"image": "img1"}])

    def test_loader_validates_only_metadata_required_by_mode(self):
        import tico.quantization.evaluation.vlm_eval_utils as vlm

        for config, missing_field in (
            (
                CalibFilterConfig(n_per_class=1, filter_field="nonexistent_field"),
                "nonexistent_field",
            ),
            (
                CalibFilterConfig(question_ids=[120], filter_field="nonexistent_field"),
                "question_id",
            ),
        ):
            with self.subTest(missing_field=missing_field):
                ds = _QuestionIdDataset([{"image": "img0"}])
                ds.column_names = ["image"]
                adapter = MagicMock()
                with (
                    patch.dict(vlm.DATASETS, {"toy": {"adapter": adapter}}),
                    patch.object(vlm, "get_dataset", return_value=(ds, adapter)),
                    self.assertRaisesRegex(ValueError, missing_field),
                ):
                    vlm.get_calib_inputs("toy", processor=None, filter_config=config)
                adapter.assert_not_called()
                self.assertEqual(ds.column_reads, [])

    def _toy_hf_dataset(self):
        from datasets import Dataset as HFDataset

        return HFDataset.from_list(
            [
                {
                    "image": "img0",
                    "image_classes": ["cat"],
                    "image_id": 1,
                    "question_id": 11,
                    "question": "q1",
                    "answers": ["a"],
                },
                {
                    "image": "img1",
                    "image_classes": ["dog"],
                    "image_id": 2,
                    "question_id": 12,
                    "question": "q2",
                    "answers": ["a"],
                },
                {
                    "image": "img2",
                    "image_classes": ["cat"],
                    "image_id": 3,
                    "question_id": 13,
                    "question": "q3",
                    "answers": ["a"],
                },
                {
                    "image": "img3",
                    "image_classes": ["dog"],
                    "image_id": 2,
                    "question_id": 14,
                    "question": "q4",
                    "answers": ["a"],
                },
            ]
        )

    def test_get_calib_inputs_filter_selects_lazily(self):
        import tico.quantization.evaluation.vlm_eval_utils as vlm

        hf_ds = self._toy_hf_dataset()
        vlm.DATASETS["toy"] = {"adapter": lambda ex: ex, "is_text_only": False}
        built_images: list = []
        try:
            with (
                patch.object(
                    vlm,
                    "get_dataset",
                    return_value=(hf_ds, vlm.DATASETS["toy"]["adapter"]),
                ),
                patch.object(
                    vlm,
                    "build_vlm_inputs",
                    side_effect=lambda **kw: built_images.append(kw["image"])  # type: ignore[func-returns-value]
                    or {"mock": kw["image"]},
                ),
            ):
                out = vlm.get_calib_inputs(
                    "toy",
                    processor=None,
                    filter_config=CalibFilterConfig(n_per_class=1, verbose=False),
                )
        finally:
            vlm.DATASETS.pop("toy", None)

        # n_per_class=1: first cat (img0) + first dog (img1); img2 is capped
        # by the quota and img3 is a duplicate image_id.
        self.assertEqual(built_images, ["img0", "img1"])
        self.assertEqual(len(out), 2)

    def test_get_calib_inputs_filter_field_missing_raises(self):
        import tico.quantization.evaluation.vlm_eval_utils as vlm
        from datasets import Dataset as HFDataset

        hf_ds = HFDataset.from_list([{"image": "img0", "question": "q"}])
        vlm.DATASETS["toy"] = {"adapter": lambda ex: ex, "is_text_only": False}
        try:
            with patch.object(
                vlm, "get_dataset", return_value=(hf_ds, vlm.DATASETS["toy"]["adapter"])
            ):
                with self.assertRaises(ValueError) as ctx:
                    vlm.get_calib_inputs(
                        "toy",
                        processor=None,
                        filter_config=CalibFilterConfig(n_per_class=1, verbose=False),
                    )
        finally:
            vlm.DATASETS.pop("toy", None)

        self.assertIn("image_classes", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
