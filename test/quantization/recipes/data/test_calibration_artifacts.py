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

try:
    from quantization.recipes.optional_dependency_stubs import (
        install_optional_dependency_stubs,
    )
except ModuleNotFoundError:
    from test.quantization.recipes.optional_dependency_stubs import (
        install_optional_dependency_stubs,
    )

install_optional_dependency_stubs()

import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import torch

from tico.quantization.recipes.data.artifacts import (
    _digest_value,
    CALIBRATION_ARTIFACT_FORMAT_VERSION,
    calibration_sample_digest,
    CalibrationArtifact,
    CalibrationArtifactError,
    format_command,
    load_calibration_artifact,
    rebatch_calibration_samples,
    save_calibration_artifact,
)


def _rewrite_payload(path, mutate):
    """Load an artifact payload, apply ``mutate``, and save it back in place."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    mutate(payload)
    torch.save(payload, path)


def _replace_sample_consistently(path, index, new_sample):
    """
    Replace one sample and its recorded digest, so the payload stays
    self-consistent and load-side (not digest-side) validation is exercised.
    Uses the internal structural digest because the public
    ``calibration_sample_digest`` rejects non-tensor/non-mapping roots.
    """
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["samples"][index] = new_sample
    payload["digests"][index] = _digest_value(
        new_sample, sample_index=index, key_path=()
    )
    torch.save(payload, path)


class _ProvenanceLike:
    """Duck-typed DatasetUsage stand-in exposing to_config()."""

    def __init__(self, record):
        self._record = record

    def to_config(self):
        return dict(self._record)


class TestRoundTripTensorSamples(unittest.TestCase):
    """Round-trip a list[Tensor] calibration set."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = os.path.join(self._tmp.name, "calib.pt")
        self.samples = [
            torch.arange(8, dtype=torch.int64).reshape(2, 4) + index
            for index in range(3)
        ]

    def test_roundtrip_preserves_values_order_dtype_shape(self):
        artifact = save_calibration_artifact(self.path, self.samples)
        loaded = load_calibration_artifact(self.path)
        self.assertEqual(artifact.n_samples, 3)
        self.assertEqual(len(artifact.sample_digests), 3)
        self.assertEqual(len(loaded), 3)
        for original, actual in zip(self.samples, loaded):
            self.assertEqual(actual.dtype, torch.int64)
            self.assertEqual(tuple(actual.shape), (2, 4))
            self.assertTrue(torch.equal(original, actual))
        # Order is preserved verbatim, never sorted or deduplicated.
        self.assertTrue(torch.equal(loaded[0], self.samples[0]))
        self.assertTrue(torch.equal(loaded[2], self.samples[2]))

    def test_digests_stable_across_two_saves(self):
        first = save_calibration_artifact(self.path, self.samples)
        second_path = os.path.join(self._tmp.name, "again.pt")
        second = save_calibration_artifact(second_path, self.samples)
        self.assertEqual(first.sample_digests, second.sample_digests)
        self.assertEqual(first.combined_digest, second.combined_digest)
        self.assertNotEqual(first.path, second.path)

    def test_returns_cpu_tensors(self):
        save_calibration_artifact(self.path, self.samples)
        for sample in load_calibration_artifact(self.path):
            self.assertEqual(sample.device.type, "cpu")


class TestRoundTripMappingSamples(unittest.TestCase):
    """Round-trip a VLM-style list[dict] calibration set."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = os.path.join(self._tmp.name, "calib.pt")
        self.samples: list[dict[str, Any]] = [
            {
                "input_ids": torch.arange(6, dtype=torch.int64).reshape(2, 3),
                "attention_mask": torch.ones(2, 3, dtype=torch.int64),
                "tag": f"sample-{index}",
                "index": index,
                "ratio": index / 2,
                "flag": index % 2 == 0,
                "note": None,
            }
            for index in range(2)
        ]

    def test_roundtrip_preserves_fields(self):
        save_calibration_artifact(self.path, self.samples)
        loaded = load_calibration_artifact(self.path)
        for original, actual in zip(self.samples, loaded):
            self.assertEqual(set(actual.keys()), set(original.keys()))
            self.assertEqual(actual["tag"], original["tag"])
            self.assertEqual(actual["index"], original["index"])
            self.assertEqual(actual["ratio"], original["ratio"])
            self.assertEqual(actual["flag"], original["flag"])
            self.assertIsNone(actual["note"])
            self.assertTrue(torch.equal(actual["input_ids"], original["input_ids"]))
            self.assertTrue(
                torch.equal(actual["attention_mask"], original["attention_mask"])
            )


class TestBfloat16Digest(unittest.TestCase):
    """bfloat16 digests must be exact and dtype-sensitive."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = os.path.join(self._tmp.name, "calib.pt")

    def test_bfloat16_digest_is_exact_and_dtype_sensitive(self):
        source = torch.randn(2, 3)
        bf16 = source.bfloat16()
        fp32 = source.float()
        self.assertNotEqual(
            calibration_sample_digest(bf16), calibration_sample_digest(fp32)
        )
        # The digest round-trips exactly through save/load (no float recast).
        save_calibration_artifact(self.path, [bf16])
        loaded = load_calibration_artifact(self.path)
        self.assertEqual(loaded[0].dtype, torch.bfloat16)
        self.assertTrue(torch.equal(loaded[0], bf16))
        self.assertEqual(
            calibration_sample_digest(loaded[0]), calibration_sample_digest(bf16)
        )

    def test_same_values_same_dtype_same_digest(self):
        self.assertEqual(
            calibration_sample_digest(torch.tensor([1, 2], dtype=torch.int64)),
            calibration_sample_digest(torch.tensor([1, 2], dtype=torch.int64)),
        )

    def test_empty_and_zero_dim_tensor_digests(self):
        # Empty tensors contribute no payload bytes at all, so their digest must
        # stay distinct through the dtype/shape header alone.
        self.assertEqual(
            calibration_sample_digest(torch.zeros(0, 3)),
            calibration_sample_digest(torch.zeros(0, 3)),
        )
        self.assertNotEqual(
            calibration_sample_digest(torch.zeros(0, 3)),
            calibration_sample_digest(torch.zeros(0, 3, dtype=torch.int64)),
        )
        self.assertNotEqual(
            calibration_sample_digest(torch.zeros(0, 3)),
            calibration_sample_digest(torch.zeros(0, 4)),
        )
        # A 0-dim tensor digests without special-casing: its single element's
        # raw bytes (4 for float32) plus the dtype/shape header.
        self.assertNotEqual(
            calibration_sample_digest(torch.tensor(2.0)),
            calibration_sample_digest(torch.tensor(3.0)),
        )
        self.assertNotEqual(
            calibration_sample_digest(torch.tensor(2.0)),
            calibration_sample_digest(torch.tensor([2.0])),
        )
        self.assertNotEqual(
            calibration_sample_digest(torch.tensor(2.0)),
            calibration_sample_digest(torch.tensor(2.0, dtype=torch.bfloat16)),
        )
        save_calibration_artifact(self.path, [torch.zeros(0, 3), torch.tensor(2.0)])
        loaded = load_calibration_artifact(self.path)
        self.assertEqual(tuple(loaded[0].shape), (0, 3))
        self.assertEqual(loaded[1].dim(), 0)


class TestLoadRejections(unittest.TestCase):
    """Reordered, truncated, mutated, and dtype-cast sets are never repaired."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = os.path.join(self._tmp.name, "calib.pt")
        self.samples = [
            torch.arange(4, dtype=torch.int64).reshape(1, 4) + 10 * index
            for index in range(4)
        ]
        save_calibration_artifact(self.path, self.samples)

    def test_reorder_is_rejected_with_index(self):
        _rewrite_payload(self.path, lambda payload: payload["samples"].reverse())
        with self.assertRaises(CalibrationArtifactError) as ctx:
            load_calibration_artifact(self.path)
        self.assertIn("reordered", str(ctx.exception))
        self.assertRegex(str(ctx.exception), r"index \d")

    def test_truncation_is_rejected(self):
        def truncate(payload):
            payload["samples"] = payload["samples"][:2]

        _rewrite_payload(self.path, truncate)
        with self.assertRaises(CalibrationArtifactError) as ctx:
            load_calibration_artifact(self.path)
        self.assertIn("Truncated", str(ctx.exception))

    def test_in_place_mutation_is_detected_at_right_index(self):
        def mutate(payload):
            payload["samples"][1][0, 0] += 1

        _rewrite_payload(self.path, mutate)
        with self.assertRaises(CalibrationArtifactError) as ctx:
            load_calibration_artifact(self.path)
        self.assertIn("index 1", str(ctx.exception))
        self.assertIn("reordered or mutated", str(ctx.exception))

    def test_dtype_cast_is_detected(self):
        def cast(payload):
            payload["samples"][2] = payload["samples"][2].to(torch.int32)

        _rewrite_payload(self.path, cast)
        with self.assertRaises(CalibrationArtifactError) as ctx:
            load_calibration_artifact(self.path)
        self.assertIn("index 2", str(ctx.exception))
        self.assertIn("Recorded digest", str(ctx.exception))
        self.assertIn("recomputed digest", str(ctx.exception))

    def test_unsupported_format_version_is_rejected(self):
        def bump(payload):
            payload["format_version"] = CALIBRATION_ARTIFACT_FORMAT_VERSION + 1

        _rewrite_payload(self.path, bump)
        with self.assertRaises(CalibrationArtifactError) as ctx:
            load_calibration_artifact(self.path)
        self.assertIn("format_version", str(ctx.exception))

    def test_missing_file_is_rejected(self):
        with self.assertRaises(CalibrationArtifactError):
            load_calibration_artifact(os.path.join(self._tmp.name, "absent.pt"))

    def test_self_consistent_non_tensor_sample_is_rejected_on_load(self):
        _replace_sample_consistently(self.path, 1, [1, 2, 3])
        with self.assertRaises(CalibrationArtifactError) as ctx:
            load_calibration_artifact(self.path)
        self.assertIn("torch.Tensor or a Mapping", str(ctx.exception))

    def test_self_consistent_mixed_kind_payload_is_rejected_on_load(self):
        def mix(payload):
            payload["samples"][0] = {"input_ids": torch.ones(1, 4)}
            payload["digests"][0] = calibration_sample_digest(payload["samples"][0])

        _rewrite_payload(self.path, mix)
        with self.assertRaises(CalibrationArtifactError) as ctx:
            load_calibration_artifact(self.path)
        self.assertIn("mixed types", str(ctx.exception))

    def test_self_consistent_nan_payload_is_rejected_on_load(self):
        samples = [torch.tensor([[1.0]]), torch.tensor([[2.0]])]
        save_calibration_artifact(self.path, samples)

        def nan_sample(payload):
            payload["samples"][0] = torch.tensor([[float("nan")]])
            payload["digests"][0] = calibration_sample_digest(payload["samples"][0])

        _rewrite_payload(self.path, nan_sample)
        with self.assertRaises(CalibrationArtifactError) as ctx:
            load_calibration_artifact(self.path)
        self.assertIn("non-finite", str(ctx.exception))


class TestMetadataRejections(unittest.TestCase):
    """Metadata must be loadable with weights_only=True, or saving fails."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = os.path.join(self._tmp.name, "calib.pt")
        self.samples = [torch.ones(1, 2, dtype=torch.int64)]

    def test_path_in_builder_options_is_rejected(self):
        with self.assertRaises(CalibrationArtifactError) as ctx:
            save_calibration_artifact(
                self.path, self.samples, builder_options={"cache_dir": Path("/x")}
            )
        self.assertIn("cache_dir", str(ctx.exception))

    def test_path_in_provenance_is_rejected(self):
        with self.assertRaises(CalibrationArtifactError) as ctx:
            save_calibration_artifact(
                self.path,
                self.samples,
                provenance=({"canonical_id": "x", "cache_dir": Path("/y")},),
            )
        self.assertIn("cache_dir", str(ctx.exception))

    def test_nested_unsupported_metadata_value_is_rejected_with_key(self):
        with self.assertRaises(CalibrationArtifactError) as ctx:
            save_calibration_artifact(
                self.path,
                self.samples,
                builder_options={"nested": {"deep": {"bad": object()}}},
            )
        self.assertIn("bad", str(ctx.exception))

    def test_path_metadata_key_is_rejected(self):
        bad_options: dict[Any, Any] = {Path("/k"): 1}
        with self.assertRaises(CalibrationArtifactError) as ctx:
            save_calibration_artifact(
                self.path, self.samples, builder_options=bad_options
            )
        self.assertIn("Path", str(ctx.exception))

    def test_frozenset_metadata_key_is_rejected(self):
        bad_options: dict[Any, Any] = {frozenset({1}): 1}
        with self.assertRaises(CalibrationArtifactError) as ctx:
            save_calibration_artifact(
                self.path, self.samples, builder_options=bad_options
            )
        self.assertIn("frozenset", str(ctx.exception))

    def test_path_inside_tuple_key_is_rejected(self):
        """A tuple key must not smuggle a non-loadable element past the gate."""
        bad_options: dict[Any, Any] = {(Path("/k"), 1): 1}
        with self.assertRaises(CalibrationArtifactError) as ctx:
            save_calibration_artifact(
                self.path, self.samples, builder_options=bad_options
            )
        self.assertIn("Path", str(ctx.exception))
        self.assertIn("tuple key", str(ctx.exception))

    def test_scalar_tuple_key_round_trips(self):
        good_options: dict[Any, Any] = {("seq", 128): True}
        save_calibration_artifact(self.path, self.samples, builder_options=good_options)
        loaded = load_calibration_artifact(self.path)
        self.assertEqual(len(loaded), 1)

    def test_supported_metadata_round_trips(self):
        save_calibration_artifact(
            self.path,
            self.samples,
            provenance=({"canonical_id": "c4", "n": 1, "ok": True},),
            builder_options={"seq_len": 128, "ratios": [0.5, 1.5], "note": None},
        )
        loaded = load_calibration_artifact(self.path)
        self.assertEqual(len(loaded), 1)
        self.assertTrue(torch.equal(loaded[0], self.samples[0]))


class TestExpectedArtifact(unittest.TestCase):
    """The ``expected`` guard compares combined digest and provenance."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = os.path.join(self._tmp.name, "calib.pt")
        self.samples = [
            torch.arange(4, dtype=torch.int64).reshape(1, 4) + index
            for index in range(3)
        ]
        self.provenance = (
            {
                "canonical_id": "Salesforce/wikitext",
                "split": "train",
                "role": "calibration",
            },
        )

    def test_matching_expected_passes(self):
        artifact = save_calibration_artifact(
            self.path, self.samples, provenance=self.provenance
        )
        loaded = load_calibration_artifact(self.path, expected=artifact)
        self.assertEqual(len(loaded), 3)

    def test_mismatch_reports_both_digests_and_identity(self):
        artifact = save_calibration_artifact(
            self.path, self.samples, provenance=self.provenance
        )
        other_path = os.path.join(self._tmp.name, "other.pt")
        save_calibration_artifact(
            other_path,
            self.samples[:2],
            provenance=({"canonical_id": "wikitext-103", "split": "train"},),
        )
        with self.assertRaises(CalibrationArtifactError) as ctx:
            load_calibration_artifact(other_path, expected=artifact)
        message = str(ctx.exception)
        self.assertIn(artifact.combined_digest, message)
        self.assertIn("Salesforce/wikitext", message)
        self.assertIn("wikitext-103", message)


class TestProvenanceAndDescribe(unittest.TestCase):
    """Provenance normalization and the one-line describe()."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = os.path.join(self._tmp.name, "calib.pt")

    def test_to_config_object_is_normalized(self):
        samples = [torch.ones(1, 2, dtype=torch.int64)]
        artifact = save_calibration_artifact(
            self.path,
            samples,
            provenance=(_ProvenanceLike({"canonical_id": "c4", "split": "train"}),),
        )
        self.assertEqual(
            artifact.provenance[0], {"canonical_id": "c4", "split": "train"}
        )

    def test_free_form_mapping_survives_verbatim(self):
        samples = [torch.ones(1, 2, dtype=torch.int64)]
        artifact = save_calibration_artifact(
            self.path,
            samples,
            provenance=({"canonical_id": "x", "note": "keep me"}, {"other": 7}),
        )
        self.assertEqual(len(artifact.provenance), 2)
        self.assertEqual(
            artifact.provenance[0], {"canonical_id": "x", "note": "keep me"}
        )
        self.assertEqual(artifact.provenance[1], {"other": 7})

    def test_unsupported_provenance_entry_is_rejected(self):
        with self.assertRaises(CalibrationArtifactError):
            save_calibration_artifact(self.path, [torch.ones(1, 2)], provenance=(42,))

    def test_describe_is_one_line_with_n_samples_and_digest_prefix(self):
        samples = [torch.ones(1, 2, dtype=torch.int64)]
        artifact = save_calibration_artifact(
            self.path, samples, provenance=({"canonical_id": "c4"},)
        )
        description = artifact.describe()
        self.assertNotIn("\n", description)
        self.assertIn("n_samples=1", description)
        self.assertIn(artifact.combined_digest[:12], description)
        self.assertIn("c4", description)


class TestRebatch(unittest.TestCase):
    """Rebatching touches only the batch axis and preserves the row order."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def test_tensor_rebatch_groups_rows_in_order(self):
        samples = [
            torch.arange(8, dtype=torch.int64).reshape(2, 4),
            torch.arange(8, 16, dtype=torch.int64).reshape(2, 4),
        ]
        rebatched = rebatch_calibration_samples(samples, batch_size=4)
        self.assertEqual(len(rebatched), 1)
        self.assertEqual(tuple(rebatched[0].shape), (4, 4))
        self.assertTrue(
            torch.equal(rebatched[0], torch.arange(16, dtype=torch.int64).reshape(4, 4))
        )

    def test_tensor_rebatch_keeps_final_partial_chunk_by_default(self):
        samples = [
            torch.arange(3, dtype=torch.int64).reshape(1, 3) + 10 * index
            for index in range(5)
        ]
        rebatched = rebatch_calibration_samples(samples, batch_size=3)
        self.assertEqual([tuple(batch.shape) for batch in rebatched], [(3, 3), (2, 3)])
        self.assertTrue(torch.equal(rebatched[0][0], samples[0][0]))
        self.assertTrue(torch.equal(rebatched[1][1], samples[4][0]))

    def test_tensor_rebatch_drop_remainder_drops_partial_chunk(self):
        samples = [
            torch.arange(3, dtype=torch.int64).reshape(1, 3) + 10 * index
            for index in range(5)
        ]
        rebatched = rebatch_calibration_samples(
            samples, batch_size=3, drop_remainder=True
        )
        self.assertEqual([tuple(batch.shape) for batch in rebatched], [(3, 3)])
        self.assertTrue(torch.equal(rebatched[0][2], samples[2][0]))

    def test_tensor_rebatch_drop_remainder_full_discard_raises(self):
        samples = [torch.arange(6, dtype=torch.int64).reshape(2, 3)]
        with self.assertRaises(CalibrationArtifactError) as ctx:
            rebatch_calibration_samples(samples, batch_size=3, drop_remainder=True)
        self.assertIn("complete set", str(ctx.exception))

    def test_mapping_rebatch_merges_tensors_and_carries_constants(self):
        samples: list[dict[str, Any]] = [
            {
                "input_ids": torch.arange(4, dtype=torch.int64).reshape(2, 2)
                + 10 * index,
                "attention_mask": torch.ones(2, 2, dtype=torch.int64),
                "model_tag": "qwen",
            }
            for index in range(2)
        ]
        rebatched = rebatch_calibration_samples(samples, batch_size=4)
        self.assertEqual(len(rebatched), 1)
        batch = rebatched[0]
        self.assertEqual(tuple(batch["input_ids"].shape), (4, 2))
        self.assertTrue(torch.equal(batch["input_ids"][0], samples[0]["input_ids"][0]))
        self.assertTrue(torch.equal(batch["input_ids"][2], samples[1]["input_ids"][0]))
        self.assertEqual(batch["model_tag"], "qwen")

    def test_mapping_rebatch_carries_none_valued_key(self):
        """A key whose shared value is None must not reach the tensor path."""
        samples: list[dict[str, Any]] = [
            {
                "input_ids": torch.arange(4, dtype=torch.int64).reshape(2, 2)
                + 10 * index,
                "pixel_values": None,
            }
            for index in range(2)
        ]
        rebatched = rebatch_calibration_samples(samples, batch_size=2)
        self.assertEqual(len(rebatched), 2)
        for batch in rebatched:
            self.assertEqual(sorted(batch), ["input_ids", "pixel_values"])
            self.assertIsNone(batch["pixel_values"])
        # Each sample holds two rows, so batch N is exactly sample N here; the
        # point of the test is that the None key survives the repartition.
        self.assertTrue(torch.equal(rebatched[0]["input_ids"], samples[0]["input_ids"]))
        self.assertTrue(torch.equal(rebatched[1]["input_ids"], samples[1]["input_ids"]))

    def test_row_multiset_is_unchanged(self):
        samples = [
            torch.arange(4, dtype=torch.int64).reshape(2, 2) + 10 * index
            for index in range(3)
        ]
        rebatched = rebatch_calibration_samples(samples, batch_size=2)
        rows_before = [row.tolist() for sample in samples for row in sample]
        rows_after = [row.tolist() for batch in rebatched for row in batch]
        self.assertEqual(rows_before, rows_after)


class TestRejectionPaths(unittest.TestCase):
    """Every rejection test asserts the exception type and message substring."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = os.path.join(self._tmp.name, "calib.pt")

    def test_empty_sample_list_is_rejected(self):
        with self.assertRaises(CalibrationArtifactError) as ctx:
            save_calibration_artifact(self.path, [])
        self.assertIn("non-empty", str(ctx.exception))

    def test_mixed_sample_types_are_rejected(self):
        samples = [torch.ones(1, 2), {"input_ids": torch.ones(1, 2)}]
        with self.assertRaises(CalibrationArtifactError) as ctx:
            save_calibration_artifact(self.path, samples)
        self.assertIn("mixed types", str(ctx.exception))

    def test_nan_tensor_is_rejected_with_index(self):
        samples = [torch.tensor([[1.0, 2.0]]), torch.tensor([[float("nan")]])]
        with self.assertRaises(CalibrationArtifactError) as ctx:
            save_calibration_artifact(self.path, samples)
        self.assertIn("non-finite", str(ctx.exception))
        self.assertIn("index 1", str(ctx.exception))

    def test_inf_tensor_is_rejected(self):
        samples = [torch.tensor([[float("inf")]])]
        with self.assertRaises(CalibrationArtifactError) as ctx:
            save_calibration_artifact(self.path, samples)
        self.assertIn("non-finite", str(ctx.exception))

    def test_unsupported_value_type_names_index_and_key(self):
        samples = [{"input_ids": torch.ones(1, 2), "obj": object()}]
        with self.assertRaises(CalibrationArtifactError) as ctx:
            save_calibration_artifact(self.path, samples)
        message = str(ctx.exception)
        self.assertIn("index 0", message)
        self.assertIn("obj", message)
        self.assertIn("object", message)

    def test_unsupported_top_level_sample_type_is_rejected(self):
        with self.assertRaises(CalibrationArtifactError) as ctx:
            save_calibration_artifact(self.path, ["not a tensor"])
        self.assertIn("torch.Tensor", str(ctx.exception))

    def test_unsupported_sample_key_type_is_rejected(self):
        samples = [{Path("/k"): torch.ones(1, 1)}]
        with self.assertRaises(CalibrationArtifactError) as ctx:
            save_calibration_artifact(self.path, samples)
        self.assertIn("Path", str(ctx.exception))
        self.assertIn("index 0", str(ctx.exception))

    def test_rebatch_batch_size_zero_and_negative(self):
        samples = [torch.ones(2, 2)]
        for bad in (0, -1):
            with self.assertRaises(CalibrationArtifactError) as ctx:
                rebatch_calibration_samples(samples, batch_size=bad)
            self.assertIn("batch_size", str(ctx.exception))

    def test_rebatch_batch_size_bool_is_rejected(self):
        samples = [torch.ones(2, 2)]
        with self.assertRaises(CalibrationArtifactError) as ctx:
            rebatch_calibration_samples(samples, batch_size=True)
        self.assertIn("batch_size", str(ctx.exception))

    def test_rebatch_ragged_trailing_shapes_are_rejected(self):
        samples = [torch.ones(2, 3), torch.ones(2, 4)]
        with self.assertRaises(CalibrationArtifactError) as ctx:
            rebatch_calibration_samples(samples, batch_size=2)
        self.assertIn("trailing", str(ctx.exception))

    def test_rebatch_mismatched_mapping_keys_are_rejected(self):
        samples = [
            {"input_ids": torch.ones(2, 2), "a": 1},
            {"input_ids": torch.ones(2, 2), "b": 2},
        ]
        with self.assertRaises(CalibrationArtifactError) as ctx:
            rebatch_calibration_samples(samples, batch_size=2)
        self.assertIn("key sets", str(ctx.exception))

    def test_rebatch_unmergeable_constant_is_rejected_with_key(self):
        samples = [
            {"input_ids": torch.ones(2, 2), "tag": "one"},
            {"input_ids": torch.ones(2, 2), "tag": "two"},
        ]
        with self.assertRaises(CalibrationArtifactError) as ctx:
            rebatch_calibration_samples(samples, batch_size=2)
        self.assertIn("'tag'", str(ctx.exception))

    def test_rebatch_zero_dim_tensor_value_is_rejected_not_index_error(self):
        samples = [
            {"pixel_values": torch.ones(2, 2), "num_patches": torch.tensor(4)},
            {"pixel_values": torch.ones(2, 2), "num_patches": torch.tensor(4)},
        ]
        with self.assertRaises(CalibrationArtifactError) as ctx:
            rebatch_calibration_samples(samples, batch_size=2)
        self.assertIn("batch dimension", str(ctx.exception))

    def test_rebatch_bool_int_constant_mix_is_rejected_with_key(self):
        samples = [
            {"input_ids": torch.ones(2, 2), "flag": True},
            {"input_ids": torch.ones(2, 2), "flag": 1},
        ]
        with self.assertRaises(CalibrationArtifactError) as ctx:
            rebatch_calibration_samples(samples, batch_size=2)
        self.assertIn("cannot merge mapping key 'flag'", str(ctx.exception))


class TestSaveFilesystem(unittest.TestCase):
    """save() creates parent dirs, overwrites, and leaves no *.tmp files."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.samples = [torch.ones(1, 2, dtype=torch.int64)]

    def test_creates_parent_directories(self):
        path = os.path.join(self._tmp.name, "nested", "dirs", "calib.pt")
        save_calibration_artifact(path, self.samples)
        self.assertTrue(os.path.isfile(path))

    def test_overwrites_existing_artifact(self):
        path = os.path.join(self._tmp.name, "calib.pt")
        save_calibration_artifact(path, self.samples)
        other = [torch.zeros(2, 2, dtype=torch.int64)]
        save_calibration_artifact(path, other)
        loaded = load_calibration_artifact(path)
        self.assertEqual(len(loaded), 1)
        self.assertTrue(torch.equal(loaded[0], other[0]))

    def test_no_tmp_file_left_behind(self):
        path = os.path.join(self._tmp.name, "calib.pt")
        save_calibration_artifact(path, self.samples)
        leftovers = [
            name for name in os.listdir(self._tmp.name) if name.endswith(".tmp")
        ]
        self.assertEqual(leftovers, [])


class TestFormatCommand(unittest.TestCase):
    """format_command is pure, quoting-aware, and order-preserving."""

    def test_quotes_paths_with_spaces(self):
        rendered = format_command(["python", "-u", "my script.py", "--flag", "1"])
        self.assertIn("'my script.py'", rendered)

    def test_preserves_argument_order(self):
        rendered = format_command(["python", "--a", "1", "--b", "2"])
        self.assertLess(rendered.index("--a"), rendered.index("1"))
        self.assertLess(rendered.index("1"), rendered.index("--b"))
        self.assertLess(rendered.index("--b"), rendered.index("2"))

    def test_does_not_read_sys_argv(self):
        original = sys.argv
        try:
            sys.argv = ["totally-different", "--bogus"]
            rendered = format_command(["python", "--version"])
        finally:
            sys.argv = original
        self.assertIn("--version", rendered)
        self.assertNotIn("totally-different", rendered)

    def test_empty_argv(self):
        self.assertEqual(format_command([]), "")

    def test_continuation_lines(self):
        rendered = format_command(["python", "--a", "1", "--b", "2"])
        self.assertIn(" \\\n    ", rendered)
        lines = rendered.split(" \\\n    ")
        self.assertEqual(lines[0], "python")
        self.assertEqual(lines[1], "--a 1")
        self.assertEqual(lines[2], "--b 2")


if __name__ == "__main__":
    unittest.main()
