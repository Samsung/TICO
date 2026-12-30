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

"""Tests for the T11b GPTQ-stage calibration-set compression wiring.

Covers the opt-in ``gptq.compression`` stage-config section: the compressed
replay set (one representative per forward, ascending calibration order), the
raw cluster-size weights flowing to ``GPTQConfig.sample_weights`` and reaching
``GPTQ.add_batch`` per batch index, Hessian fidelity on homogeneous clusters,
config validation, the no-op-when-absent default, and the GPTQ-only scope
(``ctx.calibration_inputs`` are never mutated).
"""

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
import os
import sys
import tempfile
import types
import unittest
from dataclasses import dataclass, field, fields
from itertools import product
from pathlib import Path
from typing import Any, ClassVar
from unittest import mock

import tico.quantization.recipes.stages.gptq as gptq_mod
import tico.quantization.recipes.stages.gptq_compression as gptq_compression_mod
import torch
from tico.quantization.algorithm.gptq.gptq import GPTQ
from tico.quantization.config.base import BaseConfig
from tico.quantization.config.fpi_gptq import FPIGPTQConfig
from tico.quantization.config.gemma4_gptq import Gemma4GPTQConfig
from tico.quantization.config.gptq import (
    _preflight_gptq_dtypes,
    GPTQConfig,
    UniversalGPTQConfig,
)
from tico.quantization.config.qwen3_vl_gptq import Qwen3VLGPTQConfig
from tico.quantization.recipes.context import RecipeContext
from tico.quantization.recipes.stages.gptq import GPTQStage
from tico.quantization.recipes.stages.gptq_compression import (
    parse_compression_config,
    preflight_compression,
    resolve_compressed_replay,
)


def _clustered_inputs(sizes: list[int], dim: int = 16) -> list[torch.Tensor]:
    """Well-separated, internally homogeneous clusters of (1, dim) samples."""
    torch.manual_seed(7)
    centers = torch.randn(len(sizes), dim) * 10.0
    inputs: list[torch.Tensor] = []
    for cluster, size in enumerate(sizes):
        for _ in range(size):
            inputs.append(centers[cluster].reshape(1, -1).clone())
    return inputs


class _TwoLinearModel(torch.nn.Module):
    """Minimal model accepted by the classic GPTQ quantizer (no model.layers)."""

    def __init__(self, dim: int = 16):
        super().__init__()
        self.m = torch.nn.ModuleList([torch.nn.Linear(dim, dim) for _ in range(2)])

    def forward(self, x):
        for layer in self.m:
            x = layer(x)
        return x


class _KwargModel(torch.nn.Module):
    """Model taking one keyword tensor, for mapping-style calibration entries."""

    def __init__(self, dim: int = 16):
        super().__init__()
        self.fc = torch.nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        return self.fc(x)


class _ReplayAdapter:
    """Adapter fake that replays calibration inputs like the llama adapter."""

    family = "llama"
    # One model() call per entry, in order: the capability the compression
    # stage requires (mirrors LlamaAdapter).
    preserves_calibration_replay = True

    def __init__(self):
        self.forwarded: tuple[Any, ...] | None = None

    def forward_calibration(self, ctx, model, calibration_inputs, *, desc):
        """Record the delivered replay set and run one forward per entry."""
        # Recorded as-is (no copy) so stage tests can assert set identity.
        self.forwarded = (ctx, model, calibration_inputs, desc)
        model.eval()
        with torch.no_grad():
            for inp in calibration_inputs:
                model(inp)


class _MergingReplayAdapter(_ReplayAdapter):
    """Redeclares the replay capability but merges entries pairwise.

    The reviewer's repro: the compression set is delivered one representative
    per entry, but the adapter combines two entries into one forward while
    preserving their order. The capability is redeclared explicitly (a
    knowing opt-in that violates its contract), so the subclass-redeclaration
    gate passes and the captured-count validation must reject it.
    """

    preserves_calibration_replay = True

    def forward_calibration(self, ctx, model, calibration_inputs, *, desc):
        self.forwarded = (ctx, model, calibration_inputs, desc)
        merged = [
            (
                torch.cat([calibration_inputs[i], calibration_inputs[i + 1]])
                if i + 1 < len(calibration_inputs)
                else calibration_inputs[i]
            )
            for i in range(0, len(calibration_inputs), 2)
        ]
        model.eval()
        with torch.no_grad():
            for inp in merged:
                model(inp)


_ADAPTERS_MODULE = "tico.quantization.recipes.adapters"


def _stub_adapters_module(resolve=None):
    """Stub the built-in adapters package for default-variant stage runs.

    The real package pulls in ``transformers`` through the model-family
    adapters, which unit tests must not require; the stage only needs
    ``resolve_gptq_config_class``. ``resolve`` optionally replaces the
    resolver (returning a config class instead of ``None``). The patch
    restores the previous ``sys.modules`` entry (real or absent) afterwards.
    """
    stub: Any = types.ModuleType(_ADAPTERS_MODULE)
    stub.resolve_gptq_config_class = (
        resolve if resolve is not None else lambda adapter: None
    )
    return mock.patch.dict(sys.modules, {_ADAPTERS_MODULE: stub})


class TestParseCompressionConfig(unittest.TestCase):
    def test_minimal_section_gets_documented_defaults(self):
        spec = parse_compression_config({"n_clusters": 8, "seed": 3})
        self.assertEqual(spec.n_clusters, 8)
        self.assertEqual(spec.seed, 3)
        self.assertIsNone(spec.layers)
        self.assertEqual(spec.features, "best")
        self.assertEqual(spec.mode, "centroid")
        self.assertEqual(spec.pooling, "mean")
        self.assertEqual(spec.projection, "none")
        self.assertEqual(spec.n_components, 64)

    def test_missing_required_keys_fail(self):
        with self.assertRaises(ValueError):
            parse_compression_config({"seed": 0})
        with self.assertRaises(ValueError):
            parse_compression_config({"n_clusters": 8})

    def test_non_mapping_section_fails(self):
        with self.assertRaises(TypeError):
            parse_compression_config("n_clusters: 8")  # type: ignore[arg-type]

    def test_invalid_n_clusters_fails(self):
        for bad in (0, -2, 1.5, True):
            with self.subTest(bad=bad):
                with self.assertRaises((TypeError, ValueError)):
                    parse_compression_config({"n_clusters": bad, "seed": 0})

    def test_invalid_seed_fails(self):
        for bad in (1.5, True, None):
            with self.subTest(bad=bad):
                with self.assertRaises((TypeError, ValueError)):
                    parse_compression_config({"n_clusters": 2, "seed": bad})

    def test_invalid_enum_fields_fail(self):
        for key, bad in (
            ("features", "sum"),
            ("mode", "kmeans"),
            ("pooling", "max"),
            ("projection", "umap"),
        ):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    parse_compression_config({"n_clusters": 2, "seed": 0, key: bad})

    def test_unknown_key_fails(self):
        with self.assertRaises(ValueError) as cm:
            parse_compression_config({"n_clusters": 2, "seed": 0, "k": 4})
        self.assertIn("k", str(cm.exception))

    def test_invalid_layers_fail(self):
        with self.assertRaises(TypeError):
            parse_compression_config(
                {"n_clusters": 2, "seed": 0, "layers": "model.layers"}
            )
        with self.assertRaises(ValueError):
            parse_compression_config({"n_clusters": 2, "seed": 0, "layers": []})
        with self.assertRaises(ValueError):
            parse_compression_config({"n_clusters": 2, "seed": 0, "layers": ["fc", ""]})

    def test_invalid_n_components_fails(self):
        with self.assertRaises((TypeError, ValueError)):
            parse_compression_config({"n_clusters": 2, "seed": 0, "n_components": 0})

    def test_full_section_parses(self):
        spec = parse_compression_config(
            {
                "n_clusters": 4,
                "seed": 11,
                "layers": ["m.0", "m.1"],
                "features": "concat",
                "mode": "medoid",
                "pooling": "rms",
                "projection": "pca",
                "n_components": 8,
            }
        )
        self.assertEqual(spec.layers, ("m.0", "m.1"))
        self.assertEqual(spec.features, "concat")
        self.assertEqual(spec.mode, "medoid")
        self.assertEqual(spec.pooling, "rms")
        self.assertEqual(spec.projection, "pca")
        self.assertEqual(spec.n_components, 8)

    def test_scan_samples_parses_with_default_none(self):
        spec = parse_compression_config({"n_clusters": 8, "seed": 3})
        self.assertIsNone(spec.scan_samples)
        spec = parse_compression_config(
            {"n_clusters": 8, "seed": 3, "scan_samples": 1000}
        )
        self.assertEqual(spec.scan_samples, 1000)

    def test_invalid_scan_samples_fails(self):
        for bad in (0, -1, 1.5, True):
            with self.subTest(bad=bad):
                with self.assertRaises((TypeError, ValueError)):
                    parse_compression_config(
                        {"n_clusters": 8, "seed": 3, "scan_samples": bad}
                    )

    def test_scan_samples_must_exceed_n_clusters(self):
        # The scan clusters and scores the subsample, so it needs strictly
        # more rows than clusters for the silhouette criterion to exist.
        with self.assertRaises(ValueError) as cm:
            parse_compression_config({"n_clusters": 8, "seed": 3, "scan_samples": 8})
        self.assertIn("n_clusters", str(cm.exception))

    def test_scan_samples_with_concat_fails(self):
        # concat mode has no O(N^2) silhouette scan; accepting the key there
        # would suggest a bound that does not exist.
        with self.assertRaises(ValueError) as cm:
            parse_compression_config(
                {
                    "n_clusters": 8,
                    "seed": 3,
                    "features": "concat",
                    "scan_samples": 1000,
                }
            )
        self.assertIn("best", str(cm.exception))


class TestPreflightCompression(unittest.TestCase):
    def test_unknown_layer_name_rejected(self):
        # Reviewer round #20: an explicit layers name that does not resolve
        # in the model is a config error and must fail in the preflight
        # (which uses the collector's own layer resolution), not in the
        # collector after the sensitivity passes and feature collection.
        spec = parse_compression_config(
            {"n_clusters": 2, "seed": 0, "layers": ["m.999"]}
        )
        with self.assertRaises(ValueError) as cm:
            preflight_compression(_TwoLinearModel(), _clustered_inputs([4, 4]), spec)
        self.assertIn("gptq.compression.layers", str(cm.exception))
        self.assertIn("m.999", str(cm.exception))

    def test_duplicate_layer_names_counted_once(self):
        # The silhouette k >= 2 requirement counts distinct resolved layers:
        # duplicated names resolve to one candidate, so k=1 stays valid (a
        # single captured layer bypasses the best-layer scan). Previously the
        # preflight counted list entries, so this was rejected pre-collection
        # and then accepted by the collector — the counts must agree.
        spec = parse_compression_config(
            {"n_clusters": 1, "seed": 0, "layers": ["m.0", "m.0"]}
        )
        preflight_compression(_TwoLinearModel(), _clustered_inputs([4, 4]), spec)

    def test_unknown_layer_name_rejected_even_for_noop(self):
        # k >= N is a valid no-op, but a typo in layers is still a config
        # error: rejected by the preflight rather than silently ignored.
        spec = parse_compression_config(
            {"n_clusters": 99, "seed": 0, "layers": ["m.999"]}
        )
        with self.assertRaises(ValueError) as cm:
            preflight_compression(_TwoLinearModel(), _clustered_inputs([4, 4]), spec)
        self.assertIn("m.999", str(cm.exception))

    def test_valid_noop_with_resolvable_layers_still_passes(self):
        # The k >= N no-op itself is preserved: valid layer names pass the
        # preflight (resolve_compressed_replay then takes the no-op path).
        spec = parse_compression_config(
            {"n_clusters": 99, "seed": 0, "layers": ["m.0"]}
        )
        preflight_compression(_TwoLinearModel(), _clustered_inputs([4, 4]), spec)

    def test_noop_without_linear_layers_keeps_implicit_discovery_noop(self):
        # Reviewer round #23: implicit candidate discovery (layers omitted)
        # must not run on the k >= N no-op path — a model without any
        # nn.Linear submodule (e.g. Conv-only) takes the documented no-op
        # path instead of failing in the preflight with "No layers matched".
        model = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 1, bias=False))
        inputs = [torch.randn(1, 1, 3, 3) for _ in range(2)]
        spec = parse_compression_config({"n_clusters": 2, "seed": 0})
        preflight_compression(model, inputs, spec)
        # The no-op also flows through the replay resolution: zero model
        # forwards and no compressed set (the full set is kept unweighted).
        forwards: list[Any] = []
        original_forward = torch.nn.Sequential.forward

        def counting_forward(self, *args, **kwargs):
            forwards.append(args)
            return original_forward(self, *args, **kwargs)

        with mock.patch.object(torch.nn.Sequential, "forward", counting_forward):
            replay = resolve_compressed_replay(model, inputs, spec)
        self.assertIsNone(replay)
        self.assertEqual(forwards, [])

    def test_noop_without_linear_layers_still_validates_explicit_names(self):
        # The no-op relaxation covers implicit discovery only: an explicit
        # layer name that does not resolve in a Conv-only model is still a
        # config error on the k >= N path (a typo is never silently ignored).
        model = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 1, bias=False))
        inputs = [torch.randn(1, 1, 3, 3) for _ in range(2)]
        spec = parse_compression_config(
            {"n_clusters": 99, "seed": 0, "layers": ["0.999"]}
        )
        with self.assertRaises(ValueError) as cm:
            preflight_compression(model, inputs, spec)
        self.assertIn("0.999", str(cm.exception))
        self.assertIn("gptq.compression.layers", str(cm.exception))

    def test_unreliable_counts_without_linear_layers_defer_rejection(self):
        # Unreliable counts (mapping-style entries) defer the no-op decision
        # into the replay resolution, so the preflight must not reject a
        # Conv-only model on implicit discovery for them either (matching the
        # pre-regression behavior where the preflight returned early).
        model = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 1, bias=False))
        inputs = [{"x": torch.randn(1, 3, 3)} for _ in range(2)]
        spec = parse_compression_config({"n_clusters": 2, "seed": 0})
        preflight_compression(model, inputs, spec)


class TestResolveCompressedReplay(unittest.TestCase):
    def test_batch1_replay_selects_weighted_representatives(self):
        inputs = _clustered_inputs([5, 3, 4])
        spec = parse_compression_config({"n_clusters": 3, "seed": 0})
        replay = resolve_compressed_replay(torch.nn.Linear(16, 8), inputs, spec)
        assert replay is not None
        self.assertEqual(len(replay.inputs), 3)
        # Ascending dataset order and lockstep weights: the representatives
        # of clusters at rows 0-4, 5-7 and 8-11 carry weights 5, 3 and 4 —
        # the raw kernel order (by cluster id) would read [4, 5, 3].
        self.assertEqual(replay.sample_weights, [5.0, 3.0, 4.0])
        indices = sorted(replay.result.selected_indices.tolist())
        for got, index in zip(replay.inputs, indices):
            self.assertTrue(torch.equal(got, inputs[index]))
        # Scale preservation: raw cluster sizes, never normalized.
        self.assertEqual(sum(replay.sample_weights), len(inputs))

    def test_mapping_entries_pass_through(self):
        inputs = [{"x": t} for t in _clustered_inputs([4, 4])]
        spec = parse_compression_config({"n_clusters": 2, "seed": 0})
        replay = resolve_compressed_replay(_KwargModel(), inputs, spec)
        assert replay is not None
        self.assertEqual(replay.sample_weights, [4.0, 4.0])
        indices = sorted(replay.result.selected_indices.tolist())
        for got, index in zip(replay.inputs, indices):
            self.assertIn("x", got)
            self.assertTrue(torch.equal(got["x"], inputs[index]["x"]))

    def test_batched_entries_are_split_into_per_row_samples(self):
        # Three batched entries of four rows each: the selected rows can fall
        # inside a batch, so the replay splits entries per row (batch-1
        # replay decision).
        stacked = [
            torch.cat([t for t in group]) for group in _batched_groups([4, 4, 4])
        ]
        spec = parse_compression_config({"n_clusters": 3, "seed": 0})
        replay = resolve_compressed_replay(torch.nn.Linear(16, 8), stacked, spec)
        assert replay is not None
        self.assertEqual(len(replay.inputs), 3)
        for entry in replay.inputs:
            self.assertIsInstance(entry, torch.Tensor)
            self.assertEqual(tuple(entry.shape), (1, 16))
        self.assertEqual(sum(replay.sample_weights), 12)

    def test_batched_sequence_entries_are_split_per_row(self):
        # A tuple/list entry whose tensors carry the batch on dim 0 splits
        # into per-row entries of the same kind (tuples stay tuples).
        centers = torch.randn(2, 16) * 10.0
        stacked = [(torch.cat([centers[c].reshape(1, -1)] * 2),) for c in range(2)]
        spec = parse_compression_config({"n_clusters": 2, "seed": 0})
        replay = resolve_compressed_replay(torch.nn.Linear(16, 8), stacked, spec)
        assert replay is not None
        self.assertEqual(len(replay.inputs), 2)
        for entry in replay.inputs:
            self.assertIsInstance(entry, tuple)
            self.assertEqual(len(entry), 1)
            self.assertEqual(tuple(entry[0].shape), (1, 16))
        self.assertEqual(sum(replay.sample_weights), 4)

    def test_k_at_or_above_n_is_a_noop_with_warning(self):
        inputs = _clustered_inputs([4, 4])
        spec = parse_compression_config({"n_clusters": 8, "seed": 0})
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            replay = resolve_compressed_replay(torch.nn.Linear(16, 8), inputs, spec)
        self.assertIsNone(replay)
        self.assertIn("WARNING", stdout.getvalue())
        with contextlib.redirect_stdout(io.StringIO()):
            replay = resolve_compressed_replay(
                torch.nn.Linear(16, 8),
                inputs,
                parse_compression_config({"n_clusters": 9, "seed": 0}),
            )
        self.assertIsNone(replay)

    def test_empty_calibration_inputs_fail(self):
        spec = parse_compression_config({"n_clusters": 2, "seed": 0})
        with self.assertRaises(ValueError):
            resolve_compressed_replay(torch.nn.Linear(16, 8), [], spec)

    def test_batched_mapping_entries_fail_loudly(self):
        # Mapping entries cannot infer their batch size; if they actually
        # carry more rows than entries, the alignment check must reject.
        centers = torch.randn(3, 16) * 10.0
        batched = [{"x": torch.cat([centers[c].reshape(1, -1)] * 2)} for c in range(3)]
        spec = parse_compression_config({"n_clusters": 2, "seed": 0})
        with self.assertRaises(ValueError) as cm:
            resolve_compressed_replay(_KwargModel(), batched, spec)
        self.assertIn("align", str(cm.exception))
        # The message must diagnose both known mismatches: batched
        # mapping-style entries and unbatched 1-D token-id entries (a (T,)
        # entry produces T pooled feature rows, not one).
        self.assertIn("mapping-style", str(cm.exception))
        self.assertIn("1-D", str(cm.exception))

    def test_batched_mapping_entries_fail_before_silent_noop(self):
        # The reviewer's repro: two mapping entries actually carrying four
        # samples each. The inferred count is two, so with k=2 the early
        # no-op decision would silently skip compression before the
        # alignment check runs. The no-op decision is deferred for
        # unreliable counts, and the alignment check rejects explicitly.
        batched = [{"x": torch.randn(4, 16)} for _ in range(2)]
        spec = parse_compression_config({"n_clusters": 2, "seed": 0})
        with self.assertRaises(ValueError) as cm:
            resolve_compressed_replay(_KwargModel(), batched, spec)
        self.assertIn("align", str(cm.exception))
        self.assertIn("mapping-style", str(cm.exception))

    def test_deferred_noop_when_unreliable_counts_are_confirmed(self):
        # Single-sample mapping entries: the inferred count is confirmed by
        # the alignment check, so a k >= N config still runs the no-op path
        # (after paying the feature-collection replay).
        inputs = [{"x": t} for t in _clustered_inputs([2, 2])]
        spec = parse_compression_config({"n_clusters": 4, "seed": 0})
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            replay = resolve_compressed_replay(_KwargModel(), inputs, spec)
        self.assertIsNone(replay)
        out = stdout.getvalue()
        self.assertIn("Collecting", out)
        self.assertIn("WARNING", out)

    def test_scan_samples_caps_scan_and_keeps_full_set_selection(self):
        # The scan runs on the evenly spaced subsample; the winner's
        # selection is recomputed on the full matrix, so the returned
        # weights are full-set cluster sizes, not scan-set sizes. A
        # multi-layer model is required: a single captured layer skips the
        # scan entirely (the silhouette cannot affect the layer choice).
        inputs = _clustered_inputs([5, 3, 4])
        spec = parse_compression_config({"n_clusters": 3, "seed": 0, "scan_samples": 5})
        seen_rows: list[int] = []
        real = gptq_compression_mod.select_best_layer

        def spy(features, *args, **kwargs):
            for matrix in features.values():
                seen_rows.append(int(matrix.shape[0]))
            return real(features, *args, **kwargs)

        with mock.patch.object(gptq_compression_mod, "select_best_layer", spy):
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                replay = resolve_compressed_replay(_TwoLinearModel(), inputs, spec)
        assert replay is not None
        # The scan saw only the subsample (both captured layers).
        self.assertEqual(seen_rows, [5, 5])
        # Full-set selection: raw cluster sizes keep the full-set scale.
        self.assertEqual(replay.sample_weights, [5.0, 3.0, 4.0])
        self.assertEqual(sum(replay.sample_weights), 12)
        self.assertIn("subsampled", stdout.getvalue())

    def test_capped_scan_stamps_chosen_layer_on_selection_result(self):
        # Reviewer round #14: the capped path re-selects the winning layer's
        # representatives with select_representatives(), whose SelectionResult
        # carries no layer key — the metadata must be stamped back (as the
        # single-candidate-layer path does), or replay.chosen_layer and
        # replay.result.chosen_layer disagree.
        inputs = _clustered_inputs([5, 3, 4])
        spec = parse_compression_config({"n_clusters": 3, "seed": 0, "scan_samples": 5})
        replay = resolve_compressed_replay(_TwoLinearModel(), inputs, spec)
        assert replay is not None
        self.assertIsNotNone(replay.chosen_layer)
        self.assertEqual(replay.result.chosen_layer, replay.chosen_layer)

    def test_scan_samples_at_or_above_n_scans_full_set(self):
        # A cap at or above the row count is a no-op: identical output to
        # the uncapped config. Multi-layer model (see the caps test above).
        inputs = _clustered_inputs([5, 3, 4])
        uncapped = resolve_compressed_replay(
            _TwoLinearModel(),
            inputs,
            parse_compression_config({"n_clusters": 3, "seed": 0}),
        )
        capped = resolve_compressed_replay(
            _TwoLinearModel(),
            inputs,
            parse_compression_config({"n_clusters": 3, "seed": 0, "scan_samples": 12}),
        )
        assert uncapped is not None and capped is not None
        self.assertEqual(
            capped.result.selected_indices.tolist(),
            uncapped.result.selected_indices.tolist(),
        )
        self.assertEqual(capped.sample_weights, uncapped.sample_weights)

    def test_same_seed_reproduces_selection(self):
        inputs = _clustered_inputs([5, 3, 4])
        spec = parse_compression_config({"n_clusters": 3, "seed": 42})
        first = resolve_compressed_replay(torch.nn.Linear(16, 8), inputs, spec)
        second = resolve_compressed_replay(torch.nn.Linear(16, 8), inputs, spec)
        assert first is not None and second is not None
        self.assertEqual(first.sample_weights, second.sample_weights)
        for a, b in zip(first.inputs, second.inputs):
            self.assertTrue(torch.equal(a, b))
        self.assertTrue(
            torch.equal(first.result.selected_indices, second.result.selected_indices)
        )

    def test_explicit_layer_selection_limits_features(self):
        model = _TwoLinearModel()
        inputs = _clustered_inputs([4, 4])
        spec = parse_compression_config({"n_clusters": 2, "seed": 0, "layers": ["m.0"]})
        replay = resolve_compressed_replay(model, inputs, spec)
        assert replay is not None
        self.assertEqual(replay.chosen_layer, "m.0")

    def test_single_candidate_layer_skips_best_layer_scan(self):
        # One captured layer: the silhouette cannot affect the layer
        # choice, so select_best_layer (the O(N^2) scan) must not run at
        # all — even with scan_samples configured.
        inputs = _clustered_inputs([5, 3, 4])
        spec = parse_compression_config(
            {"n_clusters": 3, "seed": 0, "layers": ["m.0"], "scan_samples": 5}
        )
        with mock.patch.object(gptq_compression_mod, "select_best_layer") as scan_mock:
            replay = resolve_compressed_replay(_TwoLinearModel(), inputs, spec)
        assert replay is not None
        scan_mock.assert_not_called()
        self.assertEqual(replay.chosen_layer, "m.0")
        self.assertEqual(replay.result.chosen_layer, "m.0")
        # Full-set selection with raw cluster sizes, in ascending order.
        self.assertEqual(replay.sample_weights, [5.0, 3.0, 4.0])

    def test_single_candidate_layer_supports_k_one(self):
        # k=1 has no defined silhouette, so the previous best-layer path
        # rejected it even with a single candidate layer; the direct
        # selection accepts it.
        inputs = _clustered_inputs([5, 3, 4])
        spec = parse_compression_config({"n_clusters": 1, "seed": 0, "layers": ["m.0"]})
        with mock.patch.object(gptq_compression_mod, "select_best_layer") as scan_mock:
            replay = resolve_compressed_replay(_TwoLinearModel(), inputs, spec)
        assert replay is not None
        scan_mock.assert_not_called()
        self.assertEqual(replay.chosen_layer, "m.0")
        self.assertEqual(len(replay.inputs), 1)
        self.assertEqual(replay.sample_weights, [12.0])

    def test_k_one_best_rejected_before_feature_collection(self):
        # features: best requires k >= 2 (silhouette criterion); reject
        # before paying the N-forward feature-collection replay. No model
        # forward may run for the doomed config.
        inputs = _clustered_inputs([4])
        model = _TwoLinearModel()
        forwards: list[Any] = []
        original_forward = _TwoLinearModel.forward

        def counting_forward(self, *args, **kwargs):
            forwards.append(args)
            return original_forward(self, *args, **kwargs)

        with mock.patch.object(_TwoLinearModel, "forward", counting_forward):
            with self.assertRaises(ValueError) as cm:
                resolve_compressed_replay(
                    model,
                    inputs,
                    parse_compression_config({"n_clusters": 1, "seed": 0}),
                )
        self.assertIn("at least 2", str(cm.exception))
        self.assertIn("silhouette", str(cm.exception))
        self.assertEqual(forwards, [])

    def test_invalid_layer_name_fails_before_any_forward(self):
        # resolve_compressed_replay runs the preflight first, so an unknown
        # explicit layer name must fail with zero model forwards — the
        # collector never registers hooks and never replays the set.
        inputs = _clustered_inputs([4, 4])
        forwards: list[Any] = []
        original_forward = _TwoLinearModel.forward

        def counting_forward(self, *args, **kwargs):
            forwards.append(args)
            return original_forward(self, *args, **kwargs)

        with mock.patch.object(_TwoLinearModel, "forward", counting_forward):
            with self.assertRaises(ValueError) as cm:
                resolve_compressed_replay(
                    _TwoLinearModel(),
                    inputs,
                    parse_compression_config(
                        {"n_clusters": 2, "seed": 0, "layers": ["m.999"]}
                    ),
                )
        self.assertIn("m.999", str(cm.exception))
        self.assertEqual(forwards, [])

    def test_k_one_best_single_layer_bypass_still_works(self):
        # k=1 stays valid for best when a single candidate layer is
        # captured: the silhouette cannot affect the layer choice.
        inputs = _clustered_inputs([4])
        spec = parse_compression_config({"n_clusters": 1, "seed": 0, "layers": ["m.0"]})
        replay = resolve_compressed_replay(_TwoLinearModel(), inputs, spec)
        assert replay is not None
        self.assertEqual(replay.sample_weights, [4.0])

    def test_k_one_concat_selects_single_representative(self):
        # features: concat has no silhouette, so k=1 is valid there.
        inputs = _clustered_inputs([4])
        spec = parse_compression_config(
            {"n_clusters": 1, "seed": 0, "features": "concat"}
        )
        replay = resolve_compressed_replay(torch.nn.Linear(16, 8), inputs, spec)
        assert replay is not None
        self.assertEqual(len(replay.inputs), 1)
        self.assertEqual(replay.sample_weights, [4.0])

    def test_k_one_best_rejected_after_deferred_count_confirmation(self):
        # Unreliable counts defer the no-op decision, so the k>=2 rejection
        # runs after feature collection with the actual captured-layer
        # count (multi-layer model, mapping-style entries).
        inputs = [{"x": t} for t in _clustered_inputs([2, 2])]
        with self.assertRaises(ValueError) as cm:
            resolve_compressed_replay(
                _TwoLinearModel(),
                inputs,
                parse_compression_config({"n_clusters": 1, "seed": 0}),
            )
        self.assertIn("at least 2", str(cm.exception))

    def test_concat_features_mode(self):
        model = _TwoLinearModel()
        inputs = _clustered_inputs([4, 4])
        spec = parse_compression_config(
            {"n_clusters": 2, "seed": 0, "features": "concat"}
        )
        replay = resolve_compressed_replay(model, inputs, spec)
        assert replay is not None
        self.assertIsNone(replay.chosen_layer)
        self.assertEqual(len(replay.inputs), 2)


def _batched_groups(sizes: list[int], dim: int = 16) -> list[list[torch.Tensor]]:
    """Group the clustered samples into per-entry batches of ``size`` rows."""
    flat = _clustered_inputs(sizes, dim=dim)
    groups: list[list[torch.Tensor]] = []
    offset = 0
    for size in sizes:
        groups.append(flat[offset : offset + size])
        offset += size
    return groups


class TestHessianFidelity(unittest.TestCase):
    def test_weighted_compressed_hessian_matches_full_set(self):
        # Unequal, perfectly homogeneous clusters: the raw cluster sizes must
        # pair with their own representatives — any weight/representative
        # mismatch breaks the equality. This pins both the scale-preservation
        # (weights.sum() == N) and the per-representative pairing decisions.
        inputs = _clustered_inputs([5, 3])
        linear = torch.nn.Linear(16, 8, bias=False)
        spec = parse_compression_config({"n_clusters": 2, "seed": 0})
        replay = resolve_compressed_replay(linear, inputs, spec)
        assert replay is not None
        self.assertEqual(replay.sample_weights, [5.0, 3.0])

        g_full = GPTQ(linear)
        for x in inputs:
            g_full.add_batch(x, None)
        g_comp = GPTQ(linear)
        for x, weight in zip(replay.inputs, replay.sample_weights):
            g_comp.add_batch(x, None, weight=weight)
        assert g_full.H is not None and g_comp.H is not None
        self.assertTrue(torch.allclose(g_full.H, g_comp.H, rtol=1e-5, atol=1e-6))


class TestGPTQStageCompression(unittest.TestCase):
    def _run_stage(self, stage_cfg, calibration_inputs):
        """Run the GPTQ stage end to end, spying on GPTQ.add_batch weights.

        Returns ``(adapter, ctx, captured_weights, expected_replay)`` where
        ``expected_replay`` is the independent resolution of the same spec
        against the same (pre-prepare) model, or ``None`` for the no-op
        paths.
        """
        torch.manual_seed(123)
        adapter = _ReplayAdapter()
        model = _TwoLinearModel().eval()
        ctx = RecipeContext(
            cfg={},
            adapter=adapter,
            model=model,
            calibration_inputs=calibration_inputs,
        )
        expected = None
        compression = stage_cfg.get("compression")
        if compression is not None:
            expected = resolve_compressed_replay(
                model, calibration_inputs, parse_compression_config(compression)
            )

        captured: list[Any] = []
        original_add_batch = GPTQ.add_batch

        def spy(gptq_self, inp, out=None, **kwargs):
            captured.append(kwargs.get("weight"))
            return original_add_batch(gptq_self, inp, out, **kwargs)

        with (
            contextlib.redirect_stdout(io.StringIO()),
            mock.patch.object(GPTQ, "add_batch", spy),
            _stub_adapters_module(),
        ):
            GPTQStage().run(ctx, stage_cfg)
        return adapter, ctx, captured, expected

    def test_weights_reach_add_batch_per_representative(self):
        inputs = _clustered_inputs([5, 3, 4])
        compression = {"n_clusters": 3, "seed": 0}
        adapter, ctx, captured, expected = self._run_stage(
            {"name": "gptq", "show_progress": False, "compression": compression},
            inputs,
        )
        assert expected is not None
        assert adapter.forwarded is not None
        # The adapter receives the compressed set, not the full inputs.
        self.assertIsNot(adapter.forwarded[2], ctx.calibration_inputs)
        self.assertEqual(len(adapter.forwarded[2]), 3)
        for got, want in zip(adapter.forwarded[2], expected.inputs):
            self.assertTrue(torch.equal(got, want))
        # Both Linear modules are hooked on the same replay forward, so every
        # cluster-size weight appears once per module, in replay-batch order.
        self.assertEqual(
            captured, [w for w in expected.sample_weights for _ in range(2)]
        )

    def test_batched_calibration_entries_reach_add_batch(self):
        # Batch-1 replay decision: batched entries are split per row, so the
        # weights still reach add_batch as one scalar per representative.
        stacked = [torch.cat(group) for group in _batched_groups([4, 4, 4])]
        compression = {"n_clusters": 3, "seed": 0}
        adapter, ctx, captured, expected = self._run_stage(
            {"name": "gptq", "show_progress": False, "compression": compression},
            stacked,
        )
        assert expected is not None
        assert adapter.forwarded is not None
        self.assertEqual(len(adapter.forwarded[2]), 3)
        self.assertEqual(
            captured, [w for w in expected.sample_weights for _ in range(2)]
        )

    def test_without_compression_stage_is_unchanged(self):
        inputs = _clustered_inputs([4, 4])
        with mock.patch.object(GPTQStage, "_resolve_sensitivity") as smse_mock:
            adapter, ctx, captured, expected = self._run_stage(
                {"name": "gptq", "show_progress": False}, inputs
            )
        smse_mock.assert_not_called()
        self.assertIsNone(expected)
        assert adapter.forwarded is not None
        # The full set is replayed and no weights reach the kernel.
        self.assertIs(adapter.forwarded[2], ctx.calibration_inputs)
        self.assertTrue(all(w is None for w in captured))

    def test_compression_does_not_mutate_calibration_inputs(self):
        # Scope guard: the compressed set replaces only the GPTQ stage's
        # replay; ctx.calibration_inputs (later consumed by the PTQ stage's
        # dataset-wide observers) keep the full set.
        inputs = _clustered_inputs([5, 3, 4])
        snapshot = [t.clone() for t in inputs]
        _, ctx, _, _ = self._run_stage(
            {
                "name": "gptq",
                "show_progress": False,
                "compression": {"n_clusters": 3, "seed": 0},
            },
            inputs,
        )
        self.assertIs(ctx.calibration_inputs, inputs)
        self.assertEqual(len(ctx.calibration_inputs), len(snapshot))
        for got, want in zip(ctx.calibration_inputs, snapshot):
            self.assertTrue(torch.equal(got, want))

    def test_k_at_or_above_n_runs_full_set_without_weights(self):
        inputs = _clustered_inputs([4, 4])
        adapter, ctx, captured, expected = self._run_stage(
            {
                "name": "gptq",
                "show_progress": False,
                "compression": {"n_clusters": 8, "seed": 0},
            },
            inputs,
        )
        self.assertIsNone(expected)
        assert adapter.forwarded is not None
        self.assertIs(adapter.forwarded[2], ctx.calibration_inputs)
        self.assertTrue(all(w is None for w in captured))

    def test_same_seed_gives_identical_stage_replay(self):
        inputs = _clustered_inputs([5, 3, 4])
        stage_cfg = {
            "name": "gptq",
            "show_progress": False,
            "compression": {"n_clusters": 3, "seed": 42},
        }
        first_adapter, _, first_captured, _ = self._run_stage(stage_cfg, inputs)
        second_adapter, _, second_captured, _ = self._run_stage(stage_cfg, inputs)
        assert first_adapter.forwarded is not None
        assert second_adapter.forwarded is not None
        self.assertEqual(first_captured, second_captured)
        self.assertEqual(len(first_adapter.forwarded[2]), 3)
        for got, want in zip(first_adapter.forwarded[2], second_adapter.forwarded[2]):
            self.assertTrue(torch.equal(got, want))

    def test_sample_weights_capability_flag_matches_quantizer_support(self):
        # The stage gate must be an explicit capability, not an
        # allow-by-default isinstance check: every built-in config
        # subclasses GPTQConfig, so only the flag can distinguish quantizers
        # that apply sample_weights (classic GPTQ) from those that silently
        # drop it (universal, Qwen3-VL, Gemma4 — rejected in validate() —
        # and FPI, which inherits GPTQConfig.validate() but calls
        # add_batch(inp, out) without a weight).
        self.assertTrue(GPTQConfig().supports_sample_weights)
        self.assertFalse(UniversalGPTQConfig().supports_sample_weights)
        self.assertFalse(Qwen3VLGPTQConfig().supports_sample_weights)
        self.assertFalse(Gemma4GPTQConfig().supports_sample_weights)
        self.assertFalse(FPIGPTQConfig().supports_sample_weights)

    def test_capability_flag_is_not_a_config_field(self):
        # ClassVar: the flag must stay out of the dataclass field surface so
        # it is not a config knob, not accepted by __init__, and not
        # forwarded by filter_dataclass_kwargs.
        names = {f.name for f in fields(GPTQConfig)}
        self.assertNotIn("supports_sample_weights", names)
        with self.assertRaises(TypeError):
            GPTQConfig(  # type: ignore[call-arg] # pylint: disable=unexpected-keyword-arg
                supports_sample_weights=False,
            )

    def test_flagged_false_config_rejects_compression_before_replay(self):
        # Exercise the flag branch directly (not through the universal
        # variant) by resolving a config whose quantizer drops
        # sample_weights: FPI inherits GPTQConfig.validate(), which accepts
        # the knob, so only the capability flag can catch it.
        torch.manual_seed(123)
        adapter = _ReplayAdapter()
        ctx = RecipeContext(
            cfg={},
            adapter=adapter,
            model=_TwoLinearModel().eval(),
            calibration_inputs=_clustered_inputs([4, 4]),
        )
        with self.assertRaises(ValueError) as cm:
            with (
                contextlib.redirect_stdout(io.StringIO()),
                _stub_adapters_module(lambda adapter: FPIGPTQConfig),
            ):
                GPTQStage().run(
                    ctx,
                    {
                        "name": "gptq",
                        "show_progress": False,
                        "compression": {"n_clusters": 2, "seed": 0},
                    },
                )
        self.assertIn("sample_weights", str(cm.exception))
        self.assertIsNone(adapter.forwarded)

    def test_unflagged_adapter_rejects_compression_before_replay(self):
        # The replay contract is opt-in per adapter: an adapter that does not
        # declare `preserves_calibration_replay` (e.g. one that merges,
        # splits or reorders entries) is rejected before the feature
        # collection and any replay.
        class _UnflaggedAdapter(_ReplayAdapter):
            preserves_calibration_replay = False

        torch.manual_seed(123)
        adapter = _UnflaggedAdapter()
        ctx = RecipeContext(
            cfg={},
            adapter=adapter,
            model=_TwoLinearModel().eval(),
            calibration_inputs=_clustered_inputs([4, 4]),
        )
        with mock.patch.object(gptq_mod, "resolve_compressed_replay") as resolve_mock:
            with self.assertRaises(ValueError) as cm:
                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    _stub_adapters_module(),
                ):
                    GPTQStage().run(
                        ctx,
                        {
                            "name": "gptq",
                            "show_progress": False,
                            "compression": {"n_clusters": 2, "seed": 0},
                        },
                    )
        resolve_mock.assert_not_called()
        self.assertIn("preserves_calibration_replay", str(cm.exception))
        self.assertIsNone(adapter.forwarded)

    def test_inherited_capability_with_forward_override_rejected(self):
        # Reviewer round #10: `preserves_calibration_replay` is inherited, so
        # a subclass that overrides `forward_calibration()` (e.g. to reorder
        # the replay entries) silently keeps the base declaration without
        # honoring its contract — and the captured-batch count cannot detect
        # reordering. The stage must reject such an adapter before the
        # feature collection and any replay unless the capability is
        # redeclared explicitly in the overriding class body.
        class _ReorderingAdapter(_ReplayAdapter):
            # Reviewer's repro: reverses the delivered entries while
            # inheriting preserves_calibration_replay = True.
            def forward_calibration(self, ctx, model, calibration_inputs, *, desc):
                super().forward_calibration(
                    ctx,
                    model,
                    list(reversed(calibration_inputs)),
                    desc=desc,
                )

        torch.manual_seed(123)
        adapter = _ReorderingAdapter()
        ctx = RecipeContext(
            cfg={},
            adapter=adapter,
            model=_TwoLinearModel().eval(),
            calibration_inputs=_clustered_inputs([2, 2]),
        )
        with mock.patch.object(gptq_mod, "resolve_compressed_replay") as resolve_mock:
            with self.assertRaises(ValueError) as cm:
                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    _stub_adapters_module(),
                ):
                    GPTQStage().run(
                        ctx,
                        {
                            "name": "gptq",
                            "show_progress": False,
                            "compression": {"n_clusters": 2, "seed": 0},
                        },
                    )
        resolve_mock.assert_not_called()
        self.assertIn("preserves_calibration_replay", str(cm.exception))
        self.assertIn("forward_calibration", str(cm.exception))
        self.assertIsNone(adapter.forwarded)

    def test_redeclared_capability_with_forward_override_accepted(self):
        # The redeclaration gate is an explicit opt-in, not a ban on
        # overriding: a subclass that overrides forward_calibration() and
        # redeclares `preserves_calibration_replay = True` in its own class
        # body runs the compressed replay (the declaration is the adapter
        # author's conscious contract acceptance).
        class _RedeclaringAdapter(_ReplayAdapter):
            preserves_calibration_replay = True  # explicit redeclaration

            def forward_calibration(self, ctx, model, calibration_inputs, *, desc):
                super().forward_calibration(ctx, model, calibration_inputs, desc=desc)

        torch.manual_seed(123)
        adapter = _RedeclaringAdapter()
        ctx = RecipeContext(
            cfg={},
            adapter=adapter,
            model=_TwoLinearModel().eval(),
            calibration_inputs=_clustered_inputs([4, 4]),
        )
        with (
            contextlib.redirect_stdout(io.StringIO()),
            _stub_adapters_module(),
        ):
            GPTQStage().run(
                ctx,
                {
                    "name": "gptq",
                    "show_progress": False,
                    "compression": {"n_clusters": 2, "seed": 0},
                },
            )
        # The compressed replay ran end to end: two representatives
        # delivered, two batches captured, no contract violation raised.
        assert adapter.forwarded is not None
        self.assertEqual(len(adapter.forwarded[2]), 2)

    def test_indirect_inheritance_override_rejected(self):
        # Reviewer round #19: the redeclaration gate must cover indirect
        # inheritance too. `Leaf` inherits the reordering override from
        # `Mid` (which itself only inherits the capability declaration), so
        # `Leaf.__dict__` contains neither — the gate must walk the MRO to
        # the defining class and reject the run before any replay.
        class _Mid(_ReplayAdapter):
            def forward_calibration(self, ctx, model, calibration_inputs, *, desc):
                super().forward_calibration(
                    ctx,
                    model,
                    list(reversed(calibration_inputs)),
                    desc=desc,
                )

        class _Leaf(_Mid):
            pass

        torch.manual_seed(123)
        adapter = _Leaf()
        ctx = RecipeContext(
            cfg={},
            adapter=adapter,
            model=_TwoLinearModel().eval(),
            calibration_inputs=_clustered_inputs([2, 2]),
        )
        with mock.patch.object(gptq_mod, "resolve_compressed_replay") as resolve_mock:
            with self.assertRaises(ValueError) as cm:
                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    _stub_adapters_module(),
                ):
                    GPTQStage().run(
                        ctx,
                        {
                            "name": "gptq",
                            "show_progress": False,
                            "compression": {"n_clusters": 2, "seed": 0},
                        },
                    )
        resolve_mock.assert_not_called()
        self.assertIn("preserves_calibration_replay", str(cm.exception))
        self.assertIn("forward_calibration", str(cm.exception))
        self.assertIn("_Mid", str(cm.exception))
        self.assertIsNone(adapter.forwarded)

    def test_indirect_inheritance_redeclaration_at_defining_class_accepted(self):
        # The indirect-inheritance gate is satisfied by declaring the
        # capability in the class that defines the effective
        # forward_calibration(): a leaf with no declarations of its own runs
        # the compressed replay end to end.
        class _Mid(_ReplayAdapter):
            preserves_calibration_replay = True  # explicit redeclaration

            def forward_calibration(self, ctx, model, calibration_inputs, *, desc):
                super().forward_calibration(ctx, model, calibration_inputs, desc=desc)

        class _Leaf(_Mid):
            pass

        torch.manual_seed(123)
        adapter = _Leaf()
        ctx = RecipeContext(
            cfg={},
            adapter=adapter,
            model=_TwoLinearModel().eval(),
            calibration_inputs=_clustered_inputs([4, 4]),
        )
        with (
            contextlib.redirect_stdout(io.StringIO()),
            _stub_adapters_module(),
        ):
            GPTQStage().run(
                ctx,
                {
                    "name": "gptq",
                    "show_progress": False,
                    "compression": {"n_clusters": 2, "seed": 0},
                },
            )
        assert adapter.forwarded is not None
        self.assertEqual(len(adapter.forwarded[2]), 2)

    def test_merged_batches_rejected_by_captured_count_check(self):
        # The reviewer's repro: an adapter that declares the capability but
        # combines two representatives into one forward. Count validation
        # alone cannot detect reordering, but it must catch merged batches:
        # the merged batch would receive only the first scalar weight across
        # all of its rows (GPTQ.add_batch scales the whole batch input by
        # sqrt(w)), biasing the Hessian (5*(1^2+10^2) instead of
        # 5*1^2+3*10^2).
        torch.manual_seed(123)
        adapter = _MergingReplayAdapter()
        ctx = RecipeContext(
            cfg={},
            adapter=adapter,
            model=_TwoLinearModel().eval(),
            calibration_inputs=_clustered_inputs([5, 3]),
        )
        with self.assertRaises(ValueError) as cm:
            with (
                contextlib.redirect_stdout(io.StringIO()),
                _stub_adapters_module(),
            ):
                GPTQStage().run(
                    ctx,
                    {
                        "name": "gptq",
                        "show_progress": False,
                        "compression": {"n_clusters": 2, "seed": 0},
                    },
                )
        # The failure happens after the replay (the adapter ran) but before
        # any GPTQ weight update: the batch counts disagree.
        assert adapter.forwarded is not None
        self.assertEqual(len(adapter.forwarded[2]), 2)
        self.assertIn("captured", str(cm.exception))
        self.assertIn("representative", str(cm.exception))

    def test_explicit_sample_weights_rejected_before_feature_collection(self):
        # The compressed replay overwrites sample_weights with the raw
        # cluster sizes, so an explicit user-provided weighting (e.g. a
        # per-dataset re-weighting like [1, 1, 0, 0]) would be silently
        # replaced on the compressed path. Rejected before the N-forward
        # feature collection.
        torch.manual_seed(123)
        adapter = _ReplayAdapter()
        ctx = RecipeContext(
            cfg={},
            adapter=adapter,
            model=_TwoLinearModel().eval(),
            calibration_inputs=_clustered_inputs([2, 2]),
        )
        with mock.patch.object(gptq_mod, "resolve_compressed_replay") as resolve_mock:
            with self.assertRaises(ValueError) as cm:
                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    _stub_adapters_module(),
                ):
                    GPTQStage().run(
                        ctx,
                        {
                            "name": "gptq",
                            "show_progress": False,
                            "compression": {"n_clusters": 2, "seed": 0},
                            "sample_weights": [1, 1, 0, 0],
                        },
                    )
        resolve_mock.assert_not_called()
        self.assertIn("sample_weights", str(cm.exception))
        self.assertIsNone(adapter.forwarded)

    def test_explicit_sample_weights_rejected_on_noop_path(self):
        # The rejection must not depend on k vs N: even when n_clusters >= N
        # would make compression a no-op that keeps the original weights,
        # the combination is rejected up front so the effective objective
        # does not silently flip between the no-op and compressed paths.
        torch.manual_seed(123)
        adapter = _ReplayAdapter()
        ctx = RecipeContext(
            cfg={},
            adapter=adapter,
            model=_TwoLinearModel().eval(),
            calibration_inputs=_clustered_inputs([2, 2]),
        )
        with mock.patch.object(gptq_mod, "resolve_compressed_replay") as resolve_mock:
            with self.assertRaises(ValueError) as cm:
                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    _stub_adapters_module(),
                ):
                    GPTQStage().run(
                        ctx,
                        {
                            "name": "gptq",
                            "show_progress": False,
                            "compression": {"n_clusters": 99, "seed": 0},
                            "sample_weights": [1, 1, 0, 0],
                        },
                    )
        resolve_mock.assert_not_called()
        self.assertIn("sample_weights", str(cm.exception))
        self.assertIsNone(adapter.forwarded)

    def test_dropper_config_skips_feature_collection_replay(self):
        # A doomed config must fail before paying the N-forward
        # feature-collection replay, the clustering and the silhouette
        # scan: resolve_compressed_replay is never invoked.
        torch.manual_seed(123)
        adapter = _ReplayAdapter()
        ctx = RecipeContext(
            cfg={},
            adapter=adapter,
            model=_TwoLinearModel().eval(),
            calibration_inputs=_clustered_inputs([4, 4]),
        )
        with mock.patch.object(gptq_mod, "resolve_compressed_replay") as resolve_mock:
            with self.assertRaises(ValueError) as cm:
                GPTQStage().run(
                    ctx,
                    {
                        "name": "gptq",
                        "variant": "universal",
                        "show_progress": False,
                        "compression": {"n_clusters": 2, "seed": 0},
                    },
                )
        resolve_mock.assert_not_called()
        self.assertIn("sample_weights", str(cm.exception))
        self.assertIsNone(adapter.forwarded)

    def test_invalid_compression_skips_smse_sensitivity(self):
        # The compression section is parsed and validated before the SMSE
        # sensitivity resolution: a doomed section must not pay the
        # forward/backward sensitivity passes or write a sensitivity cache.
        torch.manual_seed(123)
        adapter = _ReplayAdapter()
        ctx = RecipeContext(
            cfg={},
            adapter=adapter,
            model=_TwoLinearModel().eval(),
            calibration_inputs=_clustered_inputs([4, 4]),
        )
        with mock.patch.object(GPTQStage, "_resolve_sensitivity") as smse_mock:
            with self.assertRaises(ValueError) as cm:
                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    _stub_adapters_module(),
                ):
                    GPTQStage().run(
                        ctx,
                        {
                            "name": "gptq",
                            "show_progress": False,
                            "mse": "smse",
                            "sensitivity": {"mode": "save", "path": "sens.pt"},
                            "compression": {"n_clusters": 0, "seed": 0},
                        },
                    )
        smse_mock.assert_not_called()
        self.assertIn("n_clusters", str(cm.exception))
        self.assertIsNone(adapter.forwarded)

    def test_unsupported_quantizer_skips_smse_sensitivity(self):
        # A quantizer that drops sample_weights fails before the SMSE
        # sensitivity resolution: no sensitivity passes, no cache write.
        torch.manual_seed(123)
        adapter = _ReplayAdapter()
        ctx = RecipeContext(
            cfg={},
            adapter=adapter,
            model=_TwoLinearModel().eval(),
            calibration_inputs=_clustered_inputs([4, 4]),
        )
        with mock.patch.object(GPTQStage, "_resolve_sensitivity") as smse_mock:
            with self.assertRaises(ValueError) as cm:
                with contextlib.redirect_stdout(io.StringIO()):
                    GPTQStage().run(
                        ctx,
                        {
                            "name": "gptq",
                            "variant": "universal",
                            "show_progress": False,
                            "mse": "smse",
                            "sensitivity": {"mode": "save", "path": "sens.pt"},
                            "compression": {"n_clusters": 2, "seed": 0},
                        },
                    )
        smse_mock.assert_not_called()
        self.assertIn("sample_weights", str(cm.exception))
        self.assertIsNone(adapter.forwarded)

    def test_k_one_best_skips_smse_sensitivity(self):
        # Reviewer round #11: the model-structure k=1 rejection must precede
        # the SMSE sensitivity resolution, not only the feature collection:
        # a doomed config must not pay the forward/backward sensitivity
        # passes and must not write (or overwrite) a sensitivity cache file.
        torch.manual_seed(123)
        adapter = _ReplayAdapter()
        ctx = RecipeContext(
            cfg={},
            adapter=adapter,
            model=_TwoLinearModel().eval(),
            calibration_inputs=_clustered_inputs([4, 4]),
        )
        with tempfile.TemporaryDirectory() as tmp:
            cache = os.path.join(tmp, "sens.pt")
            with mock.patch.object(GPTQStage, "_resolve_sensitivity") as smse_mock:
                with self.assertRaises(ValueError) as cm:
                    with (
                        contextlib.redirect_stdout(io.StringIO()),
                        _stub_adapters_module(),
                    ):
                        GPTQStage().run(
                            ctx,
                            {
                                "name": "gptq",
                                "show_progress": False,
                                "mse": "smse",
                                "sensitivity": {"mode": "save", "path": cache},
                                "compression": {"n_clusters": 1, "seed": 0},
                            },
                        )
            smse_mock.assert_not_called()
            self.assertFalse(os.path.exists(cache))
        self.assertIn("at least 2", str(cm.exception))
        self.assertIsNone(adapter.forwarded)

    def test_invalid_layer_skips_smse_sensitivity(self):
        # Reviewer round #20 repro: an explicit compression layer name that
        # does not resolve in the model used to pass the preflight (it only
        # counted the names), so the SMSE sensitivity resolution paid its
        # forward/backward passes and overwrote the sensitivity cache before
        # the collector raised KeyError at hook registration. The preflight
        # now resolves the names against the model structure, so the run
        # fails before the sensitivity resolution: no forward passes at all
        # and the existing cache file is byte-for-byte unchanged.
        torch.manual_seed(123)
        adapter = _ReplayAdapter()
        ctx = RecipeContext(
            cfg={},
            adapter=adapter,
            model=_TwoLinearModel().eval(),
            calibration_inputs=_clustered_inputs([4, 4]),
        )
        forwards: list[Any] = []
        original_forward = _TwoLinearModel.forward

        def counting_forward(self, *args, **kwargs):
            forwards.append(args)
            return original_forward(self, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            cache = os.path.join(tmp, "sens.pt")
            with open(cache, "wb") as f:
                torch.save({"existing": torch.ones(1)}, f)
            with open(cache, "rb") as reader:
                cached_before = reader.read()
            with mock.patch.object(_TwoLinearModel, "forward", counting_forward):
                with mock.patch.object(GPTQStage, "_resolve_sensitivity") as smse_mock:
                    with self.assertRaises(ValueError) as cm:
                        with (
                            contextlib.redirect_stdout(io.StringIO()),
                            _stub_adapters_module(),
                        ):
                            GPTQStage().run(
                                ctx,
                                {
                                    "name": "gptq",
                                    "show_progress": False,
                                    "mse": "smse",
                                    "sensitivity": {
                                        "mode": "save",
                                        "path": cache,
                                    },
                                    "compression": {
                                        "n_clusters": 2,
                                        "seed": 0,
                                        "layers": ["m.999"],
                                    },
                                },
                            )
                smse_mock.assert_not_called()
            with open(cache, "rb") as reader:
                self.assertEqual(reader.read(), cached_before)
        self.assertIn("m.999", str(cm.exception))
        self.assertIn("gptq.compression.layers", str(cm.exception))
        # Zero model forwards: neither the sensitivity passes nor the
        # feature-collection replay ran.
        self.assertEqual(forwards, [])
        self.assertIsNone(adapter.forwarded)

    def test_valid_compression_still_resolves_smse_sensitivity(self):
        # The preflight rejects only doomed configs: a valid compression
        # section (k=2 over a multi-layer model) with the SMSE mode still
        # resolves the sensitivity and runs the compressed GPTQ replay end
        # to end. The mocked resolver returns weight-shaped tensors for
        # every module (what SensitivityCalibrator.compute_sensitivity_info
        # produces), so the propagation into GPTQConfig.sensitivity —
        # broken when the SMSE block moved below the config construction —
        # is exercised by the real quantizer's smse grid search.
        torch.manual_seed(123)
        adapter = _ReplayAdapter()
        ctx = RecipeContext(
            cfg={},
            adapter=adapter,
            model=_TwoLinearModel().eval(),
            calibration_inputs=_clustered_inputs([4, 4]),
        )

        class _AnyModuleSensitivity(dict):
            # compute_sensitivity_info() keys the tensors by the quantized
            # modules' qualified names; serve a broadcastable scalar for
            # any name the quantizer looks up.
            def __contains__(self, key: object) -> bool:
                return True

            def __getitem__(self, key: Any) -> torch.Tensor:
                return torch.ones(())

        with mock.patch.object(
            GPTQStage, "_resolve_sensitivity", return_value=_AnyModuleSensitivity()
        ) as smse_mock:
            # Inspect the quantizer's config at prepare() time (after the
            # replay, convert() has already consumed the Hessians): both the
            # resolved sensitivity tensors and the compressed cluster-size
            # weights must have reached the quantizer's config.
            captured: dict[str, Any] = {}
            real_prepare = gptq_mod.prepare

            def prepare_spy(model, quant_config=None, **kwargs):
                q_model = real_prepare(model, quant_config, **kwargs)
                quantizer = getattr(q_model, "tico_quantizer", None)
                assert quantizer is not None
                captured["sensitivity"] = getattr(quantizer.config, "sensitivity", None)
                captured["sample_weights"] = getattr(
                    quantizer.config, "sample_weights", None
                )
                return q_model

            with mock.patch.object(gptq_mod, "prepare", prepare_spy):
                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    _stub_adapters_module(),
                ):
                    GPTQStage().run(
                        ctx,
                        {
                            "name": "gptq",
                            "show_progress": False,
                            "mse": "smse",
                            "sensitivity": {"mode": "save", "path": "unused.pt"},
                            "compression": {"n_clusters": 2, "seed": 0},
                        },
                    )
        smse_mock.assert_called_once()
        # The resolved sensitivity tensors reached the quantizer (identity:
        # the exact dict the resolver returned, not the raw config mapping).
        self.assertIs(captured["sensitivity"], smse_mock.return_value)
        # The cluster-size weights reached the quantizer too: two
        # representatives for two clusters of four samples each.
        self.assertEqual(captured["sample_weights"], [4.0, 4.0])
        assert adapter.forwarded is not None
        self.assertEqual(len(adapter.forwarded[2]), 2)

    def test_invalid_dtype_precedes_smse_and_cache_writes(self):
        class _ContractAdapter(_ReplayAdapter):
            def get_calibration_contract(self, ctx):
                return {"input": "synthetic"}

        def compute(ctx):
            return {"m.0": ctx.require_model()(ctx.calibration_inputs[0])}

        @dataclass
        class _ExternalQwenConfig(Qwen3VLGPTQConfig):
            external_knob: int = 1

        @dataclass
        class _LeafConfig(_ExternalQwenConfig):
            another_option: int = 2

        @dataclass
        class _ExternalUniversalConfig(UniversalGPTQConfig):
            external_knob: int = 1

        for config_cls, mse, key, mode, value in product(
            (
                UniversalGPTQConfig,
                Qwen3VLGPTQConfig,
                _ExternalQwenConfig,
                _LeafConfig,
                _ExternalUniversalConfig,
            ),
            ("smse", "smse_for_gptq"),
            ("hessian_dtype", "inp_dtype"),
            ("compute", "save", "cache"),
            ("typo", "fp16"),
        ):
            with (
                self.subTest(
                    config=config_cls.__name__, mse=mse, key=key, mode=mode, value=value
                ),
                tempfile.TemporaryDirectory() as tmp,
            ):
                cache = Path(tmp) / "sensitivity.pt"
                manifest = GPTQStage._sensitivity_manifest_path(cache)
                sensitivity = {"mode": mode}
                if mode != "compute":
                    sensitivity["path"] = str(cache)
                if mode == "save":
                    cache.write_bytes(b"existing sensitivity")
                    manifest.write_bytes(b"existing manifest")

                # Only the built-in universal variant bypasses adapter selection.
                variant = (
                    "universal" if config_cls is UniversalGPTQConfig else "default"
                )
                model = torch.nn.Identity()
                ctx = RecipeContext(
                    cfg={},
                    adapter=_ContractAdapter(),
                    model=model,
                    calibration_inputs=[torch.ones(1)],
                )
                message = (
                    "Unsupported torch dtype: typo"
                    if value == "typo"
                    else f"{key} must be torch.float32 or torch.float64"
                )
                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    _stub_adapters_module(lambda adapter: config_cls),
                    mock.patch.object(
                        GPTQStage,
                        "_resolve_sensitivity",
                        wraps=GPTQStage._resolve_sensitivity,
                    ) as resolve,
                    mock.patch.object(model, "forward", wraps=model.forward) as forward,
                    mock.patch.object(
                        GPTQStage, "_compute_sensitivity", side_effect=compute
                    ) as compute_mock,
                    mock.patch.object(
                        gptq_mod,
                        "prepare",
                        side_effect=AssertionError("Invalid dtype reached prepare"),
                    ),
                    self.assertRaisesRegex(ValueError, message),
                ):
                    GPTQStage().run(
                        ctx,
                        {
                            "name": "gptq",
                            "variant": variant,
                            "mse": mse,
                            "sensitivity": sensitivity,
                            key: value,
                        },
                    )

                if mode == "save":
                    self.assertEqual(cache.read_bytes(), b"existing sensitivity")
                    self.assertEqual(manifest.read_bytes(), b"existing manifest")
                else:
                    self.assertFalse(cache.exists())
                    self.assertFalse(manifest.exists())
                self.assertNotIn("gptq_sensitivity_path", ctx.artifacts)
                resolve.assert_not_called()
                compute_mock.assert_not_called()
                forward.assert_not_called()

    def test_smse_normalizes_only_supported_dtype_fields(self):
        @dataclass
        class _CustomConfig(BaseConfig):
            hessian_dtype: str

            @property
            def name(self) -> str:
                return "custom_dtype"

        @dataclass
        class _CustomAliasConfig(Qwen3VLGPTQConfig):
            def __post_init__(self):
                if self.hessian_dtype == "custom":
                    self.hessian_dtype = torch.float64
                super().__post_init__()

        @dataclass
        class _InheritedAliasConfig(_CustomAliasConfig):
            external_knob: int = 1

        for variant, config_cls, hessian, inp in (
            ("universal", UniversalGPTQConfig, "FP64", "float"),
            ("default", Qwen3VLGPTQConfig, "double", "fp32"),
            ("default", _CustomConfig, "custom", "ignored"),
            ("default", _CustomAliasConfig, "custom", "fp32"),
            ("default", _InheritedAliasConfig, "custom", "fp32"),
        ):
            model = torch.nn.Identity()
            ctx = RecipeContext(cfg={}, adapter=_ReplayAdapter(), model=model)
            with (
                self.subTest(config=config_cls.__name__),
                contextlib.redirect_stdout(io.StringIO()),
                _stub_adapters_module(lambda adapter: config_cls),
                mock.patch.object(GPTQStage, "_compute_sensitivity", return_value={}),
                mock.patch.object(gptq_mod, "prepare", return_value=model) as prepare,
                mock.patch.object(gptq_mod, "convert", return_value=model),
            ):
                GPTQStage().run(
                    ctx,
                    {
                        "name": "gptq",
                        "variant": variant,
                        "mse": "smse_for_gptq",
                        "hessian_dtype": hessian,
                        "inp_dtype": inp,
                    },
                )
                config = prepare.call_args.args[1]
                self.assertIsInstance(config, config_cls)
                if config_cls is _CustomConfig:
                    self.assertEqual(config.hessian_dtype, "custom")
                    self.assertFalse(hasattr(config, "inp_dtype"))
                else:
                    self.assertIs(config.hessian_dtype, torch.float64)
                    self.assertIs(config.inp_dtype, torch.float32)

    def test_nearest_explicit_dtype_preflight_declaration_wins(self):
        @dataclass
        class _OptOut(Qwen3VLGPTQConfig):
            _preflight_smse_dtypes: ClassVar[bool] = False

        @dataclass
        class _OptIn(_OptOut):
            _preflight_smse_dtypes: ClassVar[bool] = True

            def __post_init__(self):
                super().__post_init__()

        class _OptOutLeaf(_OptOut):
            pass

        class _OptInLeaf(_OptIn):
            pass

        for config_cls in (_OptOut, _OptIn):
            self.assertNotIn(
                "_preflight_smse_dtypes", {f.name for f in fields(config_cls)}
            )

        for config_cls in (_OptOut, _OptOutLeaf):
            _preflight_gptq_dtypes(config_cls, {"inp_dtype": "typo"})
        for config_cls in (_OptIn, _OptInLeaf):
            with self.subTest(config=config_cls.__name__):
                with self.assertRaisesRegex(
                    ValueError, "Unsupported torch dtype: typo"
                ):
                    _preflight_gptq_dtypes(config_cls, {"inp_dtype": "typo"})

    def test_custom_config_class_receives_resolved_sensitivity(self):
        @dataclass
        class _SensitivityConfig(BaseConfig):
            sensitivity: dict[str, torch.Tensor] | None = None

            def __post_init__(self):
                constructed_with.append(self.sensitivity)
                if self.sensitivity is not None and not all(
                    isinstance(v, torch.Tensor) for v in self.sensitivity.values()
                ):
                    raise ValueError("Expected resolved sensitivity tensors")

            @property
            def name(self) -> str:
                return "custom_sensitivity"

        @dataclass
        class _RequiredSensitivityConfig(_SensitivityConfig):
            sensitivity: dict[str, torch.Tensor] = field()

        resolved = {"m.0": torch.ones(1)}
        raw_section = {"mode": "load", "path": "unused.pt"}
        for config_cls, mse, sensitivity_cfg in (
            (_SensitivityConfig, "smse", None),
            (_SensitivityConfig, "smse", raw_section),
            (_RequiredSensitivityConfig, "smse", None),
            (_SensitivityConfig, "smse_for_gptq", raw_section),
        ):
            with self.subTest(
                config=config_cls.__name__, mse=mse, mode=sensitivity_cfg
            ):
                constructed_with: list[dict[str, torch.Tensor] | None] = []
                torch.manual_seed(123)
                adapter = _ReplayAdapter()
                ctx = RecipeContext(
                    cfg={},
                    adapter=adapter,
                    model=_TwoLinearModel().eval(),
                    calibration_inputs=_clustered_inputs([4, 4]),
                )
                captured: dict[str, Any] = {}

                def prepare_spy(model, quant_config=None, **kwargs):
                    # A non-GPTQConfig class is not registered with any
                    # quantizer: capture the config the stage built and skip
                    # the real wrapping.
                    captured["config"] = quant_config
                    return model

                payload: dict[str, Any] = {"show_progress": False, "mse": mse}
                if sensitivity_cfg is not None:
                    payload["sensitivity"] = sensitivity_cfg
                with mock.patch.object(
                    GPTQStage, "_resolve_sensitivity", return_value=resolved
                ) as smse_mock:
                    with mock.patch.object(gptq_mod, "prepare", prepare_spy):
                        with mock.patch.object(
                            gptq_mod, "convert", lambda model, inplace=False: model
                        ):
                            with (
                                contextlib.redirect_stdout(io.StringIO()),
                                _stub_adapters_module(lambda adapter: config_cls),
                            ):
                                GPTQStage().run(ctx, {"name": "gptq", **payload})
                smse_mock.assert_called_once()
                self.assertEqual(len(constructed_with), 1)
                self.assertIs(constructed_with[0], resolved)
                # The config handed to prepare() carries the resolved tensors
                # (identity with the resolver's return): never None (implicit
                # compute) and never the raw {mode, path} mapping (load).
                self.assertIs(captured["config"].sensitivity, resolved)
                self.assertIsNot(captured["config"].sensitivity, raw_section)
                assert adapter.forwarded is not None

    def test_universal_variant_rejects_compression_loudly(self):
        # The universal quantizer drops sample_weights; the stage must fail
        # before the replays instead of silently ignoring the knob.
        torch.manual_seed(123)
        adapter = _ReplayAdapter()
        ctx = RecipeContext(
            cfg={},
            adapter=adapter,
            model=_TwoLinearModel().eval(),
            calibration_inputs=_clustered_inputs([4, 4]),
        )
        with self.assertRaises(ValueError) as cm:
            with (
                contextlib.redirect_stdout(io.StringIO()),
                _stub_adapters_module(),
            ):
                GPTQStage().run(
                    ctx,
                    {
                        "name": "gptq",
                        "variant": "universal",
                        "show_progress": False,
                        "compression": {"n_clusters": 2, "seed": 0},
                    },
                )
        self.assertIn("sample_weights", str(cm.exception))
        self.assertIsNone(adapter.forwarded)

    def test_invalid_compression_section_fails_before_replay(self):
        torch.manual_seed(123)
        adapter = _ReplayAdapter()
        ctx = RecipeContext(
            cfg={},
            adapter=adapter,
            model=_TwoLinearModel().eval(),
            calibration_inputs=_clustered_inputs([4, 4]),
        )
        with self.assertRaises(ValueError):
            with (
                contextlib.redirect_stdout(io.StringIO()),
                _stub_adapters_module(),
            ):
                GPTQStage().run(ctx, {"name": "gptq", "compression": {"seed": 0}})
        self.assertIsNone(adapter.forwarded)


if __name__ == "__main__":
    unittest.main()
