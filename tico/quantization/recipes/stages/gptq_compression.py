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

"""GPTQ-stage wiring for calibration-set compression (T11b).

Orchestrates the T11a compression kernel
(``tico.quantization.algorithm.compression``) for the GPTQ recipe stage:
parse the opt-in ``compression`` section of the ``gptq`` stage config, collect
activation features over the full calibration set, select weighted K-Means
representatives, and build the compressed replay set plus the
``GPTQConfig.sample_weights`` payload.

This module contains orchestration only; all selection math lives in the
compression package, whose public API is the only code called here.

Audit decisions (T11b, recorded here and in the owning docs):

- Replay mapping: one forward per representative ("batch-1 replay"). The
  compressed replay list holds exactly one entry per representative in
  ascending calibration order, and ``sample_weights`` is a list of ``k``
  per-batch scalars (the raw cluster sizes). ``GPTQ.add_batch`` scales the
  whole batch input by ``sqrt(w)`` before the outer product, so a replay
  batch mixing representatives would misattribute their cluster masses;
  per-representative forwards are exactly faithful. The contract is enforced
  by the stage, not assumed: the adapter must declare the
  ``preserves_calibration_replay`` capability (one forward per entry, in
  order; the class that defines the effective ``forward_calibration`` —
  found via the MRO, covering direct and intermediate overrides alike —
  must declare it in its own class body, since the count verification cannot
  observe reordering) and the stage verifies after the replay that the captured batch
  count equals the number of representatives (checked again by
  ``GPTQQuantizer._resolve_sample_weights`` for the
  fewer-weights-than-captured-batches direction).
- Scale: the weights are the raw cluster sizes (``weights.sum() == N``),
  never normalized, so the weighted Hessian keeps the full-set scale that
  GPTQ damping (``percdamp * mean(diag(H))``) expects.
- Explicit ``sample_weights``: rejected when the ``compression`` section is
  present. The compressed replay overwrites ``sample_weights`` with the
  selected representatives' cluster sizes, while the ``n_clusters >= N``
  no-op path would keep the explicit weights — the effective calibration
  objective would silently depend on ``k`` vs ``N``. Supporting weighted
  input datasets needs a defined interplay with clustering (how per-sample
  weights steer selection and aggregate into per-cluster mass) and is left
  out of scope.
- Scope: compression replaces only the GPTQ stage's replay set. The recipe
  context's ``calibration_inputs`` are never mutated: PTQ dataset-wide
  activation observers and SMSE sensitivity collection keep the full
  calibration dataset. Activation quantization parameters may still differ
  indirectly because compression can change the resulting GPTQ weights.
- Preflight: the model-structure-only validation (empty inputs, explicit
  ``layers`` resolution via the collector's :func:`resolve_layers`, and the
  ``k >= 2`` silhouette requirement over the distinct resolved candidates)
  runs in the GPTQ stage before the SMSE sensitivity resolution and before
  feature collection, so a doomed config pays neither the forward/backward
  sensitivity passes (and writes no sensitivity cache) nor the N collection
  forwards. An unknown explicit layer name fails in the preflight even on
  the ``k >= N`` no-op path: a typo in ``layers`` must never be silently
  ignored.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from tico.quantization.algorithm.compression import (
    collect_activation_features,
    concatenate_layer_features,
    resolve_layers,
    select_best_layer,
    select_representatives,
    SelectionResult,
)

_COMPRESSION_KEYS = (
    "n_clusters",
    "seed",
    "layers",
    "features",
    "mode",
    "pooling",
    "projection",
    "n_components",
    "scan_samples",
)
_FEATURES_MODES = ("best", "concat")
_REPRESENTATIVE_MODES = ("centroid", "medoid")
_POOLING_MODES = ("mean", "rms")
_PROJECTION_MODES = ("none", "pca")


@dataclasses.dataclass(frozen=True)
class CompressionSpec:
    """Parsed and validated ``gptq.compression`` stage-config section.

    Attributes:
        n_clusters: Number of K-Means representatives (``k``).
        seed: Seed of the deterministic selection generator; required so no
            hidden default silently changes the selected set.
        layers: Fully-qualified names of the layers to capture; ``None``
            captures every ``torch.nn.Linear`` submodule.
        features: How the captured per-layer feature matrices are reduced to
            one clustering matrix: ``"best"`` picks the layer with the
            highest mean silhouette score, ``"concat"`` concatenates all
            layers.
        mode: Per-cluster representative rule (``"centroid"``/``"medoid"``).
        pooling: Per-sample pooling of captured activations
            (``"mean"``/``"rms"``).
        projection: Optional feature pre-projection
            (``"none"``/``"pca"``).
        n_components: Components kept by ``projection="pca"``.
        scan_samples: Optional cap on the ``features="best"`` silhouette
            scan: when the set has more rows than this, the layer choice is
            made on a deterministic evenly spaced row subsample and the
            winner's selection is recomputed on the full matrix. The
            silhouette scan materializes an ``N x N`` pairwise-distance
            matrix (~0.8 GB at N=10 000 in float64), so this bounds the
            scan memory on large calibration sets. No scan runs at all when
            a single candidate layer is captured (the silhouette cannot
            affect the layer choice). Ignored when the set is
            smaller than the cap; rejected for ``features="concat"``.
    """

    n_clusters: int
    seed: int
    layers: tuple[str, ...] | None = None
    features: str = "best"
    mode: str = "centroid"
    pooling: str = "mean"
    projection: str = "none"
    n_components: int = 64
    scan_samples: int | None = None


@dataclasses.dataclass(frozen=True)
class CompressedReplay:
    """Compressed GPTQ replay set and its per-batch cluster-size weights.

    Attributes:
        inputs: One calibration entry per representative, in ascending
            calibration order; replaces the GPTQ stage's replay set.
        sample_weights: Raw cluster sizes, one scalar per replay entry;
            consumable by ``GPTQConfig.sample_weights``.
        result: The selection kernel output the replay was built from.
        chosen_layer: Layer key the features came from (``None`` for the
            concat mode).
    """

    inputs: list[Any]
    sample_weights: list[float]
    result: SelectionResult
    chosen_layer: str | None


def _int_field(raw: Mapping[str, Any], key: str, *, positive: bool) -> int:
    value = raw[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"gptq.compression.{key} must be an integer: got {value!r}")
    if positive and value <= 0:
        raise ValueError(f"gptq.compression.{key} must be positive: got {value}")
    return value


def _mode_field(raw: Mapping[str, Any], key: str, *, allowed: tuple[str, ...]) -> str:
    value = raw[key]
    if not isinstance(value, str) or value not in allowed:
        supported = ", ".join(allowed)
        raise ValueError(
            f"gptq.compression.{key} must be one of: {supported}. got {value!r}"
        )
    return value


def parse_compression_config(raw: Any) -> CompressionSpec:
    """Parse and validate the ``gptq.compression`` stage-config section.

    Raises:
        TypeError: If the section is not a mapping or an integer field is
            not an integer.
        ValueError: On unknown keys, missing required fields, or invalid
            values.
    """
    if not isinstance(raw, Mapping):
        raise TypeError(
            f"gptq.compression must be a mapping with keys "
            f"{', '.join(_COMPRESSION_KEYS)}. got {type(raw)}"
        )
    unknown = sorted(set(raw) - set(_COMPRESSION_KEYS))
    if unknown:
        raise ValueError(
            f"Unknown gptq.compression keys: {unknown}. "
            f"Supported keys: {', '.join(_COMPRESSION_KEYS)}."
        )
    if "n_clusters" not in raw:
        raise ValueError(
            "gptq.compression.n_clusters is required: the number of "
            "K-Means representatives to compress the calibration set to."
        )
    if "seed" not in raw:
        raise ValueError(
            "gptq.compression.seed is required: the selection output "
            "depends on it and no hidden default is applied."
        )
    n_clusters = _int_field(raw, "n_clusters", positive=True)
    seed = _int_field(raw, "seed", positive=False)

    raw_layers = raw.get("layers")
    layers: tuple[str, ...] | None = None
    if raw_layers is not None:
        if isinstance(raw_layers, str) or not isinstance(raw_layers, Sequence):
            raise TypeError(
                "gptq.compression.layers must be a list of layer names. "
                f"got {raw_layers!r}"
            )
        if not raw_layers:
            raise ValueError(
                "gptq.compression.layers must not be empty; omit it to "
                "capture every torch.nn.Linear submodule."
            )
        for name in raw_layers:
            if not isinstance(name, str) or not name.strip():
                raise ValueError(
                    "gptq.compression.layers entries must be non-empty "
                    f"strings. got {name!r}"
                )
        layers = tuple(raw_layers)

    features = (
        _mode_field(raw, "features", allowed=_FEATURES_MODES)
        if "features" in raw
        else "best"
    )

    scan_samples: int | None = None
    if "scan_samples" in raw:
        scan_samples = _int_field(raw, "scan_samples", positive=True)
        if features != "best":
            raise ValueError(
                "gptq.compression.scan_samples applies to features: best "
                f"only (the silhouette scan); features: {features} has no "
                "O(N^2) scan."
            )
        if scan_samples <= n_clusters:
            raise ValueError(
                f"gptq.compression.scan_samples ({scan_samples}) must "
                "exceed gptq.compression.n_clusters "
                f"({n_clusters}): the scan clusters and scores the "
                "subsampled set, which needs more rows than clusters."
            )

    return CompressionSpec(
        n_clusters=n_clusters,
        seed=seed,
        layers=layers,
        features=features,
        mode=(
            _mode_field(raw, "mode", allowed=_REPRESENTATIVE_MODES)
            if "mode" in raw
            else "centroid"
        ),
        pooling=(
            _mode_field(raw, "pooling", allowed=_POOLING_MODES)
            if "pooling" in raw
            else "mean"
        ),
        projection=(
            _mode_field(raw, "projection", allowed=_PROJECTION_MODES)
            if "projection" in raw
            else "none"
        ),
        n_components=(
            _int_field(raw, "n_components", positive=True)
            if "n_components" in raw
            else 64
        ),
        scan_samples=scan_samples,
    )


def _entry_row_count(entry: Any) -> int:
    """Number of calibration samples carried by one replay entry.

    Mirrors the collector's batch-size inference: dimension 0 of a tensor
    sample (a 1-D tensor counts as one sample) or the leading dimension of
    the first tensor of a sequence sample. Mapping-style entries cannot be
    inferred and count as one sample; a mismatch against the collected
    feature rows is rejected by :func:`resolve_compressed_replay`.
    """
    if isinstance(entry, torch.Tensor):
        return int(entry.shape[0]) if entry.dim() > 1 else 1
    if isinstance(entry, Sequence) and not isinstance(entry, (str, bytes)):
        for item in entry:
            if isinstance(item, torch.Tensor):
                return int(item.shape[0]) if item.dim() > 1 else 1
    return 1


def _entry_row_count_is_reliable(entry: Any) -> bool:
    """Whether :func:`_entry_row_count` can be trusted for this entry.

    The collector infers feature rows from the captured activations, not
    from the entry structure. Tensor samples with ``dim >= 2`` and
    sequences whose first tensor has ``dim >= 2`` carry the batch on
    dimension 0, so the inferred count is reliable. Mapping-style entries,
    1-D entries (a ``(T,)`` token-id entry pools to ``T`` feature rows)
    and custom objects cannot be counted reliably: their inferred count
    of 1 is provisional and must be confirmed by the feature-row
    alignment check before any decision is based on it.
    """
    if isinstance(entry, torch.Tensor):
        return entry.dim() > 1
    if isinstance(entry, Sequence) and not isinstance(entry, (str, bytes)):
        for item in entry:
            if isinstance(item, torch.Tensor):
                return item.dim() > 1
    return False


def _split_entry_per_row(entry: Any, batch: int, *, index: int) -> list[Any]:
    """Split one batched calibration entry into ``batch`` per-row entries.

    Only called with ``batch > 1``. Every tensor of the entry must carry the
    entry's batch on dimension 0 (sliced as ``[j : j + 1]`` so a per-row
    entry keeps the same rank as a batch-1 entry); anything else cannot be
    split unambiguously and fails loudly. Sequence entries become per-row
    lists (tuples are re-wrapped as tuples).
    """
    if isinstance(entry, torch.Tensor):
        if entry.shape[0] != batch:
            raise ValueError(
                f"Calibration entry {index} has batch size {batch} but its "
                f"tensor's first dimension is {entry.shape[0]}; the entry "
                "cannot be split into per-row samples."
            )
        return [entry[j : j + 1] for j in range(batch)]

    def split_tensor(value: Any, j: int) -> Any:
        if not (isinstance(value, torch.Tensor) and value.shape[0] == batch):
            raise ValueError(
                f"Calibration entry {index} has batch size {batch} but "
                f"carries {value!r}, whose first dimension does not match; "
                "the entry cannot be split into per-row samples. Provide "
                "one sample per calibration entry to use compression."
            )
        return value[j : j + 1]

    if isinstance(entry, Sequence) and not isinstance(entry, (str, bytes)):
        rows = [[split_tensor(value, j) for value in entry] for j in range(batch)]
        if isinstance(entry, tuple):
            return [tuple(row) for row in rows]
        return rows
    raise ValueError(
        f"Calibration entry {index} has inferred batch size {batch} but its "
        "structure does not carry per-row tensors; the entry cannot be "
        "split into per-row samples. Provide one sample per calibration "
        "entry to use compression."
    )


def _reject_k_one_best(spec: CompressionSpec, candidates: int) -> None:
    """Reject ``n_clusters: 1`` for ``features: best`` with several layers.

    ``features: best`` requires ``k >= 2`` for the silhouette criterion.
    ``k = 1`` stays valid for ``features: concat`` (no silhouette) and for
    ``features: best`` when a single candidate layer is captured (the
    silhouette cannot affect that layer choice, so the representatives are
    selected directly).
    """
    if spec.features != "best" or spec.n_clusters >= 2:
        return
    if candidates == 1:
        return
    raise ValueError(
        "gptq.compression.n_clusters must be at least 2 with "
        f"features: best (the silhouette criterion); got {spec.n_clusters}. "
        "Use features: concat for a single representative, or capture a "
        "single candidate layer to bypass the best-layer scan with "
        "n_clusters: 1."
    )


def preflight_compression(
    model: torch.nn.Module,
    calibration_inputs: Sequence[Any],
    spec: CompressionSpec,
) -> None:
    """Reject doomed compression configs before any expensive work.

    Model-structure-only validation that needs no model forward: non-empty
    calibration inputs, resolution of the candidate layers against the model
    (via the collector's own :func:`resolve_layers`, so preflight accepts
    exactly the names the collector would capture), and — for reliably
    countable inputs where compression will actually run (``k < N``) — the
    ``k >= 2`` silhouette requirement of ``features: best`` over the distinct
    resolved candidate layers. The GPTQ stage calls this before the SMSE
    sensitivity resolution so a doomed config cannot pay the forward/backward
    sensitivity passes or write a sensitivity cache file, and before the
    feature-collection replay so it cannot pay the N collection forwards.
    An explicit ``layers`` name that does not match any model submodule is a
    config error and fails here even on the ``k >= N`` no-op path — a typo
    must not be silently ignored just because compression would skip the
    layer. Implicit discovery (``layers`` omitted) is skipped when
    compression will not run (reliable counts and ``k >= N``): a model
    without any ``nn.Linear`` submodule still takes the documented no-op
    path instead of failing in the preflight. Unreliable counts (mapping-style
    entries, 1-D entries) skip discovery too — their no-op decision is
    deferred into :func:`resolve_compressed_replay`, which needs the
    collected feature rows.
    """
    if not calibration_inputs:
        raise ValueError(
            "Calibration-set compression requires calibration inputs; got none."
        )
    rows = [_entry_row_count(entry) for entry in calibration_inputs]
    n_samples = sum(rows)
    counts_reliable = all(
        _entry_row_count_is_reliable(entry) for entry in calibration_inputs
    )
    will_run = counts_reliable and spec.n_clusters < n_samples
    if not will_run and spec.layers is None:
        # Unreliable counts defer the rejection into the replay resolution
        # (after feature collection); k >= N is a valid no-op. Neither pays
        # implicit candidate discovery, so the no-op path keeps working for
        # models without any nn.Linear submodule.
        return
    # Resolve the candidates exactly like the feature collector does (its
    # public resolver): without this, an unknown explicit layer name sailed
    # through the preflight, paid the SMSE sensitivity forward/backward
    # passes (and any cache write) and the feature-collection setup, and only
    # then died with the collector's KeyError. Explicit names are validated
    # even on the no-op path; the distinct resolved count (duplicates
    # deduplicate, matching the collector's per-name hooks) also feeds the
    # silhouette k >= 2 requirement below.
    try:
        resolved = resolve_layers(
            model,
            list(spec.layers) if spec.layers is not None else None,
            (torch.nn.Linear,),
        )
    except KeyError as exc:
        raise ValueError(
            f"gptq.compression.layers: {exc.args[0]}. Layer names must be "
            "fully-qualified submodule names of the model."
        ) from exc
    if not will_run:
        # Explicit names validated above; nothing else to check on the
        # no-op path (unreliable counts are deferred to the replay).
        return
    _reject_k_one_best(spec, len(resolved))


def resolve_compressed_replay(
    model: torch.nn.Module,
    calibration_inputs: Sequence[Any],
    spec: CompressionSpec,
) -> CompressedReplay | None:
    """Build the compressed GPTQ replay set for the parsed spec.

    Runs the feature collector over the full calibration set once, selects
    ``k`` weighted representatives with the compression kernel, and returns
    the per-representative replay entries in ascending calibration order
    together with their raw cluster-size weights.

    Returns:
        ``None`` when ``n_clusters >= N`` (nothing to compress); the caller
        keeps the full replay set without sample weights. A warning is
        printed so the no-op is not silent. For entry shapes whose sample
        count cannot be inferred reliably (mapping-style entries, 1-D
        entries), the no-op decision is deferred until after feature
        collection, when the actual row count is known.

    Raises:
        ValueError: If there are no calibration inputs, an explicit
            ``layers`` name does not resolve in the model, the collected
            feature rows cannot be aligned with the calibration entries
            (batched mapping-style entries are unsupported), or no captured
            layer ever executed.
    """
    preflight_compression(model, calibration_inputs, spec)
    rows = [_entry_row_count(entry) for entry in calibration_inputs]
    n_samples = sum(rows)
    # Mapping-style entries, 1-D entries and custom objects cannot have
    # their sample count inferred reliably; a batched one would undercount
    # n_samples and silently take the no-op path below before the
    # alignment check can reject the unsupported shape. Defer the no-op
    # decision for such sets: pay the feature-collection replay, then let
    # the alignment check reject (or confirm) the inferred counts.
    counts_reliable = all(
        _entry_row_count_is_reliable(entry) for entry in calibration_inputs
    )
    if spec.n_clusters >= n_samples and counts_reliable:
        print(
            f"[GPTQ] WARNING: compression.n_clusters ({spec.n_clusters}) >= "
            f"the number of calibration samples ({n_samples}); nothing to "
            "compress. Running the full calibration set without sample weights."
        )
        return None

    print(
        f"[GPTQ] Collecting activation features for calibration-set "
        f"compression (k={spec.n_clusters}, n={n_samples}) …"
    )
    features = collect_activation_features(
        model,
        calibration_inputs,
        layer_names=list(spec.layers) if spec.layers is not None else None,
        pooling=spec.pooling,  # type: ignore[arg-type]
    )
    if not features:
        raise ValueError(
            "Calibration-set compression captured no activation features; "
            f"no captured layer executed (layers={spec.layers!r})."
        )
    n_rows = next(iter(features.values())).shape[0]
    if n_rows != n_samples:
        raise ValueError(
            "Cannot align feature rows with calibration entries: features "
            f"have {n_rows} rows but the entries carry {n_samples} samples. "
            "Unsupported entry shapes: batched mapping-style entries, and "
            "unbatched 1-D entries (a (T,) token-id entry produces T pooled "
            "feature rows); provide one (1, T) tensor sample per entry to "
            "use compression."
        )
    # Deferred no-op decision (see above): the inferred counts were
    # confirmed by the alignment check (n_rows == n_samples), so the set
    # may still be smaller than n_clusters.
    if not counts_reliable and spec.n_clusters >= n_rows:
        print(
            f"[GPTQ] WARNING: compression.n_clusters ({spec.n_clusters}) >= "
            f"the number of calibration samples ({n_rows}); nothing to "
            "compress. Running the full calibration set without sample weights."
        )
        return None
    # Deferred-count backstop: the unreliable counts were confirmed, so
    # compression will run with the actual captured-layer count.
    _reject_k_one_best(spec, len(features))

    if spec.features == "concat":
        matrix = concatenate_layer_features(features)
        result = select_representatives(
            matrix,
            spec.n_clusters,
            seed=spec.seed,
            projection=spec.projection,  # type: ignore[arg-type]
            n_components=spec.n_components,
            representative=spec.mode,  # type: ignore[arg-type]
        )
        chosen_layer: str | None = None
    else:
        if len(features) == 1:
            # Single candidate layer: the silhouette cannot affect the
            # layer choice, so skip the O(N^2) silhouette computation
            # entirely — select_best_layer would run the very same
            # clustering and then score it for nothing (and with
            # scan_samples, cluster the full set a second time). It also
            # unlocks k=1, which the silhouette criterion rejects. Stamp
            # the layer key for provenance, matching select_best_layer's
            # SelectionResult.
            chosen_layer = next(iter(features))
            result = dataclasses.replace(
                select_representatives(
                    features[chosen_layer],
                    spec.n_clusters,
                    seed=spec.seed,
                    projection=spec.projection,  # type: ignore[arg-type]
                    n_components=spec.n_components,
                    representative=spec.mode,  # type: ignore[arg-type]
                ),
                chosen_layer=chosen_layer,
            )
        elif spec.scan_samples is not None and n_rows > spec.scan_samples:
            # Cap the O(N^2) silhouette scan on a deterministic evenly
            # spaced row subsample; only the layer choice is made on the
            # scan set — the winner's selection is recomputed on the full
            # matrix below, so cluster sizes keep the full-set scale.
            scan_indices = (
                torch.linspace(0, n_rows - 1, spec.scan_samples).round().long().unique()
            )
            scan_features = {
                name: matrix[scan_indices] for name, matrix in features.items()
            }
            scan = select_best_layer(
                scan_features,
                spec.n_clusters,
                seed=spec.seed,
                projection=spec.projection,  # type: ignore[arg-type]
                n_components=spec.n_components,
                representative=spec.mode,  # type: ignore[arg-type]
            )
            chosen_layer = scan.chosen_layer
            print(
                f"[GPTQ] Compression: best-layer scan subsampled to "
                f"{len(scan_indices)} of {n_rows} rows; layer "
                f"{chosen_layer!r} won the scan and is re-selected on the "
                "full set."
            )
            result = dataclasses.replace(
                select_representatives(
                    features[chosen_layer],
                    spec.n_clusters,
                    seed=spec.seed,
                    projection=spec.projection,  # type: ignore[arg-type]
                    n_components=spec.n_components,
                    representative=spec.mode,  # type: ignore[arg-type]
                ),
                chosen_layer=chosen_layer,
            )
        else:
            best = select_best_layer(
                features,
                spec.n_clusters,
                seed=spec.seed,
                projection=spec.projection,  # type: ignore[arg-type]
                n_components=spec.n_components,
                representative=spec.mode,  # type: ignore[arg-type]
            )
            result = best.selections[best.chosen_layer]
            chosen_layer = best.chosen_layer

    # Ascending dataset order; the per-representative weights are permuted
    # in lockstep so each representative keeps its own cluster size.
    order = torch.argsort(result.selected_indices).tolist()
    indices = result.selected_indices[order].tolist()
    weights = [float(w) for w in result.weights[order].tolist()]

    samples: list[Any] = []
    for entry_idx, (entry, count) in enumerate(zip(calibration_inputs, rows)):
        if count == 1:
            samples.append(entry)
        else:
            samples.extend(_split_entry_per_row(entry, count, index=entry_idx))
    inputs = [samples[index] for index in indices]

    source = (
        "concatenated features"
        if chosen_layer is None
        else (f"layer {chosen_layer!r}" if chosen_layer else "the captured root layer")
    )
    print(
        f"[GPTQ] Compression: selected {spec.n_clusters} representatives of "
        f"{n_rows} samples from {source}; total sample weight "
        f"{sum(weights):.0f}."
    )
    return CompressedReplay(
        inputs=inputs,
        sample_weights=weights,
        result=result,
        chosen_layer=chosen_layer,
    )
