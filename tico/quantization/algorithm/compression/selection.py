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

"""Deterministic K-Means calibration-set selection kernel.

This module is a pure, model-free algorithm-layer utility (no ``torch.export``,
no WrapQ, no model-family imports). It replaces an ``N``-sample calibration set
with ``k`` representative samples, each weighted by its cluster size, so that a
weighted Hessian computed over the compressed set approximates the weighted
Hessian of the full set. The weights produced here are consumable by the
opt-in ``GPTQConfig.sample_weights`` knob (per-batch scalars), but this module
does not depend on, or modify, any GPTQ code.

The K-Means implementation (k-means++ seeding followed by Lloyd iterations) is
written with plain torch ops so that no sklearn/scipy dependency is added.
Everything is driven by an explicit ``torch.Generator`` seed: identical input
and seed always yield identical output **on the same device and build**
(``index_add_`` accumulation is not bit-deterministic across CUDA runs).
There is no hidden RNG use, no wall-clock dependence and no hash dependence.
"""

from __future__ import annotations

import dataclasses
from typing import Literal

import torch

ProjectionMode = Literal["none", "pca"]
"""Feature pre-projection applied before clustering.

- ``"none"``: cluster the raw feature matrix (a true no-op path).
- ``"pca"``: mean-center and project onto the leading principal components
  (via ``torch.linalg.svd``), keeping ``n_components`` dimensions.
"""

RepresentativeMode = Literal["medoid", "centroid"]
"""How to pick one representative sample per cluster.

- ``"centroid"`` (default): the cluster member nearest to the cluster
  centroid. Matches the TICO reference draft (#782), runs in O(m) per
  cluster of size m, and is the natural choice for a k-means partition: the
  representative minimizes the distance to the mean the cluster was built
  around.
- ``"medoid"``: the cluster member with the smallest total intra-cluster
  distance. Optimizes a different objective and can pick a different member
  (e.g. cluster ``[0, 1, 2, 3, 14]``: medoid ``2``, nearest-to-centroid
  ``3``); requires O(m^2) pairwise distances per cluster. Kept as an option
  for the T11b representative-rule ablation.

Both are computed in the clustering space, i.e. after the optional
``projection`` has been applied.
"""

_FLOAT_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)


@dataclasses.dataclass(frozen=True)
class SelectionResult:
    """Output of the calibration-set selection kernel.

    All tensors live on the CPU; ``selected_indices`` index into the rows of
    the original (unprojected) input matrix.

    Attributes:
        selected_indices: 1-D ``int64`` tensor of shape ``(k,)`` with the index
            of the chosen representative of each cluster, ordered by cluster
            id (cluster ``0`` first).
        assignments: 1-D ``int64`` tensor of shape ``(N,)`` mapping every input
            sample to its cluster id.
        weights: 1-D ``float`` tensor of shape ``(k,)`` holding the cluster
            sizes (``weights[i] == cluster_sizes[i]`` and
            ``weights.sum() == N``), aligned with ``selected_indices``. Feed
            these to ``GPTQConfig.sample_weights`` so that each representative
            contributes once per member of its cluster. Batching caveat:
            ``GPTQConfig.sample_weights`` entries are indexed per replay
            *batch*, not per sample — a bare 1-D tensor is flattened and
            ``weights[b]`` is applied to replay batch ``b``. With batch-1
            replay, pass ``result.weights`` directly. With ``B``
            representatives grouped into one replay forward, preserve the
            representative order when grouping:
            ``sample_weights = list(result.weights.split(B))`` (or
            ``[result.weights]`` when all representatives are replayed in a
            single forward, which applies them per row). Passing the flat
            tensor with ``B > 1`` silently applies ``weights[0]`` to every
            sample of the first batch and drops the rest.
        cluster_sizes: 1-D ``int64`` tensor of shape ``(k,)`` with the number
            of samples per cluster.
        inertia: Final within-cluster sum of squared distances, computed in the
            clustering space (after the optional projection).
        chosen_layer: Layer key that produced the feature matrix when the
            multi-layer best-layer helper was used, ``None`` otherwise.
    """

    selected_indices: torch.Tensor
    assignments: torch.Tensor
    weights: torch.Tensor
    cluster_sizes: torch.Tensor
    inertia: float
    chosen_layer: str | None = None


def _validate_feature_matrix(X: torch.Tensor) -> None:
    if not isinstance(X, torch.Tensor):
        raise TypeError(f"X must be a torch.Tensor, got {type(X)}")
    if X.dim() != 2:
        raise ValueError(f"X must be a 2-D (N, D) tensor, got {X.dim()} dims")
    if X.numel() > 0 and X.dtype not in _FLOAT_DTYPES:
        raise ValueError(f"X must have a floating-point dtype, got {X.dtype}")
    if X.shape[0] == 0:
        raise ValueError("X must contain at least one sample")


def _validate_finite(X: torch.Tensor) -> None:
    if not bool(torch.isfinite(X).all()):
        raise ValueError("X contains NaN or infinity; features must be finite")


def _validate_selection_inputs(
    X: torch.Tensor, k: int, *, n_init: int, max_iter: int
) -> None:
    """Shared input/parameter validation for the public selection APIs.

    Kept in one place so that ``select_best_layer`` -- which projects once per
    layer and calls ``_cluster_and_select`` directly -- enforces exactly the
    same checks, messages and ordering as ``select_representatives``.
    """
    _validate_feature_matrix(X)
    if k <= 0:
        raise ValueError(f"k must be a positive integer, got {k}")
    _validate_finite(X)
    if n_init < 1:
        raise ValueError(f"n_init must be >= 1, got {n_init}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")


def _project(
    X: torch.Tensor, projection: ProjectionMode, n_components: int
) -> torch.Tensor:
    """Apply the requested dimensionality reduction to a float64 ``X``."""
    if projection == "none":
        return X
    if projection != "pca":
        raise ValueError(
            f"Unknown projection mode: {projection!r}. Expected 'none' or 'pca'"
        )

    n, d = X.shape
    if min(n, d) < 2:
        # Not enough rows/columns for two components; keep the raw features.
        return X
    n_comp = max(2, min(n_components, n, d))
    centered = X - X.mean(dim=0, keepdim=True)
    # torch.linalg.svd with full_matrices=False returns Vh of shape (r, d).
    _, _, vh = torch.linalg.svd(centered, full_matrices=False)
    return centered @ vh.T[:, :n_comp]


def _squared_distances(X: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    """Pairwise squared Euclidean distances, shape (N, k).

    Computed with the direct form ``sum_d (x_d - c_d)^2`` rather than the
    expanded ``x^2 + c^2 - 2xc``: the expansion subtracts two large
    nearly-equal quantities and loses precision (catastrophic cancellation)
    when features share a large common offset, which can change the
    clustering under a common translation of the input. The direct form is
    translation-invariant up to rounding. The per-center loop keeps the
    intermediate at O(N * D) memory; ``k`` is small at calibration-set
    scale (same direct form already used by the centroid rule in
    ``_select_in_cluster``).
    """
    return torch.stack(
        [((X - centers[c : c + 1]) ** 2).sum(dim=1) for c in range(centers.shape[0])],
        dim=1,
    )


def _kmeans_pp_init(
    X: torch.Tensor, k: int, generator: torch.Generator
) -> torch.Tensor:
    """k-means++ seeding driven by an explicit (CPU) generator."""
    n = X.shape[0]
    centers = torch.empty((k, X.shape[1]), dtype=X.dtype, device=X.device)

    first = int(torch.randint(n, (1,), generator=generator).item())
    centers[0] = X[first]

    closest = _squared_distances(X, centers[0:1]).squeeze(1)
    for c in range(1, k):
        total = closest.sum()
        if bool(total <= 0.0):
            # All remaining points coincide with the chosen centers (e.g.
            # identical rows). Pick a deterministic arbitrary index.
            nxt = int(torch.randint(n, (1,), generator=generator).item())
        else:
            probs = (closest / total).cpu()
            nxt = int(torch.multinomial(probs, 1, generator=generator).item())
        centers[c] = X[nxt]
        d2_new = _squared_distances(X, X[nxt : nxt + 1]).squeeze(1)
        closest = torch.minimum(closest, d2_new)
    return centers


def _assign(
    X: torch.Tensor, centers: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assign every sample to its nearest center.

    ``argmin`` returns the first maximal index, so ties break towards the
    lowest cluster id deterministically.
    """
    d2 = _squared_distances(X, centers)
    labels = d2.argmin(dim=1)
    return labels, d2


def _rescue_empty_clusters(
    X: torch.Tensor, labels: torch.Tensor, k: int
) -> torch.Tensor:
    """Re-point empty clusters so that every cluster owns at least one sample.

    For each empty cluster, the sample farthest from its assigned center (ties
    break towards the lowest index) is stolen from a donor cluster with more
    than one member. Mutates and returns ``labels``.
    """
    n = labels.numel()
    counts = torch.bincount(labels, minlength=k)
    if bool((counts > 0).all()):
        return labels

    d2 = _squared_distances_to_own(X, labels, k)
    for c in range(k):
        if counts[c] > 0:
            continue
        # Only steal from clusters with more than one member.
        eligible = (counts[labels] > 1).nonzero(as_tuple=True)[0]
        if eligible.numel() == 0:
            # k <= N guarantees this cannot happen; keep a deterministic
            # fallback nevertheless.
            eligible = torch.arange(n, device=labels.device)
        donor = int(eligible[int(d2[eligible].argmax().item())].item())
        labels[donor] = c
        counts = torch.bincount(labels, minlength=k)
        d2 = _squared_distances_to_own(X, labels, k)
    return labels


def _squared_distances_to_own(
    X: torch.Tensor, labels: torch.Tensor, k: int
) -> torch.Tensor:
    """Per-sample squared distance to its own cluster mean, shape (N,)."""
    counts = torch.bincount(labels, minlength=k).clamp_min(1)
    sums = torch.zeros((k, X.shape[1]), dtype=X.dtype, device=X.device)
    sums.index_add_(0, labels, X)
    means = sums / counts.unsqueeze(1).to(X.dtype)
    diff = X - means[labels]
    return (diff * diff).sum(dim=1)


def _lloyd(
    X: torch.Tensor,
    centers: torch.Tensor,
    max_iter: int,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Run Lloyd iterations; returns (labels, centers, inertia)."""
    k = centers.shape[0]
    labels, _ = _assign(X, centers)
    prev_labels: torch.Tensor | None = None
    for _ in range(max_iter):
        labels = _rescue_empty_clusters(X, labels, k)
        counts = torch.bincount(labels, minlength=k).clamp_min(1)
        sums = torch.zeros_like(centers)
        sums.index_add_(0, labels, X)
        centers = sums / counts.unsqueeze(1).to(X.dtype)

        labels, _ = _assign(X, centers)
        if prev_labels is not None and bool(torch.equal(labels, prev_labels)):
            # Assignment-stopping rule: converged.
            break
        # Clone: ``_rescue_empty_clusters`` mutates ``labels`` in place at the
        # top of the next iteration, so an aliased ``prev_labels`` would be
        # modified before the next convergence check and defeat early
        # termination whenever empty clusters recur.
        prev_labels = labels.clone()

    labels = _rescue_empty_clusters(X, labels, k)
    inertia = float(_squared_distances_to_own(X, labels, k).sum().item())
    return labels, centers, inertia


def _cluster(
    X: torch.Tensor,
    k: int,
    *,
    seed: int,
    max_iter: int,
    n_init: int,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Best-of-``n_init`` k-means runs. Returns (labels, centers, inertia)."""
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    # Separate trackers instead of one optional tuple: pylint's
    # unsubscriptable-object rejects subscripting the union-typed variable,
    # and the split makes the best-run state explicit.
    best_labels: torch.Tensor | None = None
    best_centers: torch.Tensor | None = None
    best_inertia = float("inf")
    for _ in range(n_init):
        centers = _kmeans_pp_init(X, k, generator)
        labels, centers, inertia = _lloyd(X, centers, max_iter)
        # Strict '<' keeps the first restart on ties: deterministic.
        if inertia < best_inertia:
            best_labels, best_centers, best_inertia = labels, centers, inertia
    assert best_labels is not None
    assert best_centers is not None
    return best_labels, best_centers, best_inertia


def _select_in_cluster(
    X: torch.Tensor,
    members: torch.Tensor,
    centers: torch.Tensor,
    cluster_id: int,
    representative: RepresentativeMode,
) -> int:
    """Pick the representative row (global index) of one cluster.

    Ties break towards the lowest global index (``argmin`` semantics). The
    medoid rule is O(m^2) in the cluster size ``m`` (pairwise distances);
    acceptable at calibration-set scale, documented for larger sets.
    """
    cluster_x = X[members]
    if representative == "medoid":
        if members.numel() == 1:
            return int(members[0].item())
        # Direct distance computation: with the default compute mode,
        # ``torch.cdist`` switches to a matrix-multiplication distance
        # expansion once either point set has more than 25 rows, and that
        # expansion has the same catastrophic-cancellation behavior as the
        # expanded squared-distance form (a medoid scan over a cluster with a
        # large common offset picked a lone outlier or an arbitrary edge
        # member because noise-level distance totals rounded lowest).
        pdist = torch.cdist(
            cluster_x, cluster_x, compute_mode="donot_use_mm_for_euclid_dist"
        )
        total = pdist.sum(dim=1)
        return int(members[int(total.argmin().item())].item())
    if representative == "centroid":
        if members.numel() == 2:
            # Both members are mathematically equidistant from the cluster
            # mean, but the computed mean is generally not the exact fp
            # midpoint (e.g. fl(0.1 + 0.2) = 0.15000000000000002), so the two
            # computed distances round differently and ``argmin`` would not
            # reliably honor the documented lowest-index tie-break. Enforce it
            # explicitly (``nonzero`` yields ascending indices).
            return int(members[0].item())
        # Direct form (x - c)^2, not the expansion form used by
        # _squared_distances: the expansion's different rounding breaks exact
        # ties (guaranteed for sign-symmetric members, where the mean is
        # exactly representable) against the documented lowest-index
        # tie-break.
        d2 = ((cluster_x - centers[cluster_id : cluster_id + 1]) ** 2).sum(dim=1)
        return int(members[int(d2.argmin().item())].item())
    raise ValueError(
        f"Unknown representative mode: {representative!r}. "
        "Expected 'medoid' or 'centroid'"
    )


def _cluster_and_select(
    projected: torch.Tensor,
    k: int,
    *,
    seed: int,
    representative: RepresentativeMode,
    max_iter: int,
    n_init: int,
) -> SelectionResult:
    """Cluster an already-projected feature matrix and pick representatives.

    Kept separate from :func:`select_representatives` so that callers that
    need the projected (clustering-space) matrix themselves -- e.g. the
    best-layer silhouette scoring -- can project once and reuse the exact
    same tensor, instead of paying a second SVD per layer and re-deriving a
    possibly different projection.

    Assumes the input was already validated (see
    ``_validate_selection_inputs``) and projected to float64.
    """
    labels, centers, inertia = _cluster(
        projected, k, seed=seed, max_iter=max_iter, n_init=n_init
    )

    # Recompute the centers from the final assignment. ``_lloyd`` can return
    # centers that pre-date the last label update or empty-cluster rescue, and
    # the "centroid" representative rule must measure distance to the true
    # cluster mean of the returned assignment, not to a stale center.
    counts = torch.bincount(labels, minlength=k).clamp_min(1)
    sums = torch.zeros_like(centers)
    sums.index_add_(0, labels, projected)
    centers = sums / counts.unsqueeze(1).to(projected.dtype)

    cluster_sizes = torch.bincount(labels, minlength=k)
    selected_indices = torch.empty(k, dtype=torch.int64)
    for c in range(k):
        members = (labels == c).nonzero(as_tuple=True)[0]
        selected_indices[c] = _select_in_cluster(
            projected, members, centers, c, representative
        )

    return SelectionResult(
        selected_indices=selected_indices,
        assignments=labels.to(dtype=torch.int64).cpu(),
        weights=cluster_sizes.to(dtype=torch.float64).cpu(),
        cluster_sizes=cluster_sizes.to(dtype=torch.int64).cpu(),
        inertia=inertia,
    )


def select_representatives(
    X: torch.Tensor,
    k: int,
    *,
    seed: int = 0,
    projection: ProjectionMode = "none",
    n_components: int = 64,
    representative: RepresentativeMode = "centroid",
    device: torch.device | None = None,
    max_iter: int = 300,
    n_init: int = 10,
) -> SelectionResult:
    """Select ``k`` weighted representative samples from a feature matrix.

    The kernel clusters the rows of ``X`` (shape ``(N, D)``) with k-means++
    seeding plus Lloyd iterations and returns, per cluster, the index of one
    representative sample and the cluster size as its weight, so that
    ``weights.sum() == N``. Weighted by these sizes, the compressed set
    approximates the full calibration set (e.g. its weighted Hessian).

    Determinism: all randomness flows through a single ``torch.Generator``
    seeded with ``seed``; restarts, seeding and tie-breaking are fully
    ordered, so identical inputs and seed produce identical outputs on the
    same device and build.

    Degenerate inputs:

    - ``k >= N``: every sample is selected as its own representative with unit
      weight (no clustering is run).
    - ``k <= 0`` or empty ``X``: ``ValueError``.
    - NaN/inf entries in ``X``: ``ValueError``.
    - Identical rows: handled explicitly (empty clusters are re-seeded).

    Args:
        X: Feature matrix of shape ``(N, D)``; must be finite and 2-D.
        k: Number of representatives (clusters).
        seed: Seed for the deterministic generator driving k-means++.
        projection: Optional dimensionality reduction applied before
            clustering (see :data:`ProjectionMode`). Representative selection
            happens in the clustering space, i.e. after projection.
        n_components: Number of principal components kept when
            ``projection="pca"``; clamped to ``max(2, min(N, D))``.
        representative: Per-cluster selection rule (see
            :data:`RepresentativeMode`).
        device: Optional device on which clustering runs. The input stays
            caller-owned; results are always moved back to the CPU.
        max_iter: Upper bound on Lloyd iterations per restart. Iteration also
            stops once the cluster assignment stops changing.
        n_init: Number of independent k-means++ restarts; the run with the
            lowest inertia wins (first wins on ties).

    Returns:
        A frozen :class:`SelectionResult`.

    Raises:
        TypeError: If ``X`` is not a ``torch.Tensor``.
        ValueError: On invalid shapes/dtypes, non-finite values, or ``k <= 0``.
    """
    _validate_selection_inputs(X, k, n_init=n_init, max_iter=max_iter)

    n = X.shape[0]
    if k >= n:
        # Degenerate compression: keep every sample with unit weight.
        indices = torch.arange(n, dtype=torch.int64)
        return SelectionResult(
            selected_indices=indices,
            assignments=indices.clone(),
            weights=torch.ones(n, dtype=torch.float64),
            cluster_sizes=torch.ones(n, dtype=torch.int64),
            inertia=0.0,
        )

    work = X.detach().to(dtype=torch.float64, device=device)
    projected = _project(work, projection, n_components)
    return _cluster_and_select(
        projected,
        k,
        seed=seed,
        representative=representative,
        max_iter=max_iter,
        n_init=n_init,
    )
