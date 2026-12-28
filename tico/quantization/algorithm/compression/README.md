# compression

Calibration-set compression utilities: replace an ``N``-sample calibration
set with ``k`` representative samples, each weighted by its cluster size, so
that a weighted Hessian computed over the compressed set approximates the
weighted Hessian of the full set.

This is a pure algorithm-layer utility: no ``torch.export``, no WrapQ and no
model-family imports. It changes no existing behavior by default. The
production consumer is the **T11b GPTQ recipe stage** wiring
(``tico/quantization/recipes/stages/gptq_compression.py``): the opt-in
``compression`` section of the ``gptq`` stage config runs the collector +
selector over the calibration set, replaces the GPTQ replay set with the
representatives, and feeds the raw cluster sizes through the existing opt-in
``GPTQConfig.sample_weights`` knob (see the
[configuration reference](../../examples/configs/README.md#gptq-calibration-set-compression)).

## Components

- [`selection.py`](./selection.py) — deterministic K-Means selection kernel
  (k-means++ seeding + Lloyd iterations implemented with plain torch ops, no
  sklearn/scipy dependency). Input: a feature matrix ``(N, D)`` plus options;
  output: a frozen `SelectionResult` with `selected_indices`, `assignments`,
  `weights` (cluster sizes, `weights.sum() == N`), cluster sizes and inertia.
  Optional ``"pca"`` pre-projection (``"none"`` is the default no-op) and an
  optional ``device`` for the clustering compute. The representative rule
  defaults to nearest-to-centroid (matching the TICO reference draft #782
  and the k-means objective, O(m) per cluster of size m); ``"medoid"``
  (smallest total intra-cluster distance, O(m^2) pairwise distances per
  cluster) is available as an option for the T11b ablation. Everything is
  driven by an explicit seed, so identical inputs and seed always produce
  identical output on the same device and build.
- [`collector.py`](./collector.py) — model-agnostic activation-feature
  collector. Forward hooks capture per-sample, per-layer **input**
  activations by default (``capture="output"`` switches to layer outputs) and
  immediately pool them to one vector per sample (fp32 on-device
  pooling, fp64 accumulation; raw activations are never materialized). The
  default ``pooling="mean"`` keeps the per-channel first moment;
  ``pooling="rms"`` pools per-channel root mean squares instead — a
  second-moment-aware scale (see Limitations). Input capture is the default
  because it matches the space the GPTQ Hessian is computed in, so
  cluster-size weights weight that Hessian consistently. Row-to-sample
  alignment is validated per forward: each captured layer must execute
  exactly once per step with a common batch size, and the executing-layer
  set must be identical across steps (``ValueError`` otherwise — e.g. for
  shared/recurrent modules or conditionally executing layers). The captured
  row count must also match the sample's batch size whenever that can be
  inferred from the sample (tensor samples: dimension 0; sequence samples:
  the leading dimension of the first tensor), which rejects layers that
  flatten the batch into tokens (e.g. ``Flatten(0, 1)`` or
  ``view(-1, hidden)``); for sample structures where the batch size cannot
  be inferred (mappings, custom forward callables) this check is skipped and
  the caller must ensure the layers preserve the batch dimension. Forwards run
  under ``no_grad`` with the model temporarily in evaluation mode (BatchNorm
  statistics frozen, Dropout disabled); original training flags are restored
  afterwards, including on exceptions.
  Layer selection uses the generic ``find_layers`` matcher, so no
  model-family names appear. Also provides ``concatenate_layer_features``
  for the "all layers" concat mode (documented scaling semantics).
- [`best_layer.py`](./best_layer.py) — multi-layer heuristic: cluster every
  layer's features and pick the layer with the highest mean silhouette score
  (torch implementation, scored in the same space the clustering ran in),
  with deterministic tie-breaking.

## Usage sketch

```python
from tico.quantization.algorithm.compression import (
    collect_activation_features,
    select_best_layer,
)

features = collect_activation_features(model, calibration_samples)
best = select_best_layer(features, k=32, seed=0)
result = best.selections[best.chosen_layer]
# result.selected_indices: rows of the calibration set to keep
# result.weights: cluster sizes, consumable by GPTQConfig.sample_weights
```

Feeding `result.weights` to `GPTQConfig.sample_weights`: entries are indexed
per replay **batch**, not per sample. With batch-1 replay of the
representatives, pass `result.weights` directly. With `B` representatives
grouped into one replay forward, group the weights in representative order:
`sample_weights = list(result.weights.split(B))` (or `[result.weights]` when
all representatives are replayed in a single forward, which applies them per
row). A flat 1-D tensor with `B > 1` silently applies `weights[0]` to every
sample of the first batch and drops the rest.

The GPTQ recipe stage uses **batch-1 replay**: one representative per
forward, with `sample_weights` as the per-batch scalar list of raw cluster
sizes in ascending calibration order, and batched calibration entries are
deterministically split into per-row samples first. This is exactly faithful
(`GPTQ.add_batch` scales the whole batch input by `sqrt(w)`, so a replay
batch mixing representatives would misattribute their cluster masses) and
k ≪ N keeps it cheaper than the full-set replay it replaces. The replay
contract is enforced, not assumed: the stage requires the adapter's
`preserves_calibration_replay` capability (one forward per entry, in order;
the class that defines the effective `forward_calibration` — found via the
MRO, covering direct and intermediate overrides alike — must declare it in
its own class body; see `recipes/adapters/README.md`) and verifies after the replay
that the captured batch count equals the representative count, which rejects
adapters that merge or split the entries. The stage's
optional `scan_samples` config key caps the `best`-mode silhouette scan:
the layer choice runs on a deterministic evenly spaced row subsample and the
winner's selection is recomputed on the full matrix, so the returned
`SelectionResult` always carries full-set cluster sizes. With a single
captured layer, no scan runs at all: the silhouette cannot affect the
layer choice, so the stage selects representatives for that layer
directly. Scope: the
compressed set replaces only the GPTQ stage's replay; PTQ dataset-wide
activation observers and SMSE sensitivity collection keep the full
calibration dataset. Activation quantization parameters may still differ
indirectly because compression can change the resulting GPTQ weights.

## Limitations

The clustering objective approximates, but does not optimize, the GPTQ
Hessian-preservation objective:

- Per-sample GPTQ Hessian contributions are uncentered second moments
  (``H_i = sum_t x_{i,t} x_{i,t}^T``), while the default mean pooling keeps
  only the per-channel first moment (``f_i = mean_t x_{i,t}``). Samples with
  identical pooled features can contribute very different Hessian mass — e.g.
  token activations ``[1, -1]`` and ``[100, -100]`` both pool to ``0`` but
  contribute ``2`` and ``20000``.
- Even with ideal clusters, replacing members by one representative yields
  ``sum_c n_c * H_rep_c`` instead of ``H = sum_c H_c``. The exact per-cluster
  error is ``H_c - n_c * H_rep_c = sum_{i in c} (H_i - H_rep_c)``, and it has
  two sources that mean-pooled features do not control: the representative's
  deviation from the cluster members (including the rep-vs-centroid gap —
  e.g. scalar cluster ``[100, 102]`` with ``100`` as representative has error
  ``404`` but within-cluster scatter only ``2``) and the within-cluster
  second-moment scatter. The representative rules (medoid /
  nearest-to-centroid) also pick by mean-space distance, not by Hessian mass;
  no dominance claim is made without experimental support.
- The silhouette score in ``best_layer.py`` measures cluster separation in the
  clustering space; it is a heuristic for choosing the feature layer, **not** a
  proxy for Hessian approximation error or downstream quantization accuracy.

T11b (recipe integration) will evaluate, at equal calibration budget:
random subsampling, k-means selection without cluster weights, k-means with
cluster-size weights (the default here), medoid vs nearest-to-centroid
representative rules (no experimental evidence currently favors either; the
default follows the reference draft), and second-moment-aware features
(``pooling="rms"``), comparing the layer-wise relative Hessian error
``||H - H_hat||_F / ||H||_F``, downstream quantization accuracy, and
end-to-end calibration time including feature collection and peak host
memory during feature collection (the collector retains one ``(N, D)``
float64 CPU tensor per captured layer, so feature storage grows as
``8 * N * sum(D_l)`` bytes and is not bounded by ``scan_samples``).
The Hessian error
comparison will be made at a common scale so that it isolates representative
selection from sample-count reduction: unweighted and random subsets are
rescaled by ``N / k`` (equivalently, every estimate is normalized by its
total sample weight); without this, an unweighted ``k = 32`` of ``N = 128``
subset shows a spurious 75% relative error even when all samples contribute
identical Hessians. Mean- and RMS-pooled variants will use the identical
cluster-size weighting scheme so the comparison isolates the pooling
strategy. The recipe-stage wiring (T11b) has landed; these ablation studies
remain future work.
