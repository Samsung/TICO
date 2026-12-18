# compression

Calibration-set compression utilities: replace an ``N``-sample calibration
set with ``k`` representative samples, each weighted by its cluster size, so
that a weighted Hessian computed over the compressed set approximates the
weighted Hessian of the full set.

This is a pure algorithm-layer utility: no ``torch.export``, no WrapQ and no
model-family imports. It changes no existing behavior — nothing in the
production pipeline calls it yet. The intended consumer is the T11b recipe
stage, which will run the collector + selector over a calibration set,
replace the GPTQ replay set with the representatives, and feed the cluster
sizes through the existing opt-in ``GPTQConfig.sample_weights`` knob.

## Components

- [`selection.py`](./selection.py) — deterministic K-Means selection kernel
  (k-means++ seeding + Lloyd iterations implemented with plain torch ops, no
  sklearn/scipy dependency). Input: a feature matrix ``(N, D)`` plus options;
  output: a frozen `SelectionResult` with `selected_indices`, `assignments`,
  `weights` (cluster sizes, `weights.sum() == N`), cluster sizes and inertia.
  Optional ``"pca"`` pre-projection (``"none"`` is the default no-op), medoid
  or nearest-to-centroid representatives, and an optional ``device`` for the
  clustering compute. Everything is driven by an explicit seed, so identical
  inputs and seed always produce identical output on the same device and
  build.
- [`collector.py`](./collector.py) — model-agnostic activation-feature
  collector. Forward hooks capture per-sample, per-layer **input**
  activations by default (``capture="output"`` switches to layer outputs) and
  immediately pool them to one mean vector per sample (fp32 on-device
  pooling, fp64 accumulation; raw activations are never materialized). Input
  capture is the default because it matches the space the GPTQ Hessian is
  computed in, so cluster-size weights weight that Hessian consistently.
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
