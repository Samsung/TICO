# MediaPipe Hand Models

This example reconstructs the MediaPipe palm detector and hand landmark
models as static PyTorch modules, quantizes them with TICO WrapQ, and exports
static Circle models with an NHWC input boundary.

The example is organized around four entry points:

```text
convert.py   Convert source TFLite weights and graph metadata to PyTorch artifacts.
export.py    Export floating-point or calibrated quantized Circle models.
analyze.py   Run reusable numerical quantization analyses.
verify.py    Verify torch.export and Circle artifacts.
```

Model-independent numerical analysis lives in `tico.quantization.analysis`.
The example only supplies palm-detector model loading, data normalization, and
output-boundary selection.

## Model interface

The palm detector accepts one image tensor.

```text
shape:  [1, 192, 192, 3]
layout: NHWC
range:  [0, 1]
dtype:  float32 before quantized export
```

It returns:

```text
regressors:  [1, 2016, 18]
classifiers: [1, 2016, 1]
```

The PyTorch implementation uses NCHW internally. `NHWCInputAdapter` keeps the
external ABI explicit while Circle layout optimization removes redundant
internal layout transitions.

## Setup

Install TICO in an active virtual environment.

```bash
./ccex install --cpu_only
```

Install the example dependencies:

```bash
python -m pip install -r examples/hand_detector/requirements.txt
```

Run commands from the repository root with `python -m`. This keeps package
imports stable and avoids depending on the current working directory.

## Convert the source TFLite model

```bash
python -m examples.hand_detector.convert \
  /path/to/hand_detector.tflite
```

The default outputs are:

```text
examples/hand_detector/hand_detector_spec.json
examples/hand_detector/hand_detector_float.pt
```

The converter currently supports the operator subset used by the supplied palm
detector and hand landmark models. It is not a general TFLite-to-PyTorch
frontend. Fused RELU6 activations are split into explicit RELU6 operations so
activation quantization observes the post-activation tensor; after export the
Circle-side `FuseActivationFunctionPass` folds each standalone RELU/RELU6 back
into its producer's fused activation slot, which removes the intermediate
pre-activation quantization. A FULLY_CONNECTED over a spatial map is stored as
an equivalent 1x1 CONV_2D.

The hand landmark model converts the same way:

```bash
python -m examples.hand_detector.convert \
  /path/to/hand_landmark_full.tflite \
  --spec examples/hand_detector/hand_landmark_spec.json \
  --weights examples/hand_detector/hand_landmark_float.pt
```

It exposes a `[1, 224, 224, 3]` NHWC input and four outputs: 63 image-space
landmark values, a hand-presence score, a handedness score, and 63 world
landmark values. For quantized export, supply representative 224×224 inputs
and use separate output names to preserve the palm artifacts.

```bash
python -m examples.hand_detector.export quantized \
  --spec examples/hand_detector/hand_landmark_spec.json \
  --weights examples/hand_detector/hand_landmark_float.pt \
  --calibration-dir /path/to/calibration_npy \
  --calibration-pattern "landmark*.npy" \
  --bits 16 --output-prefix hand_landmark \
  --manifest-json examples/hand_detector/exported/hand_landmark_manifest.json \
  --skip-verification
```

This landmark command skips the example verifier, which assumes palm-detector
operator counts. The manifest currently records the palm input shape even for
landmarks. Inspect the graph for the actual interface and verify its structure
separately. Check numerical outputs against the landmark model before deployment.

```bash
tico-circle inspect examples/hand_detector/exported/hand_landmark_int16.circle --tensors
tico-circle verify examples/hand_detector/exported/hand_landmark_int16.circle
```

`--hoist-head-means` swaps each head's `1x1 Conv -> spatial MEAN` chain into
an algebraically equivalent shared `MEAN -> 1x1 Conv`: spatial mean commutes
with a pointwise affine projection.
This removes the quantized per-position head maps, shares one reduced feature
vector across all four heads, and shrinks the head convolutions by the spatial
factor. Quantized output error and NPU latency must be measured for the exported
model and target backend.

## Export Circle models

### Floating point

```bash
python -m examples.hand_detector.export float \
  --output examples/hand_detector/hand_detector_float.circle
```

The command verifies the NHWC input, layout optimization, and the two
`RESIZE_BILINEAR` operators unless `--skip-verification` is supplied.

### Quantized

For the palm detector, use representative tensors produced by the same
preprocessing path as runtime inputs. Start with INT16.

```bash
python -m examples.hand_detector.export quantized \
  --calibration-dir /path/to/calibration_npy \
  --bits 16
```

The quantization policies are:

| Tensor role | UINT8 | INT16 |
|---|---|---|
| Image and activations | per-tensor asymmetric | per-tensor symmetric |
| Conv/depthwise weights | per-channel asymmetric | per-channel symmetric |
| PReLU slope | per-channel asymmetric | per-channel symmetric |
| Convolution bias | INT32 | INT64 |

The two head `CONCATENATION` operators join independently calibrated branch
outputs (`allow_distinct_input_qparams=True` keeps each branch in its own
observer domain during calibration). The exported Circle still uses one
scale and zero point on every concat input and output: conversion inserts an
explicit `QUANTIZE` on each branch whose domain differs. For INT16 this
compiles to the same NPU program as the earlier implicit rescale. The triv24
compiler currently rejects a `UINT8 -> UINT8` `QUANTIZE`
(`HLIncompatible: circle_ifm->dtype() == S16`), so the structural verifier
raises an error if the graph contains that transition. The default
`--bits 8 16` verifies UINT8 first, so such a failure stops the command before
INT16 export. Run `--bits 8` separately when checking UINT8 compatibility.

### NPU-friendly resize lowering

`--resize-tconv` replaces both 2x half-pixel `RESIZE_BILINEAR` operators with
numerically equivalent fixed-weight `TRANSPOSE_CONV` operators (replicate
padding is expressed with slice/concat):

```bash
python -m examples.hand_detector.export quantized \
  --calibration-dir /path/to/calibration_npy \
  --bits 16 \
  --output-prefix hand_detector_tconv \
  --manifest-json examples/hand_detector/exported/tconv_manifest.json \
  --resize-tconv
```

The interpolation weight is diagonal across channels, so
`--resize-tconv-groups` (default 4) splits each `TRANSPOSE_CONV` into
independent channel groups joined by one `CONCATENATION`. The result is
bit-identical while the dense constant weight shrinks by the group factor.

Omitting `--calibration-dir` generates 192×192 inputs for palm-detector
smoke tests only.

```bash
python -m examples.hand_detector.export quantized \
  --synthetic-calibration-samples 32 \
  --output-prefix hand_detector_smoke \
  --manifest-json examples/hand_detector/exported/smoke_manifest.json \
  --bits 16
```

## Quantization analysis

### A/B/C/D/E ablation

The standard profiles isolate the major quantization error sources:

```text
A  output-only
B  weight-only with floating-point activations and outputs
C  internal activation-only with floating-point weights and outputs
D  full quantization
E  internal full quantization with floating-point outputs
```

Run all five profiles from one calibrated candidate:

```bash
python -m examples.hand_detector.analyze ablation \
  --calibration-dir /path/to/calibration_npy \
  --evaluation-dir /path/to/evaluation_npy \
  --bits 8
```

The same API is reusable from Python:

```python
from tico.quantization.analysis import (
    QuantizationAblation,
    QuantizationBoundaries,
    QuantizationProfile,
    SiteSelector,
)
```

A model adapter only needs to define which observer sites represent final model
outputs. Parameter and internal-activation profiles are derived from observer
roles.

### Output clipping

Compare MinMax, fixed percentile, and calibration-L1 clipping while leaving all
internal model computation in floating point:

```bash
python -m examples.hand_detector.analyze output-clipping \
  --calibration-dir /path/to/calibration_npy \
  --evaluation-dir /path/to/evaluation_npy \
  --bits 8
```

This reports calibration and evaluation MAE, selected ranges, affine qparams,
saturation, and integer-code utilization. The L1 candidate is selected only
from calibration outputs.

### Activation observer sweep

Keep per-channel MinMax weight quantization fixed and compare activation range
estimators across three ablation profiles:

```text
C  activation-only with floating-point weights and outputs
D  full quantization
E  internal full quantization with floating-point outputs
```

```bash
python -m examples.hand_detector.analyze observer-sweep \
  --calibration-dir /path/to/calibration_npy \
  --evaluation-dir /path/to/evaluation_npy \
  --bits 8 \
  --percentiles 99.9 99.99 99.999
```

`PercentileObserver` uses bounded sampling, so it does not retain every value
from every activation tensor. The console ranks candidates by E regressor MAE,
which isolates internal W8A8 behavior from the selected final-output domains.
The JSON report stores C/D/E metrics under each candidate's `profiles` mapping.
For compatibility with existing report readers, the candidate-level `outputs`
field remains an alias of D outputs.

### Activation block sensitivity

Rank semantic activation-domain groups from a percentile-calibrated
E:internal-full baseline. Weight quantization remains enabled, final-output
domains remain floating point, and one internal activation group is disabled at
a time:

```bash
python -m examples.hand_detector.analyze activation-sensitivity \
  --calibration-dir /path/to/npy \
  --calibration-offset 0 \
  --calibration-limit 200 \
  --evaluation-dir /path/to/npy \
  --evaluation-offset 200 \
  --evaluation-limit 79 \
  --require-disjoint \
  --bits 8 \
  --percentile 99.99 \
  --score-output regressors \
  --top-k 20
```

Groups follow logical activation domains rather than individual wrappers.
Producer `act_out` and downstream consumer `act_in` observers for the same
tensor are assigned to the producer block where possible. The report includes
the E baseline, all group metrics, matched observer paths, operation indices,
and regressor/classifier MAE recovery. Positive recovery means that leaving the
group floating point improved the selected baseline. Independent gains are not
additive because changing one block changes the sensitivity of later blocks.

Evaluate an explicit cumulative path in the supplied order:

```bash
python -m examples.hand_detector.analyze activation-sensitivity \
  --calibration-dir /path/to/npy \
  --evaluation-dir /path/to/npy \
  --bits 8 \
  --percentile 99.99 \
  --strategy cumulative \
  --groups \
    stem \
    feature_block_00 \
    feature_block_03 \
    feature_block_04 \
    feature_block_10 \
    feature_block_28
```

Accumulate the initial independent ranking without recomputing it after each
selection:

```bash
python -m examples.hand_detector.analyze activation-sensitivity \
  --calibration-dir /path/to/npy \
  --evaluation-dir /path/to/npy \
  --bits 8 \
  --percentile 99.99 \
  --strategy ranked \
  --max-steps 5
```

Run greedy cumulative selection, re-ranking the remaining groups after every
step:

```bash
python -m examples.hand_detector.analyze activation-sensitivity \
  --calibration-dir /path/to/npy \
  --evaluation-dir /path/to/npy \
  --bits 8 \
  --percentile 99.99 \
  --strategy greedy \
  --max-steps 5 \
  --minimum-improvement 0
```

Ranked search pays for one independent sweep and then follows that fixed
ranking. Greedy search evaluates every remaining candidate at each step. Use
`--groups` to restrict either candidate pool when a full search is too
expensive. The JSON report stores cumulative, ranked, or greedy results under
`steps`; every step includes the newly added group, all selected groups and
sites, incremental recovery, and total recovery from the E baseline.

### Group-specific activation observer overrides

Keep a global activation policy and independently replace only the logical
activation domains assigned to selected sensitivity groups:

```bash
python -m examples.hand_detector.analyze group-observer-sweep \
  --calibration-dir /path/to/npy \
  --calibration-offset 0 \
  --calibration-limit 200 \
  --evaluation-dir /path/to/npy \
  --evaluation-offset 200 \
  --evaluation-limit 79 \
  --require-disjoint \
  --bits 8 \
  --global-percentile 99.99 \
  --percentiles 99.9 99.95 99.99 99.995 99.999 \
  --groups \
    stem \
    feature_block_00 \
    feature_block_04 \
    feature_block_13 \
    feature_block_28 \
  --score-output regressors \
  --report-json examples/hand_detector/reports/group_observer_sweep.json
```

For each group, all other activation domains remain on the global percentile.
The sweep compares the unchanged global policy, MinMax, and the requested
percentiles under E:internal-full. The candidate equal to the global percentile
is kept as the no-override control and is not recalibrated. Use
`--skip-minmax` to evaluate only percentile overrides.

Observer overrides are applied through exact floating-point `PTQConfig` paths,
not prepared wrapper paths containing `.wrapped`. Each policy candidate is
prepared and calibrated independently, and the command verifies that every
requested path instantiated the expected observer class before evaluation.

Group results are independent. Combining each group's individually best policy
requires a separate validation run because observer choices may interact across
blocks. The JSON report includes every override path and may retain the global
policy as the best candidate when all overrides are worse.

## Calibration and evaluation data

The palm detector accepts the following NumPy layouts. For hand landmark
export, use the same layouts with both spatial dimensions set to 224.

```text
[192, 192, 3]
[1, 192, 192, 3]
[3, 192, 192]
[1, 3, 192, 192]
```

Integer arrays are converted to float32 and divided by 255. Floating-point
arrays are assumed to already use the model input range.

Calibration and evaluation may point to the same directory for numerical-floor
analysis, but policy selection and final reporting should use disjoint data.
Use offsets to split a naturally sorted directory:

```bash
python -m examples.hand_detector.analyze observer-sweep \
  --calibration-dir /path/to/npy \
  --calibration-offset 0 \
  --calibration-limit 200 \
  --evaluation-dir /path/to/npy \
  --evaluation-offset 200 \
  --evaluation-limit 79 \
  --require-disjoint
```

For frames extracted from video, split by source video or capture session rather
than adjacent frame number.

## Verification

Verify the PyTorch export graph:

```bash
python -m examples.hand_detector.verify torch
```

Verify a floating-point Circle model:

```bash
python -m examples.hand_detector.verify circle \
  examples/hand_detector/hand_detector_float.circle
```

Verify the INT16 palm detector exported without `--resize-tconv`.

```bash
python -m examples.hand_detector.verify quantized \
  examples/hand_detector/exported/hand_detector_int16.circle \
  --bits 16
```

## Internal support modules

Implementation helpers are under `_support/` and are not separate user-facing
commands:

```text
_support/adaround.py
_support/analysis.py
_support/circle.py
_support/conversion.py
_support/cumulative_sensitivity.py
_support/data.py
_support/group_observer_sweep.py
_support/multistart_reconstruction.py
_support/observer_sweep.py
_support/optimized_export.py
_support/quantization.py
_support/reconstruction.py
_support/sensitivity.py
_support/tflite_flatbuffer.py
_support/verify_circle_layout.py
_support/verify_circle_resize.py
_support/verify_quantized_circle.py
```

## Tests

Run reusable analysis tests:

```bash
python -m unittest discover -s test/quantization/analysis -v
python -m unittest discover -s test/quantization/wrapq -p "test_control.py" -v
python -m unittest discover -s test/quantization/wrapq/observers \
  -p "test_percentile.py" -v
```

Run the model example tests:

```bash
python -m examples.hand_detector.test_hand_detector
```

See [layout optimization](docs/layout_optimization.md) for the Circle layout-region
optimization design and [third-party notices](THIRD_PARTY_NOTICES.md) for
source-model attribution.

## Activation block reconstruction

The `block-reconstruction` analysis keeps model parameters and weight qparams
fixed while optimizing per-tensor activation scale and, for asymmetric
qschemes, zero-point against cached floating-point block outputs. Reconstruction
runs under E (`internal-full`), with quantized-prefix inputs and floating-point
block targets.

Use `--groups` to reconstruct semantic groups in model execution order. With
`--selection-count`, calibration inputs are split into optimization and held-out
selection subsets. Step zero remains a valid checkpoint, and a reconstructed
window is committed only when the held-out primary metric improves without
violating the auxiliary-output tolerance. Otherwise its original qparams are
restored.

```bash
python -m examples.hand_detector.analyze block-reconstruction \
  --calibration-dir /path/to/npy \
  --calibration-offset 0 \
  --calibration-limit 200 \
  --evaluation-dir /path/to/npy \
  --evaluation-offset 200 \
  --evaluation-limit 79 \
  --require-disjoint \
  --bits 8 \
  --percentile 99.99 \
  --max-samples 524288 \
  --groups stem feature_block_00 \
  --selection-count 40 \
  --reconstruction-loss normalized-l1 \
  --report-json examples/hand_detector/reports/block_reconstruction.json
```

Use `--windows` to optimize contiguous semantic groups atomically. Join group
names with `+`:

```bash
python -m examples.hand_detector.analyze block-reconstruction \
  --calibration-dir /path/to/npy \
  --calibration-limit 200 \
  --evaluation-dir /path/to/npy \
  --evaluation-offset 200 \
  --evaluation-limit 79 \
  --require-disjoint \
  --windows \
    stem+feature_block_00 \
    feature_block_03+feature_block_04 \
  --selection-count 40
```

A joint window includes every required live-in tensor and reconstructs all
live-out tensors consumed outside the window. The external evaluation set is
reported after each accepted or rolled-back window and is never used for
checkpoint selection.

### QDrop reconstruction

QDrop randomly bypasses activation quantization element-wise during
reconstruction training while keeping checkpoint selection and evaluation fully
quantized. Use `0` as the control and compare it with the paper default `0.5`:

```bash
python -m examples.hand_detector.analyze block-reconstruction \
  --calibration-dir /path/to/npy \
  --calibration-limit 200 \
  --evaluation-dir /path/to/npy \
  --evaluation-offset 200 \
  --evaluation-limit 79 \
  --require-disjoint \
  --groups stem feature_block_00 feature_block_10 \
  --selection-count 40 \
  --reconstruction-loss normalized-l1 \
  --qdrop-probability 0.5 \
  --qdrop-seed 20260817
```

The JSON report stores the configured drop rate, seed, and the number of input
and internal activation elements exposed to QDrop. Sweep `0`, `0.25`, `0.5`,
and `0.75` with the same observer, selection, and reconstruction seeds.

### Per-window QDrop multi-start selection

Compete the deterministic control and QDrop seeds independently at every
reconstruction window:

```bash
python -m examples.hand_detector.analyze block-reconstruction   --calibration-dir /path/to/npy   --calibration-limit 200   --evaluation-dir /path/to/npy   --evaluation-offset 200   --evaluation-limit 79   --require-disjoint   --groups stem feature_block_00 feature_block_10 feature_block_28   --selection-count 40   --acceptance-count 40   --minimum-selection-improvement 1e-3   --minimum-acceptance-improvement 1e-3   --qdrop-probabilities 0 0.25   --qdrop-seeds 20260817 20260827 20260837
```

Every candidate starts from identical entry qparams. Checkpoint selection uses
the selection subset, while probability/seed competition and whole-window
commit/rollback use the acceptance subset. The JSON report records all
candidate checkpoint histories, acceptance metrics, and the committed winner.

## Validation-aware AdaRound

[AdaRound](../../tico/quantization/algorithm/adaround/README.md) optimizes hard
floor/ceil choices for calibrated Conv2d weights while keeping per-output-channel
weight scale/zero-point and all activation qparams fixed. It uses the same
train/selection/acceptance split and E:internal-full end-to-end guards as block
reconstruction.

Replay an accepted activation-reconstruction report before weight rounding:

```bash
python -m examples.hand_detector.analyze adaround \
  --calibration-dir /path/to/npy \
  --calibration-offset 0 \
  --calibration-limit 200 \
  --evaluation-dir /path/to/npy \
  --evaluation-offset 200 \
  --evaluation-limit 79 \
  --require-disjoint \
  --bits 8 \
  --percentile 99.99 \
  --max-samples 524288 \
  --activation-report /path/to/block_reconstruction_report.json \
  --groups stem feature_block_00 feature_block_28 \
  --selection-count 40 \
  --acceptance-count 40 \
  --selection-score-output regressors \
  --auxiliary-tolerance 0 \
  --minimum-selection-improvement 1e-3 \
  --minimum-acceptance-improvement 1e-3 \
  --reconstruction-loss normalized-l1 \
  --steps 1000
```

The activation report is optional. When omitted, AdaRound starts from the global
percentile-calibrated W8A8 model. Only Conv2d rounding decisions are optimized;
weight qparams, PReLU slopes, biases, and activation qparams remain fixed.

### AdaRound Circle export

The AdaRound CLI can export the selected model in the same process so accepted
hard-rounded weights and replayed activation qparams are not lost. Circle export
always enables every fake-quant site, including graph outputs, and therefore uses
the `D:full` deployment profile. The numerical AdaRound table continues to report
`E:internal-full`, which excludes graph-output fake quantization for diagnostics.

Add `--export-circle` to the analysis command above to select the output path:

```text
--export-circle examples/hand_detector/exported/hand_detector_uint8.circle
```

Unless verification is skipped, export validates UINT8/INT16 graph I/O, per-channel
Conv2d weights, quantized biases, the absence of `DEQUANTIZE`, and the optimized NHWC
layout. A sidecar manifest records both E and D evaluation metrics, accepted AdaRound
windows, the artifact SHA-256, and verification summaries.
