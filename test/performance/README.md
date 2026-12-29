# Performance Benchmarks

This directory contains explicit, opt-in performance scripts. They are not part of the
model-independent unit-test suite.

## Full conversion memory benchmark

`benchmark_conversion_memory.py` compares the existing `tico.convert(...).save(...)`
bytes path with `tico.convert_to_file(...)`. It constructs deterministic FP32 embedding
tables, touches every source-weight page, and sums a few lookups so that large constants
survive the complete conversion while activations stay small. No checkpoint, network,
GPU, or external runtime is required.

```bash
python3 -m test.performance.benchmark_conversion_memory \
  --sizes-mib 16,64,256,512 --repeat 3 --optimization O1

# Isolate the effect without Circle O1, retaining the same FX conversion passes.
python3 -m test.performance.benchmark_conversion_memory \
  --sizes-mib 16,64,256,512 --repeat 3 --optimization O0 --json > o0.json
```

Every size, mode, and repetition runs sequentially in a fresh subprocess. Peak RSS is
the process high-water mark, including imports, source weights, export, conversion, and
saving; it is not incremental Python allocation. The timer covers the conversion API
and output save, including the file path's atomic save, and excludes model construction,
hashing, and validation. `--threads` defaults to one for reproducibility. The report
includes the source constant size, output size, elapsed time, peak RSS before conversion,
and full conversion peak RSS. Use several repetitions because allocator and operating
system noise can matter, especially for small models with a large import-time baseline.

Each output is hashed in bounded chunks. A separate subprocess loads it through
`CircleDocument.load_mapped()`, verifies its structure, compares three deterministic
reference-runtime probes to PyTorch with explicit FP32 tolerances, and fingerprints all
metadata and buffer payloads. Metadata fingerprints normalize only physical buffer
offsets and sizes, allowing exact constant and metadata equivalence when the file path
uses appended storage and the complete file hashes differ. Validation allocations do
not enter the measured conversion RSS. This does not test a target backend or predict
the memory cost of different graph shapes and optimization passes.

An unchanged `main` checkout can serve as an additional bytes baseline using the same
Python interpreter and installed dependencies:

```bash
git worktree add --detach /tmp/tico-main main
python3 -m test.performance.benchmark_conversion_memory \
  --baseline-root /tmp/tico-main --sizes-mib 16,64,256,512 \
  --repeat 3 --optimization O1 --json > conversion-memory.json
```

`--modes file` measures only the explicit file path for larger models. Sizes are requested
aggregate source-weight MiB, rounded down to complete rows across `--tables` tables of
`--width` features; the actual byte count is reported. `--flatbuffer-limit` lowers the
private serialization limit for a small appended-layout experiment; omit it for actual
large-file measurements. Default temporary artifacts are removed. `--workdir PATH`
retains small per-run reports; add `--keep-outputs` to retain the `.circle` and numerical
probe files too. Allow sufficient disk space for the selected sizes and retained outputs.

Use `--input-kind pt2` to measure conversion from an already exported program, including
the `.pt2` load in the timed API call:

```bash
python3 -m test.performance.benchmark_conversion_memory \
  --input-kind pt2 --sizes-mib 256,512,2304 --modes file \
  --baseline-root /tmp/tico-main --optimization O1 --json > pt2-memory.json
```

For each size, an unmeasured subprocess exports one shared `.pt2` fixture and saves the
small expected numerical probes and a source-size manifest. Fresh measured workers use
`tico.convert_from_pt2(...).save(...)` or `tico.convert_from_pt2_to_file(...)` without
constructing a source module. The fixture is shared by all modes and repetitions, then
deleted unless `--keep-outputs` is selected. `--workdir` retains its small probe file and
manifest; default temporary directories are removed completely. A matching prepared
fixture in `--workdir` is reused. Reports include `input_kind`, the artifact size, and
the setup scope. This distinguishes the module API's export high-water mark from the saved-program
workflow; `module` remains the default and includes export in its peak RSS and timing.

`--identity-mul` adds an internal multiply by one followed by negation. This optional
sensitivity case can exercise Circle O1 rewrites while all large tables remain live;
the default fixture is unchanged. Compare `validation.operator_count` between O0 and O1
to confirm that Circle optimization changed the serialized graph, since a preceding FX
pass could otherwise remove a candidate rewrite. Use a separate work directory for this
fixture. For example, add `--identity-mul --sizes-mib 2304` to the saved-program command
above after confirming the operator-count change on a small model.

Compare the reported peak RSS for the same model and optimization setting to quantify
RAM reduction. Sweeping increasing sizes under a fixed memory limit can measure the
largest model that completes; this benchmark does not extrapolate that limit from a
single successful run. See [Large Circle export](../../docs/large_circle_export.md) for
the file-output API, layout selection, ownership, and remaining memory limits.

## Conversion speed and model size

The existing model benchmark covers the performance requirements documented in
`docs/system_test.md`:

```bash
./ccex test -p
# Direct equivalent:
python3 -m test.performance.benchmark_perf
```

`./ccex test -p` selects this threshold benchmark. It uses the configured Llama baseline models and therefore requires their model-test
dependencies.

## Full Circle O1 scheduler benchmark

Use a locally generated or downloaded full `.circle` artifact to compare the former
restart scheduler with O1's round-based fixed-point scheduler:

```bash
python3 -m test.performance.benchmark_circle_optimizer \
  model.circle \
  --repeat 3
```

The benchmark clones the input for every run, verifies each output, and requires the
two scheduler variants to produce byte-identical Circle binaries. It reports elapsed
time, pass-execution counts, the reduction in pass invocations, and the output SHA-256.
No model artifact is stored in this repository.

Heavy constant folding and optional O1 transforms can be selected explicitly:

```bash
python3 -m test.performance.benchmark_circle_optimizer \
  model.circle \
  --constant-folding-profile heavy \
  --fuse-transpose-conv-slice \
  --json
```

The scheduler comparison requires a caller-provided full Circle artifact and is run
directly; it is not selected by `./ccex test -p` and has no repository pass/fail
threshold. See [`tico/circle/README.md`](../../tico/circle/README.md) for O1 pass
selection and scheduling semantics.

## Circle extraction memory benchmark

`benchmark_circle_extract_memory.py` generates a synthetic appended-layout fixture in the
driver process and then measures three extraction paths, each in its own subprocess so
that one run's peak RSS cannot leak into the next:

- `legacy`: eager `bytes` load, whole-document deepcopy, complete output bytes joined in
  memory (the behaviour before metadata-first extraction and streaming saves);
- `public`: eager load, the public detached extraction API, streaming save;
- `cli`: `tico-circle extract` with a read-only mapping, borrowed payloads, and a
  streaming save.

Each path runs a `keep-one` scenario (one constant survives) and a `keep-most` scenario
(all but one survive):

```bash
# 8 x 128 MiB constants with a lowered private FlatBuffer budget, so the 1 GiB
# fixture already uses the appended layout.
python3 -m test.performance.benchmark_circle_extract_memory \
  --buffers 8 --buffer-mib 128 --flatbuffer-limit 268435456 --tracemalloc

# Real >2 GiB behaviour without touching the budget; needs the disk and RAM for
# the legacy path's in-memory copies.
python3 -m test.performance.benchmark_circle_extract_memory \
  --buffers 5 --buffer-mib 512 --modes public,cli
```

Peak RSS comes from `getrusage` and includes file-backed pages the mapping touched, so
the `cli` figure grows with the amount of payload actually read and written; it is not a
Python-heap number. `--tracemalloc` adds the Python allocator's peak as a secondary
figure that excludes mapped pages. Outputs below the streaming inline budget still show
the FlatBuffer builder's inline packing cost in every mode; see
[`docs/large_circle_export.md`](../../docs/large_circle_export.md#streaming-file-saves).

## Matmul observer scoring benchmark

`benchmark_matmul_observer.py` compares the original matmul scorer with the
current scorer, using identical deterministic tensors,
affine candidates, chunk size, dtype and thread count. Every implementation/case
runs in a fresh process. No model download or GPU is required.

The default comparison reads `mse_matmul.py` from commit `2c65940c` in
[PR #1165](https://github.com/Samsung/TICO/pull/1165). This commit may
be absent from a checkout of the merged branch. If needed,
fetch the PR history before comparing both implementations.

```bash
git fetch https://github.com/Samsung/TICO.git refs/pull/1165/head
git cat-file -e 2c65940c4a61a180133ed109ca288aeedb6bb86e:tico/quantization/wrapq/observers/mse_matmul.py
```

Use `--baseline-ref` to select another trusted, compatible revision. The
benchmark executes the scorer from that revision. To time the current scorer
alone, add `--implementations new` to the first command below.

```bash
python3 -m test.performance.benchmark_matmul_observer \
  --cases linear_small,linear_medium,key_small,key_medium,value_small,value_medium \
  --num-grid 8 --chunk-size 1048576 --threads 2 --repeat 3 --json > /tmp/matmul-small.json

# Analytical OLD call counts only: these are not measured timings.
python3 -m test.performance.benchmark_matmul_observer \
  --cases linear_representative,key_representative,value_representative,key_decode_representative,value_decode_representative \
  --num-grid 80 --chunk-size 1048576 --estimate-only > /tmp/matmul-call-estimates.json

# Measure only the current implementation at the representative dimensions.
python3 -m test.performance.benchmark_matmul_observer \
  --cases linear_representative,key_representative,value_representative,key_decode_representative,value_decode_representative \
  --implementations new --num-grid 2 --chunk-size 1048576 --threads 2 --json > /tmp/matmul-large-new.json
```

Representative inputs are Linear `X[1,512,2048]`, `W[2048,2048]`, and attention
`KV[1,8,512,64]`, `Q[1,32,512,64]`, `P[1,32,512,512]`. Decode changes only the
query extent to one. `--num-grid N` produces `N+1` candidates, including MinMax.
`--device cuda` explicitly requests an available CUDA device; CPU remains the
default. All old/new candidate scores and selected grids are checked when both
implementations run. Timings are observations, with no CI speed threshold.

Timers cover one `candidate_error` delivery, including validation, and exclude
range/grid setup and instrumentation. Separate instrumentation records actual matmul
and fake-quant kernel calls, actual residual calls/processed elements, peak newly
live tensor-storage bytes, and the largest
new tensor. This tensor measure excludes input operands, preallocated observer state,
backend workspace and allocator caches; it is not total process memory. Process
high-water RSS includes imports, inputs, setup and earlier runs in the same worker.
CUDA workers additionally report incremental allocated-memory peaks for timed scoring.
Compare the same cases/options and inspect the recorded source hash and baseline
commit when reproducing results. Outputs belong outside the repository.

## Calibration-set compression evaluation (synthetic)

`benchmark_calibration_compression.py` evaluates the GPTQ-stage calibration-set
compression (T11b) on a deterministic six-layer MLP with cluster-structured
synthetic data. It is CPU-only, requires no model download and completes in
seconds to minutes. It runs the fixed-calibration-budget comparison: full set, evenly spaced
subsampling, true random subsampling over several seeds (mean ± std; `std`
is `null` for a single trial), and
mean-/RMS-pooled weighted and unweighted K-Means selection. Metrics are the
layer-wise relative Hessian Frobenius error at the common full-set scale
(unweighted subsets are rescaled by `N/k`), the relative output error of the
production GPTQ-quantized MLP, wall time, and — in the `shared` center mode —
the per-cluster test error attributable to each calibration cluster.

`--center-mode` selects the data regime: `shared` gives calibration and test
samples the same cluster centers (independent within-cluster noise), so a
per-cluster test error can be attributed to a specific calibration cluster;
`independent` draws the test centers with a different seed and measures the
distribution-shift behavior. `--tied-pair` gives two clusters one center with
different noise scales, the regime where mean-pooled and RMS-pooled clustering
features diverge. Model initialization, calibration data and independent test
data use dedicated seeded generators (`--seed`, `--seed + 1`, `--seed + 2`
respectively), so the synthetic data never shares random values with the model
weights or across roles. The floating-point model is initialized once before
the center-mode loop and reused by both modes, so repeated runs with the same
`--seed` reproduce identical Hessian metrics and switching `--center-mode`
leaves the calibration Hessians unchanged (only the test distribution shifts).

```bash
python3 -m test.performance.benchmark_calibration_compression \
  --cluster-sizes 40 20 10 6 3 1 --k 16 --seeds 5 --center-mode both \
  --output /tmp/compression_synthetic.json

# Mean-vs-RMS pooling probe: two clusters share a center, different scales.
python3 -m test.performance.benchmark_calibration_compression \
  --k 16 --seeds 5 --tied-pair --noise-scales 8 0.25 1 1 1 1 \
  --output /tmp/compression_synthetic_tied.json
```

## Calibration-set compression evaluation (real LLM)

`evaluate_calibration_compression.py` runs the same evaluation matrix on a real
causal LM through the production recipe machinery (`GPTQStage`, `PTQStage`,
`LlamaAdapter`, `resolve_compressed_replay`). It requires `transformers`,
`datasets`, a GPU and a cached checkpoint; it is not part of any test suite.
At a fixed budget `k` out of `N` calibration samples it reports WikiText-2
perplexity of the fake-quantized model (plus the floating-point reference),
the per-layer relative Hessian Frobenius error accumulated on the
floating-point model at the common full-set scale, the phase timings
(selection / GPTQ / PTQ) and the peak GPU memory measured per phase
(load / selection / GPTQ / PTQ): CUDA is synchronized and the peak
statistics are reset at every phase boundary, and the record carries the
per-phase peaks plus their maximum. The model load is measured as its own
phase (every run reloads the fp model, so its allocation transient belongs
to the run) and every method pays an identical one, keeping the per-method
GPU requirements comparable. The Hessian diagnostics and the perplexity
evaluation are excluded from the measurement windows.

Metric interpretation: the `max` Hessian metric is the worst per-module
reconstruction error across linear modules. A lower maximum improves the
mean and worst-case per-module reconstruction on the evaluated dataset, but
it does not directly measure coverage of minority clusters or
underrepresented calibration samples — it can improve through better
reconstruction of the dominant input distribution alone. Whether the
improvement translates into better minority-cluster coverage or downstream
accuracy on heterogeneous datasets remains an open question.

```bash
python3 -m test.performance.evaluate_calibration_compression \
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --n-samples 128 --k 32 --random-seeds 5 \
  --output /tmp/compression_llm.json
```

The GPTQ and PTQ payloads mirror `examples/configs/llama_quantize.yaml` with
the spinquant and sensitivity steps disabled, so the comparison isolates the
calibration replay set. PTQ activation calibration always keeps the full
calibration set, matching the production compression scope.

Cross-run comparability: every method within one harness run shares the
identical GPTQ and PTQ payload, including `decode_calibration_steps: 0`.
Numbers from differently configured runs are not comparable and must not be
mixed: decode calibration adds teacher-forced decode-pass statistics to the
activation observers and therefore changes the activation quantization
parameters (and the fake-quantized perplexity). A full-set baseline taken
from an earlier run with decode calibration enabled, for example, is
indicative only unless this difference is documented alongside it.

