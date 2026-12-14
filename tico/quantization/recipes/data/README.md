# Data Builders Developer Guide

`recipes/data/` contains reusable calibration-data builders used by model
adapters and debug tools.

Data builders are intentionally kept outside `examples/` so that a dataset can
be reused by multiple workflows: GPTQ calibration, PTQ observer calibration,
SmoothQuant statistics collection, parity tracing, and smoke tests.

## Responsibilities

A data builder should:

- load or synthesize calibration/evaluation inputs;
- normalize those inputs into the format expected by a model adapter;
- keep dataset-specific dependencies and preprocessing details out of
  `examples/*.py`;
- expose small, typed functions that are easy to call from adapters.

A data builder should not:

- call `prepare()` or `convert()`;
- own quantization algorithm logic;
- own benchmark scoring logic;
- save quantized model artifacts;
- parse CLI arguments directly.

## Current layout

```text
recipes/data/
├── README.md
├── artifacts.py        # content-addressed calibration-set save/load/verify/rebatch
├── dataset_config.py # calibration dataset configuration normalization
├── dataset_usage.py  # dataset roles, provenance, and benchmark overlap policy
├── llm.py            # text-only calibration input builders
└── vlm.py            # vision-language calibration input builders
```

The input builders are grouped by **input modality**. A new text-model adapter
should usually reuse `llm.py` unless it needs a different input shape. A new
image-text adapter should usually reuse or extend `vlm.py`.

## Input format conventions

Calibration builders should return a `list` of samples.

For text-only causal LMs, each sample is usually a tensor of token IDs:

```python
list[torch.Tensor]  # each tensor shape: [batch, seq_len]
```

For VLMs, each sample is usually a mapping that can be passed as keyword
arguments to the model:

```python
list[dict[str, torch.Tensor | Any]]
```

The adapter is responsible for moving samples to the target device before
forward execution. Data builders may create CPU tensors by default to avoid
holding unnecessary GPU memory.

## Recommended function shape

Use explicit keyword-only arguments. Avoid passing the full recipe config into a
data builder unless the dataset genuinely needs many sections of the config.

```python
def build_wikitext_calibration_inputs(
    *,
    tokenizer: Any,
    cache_dir: str | None,
    n_samples: int,
    seq_len: int,
    seed: int,
    device: torch.device | str,
    dataset_name: str = "Salesforce/wikitext",
    dataset_config: str = "wikitext-2-raw-v1",
    split: str = "train",
) -> list[torch.Tensor]:
    ...
```

This style makes call sites readable and makes it clear which config fields the
builder actually uses.

## Calibration artifacts

`artifacts.py` persists a complete calibration input set together with its
content-addressed identity and dataset provenance, so a cached set can be
replayed later only when it is exactly the set that was saved:

```python
from tico.quantization.recipes.data.artifacts import (
    save_calibration_artifact,
    load_calibration_artifact,
)

artifact = save_calibration_artifact(
    "calibration_inputs.pt",
    samples,
    provenance=usage,               # a DatasetUsage instance or a mapping
    builder_options={"seq_len": 2048},
)
samples = load_calibration_artifact("calibration_inputs.pt", expected=artifact)
```

**Order and composition stability are semantic.** Dataset-wide observers (see
`wrapq/observers/` and the [WrapQ guide](../../wrapq/README.md)) accumulate
FP64 statistics summed over the whole calibration set and freeze their qparam
grid at the last delivered batch. The runner may also revisit each site once
per collection pass (`CalibrationReport.runtime_passes == 2` for two-step
observers), so every runtime pass must see the complete set. A replay that is
truncated, partially saved, reordered, or quietly repaired can therefore
select a different clipping grid while looking "identical".

For that reason the toolkit is deliberately strict:

- The caller's sample order is preserved verbatim on save — never sorted,
  never deduplicated.
- `load_calibration_artifact` recomputes every per-sample digest and never
  repairs a mismatch: truncation, reordering, in-place mutation, and dtype or
  shape changes all raise `CalibrationArtifactError`, naming the first
  offending index.
- Passing `expected=` (a previously returned `CalibrationArtifact`) also
  compares the combined digest, sample count, and provenance, so the error
  tells you *which* cached set you actually hit.
- Non-finite (NaN/Inf) tensors and unsupported sample value types are rejected
  at save time, naming the sample index and key path.
- `rebatch_calibration_samples` repartitions along the batch axis (dim 0)
  only: each row keeps exactly the same calibration window, the global row
  order is preserved, and by default the final smaller chunk is kept so the
  complete set still replays (`drop_remainder=False`).

Note that the digests detect accidental corruption, truncation, and
reordering; they are not a signature or integrity mechanism — anyone can
recompute them, so they do not protect against deliberate tampering.

Provenance must travel with the artifact: per-sample filtering (for example
PPL-based selection) changes the observer grid, not just staleness, so a saved
set is only meaningful together with its dataset identity. Pass the resolved
`DatasetUsage` instances (or mappings matching `to_config()`) as `provenance`.

The payload is a single `.pt` file written atomically and loaded with
`torch.load(..., weights_only=True)`; the supported sample value types are
`torch.Tensor` (any dtype, including `bfloat16`), mappings, lists, tuples,
`bool`, `int`, `float`, `str`, and `None`.

This is builder-layer only: no `calibration:` config keys exist yet, and
wiring the artifact into a calibration stage is a follow-up change.

## Dataset roles and benchmark safety

Every dataset use must declare a semantic role. Calibration and evaluation may
use different defaults even when they share one physical repository. For
example, VQAv2 uses `train` for calibration and `validation` for evaluation,
while MMLU uses `auxiliary_train` for calibration and `test` for evaluation.

Dataset safety is defined by the centralized policy in `dataset_usage.py`; it is
not inferred from a split name. LLaVA-Bench is therefore evaluation-only even
though its Hugging Face split is named `train`. The formatted COCO Caption2017
source, Video-MME, and MMMU-Pro vision are also evaluation-only until separate
calibration-safe corpora are registered.

The recipe runner validates canonical dataset ID, config, split, and active
evaluation consumers before loading a model or downloading data. It also saves
resolved source provenance into `effective_quantize_config.yaml`. When
`evaluation.selected_tasks` excludes `vqa`, preflight does not normalize or
validate inactive `evaluation.vlm_tasks`. Active evaluation sources still receive
the same role and overlap checks. Deliberately transductive experiments must set:

```yaml
calibration:
  allow_benchmark_overlap: true
```

This override emits a prominent warning, and benchmark results from the produced
checkpoint must not be reported as strictly held out. Gold targets remain
excluded from calibration rendering by default.

Unregistered calibration corpora cannot be checked against TICO's dataset-role
policy and therefore fail by default. Custom text corpora may be enabled only
with an explicit opt-in:

```yaml
calibration:
  dataset: example/custom-corpus
  split: train
  dataset_config: null
  allow_unregistered_dataset: true
```

This option records the source as unverified and emits a warning. It does not add
an adapter or loader for an otherwise unsupported VLM dataset key.

## Adding a new calibration dataset

1. Decide whether the dataset belongs in an existing modality file or a new file.
   Add a new file only when the modality or preprocessing contract is different.
2. Add a function with explicit keyword-only parameters.
3. Return samples in the adapter’s expected input format.
4. Keep random sampling deterministic through a `seed` argument.
5. Avoid downloading or preprocessing more data than requested by `n_samples`.
6. Add or update a config preset under `examples/configs/`.
7. Add a smoke test with a tiny `n_samples` value.

Example:

```python
def build_c4_calibration_inputs(
    *,
    tokenizer: Any,
    cache_dir: str | None,
    n_samples: int,
    seq_len: int,
    seed: int,
    split: str = "train",
) -> list[torch.Tensor]:
    ...
```

Then call it from the relevant adapter:

```python
dataset = calib.get("dataset", "Salesforce/wikitext")
if dataset == "c4":
    return build_c4_calibration_inputs(...)
if dataset == "Salesforce/wikitext":
    return build_wikitext_calibration_inputs(...)
raise ValueError(f"Unsupported calibration dataset for llama: {dataset}")
```

## Synthetic data

Synthetic data is useful for fast smoke tests and wrapper-level integration
tests, but it should not be mixed with real benchmark presets.

Use naming that makes the intent obvious:

```text
synthetic_llm_smoke
synthetic_vlm_smoke
random_tokens
random_image_text_batch
```

When adding synthetic builders, document:

- supported shapes;
- value ranges;
- whether the generated inputs are valid model inputs or only wrapper inputs;
- whether the builder is safe for CPU-only CI.

## Dataset-specific dependencies

Do not add heavy dependencies at module import time unless they are already
required by the package. Prefer local imports inside the builder function:

```python
def build_some_dataset(...):
    from datasets import load_dataset
    ...
```

This keeps unrelated recipes importable even when a dataset dependency is not
installed.

## Caching and download behavior

Always expose `cache_dir` when using Hugging Face datasets or model processors.
Do not hard-code a local developer path.

Good:

```python
load_dataset(name, config, split=split, cache_dir=cache_dir)
```

Bad:

```python
load_dataset("/home/user/private_dataset")
```

## Error handling

Raise clear errors when the calibration request cannot be satisfied:

```python
if token_ids.shape[1] <= seq_len + 1:
    raise ValueError(
        f"Calibration corpus is too short for seq_len={seq_len}. "
        f"token_count={token_ids.shape[1]}"
    )
```

Prefer failing early over silently returning fewer samples than requested.

## Testing checklist

For a new data builder, test:

- `n_samples=1`;
- CPU execution;
- deterministic sampling with the same seed;
- a short sequence length or small image shape;
- helpful error messages for unsupported dataset names or invalid shapes;
- no unnecessary GPU allocation during data loading.
