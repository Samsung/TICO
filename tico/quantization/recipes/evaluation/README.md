# Evaluation Helpers Developer Guide

`recipes/evaluation/` contains reusable evaluation helpers used by
`examples/evaluate.py`, optional evaluation inside `examples/quantize.py`, and
debug workflows.

Evaluation helpers are kept outside examples so that metrics can be shared
across FP models, fake-quant models, checkpoint evaluation, and regression tests.

See the [recipe developer guide](../README.md) for the adapter/helper boundaries.

## Related evaluation guides

- [Evaluation CLI](../../examples/README.md#evaluate): run configured tasks on an
  FP model or a saved checkpoint.
- [Evaluation configuration](../../examples/configs/README.md#evaluation): select
  tasks and configure benchmark-specific settings.
- [VQAv2 generation and paired evaluation](#vqav2-generation-and-paired-evaluation)
- [MMMU-Pro protocol and diagnostics](mmmu_pro.md): prompt modes, parsing, and
  per-sample comparison.
- [LLaVA-Bench judge workflow](../../examples/README.md#llava-bench-judge-evaluation):
  generate and compare FP/Quant answers with a judge.
- [PyTorch/Circle output comparison API](../../evaluation/README.md): compare a
  PyTorch module with a `CircleModel` on a selected backend using output metrics.
  This is a separate API from the recipe benchmark helpers described here.

## Standard quality protocol: FP eager vs Quant eager

LLaMA, Qwen3-VL, and Gemma4 use the same eager evaluation policy through
`eager.py`. The standard score measures the quality change after quantization.
Static graph parity, target NPU latency, memory, and throughput are separate
measurements with their own deployment profiles.

The three sequence settings have independent owners:

| Setting | Meaning | Default when omitted or null |
|---|---|---|
| `calibration.seq_len` | Calibration input budget | The calibration data builder's existing default |
| `evaluation.max_seq_len` | Common eager evaluation context budget | The source model's recorded native context |
| `export.max_seq_len` | Static prefill/decode capacity | `min(2048, model context)` |

Calibration never rewrites `config.max_position_embeddings`, the VLM text
configuration, or RoPE scaling. Eager quantized wrappers construct masks and
position embeddings for the actual request. LLaMA and Qwen3-VL do not allocate
native-context square masks at construction. Gemma4 retains bounded export
templates but builds full/sliding-window eager masks independently, including
the offsets of sliding KV caches.

Standard quality evaluation always uses eager execution; no execution selector
is required. An `npu_export` quantization profile can still run eagerly, and
evaluation does not change its fused weights, arithmetic, observer placement,
or qparams. Static/NPU measurements use separate deployment workflows.

`evaluation.use_cache` defaults to `true` for all three adapters and controls
the inference default on both the model and generation configuration. A
task implementation can still explicitly disable unused cache for a scoring
forward. `evaluation.videomme.use_cache` remains an optional **results-cache
directory**, not the KV-cache setting.

Benchmark data must never update quantization statistics. Evaluation rejects
wrappers still in calibration mode or forced into the static export path.
Convert and save the calibrated model before using it as the Quant baseline.

### Compare the same protocol

Use one evaluation config for the FP and Quant runs, with the same model and
processor, task selection, dataset/split, sample selection, chat template,
few-shot count, image/video preprocessing, generation budget, stopping rules,
seed, and dtype. Change only the checkpoint and output directory:

```bash
python -m tico.quantization.examples.evaluate \
  --config tico/quantization/examples/configs/qwen3_vl_eval_suite.yaml \
  --tasks mmmu,ppl \
  --output-dir ./out/comparison/fp

python -m tico.quantization.examples.evaluate \
  --config tico/quantization/examples/configs/qwen3_vl_eval_suite.yaml \
  --tasks mmmu,ppl \
  --checkpoint ./out/qwen3_vl_quantized/quantized_model.pt \
  --output-dir ./out/comparison/quant
```

The same command pattern applies to `llama_eval_suite.yaml` (for example,
`--tasks lm_eval`) and `gemma4_eval_suite.yaml`. `evaluate.py` never runs the
quantization pipeline in the config. The saved checkpoint must correspond to
the configured model/tokenizer/processor.

Gemma4 uses native HF preprocessing for ordinary FP/Quant eager evaluation,
independently of `export.vision.profile`. The adapter installs compact vision
before FP evaluation; quantized checkpoints use the same universal compact
computation. For compaction parity against original padded HF execution, load
the reference directly through Transformers outside the adapter. Compare that
reference against FP compact/native, then FP compact/native against Quant
compact/native for quantization. Explicit fixed deployment preprocessing needs
a separate FP/Quant comparison. `evaluation_protocol.json` records native
preprocessing for ordinary recipe runs.

VQAv2, COCO, LLaVA-Bench, MMMU and Video-MME retain existing benchmark policies.
Explicit LLaVA resize options remain independent settings. Ordered image/frame
compaction retains visual-token and placeholder order, MMMU retains its original
multi-image skip policy, and Video-MME retains its native 70-token per-frame
budget and derived frame cap. Text-only benchmarks are unchanged. See the
[Gemma4 accuracy protocol and commands](../export/gemma4_artifacts.md#evaluation-and-reproducible-accuracy-comparisons).

`--output-dir` controls the protocol record. Existing task-specific output and
results-cache paths remain explicit task settings. When evaluating LLaVA-Bench,
use separate candidate-answer/review/summary paths for FP and Quant, or enable
its `regenerate` option (enabled in the standard VLM evaluation presets). Do
not reuse FP candidate answers or an lmms results
cache as a Quant measurement.

Use an explicit common context cap when the native context is too expensive,
for example `--set evaluation.max_seq_len=8192` in **both** commands. Changing
this cap defines a different evaluation protocol; it does not change
calibration length or static artifact shapes. Report the cap with the score.
For VLM generation the budget includes visual/prompt tokens and the reserved
generation tokens. Video preprocessing uses this evaluation budget for FP and
Quant alike, never a quantized wrapper's static template capacity.

PPL windows can be configured separately with
`evaluation.perplexity.max_seq_len` for LLaMA or `evaluation.ppl.max_seq_len`
for VLMs. They default to the common evaluation context and must not exceed
it. The VLM evaluation-suite presets explicitly keep a 2048-token PPL window
with stride 512 while leaving generation tasks at native context. LLaMA
supports `evaluation.perplexity.stride`; omission retains its existing
non-overlapping window behavior. VLM `ppl.stride`, Gemma4's `chat-prefix` PPL,
and the existing task-specific prompt/scoring protocols are preserved. Scores
with different PPL windows, strides, or prompt modes are not the same protocol.

MMLU and HellaSwag score raw text through `lm_eval`, without the chat template.
The Gemma4 tokenizer adds BOS only through its chat template, so the Gemma4
adapter passes `prepend_bos=True` and these two targets prepend the BOS token
themselves. Other adapters keep the tokenizer's own behavior. Gemma4 MMLU and
HellaSwag scores measured before this change used BOS-less prompts and are not
the same protocol.

Raw-text PPL preserves a tokenizer's padding mask. Padding, targets without a
valid preceding token, and targets already scored in an overlapping window do
not contribute to NLL. A corpus with no valid next-token targets is rejected
explicitly. The offline CPU regression uses a local tokenizer and in-memory
text with actual HF and frozen WrapQ models; its random-model PPL values verify
the scoring loop and do not measure pretrained quality:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest \
  test.quantization.recipes.evaluation.test_cpu_evaluation
```

### Protocol record and checkpoint migration

Set `evaluation.output_dir`, or use `evaluate.py --output-dir`, to save
`evaluation_protocol.json`. The adapters also expose the same dictionary as
`ctx.artifacts["evaluation_protocol"]`. It records the execution purpose,
resolved context and independent calibration/export settings, cache policy,
configured/parameter dtypes, checkpoint path, tokenizer/processor identity and
chat-template digest, evaluation settings, and installed evaluator versions.
It is a record of the protocol prepared for execution, not a metrics file or
proof that a benchmark completed. Use separate directories for FP and Quant.

Older checkpoints may have a calibration-clamped positional configuration.
The evaluator retains the source model's native context before replacing it
with a checkpoint and rejects a requested/default context beyond the
checkpoint's recorded capacity. Regenerate such a checkpoint with this version,
or apply the same explicit smaller evaluation cap to FP and Quant. Editing a
checkpoint's capacity field is not a migration: it cannot establish that its
original positional semantics were preserved.

### Deployment validation

Keep small synthetic prefill/decode, RoPE/mask, padding, and KV-cache parity
tests alongside the eager quality evaluation. Choose static text capacity,
vision shape/frame profile, batch size, and cache policy when a deployment use
case is selected, then use the existing staged export/runtime workflows.
Export validation and fake-quant reference parity do not establish target NPU
latency or bit-exact integer execution. Benchmark those on the selected target
runtime separately; no external benchmark package changes are needed for the
eager protocol.

## VQAv2 generation and paired evaluation

Use the same predictions for consensus scoring, legacy exact match and
optional independent semantic review. All commands below run from the
repository root. See the [configuration reference](../../examples/configs/README.md#evaluationvqav2),
[scoring rules and upstream versions](../../evaluation/vqav2_scoring.md)
and [image and verdict formats](../../evaluation/vqav2_judge.md).

### Generate once per model

Both Gemma4 evaluation suites enable `vqa_accuracy` and `exact_match`.
Select only `vqa` to exclude the other benchmarks in these suites. The
following Bash commands use the same split, prefix, prompt, context budget,
cache policy, seed and greedy 16-token decoding for all three runs. Keep each
model's native processor. Replace the checkpoint path with a matching frozen
E2B checkpoint. Use fresh run names on repeat evaluations.

```bash
configs=tico/quantization/examples/configs
run_vqav2() {
  local suite="$1" run="$2"
  shift 2
  python -m tico.quantization.examples.evaluate \
    --config "$configs/$suite.yaml" --tasks vqa \
    --set 'evaluation.vlm_tasks=[vqav2]' --set evaluation.n_samples=1000 \
    --set evaluation.max_seq_len=8192 --set evaluation.use_cache=true \
    --set evaluation.vqav2.prompt_mode=tico \
    --output-dir "out/$run/protocol" \
    --set "evaluation.vqav2.output_dir=out/$run/results" "$@"
}
run_vqav2 gemma4_eval_suite e2b-fp
run_vqav2 gemma4_e4b_eval_suite e4b-fp
run_vqav2 gemma4_eval_suite e2b-quant --checkpoint ./out/e2b/quantized_model.pt
```

The first 1,000 questions of `lmms-lab/VQAv2-FewShot`, config `full`,
split `validation`, are a prefix sample. Use `evaluation.n_samples=-1`
for the full split. The loader still validates the evaluation role.
`evaluation_protocol.json` records setup and can exist after a failed run.
The separate results directory contains `predictions.jsonl` and `summary.json`.
TICO reserves a new directory, writes temporary files, and publishes the
prediction file only after the stream and summary finish. A failed run may
leave an empty directory. Never use a `.partial` file as input.

Each line of schema 1 includes a shared `protocol` (model, checkpoint, source,
selection, instruction, generation and scoring settings), IDs, question,
answer and question types, all ten raw answers, raw decoded `prediction`,
both scores, normalized candidate and references, number of matches and
generation diagnostics. Keep the JSONL intact when copying it. Only the
first pass needs a target model. Full-split generation and JSONL rescoring
stream the samples. Comparison indexes the two files by question ID in memory.

Read `overall` and `by_type` in the summary or in
`ctx.artifacts["vqa_results"]["vqav2"]`. Each group reports count, mean
metrics, whitespace-delimited word count and observed token count. Diagnostics
read EOS IDs from the model running `generate`, including the model inside
`PTQWrapper`, and count through the first EOS. A final EOS at the cap
counts toward `reached_max_new_tokens_rate` and contributes
zero to `length_limited_rate`. Unknown stop conditions are omitted from the
latter. Each diagnostic's `_count` is its denominator. Missing types use
`unknown` alongside `yes/no`, `number` and `other`. Empty groups have null means.

### Rescore on CPU

```bash
vqa=tico.quantization.examples.vqav2
a=out/e2b-fp/results/predictions.jsonl
b=out/e4b-fp/results/predictions.jsonl
q=out/e2b-quant/results/predictions.jsonl
python -m "$vqa" rescore "$a"
python -m "$vqa" rescore "$a" --profile gt_legacy --output-dir out/e2b-legacy
python -m "$vqa" compare "$a" "$q" --output-dir out/fp-vs-quant
```

Rescoring always recomputes both metrics from raw answers. It needs no
checkpoint, processor, network, images or Judge. It uses the recorded profile
when present and defaults to `lmms_v1` for imports. Use an explicit
`--profile lmms_v1` on a comparison to rescore both inputs consistently.
Changing the prompt is a new generation experiment. For example, run
`run_vqav2 gemma4_eval_suite e2b-lmms --set evaluation.vqav2.prompt_mode=lmms`.
Changing a scoring profile never changes the prompt or regenerates an answer.

### Import old predictions

A minimal self-contained JSONL row has `question_id`, a string `prediction`
(or `answer`) and `answers` with ten responses. For ID-only predictions
such as `{"question_id":105,"answer":"blue"}`, supply a local annotation
file. JSONL, a `.json` array and a `.json` object with an `annotations` array
are supported. A larger annotation set is fine. Every prediction must match
a unique annotation. This example also adds the question text from the
separate official questions file for later comparison and judging.

```bash
python - <<'PY'
import json
from pathlib import Path

from tico.quantization.evaluation.vqav2_records import id_key

def read_file(name):
    return json.loads(Path(name).read_text(encoding="utf-8"))

questions = read_file("v2_OpenEnded_mscoco_val2014_questions.json")["questions"]
by_id = {id_key(q["question_id"]): q for q in questions}
assert len(by_id) == len(questions)
labels = read_file("v2_mscoco_val2014_annotations.json")
source = {"split": labels["data_subtype"]}
with open("labels.jsonl", "x", encoding="utf-8") as dst:
    for ann in labels["annotations"]:
        q = by_id[id_key(ann["question_id"])]
        assert id_key(q["image_id"], "image_id") == id_key(ann["image_id"], "image_id")
        print(json.dumps(dict(ann, question=q["question"], protocol=source)), file=dst)
PY
python -m tico.quantization.examples.vqav2 rescore predictions.json \
  --annotations labels.jsonl --dataset VQAv2 --split val2014 --output-dir out/imported
```

Use `--dataset`, `--config` and `--split` to supply known missing fields.
Each import checks these values against the prediction protocol, the official
annotation file's `data_subtype` (split) and each matched annotation's source
fields. The official `data_type` identifies the image collection. Imports and
comparisons accept `train` and `train2014` as aliases, and likewise
`validation` and `val2014`. Reports retain the recorded prediction split.
Only file headers and CLI options provide defaults across questions. After
each prediction is joined with its annotation, each source field must be
known for every question or unknown for every question. Rescoring treats
omitted and null source fields as unknown.
Conflicting sources stop the run before judging or publishing results.

Missing images, labels, IDs, generation details and diagnostics
cannot be reconstructed from aggregate scores or logs without
IDs. Raw annotations suffice for rescoring. Paired comparison and review also
need question text and image IDs. Keep credentials out of all input metadata.

### Judge and compare

Use a [trusted local image manifest and a pinned local Judge](../../evaluation/vqav2_judge.md).
The manifest maps each question ID to its image ID and original file. Use
the shell variables from the rescoring example. The following commands
show single-run judging, image-based external import, and both paired scopes.

```bash
judge=(--judge-model ./judge-snapshot --revision snapshot-1 --device cpu --images images.jsonl)
python -m "$vqa" judge "$a" "${judge[@]}" --output-dir out/e2b-review
python -m "$vqa" judge "$a" --images images.jsonl \
  --verdicts external.jsonl --output-dir out/e2b-external
python -m "$vqa" compare "$a" "$b" --scope all "${judge[@]}" \
  --verdicts out/e2b-review/judgments.jsonl --output-dir out/e2b-vs-e4b
python -m "$vqa" compare "$a" "$q" --scope different_predictions "${judge[@]}" \
  --output-dir out/fp-vs-quant-review
```

`compare` without Judge options computes both lexical metrics for every
question. It requires matching dataset, config, split, scoring profile,
question IDs, questions, image IDs, answer types and answer frequencies.
Annotation joins and paired comparisons match integer IDs to their exact
string representation. For example, `17` matches `"17"` and differs from
`"017"`. Saved predictions retain the original ID types.
Input order can differ. It reports both protocols and `protocol_differences`.
Review prompt, generation, model and processor differences before interpreting
a change. `em_pairs` and `semantic_pairs` give both correct, A only, B only
and neither. An independent Judge can accept both answers.

- `all` judges each unique candidate once per question. Identical raw strings
  share a decision. `semantic_accuracy` is the fraction correct, including
  ambiguous decisions in the denominator. It is null for an incomplete group.
  `semantic_accuracy_valid` reports the fraction among valid decisions only.
  Check `valid`, `ambiguous`, `failed`, `skipped` and `coverage` (valid / count).
- `different_predictions` skips only byte-for-byte equal decoded answers.
  Even a difference in whitespace counts. Absolute semantic accuracy is
  unavailable where identical answers were skipped. The signed **B minus A**
  semantic delta sums correct indicators for B minus those for A over differing
  pairs, divided by the **entire** group size. Identical answers contribute
  zero. If all strings match, the delta is zero without Judge calls. A failed
  judgment on any differing pair makes that group's delta null.
- `overall.different_predictions` uses its own smaller denominator.
  `overall.em_disagreements` describes only pairs where EM decisions differ.
  It cannot establish an overall semantic ranking. The same breakdown applies
  per type. Multiply fractional deltas by 100 for percentage points.
- Find question IDs under `review`, including `em_only` and `judge_only` for
  each run. Inspect their text and labels in the predictions and the reasons
  in `judgments.jsonl`. Text-only imports remain a distinct protocol.

### Five-question example without models

Run the end-to-end regression with
`python -m unittest test.quantization.recipes.evaluation.test_vqav2_workflow`.
To inspect the files yourself, run the following synthetic example from a
fresh directory in an editable TICO environment. The fixed text-only verdicts
exercise the import path and say nothing about real model quality.

```bash
python - <<'PY'
import json
from pathlib import Path
from tico.quantization.evaluation.vqav2_judge import judgment_record

protocol = dict(modality="text_only", model="fixture", revision="1",
                prompt_version="fixture-1", generation={"do_sample": False})
labels, a, b, reviews = [], [], [], []
for i, (gold, left, right, ok) in enumerate([
    ("yes", "no", "yes", False),
    ("sofa", "chair", "couch", False),
    ("2", "2", "Two.", True),
    ("red", "blue", "red", False),
    ("cat", "cat", "cat", True),
], 1):
    row = dict(question_id=i, image_id=max(i, 2), question=f"Q{i}?",
               answers=[gold] * 9 + ["no" if i == 1 else gold],
               answer_type=["yes/no", "other", "number", "other", None][i - 1])
    labels.append(row)
    a.append(dict(question_id=i, prediction=left))
    b.append(dict(question_id=i, answer=right))
    for text, correct in {left: ok, right: True}.items():
        reviews.append(judgment_record(dict(row, prediction=text), protocol,
                       "correct" if correct else "incorrect", "Fixed fixture."))
for name, rows in [("a", a), ("b", b[::-1]), ("labels", labels), ("reviews", reviews)]:
    with Path(name + ".jsonl").open("x") as f:
        for row in rows:
            print(json.dumps(row), file=f)
PY
vqa=tico.quantization.examples.vqav2
python -m "$vqa" rescore a.jsonl --annotations labels.jsonl
for scope in all different_predictions; do
  python -m "$vqa" compare a.jsonl b.jsonl --annotations labels.jsonl \
    --dataset fixture --split validation --verdicts reviews.jsonl \
    --scope "$scope" --output-dir "$scope"
done
```

| Full set | A | B | B − A |
|---|---:|---:|---:|
| Exact match | 60% | 60% | 0 pp |
| VQA Accuracy | 46% | 80% | +34 pp |
| Semantic accuracy | 40% | 100% | +60 pp |

Four predictions differ. Their semantic delta is **+75 pp** (3/4).
The full delta is **+60 pp** (3/5). Only IDs 3 and 4 differ under EM,
which misses the changes on IDs 1 and 2.

## Responsibilities

Evaluation helpers should:

- run benchmark-specific evaluation loops;
- compute and print metrics;
- hide benchmark-specific adapters or dataset plumbing;
- return structured results when practical.

Evaluation helpers should not:

- load the main model from Hugging Face;
- decide which model family is being evaluated;
- run quantization stages;
- save quantized model artifacts;
- parse CLI arguments directly.

The model adapter decides **which** evaluation helpers to call. The helper
decides **how** to evaluate a task.

## Top-level target selection

`recipes/evaluation/selection.py` defines the common selection contract used by
all model adapters and dataset preflight. Both use the same selector validation
and diagnostics.

The [target-selection configuration reference](../../examples/configs/README.md#selecting-top-level-evaluation-targets)
owns `evaluation.selected_tasks` values, precedence, and supported target names.
The `evaluate.py --tasks` option populates this field; adapters resolve each
selected target's benchmark details from its existing configuration section.

Each adapter declares `evaluation_targets`. A selected name that is not in that
registry must fail before model loading. Do not add aliases for config key names
or legacy spellings.

## Current layout

```text
recipes/evaluation/
├── README.md
├── mmmu_pro.md           # MMMU-Pro protocol and diagnostics
├── eager.py              # common eager policy and protocol metadata
├── selection.py          # top-level target parsing and allow-list helpers
├── llm.py                # perplexity and text-only LM benchmark helpers
├── cached_nll.py         # fixed-chunk NLL with prefill and cached decode
├── vlm.py                # VQA / COCO-style VLM benchmark helpers
├── llava_bench_judge.py   # judge-based LLaVA-Bench evaluator wrapper
├── llava_bench.py         # shared llava_bench target selection and mode routing
├── mmlu.py               # MMLU wrapper helpers
├── mmmu.py               # MMMU-Pro target routing
├── video_mme.py          # Video-MME wrapper helpers
└── hellaswag.py          # HellaSwag wrapper helpers
```

The split is by benchmark/input type, not by model name.

These target-level entry points are exceptions to "the adapter decides which
helper to call", so that a shared selection policy is edited once rather than
once per model family:

- `llava_bench.py`: `evaluation.llava_bench` accepts a mapping, boolean, or
  null and routes to either the judge evaluator or the legacy COCO-style
  evaluator. VLM adapters call `run_llava_bench_evaluation()` at their
  LLaVA-Bench position.
- `vlm.py`: `run_vqa_evaluation()` decides whether the `vqa` target runs,
  normalizes and validates `evaluation.vlm_tasks`, and calls
  `evaluate_vqa_tasks()` plus `print_vqa_results()`. VLM adapters call it at
  their VQA position with the already-resolved evaluation arguments.
- `mmmu.py`: `run_mmmu_evaluation()` selects the `mmmu` target, normalizes its
  subject sentinel, and translates recipe settings into evaluator arguments.
  VLM adapters call it at their MMMU position; adapter preflight still validates
  the selected dataset before evaluation.

## Result conventions

Prefer returning structured values in addition to printing readable summaries.

Examples:

```python
float                         # perplexity
dict[str, tuple[int, int]]    # task -> (correct, total)
dict[str, float]              # metric -> score
```

Printing is acceptable for user-facing examples, but the returned value should
remain useful for tests.

## Function shape

Use explicit keyword-only arguments:

```python
def evaluate_perplexity(
    *,
    model: Any,
    tokenizer: Any,
    device: str,
    cache_dir: str | None,
    max_seq_len: int,
    dataset_name: str = "Salesforce/wikitext",
    dataset_config: str = "wikitext-2-raw-v1",
    split: str = "test",
) -> float:
    ...
```

This avoids coupling the evaluation helper to the full recipe config. The
adapter should translate config fields into function arguments.

## Adding a new benchmark

1. Decide whether the benchmark belongs in an existing file or a new file.
2. Write a helper with explicit keyword-only arguments.
3. Keep dataset loading and benchmark adapters inside the helper.
4. Return structured results.
5. Add a compact print helper if the metric table is non-trivial.
6. Call the helper from the relevant model adapter’s `evaluate()` method.
7. Add config fields under the `evaluation:` section.
8. Add a smoke test with a tiny sample count.

Example config section:

```yaml
evaluation:
  enabled: true
  hellaswag:
    enabled: true
    n_samples: 32
```

Example adapter call:

```python
from tico.quantization.recipes.evaluation.selection import (
    get_mapping_evaluation_config,
    should_run_mapping_evaluation,
)

if should_run_mapping_evaluation(eval_cfg, "hellaswag"):
    hellaswag_cfg = get_mapping_evaluation_config(eval_cfg, "hellaswag")
    results = evaluate_hellaswag(
        model=ctx.model,
        tokenizer=ctx.tokenizer,
        device=str(ctx.device),
        n_samples=int(hellaswag_cfg.get("n_samples", -1)),
        max_seq_len=max_seq_len,
    )
```

## Config naming rules

Use task names that match common benchmark names:

```text
perplexity
lm_eval_tasks
vlm_tasks
coco
mmlu
hellaswag
arc
gsm8k
```

Avoid model-family names inside benchmark keys. The adapter already knows the
model family.

Good:

```yaml
evaluation:
  mmlu:
    enabled: true
```

Bad:

```yaml
evaluation:
  qwen3_vl_mmlu:
    enabled: true
```

## Side effects and logging

Evaluation helpers may print compact metric summaries. They should not print
large model outputs, full prompts, or dataset examples by default.

For verbose inspection, add an explicit argument:

```python
verbose: bool = False
```

## Device and dtype

Evaluation helpers should not move the full model between devices unless the
function contract explicitly says so. The adapter or caller owns model placement.

It is fine to move batches or tokenized inputs to `device` inside the helper.

## Dealing with external benchmark packages

Some benchmarks require optional packages. Keep those imports local and fail with
a clear message:

```python
def evaluate_some_task(*args, **kwargs):
    try:
        import some_benchmark
    except ImportError as exc:
        raise RuntimeError(
            "some_benchmark is required for evaluation.some_task. "
            "Install the optional evaluation dependencies."
        ) from exc
```

This keeps basic quantization recipes importable without all benchmark
dependencies installed.

## Testing checklist

For a new evaluation helper, test:

- `n_samples=1` or the smallest supported sample count;
- CPU execution when possible;
- checkpoint evaluation through `examples/evaluate.py`;
- optional evaluation through `examples/quantize.py`;
- clear behavior when the benchmark dependency is missing;
- structured results that can be asserted in tests.
