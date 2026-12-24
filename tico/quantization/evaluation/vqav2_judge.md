# Independent VQAv2 judgments

The optional `judge` and `compare` commands use one question, one image, all
ten human answers and **one** raw candidate per judgment. The local prompt
treats image content and the JSON fields as data. It hides target identity,
checkpoint, scores and competing answers. It asks about semantic equivalence,
contradictions, unsupported claims and visual evidence when annotators
disagree. This is a diagnostic protocol separate from VQA Accuracy.

## Local inputs

Supply a trusted JSONL manifest to `--images`. Each row links a question to
its original image. Use the IDs and files from the evaluation split. Relative
paths resolve against the manifest's directory.

```jsonl
{"question_id":105,"image_id":17,"path":"images/000000000017.jpg"}
{"question_id":106,"image_id":17,"path":"images/000000000017.jpg"}
```

The manifest is the source of truth for this mapping. TICO checks both IDs,
requires readable images, and checks consistent file bytes across questions
that share an image ID. An incorrect mapping in the source manifest itself
can invalidate a result. No filename inference or remote lookup is performed.

For a local run, use a decoder-only Transformers image-text model with a
chat template and matching processor. Supply a local directory with an
immutable snapshot label or a cached model ID with its pinned revision.
Transformers ignores revision for a directory, so change the label if any
local model or processor files change. The loader uses `local_files_only=True`
and disables remote code. It defaults to CPU and the checkpoint dtype.
The `tico_vqav2_v1` prompt uses greedy generation with a 128-token cap.

```bash
python -m tico.quantization.examples.vqav2 judge run/predictions.jsonl \
  --images images.jsonl --judge-model ./judge-snapshot --revision snapshot-1 \
  --device cpu --output-dir reviews

python -m tico.quantization.examples.vqav2 judge run/predictions.jsonl \
  --images images.jsonl --verdicts reviews/judgments.jsonl \
  --output-dir imported-reviews
```

The second command verifies the current input and image bytes without loading
the Judge. To fill gaps and retry failures with the same local Judge, supply
both `--verdicts` and the original model, revision, images and device options.
Use a new result directory each time. All records must share a protocol,
including the recorded Transformers version for local runs.

## External verdicts

Use `judgment_record` **at judgment time**, with the data the external Judge
actually received. Its `row` needs `question_id`, `image_id`, `question`,
`answers` (all ten responses) and `prediction`. The local Judge presents the
raw answers in sorted order, preserving duplicates. Follow this convention
when producing records for import.

```python
import hashlib
import json
from pathlib import Path

from tico.quantization.evaluation.vqav2_judge import judgment_record

protocol = {
    "modality": "image",
    "model": "example-judge",
    "revision": "snapshot-1",
    "prompt_version": "rubric-1",
    "generation": {"do_sample": False, "max_new_tokens": 128},
}

def encode_review(row, image_path, verdict, reason):
    digest = hashlib.sha256(Path(image_path).read_bytes()).hexdigest()
    record = judgment_record(row, protocol, verdict, reason, image_sha256=digest)
    return json.dumps(record, ensure_ascii=False) + "\n"
```

Write one such line per unique `(question_id, prediction)` to a single JSONL
file. Both candidates may have the same verdict. Store only public generation
settings. Use `modality="text_only"` for text-only reviews, omit
`image_sha256` and run without `--images`. These reviews form a distinct
protocol and cannot be combined with image judgments.

Each record carries its `judge_protocol`, raw prediction, IDs, image digest,
and a SHA-256 fingerprint of the protocol and evidence. The fingerprint
detects input changes. It cannot authenticate an external reviewer. Scores
alone or a verdict without its original evidence cannot establish identity.

Each JSON object must have unique keys, including nested objects and keys
whose values agree. A duplicate in a local response produces `parse_error`.
A duplicate in `--verdicts` stops the import and reports the file, line and key.

Only `status="ok"` with a nonempty reason and `correct`, `incorrect` or
`ambiguous` is valid. Missing or stale records and local parse or inference
errors have a null verdict and reduce coverage. An ambiguous answer is a
valid decision and counts in the denominator. Invalid files, mixed protocols,
duplicate verdicts, model loading errors and broken image mappings stop the
run. No text fallback is used.
