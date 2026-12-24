# VQAv2 scoring profiles

`vqav2_score.score` computes two metrics from one prediction. It accepts ten
nonblank answer strings, ten answer records with an `answer` field, or a mapping
whose `answer` column holds the ten strings. Repeated responses count separately.
A missing or malformed annotation raises an error with the question ID.

- `exact_match` is the existing TICO match against any answer after TICO
  normalization. One annotator can make this true.
- `vqa_accuracy` follows the [VQA evaluation protocol](https://visualqa.org/evaluation).
  For each possible held-out annotator, count matches among the other nine,
  divide by three, and cap at one. Average the ten scores. With zero, one, two,
  three, or at least four matching responses, the result is 0, 0.3, 0.6, 0.9,
  or 1, respectively. The dataset score averages the question scores.

Both profiles replace newlines and tabs with spaces and strip surrounding
whitespace from the prediction and each human answer.

| Profile | When full normalization applies | Prediction `Two.` against ten `2` responses |
| --- | --- | --- |
| `lmms_v1` (default) | Always | 1 |
| `gt_legacy` | Only if at least two human answers differ after whitespace cleanup | 0 |

Full normalization runs punctuation processing followed by lowercasing,
number mapping, article removal and contraction handling. It preserves
apostrophes, time colons and decimal points. For example, `girl's` stays
`girl's`. The VQAv2 task skips the extra word tokenization performed by
`EvalAIAnswerProcessor.__call__`. A comma between digits triggers removal of
all listed punctuation in the answer. Only `lmms_v1` treats a run of multiple
commas between digits the same way. Keep the profile fixed across a comparison.

## References and verification

- The official [evaluation page source](https://github.com/GT-Vision-Lab/VQA-Website/blob/f41c4861eafd9fd268ac2fb0488d7fb20730782c/evaluation.html)
  specifies averaging over all ten sets of nine annotators and preprocessing
  both machine and human answers.
- [lmms-eval VQAv2](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/b328f2b282eca509fe9f78a15b29748cf48a404a/lmms_eval/tasks/vqav2/utils.py)
  and [EvalAIAnswerProcessor](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/b328f2b282eca509fe9f78a15b29748cf48a404a/lmms_eval/tasks/_task_utils/vqa_eval_metric.py)
  define the default behavior. The upstream task calls its consensus result
  `exact_match`. TICO reserves this name for its original binary metric.
- [GT-Vision-Lab/VQA](https://github.com/GT-Vision-Lab/VQA/blob/a013f0043c1e2cdc995922dfe257f7149aa9af06/PythonEvaluationTools/vqaEvaluation/vqaEval.py)
  defines the conditional profile and provides the contraction table. The
  [BSD notice](https://github.com/GT-Vision-Lab/VQA/blob/a013f0043c1e2cdc995922dfe257f7149aa9af06/license.txt)
  accompanies the table in [vqav2_score.py](vqav2_score.py).

Both profiles were checked against these revisions on synthetic inputs covering
all match counts, contractions, numerals and punctuation. The reference runs
used distinct annotator IDs and Python 3 print syntax for the legacy evaluator.
TICO excludes by index even if two answer records have identical fields. It
stores unrounded fractions. This check covers local scoring only. Public server
equivalence has not been verified.
