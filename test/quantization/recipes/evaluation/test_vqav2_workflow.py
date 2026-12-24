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

"""CPU integration coverage from adapter generation through offline comparison."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

try:
    from quantization.recipes.optional_dependency_stubs import (
        install_optional_dependency_stubs,
    )
except ModuleNotFoundError:
    from test.quantization.recipes.optional_dependency_stubs import (
        install_optional_dependency_stubs,
    )

install_optional_dependency_stubs()

from tico.quantization.evaluation import vlm_eval_utils as utils
from tico.quantization.evaluation.vqav2_judge import judgment_record
from tico.quantization.evaluation.vqav2_records import load_predictions, read_jsonl, Row
from tico.quantization.examples import evaluate
from tico.quantization.examples.vqav2 import main
from tico.quantization.recipes.adapters.gemma4 import Gemma4Adapter
from tico.quantization.recipes.adapters.qwen3_vl import Qwen3VLAdapter
from tico.quantization.recipes.context import RecipeContext
from tico.quantization.recipes.evaluation import vlm


def _examples():
    for i, (answer, kind) in enumerate(
        [
            ("yes", "yes/no"),
            ("sofa", "other"),
            ("2", "number"),
            ("red", "other"),
            ("cat", None),
        ],
        1,
    ):
        yield {
            "image": object(),
            "image_id": max(2, i),
            "question_id": i,
            "question": f"Question {i}?",
            "answer_type": kind,
            "question_type": "what",
            "answers": {"answer": [answer] * 9 + ["no" if i == 1 else answer]},
            "hf_token": "never-serialize",
        }


class _Processor:
    def __init__(self, predictions):
        self.tokenizer = self
        self.predictions = iter(predictions)
        self.prompts: list[str] = []

    def apply_chat_template(self, messages, **kwargs):
        text = messages[0]["content"][1]["text"]
        self.prompts.append(text)
        return text

    def __call__(self, **kwargs):
        return {"input_ids": torch.tensor([[3, 4, 5]])}

    def decode(self, ids, **kwargs):
        return next(self.predictions)


class _Model:
    def __init__(self):
        self.config = SimpleNamespace(use_cache=False, max_position_embeddings=128)
        self.generation_config = SimpleNamespace(use_cache=False, eos_token_id=None)
        self.calls = 0

    def generate(self, input_ids, *, max_new_tokens, do_sample):
        self.calls += 1
        self.generation_config.eos_token_id = None if self.calls == 3 else [0]
        ids = [1] * max_new_tokens
        if self.calls == 1:
            ids[-1] = 0
        elif self.calls >= 4:
            ids = [1, 0]
        return torch.cat((input_ids, torch.tensor([ids])), dim=1)


def _cli(*args):
    with redirect_stdout(io.StringIO()) as stream:
        main(list(map(str, args)))
    return json.loads(stream.getvalue())


class Vqav2WorkflowTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def _jsonl(self, name, *rows):
        path = self.root / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return path

    def _generate(
        self, adapter, directory, predictions, *, reverse=False, prompt="tico"
    ):
        config = {
            "model": {"name_or_path": "fake", "hf_token": "never-serialize"},
            "evaluation": {
                "enabled": True,
                "selected_tasks": ["vqa"],
                "vlm_tasks": ["vqav2"],
                "n_samples": 5,
                "vqav2": {"output_dir": str(directory), "prompt_mode": prompt},
            },
            "runtime": {"show_progress": False},
        }
        ctx = RecipeContext(cfg=config, adapter=adapter)
        ctx.model = model = _Model()
        ctx.processor = processor = _Processor(predictions)
        ctx.device = torch.device("cpu")
        ctx.artifacts["evaluation_checkpoint"] = "quant.pt" if reverse else None
        rows = reversed(list(_examples())) if reverse else _examples()
        with (
            patch.object(
                vlm, "get_dataset", return_value=(rows, utils.get_item_vqav2)
            ) as dataset,
            redirect_stdout(io.StringIO()) as stdout,
        ):
            adapter.evaluate(ctx)
        self.assertIn("VQA Accuracy=", stdout.getvalue())
        self.assertIn("EM=", stdout.getvalue())
        self.assertNotIn("pred_norm:", stdout.getvalue())
        dataset.assert_called_once_with("vqav2", role="evaluation", n=5)
        self.assertEqual(model.calls, 5)
        self.assertTrue(model.generation_config.use_cache)
        expected = (
            utils.TICO_INSTRUCTION
            if prompt == "tico"
            else "Answer the question using a single word or phrase."
        )
        self.assertTrue(all(p.endswith(expected) for p in processor.prompts))
        path = directory / "predictions.jsonl"
        self.assertNotIn("never-serialize", path.read_text())
        summary = ctx.artifacts["vqa_results"]["vqav2"]
        self.assertEqual(summary, json.loads((directory / "summary.json").read_text()))
        self.assertEqual(_cli("rescore", path), summary)
        return path, summary

    def test_preset_cli_selects_vqa_without_implicit_results_or_judge(self):
        def load_model(adapter, ctx):
            ctx.model = _Model()
            ctx.processor = _Processor(["yes"])
            ctx.device = torch.device("cpu")
            return ctx

        for name in ("gemma4_eval_suite", "gemma4_e4b_eval_suite"):
            directory = self.root / name
            config = Path(evaluate.__file__).parent / "configs" / f"{name}.yaml"
            argv = [
                "evaluate.py",
                "--config",
                str(config),
                "--tasks",
                "vqa",
                "--output-dir",
                str(directory),
                "--no-progress",
                "--device",
                "cpu",
                "--set",
                "evaluation.n_samples=-1",
            ]
            with (
                self.subTest(name=name),
                patch.object(sys, "argv", argv),
                patch.object(evaluate, "set_seed"),
                patch.object(Gemma4Adapter, "load_model", load_model),
                patch.object(
                    vlm,
                    "get_dataset",
                    return_value=([next(_examples())], utils.get_item_vqav2),
                ),
                patch(
                    "tico.quantization.evaluation.vqav2_judge.Judge",
                    side_effect=AssertionError,
                ),
                redirect_stdout(io.StringIO()) as stdout,
            ):
                evaluate.main()
                self.assertIn("validation full_split (lmms_v1)", stdout.getvalue())
                self.assertIn("VQA Accuracy=1.0000  EM=1.0000", stdout.getvalue())
                self.assertEqual(
                    list(directory.iterdir()), [directory / "evaluation_protocol.json"]
                )

    def test_rejects_private_or_mixed_metadata(self):
        path = self.root / "rows.json"
        row = {"question_id": 1, "answers": ["yes"] * 10, "prediction": "yes"}
        for protocol, error in (
            ({"model": {"hf_token": "private"}}, "Private field"),
            ({"image": "encoded"}, "Private field"),
            ({"schema_version": 99}, "Unsupported"),
        ):
            path.write_text(json.dumps([dict(row, protocol=protocol)]))
            with self.assertRaisesRegex(ValueError, error):
                _cli("rescore", path)
        path.write_text(
            json.dumps(
                [row, dict(row, question_id=2, protocol={"profile": "gt_legacy"})]
            )
        )
        with self.assertRaisesRegex(ValueError, "Mixed protocols"):
            _cli("rescore", path)

    def test_generation_to_paired_cli(self):
        a, stats = self._generate(
            Gemma4Adapter(), self.root / "a", ["no", "chair", "2", "blue", "cat"]
        )
        b, other = self._generate(
            Qwen3VLAdapter(),
            self.root / "b",
            ["cat", "red", "Two.", "couch", "yes"],
            reverse=True,
        )
        self.assertEqual(other["protocol"]["checkpoint"], "quant.pt")
        self.assertEqual(stats["protocol"]["dataset"], "lmms-lab/VQAv2-FewShot")
        self.assertEqual(stats["protocol"]["selection"], "first_n")
        self.assertEqual(stats["protocol"]["config"], "full")
        self.assertEqual(stats["protocol"]["split"], "validation")
        self.assertEqual(stats["protocol"]["generation"]["max_seq_len"], 128)
        metrics = stats["overall"]
        self.assertEqual(metrics["mean_generated_tokens"], 52 / 5)
        self.assertEqual(metrics["reached_max_new_tokens_rate"], 3 / 5)
        self.assertEqual(metrics["length_limited_rate_count"], 4)
        self.assertEqual(metrics["length_limited_rate"], 1 / 4)
        self.assertEqual(stats["by_type"]["unknown"]["count"], 1)
        self.assertEqual(stats["by_type"]["yes/no"]["vqa_accuracy"], 0.3)
        self.assertEqual(
            _cli("rescore", b, "--profile", "gt_legacy")["overall"]["vqa_accuracy"], 0.6
        )
        protocol = dict(
            modality="text_only",
            model="fixture",
            revision="1",
            prompt_version="1",
            generation={"do_sample": False},
        )
        verdicts = self.root / "external.jsonl"
        with verdicts.open("w") as file:
            for path in [a, b]:
                for row in read_jsonl(path):
                    if path == b and row["question_id"] == 5:
                        continue
                    correct = path == b or row["question_id"] in (3, 5)
                    file.write(
                        json.dumps(
                            judgment_record(
                                row,
                                protocol,
                                "correct" if correct else "incorrect",
                                "Fixture.",
                            )
                        )
                        + "\n"
                    )
        run = _cli(
            "compare", a, b, "--verdicts", verdicts, "--output-dir", self.root / "all"
        )
        pair = run["overall"]
        for side, vqa, semantic in (("a", 0.46, 0.4), ("b", 0.8, 1.0)):
            self.assertEqual(pair[side]["exact_match"], 0.6)
            self.assertAlmostEqual(pair[side]["vqa_accuracy"], vqa)
            self.assertEqual(pair[side]["semantic_accuracy"], semantic)
        self.assertEqual(run["review"]["em_disagreements"], [3, 4])
        self.assertEqual(pair["em_disagreements"]["count"], 2)
        self.assertEqual(pair["different_predictions"]["count"], 4)
        self.assertEqual(pair["delta"]["semantic_accuracy"], 0.6)
        judgments = self.root / "all" / "judgments.jsonl"
        self.assertEqual(len(list(read_jsonl(judgments))), 9)
        diff = _cli(
            "compare",
            a,
            b,
            "--verdicts",
            judgments,
            "--scope",
            "different_predictions",
            "--output-dir",
            self.root / "diff",
        )["overall"]
        self.assertEqual(
            diff["different_predictions"]["delta"]["semantic_accuracy"], 0.75
        )
        self.assertEqual(diff["delta"]["semantic_accuracy"], 0.6)
        self.assertIsNone(diff["a"]["semantic_accuracy"])
        single = _cli(
            "judge", a, "--verdicts", judgments, "--output-dir", self.root / "one"
        )
        self.assertEqual(single["review"]["em_only"], [1])
        self.assertEqual(single["overall"]["semantic_accuracy"], 0.4)

    def test_raw_prediction_new_prompt_and_no_overwrite(self):
        directory = self.root / "run"
        path, _ = self._generate(
            Gemma4Adapter(), directory, ["  yes\n"] * 5, prompt="lmms"
        )
        row = next(read_jsonl(path))
        self.assertEqual(row["prediction"], "  yes\n")
        self.assertEqual(row["matches"], 9)
        self.assertNotIn("image", row)
        self.assertEqual(row["answers"], ["yes"] * 9 + ["no"])
        self.assertEqual(row["question_type"], "what")
        self.assertTrue(
            utils.build_messages("Q")[0]["content"][1]["text"].endswith(
                utils.TICO_INSTRUCTION
            )
        )
        with self.assertRaises(FileExistsError):
            _cli("rescore", path, "--output-dir", directory)
        with self.assertRaises(FileExistsError):
            self._generate(Gemma4Adapter(), directory, [])
        self.assertEqual(row, next(read_jsonl(path)))

    def test_partial_generation_and_invalid_annotations_do_not_publish(self):
        for index, (error, message) in enumerate(
            (
                (RuntimeError, "failure"),
                (ValueError, "question_id=2"),
                (ValueError, "No VQAv2"),
            )
        ):
            dest = self.root / str(index)
            rows = list(_examples()) if index < 2 else []
            if index == 1:
                rows[1]["answers"] = [{"answer": "sofa"}] * 9 + [{}]
            with (
                patch.object(
                    vlm, "get_dataset", return_value=(rows, utils.get_item_vqav2)
                ),
                patch.object(
                    utils,
                    "generate_answer",
                    side_effect=["yes", RuntimeError("failure")],
                ),
                self.assertRaisesRegex(error, message),
            ):
                vlm.run_vqa_evaluation(
                    eval_cfg={"vlm_tasks": "vqav2", "vqav2": {"output_dir": str(dest)}},
                    model=None,
                    processor=None,
                    device="cpu",
                    n_samples=-1,
                    max_seq_len=None,
                    show_progress=False,
                    verbose=False,
                )
            self.assertEqual(list(dest.iterdir()), [])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            load_predictions(self.root / "predictions.jsonl.partial")

    def test_legacy_tasks_and_selection(self):
        invalid = {
            "enabled": True,
            "vlm_tasks": ["vqav2"],
            "vqav2": {"profile": "typo"},
        }
        with self.assertRaisesRegex(ValueError, "profile"):
            Gemma4Adapter().validate_evaluation_config({"evaluation": invalid})
        inactive = dict(invalid, selected_tasks=["coco"])
        Qwen3VLAdapter().validate_evaluation_config({"evaluation": inactive})
        rows = [{"image": object(), "question": "Q", "answers": ["ok"]}]
        for task, settings in (
            ("textvqa", invalid["vqav2"]),
            ("vqav2", {"enabled": False}),
        ):
            with (
                patch.object(
                    vlm,
                    "get_dataset",
                    return_value=(rows, utils.DATASETS[task]["adapter"]),
                ),
                patch.object(utils, "generate_answer", return_value="ok") as generate,
                redirect_stdout(io.StringIO()) as stdout,
            ):
                result = vlm.run_vqa_evaluation(
                    eval_cfg={"vlm_tasks": [task, task], "vqav2": settings},
                    model=None,
                    processor=None,
                    device="cpu",
                    n_samples=-1,
                    max_seq_len=None,
                    show_progress=False,
                    verbose=False,
                )
            self.assertEqual(generate.call_count, 2)
            self.assertNotIn("diagnostics", generate.call_args.kwargs)
            self.assertEqual(result, {task: (1, 1)})
            self.assertEqual(
                stdout.getvalue(), f"VQA evaluation\n{task}: EM=1.0000  (n=1)\n"
            )

    def test_partial_source_fields_require_a_common_default_in_either_order(self):
        source = {"dataset": "VQAv2", "config": "full", "split": "validation"}
        for field, value in source.items():
            for origin in ("prediction", "annotation"):
                rows: list[Row] = [
                    {"question_id": i, "prediction": "yes"} for i in (1, 2)
                ]
                annotations: list[Row] = [
                    {"question_id": i, "answers": ["yes"] * 10} for i in (1, 2)
                ]
                target = rows if origin == "prediction" else annotations
                target[0]["protocol"] = {field: value}
                path = self._jsonl("labels.jsonl", *annotations)
                for order in (rows, rows[::-1]):
                    last = order[-1]["question_id"]
                    with self.subTest(field=field, origin=origin, last=last):
                        inputs = self._jsonl("answers.jsonl", *order)
                        args = ("rescore", inputs, "--annotations", path)
                        with self.assertRaisesRegex(
                            ValueError, f"Mixed protocols at question_id={last}"
                        ):
                            _cli(*args)
                        result = _cli(*args, "--" + field, value)
                        self.assertEqual(result["protocol"][field], value)
                        self.assertEqual(result["overall"]["count"], 2)

    def test_partial_split_blocks_output_and_judge_in_either_order(self):
        source = {"dataset": "VQAv2", "split": "validation"}
        rows = list(_examples())[:2]
        for row in rows:
            del row["image"], row["hf_token"]
            row.update(prediction="yes", protocol=source)
        complete = self._jsonl("complete.jsonl", *rows)
        rows[1]["protocol"] = {"dataset": "VQAv2"}
        for order in (rows, rows[::-1]):
            partial = self._jsonl("partial.jsonl", *order)
            last = order[-1]["question_id"]
            for command, args in (
                ("rescore", [partial]),
                ("compare", [complete, partial, "--verdicts", self.root / "unused"]),
            ):
                out = self.root / f"{command}-{last}"
                with (
                    self.subTest(command=command, last=last),
                    patch("tico.quantization.evaluation.vqav2_judge.Judge") as judge,
                    self.assertRaisesRegex(
                        ValueError, f"Mixed protocols at question_id={last}"
                    ),
                ):
                    _cli(command, *args, "--output-dir", out)
                judge.assert_not_called()
                self.assertFalse(list(out.glob("*")))

    def test_source_is_combined_by_question_before_comparing_protocols(self):
        first = {"question_id": 1, "answer": "yes", "protocol": {"split": "validation"}}
        second = {"question_id": 2, "answer": "no", "protocol": {"dataset": "VQAv2"}}
        labels = [
            {
                "question_id": 1,
                "answers": ["yes"] * 10,
                "protocol": {"dataset": "VQAv2"},
            },
            {
                "question_id": 2,
                "answers": ["yes"] * 10,
                "protocol": {"split": "val2014"},
            },
        ]
        annotations = self._jsonl("labels.jsonl", *labels)
        official = self.root / "official.json"
        official.write_text(
            json.dumps(
                {
                    "data_subtype": "val2014",
                    "annotations": [labels[0], dict(labels[1], protocol={})],
                }
            )
        )
        for order, spelling in (
            ((first, second), "validation"),
            ((second, first), "val2014"),
        ):
            inputs = self._jsonl("answers.jsonl", *order)
            for path in (annotations, official):
                with self.subTest(first=order[0]["question_id"], path=path):
                    result = _cli("rescore", inputs, "--annotations", path)
                    self.assertEqual(result["protocol"]["dataset"], "VQAv2")
                    self.assertEqual(result["protocol"]["split"], spelling)
                    self.assertEqual(result["overall"]["count"], 2)
                    self.assertEqual(result["overall"]["vqa_accuracy"], 0.5)

    def test_uniformly_unknown_source_can_be_null_or_omitted(self):
        source = {"dataset": None, "config": None, "split": None}
        first = {"question_id": 1, "answer": "yes", "answers": ["yes"] * 10}
        second = dict(first, question_id=2, protocol=source)
        for order in ((first, second), (second, first)):
            with self.subTest(first=order[0]["question_id"]):
                result = _cli("rescore", self._jsonl("answers.jsonl", *order))
                self.assertEqual(result["overall"]["count"], 2)
                for field in source:
                    self.assertIsNone(result["protocol"].get(field))

    def test_official_annotation_split_and_import_options(self):
        path = self.root / "answers.json"
        labels = self.root / "official.json"
        path.write_text(json.dumps([{"question_id": 1, "answer": "yes"}]))
        annotation = {"question_id": 1, "answers": ["yes"] * 10}
        official = {
            "data_type": "mscoco",
            "data_subtype": "train2014",
            "annotations": [annotation],
        }
        labels.write_text(json.dumps(official))
        args = ("rescore", path, "--annotations", labels, "--dataset", "VQAv2")
        for split in ("train2014", "train"):
            with self.subTest(split=split):
                result = _cli(*args, "--split", split)
                self.assertEqual(result["overall"]["vqa_accuracy"], 1.0)
                self.assertEqual(result["protocol"]["dataset"], "VQAv2")
                self.assertEqual(result["protocol"]["split"], "train2014")
        with self.assertRaisesRegex(
            ValueError, "split.*official.json.*train2014.*val2014"
        ):
            _cli(*args, "--split", "val2014")
        annotation["protocol"] = {"split": "validation"}
        labels.write_text(json.dumps(official))
        with self.assertRaisesRegex(
            ValueError, "split.*question_id=1.*train2014.*validation"
        ):
            _cli(*args)

    def test_annotation_protocol_only_supplies_matching_source_fields(self):
        path = self.root / "answers.jsonl"
        labels = self.root / "labels.jsonl"
        prediction = {
            "question_id": 1,
            "prediction": "yes",
            "protocol": {"split": "validation"},
        }
        path.write_text(json.dumps(prediction) + "\n")
        source = {"dataset": "VQAv2", "config": "full", "split": "val2014"}
        label = {"question_id": 1, "answers": ["yes"] * 10}
        labels.write_text(
            json.dumps(
                dict(label, protocol=dict(source, model="other", profile="gt_legacy"))
            )
            + "\n"
            + json.dumps(dict(label, question_id=2, protocol={"split": "train"}))
        )
        args = ("rescore", path, "--annotations", labels)
        protocol = _cli(*args, "--split", "val2014")["protocol"]
        self.assertEqual(protocol["split"], "validation")
        self.assertEqual(protocol["dataset"], "VQAv2")
        self.assertEqual(protocol["config"], "full")
        self.assertEqual(protocol["profile"], "lmms_v1")
        self.assertNotIn("model", protocol)
        for field, value in (("dataset", "different"), ("config", "small")):
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(
                    ValueError, f"{field}.*question_id=1.*{value}.*{source[field]}"
                ),
            ):
                _cli(*args, "--" + field, value)
        labels.write_text(json.dumps(label))
        supplemented = _cli(*args, "--dataset", "VQAv2", "--config", "full")
        self.assertEqual(supplemented["protocol"], protocol)

    def test_second_run_source_checked_before_judge_with_one_annotation_read(self):
        a, b = self.root / "a.jsonl", self.root / "b.jsonl"
        labels = self.root / "labels.jsonl"
        label = {
            "question_id": 1,
            "answers": ["yes"] * 10,
            "protocol": {"split": "train"},
        }
        labels.write_text(json.dumps(label))
        a.write_text(json.dumps({"question_id": 1, "answer": "yes"}))
        b.write_text(
            json.dumps(
                {"question_id": 1, "answer": "no", "protocol": {"split": "val2014"}}
            )
        )
        out = self.root / "comparison"
        with (
            patch(
                "tico.quantization.evaluation.vqav2_records.read_jsonl",
                wraps=read_jsonl,
            ) as read,
            patch("tico.quantization.evaluation.vqav2_judge.Judge") as judge,
            self.assertRaisesRegex(ValueError, "split.*question_id=1.*train.*val2014"),
        ):
            _cli(
                "compare",
                a,
                b,
                "--annotations",
                labels,
                "--verdicts",
                self.root / "unused",
                "--output-dir",
                out,
            )
        self.assertEqual(
            [call.args[0] for call in read.call_args_list].count(labels), 1
        )
        judge.assert_not_called()
        self.assertFalse(out.exists())

    def test_late_annotation_conflict_blocks_publication_and_judge(self):
        path = self.root / "answers.jsonl"
        labels = self.root / "labels.jsonl"
        with path.open("w") as predictions, labels.open("w") as annotations:
            for qid, split in ((1, "validation"), (2, "train2014")):
                row = {"question_id": qid, "protocol": {"split": "validation"}}
                print(json.dumps(dict(row, prediction="yes")), file=predictions)
                label = dict(row, answers=["yes"] * 10, protocol={"split": split})
                print(json.dumps(label), file=annotations)
        for command in ("rescore", "judge"):
            out = self.root / command
            options = ["--verdicts", self.root / "unused"] if command == "judge" else []
            with (
                self.subTest(command=command),
                patch("tico.quantization.evaluation.vqav2_judge.Judge") as judge,
                self.assertRaisesRegex(
                    ValueError, "split.*question_id=2.*validation.*train2014"
                ),
            ):
                _cli(
                    command,
                    path,
                    "--annotations",
                    labels,
                    "--output-dir",
                    out,
                    *options,
                )
            judge.assert_not_called()
            self.assertFalse(list(out.glob("*")))

    def test_join_image_ids_use_comparison_keys_only(self):
        path = self.root / "answers.json"
        labels = self.root / "labels.json"
        for image_id, annotated in (
            (17, "17"),
            ("17", 17),
            (17, "18"),
            (17, "017"),
            (1, True),
            (17, ""),
        ):
            with self.subTest(image_id=image_id, annotated=annotated):
                row = {"question_id": 1, "image_id": image_id, "answer": "yes"}
                label = {
                    "question_id": "1",
                    "image_id": annotated,
                    "answers": ["yes"] * 10,
                }
                path.write_text(json.dumps([row]))
                labels.write_text(json.dumps([label]))
                if annotated in (17, "17"):
                    result = load_predictions(path, annotations=labels)["1"]
                    self.assertEqual(result["image_id"], image_id)
                else:
                    with self.assertRaisesRegex(ValueError, "image_id.*question_id=1"):
                        load_predictions(path, annotations=labels)

    def test_import_join_and_recompute(self):
        path = self.root / "answers.json"
        labels = self.root / "labels.json"
        path.write_text(
            json.dumps(
                [
                    {
                        "question_id": 2,
                        "answer": "chair",
                        "exact_match": True,
                        "vqa_accuracy": 1,
                    },
                    {"question_id": 1, "prediction": "yes"},
                ]
            )
        )
        ann = [
            {"question_id": 1, "answers": ["yes"] * 10},
            {"question_id": 2, "answers": ["sofa"] * 10},
        ]
        labels.write_text(json.dumps({"annotations": ann}))
        with (
            patch.object(utils, "generate_answer", side_effect=AssertionError),
            patch.object(torch, "load", side_effect=AssertionError),
        ):
            summary = _cli(
                "rescore",
                path,
                "--annotations",
                labels,
                "--output-dir",
                self.root / "out",
            )
        self.assertEqual(summary["overall"]["exact_match"], 0.5)
        self.assertEqual(summary["overall"]["vqa_accuracy"], 0.5)
        self.assertIsNone(summary["overall"]["mean_generated_tokens"])
        self.assertEqual(summary["overall"]["mean_generated_tokens_count"], 0)
        row = next(read_jsonl(self.root / "out" / "predictions.jsonl"))
        self.assertIsNone(row["image_id"])
        self.assertFalse(row["exact_match"])
        self.assertEqual(row["vqa_accuracy"], 0)
        for bad, message in ((ann[:1], "question_id=2"), (ann + ann, "Duplicate")):
            labels.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, message):
                load_predictions(path, annotations=labels)
        path.write_text(json.dumps([dict(ann[0], prediction="yes")] * 2))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            load_predictions(path)
