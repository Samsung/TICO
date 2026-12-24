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

"""Offline VQAv2 evaluation. No target model, image or Judge is needed to rescore."""

import argparse
import json
from pathlib import Path

from tico.quantization.evaluation.vqav2_compare import compare, judge_run
from tico.quantization.evaluation.vqav2_records import (
    Annotations,
    iter_predictions,
    load_predictions,
    output_run,
    report_predictions,
)
from tico.quantization.evaluation.vqav2_score import PROFILES


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in (
        ("rescore", "Recompute VQA Accuracy and EM from raw predictions."),
        ("judge", "Independently judge one run or import existing judgments."),
        ("compare", "Pair two runs strictly by question ID and report B minus A."),
    ):
        command = commands.add_parser(name, help=description, description=description)
        command.add_argument("a", type=Path, help="Prediction JSONL or JSON array.")
        if name == "compare":
            command.add_argument("b", type=Path)
            command.add_argument(
                "--scope",
                choices=("all", "different_predictions"),
                default="all",
                help="Select which pairs to judge. Both scopes report all EM and VQA scores.",
            )
        command.add_argument(
            "--profile",
            choices=PROFILES,
            help="Override the saved profile for all inputs (default for imports: lmms_v1).",
        )
        command.add_argument(
            "--annotations", type=Path, help="Local annotations joined by question_id."
        )
        command.add_argument("--dataset", help="Dataset ID for imported predictions.")
        command.add_argument("--config", help="Dataset configuration for imports.")
        command.add_argument("--split", help="Dataset split for imports.")
        command.add_argument(
            "--output-dir",
            type=Path,
            help="New result directory (required for judgments).",
        )
        if name != "rescore":
            command.add_argument(
                "--judge-model",
                help="Local Transformers image-text model path or cached model ID.",
            )
            command.add_argument(
                "--revision", help="Immutable Judge checkpoint revision."
            )
            command.add_argument("--device", default="cpu")
            command.add_argument(
                "--images",
                type=Path,
                help="Local question_id, image_id, path manifest JSONL.",
            )
            command.add_argument(
                "--verdicts",
                type=Path,
                help="Import matching judgments from one JSONL.",
            )
    args = parser.parse_args(argv)
    sources = {
        k: getattr(args, k)
        for k in ("profile", "annotations", "dataset", "config", "split")
    }
    if args.command == "rescore":
        summary = report_predictions(
            iter_predictions(args.a, **sources), args.output_dir
        )
    else:
        if args.annotations is not None:
            sources["annotations"] = Annotations(args.annotations)
        a = load_predictions(args.a, **sources)
        b = load_predictions(args.b, **sources) if args.command == "compare" else None
        judge = None
        if args.judge_model or args.verdicts:
            from tico.quantization.evaluation.vqav2_judge import Judge

            if not args.output_dir:
                parser.error("Provide --output-dir to record judgments.")
            judge = Judge(
                model=args.judge_model,
                revision=args.revision,
                images=args.images,
                verdicts=args.verdicts,
                device=args.device,
            )
        elif args.command == "judge" or args.images or args.revision:
            parser.error("Provide --judge-model or --verdicts.")
        with output_run(args.output_dir, "judgments.jsonl" if judge else None) as (
            emit,
            summary,
        ):
            if b is None:
                assert judge is not None
                summary.update(judge_run(a, judge=judge, emit=emit))
            else:
                summary.update(compare(a, b, judge=judge, scope=args.scope, emit=emit))
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
