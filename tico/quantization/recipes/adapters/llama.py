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

from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from tico.quantization import calibrate, CalibrationReport
from tico.quantization.config.builders import build_llm_ptq_config
from tico.quantization.recipes.adapters.base import ModelAdapter
from tico.quantization.recipes.config import stage_name_matches
from tico.quantization.recipes.context import RecipeContext
from tico.quantization.recipes.data.llm import build_wikitext_calibration_inputs
from tico.quantization.recipes.evaluation.eager import prepare_eager_evaluation
from tico.quantization.recipes.evaluation.llm import (
    evaluate_lm_tasks,
    evaluate_perplexity,
)
from tico.quantization.recipes.evaluation.selection import should_run_evaluation
from tico.quantization.recipes.export.checkpoint import save_checkpoint
from tico.quantization.recipes.export.circle import (
    export_full_circle,
    resolve_compile_config,
)
from tico.quantization.recipes.export.llama import (
    export_llama_bundle,
    export_llama_per_layer,
)
from tico.quantization.recipes.override_policies import (
    COMMON_LINEAR_MODULES,
    ComponentQuantTargetInfo,
    QuantTargetResolverContext,
)
from tico.quantization.recipes.sequence_length import (
    model_context_length,
    resolve_export_max_seq_len,
    resolve_ppl_max_seq_len,
)
from tico.quantization.recipes.utils import (
    get_attr_path,
    quant_spec_from_config,
    quant_specs_equivalent,
    torch_dtype_from_name,
)


def _weights_share_storage(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Return True if two weight tensors share the exact same storage slice."""
    if left is right:
        return True

    if not isinstance(left, torch.Tensor) or not isinstance(right, torch.Tensor):
        return False

    if left.device != right.device:
        return False

    if left.device.type == "meta" or right.device.type == "meta":
        return False

    if left.numel() == 0 or right.numel() == 0:
        return False

    return (
        left.untyped_storage().data_ptr() == right.untyped_storage().data_ptr()
        and left.storage_offset() == right.storage_offset()
        and tuple(left.shape) == tuple(right.shape)
        and tuple(left.stride()) == tuple(right.stride())
    )


def has_tied_input_output_embeddings(model: torch.nn.Module) -> bool:
    """Return True if the input embedding and LM head weights are tied."""
    get_input_embeddings = getattr(model, "get_input_embeddings", None)
    get_output_embeddings = getattr(model, "get_output_embeddings", None)

    if not callable(get_input_embeddings) or not callable(get_output_embeddings):
        return False

    input_embeddings = get_input_embeddings()
    output_embeddings = get_output_embeddings()

    if input_embeddings is None or output_embeddings is None:
        return False

    input_weight = getattr(input_embeddings, "weight", None)
    output_weight = getattr(output_embeddings, "weight", None)

    if input_weight is None or output_weight is None:
        return False

    return _weights_share_storage(input_weight, output_weight)


def _resolve_lm_head_weight(stage_cfg: Mapping[str, Any]) -> Any:
    """Resolve the LM head weight spec using the embedding spec as its default."""
    return stage_cfg.get("lm_head_weight", stage_cfg.get("embedding_weight"))


def _resolve_embedding_weight(stage_cfg: Mapping[str, Any]) -> Any:
    """Resolve the optional input embedding weight spec."""
    return stage_cfg.get("embedding_weight")


def validate_tied_embedding_weight_specs(
    model: torch.nn.Module,
    embedding_weight: Any,
    lm_head_weight: Any,
) -> None:
    """
    Reject different embedding and LM head weight specs for tied weights.

    Args:
        model: Model whose input embedding and output projection are inspected.
        embedding_weight: QuantSpec-like value requested for input embeddings.
        lm_head_weight: QuantSpec-like value requested for lm_head weights.

    Raises:
        ValueError: If the model ties input embedding and LM head weights while
            their requested quantization specs differ.
    """
    if embedding_weight is None or lm_head_weight is None:
        return

    if quant_specs_equivalent(embedding_weight, lm_head_weight):
        return

    if not has_tied_input_output_embeddings(model):
        return

    raise ValueError(
        "Cannot use different quantization specs for tied input embedding and "
        "lm_head weights. Set both options to the same value or use a model with untied "
        "input/output embeddings."
    )


class LlamaAdapter(ModelAdapter):
    family = "llama"
    # forward_calibration() runs one model() call per calibration entry, in
    # order (each call is captured as one batch by the GPTQ catcher).
    preserves_calibration_replay = True
    evaluation_targets = frozenset({"lm_eval", "ppl"})
    evaluation_target_requirements = {"lm_eval": "lm_eval_tasks"}

    def _ptq_decode_calibration_steps(self, cfg: Mapping[str, Any]) -> int:
        calib = cfg.get("calibration", {})
        if not isinstance(calib, Mapping):
            calib = {}
        decode_steps = int(calib.get("decode_steps", 0))

        for stage in cfg.get("pipeline", []):
            if not isinstance(stage, Mapping):
                continue
            if stage_name_matches(stage.get("name"), "ptq") and stage.get(
                "enabled", True
            ):
                return int(stage.get("decode_calibration_steps", decode_steps))

        return decode_steps

    def load_model(self, ctx: RecipeContext) -> RecipeContext:
        cfg = ctx.cfg
        model_cfg = cfg.get("model", {})
        runtime_cfg = cfg.get("runtime", {})

        ctx.device = torch.device(
            runtime_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        )
        ctx.dtype = torch_dtype_from_name(runtime_cfg.get("dtype", "float32"))

        name = model_cfg["name_or_path"]
        trust_remote_code = bool(model_cfg.get("trust_remote_code", False))
        hf_token = model_cfg.get("hf_token")
        cache_dir = model_cfg.get("cache_dir")
        device_map = runtime_cfg.get("device_map")
        if device_map is None:
            device_map = "balanced" if ctx.device.type != "cpu" else "cpu"

        ctx.tokenizer = AutoTokenizer.from_pretrained(
            name,
            trust_remote_code=trust_remote_code,
            token=hf_token,
            cache_dir=cache_dir,
            legacy=False,
        )
        if ctx.tokenizer.pad_token_id is None:
            ctx.tokenizer.pad_token = ctx.tokenizer.eos_token

        ctx.model = AutoModelForCausalLM.from_pretrained(
            name,
            dtype=ctx.dtype,
            trust_remote_code=trust_remote_code,
            token=hf_token,
            cache_dir=cache_dir,
            device_map=device_map,
        ).eval()

        ctx.artifacts["pretrained_context_length"] = model_context_length(ctx.model)
        return ctx

    def requires_calibration_inputs(self, cfg: Mapping[str, Any]) -> bool:
        """Export builds shape examples independently of calibration samples."""
        return False

    def build_calibration_inputs(self, ctx: RecipeContext) -> list[torch.Tensor]:
        cfg = ctx.cfg
        calib = cfg.get("calibration", {})
        runtime = cfg.get("runtime", {})
        requested_length = calib.get("seq_len")
        seq_len = int(
            ctx.model.config.max_position_embeddings
            if requested_length is None
            else requested_length
        )
        if seq_len <= 0:
            raise ValueError("calibration.seq_len must be positive.")
        if self._ptq_decode_calibration_steps(cfg) < 0:
            raise ValueError("ptq.decode_calibration_steps must be nonnegative.")

        return build_wikitext_calibration_inputs(
            tokenizer=ctx.tokenizer,
            cache_dir=ctx.cfg.get("model", {}).get("cache_dir"),
            n_samples=int(calib.get("n_samples", 128)),
            seq_len=seq_len,
            seed=int(runtime.get("seed", 42)),
            device=ctx.device,
            dataset_name=calib.get("dataset", "Salesforce/wikitext"),
            dataset_config=calib.get("dataset_config", "wikitext-2-raw-v1"),
            split=calib.get("split", "train"),
            allow_benchmark_overlap=bool(calib.get("allow_benchmark_overlap", False)),
            allow_unregistered_dataset=bool(
                calib.get("allow_unregistered_dataset", False)
            ),
        )

    def forward_calibration(
        self,
        ctx: RecipeContext,
        model: torch.nn.Module,
        calibration_inputs: Sequence[Any],
        *,
        desc: str,
    ) -> None:
        show_progress = bool(ctx.cfg.get("runtime", {}).get("show_progress", True))
        iterator = tqdm.tqdm(calibration_inputs, desc=desc, disable=not show_progress)
        model.eval()
        with torch.no_grad():
            for inp in iterator:
                model(inp.to(ctx.device))

    def calibrate_prepared_model(
        self,
        ctx: RecipeContext,
        prepared_model: torch.nn.Module,
        stage_cfg: Mapping[str, Any],
    ) -> CalibrationReport:
        decode_steps = int(
            stage_cfg.get(
                "decode_calibration_steps",
                ctx.cfg.get("calibration", {}).get("decode_steps", 0),
            )
        )
        if decode_steps < 0:
            raise ValueError("ptq.decode_calibration_steps must be nonnegative.")
        show_progress = bool(ctx.cfg.get("runtime", {}).get("show_progress", True))
        prepared_model.eval()
        iterator = None

        def data_factory():
            nonlocal iterator
            if iterator is not None:
                iterator.close()
            iterator = tqdm.tqdm(
                ctx.calibration_inputs,
                desc="PTQ calibration",
                disable=not show_progress,
            )
            return iter(iterator)

        def forward_fn(prepared, inp):
            inp = inp.to(ctx.device)
            if decode_steps <= 0:
                # Cache outputs exercise the persistent storage observers
                # even when optional decode activation calibration is off.
                prepared(inp, use_cache=True)
                return

            # Reserve dataset tokens for connected teacher-forced decode;
            # calibration never expands the configured sample token budget.
            steps = min(decode_steps, max(inp.shape[-1] - 1, 0))
            prompt_len = inp.shape[-1] - steps
            outputs = prepared(
                input_ids=inp[:, :prompt_len], use_cache=True, return_dict=True
            )
            past_key_values = outputs.past_key_values
            for token_index in range(prompt_len, inp.shape[-1]):
                outputs = prepared(
                    input_ids=inp[:, token_index : token_index + 1],
                    past_key_values=past_key_values,
                    use_cache=True,
                    return_dict=True,
                )
                past_key_values = outputs.past_key_values

        try:
            return calibrate(
                prepared_model, data_factory=data_factory, forward_fn=forward_fn
            )
        finally:
            if iterator is not None:
                iterator.close()

    def build_ptq_config(self, ctx: RecipeContext, stage_cfg: Mapping[str, Any]):
        num_hidden_layers = len(ctx.model.model.layers)
        profile = stage_cfg.get(
            "profile", ctx.cfg.get("model_args", {}).get("profile", "npu_export")
        )
        spin_rotation_weight = (
            stage_cfg.get("spin_rotation_weight")
            if _is_stage_enabled(ctx.cfg, "spinquant")
            else None
        )
        embedding_weight = _resolve_embedding_weight(stage_cfg)
        lm_head_weight = _resolve_lm_head_weight(stage_cfg)
        validate_tied_embedding_weight_specs(
            ctx.model,
            embedding_weight,
            lm_head_weight,
        )

        return build_llm_ptq_config(
            model_type="llama",
            num_hidden_layers=num_hidden_layers,
            activation=quant_spec_from_config(stage_cfg.get("activation", "int16")),
            linear_weight=quant_spec_from_config(stage_cfg.get("linear_weight")),
            embedding_weight=quant_spec_from_config(embedding_weight),
            lm_head_weight=quant_spec_from_config(lm_head_weight),
            spin_rotation_weight=quant_spec_from_config(spin_rotation_weight),
            norm=quant_spec_from_config(stage_cfg.get("norm")),
            norm_weight=quant_spec_from_config(stage_cfg.get("norm_weight")),
            strict_wrap=bool(stage_cfg.get("strict_wrap", True)),
            profile=profile,
        )

    def build_quant_target_context(self, model: Any) -> QuantTargetResolverContext:
        """Declare the ``model.layers`` text component for selector overrides."""
        num_layers = len(
            get_attr_path(model, ("model", "layers"), context="llama layers")
        )
        return QuantTargetResolverContext(
            components={
                "text": ComponentQuantTargetInfo(
                    name="text",
                    layer_path_prefixes=(("model", "layers"),),
                    num_layers=num_layers,
                    op_aliases={"linear": COMMON_LINEAR_MODULES},
                )
            }
        )

    def evaluate(self, ctx: RecipeContext) -> None:
        eval_cfg = ctx.cfg.get("evaluation", {})
        if not eval_cfg.get("enabled", False):
            return

        self.validate_evaluation_config(ctx.cfg)
        max_seq_len = prepare_eager_evaluation(ctx)

        raw_ppl_cfg = eval_cfg.get("perplexity")
        if should_run_evaluation(
            eval_cfg,
            "ppl",
            default_enabled=bool(raw_ppl_cfg),
        ):
            if isinstance(raw_ppl_cfg, Mapping):
                ppl_cfg = raw_ppl_cfg
            elif raw_ppl_cfg is None or isinstance(raw_ppl_cfg, bool):
                ppl_cfg = {}
            else:
                raise TypeError(
                    "evaluation.perplexity must be a mapping, boolean, or null."
                )

            ppl = evaluate_perplexity(
                model=ctx.model,
                tokenizer=ctx.tokenizer,
                device=str(ctx.device),
                cache_dir=ctx.cfg.get("model", {}).get("cache_dir"),
                max_seq_len=resolve_ppl_max_seq_len(
                    ppl_cfg, evaluation_max_seq_len=max_seq_len
                ),
                stride=ppl_cfg.get("stride"),
                dataset_name=ppl_cfg.get("dataset", "Salesforce/wikitext"),
                dataset_config=ppl_cfg.get(
                    "dataset_config",
                    "wikitext-2-raw-v1",
                ),
                split=ppl_cfg.get("split", "test"),
            )
            print("\n┌── Perplexity ─────────────────────────────")
            print(f"│ {ppl:8.2f}")
            print("└───────────────────────────────────────────")

        tasks = eval_cfg.get("lm_eval_tasks")
        if should_run_evaluation(
            eval_cfg,
            "lm_eval",
            default_enabled=bool(tasks),
        ):
            if not isinstance(tasks, str) or not tasks.strip():
                raise ValueError(
                    "evaluation.lm_eval_tasks must be a non-empty "
                    "comma-separated string when lm_eval runs."
                )

            print("\n=== lm-eval ===")
            evaluate_lm_tasks(
                model=ctx.model,
                tokenizer=ctx.tokenizer,
                tasks=tasks,
                max_seq_len=max_seq_len,
            )

    def export(self, ctx: RecipeContext) -> None:
        export_cfg = ctx.cfg.get("export", {})
        if not export_cfg.get("enabled", False):
            return

        output_dir = Path(export_cfg.get("output_dir", "./out/llama"))
        artifacts = set(export_cfg.get("artifacts", []))

        if "ptq_checkpoint" in artifacts or "checkpoint" in artifacts:
            save_checkpoint(ctx.model, output_dir)

        if not artifacts.intersection(
            {"circle_full", "circle_per_layer", "circle_bundle"}
        ):
            return

        profile = _find_ptq_profile(ctx.cfg)
        if profile != "npu_export":
            raise ValueError(
                "Circle export for LLaMA is restricted to profile='npu_export'. "
                f"Current profile={profile!r}."
            )

        max_seq_len = resolve_export_max_seq_len(ctx)

        if "circle_full" in artifacts:
            export_full_circle(
                model=ctx.model,
                example_input=torch.zeros((1, max_seq_len), dtype=torch.long),
                output_dir=output_dir,
                name="model.q.circle",
                strict=bool(export_cfg.get("strict", False)),
                max_seq_len=max_seq_len,
                config=resolve_compile_config(export_cfg),
            )

        if "circle_bundle" in artifacts:
            ctx.artifacts["circle_bundle"] = export_llama_bundle(
                q_model=ctx.model,
                max_seq_len=max_seq_len,
                output_dir=output_dir,
                tokenizer=ctx.tokenizer,
                append_prefill_buckets=export_cfg.get("append_prefill_buckets"),
                compile_config=resolve_compile_config(export_cfg),
            )
        elif "circle_per_layer" in artifacts:
            export_llama_per_layer(
                q_model=ctx.model,
                max_seq_len=max_seq_len,
                output_dir=output_dir,
                prefill_decode=bool(export_cfg.get("prefill_decode", False)),
                append_prefill_buckets=export_cfg.get("append_prefill_buckets"),
                compile_config=resolve_compile_config(export_cfg),
            )


def _find_ptq_profile(cfg: dict[str, Any]) -> str:
    for stage in cfg.get("pipeline", []):
        if stage_name_matches(stage.get("name"), "ptq"):
            return str(
                stage.get(
                    "profile", cfg.get("model_args", {}).get("profile", "npu_export")
                )
            )
    return str(cfg.get("model_args", {}).get("profile", "npu_export"))


def _is_stage_enabled(cfg: dict[str, Any], stage_name: str) -> bool:
    for stage in cfg.get("pipeline", []):
        if stage_name_matches(stage.get("name"), stage_name):
            return bool(stage.get("enabled", True))
    return False
