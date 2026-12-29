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

import json
from pathlib import Path
from typing import Any, Mapping

import torch

from tico.quantization import convert, prepare
from tico.quantization.algorithm.gptq.quantizer import GPTQQuantizer
from tico.quantization.algorithm.gptq.utils import SensitivityCalibrator
from tico.quantization.config.base import BaseConfig
from tico.quantization.config.gptq import GPTQConfig, UniversalGPTQConfig
from tico.quantization.public_interface import QUANTIZER_ATTRIBUTE_NAME
from tico.quantization.recipes.context import RecipeContext
from tico.quantization.recipes.data.dataset_config import (
    DEFAULT_CALIBRATION_DATASET,
    DEFAULT_CALIBRATION_N_SAMPLES,
    DEFAULT_CALIBRATION_SEED,
    normalize_mixed_dataset_config,
    validate_text_calibration_format,
)
from tico.quantization.recipes.stages.base import Stage
from tico.quantization.recipes.stages.gptq_compression import (
    parse_compression_config,
    preflight_compression,
    resolve_compressed_replay,
)
from tico.quantization.recipes.utils import filter_dataclass_kwargs, stage_payload


class GPTQStage(Stage):
    name = "gptq"
    requires_calibration_inputs = True

    _SENSITIVITY_MODES = {"compute", "load", "save", "cache"}

    @staticmethod
    def _is_smse_mode(payload: Mapping[str, Any]) -> bool:
        """Return True when the GPTQ stage should use sensitivity-aware MSE."""
        return payload.get("mse") in {"smse", "smse_for_gptq"}

    @classmethod
    def _sensitivity_mode_and_path(
        cls,
        payload: Mapping[str, Any],
    ) -> tuple[str, Path | None]:
        """Resolve the sensitivity cache mode and path from stage configuration."""
        raw_cfg = payload.get("sensitivity")
        if raw_cfg is None:
            return "compute", None

        if not isinstance(raw_cfg, Mapping):
            raise TypeError(
                "GPTQ sensitivity config must be a mapping with `mode` and `path`."
            )

        mode = str(raw_cfg.get("mode", "compute")).lower()
        if mode not in cls._SENSITIVITY_MODES:
            supported = ", ".join(sorted(cls._SENSITIVITY_MODES))
            raise ValueError(
                f"Unsupported GPTQ sensitivity mode {mode!r}. "
                f"Supported modes: {supported}."
            )

        raw_path = raw_cfg.get("path")
        if mode == "compute":
            if raw_path is not None:
                raise ValueError(
                    "GPTQ sensitivity mode 'compute' does not use "
                    "`sensitivity.path`. Use mode 'save', 'load', or 'cache' when "
                    "a path is needed."
                )
            return mode, None

        if raw_path is None or str(raw_path).strip() == "":
            raise ValueError(
                f"GPTQ sensitivity mode {mode!r} requires `sensitivity.path`."
            )

        return mode, Path(raw_path)

    @staticmethod
    def _load_sensitivity(path: Path) -> dict[str, torch.Tensor]:
        """Load sensitivity tensors from disk."""
        if not path.exists():
            raise FileNotFoundError(f"GPTQ sensitivity file does not exist: {path}")

        print(f"Loading GPTQ sensitivity information from {path.resolve()}")
        sensitivity = torch.load(path, map_location="cpu")
        if not isinstance(sensitivity, dict):
            raise TypeError(
                f"GPTQ sensitivity file must contain a dict. got {type(sensitivity)}"
            )
        return sensitivity

    @staticmethod
    def _save_sensitivity(path: Path, sensitivity: dict[str, torch.Tensor]) -> None:
        """Save sensitivity tensors to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Saving GPTQ sensitivity information to {path.resolve()}")
        torch.save(sensitivity, path)

    @staticmethod
    def _compute_sensitivity(ctx: RecipeContext) -> dict[str, torch.Tensor]:
        """Compute GPTQ sensitivity tensors from calibration inputs."""
        print("Computing GPTQ sensitivity information …")
        calibrator = SensitivityCalibrator(ctx.require_model(), ctx.calibration_inputs)
        sensitivity = calibrator.compute_sensitivity_info()
        if not isinstance(sensitivity, dict):
            raise TypeError(
                "SensitivityCalibrator.compute_sensitivity_info() must return a dict. "
                f"got {type(sensitivity)}"
            )
        return sensitivity

    @classmethod
    def _sensitivity_contract(cls, ctx: RecipeContext) -> dict[str, Any] | None:
        """Ask the adapter for input semantics before reusing a persistent cache."""
        hook = getattr(ctx.adapter, "get_calibration_contract", None)
        contract = hook(ctx) if callable(hook) else None
        if contract is None:
            return None
        return {
            "version": 1,
            "input_contract": contract,
            "datasets": cls._calibration_dataset_spec(
                ctx.cfg.get("calibration", {}), ctx.cfg.get("runtime", {})
            ),
        }

    @staticmethod
    def _sensitivity_manifest_path(path: Path) -> Path:
        return path.with_name(path.name + ".manifest.json")

    @classmethod
    def _validate_sensitivity_contract(
        cls, path: Path, contract: dict[str, Any] | None
    ) -> None:
        if contract is None:
            return
        manifest = cls._sensitivity_manifest_path(path)
        if not manifest.exists() or json.loads(manifest.read_text()) != contract:
            raise ValueError(
                "GPTQ sensitivity cache has missing or incompatible calibration "
                "input provenance. Recompute with sensitivity.mode=save (or use "
                "a new cache path) for this preprocessing and execution contract."
            )

    @classmethod
    def _save_sensitivity_contract(
        cls, path: Path, contract: dict[str, Any] | None
    ) -> None:
        if contract is not None:
            cls._sensitivity_manifest_path(path).write_text(
                json.dumps(contract, indent=2, sort_keys=True) + "\n"
            )

    @classmethod
    def _resolve_sensitivity(
        cls,
        ctx: RecipeContext,
        payload: Mapping[str, Any],
    ) -> dict[str, torch.Tensor]:
        """Load, compute, save, or cache sensitivity tensors for GPTQ SMSE."""
        mode, path = cls._sensitivity_mode_and_path(payload)

        if mode == "compute":
            return cls._compute_sensitivity(ctx)

        assert path is not None
        contract = cls._sensitivity_contract(ctx)

        if mode == "load":
            cls._validate_sensitivity_contract(path, contract)
            return cls._load_sensitivity(path)

        if mode == "save":
            sensitivity = cls._compute_sensitivity(ctx)
            cls._save_sensitivity(path, sensitivity)
            cls._save_sensitivity_contract(path, contract)
            ctx.artifacts["gptq_sensitivity_path"] = str(path)
            return sensitivity

        if mode == "cache":
            if path.exists():
                cls._validate_sensitivity_contract(path, contract)
                return cls._load_sensitivity(path)

            sensitivity = cls._compute_sensitivity(ctx)
            cls._save_sensitivity(path, sensitivity)
            cls._save_sensitivity_contract(path, contract)
            ctx.artifacts["gptq_sensitivity_path"] = str(path)
            return sensitivity

        raise AssertionError(f"Unhandled sensitivity mode: {mode}")

    @staticmethod
    def _calibration_dataset_spec(
        calibration_cfg: Mapping[str, Any],
        runtime_cfg: Mapping[str, Any] | None = None,
    ) -> str:
        """
        Build a complete, order-preserving provenance spec of the calibration
        datasets.

        Recorded in the FP-inputs cache manifest fingerprint so a warm cache
        is only reused for identical calibration data.  The spec is built from
        the same normalized form the loader produces
        (``normalize_mixed_dataset_config``), so every accepted ``datasets``
        form (string, mapping, sequence) is covered, entry order is
        significant, and split/filter settings are included.  Mirrors
        the defaults of ``build_vlm_calibration_inputs`` (imported from
        ``recipes.data.dataset_config`` so both sides stay in sync).

        The sampling seed is taken from the ``runtime`` section, exactly as
        the adapters and the runner do (``runtime.seed``, int-coerced);
        ``calibration.seed`` has never reached the loader, so it is ignored
        here as well (with a warning).  ``seq_len`` and
        ``allow_benchmark_overlap`` are included because they change the
        calibration inputs; the top-level ``split`` is included only for the
        single-dataset path, mirroring the adapters, which ignore it when
        ``datasets`` is set.  ``allow_unregistered_dataset`` is a guard flag
        with no effect on the data and is deliberately excluded.
        """
        if "seed" in calibration_cfg:
            print(
                "[GPTQ] WARNING: calibration.seed does not reach the "
                "calibration loader; set runtime.seed instead. It is ignored "
                "by the FP-inputs cache fingerprint."
            )
        default_n = calibration_cfg.get("n_samples", DEFAULT_CALIBRATION_N_SAMPLES)
        datasets = calibration_cfg.get("datasets")
        single_dataset = datasets is None
        if single_dataset:
            datasets = calibration_cfg.get("dataset") or DEFAULT_CALIBRATION_DATASET
        normalized = normalize_mixed_dataset_config(datasets, default_n)  # type: ignore[arg-type]
        provenance = {
            # The loader's sampling seed lives in the runtime section
            # (adapters and runner use runtime.seed, int-coerced).
            "seed": int((runtime_cfg or {}).get("seed", DEFAULT_CALIBRATION_SEED)),
            "seq_len": calibration_cfg.get("seq_len"),
            "allow_benchmark_overlap": bool(
                calibration_cfg.get("allow_benchmark_overlap", False)
            ),
            "datasets": [
                {
                    "dataset": name,
                    **{k: v for k, v in entry.items() if v is not None},
                }
                for name, entry in normalized.items()
            ],
        }
        # Top-level split reaches the loader only on the single-dataset path.
        if single_dataset:
            provenance["split"] = calibration_cfg.get("split")
        text_format = validate_text_calibration_format(
            calibration_cfg.get("text_format")
        )
        # An omitted field in historical fingerprints means "raw",
        # independently of the current loader default.
        if text_format != "raw":
            provenance["text_format"] = text_format
        return json.dumps(provenance, sort_keys=True, default=str)

    @classmethod
    def _auto_percdamp_ref_observations(
        cls, calibration_cfg: Mapping[str, Any]
    ) -> int | None:
        """
        Derive the auto-damping observation reference from calibration config:
        ``sum(datasets n_samples) * seq_len``.

        Returns ``None`` when ``seq_len`` is unknown, so the config default
        (auto -> 128 * 2048 fallback) applies instead.
        """
        seq_len = calibration_cfg.get("seq_len")
        if seq_len is None or int(seq_len) <= 0:
            return None

        default_n = calibration_cfg.get("n_samples", DEFAULT_CALIBRATION_N_SAMPLES)
        datasets = calibration_cfg.get("datasets")
        if datasets is None:
            datasets = calibration_cfg.get("dataset") or DEFAULT_CALIBRATION_DATASET
        normalized = normalize_mixed_dataset_config(datasets, default_n)  # type: ignore[arg-type]
        total_samples = sum(int(entry["n_samples"]) for entry in normalized.values())
        return total_samples * int(seq_len)

    def run(self, ctx: RecipeContext, stage_cfg: Mapping[str, Any]) -> RecipeContext:
        payload = stage_payload(stage_cfg)

        # Opt-in calibration-set compression (T11b): replace the GPTQ replay
        # set with weighted K-Means representatives. The section is parsed
        # and validated up front — before the SMSE sensitivity resolution
        # further below — so an invalid or unsupported section fails before
        # any expensive work: sensitivity runs forward and backward passes
        # and may write a sensitivity cache file, and the compressed replay
        # itself must run on the floating-point model, before prepare().
        compression_cfg = payload.pop("compression", None)
        compression_spec = (
            parse_compression_config(compression_cfg)
            if compression_cfg is not None
            else None
        )

        # Select the GPTQ variant. `variant: universal` selects the
        # model-agnostic frontier-based quantizer; the default variant uses
        # the model-family-specific quantizer.
        variant = str(payload.pop("variant", "default")).strip().lower()
        if variant not in {"default", "universal"}:
            raise ValueError(
                f"Unsupported GPTQ variant {variant!r}. "
                "Supported variants: default, universal."
            )
        # Stamp the calibration dataset spec for configs that declare it
        # (e.g. Qwen3VLGPTQConfig): the FP-inputs cache fingerprint compares
        # it on warm runs so a cache built for different calibration data is
        # rejected instead of silently reused. filter_dataclass_kwargs drops
        # the key for config classes without the field.
        if "calibration_dataset_spec" not in payload:
            calibration_cfg = ctx.cfg.get("calibration", {})
            if isinstance(calibration_cfg, Mapping) and calibration_cfg:
                runtime_cfg = ctx.cfg.get("runtime", {})
                payload["calibration_dataset_spec"] = self._calibration_dataset_spec(
                    calibration_cfg,
                    runtime_cfg if isinstance(runtime_cfg, Mapping) else None,
                )

        # Stamp the auto-damping observation reference for configs that
        # declare it (e.g. Qwen3VLGPTQConfig): derived as
        # sum(datasets n_samples) * calibration.seq_len so the per-layer
        # damping policy is normalized to the actual calibration volume.
        # ``0`` (or an omitted key) means "auto"; a positive payload value
        # pins the reference explicitly. filter_dataclass_kwargs drops the
        # key for config classes without the field; when the reference
        # cannot be derived (no calibration spec), the key stays 0/absent
        # and the quantizer falls back to 128 * 2048.
        if not payload.get("auto_percdamp_ref_observations"):
            calibration_cfg = ctx.cfg.get("calibration", {})
            if isinstance(calibration_cfg, Mapping) and calibration_cfg:
                ref_observations = self._auto_percdamp_ref_observations(calibration_cfg)
                if ref_observations is not None:
                    payload["auto_percdamp_ref_observations"] = ref_observations

        # Select the GPTQ config class. The default variant asks the adapter
        # layer for a model-family-specific class (adapters own that choice;
        # see ``resolve_gptq_config_class``) and falls back to the generic
        # GPTQConfig (single decoder stack). The payload is filtered against
        # the selected class so dedicated fields of family-specific or
        # out-of-tree configs survive. The adapters package is imported here
        # rather than at module level so this stage stays importable without
        # the model-family dependencies the built-in adapters pull in.
        if variant == "universal":
            config_cls: type[BaseConfig] = UniversalGPTQConfig
        else:
            from tico.quantization.recipes.adapters import resolve_gptq_config_class

            config_cls = resolve_gptq_config_class(ctx.adapter) or GPTQConfig
        gptq_config = config_cls(**filter_dataclass_kwargs(config_cls, payload))

        # Reject configs whose quantizer cannot apply sample_weights
        # (capability flag; every built-in config subclasses GPTQConfig, so
        # validate() alone cannot be relied on — e.g. the FPI quantizer
        # inherits GPTQConfig.validate() but drops the weight in add_batch)
        # BEFORE the SMSE sensitivity resolution and the feature-collection
        # replay: doomed configs must not pay forward/backward passes, a
        # sensitivity cache write, N collection forwards, clustering and the
        # silhouette scan just to fail afterwards. Configs that carry the
        # knob but drop it in the quantizer are still rejected by validate()
        # below.
        weighted_config: GPTQConfig | None = None
        expected_batches: int | None = None
        if compression_spec is not None:
            if (
                not isinstance(gptq_config, GPTQConfig)
                or not gptq_config.supports_sample_weights
            ):
                raise ValueError(
                    "gptq.compression requires a GPTQ config that "
                    f"supports sample_weights; {gptq_config.name} does "
                    "not apply them."
                )
            # The compressed replay pairs one cluster-size weight with one
            # calibration entry, so the adapter must replay the set with
            # exactly one model forward per entry, in order. Declared via the
            # `preserves_calibration_replay` adapter capability; use getattr
            # so duck-typed adapters (e.g. in tests and out-of-tree fakes)
            # fail loudly instead of crashing on the attribute.
            if not getattr(ctx.adapter, "preserves_calibration_replay", False):
                raise ValueError(
                    "gptq.compression requires an adapter whose "
                    "forward_calibration replays exactly one model forward "
                    "per calibration entry, in order (the adapter capability "
                    f"`preserves_calibration_replay`); "
                    f"{type(ctx.adapter).__name__} does not declare it."
                )
            # The capability is inherited by attribute lookup, so an override
            # of `forward_calibration()` anywhere in the MRO — direct or
            # through intermediate subclasses — silently keeps the nearest
            # ancestor's declaration without honoring its contract, and the
            # captured batch-count verification below cannot observe
            # reordering (the forward count is unchanged). Walk the MRO to
            # the class that actually defines the effective
            # forward_calibration() and require the explicit declaration
            # there, so the replay contract is a conscious decision of the
            # adapter author, not an accident of inheritance.
            defining_cls = next(
                (
                    cls
                    for cls in type(ctx.adapter).__mro__
                    if "forward_calibration" in cls.__dict__
                ),
                None,
            )
            if (
                defining_cls is not None
                and "preserves_calibration_replay" not in defining_cls.__dict__
            ):
                raise ValueError(
                    "gptq.compression requires the adapter class that "
                    "defines forward_calibration() to declare "
                    "`preserves_calibration_replay` explicitly in its own "
                    f"class body; {defining_cls.__name__} defines "
                    "forward_calibration() but only inherits the capability "
                    "declaration, so the one-forward-per-entry contract "
                    "cannot be verified (direct and intermediate overrides "
                    "alike may reorder or post-process the replay entries). "
                    "Declare `preserves_calibration_replay = True` only if "
                    "the override still runs exactly one model forward per "
                    "calibration entry, in order; declare False otherwise."
                )
            # The compressed replay overwrites sample_weights with the raw
            # cluster sizes of the selected representatives, so an explicit
            # user-provided weighting would be silently discarded on the
            # compressed path while the n_clusters >= N no-op path would
            # keep it — the effective calibration objective would depend on
            # k vs N. Reject the combination before any expensive work;
            # supporting weighted input datasets needs a defined interplay
            # with clustering (how per-sample weights steer selection and
            # aggregate into per-cluster mass) and is out of scope here.
            if gptq_config.sample_weights is not None:
                raise ValueError(
                    "gptq.compression cannot be combined with explicit "
                    "sample_weights: the compressed replay replaces them "
                    "with the selected representatives' cluster sizes. "
                    "Drop either the compression section or the "
                    "sample_weights knob."
                )
            # Model-structure-only preflight (no model forward): reject
            # doomed compression configs — e.g. n_clusters: 1 with
            # features: best over several candidate layers — before the
            # SMSE sensitivity resolution below, which runs forward and
            # backward passes and may write a sensitivity cache file.
            # Unreliable-count entries keep the deferred in-replay
            # rejection, which needs the collected feature rows.
            preflight_compression(
                ctx.require_model(), ctx.calibration_inputs, compression_spec
            )

        if self._is_smse_mode(payload):
            sensitivity = self._resolve_sensitivity(ctx, payload)
            # The gating config above was built before the tensors were
            # resolved (the compression gates must run first, so a doomed
            # config cannot pay the forward/backward sensitivity passes), so
            # the constructor could not have carried them. Rebuild the final
            # config from the payload that now carries the resolved tensors:
            # constructor-time propagation then delivers them to ANY config
            # class that declares the field — not only GPTQConfig. The
            # previous isinstance(gptq_config, GPTQConfig)-gated attribute
            # assignment regressed registered BaseConfig subclasses with a
            # sensitivity field: implicit computation left sensitivity=None
            # and load leaked the raw {mode, path} mapping into the final
            # config instead of the resolved tensors (the construction-order
            # behavior of main).
            payload["sensitivity"] = sensitivity
            gptq_config = config_cls(**filter_dataclass_kwargs(config_cls, payload))

        # The rebuild above swapped the instance; rebind the weighted replay
        # target to the final config. The isinstance is statically implied by
        # the compression gates (they rejected non-GPTQConfig classes and
        # dropped-capability classes); it narrows the type here.
        weighted_config = (
            gptq_config
            if compression_spec is not None and isinstance(gptq_config, GPTQConfig)
            else None
        )

        replay_inputs = ctx.calibration_inputs
        if weighted_config is not None and compression_spec is not None:
            compressed = resolve_compressed_replay(
                ctx.require_model(), ctx.calibration_inputs, compression_spec
            )
            if compressed is not None:
                replay_inputs = compressed.inputs
                weighted_config.sample_weights = compressed.sample_weights
                weighted_config.validate()
                expected_batches = len(compressed.sample_weights)

        print(f"Applying {gptq_config.name} …")
        q_model = prepare(ctx.require_model(), gptq_config, inplace=True)

        ctx.adapter.forward_calibration(
            ctx,
            q_model,
            replay_inputs,
            desc="GPTQ calibration",
        )

        if expected_batches is not None:
            # Compression replay-contract verification (after the replay,
            # before the Hessian consumption in convert()): the compressed
            # set was built as one entry per representative with one scalar
            # cluster-size weight per entry, and the adapter declared the
            # order-preserving one-forward-per-entry capability above. So
            # the number of captured batches must equal the weight count:
            # an adapter that merged entries into fewer forwards would
            # misattribute the weights (a merged batch receives only the
            # first scalar weight across all of its rows, because
            # GPTQ.add_batch scales the whole batch input by sqrt(w)), and
            # an adapter that split or replayed extra forwards would leave
            # weights unapplied. Reordering is not observable through the
            # count; it is excluded by the capability declaration instead.
            quantizer = getattr(q_model, QUANTIZER_ATTRIBUTE_NAME, None)
            if not isinstance(quantizer, GPTQQuantizer):
                raise ValueError(
                    "gptq.compression replay verification requires the "
                    "classic GPTQ quantizer; got "
                    f"{type(quantizer).__name__}."
                )
            if quantizer.num_batches != expected_batches:
                raise ValueError(
                    "gptq.compression requires exactly one captured "
                    f"calibration batch per representative: captured "
                    f"{quantizer.num_batches} batches for "
                    f"{expected_batches} weighted representatives. The "
                    "adapter merged, split or dropped replay entries; "
                    "one forward per entry is required so each "
                    "cluster-size weight scales only its own "
                    "representative's rows."
                )

        ctx.model = convert(q_model, inplace=True)
        return ctx
