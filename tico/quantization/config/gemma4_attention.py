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

from dataclasses import dataclass, fields, replace
from typing import Any, cast, Literal, Mapping, Optional

from tico.quantization.config.ptq import PTQConfig

ExecutionProfile = Literal["reference_eval", "npu_export"]
AttentionLayout = Literal["batched", "unrolled", "sdpa"]
VisionAttentionLayout = Literal["unrolled", "sdpa"]
RopeConvention = Literal["hf", "pre_negated_sin"]

DEFAULT_EXECUTION_PROFILE: ExecutionProfile = "npu_export"
SUPPORTED_EXECUTION_PROFILES: tuple[ExecutionProfile, ...] = (
    "reference_eval",
    "npu_export",
)


@dataclass(frozen=True)
class Gemma4TextAttentionOptions:
    """Execution options for quantized Gemma4 text attention.

    These options describe graph-level implementation choices rather than
    quantization policy. They are resolved from ``PTQConfig.model_args`` so the
    same quantization overrides can be used with either a reference-friendly or
    an NPU-export-friendly attention graph.

    Attributes
    ----------
    layout : AttentionLayout
        ``"batched"`` uses a Hugging Face-like batched GQA graph and is useful
        for reference evaluation. ``"unrolled"`` groups query rows sharing K/V
        in rank-3 QK/PV matmuls and avoids KV-head broadcasting for NPU export.
        ``"sdpa"`` is an opt-in experimental layout that emits the fused
        Circle custom operator ``SDPA`` (``docs/sdpa.md``) from token-major
        Q/K/V. It carries causality and the sliding window as operator
        attributes, so it accepts no additive mask at export; a ``(B, K)``
        bool/uint8 keep mask becomes the operator's ``key_valid`` input. It is
        not part of the canonical ``npu_export`` contract.
    rope : RopeConvention
        ``"hf"`` consumes ordinary sine tables and uses ``[-x2, x1]``.
        ``"pre_negated_sin"`` consumes sine tables with their first half
        negated and uses ``[x2, x1]``. The producer must prepare the tables
        before calibration or export; changing this option requires fresh
        calibration. ``"npu_export"`` defaults to ``"pre_negated_sin"``;
        ``"reference_eval"`` defaults to ``"hf"``. An explicit ``rope``
        override takes precedence over either profile. Direct dataclass
        construction defaults to ``"hf"``; execution-profile policy
        belongs to the presets resolved by
        ``get_gemma4_text_attention_options``.
    prefill_layout : Optional[AttentionLayout]
        Layout used only by the static ``"prefill"`` export adapters. ``None``
        follows ``layout``. ``"sdpa"`` exports the prefill graph with the fused
        ``SDPA`` operator while calibration, eager execution, and the
        ``"decode"`` export keep ``layout``; the prefill graph then takes no
        additive mask input. Only ``None``, ``"sdpa"``, or the value of
        ``layout`` is accepted, because the observers that ``layout``
        calibrates must cover the prefill graph.
    """

    layout: AttentionLayout = "unrolled"
    rope: RopeConvention = "hf"
    prefill_layout: Optional[AttentionLayout] = None

    def export_layout(self, mode: str) -> AttentionLayout:
        """Return the attention layout of the static export graph for ``mode``."""
        if mode == "prefill" and self.prefill_layout is not None:
            return self.prefill_layout
        return self.layout


@dataclass(frozen=True)
class Gemma4VisionAttentionOptions:
    """Execution options for quantized Gemma4 vision attention.

    Attributes
    ----------
    layout : VisionAttentionLayout
        ``"unrolled"`` keeps the QK, mask-add, Softmax, and PV sites explicit
        per key/value head. ``"sdpa"`` is an opt-in experimental layout that
        emits the fused Circle custom operator ``SDPA`` (``docs/sdpa.md``) from
        token-major Q/K/V. Vision attention is bidirectional, so the only mask
        is a ``(B, S)`` keep vector that becomes the operator's ``key_valid``
        input; static export bakes it as a constant.
    """

    layout: VisionAttentionLayout = "unrolled"


_PRESETS: dict[ExecutionProfile, Gemma4TextAttentionOptions] = {
    "reference_eval": Gemma4TextAttentionOptions(layout="batched", rope="hf"),
    "npu_export": Gemma4TextAttentionOptions(layout="unrolled", rope="pre_negated_sin"),
}


def normalize_execution_profile(
    profile: Any,
    *,
    context: str = "profile",
) -> ExecutionProfile:
    """Validate and return a Gemma4 execution profile string.

    Parameters
    ----------
    profile : Any
        User-provided profile value.
    context : str
        Human-readable configuration location used in error messages.

    Returns
    -------
    ExecutionProfile
        The validated execution profile.

    Raises
    ------
    TypeError
        If ``profile`` is not a string.
    ValueError
        If the string is not a supported profile.
    """
    if not isinstance(profile, str):
        raise TypeError(f"{context} must be a string, got {type(profile).__name__}.")
    if profile not in SUPPORTED_EXECUTION_PROFILES:
        raise ValueError(
            f"Unsupported execution profile at {context}: {profile!r}. "
            f"Supported profiles: {list(SUPPORTED_EXECUTION_PROFILES)}."
        )
    return cast(ExecutionProfile, profile)


def get_gemma4_text_attention_options(
    qcfg: Optional[PTQConfig],
) -> Gemma4TextAttentionOptions:
    """Resolve Gemma4 text-attention options from a PTQ configuration.

    The root-level ``model_args["profile"]`` selects the default execution
    profile. ``model_args["attention"]`` may override that profile or individual
    attention fields. The attention override accepts either a profile string or
    a mapping. When omitted, ``"npu_export"`` selects unrolled attention
    with pre-negated sine. An explicit ``attention.rope`` overrides the
    selected profile without changing the layout.

    Examples
    --------
    Select the reference graph for the whole model::

        PTQConfig(model_args={"profile": "reference_eval"})

    Override only the attention layout::

        PTQConfig(
            model_args={
                "profile": "reference_eval",
                "attention": {"layout": "unrolled"},
            }
        )

    Parameters
    ----------
    qcfg : Optional[PTQConfig]
        PTQ configuration associated with the wrapper.

    Returns
    -------
    Gemma4TextAttentionOptions
        Fully resolved and validated attention options.
    """
    if qcfg is None:
        return _PRESETS[DEFAULT_EXECUTION_PROFILE]

    root_profile = normalize_execution_profile(
        qcfg.get_model_arg("profile", DEFAULT_EXECUTION_PROFILE),
        context="PTQConfig.model_args['profile']",
    )

    raw_attention = qcfg.get_model_arg("attention", {})
    if raw_attention is None:
        raw_attention = {}
    if isinstance(raw_attention, str):
        raw_attention = {"profile": raw_attention}
    if not isinstance(raw_attention, Mapping):
        raise TypeError(
            "PTQConfig.model_args['attention'] must be a mapping, a string, or None."
        )

    raw = dict(raw_attention)
    profile = normalize_execution_profile(
        raw.pop("profile", root_profile),
        context="PTQConfig.model_args['attention']['profile']",
    )

    valid_keys = {field.name for field in fields(Gemma4TextAttentionOptions)}
    unknown_keys = sorted(set(raw) - valid_keys)
    if unknown_keys:
        raise ValueError(f"Unknown Gemma4 text attention option(s): {unknown_keys}.")

    options = replace(_PRESETS[profile], **raw)
    _validate_gemma4_text_attention_options(options)
    return options


def with_prefill_layout(
    options: Gemma4TextAttentionOptions,
    prefill_layout: Optional[AttentionLayout],
) -> Gemma4TextAttentionOptions:
    """Return validated ``options`` with another prefill export layout."""
    updated = replace(options, prefill_layout=prefill_layout)
    _validate_gemma4_text_attention_options(updated)
    return updated


def is_npu_export_text_attention_options(
    options: Gemma4TextAttentionOptions,
) -> bool:
    """Return whether the options match the canonical NPU-export graph.

    An explicit ``rope="hf"`` override remains valid for eager execution,
    but does not satisfy the NPU export contract. This predicate checks
    execution options, not the convention of host-provided sine tensors.
    ``prefill_layout`` is an explicit opt-in on top of the canonical graph and
    is not inspected here: it replaces only the attention core of the prefill
    artifact and leaves the decode graph canonical.
    """
    return options.layout == "unrolled" and options.rope == "pre_negated_sin"


def get_gemma4_vision_attention_options(
    qcfg: Optional[PTQConfig],
) -> Gemma4VisionAttentionOptions:
    """Resolve Gemma4 vision-attention options from a PTQ configuration.

    Options are read from ``model_args["vision"]["attention"]``, a mapping of
    ``Gemma4VisionAttentionOptions`` fields. When omitted, the explicit
    ``"unrolled"`` graph is used.

    Examples
    --------
    Emit the fused operator from the vision encoder::

        PTQConfig(model_args={"vision": {"attention": {"layout": "sdpa"}}})
    """
    if qcfg is None:
        return Gemma4VisionAttentionOptions()

    vision_args = qcfg.get_model_arg("vision", {})
    if vision_args is None:
        vision_args = {}
    if not isinstance(vision_args, Mapping):
        raise TypeError("PTQConfig.model_args['vision'] must be a mapping or None.")
    raw_attention = vision_args.get("attention", {})
    if raw_attention is None:
        raw_attention = {}
    if not isinstance(raw_attention, Mapping):
        raise TypeError(
            "PTQConfig.model_args['vision']['attention'] must be a mapping or None."
        )

    raw = dict(raw_attention)
    valid_keys = {field.name for field in fields(Gemma4VisionAttentionOptions)}
    unknown_keys = sorted(set(raw) - valid_keys)
    if unknown_keys:
        raise ValueError(f"Unknown Gemma4 vision attention option(s): {unknown_keys}.")

    options = Gemma4VisionAttentionOptions(**raw)
    validate_gemma4_vision_attention_options(options)
    return options


def validate_gemma4_vision_attention_options(
    options: Gemma4VisionAttentionOptions,
) -> None:
    """Validate a fully resolved Gemma4 vision-attention option set."""
    if options.layout not in ("unrolled", "sdpa"):
        raise ValueError(f"Unsupported vision attention layout: {options.layout!r}.")


def _validate_gemma4_text_attention_options(
    options: Gemma4TextAttentionOptions,
) -> None:
    """Validate a fully resolved Gemma4 text-attention option set."""
    if options.layout not in ("batched", "unrolled", "sdpa"):
        raise ValueError(f"Unsupported attention layout: {options.layout!r}.")
    if options.prefill_layout not in (None, "sdpa", options.layout):
        raise ValueError(
            "Unsupported prefill attention layout: "
            f"{options.prefill_layout!r} with layout={options.layout!r}. "
            "prefill_layout must be None, 'sdpa', or equal to layout."
        )
    if options.rope not in ("hf", "pre_negated_sin"):
        raise ValueError(f"Unsupported RoPE convention: {options.rope!r}.")
