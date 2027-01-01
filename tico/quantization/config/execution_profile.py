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

"""Execution profiles shared by text attention wrappers."""

from typing import Any, cast, Literal, Mapping

from tico.quantization.config.ptq import PTQConfig

ExecutionProfile = Literal["reference_eval", "npu_export"]

DEFAULT_EXECUTION_PROFILE: ExecutionProfile = "npu_export"
SUPPORTED_EXECUTION_PROFILES: tuple[ExecutionProfile, ...] = (
    "reference_eval",
    "npu_export",
)


def normalize_execution_profile(
    profile: Any,
    *,
    context: str = "profile",
) -> ExecutionProfile:
    """Validate a profile string, identifying the configuration field on error."""
    if not isinstance(profile, str):
        raise TypeError(f"{context} must be a string, got {type(profile).__name__}.")
    if profile not in SUPPORTED_EXECUTION_PROFILES:
        raise ValueError(
            f"Unsupported execution profile at {context}: {profile!r}. "
            f"Supported profiles: {list(SUPPORTED_EXECUTION_PROFILES)}."
        )
    return cast(ExecutionProfile, profile)


def resolve_attention_profile(
    qcfg: PTQConfig,
) -> tuple[ExecutionProfile, dict[str, Any]]:
    """Resolve the attention profile and leave option validation to each model."""
    root_profile = normalize_execution_profile(
        qcfg.get_model_arg("profile", DEFAULT_EXECUTION_PROFILE),
        context="PTQConfig.model_args['profile']",
    )

    attention = qcfg.get_model_arg("attention")
    if attention is None:
        return root_profile, {}
    if isinstance(attention, str):
        overrides = {"profile": attention}
    elif isinstance(attention, Mapping):
        overrides = dict(attention)
    else:
        raise TypeError(
            "PTQConfig.model_args['attention'] must be a mapping, a string, or None."
        )

    profile = normalize_execution_profile(
        overrides.pop("profile", root_profile),
        context="PTQConfig.model_args['attention']['profile']",
    )
    return profile, overrides
