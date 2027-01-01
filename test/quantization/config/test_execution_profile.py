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

import unittest

from tico.quantization.config import (
    gemma4_attention,
    llama_attention,
    PTQConfig,
    qwen3_vl_attention,
)
from tico.quantization.config.execution_profile import normalize_execution_profile


class TestExecutionProfile(unittest.TestCase):
    def test_supported_profiles_remain_available_from_attention_modules(self):
        for module in (llama_attention, gemma4_attention, qwen3_vl_attention):
            with self.subTest(module=module.__name__):
                self.assertEqual(
                    module.SUPPORTED_EXECUTION_PROFILES,
                    ("reference_eval", "npu_export"),
                )
                for profile in module.SUPPORTED_EXECUTION_PROFILES:
                    self.assertEqual(
                        module.normalize_execution_profile(profile), profile
                    )

    def test_rejects_unknown_profile(self):
        with self.assertRaisesRegex(
            ValueError, "Unsupported execution profile at profile"
        ):
            normalize_execution_profile("debug")

    def test_rejects_non_string_profile(self):
        with self.assertRaisesRegex(TypeError, "profile must be a string, got int"):
            normalize_execution_profile(123)


class TestAttentionProfile(unittest.TestCase):
    resolvers = (
        llama_attention.get_llama_attention_options,
        gemma4_attention.get_gemma4_text_attention_options,
        qwen3_vl_attention.get_qwen3_vl_text_attention_options,
    )

    def test_invalid_root_profile_is_rejected(self):
        for resolve in self.resolvers:
            for override in ({}, {"attention": "npu_export"}):
                with self.subTest(resolver=resolve.__name__, override=override):
                    qcfg = PTQConfig(model_args={"profile": "invalid", **override})
                    with self.assertRaisesRegex(ValueError, r"model_args\['profile'\]"):
                        resolve(qcfg)

    def test_invalid_attention_payload_type_raises(self):
        qcfg = PTQConfig(model_args={"attention": 1})
        for resolve in self.resolvers:
            with self.subTest(resolver=resolve.__name__):
                with self.assertRaisesRegex(
                    TypeError, r"model_args\['attention'\] must be a mapping"
                ):
                    resolve(qcfg)

    def test_attention_overrides_do_not_mutate_model_args(self):
        qcfg = PTQConfig(
            model_args={
                "profile": "reference_eval",
                "attention": {"profile": "npu_export", "layout": "batched"},
            }
        )

        options = qwen3_vl_attention.get_qwen3_vl_text_attention_options(qcfg)

        self.assertEqual(options.scale_fusion, "k_norm")
        self.assertEqual(options.layout, "batched")
        self.assertEqual(
            qcfg.model_args["attention"], {"profile": "npu_export", "layout": "batched"}
        )
