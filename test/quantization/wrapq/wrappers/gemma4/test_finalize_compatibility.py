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

"""Numerical permission never replaces quantization or topology validation."""

import unittest
from typing import Any

import torch.nn as nn

from tico.quantization.config.gemma4_attention import Gemma4TextAttentionOptions
from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.observers.minmax import MinMaxObserver
from tico.quantization.wrapq.observers.mx import MXObserver
from tico.quantization.wrapq.qscheme import QScheme
from tico.quantization.wrapq.wrappers.gemma4.utils import (
    FinalizeCompatibility,
    gemma4_finalize_attention_is_approximate,
    gemma4_finalize_attention_layout_issue,
    gemma4_finalize_is_approximate,
    gemma4_finalize_layout_issue,
    gemma4_single_token_quantization_supported,
    resolve_gemma4_finalize_compatibility,
    resolve_gemma4_shared_kv_suffix,
    validate_gemma4_single_token_quantization,
)


def _layer(*, shared=True, sdpa=True) -> Any:
    layer: Any = nn.Module()
    layer.self_attn = nn.Module()
    layer.self_attn.is_kv_shared_layer = shared
    layer.self_attn.attn_options = Gemma4TextAttentionOptions(
        layout="unrolled", prefill_layout="sdpa" if sdpa else None
    )
    layer.self_attn.layer_type = "full_attention"
    layer._mode = Mode.QUANT
    layer.obs_act_in = MinMaxObserver(name="act_in")
    return layer


class Gemma4FinalizeCompatibilityTest(unittest.TestCase):
    def test_default_and_explicit_strict_reject_sdpa_substitution(self):
        layers = [_layer()]
        variants: tuple[dict[str, Any], ...] = (
            {},
            {"finalize_compatibility": "strict"},
        )
        for kwargs in variants:
            with self.subTest(kwargs=kwargs):
                self.assertIsNotNone(gemma4_finalize_layout_issue(layers, **kwargs))
                self.assertFalse(
                    gemma4_single_token_quantization_supported(layers, **kwargs)
                )
                with self.assertRaisesRegex(ValueError, "matching prefill/decode"):
                    validate_gemma4_single_token_quantization(layers, **kwargs)

    def test_only_sdpa_to_unrolled_is_allowlisted(self):
        for prefill in ("batched", "unrolled", "sdpa", "future"):
            for decode in ("batched", "unrolled", "sdpa", "future"):
                with self.subTest(prefill=prefill, decode=decode):
                    permitted = prefill == decode or (prefill, decode) == (
                        "sdpa",
                        "unrolled",
                    )
                    self.assertEqual(
                        gemma4_finalize_attention_layout_issue(
                            prefill, decode, finalize_compatibility="approximate"
                        )
                        is None,
                        permitted,
                    )
                    self.assertEqual(
                        gemma4_finalize_attention_is_approximate(
                            prefill, decode, finalize_compatibility="approximate"
                        ),
                        (prefill, decode) == ("sdpa", "unrolled"),
                    )

    def test_approximate_permission_does_not_imply_actual_substitution(self):
        for layers in ([], [_layer(sdpa=False)], [_layer(shared=False)]):
            with self.subTest(count=len(layers)):
                self.assertFalse(
                    gemma4_finalize_is_approximate(
                        layers, finalize_compatibility="approximate"
                    )
                )
        self.assertTrue(
            gemma4_finalize_is_approximate(
                [_layer()], finalize_compatibility="approximate"
            )
        )
        self.assertFalse(gemma4_finalize_is_approximate([_layer()]))

    def test_only_trailing_consumers_participate(self):
        layers = [
            _layer(shared=False),
            _layer(),
            _layer(shared=False),
            _layer(sdpa=False),
        ]
        self.assertIsNone(gemma4_finalize_layout_issue(layers))
        self.assertFalse(
            gemma4_finalize_is_approximate(layers, finalize_compatibility="approximate")
        )
        layers[-1] = _layer()
        self.assertIsNotNone(gemma4_finalize_layout_issue(layers))
        self.assertIsNone(
            gemma4_finalize_layout_issue(layers, finalize_compatibility="approximate")
        )

    def test_approximate_retains_activation_and_ple_policy_restrictions(self):
        layer = _layer()
        self.assertTrue(
            gemma4_single_token_quantization_supported(
                [layer], finalize_compatibility="approximate"
            )
        )
        for observer in (
            MinMaxObserver(
                name="act", channel_axis=1, qscheme=QScheme.PER_CHANNEL_SYMM
            ),
            MXObserver(name="act", axis=1),
        ):
            with self.subTest(policy=type(observer).__name__):
                layer.obs_act_in = observer
                self.assertFalse(
                    gemma4_single_token_quantization_supported(
                        [layer], finalize_compatibility="approximate"
                    )
                )
                with self.assertRaisesRegex(
                    ValueError, "per-tensor affine or identity"
                ):
                    validate_gemma4_single_token_quantization(
                        [layer], finalize_compatibility="approximate"
                    )
        layer.obs_act_in = MinMaxObserver(name="act")
        with self.assertRaisesRegex(ValueError, "per_layer_inputs"):
            validate_gemma4_single_token_quantization(
                [layer],
                per_layer_input_observer=MXObserver(name="ple", axis=1),
                finalize_compatibility="approximate",
            )

    def test_approximate_retains_calibration_dropout_and_topology_restrictions(self):
        layer = _layer()
        layer._mode = Mode.CALIB
        with self.assertRaisesRegex(ValueError, "during calibration"):
            validate_gemma4_single_token_quantization(
                [layer], finalize_compatibility="approximate"
            )
        layer._mode = Mode.QUANT
        layer.self_attn.attention_dropout = 0.1
        with self.assertRaisesRegex(ValueError, "dropout to be disabled"):
            validate_gemma4_single_token_quantization(
                [layer], finalize_compatibility="approximate"
            )
        with self.assertRaisesRegex(ValueError, "no preceding storage producer"):
            resolve_gemma4_shared_kv_suffix([layer])

    def test_policy_parser_rejects_invalid_types_and_values_even_without_suffix(self):
        invalid_types: tuple[object, ...] = (None, True, 1, [], {})
        for invalid_value in invalid_types:
            with self.subTest(value=invalid_value):
                with self.assertRaisesRegex(
                    TypeError, "export.finalize_compatibility must be a string"
                ):
                    resolve_gemma4_finalize_compatibility(
                        invalid_value, field_name="export.finalize_compatibility"
                    )
        for value in ("", "Approximate", "unsafe", " strict "):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    ValueError, "must be 'strict' or 'approximate'"
                ):
                    gemma4_finalize_layout_issue([], finalize_compatibility=value)
        self.assertIs(
            resolve_gemma4_finalize_compatibility("strict"),
            FinalizeCompatibility.STRICT,
        )
        self.assertIs(
            resolve_gemma4_finalize_compatibility(FinalizeCompatibility.APPROXIMATE),
            FinalizeCompatibility.APPROXIMATE,
        )


if __name__ == "__main__":
    unittest.main()
