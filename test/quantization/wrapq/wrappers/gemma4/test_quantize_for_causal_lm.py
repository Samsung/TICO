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

"""Smoke tests for Gemma4ForCausalLM prepare-calibrate-convert flow."""

import copy
import unittest

import torch

from tico.quantization import convert, prepare
from tico.quantization.config.gemma4_builders import build_gemma4_ptq_config
from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.wrappers.ptq_wrapper import PTQWrapper

from test.support.quantization.gemma4 import make_text_config

_SKIP_MSG = "required transformers Gemma4 modules are not installed"


def _has_gemma4() -> bool:
    """Return whether the installed transformers package provides Gemma4 support."""
    try:
        from transformers.models.gemma4.configuration_gemma4 import (  # noqa: F401
            Gemma4TextConfig,
        )
        from transformers.models.gemma4.modeling_gemma4 import (  # noqa: F401
            Gemma4ForCausalLM,
        )
    except Exception:
        return False
    return True


@unittest.skipUnless(_has_gemma4(), _SKIP_MSG)
class TestGemma4ForCausalLMSmoke(unittest.TestCase):
    """Exercise Gemma4ForCausalLM wrapper parity and PTQ flow."""

    def setUp(self):
        """Create deterministic tiny Gemma4ForCausalLM modules."""
        torch.manual_seed(2026)
        from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM

        self.text_cfg = make_text_config(
            final_logit_softcapping=30.0, allow_global_per_layer_attribute_access=True
        )
        self.fp_model = Gemma4ForCausalLM(self.text_cfg).eval()
        self.fp_ref = copy.deepcopy(self.fp_model).eval()
        self.batch_size = 1
        self.seq_len = 16

    def _ptq_config(self):
        """Build the PTQ config used by smoke tests."""
        return build_gemma4_ptq_config(
            num_text_layers=int(self.text_cfg.num_hidden_layers),
            num_vision_layers=0,
        )

    def _text_sample(self):
        """Create one synthetic text-only input."""
        return {
            "input_ids": torch.randint(
                0, self.text_cfg.vocab_size, (self.batch_size, self.seq_len)
            ),
        }

    def test_no_quant_model_matches_reference(self):
        """The wrapper should match the floating-point module before quantization."""
        from tico.quantization.wrapq.wrappers.gemma4.quant_for_causal_lm import (
            QuantGemma4ForCausalLM,
        )

        wrapped = QuantGemma4ForCausalLM(self.fp_model, qcfg=self._ptq_config()).eval()
        sample = self._text_sample()

        with torch.no_grad():
            quant_out = wrapped(**sample).logits
            fp_out = self.fp_ref(**sample).logits

        self.assertEqual(quant_out.shape, fp_out.shape)
        self.assertTrue(torch.allclose(quant_out, fp_out, atol=1e-5, rtol=1e-5))

    def test_prepare_convert_flow(self):
        """Quantize Gemma4ForCausalLM and validate a synthetic output."""
        from tico.quantization.wrapq.wrappers.gemma4.quant_for_causal_lm import (
            QuantGemma4ForCausalLM,
        )

        prepared = prepare(self.fp_model, self._ptq_config())
        self.assertIsInstance(prepared, PTQWrapper)
        self.assertIsInstance(prepared.wrapped, QuantGemma4ForCausalLM)

        with torch.no_grad():
            for _ in range(3):
                prepared(**self._text_sample())

        quantized = convert(prepared)
        self.assertIs(quantized._mode, Mode.QUANT)

        sample = self._text_sample()
        with torch.no_grad():
            quant_out = quantized(**sample).logits
            fp_out = self.fp_ref(**sample).logits

        self.assertEqual(quant_out.shape, fp_out.shape)
        self.assertTrue(torch.isfinite(quant_out).all())

    def test_logits_to_keep(self):
        """logits_to_keep=1 should produce logits only for the last position."""
        prepared = prepare(self.fp_model, self._ptq_config())

        with torch.no_grad():
            for _ in range(3):
                prepared(**self._text_sample())

        quantized = convert(prepared)

        sample = self._text_sample()
        with torch.no_grad():
            quant_out = quantized(**sample, logits_to_keep=1).logits
            fp_out = self.fp_ref(**sample, logits_to_keep=1).logits

        self.assertEqual(quant_out.shape, fp_out.shape)
        self.assertEqual(quant_out.shape[1], 1)
        self.assertTrue(torch.isfinite(quant_out).all())

    def test_logit_softcapping_bounded(self):
        """When final_logit_softcapping is set, logits should be bounded."""
        prepared = prepare(self.fp_model, self._ptq_config())

        with torch.no_grad():
            for _ in range(3):
                prepared(**self._text_sample())

        quantized = convert(prepared)

        sample = self._text_sample()
        with torch.no_grad():
            quant_out = quantized(**sample).logits

        softcap = self.text_cfg.final_logit_softcapping
        if softcap is not None:
            self.assertTrue(quant_out.abs().max().item() <= softcap + 1e-5)


if __name__ == "__main__":
    unittest.main()
