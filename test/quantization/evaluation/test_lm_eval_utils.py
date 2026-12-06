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
from types import SimpleNamespace
from unittest.mock import patch

from tico.quantization.evaluation import hellaswag_eval_utils, mmlu_eval_utils
from tico.quantization.evaluation.lm_eval_utils import select_causal_lm_class

BOS = 2


class _FakeHFLM:
    """Stand-in for ``lm_eval``'s ``HFLM`` with the same ``tok_encode`` contract."""

    def __init__(self, tokenizer, **kwargs):
        self.tokenizer = tokenizer
        self.kwargs = kwargs

    def tok_encode(
        self, string, add_special_tokens=None, left_truncate_len=None, **kwargs
    ):
        encoding = self.tokenizer.encode(string)
        if left_truncate_len:
            encoding = encoding[-left_truncate_len:]
        return encoding


def _tokenizer(*, adds_bos: bool, bos_token_id: int | None = BOS):
    def encode(string):
        ids = [10 + len(word) for word in string.split()]
        return [bos_token_id] + ids if adds_bos else ids

    return SimpleNamespace(bos_token_id=bos_token_id, encode=encode)


class TestSelectCausalLmClass(unittest.TestCase):
    def test_default_keeps_the_original_class(self):
        tokenizer = _tokenizer(adds_bos=False)
        lm_cls = select_causal_lm_class(_FakeHFLM, tokenizer, prepend_bos=False)
        self.assertIs(lm_cls, _FakeHFLM)
        # Without the option, a BOS-less tokenizer stays BOS-less.
        self.assertEqual(lm_cls(tokenizer).tok_encode("a bb"), [11, 12])

    def test_prepends_bos_when_tokenizer_omits_it(self):
        tokenizer = _tokenizer(adds_bos=False)
        lm = select_causal_lm_class(_FakeHFLM, tokenizer, prepend_bos=True)(tokenizer)
        self.assertEqual(lm.tok_encode("a bb"), [BOS, 11, 12])

    def test_does_not_duplicate_an_existing_bos(self):
        tokenizer = _tokenizer(adds_bos=True)
        lm = select_causal_lm_class(_FakeHFLM, tokenizer, prepend_bos=True)(tokenizer)
        self.assertEqual(lm.tok_encode("a bb"), [BOS, 11, 12])

    def test_context_and_whole_encodings_share_the_prefix(self):
        # lm_eval slices the continuation as whole[len(context):], so both
        # encodings must gain exactly one leading BOS.
        tokenizer = _tokenizer(adds_bos=False)
        lm = select_causal_lm_class(_FakeHFLM, tokenizer, prepend_bos=True)(tokenizer)
        context = lm.tok_encode("a bb")
        whole = lm.tok_encode("a bb ccc")
        self.assertEqual(whole[: len(context)], context)
        self.assertEqual(whole[len(context) :], [13])

    def test_left_truncation_applies_after_the_prefix(self):
        tokenizer = _tokenizer(adds_bos=False)
        lm = select_causal_lm_class(_FakeHFLM, tokenizer, prepend_bos=True)(tokenizer)
        self.assertEqual(lm.tok_encode("a bb ccc", left_truncate_len=2), [12, 13])
        self.assertEqual(lm.tok_encode("a bb", left_truncate_len=3), [BOS, 11, 12])

    def test_empty_encoding_becomes_bos_only(self):
        tokenizer = _tokenizer(adds_bos=False)
        lm = select_causal_lm_class(_FakeHFLM, tokenizer, prepend_bos=True)(tokenizer)
        self.assertEqual(lm.tok_encode(""), [BOS])

    def test_missing_bos_token_is_rejected(self):
        tokenizer = _tokenizer(adds_bos=False, bos_token_id=None)
        with self.assertRaises(ValueError):
            select_causal_lm_class(_FakeHFLM, tokenizer, prepend_bos=True)


class TestEvaluatorsForwardPrependBos(unittest.TestCase):
    """MMLU and HellaSwag must build the LM through the shared selector."""

    def _run(self, module, evaluate, **kwargs):
        captured = {}

        def simple_evaluate(model, **_):
            captured["lm"] = model
            return {"results": {}}

        evaluator = SimpleNamespace(simple_evaluate=simple_evaluate)
        with patch.object(
            module, "_load_lm_eval_runtime", return_value=(evaluator, _FakeHFLM)
        ):
            evaluate(
                model=object(),
                tokenizer=_tokenizer(adds_bos=False),
                device="cpu",
                **kwargs,
            )
        return captured["lm"]

    def test_evaluators_default_to_tokenizer_behavior(self):
        for module, evaluate in (
            (hellaswag_eval_utils, hellaswag_eval_utils.evaluate_hellaswag),
            (mmlu_eval_utils, mmlu_eval_utils.evaluate_mmlu),
        ):
            with self.subTest(module=module.__name__):
                lm = self._run(module, evaluate)
                self.assertIs(type(lm), _FakeHFLM)
                self.assertEqual(lm.tok_encode("a bb"), [11, 12])

    def test_evaluators_prepend_bos_on_request(self):
        for module, evaluate in (
            (hellaswag_eval_utils, hellaswag_eval_utils.evaluate_hellaswag),
            (mmlu_eval_utils, mmlu_eval_utils.evaluate_mmlu),
        ):
            with self.subTest(module=module.__name__):
                lm = self._run(module, evaluate, prepend_bos=True)
                self.assertEqual(lm.tok_encode("a bb"), [BOS, 11, 12])


if __name__ == "__main__":
    unittest.main()
