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

"""Shared helpers for ``lm_eval`` loglikelihood benchmarks (MMLU, HellaSwag)."""

from typing import Any


def bos_prefixing_lm_class(hflm_cls: type) -> type:
    """Return an ``HFLM`` subclass whose encodings always start with BOS.

    Some tokenizers leave BOS insertion to the chat template and never add it
    on a plain ``encode`` call. ``lm_eval`` scores raw text, and its
    ``add_bos_token`` option only forwards ``add_special_tokens``, so such a
    tokenizer still yields BOS-less prompts. This subclass prepends the BOS id
    itself and leaves an encoding that already starts with BOS unchanged.
    """

    class BosPrefixingLM(hflm_cls):  # type: ignore[misc, valid-type]
        def tok_encode(
            self,
            string: str,
            add_special_tokens: bool | None = None,
            left_truncate_len: int | None = None,
            **kwargs: Any,
        ) -> list[int]:
            encoding = super().tok_encode(
                string, add_special_tokens=add_special_tokens, **kwargs
            )
            bos_token_id = self.tokenizer.bos_token_id
            if not encoding or encoding[0] != bos_token_id:
                encoding = [bos_token_id] + list(encoding)
            # Truncate after prefixing so the length limit covers the BOS token.
            if left_truncate_len:
                encoding = encoding[-left_truncate_len:]
            return encoding

    return BosPrefixingLM


def select_causal_lm_class(
    hflm_cls: type, tokenizer: Any, *, prepend_bos: bool
) -> type:
    """Select the ``HFLM`` class for a raw-text loglikelihood benchmark.

    Args:
        hflm_cls: The ``lm_eval`` ``HFLM`` class.
        tokenizer: Tokenizer that will encode the benchmark prompts.
        prepend_bos: Force a leading BOS token on every encoded prompt.

    Raises:
        ValueError: If ``prepend_bos`` is set but the tokenizer defines no BOS token.
    """
    if not prepend_bos:
        return hflm_cls
    if getattr(tokenizer, "bos_token_id", None) is None:
        raise ValueError(
            "prepend_bos=True requires a tokenizer that defines a BOS token."
        )
    return bos_prefixing_lm_class(hflm_cls)
