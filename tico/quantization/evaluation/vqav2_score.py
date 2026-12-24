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

"""Pure scoring for VQAv2 predictions and TICO answer matching."""

import re
import string
from typing import Any, List, Optional, Tuple

DEFAULT_PROFILE = "lmms_v1"
PROFILES = (DEFAULT_PROFILE, "gt_legacy")


def normalize_answer(s: str) -> str:
    """
    Normalize an answer string for more stable exact-match evaluation.

    The normalization intentionally removes superficial formatting differences
    that should not count as semantic mismatches.

    Applied steps:
    - lowercase conversion
    - replacement of some separators with spaces
    - punctuation removal
    - article removal ("a", "an", "the")
    - whitespace collapsing

    Args:
        s: Raw answer string.

    Returns:
        A normalized answer string.
    """
    s = s.lower().strip()

    # Treat some punctuation as word separators
    s = s.replace("-", " ").replace("/", " ")

    # Remove punctuation
    s = "".join(ch for ch in s if ch not in string.punctuation)

    # Remove articles
    s = re.sub(r"\b(a|an|the)\b", " ", s)

    # Collapse whitespace
    s = " ".join(s.split())
    return s


def exact_match(pred: str, golds: List[str]) -> Tuple[bool, Optional[str]]:
    """
    Check whether a prediction matches any gold answer after normalization.

    Args:
        pred: Model prediction.
        golds: List of reference answers.

    Returns:
        A tuple of:
        - whether an exact match was found
        - the matched gold answer, or ``None`` if no match was found
    """
    pred_norm = normalize_answer(pred)
    for gold in golds:
        if pred_norm == normalize_answer(gold):
            return True, gold
    return False, None


# Contraction table from GT-Vision-Lab/VQA at a013f0043c1e2cdc995922dfe257f7149aa9af06.
# Preserve the original spellings, including case, for compatibility.
# Copyright (c) 2014, Aishwarya Agrawal
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND
# ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
# WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE
# FOR
# ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
# (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
# LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
# ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
# SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# The views and conclusions contained in the software and documentation are
# those
# of the authors and should not be interpreted as representing official
# policies,
# either expressed or implied, of the FreeBSD Project.
_CONTRACTIONS = {
    "aint": "ain't",
    "arent": "aren't",
    "cant": "can't",
    "couldve": "could've",
    "couldnt": "couldn't",
    "couldn'tve": "couldn't've",
    "couldnt've": "couldn't've",
    "didnt": "didn't",
    "doesnt": "doesn't",
    "dont": "don't",
    "hadnt": "hadn't",
    "hadnt've": "hadn't've",
    "hadn'tve": "hadn't've",
    "hasnt": "hasn't",
    "havent": "haven't",
    "hed": "he'd",
    "hed've": "he'd've",
    "he'dve": "he'd've",
    "hes": "he's",
    "howd": "how'd",
    "howll": "how'll",
    "hows": "how's",
    "Id've": "I'd've",
    "I'dve": "I'd've",
    "Im": "I'm",
    "Ive": "I've",
    "isnt": "isn't",
    "itd": "it'd",
    "itd've": "it'd've",
    "it'dve": "it'd've",
    "itll": "it'll",
    "let's": "let's",
    "maam": "ma'am",
    "mightnt": "mightn't",
    "mightnt've": "mightn't've",
    "mightn'tve": "mightn't've",
    "mightve": "might've",
    "mustnt": "mustn't",
    "mustve": "must've",
    "neednt": "needn't",
    "notve": "not've",
    "oclock": "o'clock",
    "oughtnt": "oughtn't",
    "ow's'at": "'ow's'at",
    "'ows'at": "'ow's'at",
    "'ow'sat": "'ow's'at",
    "shant": "shan't",
    "shed've": "she'd've",
    "she'dve": "she'd've",
    "she's": "she's",
    "shouldve": "should've",
    "shouldnt": "shouldn't",
    "shouldnt've": "shouldn't've",
    "shouldn'tve": "shouldn't've",
    "somebody'd": "somebodyd",
    "somebodyd've": "somebody'd've",
    "somebody'dve": "somebody'd've",
    "somebodyll": "somebody'll",
    "somebodys": "somebody's",
    "someoned": "someone'd",
    "someoned've": "someone'd've",
    "someone'dve": "someone'd've",
    "someonell": "someone'll",
    "someones": "someone's",
    "somethingd": "something'd",
    "somethingd've": "something'd've",
    "something'dve": "something'd've",
    "somethingll": "something'll",
    "thats": "that's",
    "thered": "there'd",
    "thered've": "there'd've",
    "there'dve": "there'd've",
    "therere": "there're",
    "theres": "there's",
    "theyd": "they'd",
    "theyd've": "they'd've",
    "they'dve": "they'd've",
    "theyll": "they'll",
    "theyre": "they're",
    "theyve": "they've",
    "twas": "'twas",
    "wasnt": "wasn't",
    "wed've": "we'd've",
    "we'dve": "we'd've",
    "weve": "we've",
    "werent": "weren't",
    "whatll": "what'll",
    "whatre": "what're",
    "whats": "what's",
    "whatve": "what've",
    "whens": "when's",
    "whered": "where'd",
    "wheres": "where's",
    "whereve": "where've",
    "whod": "who'd",
    "whod've": "who'd've",
    "who'dve": "who'd've",
    "wholl": "who'll",
    "whos": "who's",
    "whove": "who've",
    "whyll": "why'll",
    "whyre": "why're",
    "whys": "why's",
    "wont": "won't",
    "wouldve": "would've",
    "wouldnt": "wouldn't",
    "wouldnt've": "wouldn't've",
    "wouldn'tve": "wouldn't've",
    "yall": "y'all",
    "yall'll": "y'all'll",
    "y'allll": "y'all'll",
    "yall'd've": "y'all'd've",
    "y'alld've": "y'all'd've",
    "y'all'dve": "y'all'd've",
    "youd": "you'd",
    "youd've": "you'd've",
    "you'dve": "you'd've",
    "youll": "you'll",
    "youre": "you're",
    "youve": "you've",
}
_NUMBERS = {
    "none": "0",
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}
_PUNCTUATION = r';/[]"{}()=+\_-><@`,?!'
_DIGIT_COMMA = {
    DEFAULT_PROFILE: re.compile(r"\d,+\d"),
    "gt_legacy": re.compile(r"\d,\d"),
}
_PERIOD = re.compile(r"\.(?!\d)")


def extract_answers(answers: Any, question_id: Any) -> list[str]:
    """Read ten raw annotator responses, preserving order and multiplicity."""
    if isinstance(answers, dict):
        answers = answers.get("answer")
    if not isinstance(answers, list):
        raise ValueError(f"question_id={question_id}: expected a list of 10 answers")
    if len(answers) != 10:
        raise ValueError(
            f"question_id={question_id}: expected 10 answers, got {len(answers)}"
        )
    records = isinstance(answers[0], dict)
    result = []
    for index, item in enumerate(answers):
        if isinstance(item, dict) != records:
            raise ValueError(f"question_id={question_id}: mixed answer formats")
        answer = item.get("answer") if isinstance(item, dict) else item
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(
                f"question_id={question_id}: answers[{index}] must be a nonempty string"
            )
        result.append(answer)
    return result


def _clean(text: str) -> str:
    return text.replace("\n", " ").replace("\t", " ").strip()


def _normalize(text: str, profile: str) -> str:
    """Match the VQAv2 task's punctuation and digit/article passes."""
    # A numeric comma affects all punctuation in the original answer. Both
    # references pass re.UNICODE as the substitution count for periods.
    numeric_comma = _DIGIT_COMMA[profile].search(text)
    output = text
    for mark in _PUNCTUATION:
        if mark in text:
            delete = numeric_comma or f" {mark}" in text or f"{mark} " in text
            output = output.replace(mark, "" if delete else " ")
    words = _PERIOD.sub("", output, count=int(re.UNICODE)).lower().split()
    return " ".join(
        _CONTRACTIONS.get(word, _NUMBERS.get(word, word))
        for word in words
        if word not in {"a", "an", "the"}
    )


def score(
    prediction: str, answers: Any, question_id: Any, profile: str = DEFAULT_PROFILE
) -> dict[str, Any]:
    """Return both metrics and their evidence for one unmodified prediction."""
    if profile not in PROFILES:
        raise ValueError(
            f"Unknown VQAv2 profile {profile!r}, expected one of {PROFILES}"
        )
    if not isinstance(prediction, str):
        raise ValueError(f"question_id={question_id}: prediction must be a string")

    raw = extract_answers(answers, question_id)
    references = [_clean(answer) for answer in raw]
    candidate = _clean(prediction)
    if profile == DEFAULT_PROFILE or len(set(references)) > 1:
        references = [_normalize(answer, profile) for answer in references]
        candidate = _normalize(candidate, profile)

    # Of the ten leave-one-out groups, m have m-1 matches and 10-m have m.
    # For m <= 3 the mean is 9m / 30. At m >= 4 every group saturates.
    matches = references.count(candidate)
    return {
        "answers": raw,
        "exact_match": exact_match(prediction, raw)[0],
        "vqa_accuracy": min(1.0, 3 * matches / 10),
        "normalized_prediction": candidate,
        "normalized_answers": references,
        "matches": matches,
    }
