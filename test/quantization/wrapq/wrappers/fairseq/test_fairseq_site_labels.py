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

"""
Site-label and KV-slot naming tests for the fairseq wrapper family.

The fairseq wrappers receive an optional ``fp_name``. Child names must stay
hierarchical when it is present and stay *relative* when it is absent, because
the resulting observer labels are the keys a user pastes into
``PTQConfig.overrides``. A fabricated ``"None."`` segment or an id-based
fallback name would name a key that configuration resolution can never match.

The KV cache slot inside the shared ``incremental_state`` dict is checked here
as well: it must stay unique per attention instance even though child names are
now relative.
"""

import re
import unittest
from typing import List, Optional

import torch.nn as nn

from tico.quantization.config.ptq import PTQConfig
from tico.quantization.config.specs import affine
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.observers.base import ObserverBase
from tico.quantization.wrapq.observers.ema import EMAObserver
from tico.quantization.wrapq.wrappers.fairseq.quant_decoder import QuantFairseqDecoder
from tico.quantization.wrapq.wrappers.fairseq.quant_decoder_layer import (
    QuantFairseqDecoderLayer,
)
from tico.quantization.wrapq.wrappers.fairseq.quant_encoder_layer import (
    QuantFairseqEncoderLayer,
)
from tico.quantization.wrapq.wrappers.fairseq.quant_mha import (
    QuantFairseqMultiheadAttention,
)

from test.quantization.wrapq.wrappers.fairseq.test_quant_decoder import DummyFPDecoder
from test.quantization.wrapq.wrappers.fairseq.test_quant_decoder_layer import (
    DummyFSDecoderLayer,
)
from test.quantization.wrapq.wrappers.fairseq.test_quant_encoder_layer import (
    DummyFSEncoderLayer,
)
from test.quantization.wrapq.wrappers.fairseq.test_quant_mha import DummySelfAttn

# ``ClassName_{id(self)}`` fallback names, which must never reach a label.
_INSTANCE_SUFFIX = re.compile(r"_[0-9]+$")


def _labels(module: nn.Module) -> List[str]:
    return sorted(
        obs.diagnostic_name for obs in module.modules() if isinstance(obs, ObserverBase)
    )


def _kv_slot_keys(module: nn.Module) -> List[str]:
    slots = []
    for submodule in module.modules():
        if isinstance(submodule, QuantFairseqMultiheadAttention):
            # pylint: disable=protected-access
            slots.append(submodule._state_key)
    return slots


class TestFairseqSiteLabels(unittest.TestCase):
    """Published labels must remain valid ``PTQConfig.overrides`` keys."""

    def _encoder_layer(
        self, fp_name: Optional[str], qcfg: Optional[PTQConfig] = None
    ) -> QuantFairseqEncoderLayer:
        fp = DummyFSEncoderLayer(embed_dim=16, num_heads=4)
        return QuantFairseqEncoderLayer(fp, qcfg=qcfg or PTQConfig(), fp_name=fp_name)

    def _decoder_layer(self, fp_name: Optional[str]) -> QuantFairseqDecoderLayer:
        fp = DummyFSDecoderLayer(embed_dim=16, num_heads=4)
        return QuantFairseqDecoderLayer(fp, qcfg=PTQConfig(), fp_name=fp_name)

    def test_root_wrapper_publishes_relative_paths(self):
        labels = _labels(self._encoder_layer(None))
        self.assertIn("fc1.act_in", labels)
        self.assertIn("self_attn.q_proj.act_in", labels)

    def test_relative_label_is_a_usable_override_key(self):
        qcfg = PTQConfig(
            overrides={"fc1.act_in": affine(DType.int(8), observer=EMAObserver)}
        )
        layer = self._encoder_layer(None, qcfg=qcfg)
        matched = [
            obs
            for obs in layer.modules()
            if isinstance(obs, ObserverBase) and obs.diagnostic_name == "fc1.act_in"
        ]

        self.assertEqual(len(matched), 1)
        self.assertIsInstance(matched[0], EMAObserver)
        assert isinstance(matched[0], EMAObserver)
        self.assertEqual(matched[0].dtype, DType.int(8))

    def test_qualified_wrapper_prefixes_every_label(self):
        labels = _labels(self._encoder_layer("enc0"))
        self.assertTrue(labels)
        self.assertIn("enc0.fc1.act_in", labels)
        for label in labels:
            self.assertTrue(label.startswith("enc0."), label)

    def test_labels_never_fabricate_a_none_segment_or_address(self):
        modules = [
            self._encoder_layer(None),
            self._encoder_layer("enc0"),
            self._decoder_layer(None),
            self._decoder_layer("dec0"),
            QuantFairseqDecoder(
                DummyFPDecoder(vocab_size=50, embed_dim=16, num_layers=2),
                qcfg=PTQConfig(),
            ),
        ]
        for module in modules:
            labels = _labels(module)
            self.assertTrue(labels)
            for label in labels:
                for segment in label.split("."):
                    self.assertNotEqual(segment, "None", label)
                    self.assertIsNone(_INSTANCE_SUFFIX.search(segment), label)

    def test_decoder_layer_children_share_one_relative_prefix(self):
        labels = _labels(self._decoder_layer(None))
        self.assertIn("self_attn.q_proj.act_in", labels)
        self.assertIn("encoder_attn.v_proj.act_in", labels)
        self.assertIn("fc1.act_in", labels)


class TestFairseqKVSlotNaming(unittest.TestCase):
    """Relative child names must not merge the per-instance KV cache slots."""

    def test_decoder_layers_keep_distinct_kv_slots(self):
        decoder = QuantFairseqDecoder(
            DummyFPDecoder(vocab_size=50, embed_dim=16, num_layers=3),
            qcfg=PTQConfig(),
        )
        keys = _kv_slot_keys(decoder)

        self.assertEqual(len(keys), 6)  # self-attn + encoder-attn per layer
        self.assertEqual(len(set(keys)), len(keys))
        for key in keys:
            self.assertTrue(key.startswith("layers."), key)
            self.assertNotIn("None", key)

    def test_unqualified_mha_instances_keep_distinct_kv_slots(self):
        first = QuantFairseqMultiheadAttention(DummySelfAttn(), qcfg=PTQConfig())
        second = QuantFairseqMultiheadAttention(DummySelfAttn(), qcfg=PTQConfig())

        # pylint: disable=protected-access
        self.assertNotEqual(first._state_key, second._state_key)


if __name__ == "__main__":
    unittest.main()
