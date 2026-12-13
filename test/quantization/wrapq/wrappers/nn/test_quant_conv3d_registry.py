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

"""Keep one canonical Conv3d wrapper without changing adjacent registrations."""

import unittest

import tico.quantization
from tico.quantization.config.ptq import PTQConfig
from tico.quantization.wrapq.wrappers import registry
from tico.quantization.wrapq.wrappers.nn.quant_conv2d import QuantConv2d
from tico.quantization.wrapq.wrappers.nn.quant_conv3d_decomposed import (
    QuantConv3dDecomposed,
)
from torch import nn


class QuantConv3dRegistryTest(unittest.TestCase):
    def test_lazy_import_inventory_has_one_conv3d_implementation(self):
        self.assertEqual(
            [path for path in registry._CORE_MODULES if "conv3d" in path],
            [QuantConv3dDecomposed.__module__],
        )
        self.assertIs(registry.lookup(nn.Conv3d), QuantConv3dDecomposed)
        self.assertIs(registry.lookup(nn.Conv2d), QuantConv2d)

    def test_prepare_uses_canonical_wrapper_and_preserves_conv2d_dispatch(self):
        for module, expected in (
            (nn.Conv3d(1, 2, 1), QuantConv3dDecomposed),
            (nn.Conv2d(1, 2, 1), QuantConv2d),
        ):
            with self.subTest(module=type(module).__name__):
                prepared = tico.quantization.prepare(module, PTQConfig(), inplace=False)
                self.assertIs(type(prepared.wrapped), expected)
                self.assertIs(type(prepared.wrapped.module), type(module))


if __name__ == "__main__":
    unittest.main()
