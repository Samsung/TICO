# Copyright (c) 2025 Samsung Electronics Co., Ltd. All Rights Reserved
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

import torch
from tico.passes.ops import aten
from tico.passes.remove_nop import RemoveNop
from tico.utils.passes import PassManager

from test.modules.op.clone import SimpleCloneWithMemoryFormatContiguous

from test.modules.op.detach import SimpleDetach
from test.support.helper import num_of_ops
from test.support.pass_value_test import SinglePassValueTest


class TestRemoveDetach(SinglePassValueTest):
    def test_pass(self):
        self.setup(SimpleDetach())
        self.assertEqual(num_of_ops(self.exported_program(), aten.detach), 1)

        self.run_value_test(RemoveNop())
        self.assertEqual(num_of_ops(self.exported_program(), aten.detach), 0)


class TestCloneContiguous(SinglePassValueTest):
    def test_preserved_call_input_survives_clone_removal(self):
        class Parent(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.child = torch.nn.ReLU()

            def forward(self, x):
                return self.child(x.clone())

        x = torch.tensor([-2.0, 1.0])
        ep = torch.export.export(
            Parent(), (x,), preserve_module_call_signature=("child",)
        )
        PassManager([RemoveNop()]).run(ep)
        ep.validate()
        self.assertEqual(num_of_ops(ep, aten.clone), 0)
        call = next(e.signature for e in ep.module_call_graph if e.fqn == "child")
        assert call is not None
        self.assertEqual(call.inputs[0].name, ep.graph_signature.user_inputs[0])
        torch.testing.assert_close(ep.module()(x), x.relu(), rtol=0, atol=0)

    def test_pass(self):
        self.setup(SimpleCloneWithMemoryFormatContiguous())
        self.assertEqual(num_of_ops(self.exported_program(), aten.clone), 1)

        self.run_value_test(RemoveNop())
        self.assertEqual(num_of_ops(self.exported_program(), aten.clone), 0)
