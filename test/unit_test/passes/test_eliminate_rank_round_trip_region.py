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

import torch

from tico.passes import ops
from tico.passes.convert_layout_op_to_reshape import ConvertLayoutOpToReshape
from tico.passes.eliminate_rank_round_trip_region import (
    EliminateRankRoundTripRegion,
    RankMapping,
)

from test.support.helper import num_of_ops
from test.support.pass_value_test import SinglePassValueTest


class DecomposedLayerNormPermuteNet(torch.nn.Module):
    """
    A module that mimics the decomposed LayerNorm-style pattern followed by
    a 3D permute and a weak sink reshape to 4D.

    Expected behavior of the pass:
      - remove the source reshape from 4D to 3D
      - rewrite the internal region in 4D
      - keep the final weak sink reshape, but update its input
    """

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.rand(32))
        self.bias = torch.nn.Parameter(torch.rand(32))

    def forward(self, x):
        """
        Build a graph similar to the decomposed LayerNorm subgraph that
        originally motivated this pass.
        """
        x = torch.reshape(x, [1, 16, 32])

        mean = torch.mean(x, dim=[-1], keepdim=True)
        sub = torch.sub(x, mean)
        sq = torch.mul(sub, sub)
        var = torch.mean(sq, dim=[-1], keepdim=True)
        var_eps = torch.add(var, 1e-5)
        inv_std = torch.rsqrt(var_eps)
        normed = torch.mul(sub, inv_std)
        scaled = torch.mul(normed, self.weight)
        shifted = torch.add(scaled, self.bias)

        y = torch.permute(shifted, [0, 2, 1])
        y = torch.reshape(y, [1, 32, 16, 1])
        return y

    def get_example_inputs(self):
        """
        Return example inputs.
        """
        return (torch.rand([1, 1, 16, 32]),), {}


class SplitWithSizesGLUNet(torch.nn.Module):
    """
    A module that tests the split_with_sizes/getitem/sigmoid/mul DAG pattern.

    Expected behavior of the pass:
      - remove the source reshape from 4D to 3D
      - rewrite split/getitem/sigmoid/mul directly on 4D
      - keep the final weak sink reshape, but update its input
    """

    def __init__(self):
        super().__init__()

    def forward(self, x):
        """
        Build a GLU-like pattern using split_with_sizes.
        """
        x = torch.reshape(x, [1, 64, 16])
        xs = torch.ops.aten.split_with_sizes.default(x, [32, 32], 1)
        x1 = xs[0]
        x2 = xs[1]
        y = torch.mul(x1, torch.sigmoid(x2))
        y = torch.reshape(y, [1, 32, 16, 1])
        return y

    def get_example_inputs(self):
        """
        Return example inputs.
        """
        return (torch.rand([1, 64, 16, 1]),), {}


class ChunkTransposeNet(torch.nn.Module):
    """
    A module that tests transpose and chunk in the same region.

    Expected behavior of the pass:
      - remove the source reshape from 4D to 3D
      - remap transpose and chunk dimensions into 4D
      - keep the final weak sink reshape, but update its input
    """

    def __init__(self):
        super().__init__()

    def forward(self, x):
        """
        Build a region that includes transpose, chunk, getitem, and add.
        """
        x = torch.reshape(x, [1, 16, 32])
        x = torch.transpose(x, 1, 2)
        xs = torch.chunk(x, 2, dim=1)
        x1 = xs[0]
        x2 = xs[1]
        y = torch.add(x1, x2)
        y = torch.reshape(y, [1, 16, 16, 1])
        return y

    def get_example_inputs(self):
        """
        Return example inputs.
        """
        return (torch.rand([1, 1, 16, 32]),), {}


class UnsupportedMatmulNet(torch.nn.Module):
    """
    A module that contains an unsupported internal operator.

    Expected behavior of the pass:
      - do not rewrite the region
      - keep both reshape operators unchanged
    """

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.rand(32, 8))

    def forward(self, x):
        """
        Build a graph that contains matmul, which is intentionally unsupported
        by the current pass.
        """
        x = torch.reshape(x, [1, 16, 32])
        y = torch.matmul(x, self.w)
        y = torch.reshape(y, [1, 16, 8, 1])
        return y

    def get_example_inputs(self):
        """
        Return example inputs.
        """
        return (torch.rand([1, 1, 16, 32]),), {}


class EliminateRankRoundTripRegionLayerNormStyleTest(SinglePassValueTest):
    """
    Test the decomposed LayerNorm-style region.
    """

    def test_pass(self):
        """
        Verify that the pass removes only the source reshape and preserves
        value correctness.
        """
        self.setup(DecomposedLayerNormPermuteNet())
        self.ep = self.ep.run_decompositions()
        self.run_pass(ConvertLayoutOpToReshape())

        self.assertEqual(num_of_ops(self.exported_program(), ops.aten.reshape), 2)
        self.assertEqual(num_of_ops(self.exported_program(), ops.aten.mean), 2)
        self.assertEqual(num_of_ops(self.exported_program(), ops.aten.rsqrt), 1)
        self.assertEqual(num_of_ops(self.exported_program(), ops.aten.permute), 1)

        self.run_value_test(EliminateRankRoundTripRegion(enabled=True))

        self.assertEqual(num_of_ops(self.exported_program(), ops.aten.reshape), 1)
        self.assertEqual(num_of_ops(self.exported_program(), ops.aten.mean), 2)
        self.assertEqual(num_of_ops(self.exported_program(), ops.aten.rsqrt), 1)
        self.assertEqual(num_of_ops(self.exported_program(), ops.aten.permute), 1)


class EliminateRankRoundTripRegionSplitWithSizesTest(SinglePassValueTest):
    """
    Test the split_with_sizes/getitem/sigmoid/mul DAG pattern.
    """

    def test_pass(self):
        """
        Verify that the pass handles the GLU-like split pattern correctly.
        """
        self.setup(SplitWithSizesGLUNet())
        self.ep = self.ep.run_decompositions()
        self.run_pass(ConvertLayoutOpToReshape())

        self.assertEqual(num_of_ops(self.exported_program(), ops.aten.reshape), 2)
        self.assertEqual(
            num_of_ops(self.exported_program(), ops.aten.split_with_sizes), 1
        )
        self.assertEqual(num_of_ops(self.exported_program(), ops.aten.sigmoid), 1)
        self.assertEqual(num_of_ops(self.exported_program(), ops.aten.mul_tensor), 1)

        self.run_value_test(EliminateRankRoundTripRegion(enabled=True))

        self.assertEqual(num_of_ops(self.exported_program(), ops.aten.reshape), 1)
        self.assertEqual(
            num_of_ops(self.exported_program(), ops.aten.split_with_sizes), 1
        )
        self.assertEqual(num_of_ops(self.exported_program(), ops.aten.sigmoid), 1)
        self.assertEqual(num_of_ops(self.exported_program(), ops.aten.mul_tensor), 1)


class EliminateRankRoundTripRegionChunkTransposeTest(SinglePassValueTest):
    """
    Test a region containing transpose, chunk, getitem, and add.
    """

    def test_pass(self):
        """
        Verify that the pass remaps transpose and chunk correctly.
        """
        self.setup(ChunkTransposeNet())
        self.ep = self.ep.run_decompositions()
        self.run_pass(ConvertLayoutOpToReshape())

        self.assertEqual(num_of_ops(self.exported_program(), ops.aten.reshape), 2)
        self.assertEqual(num_of_ops(self.exported_program(), ops.aten.permute), 1)
        self.assertEqual(
            num_of_ops(self.exported_program(), ops.aten.split_with_sizes), 1
        )
        self.assertEqual(num_of_ops(self.exported_program(), ops.aten.add), 1)

        self.run_value_test(EliminateRankRoundTripRegion(enabled=True))

        self.assertEqual(num_of_ops(self.exported_program(), ops.aten.reshape), 1)
        self.assertEqual(num_of_ops(self.exported_program(), ops.aten.permute), 1)
        self.assertEqual(
            num_of_ops(self.exported_program(), ops.aten.split_with_sizes), 1
        )
        self.assertEqual(num_of_ops(self.exported_program(), ops.aten.add), 1)


class EliminateRankRoundTripRegionUnsupportedOpTest(SinglePassValueTest):
    """
    Test that the pass does not rewrite a region containing an unsupported op.
    """

    def test_pass(self):
        """
        Verify that the graph remains unchanged when an unsupported operator
        appears inside the candidate region.
        """
        self.setup(UnsupportedMatmulNet())
        self.ep = self.ep.run_decompositions()
        self.run_pass(ConvertLayoutOpToReshape())

        self.assertEqual(num_of_ops(self.exported_program(), ops.aten.reshape), 4)
        self.assertEqual(
            num_of_ops(self.exported_program(), [torch.ops.aten.mm.default]), 1
        )

        self.run_value_test(EliminateRankRoundTripRegion(enabled=True))

        self.assertEqual(num_of_ops(self.exported_program(), ops.aten.reshape), 4)
        self.assertEqual(
            num_of_ops(self.exported_program(), [torch.ops.aten.mm.default]), 1
        )


class ExternalOperandTrailingAxisNet(torch.nn.Module):
    """
    A module whose region multiplies/adds external constants that broadcast
    over the channel axis while the removed singleton axis is the last one.

    This mimics a folded BatchNorm1d (`x * w[:, None] + b[None, :, None]`)
    applied to a Conv1d output that was lifted to Conv2d.

    Expected behavior of the pass:
      - remove the source reshape from 4D to 3D
      - reshape the external operands so that they keep the same broadcast
        alignment against the 4D tensor
      - keep the final weak sink reshape, but update its input
    """

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.rand(32, 1))
        self.bias = torch.nn.Parameter(torch.rand(1, 32, 1))

    def forward(self, x):
        x = torch.reshape(x, [1, 32, 16])
        y = torch.mul(x, self.weight)
        y = torch.add(self.bias, y)
        y = torch.reshape(y, [1, 32, 16, 1])
        return y

    def get_example_inputs(self):
        return (torch.rand([1, 32, 16, 1]),), {}


class EliminateRankRoundTripRegionExternalOperandTest(SinglePassValueTest):
    """
    Test external binary operands whose broadcast alignment depends on the
    removed singleton axis.
    """

    def test_pass(self):
        """
        Verify that external operands are reshaped to the 4D view instead of
        being passed unchanged (which breaks right-aligned broadcasting).
        """
        self.setup(ExternalOperandTrailingAxisNet())
        self.ep = self.ep.run_decompositions()
        self.run_pass(ConvertLayoutOpToReshape())

        self.assertEqual(num_of_ops(self.exported_program(), ops.aten.reshape), 2)

        self.run_value_test(EliminateRankRoundTripRegion(enabled=True))

        graph = self.exported_program().graph
        reshapes = [
            n
            for n in graph.nodes
            if n.op == "call_function" and n.target == torch.ops.aten.reshape.default
        ]
        # source reshape is gone; two operand reshapes and the sink remain
        self.assertEqual(len(reshapes), 3)
        operand_shapes = sorted(
            list(n.args[1]) for n in reshapes if n.args[0].op == "placeholder"
        )
        self.assertEqual(operand_shapes, [[1, 32, 1, 1], [1, 32, 1, 1]])
        for n in graph.nodes:
            if n.op == "call_function" and n.target in (
                torch.ops.aten.mul.Tensor,
                torch.ops.aten.add.Tensor,
            ):
                self.assertEqual(list(n.meta["val"].shape), [1, 32, 16, 1])

    def test_idempotent(self):
        """
        Verify that a second run leaves the rewritten graph unchanged.
        """
        self.setup(ExternalOperandTrailingAxisNet())
        self.ep = self.ep.run_decompositions()
        self.run_pass(ConvertLayoutOpToReshape())
        graph = self.ep.graph
        source = next(
            n
            for n in graph.nodes
            if n.target == torch.ops.aten.reshape.default
            and list(n.args[1]) == [1, 32, 16]
        )
        expected = self.ep.module()(*self.forward_args, **self.forward_kwargs)
        test_pass = EliminateRankRoundTripRegion(enabled=True)

        self.assertTrue(test_pass.call(self.ep).modified)
        self.assertNotIn(source, graph.nodes)
        first_output = self.ep.module()(*self.forward_args, **self.forward_kwargs)
        self._assert_result_equal(expected, first_output)

        before = str(graph)
        result = test_pass.call(self.ep)

        self.assertFalse(result.modified)
        self.assertEqual(before, str(graph))
        second_output = self.ep.module()(*self.forward_args, **self.forward_kwargs)
        self._assert_result_equal(first_output, second_output)


class ExternalOperandMiddleAxisNet(torch.nn.Module):
    def forward(self, x, scale):
        y = x.reshape(2, 3, 4)
        return (y * scale).reshape(2, 3, 1, 4)

    def get_example_inputs(self):
        return (
            torch.arange(24, dtype=torch.float32).reshape(2, 3, 1, 4),
            torch.arange(1, 13, dtype=torch.float32).reshape(3, 4),
        ), {}


class EliminateRankRoundTripRegionMiddleAxisTest(SinglePassValueTest):
    def test_pass(self):
        """Lift a rank-2 operand across a singleton at axis 2."""
        mod = ExternalOperandMiddleAxisNet()
        self.setup(mod)
        self.ep = self.ep.run_decompositions()
        self.run_pass(ConvertLayoutOpToReshape())

        graph = self.ep.graph
        source, sink = [
            n for n in graph.nodes if n.target == torch.ops.aten.reshape.default
        ]
        x, scale = [n for n in graph.nodes if n.op == "placeholder"]
        old_producer = sink.args[0]
        self.assertIs(source.args[0], x)
        self.assertEqual(list(source.args[1]), [2, 3, 4])
        self.assertEqual(old_producer.args, (source, scale))
        expected = mod(*self.forward_args, **self.forward_kwargs)
        before = self.ep.module()(*self.forward_args, **self.forward_kwargs)
        self._assert_result_equal(expected, before)

        result = EliminateRankRoundTripRegion(enabled=True).call(self.ep)

        self.assertTrue(result.modified)
        actual = self.ep.module()(*self.forward_args, **self.forward_kwargs)
        self._assert_result_equal(before, actual)
        self.assertNotIn(source, graph.nodes)
        self.assertNotIn(old_producer, graph.nodes)
        self.assertIn(sink, graph.nodes)
        operand_reshape = next(
            n
            for n in graph.nodes
            if n.target == torch.ops.aten.reshape.default and n.args[0] is scale
        )
        self.assertEqual(list(operand_reshape.args[1]), [1, 3, 1, 4])
        new_producer = sink.args[0]
        self.assertEqual(new_producer.target, torch.ops.aten.mul.Tensor)
        self.assertEqual(new_producer.args, (x, operand_reshape))
        self.assertEqual(list(new_producer.meta["val"].shape), [2, 3, 1, 4])
        self.assertEqual(new_producer.meta["val"].dtype, torch.float32)
        self.assertEqual(list(sink.args[1]), [2, 3, 1, 4])
        output = next(n for n in graph.nodes if n.op == "output")
        self.assertEqual(output.args, ((sink,),))


class ExternalOperandShapeTest(unittest.TestCase):
    def test_rejects_unsupported_metadata(self):
        """Reject high-rank, missing, and non-tensor operand metadata directly."""
        test_pass = EliminateRankRoundTripRegion(enabled=True)
        mapping = RankMapping({0: 0, 1: 1, 2: 2}, 3)
        metadata_cases: tuple[dict[str, object], ...] = (
            {"val": torch.empty(1, 2, 3, 4)},
            {},
            {"val": 1.0},
        )
        for metadata in metadata_cases:
            with self.subTest(metadata=metadata):
                operand = torch.fx.Graph().placeholder("operand")
                operand.meta.update(metadata)
                self.assertEqual(
                    test_pass._external_operand_4d_shape(operand, mapping),
                    (False, None),
                )


class ReducedRankRegion(torch.nn.Module):
    def __init__(self, omit_keepdim=False):
        super().__init__()
        self.omit_keepdim = omit_keepdim

    def forward(self, x, scale, bias):
        y = x.reshape(2, 3, 4)
        if self.omit_keepdim:
            y = y.mean(dim=[0])
        else:
            y = y.mean(dim=[0], keepdim=False)
        y = y * scale
        if self.omit_keepdim:
            y = y.mean(dim=[0, 1])
        else:
            y = y.mean(dim=[0, 1], keepdim=False)
        y = y + bias
        return y.reshape(1, 2, 1, 1)

    def get_example_inputs(self):
        return (
            torch.arange(24, dtype=torch.float32).reshape(2, 3, 4, 1),
            torch.tensor([2.0], dtype=torch.float32),
            torch.tensor([0.25, 0.75], dtype=torch.float32).reshape(1, 2, 1),
        ), {}


class EliminateRankRoundTripRegionReducedRankTest(SinglePassValueTest):
    def test_reduced_rank_region_unchanged(self):
        for omit_keepdim in (False, True):
            with self.subTest(omit_keepdim=omit_keepdim):
                model = ReducedRankRegion(omit_keepdim)
                self.setup(model)
                self.ep = self.ep.run_decompositions()
                self.run_pass(ConvertLayoutOpToReshape())
                graph = self.ep.graph
                nodes_before = list(graph.nodes)
                graph_before = str(graph)
                x, scale, bias, source, mean, mul, mean_1, add, sink, output = (
                    nodes_before
                )
                self.assertEqual([n.op for n in (x, scale, bias)], ["placeholder"] * 3)
                self.assertEqual(list(scale.meta["val"].shape), [1])
                self.assertEqual(source.target, torch.ops.aten.reshape.default)
                self.assertEqual(source.args, (x, [2, 3, 4]))
                self.assertEqual(mean.target, torch.ops.aten.mean.dim)
                self.assertEqual(mean_1.target, torch.ops.aten.mean.dim)
                # Export may canonicalize explicit False to the omitted default.
                # Inspect ATen arguments rather than infer coverage from model syntax.
                for node in (mean, mean_1):
                    keepdim = (
                        node.args[2]
                        if len(node.args) >= 3
                        else node.kwargs.get("keepdim", False)
                    )
                    self.assertIs(keepdim, False)
                self.assertEqual(mean.args[:2], (source, [0]))
                self.assertEqual(mul.args, (mean, scale))
                self.assertEqual(mean_1.args[:2], (mul, [0, 1]))
                self.assertEqual(add.args, (mean_1, bias))
                self.assertEqual(sink.target, torch.ops.aten.reshape.default)
                self.assertEqual(sink.args, (add, [1, 2, 1, 1]))
                self.assertEqual(output.args, ((sink,),))

                expected = model(*self.forward_args, **self.forward_kwargs)
                self.assertEqual(list(expected.shape), [1, 2, 1, 1])
                self.assertEqual(expected.dtype, torch.float32)
                self.assertTrue(
                    torch.equal(expected.flatten(), torch.tensor([23.25, 23.75]))
                )
                before = self.ep.module()(*self.forward_args, **self.forward_kwargs)
                self._assert_result_equal(expected, before)

                result = EliminateRankRoundTripRegion(enabled=True).call(self.ep)

                self.assertFalse(result.modified)
                self.assertEqual(str(graph), graph_before)
                self.assertEqual(list(graph.nodes), nodes_before)
                after = self.ep.module()(*self.forward_args, **self.forward_kwargs)
                self._assert_result_equal(expected, after)

    def test_mean_keepdim_preflight(self):
        # Exercise actual FX args/kwargs forms directly: export can normalize them.
        cases: tuple[
            tuple[tuple[bool | int, ...], dict[str, torch.fx.node.Argument], bool], ...
        ] = (
            ((), {}, False),
            ((False,), {}, False),
            ((), {"keepdim": False}, False),
            ((True,), {}, True),
            ((), {"keepdim": True}, True),
            ((False,), {"keepdim": True}, False),
            ((1,), {}, False),
        )
        for keepdim_args, kwargs, matches in cases:
            with self.subTest(args=keepdim_args, kwargs=kwargs):
                graph = torch.fx.Graph()
                x = graph.placeholder("x")
                x.meta["val"] = torch.empty(2, 3, 4, 1)
                bias = graph.placeholder("bias")
                bias.meta["val"] = torch.empty(1, 3, 4)
                source = graph.call_function(
                    torch.ops.aten.reshape.default, (x, [2, 3, 4])
                )
                source.meta["val"] = torch.empty(2, 3, 4)
                mean = graph.call_function(
                    torch.ops.aten.mean.dim, (source, [0], *keepdim_args), kwargs
                )
                mean.meta["val"] = (
                    torch.empty(1, 3, 4) if matches else torch.empty(3, 4)
                )
                add = graph.call_function(torch.ops.aten.add.Tensor, (mean, bias))
                add.meta["val"] = torch.empty(1, 3, 4)
                sink = graph.call_function(
                    torch.ops.aten.reshape.default, (add, [1, 3, 4, 1])
                )
                graph.output(sink)
                before = str(graph)
                test_pass = EliminateRankRoundTripRegion(enabled=True)
                matched = test_pass._match_reshape_4d_to_3d(source)
                self.assertIsNotNone(matched)
                assert matched is not None
                original_4d, mapping = matched
                region = test_pass._collect_region(source, original_4d, mapping)
                self.assertEqual(region is not None, matches)
                self.assertEqual(str(graph), before)
