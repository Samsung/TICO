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

"""Operation-local source references for quantized Gemma4 artifact tests.

A decoder-wide output quantum is not an error bound: upstream rounding can
cross several later thresholds. Instead, compare each source operation on the
saved graph's preceding boundaries, then replay that boundary into source FX.
The allowance consists of one quantization round trip plus an operation-specific
FP32 roundoff bound. No allowance propagates across an observer boundary.
"""

import inspect
from typing import Any

import numpy as np
import torch

from tico.circle.runtime import CircleReferenceRuntime
from tico.circle.runtime.program import RuntimeTensor
from tico.circle.runtime.quantization import quantized_range
from torch import nn
from torch.fx import Interpreter, Node

_COMPUTE = {
    "ADD",
    "SUB",
    "MUL",
    "DIV",
    "FULLY_CONNECTED",
    "BATCH_MATMUL",
    "SOFTMAX",
    "GELU",
    "RMS_NORM",
    "CUSTOM(SDPA)",
    "TANH",
    "AVERAGE_POOL_2D",
    "NEG",
}
_TRANSPARENT = {
    "aten.to.dtype",
    "aten.to.dtype_layout",
    "aten.to.device",
    "aten.detach.default",
    "aten.alias.default",
}


def _gamma(count: int) -> float:
    # Standard forward-error factor for count rounded FP32 operations.
    unit = torch.finfo(torch.float32).eps / 2
    return count * unit / (1 - count * unit)


def _tensor(value: Any) -> torch.Tensor:
    return torch.as_tensor(value).detach().cpu().double()


def _operation_roundoff(node: Node, args: tuple, value: torch.Tensor) -> torch.Tensor:
    """Bound differences between two FP32 implementations on identical inputs.

    Dot products use the absolute product sum (so cancellation is covered).
    RMSNorm counts its square/reduction/rsqrt/products; SDPA additionally uses
    the softmax l-infinity to l-one Lipschitz bound. Elementwise transcendental
    kernels allow elementary-operation rounding in their defining formula.
    """
    target = str(node.target)
    result = value.detach().double()
    if target == "aten.linear.default":
        x, weight = _tensor(args[0]), _tensor(args[1])
        magnitude = x.abs() @ weight.abs().T
        if len(args) > 2 and args[2] is not None:
            magnitude += _tensor(args[2]).abs()
        return 2 * _gamma(x.shape[-1] + 2) * magnitude
    if target in {"aten.matmul.default", "aten.bmm.default", "aten.mm.default"}:
        left, right = _tensor(args[0]), _tensor(args[1])
        return 2 * _gamma(left.shape[-1] + 1) * (left.abs() @ right.abs())
    if target == "aten.avg_pool2d.default":
        kernel = args[1]
        count = kernel * kernel if isinstance(kernel, int) else kernel[0] * kernel[1]
        # A pool sums up to K terms and divides by its divisor. Pooling the
        # absolute inputs bounds cancellation, including padded border windows.
        magnitude = nn.functional.avg_pool2d(_tensor(args[0]).abs(), *args[1:])
        return 2 * _gamma(count + 2) * magnitude
    if target == "circle_custom.rms_norm.default":
        # n squares/reduction terms, mean, epsilon add, rsqrt, and two
        # products; n+6 bounds either implementation, hence the factor two.
        return 2 * _gamma(args[0].shape[-1] + 6) * result.abs()
    if target == "circle_custom.sdpa.default":
        query, key, values = (_tensor(v) for v in args[:3])
        heads = query.shape[2] // key.shape[2]
        q = query.permute(0, 2, 1, 3)
        k = key.permute(0, 2, 3, 1).repeat_interleave(heads, dim=1)
        v = values.permute(0, 2, 1, 3).repeat_interleave(heads, dim=1)
        scale = abs(float(args[4]))
        score_error = _gamma(query.shape[-1] + 2) * (q.abs() @ k.abs()) * scale
        score_error = score_error.amax(-1, keepdim=True)
        maximum_v = v.abs().amax(-2, keepdim=True)
        error = (2 * score_error + _gamma(4 * key.shape[1] + 8)) * maximum_v
        return (2 * error).permute(0, 2, 1, 3).expand_as(result)
    if "softmax" in target:
        # Subtract max, exp and reduction/division each contribute rounding.
        # Four terms per key plus eight scalar/product roundings cover the
        # source FP32 path and the FLOAT64-then-FP32 saved reference.
        return 2 * _gamma(4 * args[0].shape[-1] + 8) * result.abs()
    if target == "aten.gelu.default":
        # tanh has derivative <=1. The tanh-GELU formula contains x and x^3;
        # multiplication by x yields this absolute (cancellation-safe) bound.
        # 20 counts two x^3 products, coefficient multiply, add, sqrt(2/pi)
        # multiply, tanh, add, and two final multiplies, allowing one rounding
        # for each constant and each transcendental implementation as well.
        x = _tensor(args[0]).abs()
        return 2 * _gamma(20) * (x + x.pow(4))
    if target == "aten.tanh.default":
        return 2 * _gamma(2) * torch.ones_like(result)
    if target in {"aten.add.Tensor", "aten.sub.Tensor"}:
        return 2 * _gamma(1) * (_tensor(args[0]).abs() + _tensor(args[1]).abs())
    if target in {
        "aten.mul.Tensor",
        "aten.mul.Scalar",
        "aten.div.Tensor",
        "aten.div.Scalar",
    }:
        return 2 * _gamma(1) * result.abs()
    # Layout and indexing operations are exact, as are stored constants.
    return torch.zeros_like(result)


def _assert_boundary(
    raw: torch.Tensor,
    actual: np.ndarray,
    tensor: RuntimeTensor,
    error: torch.Tensor,
    *,
    name: str,
) -> None:
    expected = raw.detach().cpu().double().reshape(actual.shape)
    allowance = error.reshape(actual.shape)
    if tensor.is_quantized_integer:
        grid = tensor.quantization
        assert grid is not None
        scales = torch.tensor(grid.scale, dtype=torch.float64)
        zeros = torch.tensor(grid.zero_point, dtype=torch.float64)
        if scales.numel() > 1:
            shape = [1] * expected.ndim
            shape[grid.quantized_dimension] = scales.numel()
            scales, zeros = scales.reshape(shape), zeros.reshape(shape)
        low, high = quantized_range(tensor.tensor_type)
        observed32 = torch.from_numpy(np.array(actual, copy=True)).float()
        scales32, zeros32 = scales.float(), zeros.float()
        codes = torch.round(observed32 / scales32 + zeros32)
        assert torch.all(
            (codes >= low) & (codes <= high)
        ), f"Out-of-range code at {name}"
        reconstructed = (codes - zeros32) * scales32
        assert torch.equal(observed32, reconstructed), f"Off-grid saved boundary {name}"
        expected = torch.maximum(
            torch.minimum(expected, (high - zeros) * scales), (low - zeros) * scales
        )
        # Nearest integer rounding gives half a quantum; both quantizers may
        # choose different tie rules. FP32 division and dequantization each add
        # one rounding, including at large integer codes.
        allowance = allowance + scales / 2 + _gamma(2) * (expected.abs() + scales)
    observed = torch.from_numpy(np.array(actual, copy=True)).double()
    difference = (observed - expected).abs()
    assert torch.isfinite(observed).all(), f"Non-finite saved boundary {name}"
    assert torch.all(difference <= allowance), (
        f"Operation-local numerical reference failed at {name}: "
        f"max error={difference.max().item():.9g}, "
        f"max allowed={allowance.max().item():.9g}; "
        f"violations={int((difference > allowance).sum())}/{difference.numel()}"
    )


class _BoundaryReplay(Interpreter):
    def __init__(
        self,
        module: torch.fx.GraphModule,
        runtime: CircleReferenceRuntime,
        values: dict[int, np.ndarray],
    ):
        super().__init__(module)
        self.runtime, self.values = runtime, values
        self.named = {
            t.name.rsplit("::", 1)[-1]: t
            for t in runtime.program.tensors
            if t.index in values
        }
        self.checked: set[int] = set()
        self.origins: dict[Node, RuntimeTensor] = {}
        self.producers = {
            out: op for op in runtime.program.operators for out in op.outputs
        }

    def _quantized_neg_input(self, node: Node, args: tuple) -> torch.Tensor | None:
        """Replay a source-observed RoPE slice through its saved consumer edge.

        ATen split/getitem lowers to Circle slices with different names. Match
        this boundary by the NEG consumer, require its exact frozen source grid,
        and check one quantization round trip before replaying. Otherwise a
        ties-even/away difference in the preceding FQ is misattributed to NEG.
        """
        if "fake_quantize_per_tensor_affine" not in str(node.target):
            return None
        for user in node.users:
            if str(user.target) != "aten.neg.default" or user.args[0] is not node:
                continue
            result = self.named.get(user.name)
            operator = self.producers.get(result.index) if result is not None else None
            if operator is None or operator.name != "NEG":
                continue
            tensor = self.runtime.program.tensor(operator.inputs[0])
            grid = tensor.quantization
            assert grid is not None, f"Missing saved NEG input grid at {node.name}"
            assert (
                list(grid.scale) == _tensor(args[1]).flatten().tolist()
            ), f"Wrong saved NEG input scale at {node.name}"
            assert (
                list(grid.zero_point) == _tensor(args[2]).flatten().tolist()
            ), f"Wrong saved NEG input zero point at {node.name}"
            assert quantized_range(tensor.tensor_type) == tuple(
                args[3:5]
            ), f"Wrong saved NEG input range at {node.name}"
            observed = self.values[tensor.index]
            _assert_boundary(
                args[0],
                observed,
                tensor,
                torch.zeros_like(args[0]).double(),
                name=node.name,
            )
            self.checked.add(tensor.index)
            self.origins[node] = tensor
            return torch.from_numpy(np.array(observed, copy=True)).reshape(
                args[0].shape
            )
        return None

    def _quantized_linear_bias(self, node: Node, args: tuple) -> torch.Tensor | None:
        """Validate the converter's bias grid and replay its exact stored value.

        QuantizeBias converts FP32 parameter biases to INT64 for A16 or INT32
        for U8, using the input scale times each output-channel weight scale.
        Eager QuantLinear leaves this bias floating. Validate that deliberate
        representation change before comparing arithmetic on identical operands.
        """
        if (
            str(node.target) != "aten.linear.default"
            or len(args) < 3
            or not isinstance(node.args[2], Node)
            or not isinstance(args[2], torch.Tensor)
            or args[2].dtype != torch.float32
        ):
            return None
        tensor = self.named.get(node.name)
        operator = self.producers.get(tensor.index) if tensor is not None else None
        if operator is None or operator.name != "FULLY_CONNECTED":
            return None
        if len(operator.inputs) < 3 or operator.inputs[2] < 0:
            return None
        source, weight, bias = (
            self.runtime.program.tensor(index) for index in operator.inputs[:3]
        )
        if not bias.is_quantized_integer:
            return None
        assert bias.constant is not None, f"Nonconstant saved bias at {node.name}"
        input_grid, weight_grid, bias_grid = (
            source.quantization,
            weight.quantization,
            bias.quantization,
        )
        assert (
            input_grid is not None and weight_grid is not None and bias_grid is not None
        )
        assert len(input_grid.scale) == 1, f"Invalid input bias grid at {node.name}"
        raw = args[2].detach().cpu().numpy()
        assert raw.shape == bias.shape, f"Bias shape differs at {node.name}"
        assert (
            len(weight_grid.scale) == raw.size
        ), f"Invalid weight bias grid at {node.name}"
        assert (
            weight_grid.quantized_dimension == 0
        ), f"Invalid bias weight axis at {node.name}"
        if source.dtype == np.dtype("int16"):
            expected_dtype: np.dtype[Any] = np.dtype("int64")
        else:
            assert source.dtype == np.dtype(
                "uint8"
            ), f"Unsupported bias input dtype at {node.name}"
            expected_dtype = np.dtype("int32")
        assert bias.dtype == expected_dtype, f"Wrong saved bias dtype at {node.name}"
        scales = np.asarray(input_grid.scale, dtype=np.float32) * np.asarray(
            weight_grid.scale, dtype=np.float32
        )
        assert np.all(
            np.isfinite(scales) & (scales > 0)
        ), f"Invalid bias scales at {node.name}"
        assert (
            bias_grid.quantized_dimension == 0
        ), f"Wrong saved bias axis at {node.name}"
        np.testing.assert_array_equal(
            np.asarray(bias_grid.scale, dtype=np.float32),
            scales,
            err_msg=f"Wrong saved bias scale product at {node.name}",
        )
        np.testing.assert_array_equal(
            np.asarray(bias_grid.zero_point),
            np.zeros(raw.size, dtype=np.int64),
            err_msg=f"Wrong saved bias zero point at {node.name}",
        )
        # QuantizeBias specifies FP32 division followed by ties-to-even rounding
        # and integer saturation. Compute it independently with NumPy, including
        # endpoint assignment that avoids a FLOAT64-rounded INT64_MAX cast.
        with np.errstate(over="ignore"):
            rounded = np.rint(raw / scales).astype(np.float64)
        assert not np.any(np.isnan(rounded)), f"Nonfinite source bias at {node.name}"
        limits = np.iinfo(expected_dtype)
        at_low, at_high = rounded <= limits.min, rounded >= limits.max
        interior = ~(at_low | at_high)
        codes = np.empty(raw.shape, dtype=expected_dtype)
        codes[at_low], codes[at_high] = limits.min, limits.max
        codes[interior] = rounded[interior].astype(expected_dtype)
        np.testing.assert_array_equal(
            bias.constant, codes, err_msg=f"Wrong saved bias codes at {node.name}"
        )
        expected = codes.astype(np.float32) * scales
        np.testing.assert_array_equal(
            self.values[bias.index],
            expected,
            err_msg=f"Wrong saved bias trace at {node.name}",
        )
        return torch.from_numpy(expected.copy())

    def _check_operands(self, node: Node, args: tuple, tensor: RuntimeTensor) -> None:
        """Prove source arithmetic sees the same values, including constants."""
        operator = self.producers.get(tensor.index)
        if operator is None:
            return
        target = str(node.target)
        arities = {
            "aten.linear.default": 2,
            "circle_custom.rms_norm.default": 2,
            "circle_custom.sdpa.default": 3,
            "aten.matmul.default": 2,
            "aten.bmm.default": 2,
            "aten.mm.default": 2,
            "aten.add.Tensor": 2,
            "aten.sub.Tensor": 2,
            "aten.mul.Tensor": 2,
            "aten.div.Tensor": 2,
            "aten.gelu.default": 1,
            "aten._softmax.default": 1,
            "aten.softmax.int": 1,
            "aten.tanh.default": 1,
            "aten.avg_pool2d.default": 1,
            "aten.neg.default": 1,
        }
        arity = arities.get(target, 0)
        if target == "aten.linear.default" and len(args) > 2 and args[2] is not None:
            arity = 3
        for position in range(arity):
            source = args[position]
            if not isinstance(source, torch.Tensor):
                continue
            observed = torch.from_numpy(
                np.array(self.values[operator.inputs[position]], copy=True)
            )
            if target == "aten.avg_pool2d.default" and position == 0:
                # ATen pooling uses NCHW; the serialized operator uses NHWC.
                source = source.permute(0, 2, 3, 1)
            assert (
                source.numel() == observed.numel()
            ), f"Operand shape differs at {node.name}:{position}"
            torch.testing.assert_close(
                source.reshape(observed.shape),
                observed,
                atol=0,
                rtol=0,
                msg=f"Different local operands at {node.name}:{position}",
            )

    def run_node(self, node: Node) -> Any:
        arguments, _ = self.fetch_args_kwargs_from_env(node)
        args = tuple(arguments)
        target = str(node.target)
        neg_input = self._quantized_neg_input(node, args)
        if neg_input is not None:
            return neg_input
        if target == "aten.cat.default" and len(args[0]) == 1:
            # A one-input concat is an exact identity. DCE/concatenation folding
            # can remove it and renumber later Circle CONCATENATION tensors,
            # so its source basename is not a reliable saved-boundary identity.
            result = super().run_node(node)
            sources = node.args[0]
            assert isinstance(sources, (tuple, list))
            source = sources[0]
            if isinstance(source, Node) and source in self.origins:
                self.origins[node] = self.origins[source]
            return result
        if "fake_quantize_per_" in target and isinstance(node.args[0], Node):
            origin = self.origins.get(node.args[0])
            if origin is not None:
                # Only substitute a source observer when it is the same frozen
                # domain carried by the saved tensor. Never alter its qparams.
                grid = origin.quantization
                assert grid is not None
                scales, zeros = _tensor(args[1]).flatten(), _tensor(args[2]).flatten()
                if scales.tolist() == list(grid.scale) and zeros.tolist() == list(
                    grid.zero_point
                ):
                    self.origins[node] = origin
                    return torch.from_numpy(
                        np.array(self.values[origin.index], copy=True)
                    ).reshape(args[0].shape)
        bias = self._quantized_linear_bias(node, args)
        if bias is None:
            result = super().run_node(node)
        else:
            bias_node = node.args[2]
            assert isinstance(bias_node, Node)
            original_bias = self.env[bias_node]
            self.env[bias_node] = bias
            try:
                result = super().run_node(node)
            finally:
                # Shared source parameters retain their original values for
                # other uses, which may have a different quantized bias grid.
                self.env[bias_node] = original_bias
            args = (*args[:2], bias, *args[3:])
        tensor = self.named.get(node.name)
        if tensor is None:
            # ATen decomposition flattens leading batch/head dimensions for
            # matmul and replaces softmax with its canonical primitive. The
            # operation order and suffix are preserved by this lowering.
            alias = node.name
            if alias == "matmul" or alias.startswith("matmul_"):
                alias = alias.replace("matmul", "bmm", 1)
            elif alias == "softmax" or alias.startswith("softmax_"):
                alias = "_" + alias
            elif alias == "avg_pool2d" or alias.startswith("avg_pool2d_"):
                alias = alias.replace("avg_pool2d", "avgpool2d", 1)
            tensor = self.named.get(alias)
        if target in {"aten.mul.Tensor", "aten.mul.Scalar"}:
            producer = self.producers.get(tensor.index) if tensor is not None else None
            if producer is not None and producer.name == "RESHAPE":
                preceding = self.producers.get(producer.inputs[0])
                if preceding is not None and preceding.name == "MUL":
                    # O1 moves a scalar MUL before a reshape. Validate that
                    # arithmetic output directly, not only its layout alias.
                    tensor = self.runtime.program.tensor(producer.inputs[0])
            if tensor is None:
                stack = node.meta.get("nn_module_stack", {})
                scope = next(reversed(stack.values()))[1] if stack else None
                candidates = [
                    self.runtime.program.tensor(op.outputs[0])
                    for op in self.runtime.program.operators
                    if op.name == "MUL"
                    and op.outputs[0] not in self.checked
                    and self.runtime.program.tensor(op.outputs[0]).name.split("::")[0]
                    == scope
                ]
                if len(candidates) == 1:
                    # Spatial-pool scaling can move before both layout ops,
                    # losing the source name. Its module owns one scalar MUL;
                    # exact operand checks establish the mapping independently.
                    tensor = candidates[0]
        if tensor is not None and isinstance(result, torch.Tensor):
            observed = self.values[tensor.index]
            if result.numel() == observed.size:
                if node.op == "placeholder":
                    error = torch.zeros_like(result).double()
                else:
                    self._check_operands(node, args, tensor)
                    error = _operation_roundoff(node, args, result)
                pool_layout = target == "aten.avg_pool2d.default"
                reference = result.permute(0, 2, 3, 1) if pool_layout else result
                allowance = error.permute(0, 2, 3, 1) if pool_layout else error
                _assert_boundary(reference, observed, tensor, allowance, name=node.name)
                self.checked.add(tensor.index)
                self.origins[node] = tensor
                # Quantization occurs at the next source observer; replaying the
                # saved semantic value here also handles removed redundant FQs.
                replay = torch.from_numpy(np.array(observed, copy=True))
                if pool_layout:
                    return replay.permute(0, 3, 1, 2)
                return replay.reshape(result.shape)
        if target in _TRANSPARENT and node.args and isinstance(node.args[0], Node):
            origin = self.origins.get(node.args[0])
            if origin is not None:
                self.origins[node] = origin
        return result


def assert_stage_numerical_reference(
    stage: Any,
    original: nn.Module | None,
    args: tuple,
    kwargs: dict | None = None,
    *,
    exported_program: torch.export.ExportedProgram | None = None,
    trace_values: dict[int, np.ndarray] | None = None,
    actual_outputs: Any = None,
) -> set[str]:
    """Check every saved computational boundary and every returned tensor.

    ``trace_values`` permits a negative test to corrupt one saved boundary and
    prove the reference detects it. It is never used to construct expectations.
    ``exported_program`` avoids re-exporting a source stage for repeated calls.
    ``actual_outputs`` checks the hooked stage return against the runtime trace,
    including the tensor order, shapes, dtype, and exact semantic values.
    """
    kwargs = kwargs or {}
    bound = stage.input_spec.bind(args, kwargs, check=False)
    traced = stage.runtime.run(bound, mode=stage.execution_mode, trace=True)
    assert traced.tensor_values is not None
    if actual_outputs is not None:
        actual_flat, _ = torch.utils._pytree.tree_flatten(actual_outputs)
        assert len(actual_flat) == len(
            traced.outputs
        ), "Saved stage output count differs from its trace"
        for position, (actual, traced_value) in enumerate(
            zip(actual_flat, traced.outputs)
        ):
            torch.testing.assert_close(
                actual,
                torch.from_numpy(np.array(traced_value, copy=True)),
                atol=0,
                rtol=0,
                msg=f"Saved stage returned output {position} differs from its trace",
            )
    values = traced.tensor_values if trace_values is None else trace_values
    if exported_program is None:
        assert original is not None
        exported_program = torch.export.export(original, args, kwargs, strict=False)
    source_module = exported_program.module()
    source_module.graph.eliminate_dead_code()
    source_module.recompile()
    interpreter = _BoundaryReplay(source_module, stage.runtime, values)
    # Ordinary decode explicitly passes past_key_value=None while finalize may
    # omit that default. A cached EP must retain its original keyword order and
    # optional leaves; flattening the new call's dictionary shifts placeholders.
    template_args, template_kwargs = exported_program.example_inputs
    if original is not None:
        signature = inspect.signature(original.forward)
        binding = signature.bind(*args, **kwargs)
        binding.apply_defaults()
        parameter_names = tuple(signature.parameters)
        source_args = tuple(
            binding.arguments[name] for name in parameter_names[: len(template_args)]
        )
        source_kwargs = {name: binding.arguments[name] for name in template_kwargs}
    else:
        assert len(args) == len(template_args)
        source_args = args
        source_kwargs = {
            name: kwargs.get(name, template)
            for name, template in template_kwargs.items()
        }
    assert exported_program.call_spec.in_spec is not None
    flat_args = exported_program.call_spec.in_spec.flatten_up_to(
        (source_args, source_kwargs)
    )
    result = interpreter.run(*flat_args)
    required = {
        output
        for op in stage.runtime.program.operators
        if op.name in _COMPUTE
        for output in op.outputs
        if not stage.runtime.program.tensor(output).is_constant
    }
    missing = required - interpreter.checked
    assert (
        not missing
    ), f"Unchecked saved computational boundaries: {[stage.runtime.program.tensor(i).name for i in sorted(missing)]}"
    flattened, _ = torch.utils._pytree.tree_flatten(result)
    assert len(flattened) == len(traced.outputs)
    # Outputs generally alias a checked boundary through exact shape changes.
    # This equality proves that every returned hidden/K/V tensor is covered.
    for source, index in zip(flattened, stage.runtime.program.outputs):
        torch.testing.assert_close(
            source, torch.from_numpy(np.array(values[index], copy=True)), atol=0, rtol=0
        )
    return {
        stage.runtime.program.tensor(i).name.rsplit("::", 1)[-1]
        for i in interpreter.checked
    }
