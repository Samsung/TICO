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
        result = super().run_node(node)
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
            tensor = self.named.get(alias)
        if tensor is not None and isinstance(result, torch.Tensor):
            observed = self.values[tensor.index]
            if result.numel() == observed.size:
                if node.op == "placeholder":
                    error = torch.zeros_like(result).double()
                else:
                    self._check_operands(node, args, tensor)
                    error = _operation_roundoff(node, args, result)
                _assert_boundary(result, observed, tensor, error, name=node.name)
                self.checked.add(tensor.index)
                self.origins[node] = tensor
                # Quantization occurs at the next source observer; replaying the
                # saved semantic value here also handles removed redundant FQs.
                return torch.from_numpy(np.array(observed, copy=True)).reshape(
                    result.shape
                )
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
    interpreter = _BoundaryReplay(exported_program.module(), stage.runtime, values)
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
