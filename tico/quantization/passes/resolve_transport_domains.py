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

"""Resolve requested quantization boundaries before erasing their provenance."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch.export import ExportedProgram

from tico.passes import ops
from tico.quantization.passes.legalize_quantized_clamp import clamp_observers
from tico.quantization.passes.preserve_embedding_quantization import (
    EXPLICIT_EMBEDDING,
    FLOAT_EMBEDDING,
)
from tico.quantization.passes.propagate_qparam_forward import (
    propagate_arithmetic_domain,
)
from tico.quantization.passes.transport_domains import (
    can_represent_domain,
    can_represent_literal,
    constant_tensors,
    is_transport,
    map_transport_domain,
    same_domain,
    TensorDomain,
    transport_inputs,
    validate_quantize,
)
from tico.serialize.quant_param import QPARAM_KEY, QuantParam
from tico.utils.errors import NotYetSupportedError
from tico.utils.mx.dtypes import (
    assert_supported_mx_export_options,
    is_mx_dtype,
    mx_dtype_from_elem_format,
    normalize_mx_axis,
    normalize_mx_elem_format,
)
from tico.utils.passes import PassBase, PassResult
from tico.utils.utils import get_quant_dtype, quant_min_max, quant_storage_dtype
from tico.utils.validate_args_kwargs import (
    DequantizePerTensorArgs,
    QuantizePerTensorArgs,
)


def _schema(node: torch.fx.Node) -> str:
    return getattr(getattr(node.target, "_schema", None), "name", "")


def _unresolved_quantization_boundary(node: torch.fx.Node) -> bool:
    """Missing metadata never authorizes inference across an explicit boundary.

    Weight DQ domains become authoritative only after RemoveWeightDequantOp
    can materialize their constant carriers. Preserve consumer quantizers until
    that domain is known, including during standalone resolver calls.
    """
    name = _schema(node)
    return QPARAM_KEY not in node.meta and name.startswith(
        (
            "quantized_decomposed::quantize",
            "quantized_decomposed::dequantize",
            "circle_custom::quantize",
            "circle_custom::dequantize",
        )
    )


def _assign(node: torch.fx.Node, domain: QuantParam) -> None:
    node.meta[QPARAM_KEY] = copy.deepcopy(domain)


def _uniform_inputs(inputs: list[torch.fx.Node]) -> bool:
    """A concat can copy the source grid only when every operand proves it."""
    return all(QPARAM_KEY in source.meta for source in inputs) and all(
        same_domain(inputs[0].meta[QPARAM_KEY], source.meta[QPARAM_KEY])
        for source in inputs[1:]
    )


def _concat_fallback(inputs: list[torch.fx.Node]) -> QuantParam | None:
    """Choose the ordinary copy grid before encoding any float operands."""
    known = [source.meta[QPARAM_KEY] for source in inputs if QPARAM_KEY in source.meta]
    if not known:
        return None
    if all(same_domain(known[0], domain) for domain in known[1:]):
        return known[0]
    if all(
        domain.dtype == "int16"
        and domain.quantized_dimension is None
        and domain.scale is not None
        and len(domain.scale) == 1
        for domain in known
    ):
        return max(known, key=lambda domain: domain.scale[0])
    return None


def _grid_key(domain: QuantParam):
    """Stable tie break for otherwise interchangeable per-tensor grids."""
    return domain.dtype, domain.scale, domain.zero_point


def _concat_storage_domains(
    node: torch.fx.Node,
    inputs: list[torch.fx.Node],
    requests: dict[TensorDomain, QuantParam],
    constants: dict[torch.fx.Node, torch.Tensor],
    *,
    raw: bool,
) -> tuple[QuantParam, dict[TensorDomain, QuantParam]]:
    """Select storage and retain the other proven representations of its values."""
    fallback = _concat_fallback(inputs) if raw else None
    candidates = dict(requests)
    if fallback is not None:
        candidates[TensorDomain.from_qparam(fallback)] = fallback
    operands = set(inputs)
    known = [src.meta[QPARAM_KEY] for src in operands if QPARAM_KEY in src.meta]
    literals = [
        src
        for src in operands
        if QPARAM_KEY not in src.meta and not src.meta.get(FLOAT_EMBEDDING)
    ]
    exact = {}
    for grid, domain in candidates.items():
        if not all(
            src in constants and can_represent_literal(constants[src], domain)
            for src in literals
        ):
            if domain is fallback:
                fallback = None
            continue
        if len(known) + len(literals) == len(operands) and all(
            can_represent_domain(source, domain) for source in known
        ):
            exact[grid] = domain
    if fallback is not None:
        # Preserve ordinary mixed INT16 and protected embedding contracts.
        return fallback, exact
    if exact:
        return min(exact.values(), key=_grid_key), exact
    if requests and not raw:
        # Each request can quantize its own inputs, independently of the others.
        return min(requests.values(), key=_grid_key), {}
    raise NotYetSupportedError(
        f"Concat {node.name} has no safe domain for a raw or arithmetic user. "
        "Specify a domain for the shared output."
    )


def _residual_uses(nodes: list[torch.fx.Node]) -> set[torch.fx.Node]:
    """Find values observed without passing through a requested grid."""
    residual: set[torch.fx.Node] = set()
    for node in reversed(nodes):
        if node.target == torch.ops.quantized_decomposed.quantize_per_tensor.default:
            continue
        if is_transport(node) or node.target == torch.ops.aten.split_with_sizes.default:
            # A known grid is a boundary. Otherwise trace raw outputs and
            # arithmetic operands back through shared layouts and split tuples.
            if QPARAM_KEY in node.meta or node not in residual:
                continue
        residual.update(node.all_input_nodes)
    return residual


def _arg(node: torch.fx.Node, index: int):
    if index < len(node.args):
        return node.args[index]
    argument = getattr(node.target, "_schema").arguments[index]
    return node.kwargs.get(argument.name, argument.default_value)


def _mx_options(node: torch.fx.Node) -> tuple[str, int, str, str]:
    source = _arg(node, 0)
    assert isinstance(source, torch.fx.Node)
    if _schema(node) == "circle_custom::dequantize_mx":
        source = _arg(source, 0)
        assert isinstance(source, torch.fx.Node)
    element, raw_axis = _arg(node, 1), _arg(node, 2)
    assert isinstance(element, str) and isinstance(raw_axis, int)
    elem_format = normalize_mx_elem_format(element)
    axis = normalize_mx_axis(raw_axis, source.meta["val"].ndim)
    method, rounding = _arg(node, 3), _arg(node, 4)
    assert isinstance(method, str) and isinstance(rounding, str)
    assert_supported_mx_export_options(
        elem_format=elem_format, shared_exp_method=method, round=rounding
    )
    return elem_format, axis, method, rounding


@dataclass(frozen=True)
class QuantizationRequest:
    """One marker destination and executable effect, not a storage assignment."""

    quantize: torch.fx.Node
    dequantize: torch.fx.Node
    source: torch.fx.Node
    domain: QuantParam
    effect: tuple
    preserve_clipping: bool


def _requests(graph: torch.fx.Graph) -> list[QuantizationRequest]:
    result = []
    effect: tuple
    for dq in graph.nodes:
        schema = _schema(dq)
        if (
            schema == "quantized_decomposed::dequantize_per_tensor"
            and dq.target
            == torch.ops.quantized_decomposed.dequantize_per_tensor.default
        ):
            q = _arg(dq, 0)
            assert isinstance(q, torch.fx.Node)
            if q.target != torch.ops.quantized_decomposed.quantize_per_tensor.default:
                continue
            qa = QuantizePerTensorArgs(*[_arg(q, i) for i in range(6)])
            if dq.kwargs.get("out_dtype") is not None:
                raise NotYetSupportedError(
                    f"Quantization request {dq.name}: explicit Dequantize out_dtype is unsupported; it cannot be discarded during folding."
                )
            da = DequantizePerTensorArgs(*[_arg(dq, i) for i in range(6)])
            if (qa.scale, qa.zero_p, qa.dtype, qa.quant_min, qa.quant_max) != (
                da.scale,
                da.zero_point,
                da.dtype,
                da.quant_min,
                da.quant_max,
            ):
                continue
            domain = QuantParam(
                dtype=get_quant_dtype(qa.quant_min, qa.quant_max),
                scale=[qa.scale],
                zero_point=[qa.zero_p],
            )
            effect = (qa.quant_min, qa.quant_max, qa.dtype)
            preserve = bool(q.meta.get("_preserve_affine_clipping")) or (
                domain.dtype == "int16" and qa.quant_min == -32767
            )
            if preserve:
                q.meta["_preserve_affine_clipping"] = True
        elif schema == "circle_custom::dequantize_mx":
            q = _arg(dq, 0)
            assert isinstance(q, torch.fx.Node)
            if _schema(q) != "circle_custom::quantize_mx" or _mx_options(
                q
            ) != _mx_options(dq):
                continue
            options = _mx_options(q)
            domain = QuantParam(
                dtype=mx_dtype_from_elem_format(options[0]),
                quantized_dimension=options[1],
            )
            effect, preserve = options, False
        else:
            continue
        source = _arg(q, 0)
        assert isinstance(source, torch.fx.Node)
        result.append(QuantizationRequest(q, dq, source, domain, effect, preserve))
    return result


def _insert_conversion(
    source: torch.fx.Node, domain: QuantParam, before: torch.fx.Node | None = None
) -> torch.fx.Node:
    """Create an affine conversion without retargeting its producer."""
    if (
        domain.quantized_dimension is not None
        or domain.dtype not in ("uint8", "int16", "uint4")
        or domain.scale is None
        or domain.zero_point is None
        or len(domain.scale) != 1
        or len(domain.zero_point) != 1
    ):
        raise NotYetSupportedError(
            f"Cannot convert transport edge from {source.name} to {domain}: only per-tensor affine uint8/int16/uint4 adapters are supported."
        )
    graph = source.graph
    context = (
        graph.inserting_before(before)
        if before is not None
        else graph.inserting_after(source)
    )
    with context:
        low, high = quant_min_max(domain.dtype)
        output = graph.call_function(
            torch.ops.quantized_decomposed.quantize_per_tensor.default,
            (
                source,
                float(domain.scale[0]),
                domain.zero_point[0],
                low,
                high,
                quant_storage_dtype(domain.dtype),
            ),
        )
    output.meta = dict(source.meta)
    output.meta.pop(FLOAT_EMBEDDING, None)
    output.meta.pop("_preserve_affine_clipping", None)
    _assign(output, domain)
    output.meta["val"] = torch.empty_like(
        source.meta["val"], dtype=quant_storage_dtype(domain.dtype)
    )
    return output


class ResolveTransportDomains(PassBase):
    """Inventory, resolve and lower quantization requests as one phase.

    Plans retain small effect descriptors, never weights or calibration values.
    The late refresh rebuilds assignments from live nodes; surviving quantizers
    retain their executable range/clipping effects instead of inferring them
    from tensor qparams after destructive rewrites.
    """

    def __init__(self):
        self.requests: tuple[QuantizationRequest, ...] = ()
        self._marker_quantizers: set[torch.fx.Node] = set()

    def call(self, exported_program: ExportedProgram) -> PassResult:
        graph = exported_program.graph
        nodes = list(graph.nodes)
        self._floating_constants = {
            node
            for node, value in constant_tensors(exported_program).items()
            if value.is_floating_point()
        }
        before = (
            str(graph),
            {
                node: (
                    copy.deepcopy(node.meta.get(QPARAM_KEY)),
                    node.meta.get("_preserve_affine_clipping"),
                )
                for node in nodes
            },
        )
        for node in nodes:
            if QPARAM_KEY in node.meta:
                continue
            if (
                node.target
                == torch.ops.quantized_decomposed.quantize_per_tensor.default
            ):
                args = QuantizePerTensorArgs(*[_arg(node, i) for i in range(6)])
                if (
                    get_quant_dtype(args.quant_min, args.quant_max) == "int16"
                    and args.quant_min == -32767
                ):
                    node.meta["_preserve_affine_clipping"] = True
                _assign(
                    node,
                    QuantParam(
                        dtype=get_quant_dtype(args.quant_min, args.quant_max),
                        scale=[args.scale],
                        zero_point=[args.zero_p],
                    ),
                )
            elif _schema(node) == "circle_custom::quantize_mx":
                options = _mx_options(node)
                _assign(
                    node,
                    QuantParam(
                        dtype=mx_dtype_from_elem_format(options[0]),
                        quantized_dimension=options[1],
                    ),
                )
        # Validate marker arguments before lowering can erase range/storage proof.
        for node in nodes:
            if (
                node.target
                == torch.ops.quantized_decomposed.quantize_per_tensor.default
            ):
                if _arg(node, 3) == -32767 and _arg(node, 4) == 32767:
                    node.meta["_preserve_affine_clipping"] = True
                validate_quantize(node)
        for node in nodes:
            domain = node.meta.get(QPARAM_KEY)
            if domain is not None and is_mx_dtype(domain.dtype):
                domain = copy.deepcopy(domain)
                if _schema(node) in {
                    "circle_custom::quantize_mx",
                    "circle_custom::dequantize_mx",
                }:
                    domain.quantized_dimension = _mx_options(node)[1]
                else:
                    domain.quantized_dimension = normalize_mx_axis(
                        domain.quantized_dimension, node.meta["val"].ndim
                    )
                _assign(node, domain)
        requests = _requests(graph)
        self.requests = tuple(requests)
        self._marker_quantizers.intersection_update(nodes)
        self._marker_quantizers.update(request.quantize for request in requests)
        self._request_sources = {request.source for request in requests}
        desired = {
            node: copy.deepcopy(node.meta[QPARAM_KEY])
            for node in nodes
            if is_transport(node) and QPARAM_KEY in node.meta
        }
        self._assigned_transport = set(desired)
        for request in requests:
            q, dq, source, domain = (
                request.quantize,
                request.dequantize,
                request.source,
                request.domain,
            )
            _assign(q, domain)
            if dq.meta.get(EXPLICIT_EMBEDDING):
                continue
            _assign(dq, domain)
            if source.target in ops.aten.clamp and not is_mx_dtype(domain.dtype):
                # Direct and transported Clamp requests need the same proof.
                continue
            if is_transport(source):
                # Affine marker requests are grouped during backward inference.
                # Keep bare assignments separate from independent consumers.
                if is_mx_dtype(domain.dtype):
                    desired.setdefault(source, domain)
            elif (
                not source.meta.get(FLOAT_EMBEDDING)
                and QPARAM_KEY not in source.meta
                and not _unresolved_quantization_boundary(source)
                and (
                    source not in self._floating_constants or is_mx_dtype(domain.dtype)
                )
            ):
                # First direct producer request retains the existing NPU input
                # policy; independent transport requests cannot win this race.
                _assign(source, domain)
        # Float literal regions retain shared real-valued consumers. Quantized
        # connections obtain separate encoded values during materialization.
        self._floating_constants = {
            node for node in self._floating_constants if QPARAM_KEY not in node.meta
        }
        for node in nodes:
            if (
                is_transport(node)
                and QPARAM_KEY not in node.meta
                and all(
                    source in self._floating_constants
                    for source in transport_inputs(node)
                )
            ):
                self._floating_constants.add(node)
        # Forward facts and input-derived arithmetic fallbacks outrank backward
        # transport demands. Interleave them in graph order so transports before
        # arithmetic, and alternating fallback/transport chains, are covered.
        self._forward_known_domains(exported_program, desired)
        self._infer_missing(exported_program, desired)
        for node in nodes:
            if (
                not is_transport(node)
                or node.meta.get(FLOAT_EMBEDDING)
                or node in self._floating_constants
            ):
                continue
            inputs = transport_inputs(node)
            destination = desired.get(node)
            if node.target == torch.ops.aten.cat.default:
                self._concat(node, inputs, destination)
                continue
            if not inputs or QPARAM_KEY not in inputs[0].meta:
                # Marker-derived MX requests retain their explicit Q on a real
                # float transport. A bare assignment cannot be silently erased.
                if destination is not None and node not in self._request_sources:
                    raise NotYetSupportedError(
                        f"Unproven transport source for {node.name}: cannot realize {destination} without an explicit Quantize boundary."
                    )
                node.meta.pop(QPARAM_KEY, None)
                continue
            actual = map_transport_domain(inputs[0].meta[QPARAM_KEY], node)
            _assign(node, actual)
            self._bare_request(node, actual, destination)
        self._lower(requests)
        # Late constant materialization can establish a previously unknown
        # transport grid after its DQ was lowered. Keep marker provenance until
        # final refresh so a now-proven identity does not survive as extra work.
        for quantize in self._marker_quantizers:
            if (
                quantize.target
                != torch.ops.quantized_decomposed.quantize_per_tensor.default
            ):
                continue
            source = _arg(quantize, 0)
            assert isinstance(source, torch.fx.Node)
            source_domain = source.meta.get(QPARAM_KEY)
            destination = quantize.meta.get(QPARAM_KEY)
            if (
                is_transport(source)
                and not source.meta.get(FLOAT_EMBEDDING)
                and source_domain is not None
                and destination is not None
                and same_domain(source_domain, destination)
                and not quantize.meta.get("_preserve_affine_clipping")
            ):
                quantize.replace_all_uses_with(source, propagate_meta=False)
        graph.eliminate_dead_code()
        graph.lint()
        exported_program.graph_module.recompile()
        after = (
            str(graph),
            {
                node: (
                    node.meta.get(QPARAM_KEY),
                    node.meta.get("_preserve_affine_clipping"),
                )
                for node in graph.nodes
            },
        )
        return PassResult(before != after)

    def _forward_known_domains(self, exported_program, desired, proposals=None):
        alternatives: dict[torch.fx.Node, dict[TensorDomain, torch.fx.Node]] = {}
        storage: dict[torch.fx.Node, dict[TensorDomain, QuantParam]] = {}
        constants = constant_tensors(exported_program) if proposals is not None else {}
        for node in list(exported_program.graph.nodes):
            if alternatives and node.target == torch.ops.aten.split_with_sizes.default:
                # getitem transports refer to the split's tensor input. Keep
                # the tuple itself unannotated on each alternative path.
                source = _arg(node, 0)
                for grid, split_input in alternatives.get(source, {}).items():
                    with node.graph.inserting_before(node):
                        split = node.graph.node_copy(node)
                        split.replace_input_with(source, split_input)
                    alternatives.setdefault(node, {})[grid] = split
                continue
            if not is_transport(node):
                if node.target in ops.aten.clamp and QPARAM_KEY not in node.meta:
                    # The input grid is provisional until we know the bounds
                    # and all uses. In the second walk the input may itself
                    # have just acquired a domain from an upstream proposal.
                    if proposals is None:
                        continue
                    source = _arg(node, 0)
                    if (
                        QPARAM_KEY in source.meta
                        and not source.meta.get(FLOAT_EMBEDDING)
                        and not node.meta.get(FLOAT_EMBEDDING)
                    ):
                        self._route_clamp(
                            exported_program,
                            node,
                            proposals.get(node, {})
                            | self._standalone_clamps.get(node, {}),
                            storage.get(source, {}),
                            alternatives,
                        )
                propagate_arithmetic_domain(node)
                if (
                    proposals is not None
                    and node in proposals
                    and QPARAM_KEY not in node.meta
                ):
                    first, *others = proposals[node].values()
                    if others:
                        raise NotYetSupportedError(
                            f"Ambiguous transport source {node.name}: incompatible unanchored requests {first} and {others[0]}."
                        )
                    _assign(node, first)
                continue
            if node.meta.get(FLOAT_EMBEDDING) or node in self._floating_constants:
                continue
            inputs = transport_inputs(node)
            if not inputs:
                continue
            destination = desired.get(node)
            if node.target == torch.ops.aten.cat.default:
                # Concat can materialize float literals on quantized connections.
                if any(
                    QPARAM_KEY not in source.meta
                    and source not in self._floating_constants
                    and not source.meta.get(FLOAT_EMBEDDING)
                    for source in inputs
                ):
                    continue
                # A mixed concat has no proven output grid. Even the INT16
                # fallback can lose codes needed by a later layout request.
                if (
                    proposals is None
                    and destination is None
                    and not _uniform_inputs(inputs)
                ):
                    continue
            if destination is not None and alternatives:
                # A bare transport assignment consumes its own upstream path.
                grid = TensorDomain.from_qparam(destination)
                for source in node.all_input_nodes:
                    if grid in alternatives.get(source, {}):
                        node.replace_input_with(source, alternatives[source][grid])
                inputs = transport_inputs(node)
            elif (
                proposals is not None
                and destination is None
                and QPARAM_KEY not in node.meta
            ):
                # Only per-tensor affine grids are invariant along the path.
                # Axis-dependent domains still use the ordinary mapping rules.
                grids = {
                    grid: domain
                    for grid, domain in proposals.get(node, {}).items()
                    if grid.axis is None
                }
                if (
                    node.target == torch.ops.aten.cat.default
                    and not _uniform_inputs(inputs)
                    and (
                        grids
                        or (
                            node in self._residual
                            and any(src in self._floating_constants for src in inputs)
                        )
                    )
                ):
                    destination, storage[node] = _concat_storage_domains(
                        node,
                        inputs,
                        grids,
                        constants,
                        raw=node in self._residual,
                    )
                if grids:
                    self._route_grids(
                        node, grids, alternatives, destination, storage.get(node, {})
                    )
            if node.target == torch.ops.aten.cat.default:
                self._concat(node, inputs, destination)
            elif QPARAM_KEY not in inputs[0].meta:
                continue
            else:
                actual = map_transport_domain(inputs[0].meta[QPARAM_KEY], node)
                _assign(node, actual)
                if inputs[0] in storage and node not in self._assigned_transport:
                    storage[node] = storage[inputs[0]]
                self._bare_request(node, actual, destination)
            # A bare request may have inserted a conversion for downstream users.
            # Consume it once so the final sweep cannot insert it a second time.
            if QPARAM_KEY in node.meta:
                desired.pop(node, None)

        return alternatives

    def _route_clamp(self, exported_program, node, grids, storage, alternatives):
        """Plan the original and any independent paths before assigning Clamp."""
        if not grids and (not storage or node not in self._residual):
            return
        source = _arg(node, 0).meta[QPARAM_KEY]
        direct = {
            TensorDomain.from_qparam(user.meta[QPARAM_KEY])
            for user in node.users
            if user in self._marker_quantizers
        }
        candidates = dict(grids)
        candidates.update(storage)
        current = TensorDomain.from_qparam(source)
        candidates[current] = source
        options = {}
        for grid, domain in candidates.items():
            # A lossless alternative carries the very same input values even
            # if the selected storage grid has additional, unreachable codes.
            lattice = storage.get(grid, source)
            result = clamp_observers(exported_program, node, lattice, domain, grids)
            if result is None:
                # Dynamic and pre-encoded bounds retain the existing contract.
                if len(direct) == 1:
                    _assign(node, candidates[next(iter(direct))])
                return
            options[grid] = result

        # An observer without a proven integer route needs the original
        # values followed by its explicit Q (e.g. unsupported Clamp dtypes).
        remaining = {grid for _, covered in options.values() for grid in covered}
        need_raw = node in self._residual or remaining != grids.keys()
        routes = []
        while need_raw or remaining:
            eligible = [
                grid
                for grid, (exact, covered) in options.items()
                if (exact if need_raw else covered & remaining)
            ]
            if not eligible:
                raise NotYetSupportedError(
                    f"Clamp {node.name} has no execution domain preserving its raw values."
                )
            best = min(
                eligible,
                key=lambda grid: (
                    -len(options[grid][1] & remaining),
                    grid not in direct,
                    grid != current,
                    _grid_key(candidates[grid]),
                ),
            )
            served = options[best][1] & remaining
            routes.append((candidates[best], served))
            remaining -= served
            need_raw = False

        # Split before rounding. Every marker retains its own clipping effect.
        for domain, served in routes[1:]:
            with node.graph.inserting_before(node):
                variant = node.graph.node_copy(node)
            _assign(variant, domain)
            for grid in served:
                alternatives.setdefault(node, {})[grid] = variant
        _assign(node, routes[0][0])

    def _route_grids(
        self,
        node: torch.fx.Node,
        grids: dict[TensorDomain, QuantParam],
        alternatives: dict[torch.fx.Node, dict[TensorDomain, torch.fx.Node]],
        destination: QuantParam | None,
        exact: dict[TensorDomain, QuantParam],
    ) -> None:
        """Share an affine path per grid, copying only where paths diverge."""
        for grid, domain in grids.items():
            replacements = {
                source: alternatives[source][grid]
                for source in node.all_input_nodes
                if grid in alternatives.get(source, {})
            }
            if not replacements and (
                destination is None or same_domain(destination, domain) or grid in exact
            ):
                continue
            # Copy before legalizing the original so neither destination
            # depends on the other's rounded or saturated operands.
            with node.graph.inserting_before(node):
                variant = node.graph.node_copy(
                    node, lambda arg: replacements.get(arg, arg)
                )
            sources = transport_inputs(variant)
            if node.target == torch.ops.aten.cat.default:
                self._concat(variant, sources, domain)
            else:
                _assign(
                    variant, map_transport_domain(sources[0].meta[QPARAM_KEY], variant)
                )
            alternatives.setdefault(node, {})[grid] = variant

    def _infer_missing(self, exported_program, desired):
        proposals: dict[torch.fx.Node, dict[TensorDomain, QuantParam]] = {}
        self._standalone_clamps: dict[torch.fx.Node, dict[TensorDomain, QuantParam]] = (
            {}
        )

        def propose(node, domain, *, infer_source=True):
            if not infer_source and not is_transport(node):
                # Standalone Q observes an integer Clamp, but must never
                # serve as a storage proposal for a floating producer.
                if node.target in ops.aten.clamp:
                    self._standalone_clamps.setdefault(node, {})[
                        TensorDomain.from_qparam(domain)
                    ] = domain
                return
            if (
                QPARAM_KEY in node.meta
                or node.meta.get(FLOAT_EMBEDDING)
                or _unresolved_quantization_boundary(node)
            ):
                return
            if node in self._floating_constants and not is_mx_dtype(domain.dtype):
                return
            if is_mx_dtype(domain.dtype) and len(node.users) != 1:
                return
            grid = TensorDomain.from_qparam(domain)
            domains = proposals.setdefault(node, {})
            if grid in domains:
                return
            domains[grid] = domain
            if not is_transport(node):
                return
            if is_mx_dtype(domain.dtype) and node.target not in (
                torch.ops.aten.reshape.default,
                torch.ops.aten.permute.default,
                torch.ops.aten.cat.default,
            ):
                return
            # Standalone affine requests only identify a route. Their grid
            # is invariant, and the path can still be entirely floating.
            # The forward walk validates every actual integer transport.
            mapped = (
                map_transport_domain(domain, node, backward=True)
                if infer_source
                else domain
            )
            for source in transport_inputs(node):
                propose(source, mapped, infer_source=infer_source)

        for node, domain in desired.items():
            if node not in self._assigned_transport:
                continue
            if is_mx_dtype(domain.dtype) and node.target not in (
                torch.ops.aten.reshape.default,
                torch.ops.aten.permute.default,
                torch.ops.aten.cat.default,
            ):
                continue
            for source in transport_inputs(node):
                if QPARAM_KEY not in source.meta:
                    propose(source, map_transport_domain(domain, node, backward=True))
        # An established assignment stops marker demands. Otherwise collect
        # every destination, including those mapped through a shared layout,
        # before committing any mixed concat to a grid.
        for request in self.requests:
            if (
                is_transport(request.source) or request.source.target in ops.aten.clamp
            ) and not is_mx_dtype(request.domain.dtype):
                propose(request.source, request.domain)
        # Standalone Quantize also observes a particular grid. It can request
        # a concat path but cannot establish storage on a floating producer.
        # Settled transport assignments stop the walk on resolver replay.
        nodes = list(exported_program.graph.nodes)
        quantizers = {}
        for node in nodes:
            if (
                node.target
                != torch.ops.quantized_decomposed.quantize_per_tensor.default
            ):
                continue
            source = _arg(node, 0)
            if (
                is_transport(source) or source.target in ops.aten.clamp
            ) and QPARAM_KEY not in source.meta:
                domain = node.meta[QPARAM_KEY]
                if node not in self._marker_quantizers:
                    propose(source, domain, infer_source=False)
                quantizers[node] = (source, TensorDomain.from_qparam(domain))
        self._residual = _residual_uses(nodes)
        # Apply upstream proposals before downstream ones, giving newly enabled
        # transport facts and arithmetic fallbacks priority at each dependency.
        alternatives = self._forward_known_domains(exported_program, desired, proposals)
        for quantize, (source, grid) in quantizers.items():
            variant = alternatives.get(source, {}).get(grid)
            if variant is not None:
                quantize.replace_input_with(source, variant)

    def _bare_request(self, node, actual, destination):
        if (
            destination is not None
            and not same_domain(actual, destination)
            and node not in self._request_sources
        ):
            conversion = _insert_conversion(node, destination)
            node.replace_all_uses_with(conversion, propagate_meta=False)
            conversion.replace_input_with(conversion, node)

    @staticmethod
    def _lower(requests):
        for request in requests:
            q, dq = request.quantize, request.dequantize
            if dq.meta.get(EXPLICIT_EMBEDDING):
                for user in list(dq.users):
                    if not dq.meta.get(FLOAT_EMBEDDING) or not user.meta.get(
                        EXPLICIT_EMBEDDING
                    ):
                        user.replace_input_with(dq, q)
                continue
            source = _arg(q, 0)
            assert isinstance(source, torch.fx.Node)
            actual = source.meta.get(QPARAM_KEY)
            replacement = (
                source
                if actual is not None
                and same_domain(actual, request.domain)
                and not request.preserve_clipping
                else q
            )
            dq.replace_all_uses_with(replacement, propagate_meta=False)

    def _concat(self, node, inputs, destination):
        # Literal payloads need encoding on quantized connections, not a label.
        if destination is None:
            destination = _concat_fallback(inputs)
        if destination is not None:
            for source in dict.fromkeys(inputs):
                if (
                    source.meta.get(FLOAT_EMBEDDING)
                    or source in self._floating_constants
                ) and QPARAM_KEY not in source.meta:
                    conversion = _insert_conversion(source, destination, before=node)
                    node.replace_input_with(source, conversion)
            inputs = transport_inputs(node)
        if not inputs:
            return
        if any(QPARAM_KEY not in source.meta for source in inputs):
            if any(
                QPARAM_KEY in source.meta and is_mx_dtype(source.meta[QPARAM_KEY].dtype)
                for source in inputs
            ):
                raise NotYetSupportedError(
                    f"Concat {node.name} has different MX domains, including an unassigned input."
                )
            return
        sources = [source.meta[QPARAM_KEY] for source in inputs]
        if destination is None:
            return
        if _uniform_inputs(inputs):
            actual = map_transport_domain(sources[0], node)
            _assign(node, actual)
            self._bare_request(node, actual, destination)
            return
        if any(
            q.dtype not in ("uint8", "int16", "uint4")
            or q.quantized_dimension is not None
            or q.scale is None
            or len(q.scale) != 1
            or q.zero_point is None
            or len(q.zero_point) != 1
            for q in sources + [destination]
        ):
            raise NotYetSupportedError(
                f"Unsupported distinct-domain concat {node.name}: only per-tensor affine uint8/int16/uint4 qparams are supported."
            )
        for source in dict.fromkeys(inputs):
            if not same_domain(source.meta[QPARAM_KEY], destination):
                conversion = _insert_conversion(source, destination, before=node)
                node.replace_input_with(source, conversion)
        _assign(node, map_transport_domain(destination, node))
