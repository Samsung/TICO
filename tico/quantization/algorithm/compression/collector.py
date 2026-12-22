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

"""Model-agnostic activation-feature collector for calibration compression.

Runs the calibration inputs through a model once and captures, per sample and
per selected layer, one pooled feature vector of the layer *inputs* (the
space the GPTQ Hessian is computed in; ``capture="output"`` switches to layer
outputs). Layer selection uses the generic
:func:`tico.quantization.algorithm.gptq.utils.find_layers` matcher, so
the collector contains no model-family names or branches; family-specific
layer lists arrive later via configuration (T11b).

Memory discipline (ported from the reference draft's "saving resources" /
"batching" commits): raw activation tensors are never stored. Each forward
hook immediately reduces its activation to per-sample pooled vectors over all
non-batch, non-feature dimensions (fp32 on-device pooling, fp64 CPU
accumulation) and only ``(N, D)`` pooled statistics are retained.

Objective note: per-sample GPTQ Hessian contributions are uncentered second
moments (``sum_t x_t x_t^T``), while the default mean pooling keeps only the
per-channel first moment. ``pooling="rms"`` switches to root-mean-square
pooling, a second-moment-aware feature scale for the T11b evaluation of the
clustering objective against the Hessian it is meant to preserve (see the
compression README, "Limitations").
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any, Callable, Literal

import torch
from torch import nn

from tico.quantization.algorithm.gptq.utils import find_layers

logger = logging.getLogger(__name__)

ForwardFn = Callable[[nn.Module, Any], Any]
"""Signature of an optional custom forward callable ``(model, sample)``."""

CaptureSpace = Literal["input", "output"]
"""Which activation of a captured layer is pooled.

- ``"input"`` (default): the first positional input of the layer — the same
  space the GPTQ Hessian accumulates, so cluster-size weights weight the
  Hessian consistently.
- ``"output"``: the first element of the layer output.
"""

PoolingMode = Literal["mean", "rms"]
"""How token/position dimensions are reduced to one feature vector per sample.

- ``"mean"`` (default): the per-channel mean, ``mean_t x_t`` — first-moment
  similarity only.
- ``"rms"``: the per-channel root mean square, ``sqrt(mean_t x_t^2)`` —
  second-moment-aware scale, distinguishing samples that the mean collapses
  (e.g. ``[1, -1]`` and ``[100, -100]`` both pool to ``0`` but contribute
  Hessian masses of ``2`` and ``20000``).
"""


def _resolve_layers(
    model: nn.Module,
    layer_names: Sequence[str] | None,
    layer_types: tuple[type[nn.Module], ...],
) -> dict[str, nn.Module]:
    """Return ``{fqn: module}`` for the requested layer set."""
    if layer_names is None:
        found = find_layers(model, layers=list(layer_types))
        if not found:
            raise ValueError(
                "No layers matched layer_types="
                f"{tuple(t.__name__ for t in layer_types)}; pass explicit "
                "layer_names or widen layer_types"
            )
        return dict(found)

    found = dict(model.named_modules())
    missing = [name for name in layer_names if name not in found]
    if missing:
        raise KeyError(f"Layers not found in the model: {missing}")
    return {name: found[name] for name in layer_names}


def _pooled_per_sample(activation: torch.Tensor, pooling: PoolingMode) -> torch.Tensor:
    """Reduce one activation to per-sample pooled feature vectors.

    The last dimension is the feature dimension; dimension 0 is the batch;
    every dimension in between (token positions, heads, ...) is reduced by
    the requested ``pooling`` rule. Returns the pooled ``(B, D)`` fp32 tensor.

    Note: a 1-D ``(D,)`` activation is treated as a single sample, not as a
    batch of ``D`` one-element samples (matters for unbatched Conv1d-style
    outputs); for it, ``"rms"`` pooling degenerates to the per-channel
    absolute value.
    """
    act = activation.detach()
    if act.dim() == 1:
        # A bare feature vector: a single sample.
        flat = act.reshape(1, -1).to(torch.float32)
    else:
        flat = act.reshape(act.shape[0], -1, act.shape[-1]).to(torch.float32)
    # fp32 pooling on-device keeps memory bounded; converting the fp32 result
    # to fp64 afterwards is exact.
    if pooling == "rms":
        return flat.pow(2).mean(dim=1).sqrt()
    return flat.mean(dim=1)


class ActivationFeatureCollector:
    """Context-manager collector for per-sample, per-layer pooled activations.

    Usage::

        with ActivationFeatureCollector(model, layer_names=names) as collector:
            for sample in calibration_samples:
                collector.step(sample)
        features = collector.features()  # {layer_fqn: (N, D) fp64 tensor}

    Each :meth:`step` call must correspond to exactly one model forward
    invocation for one calibration sample (a batched sample yields one feature
    row per batch element). To keep feature rows aligned with calibration
    samples, :meth:`step` validates every forward: each captured layer must
    execute exactly once (a shared/recurrent module invoked twice per forward
    is rejected), all layers executing in one step must produce the same
    number of rows (per-step batch check), and the set of executing layers
    must be identical in every step (conditionally executing layers are
    rejected). Layers that never execute in any step are omitted with a
    warning. Forward hooks
    are registered on ``__enter__`` and always removed on ``__exit__``,
    including on exceptions. The model and the inputs are never mutated, and
    forwards run under ``torch.no_grad()``: the model is also temporarily
    switched to evaluation mode for the forwards (freezing BatchNorm running
    statistics and disabling Dropout) and the original per-module training
    flags are restored on ``__exit__``, including on exceptions.

    Args:
        model: The model to run.
        layer_names: Fully-qualified submodule names to capture. When ``None``,
            all submodules matching ``layer_types`` are captured.
        layer_types: Module types used by the generic matcher when
            ``layer_names`` is ``None``.
        capture: Which activation to pool (see :data:`CaptureSpace`); defaults
            to layer inputs, matching the GPTQ Hessian metric space.
        pooling: How token/position dimensions are reduced per sample (see
            :data:`PoolingMode`); defaults to ``"mean"``. ``"rms"`` provides a
            second-moment-aware feature scale (see the README "Limitations").
        device: Device the samples are moved to before the forward call;
            defaults to the model's parameter device.
        forward: Optional custom callable ``(model, sample)`` for models whose
            invocation convention is more complex (extra kwargs, caches, ...).
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        layer_names: Sequence[str] | None = None,
        layer_types: tuple[type[nn.Module], ...] = (nn.Linear,),
        capture: CaptureSpace = "input",
        pooling: PoolingMode = "mean",
        device: torch.device | None = None,
        forward: ForwardFn | None = None,
    ) -> None:
        if capture not in ("input", "output"):
            raise ValueError(
                f"Unknown capture space: {capture!r}. Expected 'input' or 'output'"
            )
        if pooling not in ("mean", "rms"):
            raise ValueError(
                f"Unknown pooling mode: {pooling!r}. Expected 'mean' or 'rms'"
            )
        self._model = model
        self._layers = _resolve_layers(model, layer_names, layer_types)
        self._capture = capture
        self._pooling = pooling
        if device is not None:
            self._device = device
        else:
            param = next(model.parameters(), None)
            if param is None:
                raise ValueError("model has no parameters; pass device= explicitly")
            self._device = param.device
        self._forward = forward
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._training_flags: list[tuple[nn.Module, bool]] | None = None
        self._chunks: dict[str, list[torch.Tensor]] = {}
        self._n_steps = 0
        # Per-forward validation state (see step() and the hook below).
        self._step_counts: dict[str, int] = {}
        self._step_batch: dict[str, int] = {}
        self._executed_pattern: tuple[str, ...] | None = None

    @property
    def layer_names(self) -> tuple[str, ...]:
        """Fully-qualified names of the captured layers, in capture order."""
        return tuple(self._layers)

    def __enter__(self) -> "ActivationFeatureCollector":
        # Evaluation mode for the forwards: BatchNorm running statistics must
        # not update and Dropout must not randomize the captured features.
        # Original per-module training flags are restored on __exit__, also
        # when an exception propagates.
        self._training_flags = [(m, m.training) for m in self._model.modules()]
        self._model.eval()
        try:
            self._register_hooks()
        except BaseException:
            self._restore_training_flags()
            raise
        return self

    def _register_hooks(self) -> None:
        for name, module in self._layers.items():

            def hook(
                _module: nn.Module,
                inputs: tuple,
                output: Any,
                _name: str = name,
            ) -> None:
                if self._capture == "input":
                    if not inputs:
                        raise ValueError(
                            f"Layer {_name} received no positional inputs; "
                            "its input activation cannot be pooled"
                        )
                    activation = inputs[0]
                    if isinstance(activation, tuple):
                        activation = activation[0]
                else:
                    activation = output[0] if isinstance(output, tuple) else output
                if not isinstance(activation, torch.Tensor):
                    kind = "input" if self._capture == "input" else "output"
                    raise TypeError(
                        f"Layer {_name} produced a non-tensor {kind} "
                        f"({type(activation)}); it cannot be pooled"
                    )
                pooled = _pooled_per_sample(activation, self._pooling)
                if _name in self._step_counts:
                    raise ValueError(
                        f"Layer {_name} executed more than once during a "
                        "single forward step (e.g. a shared or recurrent "
                        "module); the extra rows would misalign feature rows "
                        "with calibration samples"
                    )
                self._step_counts[_name] = 1
                rows = int(pooled.shape[0])
                if self._step_batch:
                    first_name = next(iter(self._step_batch))
                    if rows != self._step_batch[first_name]:
                        raise ValueError(
                            f"Layer {_name} produced {rows} feature rows in "
                            f"one forward step while layer {first_name} "
                            f"produced {self._step_batch[first_name]}; all "
                            "captured layers must see the same batch in a "
                            "step"
                        )
                self._step_batch[_name] = rows
                # Accumulate pooled statistics only: the raw activation is
                # never retained.
                self._chunks.setdefault(_name, []).append(
                    pooled.to(torch.float64).cpu()
                )

            self._handles.append(module.register_forward_hook(hook))

    def _restore_training_flags(self) -> None:
        if self._training_flags is not None:
            for module, training in self._training_flags:
                module.training = training
            self._training_flags = None

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self._remove_hooks()
        self._restore_training_flags()

    def _remove_hooks(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    @torch.no_grad()
    def step(self, sample: Any) -> None:
        """Run one model forward for one calibration sample.

        The sample (tensor, mapping or sequence of tensors) is copied to the
        collector device; nothing is mutated.
        """
        if not self._handles:
            raise RuntimeError(
                "ActivationFeatureCollector must be entered (used as a "
                "context manager) before calling step()"
            )
        self._step_counts.clear()
        self._step_batch.clear()
        moved = _move_sample_to_device(sample, self._device)
        if self._forward is not None:
            self._forward(self._model, moved)
        elif isinstance(moved, Mapping):
            self._model(**moved)
        elif isinstance(moved, Sequence) and not isinstance(moved, (str, bytes)):
            self._model(*moved)
        else:
            self._model(moved)
        # The set of layers that executed must be identical in every step;
        # otherwise rows cannot stay aligned with calibration samples (a
        # layer running conditionally shifts all subsequent rows).
        pattern = tuple(sorted(self._step_counts))
        if self._executed_pattern is None:
            self._executed_pattern = pattern
        elif pattern != self._executed_pattern:
            raise ValueError(
                "Captured layers executed conditionally across steps: "
                f"{list(pattern)} executed in this step but "
                f"{list(self._executed_pattern)} in earlier steps; every "
                "captured layer must execute exactly once per forward step"
            )
        self._n_steps += 1

    def features(self) -> dict[str, torch.Tensor]:
        """Return ``{layer_fqn: (N, D) float64 CPU tensor}``.

        Row ``i`` is the pooled feature of calibration sample ``i`` (batch
        rows in order). Layers that never executed are omitted with a
        warning. The output is the same whether a sample was executed in one
        forward or accumulated incrementally, because each row's mean is
        pooled in fp32 on-device and accumulated in fp64 on the CPU.

        Raises:
            ValueError: If captured layers disagree on the number of rows.
                :meth:`step` already validates per-forward execution counts,
                shared-module invocations and per-step batch sizes, so this
                total-count check is a backstop; consuming misaligned
                matrices as a per-sample feature table would silently break
                the downstream selection indices and weights.
        """
        skipped = [name for name in self._layers if name not in self._chunks]
        if skipped:
            logger.warning(
                "Captured layers never executed and are omitted from the "
                "features: %s",
                skipped,
            )
        result = {
            name: torch.cat(chunks, dim=0) for name, chunks in self._chunks.items()
        }
        counts = {name: tensor.shape[0] for name, tensor in result.items()}
        if len(set(counts.values())) > 1:
            raise ValueError(
                "Captured layers produced inconsistent row counts "
                f"{counts}; every captured layer must execute exactly once "
                "per forward of the calibration samples"
            )
        return result

    def __len__(self) -> int:
        """Number of forward steps executed so far."""
        return self._n_steps


def _move_sample_to_device(sample: Any, device: torch.device) -> Any:
    """Move tensors within a sample to ``device`` without mutating it."""
    if isinstance(sample, torch.Tensor):
        return sample.to(device)
    if isinstance(sample, Mapping):
        return {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in sample.items()
        }
    if isinstance(sample, Sequence) and not isinstance(sample, (str, bytes)):
        return [
            value.to(device) if isinstance(value, torch.Tensor) else value
            for value in sample
        ]
    return sample


def collect_activation_features(
    model: nn.Module,
    samples: Sequence[Any],
    *,
    layer_names: Sequence[str] | None = None,
    layer_types: tuple[type[nn.Module], ...] = (nn.Linear,),
    capture: CaptureSpace = "input",
    pooling: PoolingMode = "mean",
    device: torch.device | None = None,
    forward: ForwardFn | None = None,
) -> dict[str, torch.Tensor]:
    """Run ``samples`` through ``model`` once and pool their activations.

    Convenience wrapper around :class:`ActivationFeatureCollector` that
    registers hooks, executes every sample under ``torch.no_grad()`` and
    always removes the hooks (including when a forward raises).

    Args:
        model: The model to run; not mutated.
        samples: One entry per calibration sample: a tensor, a mapping of
            keyword tensors, or a sequence of positional tensors. Batched
            entries produce one feature row per batch element.
        layer_names: Fully-qualified layer names to capture; ``None`` selects
            every submodule matching ``layer_types``.
        layer_types: Module types for the generic matcher (default
            ``(torch.nn.Linear,)``).
        capture: Which activation to pool (see :data:`CaptureSpace`); defaults
            to layer inputs.
        pooling: How token/position dimensions are reduced per sample (see
            :data:`PoolingMode`); defaults to ``"mean"``.
        device: Device for the forwards; defaults to the model's device.
        forward: Optional custom callable ``(model, sample)``.

    Returns:
        ``{layer_fqn: (N, D) float64 CPU tensor}`` where ``N`` is the total
        number of sample rows and ``D`` the layer feature dimension.

    Raises:
        KeyError: If a requested ``layer_names`` entry is absent.
        ValueError: If no layer matches and ``layer_names`` is ``None``, the
            model has no parameters and ``device`` is not given, a captured
            layer executes more than once per forward or executes
            conditionally across forwards, captured layers disagree on
            per-step batch sizes or total row counts, or
            ``capture``/``pooling`` is unknown.
    """
    collector = ActivationFeatureCollector(
        model,
        layer_names=layer_names,
        layer_types=layer_types,
        capture=capture,
        pooling=pooling,
        device=device,
        forward=forward,
    )
    with collector:
        for sample in samples:
            collector.step(sample)
    return collector.features()


def concatenate_layer_features(
    features: Mapping[str, torch.Tensor],
    *,
    scale: Mapping[str, float] | None = None,
    normalize: bool = False,
) -> torch.Tensor:
    """Concatenate per-layer feature matrices into one ``(N, sum(D_i))`` matrix.

    This is the library-side equivalent of the reference draft's "all layers"
    concat mode. Layer blocks are concatenated in sorted layer-name order
    (deterministic).

    Scaling semantics: by default raw feature values are concatenated, so
    layers with larger magnitudes dominate the Euclidean distance used for
    clustering. Pass ``normalize=True`` to divide each layer's block by the
    mean L2 norm of its rows (computed per layer), giving every layer a
    comparable contribution, or pass explicit per-layer multipliers through
    ``scale`` (applied after normalization).

    Args:
        features: ``{layer_fqn: (N, D_i) tensor}``; every matrix must share
            the same number of rows ``N``.
        scale: Optional per-layer multiplicative factors.
        normalize: When ``True``, standardize each layer block to unit mean
            row norm before concatenation.

    Returns:
        A ``(N, sum(D_i))`` float64 CPU tensor.

    Raises:
        ValueError: If the mapping is empty or row counts disagree.
    """
    if not features:
        raise ValueError("features must contain at least one layer")
    names = sorted(features)
    n_rows = features[names[0]].shape[0]
    for name in names:
        if features[name].shape[0] != n_rows:
            raise ValueError(
                "All layer feature matrices must have the same number of "
                f"rows: {names[0]} has {n_rows}, {name} has "
                f"{features[name].shape[0]}"
            )

    blocks: list[torch.Tensor] = []
    for name in names:
        block = features[name].detach().to(torch.float64).cpu()
        if normalize:
            mean_norm = float(block.norm(dim=1).mean().item())
            if mean_norm > 0.0:
                block = block / mean_norm
        if scale is not None and name in scale:
            block = block * float(scale[name])
        blocks.append(block)
    return torch.cat(blocks, dim=1)
