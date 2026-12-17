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

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any, Literal, Mapping, Optional, Tuple

import torch
import torch.nn as nn

from tico.quantization.wrapq.dtypes import DType, UINT8
from tico.quantization.wrapq.qscheme import QScheme


class ObserverNotReadyError(RuntimeError):
    """A required observation or semantic extent is missing."""


@dataclass(frozen=True)
class CollectionStep:
    """One observer-local collection step; requirements do not imply scheduling."""

    name: str
    requires_grad: bool = False
    required_context: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Collection step names must be nonempty strings.")
        if not isinstance(self.requires_grad, bool):
            raise TypeError("requires_grad must be a bool.")
        if not isinstance(self.required_context, frozenset) or not all(
            isinstance(key, str) and key for key in self.required_context
        ):
            raise TypeError("required_context must be a frozenset of nonempty strings.")


@dataclass(frozen=True)
class Observation:
    """One completed observation, borrowed only for the statistics update.

    Wrappers provide context. For gradient steps, the activation is a borrowed
    detached view of the retained boundary, not an immutable copy, accompanied by
    its matching detached gradient. The boundary and storage-sharing aliases must
    not be mutated while the event is active, including under no_grad(). The runner
    compares autograd version counters before differentiation and immediately
    before each delivery; counter-bypassing writes are unsupported and can escape
    detection. Native autograd errors can occur before these checks. Statistics
    hooks must not mutate the activation or retain the payload/context. See the
    WrapQ README for the full mutation contract.
    """

    tensor: torch.Tensor
    context: Mapping[str, Any]
    gradient: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class FrozenObserverState:
    """Frozen-state payload, validated by an observer before installation.

    The dataclass prevents field reassignment, but tensor storage is mutable.
    Observer snapshot reads clone tensor payloads to protect the owned state.
    """

    kind: str
    policy: tuple
    provenance: str
    locked: bool = False
    fake_quant_enabled: bool = True
    scale: Optional[torch.Tensor] = None
    zero_point: Optional[torch.Tensor] = None
    observed_shape: Optional[tuple[int, ...]] = None
    clipping_bounds: Optional[tuple[torch.Tensor, torch.Tensor]] = None

    def clone(self) -> "FrozenObserverState":
        """Return a snapshot with detached, independently owned tensor payloads."""
        return replace(
            self,
            scale=None if self.scale is None else self.scale.detach().clone(),
            zero_point=(
                None if self.zero_point is None else self.zero_point.detach().clone()
            ),
            clipping_bounds=(
                None
                if self.clipping_bounds is None
                else (
                    self.clipping_bounds[0].detach().clone(),
                    self.clipping_bounds[1].detach().clone(),
                )
            ),
        )


class ObserverBase(nn.Module, ABC):
    """Common calibration, fake-quantization and frozen-state protocol.

    Subclasses implement statistics collection, reset, fake quantization and
    candidate derivation, extending validation and installation as needed.
    Collection and fake-quantization flags control independent operations.
    Model-wide freezing derives and validates every candidate before committing
    any observer through the lifecycle coordinator.
    """

    _collection_plan_snapshot: Optional[tuple[CollectionStep, ...]]
    _active_collection_step: Optional[CollectionStep]
    _collection_settlement: Optional[Literal["complete", "unavailable", "skipped"]]

    STATE_VERSION = 1

    def __init__(
        self,
        *,
        name: str,
        dtype: DType = UINT8,
        qscheme: QScheme = QScheme.PER_TENSOR_ASYMM,
        channel_axis: Optional[int] = None,
    ):
        super().__init__()
        self.name = name
        self.config_path: Optional[str] = None
        self.dtype = dtype
        self.qscheme = qscheme
        self.channel_axis = channel_axis if qscheme.is_per_channel() else None
        self.enabled = True
        self.fake_quant_enabled = True
        self._frozen = False
        self._frozen_policy: Optional[tuple] = None
        self._requires_recalibration = False
        self._provenance: Optional[str] = None
        self._observed_shape: Optional[tuple[int, ...]] = None
        self._reset_collection_progress()

    @property
    def diagnostic_name(self) -> str:
        """Configuration owner address, or the local role for unscoped objects."""
        path = getattr(self, "config_path", None)
        return self.name if path is None else path

    def collection_steps(self) -> tuple[CollectionStep, ...]:
        """Declare stable, ordered steps. Override to opt into explicit collection.

        The default adapter permits unlimited legacy ``collect``/``observe``
        calls without step boundaries. Once ``begin_step`` is used, even this
        default plan must be ended explicitly before conversion.
        """
        return (CollectionStep("statistics"),)

    @property
    def uses_explicit_collection(self) -> bool:
        """Whether delivery requires explicit local step boundaries."""
        return self._explicit_collection()

    def collection_plan(self) -> tuple[CollectionStep, ...]:
        """Return the validated local plan without advancing collection."""
        return self._collection_plan()

    @property
    def collection_required(self) -> bool:
        """Whether this policy needs numerical samples (independent of enabled)."""
        return True

    @property
    def _collects_observation_values(self) -> bool:
        """Whether this policy's collection hook consumes numerical values."""
        return self.collection_required

    @property
    def _needs_observation_values(self) -> bool:
        """Whether a current delivery can consume numerical values.

        This is a lazy-payload hint, not permission to skip observation: callers
        must still deliver a tensor with the same geometry for lifecycle and
        shape validation. Unlike collection_required, it preserves manual
        statistics collection when affine fake quantization is disabled.
        """
        return (
            self._collects_observation_values
            and self.enabled
            and not self.authoritative_collection
            and not self._requires_recalibration
            and self._collection_settlement is None
            and not self.collection_complete
            and (
                not self.uses_explicit_collection
                or self.active_collection_step is not None
            )
        )

    @property
    def authoritative_collection(self) -> bool:
        """Whether frozen or locked imported state must survive fresh collection."""
        return self._frozen or (
            self._provenance == "imported" and getattr(self, "_qparams_locked", False)
        )

    def validate_statistics_ready(self, *, require_extent: bool = True) -> None:
        """Validate usable statistics without deriving or installing final qparams.

        Extensions with additional statistical invariants may extend this check.
        Authoritative imports may defer semantic extent validation until delivery.
        """
        if self._frozen:
            self.validate_candidate(self.require_frozen())
        elif self.collection_required and self._observed_shape is None:
            raise ObserverNotReadyError(
                f"Observer {self.name!r}: no usable observations."
            )

    def start_collection_cycle(self) -> None:
        """Reset numerical state and arm a fresh explicit cycle, preserving flags."""
        plan = self.collection_plan()
        enabled, fake_quant = self.enabled, self.fake_quant_enabled
        self.reset()
        self.enabled, self.fake_quant_enabled = enabled, fake_quant
        self._collection_plan_snapshot = plan

    @property
    def needs_no_data_collection_reset(self) -> bool:
        """Whether a skipped default policy retains an obsolete collection cycle.

        An overridden plan remains explicit even when numerical data is no longer
        required. Authoritative state and already-ready skipped cycles are kept.
        """
        return (
            not self.authoritative_collection
            and not self.collection_required
            and type(self).collection_steps is ObserverBase.collection_steps
            and (
                self._requires_recalibration
                or self._collection_settlement == "unavailable"
                or (
                    self._collection_plan_snapshot is not None
                    and not self.collection_complete
                )
            )
        )

    def reset_no_data_collection(self) -> None:
        """Discard an obsolete default cycle without arming a numerical plan.

        The runner calls this only after complete preflight validation. Reset
        clears partial statistics and lifecycle state while retaining policy flags.
        """
        self._check_collection_hook()
        if not self.needs_no_data_collection_reset:
            raise RuntimeError(
                f"Observer {self.name!r}: no obsolete default no-data cycle to reset."
            )
        enabled, fake_quant = self.enabled, self.fake_quant_enabled
        self.reset()
        self.enabled, self.fake_quant_enabled = enabled, fake_quant

    def settle_collection(
        self, outcome: Literal["complete", "unavailable", "skipped"]
    ) -> None:
        """Settle runner-owned work, allowing only shape delivery until reset.

        Completion validates actual plan progress and statistics. Unavailability
        abandons the active step without its success hook or advancing progress,
        and remains unready. Skipping requires already-valid no-data or disabled
        state. Frozen and locked imported state retains its authoritative rules.
        """
        self._check_collection_hook()
        if outcome not in ("complete", "unavailable", "skipped"):
            raise ValueError(f"Unknown collection settlement {outcome!r}.")
        if self.authoritative_collection:
            return
        if outcome == "unavailable":
            # Preserve any failed-cycle marker: abandonment is not recovery.
            self._active_collection_step = None
        else:
            if self._requires_recalibration:
                raise ObserverNotReadyError(
                    f"Observer {self.name!r}: reset and recalibrate before settling collection."
                )
            if outcome == "skipped" and self.collection_required and self.enabled:
                raise RuntimeError(
                    f"Observer {self.name!r}: enabled numerical collection cannot be skipped."
                )
            if outcome == "complete" and not self.collection_complete:
                raise ObserverNotReadyError(
                    f"Observer {self.name!r}: collection plan has not completed."
                )
            self.validate_collection_ready()
            self.validate_statistics_ready()
        self._collection_settlement = outcome

    def invalidate_collection(self) -> None:
        """Block conversion after a failed runner cycle until a fresh reset."""
        self._requires_recalibration = True

    @property
    def step_observations(self) -> int:
        """Successful nonempty numerical deliveries in the current local step."""
        return self._step_observations

    def _reset_collection_progress(self) -> None:
        self._active_collection_step = None
        self._completed_collection_steps = 0
        self._collection_plan_snapshot = None
        self._collection_hook_running = False
        self._step_observations = 0
        self._collection_settlement = None

    @property
    def active_collection_step(self) -> Optional[CollectionStep]:
        """The active step, available to collection hooks without advancing it."""
        return self._active_collection_step

    @property
    def collection_complete(self) -> bool:
        """Whether an explicit plan completed; legacy collection remains open.

        Wrappers may bypass further delivery to completed observers while other
        sites collect, without enabling fake quantization or changing modes.
        """
        return (
            self._collection_settlement != "unavailable"
            and self._collection_plan_snapshot is not None
            and self._active_collection_step is None
            and self._completed_collection_steps == len(self._collection_plan())
        )

    def _collection_plan(self) -> tuple[CollectionStep, ...]:
        plan = self.collection_steps()
        if (
            not isinstance(plan, tuple)
            or not plan
            or not all(isinstance(step, CollectionStep) for step in plan)
        ):
            raise RuntimeError(
                f"Observer {self.name!r}: collection_steps must declare a nonempty tuple of CollectionStep values."
            )
        if len({step.name for step in plan}) != len(plan):
            raise RuntimeError(
                f"Observer {self.name!r}: collection step names must be unique."
            )
        if (
            self._collection_plan_snapshot is not None
            and plan != self._collection_plan_snapshot
        ):
            raise RuntimeError(
                f"Observer {self.name!r}: collection steps changed during collection; reset first."
            )
        return plan

    def _explicit_collection(self) -> bool:
        return (
            type(self).collection_steps is not ObserverBase.collection_steps
            or self._collection_plan_snapshot is not None
        )

    def _resolve_step(self, step: str | CollectionStep) -> CollectionStep:
        name = step.name if isinstance(step, CollectionStep) else step
        for declared in self._collection_plan():
            if declared.name == name:
                if isinstance(step, CollectionStep) and step != declared:
                    raise RuntimeError(
                        f"Observer {self.name!r}: requirements differ for step {name!r}."
                    )
                return declared
        raise RuntimeError(f"Observer {self.name!r}: unknown collection step {name!r}.")

    def _check_collection_hook(self) -> None:
        if self._collection_hook_running:
            raise RuntimeError(
                f"Observer {self.name!r}: collection hooks cannot freeze/install qparams or change collection transitions."
            )

    def begin_step(self, step: str | CollectionStep) -> None:
        """Begin the next declared step; a failing hook does not start it.

        Hooks may prepare algorithm state, but must not install final qparams.
        ``requires_grad`` constrains delivery, not the ambient mode of hooks.
        Gradient payloads require a live calibration runner session.
        """
        self._check_collection_hook()
        declared = self._resolve_step(step)
        if (
            self._frozen
            or self._requires_recalibration
            or self._collection_settlement is not None
        ):
            raise RuntimeError(
                f"Observer {self.name!r}: reset before beginning a new collection cycle."
            )
        plan = self._collection_plan()
        if self._active_collection_step is not None:
            raise RuntimeError(
                f"Observer {self.name!r}: step {self._active_collection_step.name!r} is already active."
            )
        if self._completed_collection_steps == len(plan):
            raise RuntimeError(
                f"Observer {self.name!r}: collection is complete; reset before repeating steps."
            )
        expected = plan[self._completed_collection_steps]
        if declared != expected:
            raise RuntimeError(
                f"Observer {self.name!r}: expected step {expected.name!r}, received {declared.name!r}."
            )
        # Explicit entry opts out of the legacy shortcut even if its hook fails.
        self._collection_plan_snapshot = plan
        self._collection_hook_running = True
        try:
            self._begin_step(declared)
        finally:
            self._collection_hook_running = False
        self._active_collection_step = declared
        self._step_observations = 0

    def end_step(self, step: str | CollectionStep) -> None:
        """Finalize statistics for the active step, without deriving final qparams.

        A failing hook leaves the step active and incomplete. Reset is available
        for algorithms whose intermediate state cannot be retried.
        """
        self._check_collection_hook()
        declared = self._resolve_step(step)
        if self._active_collection_step != declared:
            active = self._active_collection_step
            raise RuntimeError(
                f"Observer {self.name!r}: cannot end step {declared.name!r}; active step is {None if active is None else active.name!r}."
            )
        if declared.requires_grad and self._step_observations == 0:
            raise ObserverNotReadyError(
                f"Observer {self.name!r}, step {declared.name!r}: completed gradient observations from the runner are required before ending the step."
            )
        self._collection_hook_running = True
        try:
            self._end_step(declared)
        finally:
            self._collection_hook_running = False
        self._active_collection_step = None
        self._completed_collection_steps += 1

    def _begin_step(self, step: CollectionStep) -> None:
        """Optional algorithm initialization hook; never install final qparams."""

    def _end_step(self, step: CollectionStep) -> None:
        """Optional statistics finalization hook; never freeze or enable fake quant."""

    def validate_collection_ready(self) -> None:
        """Check explicit completion without mutation; grid validity stays separate."""
        # Imported locked grids retain precedence, including pending channel extent.
        if self._frozen or (
            self._provenance == "imported" and getattr(self, "_qparams_locked", False)
        ):
            return
        if not self._explicit_collection() and self._collection_settlement is None:
            return
        if self._requires_recalibration:
            raise ObserverNotReadyError(
                f"Observer {self.name!r}: restored statistics require a fresh calibration cycle; reset and recalibrate."
            )
        if self._collection_settlement == "unavailable":
            raise ObserverNotReadyError(
                f"Observer {self.name!r}: collection is unavailable; reset and recalibrate."
            )
        if not self._explicit_collection():
            return
        plan = self._collection_plan()
        if self._active_collection_step is not None:
            raise ObserverNotReadyError(
                f"Observer {self.name!r}: collection step {self._active_collection_step.name!r} is active; end it and complete the remaining steps before conversion."
            )
        if self._completed_collection_steps < len(plan):
            remaining = ", ".join(
                step.name for step in plan[self._completed_collection_steps :]
            )
            raise ObserverNotReadyError(
                f"Observer {self.name!r}: unfinished collection steps: {remaining}; begin, observe and end each step before conversion."
            )

    def _policy(self) -> tuple:
        """Identify the observer implementation and its quantization settings."""
        return (
            self.__class__.__module__,
            self.__class__.__qualname__,
            self.dtype.bits,
            self.dtype.signed,
            self.qscheme.name,
            self.channel_axis,
        )

    def policy_signature(self) -> tuple:
        """Return the policy signature used to check frozen-state compatibility."""
        return self._policy()

    def validate_loaded_state(self) -> None:
        """Reject unsupported or corrupt restored state and validate frozen state.

        Legacy whole-module checkpoints cannot prove exact frozen semantics and
        must be prepared and calibrated again.
        """
        if not hasattr(self, "_frozen"):
            raise RuntimeError(
                f"Observer {self.name!r}: legacy whole-module state cannot prove exact frozen semantics; reprepare and recalibrate."
            )
        if any(
            not isinstance(getattr(self, field, None), bool)
            for field in ("_frozen", "enabled", "fake_quant_enabled")
        ):
            raise RuntimeError(
                f"Observer {self.name!r}: corrupt frozen flags; reprepare and recalibrate."
            )
        if self._frozen:
            if self.enabled:
                raise RuntimeError(
                    f"Observer {self.name!r}: frozen collection cannot be enabled."
                )
            self.validate_candidate(self.require_frozen())

    def observe_shape(self, shape) -> None:
        """Record shape while rejecting changes to per-channel rank or extent.

        Shape observation does not collect numerical statistics, so an empty
        tensor can still establish the channel extent of an imported grid.
        Frozen observers check compatibility without replacing the stored shape.
        """
        shape = tuple(int(n) for n in shape)
        if self.channel_axis is not None:
            axis = self.channel_axis
            if not -len(shape) <= axis < len(shape):
                raise RuntimeError(
                    f"Observer {self.name!r}: channel axis {axis} is invalid for shape {shape}."
                )
            if self._observed_shape is not None:
                old = self._observed_shape
                if len(old) != len(shape) or old[axis] != shape[axis]:
                    raise RuntimeError(
                        f"Observer {self.name!r}: incompatible observed channel extent."
                    )
        if not self._frozen:
            self._observed_shape = shape

    def _reset_frozen_state(self) -> None:
        """Clear lifecycle metadata without changing collection or fake-quant flags."""
        self._reset_collection_progress()
        self._requires_recalibration = False
        self._frozen = False
        self._frozen_policy = None
        self._provenance = None
        self._observed_shape = None

    def set_fake_quant_enabled(self, enabled: bool) -> None:
        """Enable or bypass fake quantization independently of calibration.

        Enabling a frozen bypass-only state requires recalibration because that
        state has no numerical grid. Disabling preserves any existing grid.
        """
        if enabled and self._frozen and self._provenance == "bypassed":
            raise RuntimeError(
                f"Observer {self.name!r} has no frozen grid; recalibrate before enabling fake quantization."
            )
        self.fake_quant_enabled = bool(enabled)

    def enable_fake_quant(self) -> None:
        """Enable fake quantization, rejecting a frozen bypass-only state."""
        self.set_fake_quant_enabled(True)

    def disable_fake_quant(self) -> None:
        """Bypass fake quantization without changing calibration or frozen grids."""
        self.set_fake_quant_enabled(False)

    @abstractmethod
    def reset(self) -> None:
        """Clear statistics, cached qparams and frozen state for a fresh cycle.

        Subclasses also clear imported locks when applicable. Reset does not
        itself re-enable collection or change the fake-quantization policy.
        """
        raise NotImplementedError

    def collect(self, x: torch.Tensor) -> None:
        """Tensor-only compatibility entry point, using the same observation gate."""
        self.observe(Observation(x, {}))

    def _accept_collection_tensor(self, x: torch.Tensor) -> bool:
        """Apply shared input gates before numerical or shape-only collection.

        Authoritative per-channel grids validate every delivery shape, including
        empty inputs. Other empty inputs retain their existing no-data behavior.
        """
        if self._requires_recalibration:
            raise ObserverNotReadyError(
                f"Observer {self.name!r}: restored statistics require a fresh calibration cycle; reset and recalibrate."
            )
        if self.authoritative_collection:
            # Validate current deliveries even when frozen collection returns
            # early. observe_shape preserves frozen metadata and imported grids.
            if self.channel_axis is not None:
                self.observe_shape(x.shape)
            return False
        if x.numel() == 0:
            if self._provenance == "imported" and self.channel_axis is not None:
                self.observe_shape(x.shape)
            return False
        return True

    def observe_shape_only(self, x: torch.Tensor) -> None:
        """Observe semantic shape without numerical updates or step context.

        Runner-settled observers use this path while other sites still collect.
        Restored, authoritative and empty inputs follow the ordinary gates.
        This method does not change collection progress or require an active step.
        """
        if self._accept_collection_tensor(x):
            self.observe_shape(x.shape)

    def observe(self, observation: Observation) -> None:
        """Observe shape and update statistics exactly once when enabled.

        Authoritative and settled state suppresses numerical updates while
        retaining shape validation. Other empty/disabled behavior is unchanged. Explicit
        plans require an active step. The payload is borrowed for this call;
        this gate does not copy, detach, or retain tensor/context references.
        """
        x = observation.tensor
        if not self._accept_collection_tensor(x):
            return
        # Only explicit runner settlement permits post-completion observation;
        # direct observation after manual completion remains a protocol error.
        if self._collection_settlement is not None or not self.enabled:
            self.observe_shape(x.shape)
            return
        if self._explicit_collection() and self._active_collection_step is None:
            raise RuntimeError(
                f"Observer {self.name!r}: observation requires an active collection step; call begin_step first."
            )
        step = self._active_collection_step or self._collection_plan()[0]
        if step.requires_grad:
            from tico.quantization.wrapq.calibration import validate_gradient_delivery

            validate_gradient_delivery(self)
            gradient = observation.gradient
            if (
                not isinstance(gradient, torch.Tensor)
                or gradient.shape != x.shape
                or gradient.device != x.device
                or not gradient.is_floating_point()
                or x.requires_grad
                or gradient.requires_grad
            ):
                raise RuntimeError(
                    f"Observer {self.name!r}, step {step.name!r}: requires a detached activation/gradient pair with matching shape and device."
                )
            if not bool(torch.isfinite(gradient).all()):
                raise RuntimeError(
                    f"Observer {self.name!r}, step {step.name!r}: non-finite gradient."
                )
        missing = step.required_context.difference(observation.context)
        if missing:
            raise RuntimeError(
                f"Observer {self.name!r}, step {step.name!r}: missing required context keys: {', '.join(sorted(missing))}."
            )
        self.observe_shape(x.shape)
        self._check_collection_hook()
        self._collection_hook_running = True
        try:
            self._observe(observation)
            self._step_observations += 1
        finally:
            self._collection_hook_running = False

    def _observe(self, observation: Observation) -> None:
        """Tensor-only adapter. Context-aware observers override this hook.

        Additional context may be ignored, but declared required context must
        never be silently discarded by a legacy statistics implementation.
        """
        step = self._active_collection_step
        if step is not None and (step.required_context or step.requires_grad):
            raise RuntimeError(
                f"Observer {self.name!r}, step {step.name!r}: required context or gradients need a context-aware _observe implementation; the tensor-only _update_stats adapter cannot consume them."
            )
        self._update_stats(observation.tensor)

    @abstractmethod
    def _update_stats(self, x: torch.Tensor) -> None:
        """Update subclass statistics, such as min/max, histograms or samples.

        ``collect()`` supplies a nonempty tensor only when collection is enabled.
        Stateless observers may implement this hook as a no-op.
        """
        raise NotImplementedError

    @abstractmethod
    def fake_quant(self, x: torch.Tensor) -> torch.Tensor:
        """Apply this observer's quantization policy, or return the bypass input.

        Implementations honor ``fake_quant_enabled`` independently of collection.
        Affine observers use their validated grid; stateless Identity and MX
        policies do not require affine qparams.
        """
        raise NotImplementedError

    @abstractmethod
    def compute_qparams(self) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Finalize this observer and return its affine qparams when applicable.

        Implementations derive and install a candidate; Identity and MX return
        ``None``. Model-wide freeze uses the separate candidate protocol so every
        observer can be validated before any state is committed.
        """
        raise NotImplementedError

    def derive_candidate(self) -> FrozenObserverState:
        """Derive a candidate without mutating statistics or installed state.

        Subclasses may reuse compatible imported grids or describe a stateless
        policy. Missing required calibration or channel extent must raise
        ``ObserverNotReadyError`` rather than manufacture qparams.
        """
        raise RuntimeError(
            f"Observer {type(self).__name__} must implement the pure derive_candidate protocol; migrate legacy compute_qparams overrides."
        )

    def validate_candidate(self, state: FrozenObserverState) -> None:
        """Check candidate schema and policy compatibility without changing state.

        Subclasses extend these checks for their grid, provenance and shape rules.
        """
        if not isinstance(state.locked, bool) or not isinstance(
            state.fake_quant_enabled, bool
        ):
            raise RuntimeError(f"Observer {self.name!r}: invalid frozen flags.")
        if state.observed_shape is not None and (
            not isinstance(state.observed_shape, tuple)
            or not all(isinstance(n, int) and n >= 0 for n in state.observed_shape)
        ):
            raise RuntimeError(f"Observer {self.name!r}: invalid frozen shape schema.")
        if state.policy != self._policy():
            raise RuntimeError(
                f"Observer {self.name!r}: incompatible frozen policy; reprepare and recalibrate."
            )
        if state.kind not in ("identity", "mx", "bypass", "affine"):
            raise RuntimeError(f"Observer {self.name!r}: invalid frozen state kind.")
        if state.provenance not in ("calibrated", "imported", "stateless", "bypassed"):
            raise RuntimeError(f"Observer {self.name!r}: invalid frozen provenance.")

    def install_candidate(self, state: FrozenObserverState) -> None:
        """Validate and commit one candidate, disabling further collection.

        Subclasses also install numerical state. The lifecycle coordinator owns
        atomic freezing and rollback across multiple observers.
        """
        self._check_collection_hook()
        self.validate_candidate(state)
        self._frozen = True
        self._frozen_policy = state.policy
        self._provenance = state.provenance
        self._observed_shape = state.observed_shape
        self.fake_quant_enabled = state.fake_quant_enabled
        self.enabled = False

    @property
    def frozen_state(self) -> Optional[FrozenObserverState]:
        """Return an installed-state snapshot, or ``None`` before freezing.

        Numerical subclasses include cloned tensor payloads so snapshot mutation
        cannot change the observer's owned grid.
        """
        if not self._frozen:
            return None
        if self._provenance is None:
            raise RuntimeError(
                f"Observer {self.name!r}: frozen state lacks provenance."
            )
        return FrozenObserverState(
            kind=self._state_kind(),
            policy=self._frozen_policy or self._policy(),
            provenance=self._provenance,
            fake_quant_enabled=self.fake_quant_enabled,
            observed_shape=self._observed_shape,
        )

    def _state_kind(self) -> str:
        """Identify the frozen policy kind; subclasses supply their concrete kind."""
        return "bypass"

    def _check_frozen_policy(self) -> None:
        """Reject quantization settings that differ from the frozen policy."""
        if self._frozen_policy is not None and self._frozen_policy != self._policy():
            raise RuntimeError(
                f"Observer {self.name!r}: frozen policy changed; reprepare and recalibrate."
            )

    def require_frozen(self) -> FrozenObserverState:
        """Require installed frozen state with an unchanged quantization policy."""
        state = self.frozen_state
        if state is None:
            raise ObserverNotReadyError(
                f"Observer {self.name!r} is not frozen; calibrate and convert first."
            )
        self._check_frozen_policy()
        return state

    def __deepcopy__(self, memo) -> "ObserverBase":
        """Copy live calibration state without applying checkpoint restoration.

        Public ``convert(..., inplace=False)`` copies a prepared model before
        freezing. Its in-memory copy retains collection progress; deserializing
        a checkpoint still requires a fresh unfrozen collection cycle.
        """
        copied = type(self).__new__(type(self))
        memo[id(self)] = copied
        nn.Module.__setstate__(copied, deepcopy(self.__getstate__(), memo))
        return copied

    def __setstate__(self, state) -> None:
        """Restore module checkpoints without resuming explicit collection plans."""
        explicit_collection = (
            type(self).collection_steps is not ObserverBase.collection_steps
            or state.get("_collection_plan_snapshot") is not None
            or state.get("_collection_settlement") == "unavailable"
        )
        super().__setstate__(state)
        self._restore_collection_status(explicit_collection)

    def _restore_collection_status(self, explicit_collection: bool) -> None:
        """Retain explicit participation without restoring collection progress."""
        self._reset_collection_progress()
        if (
            not getattr(self, "_frozen", False)
            and (
                explicit_collection
                or type(self).collection_steps is not ObserverBase.collection_steps
            )
            and not (
                getattr(self, "_provenance", None) == "imported"
                and getattr(self, "_qparams_locked", False)
            )
        ):
            # This snapshot records only that the caller chose explicit steps.
            # Active/completed progress stays cleared until reset/recalibration.
            self._collection_plan_snapshot = self._collection_plan()
            self._requires_recalibration = True

    def get_extra_state(self) -> dict[str, Any]:
        """Serialize versioned lifecycle metadata and execution flags.

        Numerical subclasses preserve exact grids through their registered
        buffers and any additional subclass metadata.
        """
        return {
            "version": self.STATE_VERSION,
            "policy": self._frozen_policy or self._policy(),
            "frozen": self._frozen,
            "provenance": self._provenance,
            "observed_shape": self._observed_shape,
            "enabled": self.enabled,
            "fake_quant_enabled": self.fake_quant_enabled,
            "requires_recalibration": self._requires_recalibration,
            "explicit_collection": (
                self._explicit_collection()
                or self._collection_settlement == "unavailable"
            ),
        }

    def set_extra_state(self, state) -> None:
        """Restore lifecycle metadata, rejecting incompatible or corrupt state.

        Installed frozen state must pass validation under the current policy.
        """
        if not isinstance(state, dict) or state.get("version") != self.STATE_VERSION:
            raise RuntimeError(
                f"Observer {self.name!r}: unsupported frozen-state version; reprepare and recalibrate."
            )
        if state.get("policy") != self._policy():
            raise RuntimeError(
                f"Observer {self.name!r}: incompatible frozen policy; reprepare and recalibrate."
            )
        for field in (
            "frozen",
            "enabled",
            "fake_quant_enabled",
            "requires_recalibration",
        ):
            if not isinstance(state.get(field), bool):
                raise RuntimeError(
                    f"Observer {self.name!r}: corrupt frozen-state field {field}."
                )
        explicit_collection = state.get(
            "explicit_collection",
            type(self).collection_steps is not ObserverBase.collection_steps,
        )
        if not isinstance(explicit_collection, bool):
            raise RuntimeError(
                f"Observer {self.name!r}: corrupt frozen-state field explicit_collection."
            )
        self._frozen_policy = (
            state["policy"]
            if state["frozen"] or state.get("provenance") == "imported"
            else None
        )
        self._requires_recalibration = state["requires_recalibration"]
        self._frozen = state["frozen"]
        if self._frozen and self._requires_recalibration:
            raise RuntimeError(
                f"Observer {self.name!r}: frozen state requires recalibration."
            )
        if "provenance" not in state or "observed_shape" not in state:
            raise RuntimeError(
                f"Observer {self.name!r}: incomplete frozen-state schema."
            )
        self._provenance = state["provenance"]
        self._observed_shape = state["observed_shape"]
        self.enabled = state["enabled"]
        self.fake_quant_enabled = state["fake_quant_enabled"]
        self._restore_collection_status(explicit_collection)
        if self._frozen:
            snapshot = self.frozen_state
            if snapshot is None or self.enabled:
                raise RuntimeError(f"Observer {self.name!r}: corrupt frozen readiness.")
            self.validate_candidate(snapshot)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Load state, requiring fresh calibration when legacy metadata is absent."""
        legacy = prefix + "_extra_state" not in state_dict
        if legacy:
            self._reset_frozen_state()
            self._requires_recalibration = True
            self.enabled = True
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        if legacy and prefix + "_extra_state" in missing_keys:
            missing_keys.remove(prefix + "_extra_state")

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(name={self.name}, dtype={self.dtype}, "
            f"qscheme={self.qscheme}, channel_axis={self.channel_axis}, "
            f"enabled={self.enabled}, fake_quant_enabled={self.fake_quant_enabled})"
        )
