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

"""Model-agnostic fresh collection and streaming replay for prepared WrapQ models."""

from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Optional
from weakref import WeakSet

import torch
from torch import nn

from tico.quantization.wrapq.lifecycle import _inventory, _modules
from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.observers.base import (
    CollectionStep,
    Observation,
    ObserverBase,
    ObserverNotReadyError,
)
from tico.quantization.wrapq.wrappers.quant_module_base import (
    QuantModuleBase,
    RuntimeObservationSource,
    StaticObservationSource,
)

Source = RuntimeObservationSource | StaticObservationSource

# Ownership is scoped to a live run, outside observer state so copies remain free.
_active_observers: WeakSet[ObserverBase] = WeakSet()


def _override_address(config_path: Optional[str]) -> str:
    return "" if config_path is None else f" (override address: {config_path!r})"


@dataclass(frozen=True)
class PassReport:
    """One dataset traversal; calls counts callback invocations, not model forwards."""

    index: int
    items: int
    calls: int


@dataclass(frozen=True)
class StepReport:
    """Observer-local step execution; pass_index=None denotes independent static work."""

    name: str
    status: str
    pass_index: Optional[int]
    observations: int


@dataclass(frozen=True)
class SiteReport:
    """Metadata only: one lifecycle owner, possibly several legitimate delivery sites."""

    observer: str
    sites: tuple[str, ...]
    sources: tuple[str, ...]
    steps: tuple[StepReport, ...]
    status: str
    reason: str


@dataclass(frozen=True)
class CalibrationReport:
    """Executed collection, neither a checkpoint nor proof of frozen qparams."""

    passes: tuple[PassReport, ...]
    sites: tuple[SiteReport, ...]

    @property
    def runtime_passes(self) -> int:
        return len(self.passes)


@dataclass
class _Work:
    observer: ObserverBase
    name: str
    sites: tuple[str, ...]
    sources: tuple[Source, ...]
    plan: tuple[CollectionStep, ...]
    required: bool
    index: int = 0
    status: str = "pending"
    reason: str = ""
    steps: list[StepReport] = field(default_factory=list)

    @property
    def runtime(self) -> bool:
        return any(isinstance(s, RuntimeObservationSource) for s in self.sources)

    def context(self, pass_index=None) -> str:
        site = f"site {', '.join(self.sites) or self.name}"
        site += _override_address(getattr(self.observer, "config_path", None))
        step = (
            f", step {self.plan[min(self.index, len(self.plan) - 1)].name!r}"
            if self.plan
            else ""
        )
        return f"{site}{step}, pass {pass_index or 'static'}"

    def unavailable_reason(self, exc: ObserverNotReadyError) -> str:
        message = str(exc)
        address = _override_address(getattr(self.observer, "config_path", None))
        return message if address in message else f"{message}{address}"


@dataclass
class _GradientEvent:
    work: _Work
    step: CollectionStep
    site: str
    occurrence: int
    pass_index: int
    tensor: torch.Tensor
    context: Mapping[str, Any]
    version: int

    def location(self) -> str:
        return f"{self.work.context(self.pass_index)}, source {self.site!r}, occurrence {self.occurrence}"


@dataclass
class _GradientSession:
    active: dict[ObserverBase, _Work]
    pass_index: int
    events: list[_GradientEvent] = field(default_factory=list)
    delivering: Optional[_GradientEvent] = None
    capturing: bool = True


_gradient_session: ContextVar[Optional[_GradientSession]] = ContextVar(
    "wrapq_gradient_session", default=None
)


def observe_gradient(
    observer: ObserverBase,
    x: torch.Tensor,
    context: Mapping[str, Any],
    *,
    site: str,
) -> torch.Tensor:
    """Return and retain one differentiable boundary per observation occurrence.

    A clone isolates storage from x and separates branches even for identical
    inputs. Existing connectivity is preserved; a local leaf starts the graph only
    for floating activations with no upstream graph. The boundary and its storage
    aliases must not be mutated while the event is active, even under no_grad().
    The runner compares autograd version counters before differentiation and
    immediately before each delivery. Counter-bypassing writes are unsupported and
    can escape detection; native autograd errors may occur first. Delivery borrows
    a detached view, not an immutable copy: statistics hooks must not mutate it or
    retain the payload/context. See the WrapQ README for the full mutation contract.
    All ownership ends with the current sample, including on failure.
    """
    session = _gradient_session.get()
    if session is None or observer not in session.active:
        raise RuntimeError(
            f"Observer {observer.name!r}, source {site!r}: gradient observation requires an active calibration runner callback/session."
        )
    if not session.capturing:
        raise RuntimeError(
            f"Observer {observer.name!r}, source {site!r}: gradient observation during differentiation/delivery is unsupported; checkpoint recomputation and higher-order gradients are outside this calibration contract."
        )
    work = session.active[observer]
    step = work.plan[work.index]
    if observer.active_collection_step != step or not step.requires_grad:
        raise RuntimeError(
            f"Calibration {work.context(session.pass_index)}: gradient step changed during callback."
        )
    if x.numel() == 0:
        # Preserve the shared no-data gate within a valid runner session.
        # No differentiable event or loss is required for an empty delivery.
        observer.observe_shape_only(x)
        return x
    if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        raise RuntimeError(
            f"Calibration {work.context(session.pass_index)}, source {site!r}: gradient delivery through a no-grad/inference path is unsupported."
        )
    if not x.is_floating_point():
        raise RuntimeError(
            f"Calibration {work.context(session.pass_index)}, source {site!r}: gradient activations must be real floating-point tensors."
        )
    # Starting a local graph never changes the caller's tensor flags/storage.
    boundary = x.clone() if x.requires_grad else x.detach().clone().requires_grad_(True)
    session.events.append(
        _GradientEvent(
            work,
            step,
            site,
            len(session.events) + 1,
            session.pass_index,
            boundary,
            dict(context),
            boundary._version,
        )
    )
    return boundary


def validate_gradient_delivery(observer: ObserverBase) -> None:
    """Authorize only the runner's completed pair delivery, never manual replay."""
    session = _gradient_session.get()
    if (
        session is None
        or session.delivering is None
        or session.delivering.work.observer is not observer
        or session.delivering.step != observer.active_collection_step
    ):
        raise RuntimeError(
            f"Observer {observer.name!r}: completed gradient observations require runner/session delivery."
        )


def _finish_gradient_sample(session: _GradientSession, loss: Any) -> None:
    """Differentiate all actual events together, then deliver detached pairs once."""
    event = gradient = gradients = None
    try:
        sites = "; ".join(event.location() for event in session.events)
        context = f"Calibration gradient pass {session.pass_index}, {sites}"
        if (
            not isinstance(loss, torch.Tensor)
            or loss.ndim != 0
            or not loss.is_floating_point()
        ):
            raise RuntimeError(
                f"{context}: loss_fn must return one real floating-point scalar tensor."
            )
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"{context}: loss_fn returned a non-finite loss.")
        if not loss.requires_grad:
            raise RuntimeError(
                f"{context}: detached loss; loss_fn must connect to observed activations."
            )
        for event in session.events:
            if event.tensor._version != event.version:
                raise RuntimeError(
                    f"{context}: in-place mutation of gradient observation boundary at {event.site!r} is unsupported."
                )
        session.capturing = False
        gradients = torch.autograd.grad(
            loss,
            tuple(event.tensor for event in session.events),
            allow_unused=True,
            create_graph=False,
            retain_graph=False,
        )
        for event, gradient in zip(session.events, gradients):
            if gradient is None:
                raise RuntimeError(
                    f"{context}: missing/disconnected gradient for source {event.site!r}, occurrence {event.occurrence}; connect every executed observation to the supplied loss."
                )
            # Backward code or an earlier observer delivery may have mutated it.
            if event.tensor._version != event.version:
                raise RuntimeError(
                    f"{context}: in-place mutation of gradient observation boundary at {event.site!r} is unsupported."
                )
            session.delivering = event
            try:
                with torch.no_grad():
                    event.work.observer.observe(
                        Observation(
                            event.tensor.detach(), event.context, gradient.detach()
                        )
                    )
            except Exception as exc:
                raise RuntimeError(
                    f"{context}: gradient observer delivery failed: {exc}"
                ) from exc
            finally:
                session.delivering = None
    finally:
        # Exception tracebacks may outlive the failed call. Do not let runner
        # frames keep graph tensors or completed event handles alive.
        event = gradient = gradients = loss = None


def _run_gradient_sample(active, pass_index, prepared, sample, forward_fn, loss_fn):
    session = _GradientSession(
        {w.observer: w for w in active if w.plan[w.index].requires_grad}, pass_index
    )
    token = _gradient_session.set(session)
    outputs = loss = None
    try:
        with torch.enable_grad():
            outputs = forward_fn(prepared, sample)
            # An unvisited optional site remains unavailable, rather than forcing
            # an unrelated loss/gradient on a callback with no gradient events.
            if session.events:
                loss = loss_fn(outputs, sample)
                _finish_gradient_sample(session, loss)
    finally:
        session.delivering = None
        session.events.clear()
        session.active.clear()
        _gradient_session.reset(token)
        outputs = loss = None


def _qualified(prefix: str, local: str) -> str:
    return f"{prefix}.{local}" if prefix else local


def _sources(root, modules, observers):
    names = {m: name for name, m in root.named_modules()}
    sources: dict[ObserverBase, list[tuple[str, Source]]] = {o: [] for o in observers}
    for module in modules:
        owned = {o for group in module.local_observer_groups().values() for o in group}
        sites = set()
        for source in module.observation_sources():
            if not isinstance(
                source, (RuntimeObservationSource, StaticObservationSource)
            ):
                raise RuntimeError(
                    f"{names[module]}: invalid observation source declaration."
                )
            site = _qualified(names[module], source.site)
            if not isinstance(source.site, str) or not source.site or site in sites:
                raise RuntimeError(
                    f"{site}: duplicate or invalid source site declaration."
                )
            sites.add(site)
            if source.observer not in owned:
                raise RuntimeError(
                    f"{site}: source has no declared local observer ownership."
                )
            if isinstance(source, RuntimeObservationSource) and (
                not isinstance(source.available_context, frozenset)
                or not all(isinstance(k, str) and k for k in source.available_context)
            ):
                raise RuntimeError(f"{site}: invalid available_context declaration.")
            if isinstance(source, RuntimeObservationSource) and not isinstance(
                source.supports_grad, bool
            ):
                raise RuntimeError(f"{site}: invalid supports_grad declaration.")
            sources[source.observer].append((site, source))
    return names, sources


def _resolve(
    source: StaticObservationSource, work: _Work, pass_index=None
) -> Observation:
    try:
        observation = source.resolve()
        if not isinstance(observation, Observation) or not isinstance(
            observation.tensor, torch.Tensor
        ):
            raise TypeError(
                "Static resolver must return an Observation containing a tensor."
            )
        return observation
    except Exception as exc:
        raise RuntimeError(
            f"Calibration {work.context(pass_index)}: static resolver failed: {exc}"
        ) from exc


def _structure_signature(root: nn.Module) -> tuple[int, ...]:
    """Read distinct live registrations without rebuilding ownership or sources."""
    return tuple(
        id(module)
        for module in root.modules()
        if isinstance(module, (QuantModuleBase, ObserverBase))
    )


def _signature(root):
    modules = _modules(root)
    groups, required, observers, conditional = _inventory(root, modules)
    _, sources = _sources(root, modules, observers)
    return (
        tuple(modules),
        tuple(observers),
        tuple(m for m in root.modules() if isinstance(m, ObserverBase)),
        tuple(groups.items()),
        frozenset(required),
        tuple((module, frozenset(routes)) for module, routes in conditional.items()),
        tuple(
            (
                o,
                tuple(
                    (
                        site,
                        type(s),
                        getattr(s, "available_context", None),
                        getattr(s, "supports_grad", None),
                    )
                    for site, s in entries
                ),
            )
            for o, entries in sources.items()
        ),
    )


def _preflight(root):
    modules = _modules(root)
    if any(m._mode is not Mode.CALIB for m in modules):
        raise RuntimeError(
            "calibrate() requires prepared WrapQ wrappers in Mode.CALIB."
        )
    for module in modules:
        module.validate_calibration_runner()
    _, required, observers, _ = _inventory(root, modules)
    names, sources = _sources(root, modules, observers)
    for module in modules:
        for dependency in module._freeze_dependencies():
            if dependency not in observers:
                try:
                    dependency.require_frozen()
                except Exception as exc:
                    raise RuntimeError(
                        f"Calibration {names[module]}: borrowed dependency is not ready: {exc}"
                    ) from exc
    work = []
    for observer in observers:
        name = names[observer]
        entries = sources[observer]
        item = _Work(
            observer,
            name,
            tuple(site for site, _ in entries),
            tuple(s for _, s in entries),
            observer.collection_plan(),
            observer in required,
        )
        work.append(item)
        try:
            observer.validate_loaded_state()
            if observer.authoritative_collection:
                observer.validate_statistics_ready(require_extent=False)
                item.status, item.reason = (
                    "skipped",
                    "authoritative frozen/locked state",
                )
            elif not observer.collection_required:
                observer.validate_statistics_ready()
                if not observer.needs_no_data_collection_reset:
                    observer.validate_collection_ready()
                item.status, item.reason = (
                    "skipped",
                    "policy requires no numerical collection",
                )
            elif not observer.enabled:
                # Disabled collection alone is never evidence of usable state.
                observer.validate_collection_ready()
                observer.validate_statistics_ready()
                item.status, item.reason = (
                    "skipped",
                    "collection disabled; existing statistics validated",
                )
            needs_sources = item.status == "pending"
            if observer.authoritative_collection:
                try:
                    observer.validate_statistics_ready()
                except ObserverNotReadyError:
                    needs_sources = True
            if not entries and needs_sources:
                raise RuntimeError(
                    "incomplete source coverage: no declared observation sources"
                )
            if item.status != "pending":
                continue
            for step in item.plan:
                if step.requires_grad and observer.qscheme.is_per_channel():
                    raise RuntimeError(
                        f"step {step.name!r}: per-channel gradient activations are unsupported"
                    )
                for site, source in entries:
                    if step.requires_grad and (
                        not isinstance(source, RuntimeObservationSource)
                        or not source.supports_grad
                    ):
                        raise RuntimeError(
                            f"site {site}, step {step.name!r}: requires_grad needs a supported runtime differentiable boundary; static weight/bias and unaudited runtime sources are unsupported"
                        )
                    if isinstance(source, RuntimeObservationSource):
                        available = source.available_context
                    else:
                        observation = _resolve(source, item)
                        available = frozenset(observation.context)
                        del observation
                    missing = step.required_context - available
                    if missing:
                        raise RuntimeError(
                            f"site {site}, step {step.name!r}: missing required context: {', '.join(sorted(missing))}"
                        )
        except ObserverNotReadyError as exc:
            # Only genuinely unavailable disabled optional state is skippable.
            if item.required or observer.enabled or observer.authoritative_collection:
                raise ObserverNotReadyError(
                    f"Calibration {item.context()}: {exc}"
                ) from exc
            item.status, item.reason = "unavailable", item.unavailable_reason(exc)
        except Exception as exc:
            prefix = f"Calibration {item.context()}:"
            message = str(exc)
            if not message.startswith(prefix):
                message = f"{prefix} {message}"
            raise RuntimeError(message) from exc
    return work


def _begin(item, pass_index=None):
    try:
        item.observer.begin_step(item.plan[item.index])
    except Exception as exc:
        raise RuntimeError(
            f"Calibration {item.context(pass_index)}: begin failed: {exc}"
        ) from exc


def _deliver_static(item, pass_index=None, *, shape_only=False):
    for source in item.sources:
        if not isinstance(source, StaticObservationSource):
            continue
        observation = _resolve(source, item, pass_index)
        try:
            if shape_only:
                item.observer.observe_shape_only(observation.tensor)
            else:
                item.observer.observe(observation)
        except Exception as exc:
            raise RuntimeError(
                f"Calibration {item.context(pass_index)}, source {source.site}: observe failed: {exc}"
            ) from exc
        finally:
            del observation


def _end(item, pass_index=None):
    observer = item.observer
    count = observer.step_observations
    if count == 0:
        message = f"Calibration {item.context(pass_index)}: no usable observations (empty data or unvisited branch)."
        if item.required:
            raise ObserverNotReadyError(message)
        item.status, item.reason = "unavailable", message
        item.steps.append(
            StepReport(item.plan[item.index].name, "unavailable", pass_index, 0)
        )
        observer.settle_collection("unavailable")
        return
    try:
        observer.end_step(item.plan[item.index])
        if item.index + 1 == len(item.plan):
            observer.settle_collection("complete")
    except Exception as exc:
        raise RuntimeError(
            f"Calibration {item.context(pass_index)}: end/readiness failed: {exc}"
        ) from exc
    item.steps.append(
        StepReport(item.plan[item.index].name, "complete", pass_index, count)
    )
    item.index += 1
    if item.index == len(item.plan):
        item.status = "complete"


@torch.no_grad()
def run_calibration(
    prepared: nn.Module,
    *,
    data_factory: Callable[[], Iterable[Any]],
    forward_fn: Callable[[nn.Module, Any], Any],
    loss_fn: Optional[Callable[[Any, Any], torch.Tensor]] = None,
) -> CalibrationReport:
    """Collect fresh statistics; stream equivalent caller-owned inputs on each pass.

    Does not retain samples/outputs, derive grids, change training flags or enable
    collection/fake quantization. Failed cycles require a complete fresh retry.
    """
    if not callable(data_factory) or not callable(forward_fn):
        raise TypeError("data_factory and forward_fn must be callable.")
    if any(
        observer in _active_observers
        for observer in prepared.modules()
        if isinstance(observer, ObserverBase)
    ):
        raise RuntimeError(
            "calibrate() cannot overlap an active run owning the same observers."
        )
    if loss_fn is not None and not callable(loss_fn):
        raise TypeError("loss_fn must be callable when supplied.")
    work = _preflight(prepared)
    gradient_work = [
        w
        for w in work
        if w.status == "pending" and any(s.requires_grad for s in w.plan)
    ]
    if gradient_work:
        contexts = "; ".join(w.context() for w in gradient_work)
        if loss_fn is None:
            raise RuntimeError(
                f"Calibration {contexts}: loss_fn is required for pending gradient collection steps."
            )
        if torch.is_inference_mode_enabled():
            raise RuntimeError(
                f"Calibration {contexts}: gradient collection is unsupported under outer torch.inference_mode()."
            )
    initial_signature = _signature(prepared)
    initial_structure = _structure_signature(prepared)
    participating = [w for w in work if w.status == "pending"]
    no_data_resets = [
        w
        for w in work
        if w.status == "skipped" and w.observer.needs_no_data_collection_reset
    ]
    passes: list[PassReport] = []
    previous_count = None
    iterator = sample = iterable = None
    pass_index = None
    _active_observers.update(w.observer for w in work)
    try:
        setattr(prepared, "_tico_calibration_failed", True)
        for item in no_data_resets:
            item.observer.reset_no_data_collection()
        for item in participating:
            item.observer.start_collection_cycle()
        for item in work:
            if item.status == "skipped":
                item.observer.settle_collection("skipped")
            elif item.status == "unavailable":
                item.observer.settle_collection("unavailable")
        # Imported static per-channel grids may need extent, but no statistics.
        for item in work:
            if item.observer.authoritative_collection:
                _deliver_static(item, shape_only=True)
        while True:
            # Exhaust independent static work without requesting a dataset.
            for item in work:
                while item.status == "pending" and not item.runtime:
                    _begin(item)
                    _deliver_static(item)
                    _end(item)
            active = [w for w in work if w.status == "pending" and w.runtime]
            # Pending authoritative runtime extents also require a shape pass.
            pending_shapes = []
            for item in work:
                if (
                    item.observer.authoritative_collection
                    and item.status != "unavailable"
                ):
                    try:
                        item.observer.validate_statistics_ready()
                    except ObserverNotReadyError:
                        pending_shapes.append(item)
            if not active and not pending_shapes:
                break
            pass_index = len(passes) + 1
            for item in active:
                _begin(item, pass_index)
                _deliver_static(item, pass_index)
            items = calls = 0
            try:
                iterable = data_factory()
                iterator = iter(iterable)
                for sample in iterator:
                    items += 1
                    calls += 1
                    if any(w.plan[w.index].requires_grad for w in active):
                        _run_gradient_sample(
                            active, pass_index, prepared, sample, forward_fn, loss_fn
                        )
                    else:
                        forward_fn(prepared, sample)
                    sample = None
                    if _structure_signature(prepared) != initial_structure:
                        raise RuntimeError(
                            "Wrapper/observer structure changed during forward; "
                            "lazy calibration sites are unsupported"
                        )
                if _signature(prepared) != initial_signature:
                    raise RuntimeError(
                        "Observer/source inventory changed during calibration"
                    )
                if previous_count is not None and items != previous_count:
                    raise RuntimeError(
                        f"inconsistent replay yielded-item counts: expected {previous_count}, received {items} (empty/exhausted iterator)"
                    )
                if items == 0 and any(w.required for w in active + pending_shapes):
                    raise ObserverNotReadyError(
                        "empty/exhausted calibration iterable while runtime observations are required"
                    )
            except Exception as exc:
                contexts = "; ".join(w.context(pass_index) for w in work)
                raise RuntimeError(
                    f"Calibration runtime pass {pass_index}, {contexts}: {exc}"
                ) from exc
            finally:
                iterator = iterable = sample = None
            previous_count = items
            passes.append(PassReport(pass_index, items, calls))
            for item in active:
                _end(item, pass_index)
            for item in pending_shapes:
                try:
                    item.observer.validate_statistics_ready()
                except ObserverNotReadyError as exc:
                    if item.required:
                        raise ObserverNotReadyError(
                            f"Calibration {item.context(pass_index)}: {exc}"
                        ) from exc
                    item.status, item.reason = "unavailable", item.unavailable_reason(
                        exc
                    )
        for item in work:
            try:
                item.observer.validate_collection_ready()
                item.observer.validate_statistics_ready()
            except ObserverNotReadyError as exc:
                if item.required:
                    raise ObserverNotReadyError(
                        f"Calibration {item.context(pass_index)}: {exc}"
                    ) from exc
                item.status, item.reason = "unavailable", item.unavailable_reason(exc)
                item.observer.settle_collection("unavailable")
        setattr(prepared, "_tico_calibration_failed", False)
        return CalibrationReport(
            tuple(passes),
            tuple(
                SiteReport(
                    w.name,
                    w.sites,
                    tuple(
                        (
                            "static"
                            if isinstance(s, StaticObservationSource)
                            else "runtime"
                        )
                        for s in w.sources
                    ),
                    tuple(w.steps)
                    + tuple(
                        StepReport(
                            s.name,
                            w.status if w.status == "skipped" else "unavailable",
                            None,
                            0,
                        )
                        for s in w.plan[len(w.steps) :]
                    ),
                    w.status,
                    w.reason,
                )
                for w in work
            ),
        )
    except Exception:
        for item in participating:
            item.observer.invalidate_collection()
        raise
    finally:
        _active_observers.difference_update(w.observer for w in work)
        iterator = iterable = sample = None
