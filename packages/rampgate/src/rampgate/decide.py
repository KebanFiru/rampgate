"""``decide(snapshot, now, config, policy, admission) -> Decision``: pure admission
(docs/algorithm.md).

Work is done in a fixed order on a local working copy of the state, so later
steps see the effect of earlier ones within the same tick:

1. actions waiting in the outbox;
2. ``Requeue(START_TIMEOUT)`` for jobs stuck in STARTING;
3. ``Stop`` for jobs with a stop request;
4. ``MarkStable`` (Rule S), then ``Stop(vacate=True)`` (Rule V) on devices a managed
   change pushed above ``C * (1 - vacate_headroom)``;
5. ``Warn(QueueStopped)`` for STOP_QUEUE failures (it pauses admission);
6. admission in policy order, with per-device head-of-line blocking. The
   `Admission` decides whether a candidate fits a device and whether Rule P's
   one-warming-job slot applies; the default, `PROBATION`, is Rules P and A.
   Baselines in ``rampgate.sim.baselines`` swap only this step;
7. edge-triggered warnings: ``Warn`` for conditions that became true and
   ``WarnCleared`` for those that stopped (``CapacityExceeded``,
   ``Overcommitted``, ``ForeignUsageHigh``);
8. ``GroupCompleted``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Protocol

from rampgate.actions import (
    Action,
    CapacityExceeded,
    ExitStorm,
    ForeignUsageHigh,
    GroupCompleted,
    HintExceeded,
    JobNotObserved,
    MarkStable,
    NoUsageObserved,
    Overcommitted,
    QueueStopped,
    Requeue,
    RequeueReason,
    Start,
    Stop,
    UpdateReservation,
    Warn,
    WarnCleared,
    WarningKind,
    key_id,
    warning_key,
)
from rampgate.config import Config
from rampgate.explain import (
    AwaitingResume,
    BlockedByForeignUsage,
    DeviceHeldFor,
    EnginePaused,
    ExitStormHold,
    Explanation,
    GangPartiallyBlocked,
    InsufficientResources,
    RejectedByAdmission,
    UnknownEstimateBlocked,
    WaitingForExclusiveDevice,
    WaitingForIsolation,
    WaitingForSibling,
    WaitingForWarmup,
)
from rampgate.model import (
    ACTIVE_STATES,
    TERMINAL_STATES,
    Device,
    DeviceId,
    JobId,
    JobRuntime,
    JobState,
    Snapshot,
    State,
    StopReason,
    frozen_map,
)
from rampgate.policies.base import OrderingPolicy
from rampgate.reducer import IgnoredEvent, reduce
from rampgate.resources import Resources
from rampgate.stability import below_usage_floor, is_stable

__all__ = [
    "PROBATION",
    "Admission",
    "Decision",
    "DeviceLoad",
    "ProbationAdmission",
    "decide",
    "device_loads",
    "managed_changes",
    "managed_load",
    "measured_free",
    "storm_hold",
]

_WARMING_LIKE = (JobState.STARTING, JobState.WARMING)


@dataclass(frozen=True, slots=True)
class Decision:
    actions: tuple[Action, ...]
    explanations: Mapping[JobId, Explanation] = field(default_factory=frozen_map)
    ignored_events: tuple[IgnoredEvent, ...] = ()


@dataclass(frozen=True, slots=True)
class DeviceLoad:
    """The accounting of docs/algorithm.md for one device at ``now``."""

    capacity: Resources
    foreign: Resources
    reserved: Resources
    warming_usage: Resources
    warming_job: JobId | None

    @property
    def available(self) -> Resources:
        """``C - F``, clamped at 0."""
        return self.capacity.sub(self.foreign, clamp=True)

    @property
    def committed(self) -> Resources:
        """``F + sum(R stable) + sum(usage warming)``."""
        return self.foreign + self.reserved + self.warming_usage

    @property
    def free(self) -> Resources:
        """``free_d = C - F - sum(R stable) - sum(usage warming)``, clamped at 0."""
        return self.capacity.sub(self.committed, clamp=True)

    def admits(self, estimate: Resources, *, ignore_foreign: bool = False) -> bool:
        """Rule A for a known estimate, compared directly (never via a clamped ``free_d``).

        On an overcommitted device even a zero estimate is refused.
        """
        committed = self.committed if not ignore_foreign else self.reserved + self.warming_usage
        return (committed + estimate).fits_in(self.capacity)


def _is_warming_like(rt: JobRuntime) -> bool:
    """STARTING, WARMING, or STOPPING before it became stable."""
    return rt.state in _WARMING_LIKE or (rt.state is JobState.STOPPING and not rt.reservation)


def _warming_load(
    rt: JobRuntime, d: DeviceId, config: Config, capacity: Resources, quantum: Resources
) -> Resources:
    """``W_j,d`` (Rule A): ``max(charge, usage)`` for a trusted estimate, with the charge
    computed from what the `Start` recorded (estimate, observations, foreign usage at
    admission); ``max(E, usage)`` for an untrusted one (0 if the estimate was unknown)."""
    usage = rt.usage.get(d, Resources())
    estimate = rt.admitted_estimate.get(d)
    if estimate is None:
        return usage
    if d in rt.trusted:
        amount = _charge(
            estimate,
            observations=rt.admitted_observations.get(d, 0),
            capacity=capacity,
            foreign=rt.admitted_foreign.get(d, Resources()),
            quantum=quantum,
            config=config,
        )
        return usage.max(amount)
    return usage.max(estimate)


def _trusted_margin(observations: int, config: Config) -> float:
    """Rule A: ``trusted_margin`` needs ``min_trusted_observations`` observations."""
    if observations >= config.min_trusted_observations:
        return config.trusted_margin
    return config.safety_margin


def _charge(
    estimate: Resources,
    *,
    observations: int,
    capacity: Resources,
    foreign: Resources,
    quantum: Resources,
    config: Config,
) -> Resources:
    """The charge function of a trusted estimate (docs/algorithm.md, Rule A, I22): per
    dimension ``min(E * m + q_d, C_d - F_d)``. One function for admission and accounting.

    The cap is nudged down by ulps until ``F + cap <= C`` holds in floating point, so a
    capped job always passes the direct comparison on an otherwise idle device."""
    margin = _trusted_margin(observations, config)
    out: dict[str, float] = {}
    for dim, value in estimate.items():
        amount = value * margin + quantum[dim]
        f, c = foreign[dim], capacity[dim]
        cap = max(0.0, c - f)
        if amount > cap:
            amount = cap
            while amount > 0 and f + amount > c:
                amount = math.nextafter(amount, 0.0)
        out[dim] = amount
    return Resources(out)


def _quantum(device: Device) -> Resources:
    """``q_d``: the device's allocation granularity."""
    return device.alloc_granularity


def device_loads(state: State, now: float, config: Config) -> dict[DeviceId, DeviceLoad]:
    """Per device: foreign, stable reservations, warming load and the probation-slot holder.

    ``warming_job`` is the untrusted warming job (Rule P); trusted ones only add load.
    """
    loads: dict[DeviceId, DeviceLoad] = {}
    for d, ds in sorted(state.devices.items()):
        reserved = Resources()
        warming_usage = Resources()
        warming_job: JobId | None = None
        for rt in state.jobs_on(d):
            if _is_warming_like(rt):
                warming_usage += _warming_load(rt, d, config, ds.capacity, _quantum(ds.device))
                if d not in rt.trusted:
                    warming_job = warming_job or rt.id
            elif rt.state in (JobState.STABLE, JobState.STOPPING):
                reserved = reserved + rt.reservation.get(d, Resources())
        loads[d] = DeviceLoad(
            capacity=ds.capacity,
            foreign=ds.foreign_at(now, config.foreign_window_s),
            reserved=reserved,
            warming_usage=warming_usage,
            warming_job=warming_job,
        )
    return loads


def measured_free(state: State, device_id: DeviceId, now: float, config: Config) -> Resources:
    """``C - F - sum(last observed usage of active jobs)``, clamped at 0.

    What a naive scheduler sees as free: no reservations, no probation; a job
    that has not reported usage yet counts as 0.
    """
    ds = state.devices[device_id]
    used = ds.foreign_at(now, config.foreign_window_s)
    for rt in state.jobs_on(device_id):
        if rt.state in ACTIVE_STATES:
            used = used + rt.usage.get(device_id, Resources())
    return ds.capacity.sub(used, clamp=True)


class Admission(Protocol):
    """The admission step of `decide`: everything else is shared by every strategy.

    ``estimate`` is the amount to admit: the charge for a trusted estimate (docs/algorithm.md,
    Rule A), else the estimate (None if unknown).
    ``probation``: whether Rule P applies (at most one STARTING/WARMING job per
    device). ``fits``: whether ``rt`` may start on ``device_id`` this tick
    (``force`` jobs skip it);
    ``state`` already includes the starts made earlier in the tick and ``load``
    their estimates.
    """

    @property
    def name(self) -> str: ...

    @property
    def probation(self) -> bool: ...

    def fits(
        self,
        rt: JobRuntime,
        device_id: DeviceId,
        *,
        estimate: Resources | None,
        load: DeviceLoad,
        state: State,
        now: float,
        config: Config,
    ) -> bool: ...


@dataclass(frozen=True, slots=True)
class ProbationAdmission:
    """rampgate's own admission: Rule A, optionally without Rule P (an ablation).

    ``vacate`` (Rule V) and ``isolation`` (isolation retry) are rampgate's own rules too;
    `decide` applies them only for admissions that set them, so baselines are unchanged.
    """

    name: str = "Probation"
    probation: bool = True
    vacate: bool = True
    isolation: bool = True

    def fits(
        self,
        rt: JobRuntime,
        device_id: DeviceId,
        *,
        estimate: Resources | None,
        load: DeviceLoad,
        state: State,
        now: float,
        config: Config,
    ) -> bool:
        if estimate is None:
            return load.admits(config.unknown_min_free_for(load.capacity))
        return load.admits(estimate)


PROBATION: Admission = ProbationAdmission()


class _Tick:
    """Mutable scratch space for one call of ``decide``; never escapes it."""

    def __init__(self, snapshot: Snapshot, now: float, config: Config) -> None:
        self.snapshot = snapshot
        self.now = now
        self.config = config
        self.state = snapshot.state
        self.actions: list[Action] = []
        self.explanations: dict[JobId, Explanation] = {}
        self.admission_evaluated = False
        self.foreign_blocked: dict[DeviceId, list[JobId]] = {}

    def emit(self, action: Action) -> None:
        self.actions.append(action)
        self.state = reduce(self.state, action, self.config)

    def warn_once(self, warning: WarningKind) -> None:
        if key_id(*warning_key(warning)) not in self.state.warned:
            self.emit(Warn(warning))

    def jobs(self, *states: JobState) -> list[JobRuntime]:
        return sorted(
            (rt for rt in self.state.jobs.values() if rt.state in states),
            key=lambda rt: rt.submit_seq,
        )


def decide(
    snapshot: Snapshot,
    now: float,
    config: Config,
    policy: OrderingPolicy,
    admission: Admission = PROBATION,
) -> Decision:
    """Pure: the same snapshot, ``now``, config, policy and admission give the same decision.

    ``policy.head_of_line_blocking`` defaults to False and ``policy.queue_stops``
    to "none" when a duck-typed policy does not define them.
    """
    tick = _Tick(snapshot, now, config)
    for action in snapshot.state.outbox:
        tick.emit(action)
    _start_timeouts(tick)
    _stops(tick)
    _mark_stable(tick)
    if getattr(admission, "vacate", False):
        _vacate(tick)
    queue_stops = getattr(policy, "queue_stops", None)
    for group, job_id in queue_stops(tick.state) if queue_stops is not None else ():
        tick.warn_once(QueueStopped(group, job_id))
    _admit(tick, policy, admission)
    _edge_warnings(tick)
    for group, outcome in policy.completed_groups(tick.state):
        if group not in tick.state.completed_groups:
            tick.emit(GroupCompleted(group, outcome))
    _explain_waiting(tick, policy)
    return Decision(
        tuple(tick.actions),
        frozen_map(dict(sorted(tick.explanations.items()))),
        snapshot.state.ignored_events,
    )


def _start_timeouts(tick: _Tick) -> None:
    for rt in tick.jobs(JobState.STARTING):
        since = rt.starting_since
        if since is not None and tick.now - since >= tick.config.start_timeout_s:
            estimates = {d: rt.prev_estimate(d) for d in rt.job.devices}
            tick.emit(Requeue(rt.id, rt.attempt + 1, estimates, RequeueReason.START_TIMEOUT))


def _stops(tick: _Tick) -> None:
    for rt in tick.jobs(JobState.STARTING, JobState.WARMING, JobState.STABLE):
        if rt.stop_intent is not None:
            tick.emit(Stop(rt.id, rt.attempt, rt.stop_intent, tick.config.preempt_grace_s))


def _usage_floors(state: State) -> dict[DeviceId, Resources]:
    return {d: ds.device.stable_min_usage for d, ds in state.devices.items()}


def _mark_stable(tick: _Tick) -> None:
    margin = tick.config.safety_margin
    floors = _usage_floors(tick.state)
    for rt in tick.jobs(JobState.WARMING):
        if not is_stable(rt, tick.now, tick.config, floors):
            continue
        reservation = {}
        for d in rt.job.devices:
            if d in rt.last_obs_t:
                reservation[d] = rt.peak.get(d, Resources()).scale(margin)
            else:
                estimate = tick.snapshot.estimate(rt, d)
                reservation[d] = Resources() if estimate is None else estimate.scale(margin)
        tick.emit(MarkStable(rt.id, rt.attempt, reservation, tick.now))


def managed_changes(
    actions: Iterable[Action], forced: frozenset[JobId] = frozenset()
) -> set[DeviceId]:
    """Devices where a STABLE reservation changed (Rule V's trigger): a ``MarkStable`` or
    ``UpdateReservation`` among ``actions``. Warming usage and foreign usage never trigger,
    nor do the jobs in ``forced`` (docs/algorithm.md, Rule V)."""
    changed: set[DeviceId] = set()
    for action in actions:
        if isinstance(action, MarkStable | UpdateReservation) and action.job_id not in forced:
            changed.update(action.reservation)
    return changed


def managed_load(rt: JobRuntime, d: DeviceId) -> Resources:
    """Rule V's ``U_d`` term of a job: its observed peak once STABLE, else its usage."""
    if rt.state is JobState.STABLE:
        return rt.peak.get(d, Resources())
    return rt.usage.get(d, Resources())


def _vacate(tick: _Tick) -> None:
    """Rule V (docs/algorithm.md): where a ``MarkStable``/``UpdateReservation`` left
    ``U_d > C * (1 - vacate_headroom)``, stop the newest admitted STABLE jobs until it fits.
    A ramping job is never a victim (it keeps growing while it stops), and the last
    non-stopping managed job on a device is never vacated. Forced jobs (``force=True``)
    are left out: not in ``U_d``, not in that count, never victims, and their changes do not
    trigger it."""
    forced = frozenset(j for j, rt in tick.state.jobs.items() if rt.job.force)
    for d in sorted(managed_changes(tick.actions, forced)):
        ds = tick.state.devices.get(d)
        if ds is None:
            continue
        limit = ds.capacity.scale(1 - tick.config.vacate_headroom)
        foreign = ds.foreign_at(tick.now, tick.config.foreign_window_s)
        running = [
            rt
            for rt in tick.state.jobs_on(d)
            if rt.state in (*_WARMING_LIKE, JobState.STABLE) and not rt.job.force
        ]
        while len(running) > 1:
            load = foreign
            for rt in running:
                load = load + managed_load(rt, d)
            stable = [rt for rt in running if rt.state is JobState.STABLE]
            if not stable or not load.exceeds(limit):
                break
            victim = max(stable, key=lambda rt: (rt.admit_seq or -1, rt.submit_seq))
            tick.emit(
                Stop(
                    victim.id,
                    victim.attempt,
                    StopReason.PREEMPT,
                    tick.config.preempt_grace_s,
                    vacate=True,
                )
            )
            running.remove(victim)


def _isolation_holders(state: State, candidates: Iterable[JobId] = ()) -> dict[DeviceId, JobId]:
    """Per device, the waiting isolation job: the oldest OOM requeue first, then the
    sibling-hold measurement candidates by submit order (docs/algorithm.md)."""
    holders: dict[DeviceId, JobId] = {}
    waiting = sorted(
        (
            rt
            for rt in state.jobs.values()
            if rt.state is JobState.PENDING and rt.isolate_seq is not None
        ),
        key=lambda rt: rt.isolate_seq or 0,
    )
    waiting += sorted((state.jobs[j] for j in candidates), key=lambda rt: rt.submit_seq)
    for rt in waiting:
        for d in rt.job.devices:
            holders.setdefault(d, rt.id)
    return holders


@dataclass(frozen=True, slots=True)
class SiblingHolds:
    """The sibling hold of one tick (docs/algorithm.md): who waits for which sibling, and
    the measurement candidates that run under the isolation rules."""

    waits: Mapping[JobId, JobId] = field(default_factory=dict)
    candidates: frozenset[JobId] = frozenset()


def _hold_applies(snapshot: Snapshot, rt: JobRuntime, flagged: Iterable[JobRuntime]) -> bool:
    """``rt``'s template peak is not measured on some device, and a sibling died first
    (a flagged sibling, or a level-0 lower bound)."""
    devices = rt.job.devices
    if all((rt.id, d) in snapshot.measured for d in devices):
        return False
    return any(o.id != rt.id for o in flagged) or any(
        (rt.id, d) in snapshot.lower_bound for d in devices
    )


def sibling_holds(snapshot: Snapshot) -> SiblingHolds:
    """The condition-based sibling hold: a PENDING job whose template's peak is not
    measured yet, after a sibling died before its peak was measured, waits for (1) the
    oldest flagged sibling, else (2) the oldest running sibling, else (3) the measurement
    candidate (the earliest held job), which runs alone like an isolation retry."""
    templates: dict[str, list[JobRuntime]] = {}
    for rt in snapshot.state.jobs.values():
        if rt.state in TERMINAL_STATES or not rt.job.fingerprint or not rt.job.fingerprint[0]:
            continue
        templates.setdefault(rt.job.fingerprint[0], []).append(rt)
    waits: dict[JobId, JobId] = {}
    candidates: set[JobId] = set()
    for jobs in templates.values():
        flagged = sorted(
            (rt for rt in jobs if rt.isolate_seq is not None), key=lambda rt: rt.isolate_seq or 0
        )
        running = sorted(
            (rt for rt in jobs if rt.state in ACTIVE_STATES),
            key=lambda rt: (rt.admit_seq if rt.admit_seq is not None else -1, rt.id),
        )
        held = sorted(
            (
                rt
                for rt in jobs
                if rt.state is JobState.PENDING and _hold_applies(snapshot, rt, flagged)
            ),
            key=lambda rt: rt.submit_seq,
        )
        for rt in held:
            if flagged:
                if flagged[0].id != rt.id:  # the oldest flagged job is the isolation retry
                    waits[rt.id] = flagged[0].id
            elif running:
                waits[rt.id] = running[0].id
            elif rt is held[0]:  # the earliest held job measures the template, alone
                candidates.add(rt.id)
            else:
                waits[rt.id] = held[0].id
    return SiblingHolds(waits, frozenset(candidates))


def _isolation_wait(
    state: State,
    rt: JobRuntime,
    isolating: Mapping[DeviceId, JobId],
    candidates: frozenset[JobId] = frozenset(),
) -> Explanation | None:
    """Why an isolation retry or measurement candidate, or a job on a device it holds,
    cannot start (docs/algorithm.md)."""
    taken = [d for d in rt.job.devices if isolating.get(d, rt.id) != rt.id]
    if taken:
        return DeviceHeldFor(taken[0], isolating[taken[0]])
    if rt.isolate_seq is None and rt.id not in candidates:
        return None
    for d in rt.job.devices:
        if any(o.id != rt.id and o.state in ACTIVE_STATES for o in state.jobs_on(d)):
            return WaitingForIsolation(d)
    return None


def storm_hold(state: State, now: float) -> float | None:
    """The time admission resumes after an exit storm, or None (``Config.exit_storm_count``)."""
    until = state.storm_until
    return until if until is not None and now < until else None


def _admit(tick: _Tick, policy: OrderingPolicy, admission: Admission) -> None:  # noqa: PLR0915 - one ordered pass
    if tick.state.paused or storm_hold(tick.state, tick.now) is not None:
        return
    tick.admission_evaluated = True
    loads = device_loads(tick.state, tick.now, tick.config)
    warming = {d: load.warming_job for d, load in loads.items() if load.warming_job is not None}
    # An untrusted job marked STABLE at ``now`` keeps its probation slot for the rest of
    # this tick, so the estimator sees its running history record first (Rule P/H).
    for stable in tick.jobs(JobState.STABLE):
        if stable.stable_at == tick.now:
            for d in stable.job.devices:
                if d not in stable.trusted:
                    warming.setdefault(d, stable.id)
    trust_mode = tick.config.probation == "untrusted_only"
    held: dict[DeviceId, JobId] = {}
    blocking = bool(getattr(policy, "head_of_line_blocking", False))
    isolation = bool(getattr(admission, "isolation", False))
    holds = sibling_holds(replace(tick.snapshot, state=tick.state)) if isolation else SiblingHolds()
    isolating = _isolation_holders(tick.state, holds.candidates) if isolation else {}

    def observed(rt: JobRuntime, d: DeviceId) -> int:
        return tick.snapshot.observations.get((rt.id, d), 0)

    for job_id in list(policy.candidates(tick.state, tick.now)):
        rt = tick.state.jobs.get(job_id)
        if rt is None or rt.state is not JobState.PENDING:
            continue
        devices = rt.job.devices
        # An isolation hold on d takes precedence over head-of-line holds on d: a
        # candidate waiting for d's isolation holder never closes d for that holder.
        held_devices = [d for d in devices if d in held and isolating.get(d) != rt.id]
        if held_devices:
            d = held_devices[0]
            tick.explanations[job_id] = DeviceHeldFor(d, held[d])
            for other in devices:
                held.setdefault(other, rt.id)
            continue

        # A sibling hold never closes a device: it cannot block the sibling's retry.
        if job_id in holds.waits:
            tick.explanations[job_id] = WaitingForSibling(holds.waits[job_id])
            continue

        waiting = (
            _isolation_wait(tick.state, rt, isolating, holds.candidates) if isolation else None
        )
        if waiting is not None:
            tick.explanations[job_id] = waiting
            if blocking:
                for d in devices:
                    held.setdefault(d, rt.id)
            continue

        estimates = {d: tick.snapshot.estimate(rt, d) for d in devices}
        trusted = frozenset(
            d
            for d in devices
            if trust_mode and estimates[d] is not None and tick.snapshot.is_trusted(rt, d)
        )
        # An untrusted warming job holds its device against every start, trusted ones too:
        # its peak is unknown, so it gets everything currently free (docs/algorithm.md, I17).
        probation = [d for d in devices if d in warming] if admission.probation else []
        # What the candidate is admitted with and charged afterwards: the charge function
        # for a trusted estimate (I22), E otherwise.
        amounts: dict[DeviceId, Resources | None] = {}
        for d in devices:
            amounts[d] = estimates[d]
            if d in trusted:
                amounts[d] = _charge_on(tick, estimates[d], d, loads[d].foreign, observed(rt, d))
        no_fit = [
            d
            for d in devices
            if not rt.job.force
            and not admission.fits(
                rt,
                d,
                estimate=amounts[d],
                load=loads[d],
                state=tick.state,
                now=tick.now,
                config=tick.config,
            )
        ]

        if not probation and not no_fit:
            start = Start(
                rt.id,
                rt.attempt,
                devices,
                rt.has_run,
                {d: loads[d].free for d in devices},
                tick.now,
                estimates,
                trusted,
                {d: observed(rt, d) for d in sorted(trusted)},
                {d: loads[d].foreign for d in sorted(trusted)},
            )
            tick.emit(start)
            if isolation:  # I21/I19 are judged on the state within the tick: a start changes them
                holds = sibling_holds(replace(tick.snapshot, state=tick.state))
                isolating = _isolation_holders(tick.state, holds.candidates)
            for d in devices:
                e = amounts[d] or Resources()
                if d in trusted:
                    loads[d] = replace(loads[d], warming_usage=loads[d].warming_usage + e)
                    continue
                warming[d] = rt.id
                extra = loads[d].warming_usage + e
                loads[d] = replace(loads[d], warming_usage=extra, warming_job=rt.id)
            continue

        failing = sorted(set(probation) | set(no_fit))
        exclusive = _exclusive_device(
            tick,
            rt,
            estimates=estimates,
            trusted=trusted,
            foreign={d: loads[d].foreign for d in devices},
            observations={d: observed(rt, d) for d in devices},
        )
        tick.explanations[job_id] = _blocked_explanation(
            rt,
            exclusive=exclusive,
            failing=failing,
            probation=probation,
            estimates=amounts,
            loads=loads,
            warming=warming,
            admission=admission,
        )
        for d in no_fit:
            amount = amounts[d]
            if amount is not None and _blocked_by_foreign(
                loads[d],
                _without_foreign(
                    tick,
                    estimates[d],
                    d,
                    observations=observed(rt, d),
                    trusted=trusted,
                    amount=amount,
                ),
            ):
                tick.foreign_blocked.setdefault(d, []).append(rt.id)
        if blocking:
            for d in devices if rt.job.is_gang else failing:
                held.setdefault(d, rt.id)


def _is_capped(
    tick: _Tick, estimate: Resources, d: DeviceId, foreign: Resources, observations: int
) -> bool:
    """``E * m + q > C - F`` in some dimension: the trusted charge on ``d`` is capped."""
    ds = tick.state.devices[d]
    margin = _trusted_margin(observations, tick.config)
    quantum = _quantum(ds.device)
    return any(
        value * margin + quantum[dim] > ds.capacity[dim] - foreign[dim]
        for dim, value in estimate.items()
    )


def _exclusive_device(
    tick: _Tick,
    rt: JobRuntime,
    *,
    estimates: Mapping[DeviceId, Resources | None],
    trusted: frozenset[DeviceId],
    foreign: Mapping[DeviceId, Resources],
    observations: Mapping[DeviceId, int],
) -> DeviceId | None:
    """A device where ``rt``'s trusted charge is capped and other managed jobs are active."""
    for d in rt.job.devices:
        estimate = estimates[d]
        if (
            d in trusted
            and estimate is not None
            and _is_capped(tick, estimate, d, foreign[d], observations[d])
            and any(o.id != rt.id and o.state in ACTIVE_STATES for o in tick.state.jobs_on(d))
        ):
            return d
    return None


def _charge_on(
    tick: _Tick,
    estimate: Resources | None,
    d: DeviceId,
    foreign: Resources,
    observations: int,
) -> Resources | None:
    """`_charge` of a trusted estimate on device ``d`` with foreign usage ``foreign``."""
    if estimate is None:
        return None
    ds = tick.state.devices[d]
    return _charge(
        estimate,
        observations=observations,
        capacity=ds.capacity,
        foreign=foreign,
        quantum=_quantum(ds.device),
        config=tick.config,
    )


def _without_foreign(
    tick: _Tick,
    estimate: Resources | None,
    d: DeviceId,
    *,
    observations: int,
    trusted: frozenset[DeviceId],
    amount: Resources,
) -> Resources:
    """The amount the candidate would be charged on a device without foreign usage (the
    counterfactual of ``BlockedByForeignUsage``): the same charge function at ``F = 0``."""
    if d not in trusted:
        return amount
    return _charge_on(tick, estimate, d, Resources(), observations) or amount


def _blocked_explanation(
    rt: JobRuntime,
    *,
    exclusive: DeviceId | None,
    failing: list[DeviceId],
    probation: list[DeviceId],
    estimates: Mapping[DeviceId, Resources | None],
    loads: Mapping[DeviceId, DeviceLoad],
    warming: Mapping[DeviceId, JobId],
    admission: Admission,
) -> Explanation:
    if exclusive is not None:  # right after WaitingForIsolation, before the gang case
        return WaitingForExclusiveDevice(exclusive)
    if rt.job.is_gang and len(failing) < len(rt.job.placement):
        return GangPartiallyBlocked(tuple(failing))
    if probation:
        return WaitingForWarmup(probation[0], warming[probation[0]])
    d = failing[0]
    if not isinstance(admission, ProbationAdmission):
        return RejectedByAdmission(d, admission.name)
    estimate = estimates[d]  # the amount: the charge for a trusted estimate
    if estimate is None:
        return UnknownEstimateBlocked(d)
    load = loads[d]
    dim = (load.committed + estimate).exceeds(load.capacity)[0]
    if _blocked_by_foreign(load, estimate):
        return BlockedByForeignUsage(d, dim, estimate[dim], load.free[dim], load.foreign)
    return InsufficientResources(d, dim, estimate[dim], load.free[dim])


def _blocked_by_foreign(load: DeviceLoad, estimate: Resources) -> bool:
    """Not admitted, but it would be if the device had no foreign usage."""
    return not load.foreign.is_zero and load.admits(estimate, ignore_foreign=True)


def _edge_warnings(tick: _Tick) -> None:
    """Raise warnings whose condition became true, clear those whose condition ended."""
    current: dict[str, WarningKind] = {}

    def add(w: WarningKind) -> None:
        current[key_id(*warning_key(w))] = w

    loads = device_loads(tick.state, tick.now, tick.config)
    for rt in tick.jobs(JobState.PENDING):
        for d in rt.job.devices:
            estimate = tick.snapshot.estimate(rt, d)
            if estimate is not None and not estimate.fits_in(loads[d].capacity):
                add(CapacityExceeded(rt.job.group, d, estimate, loads[d].capacity, rt.id))
    for d, load in loads.items():
        if (load.reserved + load.foreign).exceeds(load.capacity):
            add(Overcommitted(d, load.reserved, load.available))
    for d, blocked in sorted(tick.foreign_blocked.items()):
        add(ForeignUsageHigh(d, loads[d].foreign, tuple(blocked)))
    for rt in tick.jobs(*ACTIVE_STATES):
        for d, hint in sorted(rt.job.placement.items()):
            peak = rt.peak.get(d)
            if hint is not None and peak is not None and peak.exceeds(hint):
                add(HintExceeded(rt.id, rt.attempt, d, hint, peak))
    floors = _usage_floors(tick.state)
    for rt in tick.jobs(JobState.WARMING):
        warm_start = rt.warm_start
        if warm_start is not None and tick.now - warm_start >= tick.config.max_warmup_s:
            for d in below_usage_floor(rt, floors):
                add(NoUsageObserved(rt.id, rt.attempt, d))
    missing = tick.config.missing_samples_warn
    if missing > 0:
        for rt in tick.jobs(JobState.WARMING, JobState.STABLE):
            for d in rt.job.devices:
                ds = tick.state.devices.get(d)
                seen = rt.obs_sample.get(d)
                if ds is not None and seen is not None and ds.samples - seen >= missing:
                    add(JobNotObserved(rt.id, rt.attempt, d))
    until = storm_hold(tick.state, tick.now)
    if until is not None:
        add(ExitStorm(len(tick.state.unexpected_exits), until))

    owned = (
        CapacityExceeded,
        Overcommitted,
        ForeignUsageHigh,
        HintExceeded,
        NoUsageObserved,
        JobNotObserved,
        ExitStorm,
    )
    active = {k: w for k, w in tick.state.active_warnings.items() if isinstance(w, owned)}
    if not tick.admission_evaluated:
        # Paused: the foreign-usage condition was not evaluated, so it keeps its state.
        active = {k: w for k, w in active.items() if not isinstance(w, ForeignUsageHigh)}
    for k in sorted(current.keys() - active.keys()):
        tick.emit(Warn(current[k]))
    for k in sorted(active.keys() - current.keys()):
        tick.emit(WarnCleared(*warning_key(active[k])))


def _explain_waiting(tick: _Tick, policy: OrderingPolicy) -> None:
    state = tick.state
    for rt in tick.jobs(JobState.PENDING, JobState.PREEMPTED):
        if state.paused:
            tick.explanations[rt.id] = EnginePaused(state.pause_reason)
        elif rt.state is JobState.PREEMPTED:
            tick.explanations[rt.id] = AwaitingResume()
        elif (until := storm_hold(state, tick.now)) is not None:
            tick.explanations[rt.id] = ExitStormHold(until)
        elif rt.id not in tick.explanations:
            reason = policy.explain_blocked(state, rt.id)
            if reason is not None:
                tick.explanations[rt.id] = reason
