"""`Report`: what a simulated run achieved (docs/simulator.md), and `run` for one strategy."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from rampgate.actions import Overcommitted, Requeue, RequeueReason, Start, Stop, Warn
from rampgate.estimators import Estimator, HistoryEstimator, InMemoryHistoryStore, NullEstimator
from rampgate.events import JobExited, JobSubmitted
from rampgate.model import DeviceId, ExitKind, JobId, JobState, State
from rampgate.policies.base import OrderingPolicy
from rampgate.sim.baselines import Strategy
from rampgate.sim.executor import TimelineEntry
from rampgate.sim.scenario import Scenario, Trace, simulate

__all__ = ["Report", "quantile", "report", "run", "summarize"]


@dataclass(frozen=True, slots=True)
class Report:
    """Metrics of one run.

    - ``makespan``: time from the first tick until every job is finished, or
      None when the run was cut at ``max_time`` (censored).
    - ``completed`` / ``total``: SUCCEEDED jobs / all jobs of the scenario
      (including jobs never submitted because the job they waited for failed).
    - ``oom_count``, ``lost_work_step_s``, ``max_overcommit``: the executor's
      ground truth (`WorldStats`), the overcommit as the max over devices.
    - ``first_contact_ooms``: OOMs reported to the engine while their device
      hosted a STARTING/WARMING first-attempt job that had no observation-based
      estimate there: the estimator had no record at any fingerprint level when
      it was admitted (the L4 gates and their clarification). Split into
      ``first_contact_unknown`` (admitted with no estimate at all) and
      ``first_contact_hint`` (admitted on its declared hint alone); when both
      kinds ramp on the device, the OOM counts as ``unknown``.
    - ``ooms_per_job``: number of OOM kills -> number of jobs with that many
      (jobs that never OOMed are under 0); ``max_job_ooms`` is its largest key.
    - ``repeat_device_ooms``: (job, device) pairs with 2 or more OOM kills on
      that device, from the executor's ground truth.
    - ``utilization``: per device and dimension, mean job usage / capacity over
      the run (up to ``max_time`` when censored).
    - ``wait_p50`` / ``wait_p95``: queue wait, from a job's submission to its
      first ``Start``. A job never started counts as infinitely long; a
      quantile that reaches it is ``math.inf``.
    - ``vacated``: Rule V vacates (``Requeue(VACATED)`` actions).
    - ``isolation_wait_s``: summed over isolation retries, the time from the OOM requeue to
      the next ``Start`` (to the end of the run if it never started).
    - ``min_headroom``: the smallest true headroom ``(C - true total) / C`` of the run, over
      ticks, devices and dimensions, before OOM resolution (negative when a tick overflows);
      ``min_headroom_vram``: the same for ``vram`` in the scenario's unit (GiB in the
      benchmark), None without a ``vram`` device. ``near_miss_ticks``: ticks (summed over
      devices) with a headroom below 1 % of ``C`` in some dimension. Report only, never a
      gate; present for every strategy, baselines included.
    - ``vacate_stops``: ``Stop(vacate=True)`` actions (Rule V), which also counts a vacated
      job that finished during its grace period; ``vacated`` counts ``Requeue(VACATED)``.
    - ``overcommitted_warnings``: ``Warn(Overcommitted)`` actions (a v0.2 roadmap note).
    """

    makespan: float | None
    completed: int
    total: int
    oom_count: int
    first_contact_ooms: int
    first_contact_unknown: int
    first_contact_hint: int
    ooms_per_job: Mapping[int, int]
    repeat_device_ooms: int
    lost_work_step_s: float
    utilization: Mapping[DeviceId, Mapping[str, float]]
    wait_p50: float
    wait_p95: float
    max_overcommit: float
    timeline: tuple[TimelineEntry, ...]
    vacated: int = 0
    isolation_wait_s: float = 0.0
    overcommitted_warnings: int = 0
    min_headroom: float = 1.0
    min_headroom_vram: float | None = None
    near_miss_ticks: int = 0
    vacate_stops: int = 0

    @property
    def censored(self) -> bool:
        return self.makespan is None

    def metrics(self) -> dict[str, Any]:
        """The scalar metrics, JSON-ready (``inf`` / censored become None)."""

        def finite(x: float | None) -> float | None:
            return None if x is None or math.isinf(x) else x

        return {
            "makespan": self.makespan,
            "completed": self.completed,
            "total": self.total,
            "oom_count": self.oom_count,
            "first_contact_ooms": self.first_contact_ooms,
            "first_contact_unknown": self.first_contact_unknown,
            "first_contact_hint": self.first_contact_hint,
            "max_job_ooms": self.max_job_ooms,
            "ooms_per_job": {str(k): v for k, v in sorted(self.ooms_per_job.items())},
            "repeat_device_ooms": self.repeat_device_ooms,
            "lost_work_step_s": self.lost_work_step_s,
            "utilization": self.mean_utilization,
            "wait_p50": finite(self.wait_p50),
            "wait_p95": finite(self.wait_p95),
            "max_overcommit": self.max_overcommit,
            "vacated": self.vacated,
            "isolation_wait_s": self.isolation_wait_s,
            "overcommitted_warnings": self.overcommitted_warnings,
            "min_headroom": self.min_headroom,
            "min_headroom_vram": self.min_headroom_vram,
            "near_miss_ticks": self.near_miss_ticks,
            "vacate_stops": self.vacate_stops,
        }

    @property
    def max_job_ooms(self) -> int:
        return max(self.ooms_per_job, default=0)

    @property
    def mean_utilization(self) -> float:
        """Mean over every device and dimension of `utilization`."""
        values = [v for dims in self.utilization.values() for v in dims.values()]
        return sum(values) / len(values) if values else 0.0


def quantile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile (like ``numpy.quantile``'s default).

    ``inf`` values sort last; a quantile that interpolates with one is ``inf``.
    """
    if not values:
        raise ValueError("quantile of no values")
    xs = sorted(values)
    pos = q * (len(xs) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    if math.isinf(xs[hi]) or math.isinf(xs[lo]):
        return math.inf
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def summarize(values: Sequence[float]) -> tuple[float, float, float]:
    """``(q1, median, q3)``."""
    return quantile(values, 0.25), quantile(values, 0.5), quantile(values, 0.75)


FirstContact = Literal["unknown", "hint"]


def _first_contact(
    before: State,
    oom: JobExited,
    answered: Mapping[tuple[JobId, int], frozenset[DeviceId]],
) -> FirstContact | None:
    """the L4 gates (clarified): a first-attempt job without an observation-based estimate
    is ramping on one of the OOM'd devices. ``answered[(job, attempt)]``: devices where
    the estimator had a record (at any fingerprint level) when that attempt started."""
    victim = before.jobs.get(oom.job_id)
    if victim is None:
        return None
    found: set[FirstContact] = set()
    for d in victim.job.devices:
        for rt in before.jobs_on(d):
            if (
                rt.attempt == 1
                and rt.state in (JobState.STARTING, JobState.WARMING)
                and d in rt.admitted_estimate
                and d not in answered.get((rt.id, rt.attempt), frozenset())
            ):
                found.add("unknown" if rt.admitted_estimate[d] is None else "hint")
    if "unknown" in found:
        return "unknown"
    return "hint" if found else None


def report(trace: Trace, scenario: Scenario, *, isolation: bool = False) -> Report:
    """Metrics of a trace. ``isolation``: the run used the isolation retry, so its waits
    are counted (``isolation_wait_s``)."""
    world = trace.world
    assert world is not None, "trace without world stats"
    start = trace.ticks[0].now
    end = trace.ticks[-1].now
    makespan = end - start if trace.finished else None
    horizon = end - start

    submitted: dict[JobId, float] = {}
    started: dict[JobId, float] = {}
    first_contact: Counter[FirstContact] = Counter()
    answered: dict[tuple[JobId, int], frozenset[DeviceId]] = {}
    vacated = overcommitted = vacate_stops = 0
    isolating: dict[JobId, float] = {}
    isolation_wait = 0.0
    before = State.initial(scenario.devices)
    for tick in trace.ticks:
        for action in tick.decision.actions:
            if isinstance(action, Requeue) and action.reason is RequeueReason.VACATED:
                vacated += 1
            elif isinstance(action, Requeue) and action.reason is RequeueReason.OOM:
                after = tick.after.jobs.get(action.job_id)
                if isolation and after is not None and after.isolate_seq is not None:
                    isolating.setdefault(action.job_id, tick.now)
            elif isinstance(action, Start) and action.job_id in isolating:
                isolation_wait += tick.now - isolating.pop(action.job_id)
            elif isinstance(action, Stop) and action.vacate:
                vacate_stops += 1
            elif isinstance(action, Warn) and isinstance(action.warning, Overcommitted):
                overcommitted += 1
        for event in tick.events:
            if isinstance(event, JobExited) and event.kind is ExitKind.OOM:
                kind = _first_contact(before, event, answered)
                if kind is not None:
                    first_contact[kind] += 1
        before = tick.after
        for event in tick.events:
            if isinstance(event, JobSubmitted):
                submitted.setdefault(event.job.id, tick.now)
        for action in tick.decision.actions:
            if isinstance(action, Start):
                started.setdefault(action.job_id, tick.now)
                estimates = tick.snapshot.estimates.get(action.job_id, {})
                answered[(action.job_id, action.attempt)] = frozenset(
                    d for d, e in estimates.items() if e is not None
                )
    kills = Counter((e.job_id, e.device) for e in world.timeline if e.kind == ExitKind.OOM.value)
    per_job = Counter(job for job, _ in kills.elements())
    ooms_per_job = Counter(per_job[sj.job.id] for sj in scenario.jobs)
    final = trace.final.jobs
    waits = [
        started[j] - t if j in started else math.inf
        for j, t in submitted.items()
        if j in started or final[j].state is not JobState.CANCELLED
    ]

    capacity = {d.id: d.capacity for d in scenario.devices}
    utilization = {
        d: {
            dim: (world.usage_s[d][dim] / (horizon * cap) if horizon > 0 else 0.0)
            for dim, cap in capacity[d].items()
            if cap > 0
        }
        for d in sorted(capacity)
    }
    return Report(
        makespan=makespan,
        completed=sum(1 for rt in final.values() if rt.state is JobState.SUCCEEDED),
        total=len(scenario.jobs),
        oom_count=world.oom_count,
        first_contact_ooms=first_contact.total(),
        first_contact_unknown=first_contact["unknown"],
        first_contact_hint=first_contact["hint"],
        ooms_per_job=dict(ooms_per_job),
        repeat_device_ooms=sum(1 for n in kills.values() if n >= 2),
        lost_work_step_s=world.lost_work_step_s,
        utilization=utilization,
        wait_p50=quantile(waits, 0.5) if waits else 0.0,
        wait_p95=quantile(waits, 0.95) if waits else 0.0,
        max_overcommit=max(world.max_overcommit.values(), default=0.0),
        timeline=world.timeline,
        vacated=vacated,
        isolation_wait_s=isolation_wait + sum(end - t for t in isolating.values()),
        overcommitted_warnings=overcommitted,
        min_headroom=min([*world.min_headroom.values(), 1.0]),
        min_headroom_vram=min(
            (v for v in world.min_headroom_vram.values() if v is not None), default=None
        ),
        near_miss_ticks=sum(world.near_miss_ticks.values()),
        vacate_stops=vacate_stops,
    )


def run(
    scenario: Scenario,
    strategy: Strategy,
    *,
    policy: OrderingPolicy,
    history_store: InMemoryHistoryStore | None = None,
    **sim_kwargs: Any,
) -> Report:
    """Simulate ``scenario`` under ``strategy`` and report.

    A ``"history"`` strategy uses ``history_store`` (a fresh empty store when
    None, i.e. a cold run); pass a filled store for a warm run. The store is
    written to.
    """
    estimator: Estimator
    if strategy.estimator == "history":
        estimator = HistoryEstimator(
            history_store if history_store is not None else InMemoryHistoryStore()
        )
    else:
        estimator = NullEstimator()
    trace = simulate(
        scenario,
        policy,
        config=strategy.config,
        estimator=estimator,
        admission=strategy.admission,
        **sim_kwargs,
    )
    return report(trace, scenario, isolation=getattr(strategy.admission, "isolation", False))
