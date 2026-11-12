"""docs/invariants.md under hypothesis-generated scenarios run through the simulator.

Checked here: I1-I7, I9, I10, I13, I15, I17-I22 (per tick), I11 (fact-event replay) and
I11b (command idempotence). I12 is checked by the reducer state machine
(the simulator never produces LOST); I14 by ``test_sim``; I8 belongs to L3.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

from hypothesis import example, given, settings
from hypothesis import strategies as st

from rampgate import (
    TERMINAL_STATES,
    CancelRequested,
    Config,
    Device,
    DeviceAdded,
    DeviceRemoved,
    Event,
    Fail,
    FailReason,
    FailurePolicy,
    FifoPolicy,
    HistoryEstimator,
    InMemoryHistoryStore,
    InvalidTransition,
    Job,
    JobExited,
    JobObserved,
    JobStarted,
    JobState,
    JobSubmitted,
    JobUpdated,
    OrderingPolicy,
    Paused,
    PreemptRequested,
    PriorityPolicy,
    Resources,
    ResumeRequested,
    Snapshot,
    StagePolicy,
    Start,
    State,
    Stop,
    Unpaused,
    Warn,
    WarnCleared,
    decide,
    device_loads,
    is_edge_triggered,
    key_id,
    reduce,
    warning_key,
)
from rampgate import DeviceObserved as DeviceObs
from rampgate.decide import PROBATION, Admission, managed_changes, managed_load
from rampgate.explain import (
    BlockedByForeignUsage,
    DeviceHeldFor,
    InsufficientResources,
    WaitingForExclusiveDevice,
    WaitingForIsolation,
    WaitingForSibling,
    WaitingForWarmup,
)
from rampgate.model import ACTIVE_STATES as ACTIVE
from rampgate.model import JobRuntime
from rampgate.reducer import _room_at_oom
from rampgate.sim import (
    Command,
    EpochEval,
    RampPlateau,
    Scenario,
    SimJob,
    Spiky,
    Tick,
    Trace,
    simulate,
)
from rampgate_testkit import examples


def quantum_of(state: State, d: str) -> Resources:
    """``q_d`` of device ``d``."""
    return state.devices[d].device.alloc_granularity


CFG = Config(
    min_warmup_s=5,
    stable_window_s=10,
    stable_min_steps=5,
    max_warmup_s=60,
    start_timeout_s=30,
    preempt_grace_s=5,
)
GROUPS = ["g0", "g1", "g2"]
# Shared fingerprints give later jobs trusted (level 0) or fallback (level 1) estimates.
FINGERPRINTS: list[tuple[str, ...]] = [(), ("f0",), ("f1",), ("f1", "f0")]
SETTINGS = settings(max_examples=examples(0.8))

vram = st.integers(1, 95).map(lambda v: Resources(vram=v))
common = {
    "duration_s": st.integers(10, 150).map(float),
    "checkpoint_every_s": st.integers(5, 60).map(float),
}
workloads = st.one_of(
    st.builds(
        RampPlateau,
        load_s=st.integers(1, 20).map(float),
        ramp_s=st.integers(1, 30).map(float),
        plateau=vram,
        noise=st.sampled_from([0.0, 0.05]),
        **common,
    ),
    st.builds(Spiky, base=vram, spike=vram, every_s=st.integers(10, 60).map(float), **common),
    st.builds(
        EpochEval,
        base=vram,
        eval_spike=vram,
        epoch_s=st.integers(10, 40).map(float),
        eval_s=st.integers(2, 10).map(float),
        load_s=st.integers(0, 10).map(float),
        **common,
    ),
)


@st.composite
def scenarios(draw: st.DrawFn) -> tuple[Scenario, OrderingPolicy]:
    n_dev = draw(st.integers(1, 3))
    quantum = draw(st.sampled_from([0, 0, 1, 5]))  # q_d: half the scenarios have none
    devices = tuple(
        Device(f"gpu:{i}", Resources(vram=100), alloc_granularity=Resources(vram=quantum))
        for i in range(n_dev)
    )
    ids = [d.id for d in devices]
    jobs = []
    for i in range(draw(st.integers(1, 7))):
        placement_ids = draw(st.lists(st.sampled_from(ids), min_size=1, max_size=2, unique=True))
        hint = draw(st.one_of(st.none(), vram))
        job = Job(
            f"j{i}",
            dict.fromkeys(placement_ids, hint),
            group=draw(st.one_of(st.none(), st.sampled_from(GROUPS))),
            position=draw(st.integers(0, 3)),
            priority=draw(st.integers(0, 5)),
            fingerprint=draw(st.sampled_from(FINGERPRINTS)),
            force=draw(st.booleans().map(lambda b: b and draw(st.integers(0, 9)) == 0)),
        )
        jobs.append(SimJob(job, draw(workloads), submit_at=float(draw(st.integers(0, 60)))))
    job_ids = [sj.job.id for sj in jobs]
    makers: list[Callable[[str], Event]] = [PreemptRequested, ResumeRequested, CancelRequested]
    commands = tuple(
        Command(float(draw(st.integers(0, 200))), make(draw(st.sampled_from(job_ids))))
        for make in draw(st.lists(st.sampled_from(makers), max_size=4))
    )
    foreign = {
        d: draw(st.one_of(st.just(Resources()), vram.map(lambda r: r.scale(0.2)))) for d in ids
    }
    policy: OrderingPolicy = draw(
        st.one_of(
            st.builds(
                StagePolicy,
                st.permutations(GROUPS),
                backfill=st.booleans(),
                failure_policy=st.dictionaries(
                    st.sampled_from(GROUPS), st.sampled_from(list(FailurePolicy))
                ),
            ),
            st.builds(FifoPolicy, strict=st.booleans()),
            st.builds(
                PriorityPolicy,
                aging_per_s=st.sampled_from([0.0, 0.05]),
                head_of_line_blocking=st.booleans(),
            ),
        )
    )
    seed = draw(st.integers(0, 3))
    return Scenario(devices, tuple(jobs), commands, foreign, seed), policy


def config_for(scenario: Scenario) -> Config:
    """Both Rule P modes are exercised: odd seeds use ``probation="all"``."""
    return replace(CFG, probation="all" if scenario.seed % 2 else "untrusted_only")


def run(scenario: Scenario, policy: OrderingPolicy, **kw: Any) -> Trace:
    estimator = HistoryEstimator(InMemoryHistoryStore())
    cfg = config_for(scenario)
    return simulate(scenario, policy, config=cfg, estimator=estimator, max_time=400.0, **kw)


# -- per-tick checks ----------------------------------------------------------------------------


def check_i1(state: State, cfg: Config = CFG) -> None:
    """I1: at most one untrusted STARTING/WARMING job per device (every job with "all")."""
    for d in state.devices:
        warming = [
            rt.id
            for rt in state.jobs_on(d)
            if rt.state in (JobState.STARTING, JobState.WARMING) and d not in rt.trusted
        ]
        assert len(warming) <= 1, (d, warming)
        if cfg.probation == "all":
            assert not any(rt.trusted for rt in state.jobs_on(d))


def indep_charge(
    estimate: Resources,
    *,
    observations: int,
    capacity: Resources,
    foreign: Resources,
    quantum: Resources,
    cfg: Config,
) -> Resources:
    """The charge function (I22), computed here from the estimate, the observation count, the
    device and the config, not through ``rampgate.decide``: per dimension
    ``min(E * m + q_d, C_d - F_d)``."""
    m = cfg.trusted_margin if observations >= cfg.min_trusted_observations else cfg.safety_margin
    return Resources(
        {
            dim: min(v * m + quantum[dim], max(0.0, capacity[dim] - foreign[dim]))
            for dim, v in estimate.items()
        }
    )


def indep_warming(state: State, d: str, cfg: Config) -> tuple[Resources, Resources]:
    """``(Σ R, Σ W)`` on ``d``, summed here with `indep_charge` (I22's accounting)."""
    ds = state.devices[d]
    reserved, warming = Resources(), Resources()
    for rt in state.jobs_on(d):
        warming_like = rt.state in (JobState.STARTING, JobState.WARMING) or (
            rt.state is JobState.STOPPING and not rt.reservation
        )
        usage = rt.usage.get(d, Resources())
        estimate = rt.admitted_estimate.get(d)
        if warming_like:
            if estimate is None:
                warming = warming + usage
            elif d in rt.trusted:
                charge = indep_charge(
                    estimate,
                    observations=rt.admitted_observations.get(d, 0),
                    capacity=ds.capacity,
                    foreign=rt.admitted_foreign.get(d, Resources()),
                    quantum=quantum_of(state, d),
                    cfg=cfg,
                )
                warming = warming + usage.max(charge)
            else:
                warming = warming + usage.max(estimate)
        elif rt.state in (JobState.STABLE, JobState.STOPPING):
            reserved = reserved + rt.reservation.get(d, Resources())
    return reserved, warming


def check_i22_accounting(state: State, now: float, cfg: Config) -> None:
    """I22: the warming load decide accounts equals the sum of ``max(charge, usage)``."""
    for d, load in device_loads(state, now, cfg).items():
        reserved, warming = indep_warming(state, d, cfg)
        for dim in set(load.warming_usage) | set(warming):
            assert abs(load.warming_usage[dim] - warming[dim]) <= 1e-6, (d, dim)
        for dim in set(load.reserved) | set(reserved):
            assert abs(load.reserved[dim] - reserved[dim]) <= 1e-6, (d, dim)


def check_i22_start(tick: Tick, work: State, action: Start, cfg: Config) -> None:
    """I22 for a ``Start`` (``work``: the state within the tick, before it)."""
    rt = work.jobs[action.job_id]
    if rt.job.force:
        return
    after = reduce(work, action, cfg)
    for d in action.trusted:
        ds = work.devices[d]
        foreign = ds.foreign_at(tick.now, cfg.foreign_window_s)
        assert action.foreign[d] == foreign, (rt.id, d)
        estimate = action.estimate[d]
        assert estimate is not None
        charge = indep_charge(
            estimate,
            observations=action.observations[d],
            capacity=ds.capacity,
            foreign=foreign,
            quantum=quantum_of(work, d),
            cfg=cfg,
        )
        reserved, warming = indep_warming(work, d, cfg)
        total = foreign + reserved + warming + charge
        for dim, value in total.items():
            assert value <= ds.capacity[dim] * (1 + 1e-9) + 1e-9, ("I22", rt.id, d, dim, total)
        # Right after the Start, W is the same charge (fresh attempt: usage 0).
        _, warming_after = indep_warming(after, d, cfg)
        delta = device_loads(after, tick.now, cfg)[d].warming_usage
        before = device_loads(work, tick.now, cfg)[d].warming_usage
        for dim, value in charge.items():
            assert abs(warming_after[dim] - warming[dim] - value) <= 1e-6, ("I22 W", rt.id, d)
            assert abs(delta[dim] - before[dim] - value) <= 1e-6, ("I22 W", rt.id, d)


def check_starts(  # noqa: PLR0915 - one check per invariant
    tick: Tick, policy: OrderingPolicy, cfg: Config = CFG, *, history: bool = False
) -> None:
    """I2, I3, I9, I10 (resume flag), I15, I17, I19 and I21, replaying the decision on its
    snapshot (the default admission: the isolation retry is on).

    ``history``: the run used a `HistoryEstimator`, so a sibling of a STABLE job
    (shared fingerprint key, same device) must start with an estimate (Rule H + P).
    """
    work = tick.snapshot.state
    order: list[str] | None = None
    started: list[str] = []
    for action in tick.decision.actions:
        if isinstance(action, Start):
            rt = work.jobs[action.job_id]
            if order is None:
                order = list(policy.candidates(work, tick.now))
            assert action.placement == rt.job.devices  # I9
            assert action.resume == rt.has_run  # I10
            measuring = check_i21(tick, work, rt)  # I21
            loads = device_loads(work, tick.now, cfg)
            for d in action.trusted:  # trusted only from the most specific level, no OOM yet
                assert tick.snapshot.is_trusted(rt, d), (rt.id, d)
            for d in action.placement:  # Rule H + P: a sibling never starts blind next to it
                if history and tick.snapshot.estimate(rt, d) is None and rt.job.fingerprint:
                    for o in work.jobs_on(d):
                        shared = set(o.job.fingerprint) & set(rt.job.fingerprint)
                        recorded = (
                            o.stable_at is not None
                            and o.stable_at < tick.now
                            and not o.peak.get(d, Resources()).is_zero
                        )
                        assert not (o.state is JobState.STABLE and shared and recorded), (
                            rt.id,
                            o.id,
                        )
            for d in action.placement:  # I19: isolation retries start alone, holders are respected
                if rt.isolate_seq is not None or measuring:
                    others = [o.id for o in work.jobs_on(d) if o.id != rt.id and o.state in ACTIVE]
                    assert not others, (rt.id, d, others)
                waiting = [
                    o
                    for o in work.jobs_on(d)
                    if o.state is JobState.PENDING and o.isolate_seq is not None
                ]
                if waiting:
                    holder = min(waiting, key=lambda o: o.isolate_seq or 0)
                    assert holder.id == rt.id, (rt.id, d, holder.id)
            for d in action.placement:  # I17: an untrusted warming job holds d against any start
                for o in work.jobs_on(d):
                    holds = o.state in (JobState.STARTING, JobState.WARMING) or (
                        o.state is JobState.STABLE and o.stable_at == tick.now
                    )
                    assert not (holds and d not in o.trusted), (rt.id, o.id, d)
            if not rt.job.force:
                check_i22_start(tick, work, action, cfg)  # I22
            for d in action.placement:  # I2 (unknown estimates are checked with unknown_min_free)
                estimate = tick.snapshot.estimate(rt, d)
                if rt.job.force:
                    continue
                load = loads[d]
                if estimate is None:
                    estimate = cfg.unknown_min_free_for(load.capacity)
                elif d in action.trusted:  # a trusted estimate is checked as its charge (I22)
                    estimate = indep_charge(
                        estimate,
                        observations=action.observations[d],
                        capacity=load.capacity,
                        foreign=load.foreign,
                        quantum=quantum_of(work, d),
                        cfg=cfg,
                    )
                used = load.reserved + load.warming_usage + load.foreign + estimate
                for dim, value in used.items():
                    assert value <= load.capacity[dim] * (1 + 1e-9) + 1e-9, (d, dim, used)
            if isinstance(policy, StagePolicy) and not policy.backfill and rt.job.group:  # I3
                groups = policy.groups(work)
                for g in groups[: groups.index(rt.job.group)]:
                    members = [o for o in work.jobs.values() if o.job.group == g]
                    assert all(o.state in TERMINAL_STATES for o in members), (g, rt.id)
            if policy.head_of_line_blocking:  # I15, except where rt is d's isolation holder
                holds_isolation = {
                    d
                    for d in rt.job.placement
                    if measuring
                    or (
                        (
                            waiting := [
                                o
                                for o in work.jobs_on(d)
                                if o.state is JobState.PENDING and o.isolate_seq is not None
                            ]
                        )
                        and min(waiting, key=lambda o: o.isolate_seq or 0).id == rt.id
                    )
                }
                for earlier in order[: order.index(rt.id)]:
                    if isinstance(tick.decision.explanations.get(earlier), WaitingForSibling):
                        continue  # a sibling hold never closes a device (M1)
                    shared = set(work.jobs[earlier].job.placement) & set(rt.job.placement)
                    shared -= holds_isolation
                    assert not shared or earlier in started, (earlier, rt.id, shared)
            started.append(rt.id)
        work = reduce(work, action, cfg)


def check_i23(
    tick: Tick,
    policy: OrderingPolicy,
    cfg: Config = CFG,
    admission: Admission = PROBATION,
) -> None:
    """I23 (batch = sequential), at every tick: the ``Start``s of ``decide`` on the tick's
    snapshot equal, in order and in every field, those of the sequential run: apply the
    non-``Start`` actions, then repeatedly ``decide`` on the resulting state (same estimator
    facts) and apply only its first ``Start``. Catches state derived once per tick."""
    snap = tick.snapshot
    batch = list(decide(snap, tick.now, cfg, policy, admission).actions)
    batch_starts = [a for a in batch if isinstance(a, Start)]
    state = snap.state
    for action in batch:
        if not isinstance(action, Start):
            state = reduce(state, action, cfg)
    sequential: list[Start] = []
    for _ in range(len(snap.state.jobs) + 1):
        again = decide(replace(snap, state=state), tick.now, cfg, policy, admission)
        first = next((a for a in again.actions if isinstance(a, Start)), None)
        if first is None:
            break
        sequential.append(first)
        state = reduce(state, first, cfg)
    assert sequential == batch_starts, ("I23", tick.now, batch_starts, sequential)


def check_i18(tick: Tick, cfg: Config = CFG) -> None:
    """I18: after decide, no device a MarkStable/UpdateReservation touched is left above
    ``C * (1 - vacate_headroom)`` while a STABLE job other than the last could be vacated;
    every vacate stopped a STABLE job."""
    work = tick.snapshot.state
    for action in tick.decision.actions:
        if isinstance(action, Stop) and action.vacate:
            assert work.jobs[action.job_id].state is JobState.STABLE, action.job_id
            assert not work.jobs[action.job_id].job.force, action.job_id
        work = reduce(work, action, cfg)
    after = tick.after
    forced = frozenset(j for j, rt in after.jobs.items() if rt.job.force)
    for d in managed_changes(tick.decision.actions, forced):
        if d not in after.devices:
            continue
        ds = after.devices[d]
        running = [
            rt
            for rt in after.jobs_on(d)
            if rt.state in (JobState.STARTING, JobState.WARMING, JobState.STABLE)
            and not rt.job.force
        ]
        load = ds.foreign_at(tick.now, cfg.foreign_window_s)
        for rt in running:
            load = load + managed_load(rt, d)
        over = bool(load.exceeds(ds.capacity.scale(1 - cfg.vacate_headroom)))
        stable = any(rt.state is JobState.STABLE for rt in running)
        assert not over or len(running) <= 1 or not stable, (tick.now, d, load)


def check_purity(tick: Tick, policy: OrderingPolicy, cfg: Config = CFG) -> None:
    """I4 (determinism) and I5 (no duplicate Start/Stop right after applying a decision)."""
    assert decide(tick.snapshot, tick.now, cfg, policy) == replace(tick.decision, ignored_events=())
    snapshot = replace(tick.snapshot, state=tick.after)
    again = decide(snapshot, tick.now, cfg, policy)
    assert not [a for a in again.actions if isinstance(a, Start | Stop)]


def check_exits(prev: State, tick: Tick) -> None:
    """I7 and I13, replaying the tick's events one by one."""
    work = prev
    for event in tick.events:
        before = work.jobs.get(getattr(event, "job_id", ""))
        state_before = work
        try:
            work = reduce(work, event, CFG)
        except InvalidTransition:
            continue
        if not isinstance(event, JobExited) or before is None or before.attempt != event.attempt:
            continue
        after = work.jobs[event.job_id]
        if before.vacating:  # I13's exception: Rule V returns the job to PENDING
            assert after.state in (
                JobState.SUCCEEDED,
                JobState.PENDING,
                JobState.CANCELLED,
                JobState.FAILED,
            )
            assert after.state is not JobState.FAILED or event.kind.value == "OOM"
        elif before.stop_intent is not None:  # I13
            assert after.state in (JobState.SUCCEEDED, JobState.PREEMPTED, JobState.CANCELLED)
            assert after.attempt == before.attempt
        elif event.kind.value == "OOM":  # I7
            assert after.oom_count == before.oom_count + 1
            assert after.oom_count <= CFG.max_oom_retries + 1
            whole_device = False
            for d in before.job.devices:
                prev_est = before.prev_estimate(d) or Resources()
                new_est = after.learned[d]
                cap = work.devices[d].capacity
                room, room_known = _room_at_oom(state_before, before, d, event.t, CFG)
                assert prev_est.fits_in(new_est)
                for dim in event.oom_dims or new_est.keys():
                    lower = max(before.peak.get(d, Resources())[dim], prev_est[dim], room[dim])
                    whole = room[dim] >= cap[dim] * (1 - CFG.foreign_tolerance)
                    if cap[dim] > 0 and whole and room_known:
                        whole_device = True
                    assert new_est[dim] > prev_est[dim] or new_est[dim] >= cap[dim] or lower == 0, (
                        d,
                        dim,
                        prev_est,
                        new_est,
                    )
            capacity_fail = Fail(before.id, before.attempt, FailReason.EXCEEDS_DEVICE_CAPACITY)
            assert (capacity_fail in work.outbox) == whole_device


def _held(snap: Snapshot, rt: JobRuntime, flagged_siblings: bool) -> bool:
    """The sibling hold applies to ``rt`` (docs/invariants.md, I21)."""
    devices = rt.job.devices
    if all((rt.id, d) in snap.measured for d in devices):
        return False
    return flagged_siblings or any((rt.id, d) in snap.lower_bound for d in devices)


def check_i21(tick: Tick, work: State, rt: JobRuntime) -> bool:
    """I21 for a ``Start`` of ``rt`` (``work``: the state within the tick). Returns True when
    ``rt`` starts as its template's measurement candidate (then I19 applies to it)."""
    if not rt.job.fingerprint or not rt.job.fingerprint[0]:
        return False
    snap = tick.snapshot
    siblings = [
        o
        for o in work.jobs.values()
        if o.id != rt.id
        and o.state not in TERMINAL_STATES
        and o.job.fingerprint[:1] == rt.job.fingerprint[:1]
    ]
    flagged = [o for o in siblings if o.isolate_seq is not None]
    if not _held(snap, rt, bool(flagged)):
        return False
    if flagged or rt.isolate_seq is not None:  # only the oldest flagged job (the retry) starts
        assert rt.isolate_seq is not None, ("I21: flagged sibling", rt.id, [o.id for o in flagged])
        assert all(rt.isolate_seq < (o.isolate_seq or 0) for o in flagged), ("I21", rt.id)
        return False
    running = [o.id for o in siblings if o.state in ACTIVE]
    assert not running, ("I21: running sibling", rt.id, running)
    earlier = [
        o.id
        for o in siblings
        if o.state is JobState.PENDING and o.submit_seq < rt.submit_seq and _held(snap, o, False)
    ]
    assert not earlier, ("I21: earlier held sibling", rt.id, earlier)
    return True


def check_explained(tick: Tick) -> None:
    """docs/concepts.md: every waiting job gets an explanation (built-in policies)."""
    for rt in tick.after.jobs.values():
        if rt.state in (JobState.PENDING, JobState.PREEMPTED):
            assert rt.id in tick.decision.explanations, rt.id


def check_i20(tick: Tick, cfg: Config = CFG) -> None:
    """I20 (liveness): on a device with no active managed job, a PENDING job that needs it
    is started this tick, or waits for a reason that is not a scheduler hold. A hold
    (``DeviceHeldFor``) is fine when its chain ends in such a reason; a cycle is a
    mutual hold. ``WaitingForWarmup`` / ``WaitingForIsolation`` count only on a device
    that has an active job. ``WaitingForSibling`` is a hold whose chain continues at the
    sibling."""
    state = tick.snapshot.state
    if state.paused:
        return
    expl = tick.decision.explanations
    busy = {d for d in state.devices if any(rt.state in ACTIVE for rt in state.jobs_on(d))}
    started = {d for a in tick.decision.actions if isinstance(a, Start) for d in a.placement}

    def capped_on(rt: JobRuntime, d: str) -> bool:
        """The trusted charge of ``rt`` on ``d`` is capped by ``C_d - F_d`` (I20 extended)."""
        estimate = tick.snapshot.estimate(rt, d)
        if estimate is None or cfg.probation != "untrusted_only":
            return False
        if not tick.snapshot.is_trusted(rt, d):
            return False
        ds = state.devices[d]
        foreign = ds.foreign_at(tick.now, cfg.foreign_window_s)
        m = (
            cfg.trusted_margin
            if tick.snapshot.observations.get((rt.id, d), 0) >= cfg.min_trusted_observations
            else cfg.safety_margin
        )
        return any(
            v * m + quantum_of(state, d)[dim] > ds.capacity[dim] - foreign[dim]
            for dim, v in estimate.items()
        )

    def waits_legitimately(job_id: str, chain: tuple[str, ...]) -> bool:
        rt = state.jobs[job_id]
        if rt.state is not JobState.PENDING or (
            job_id in tick.after.jobs and (tick.after.jobs[job_id].state is not JobState.PENDING)
        ):
            return True  # started (or left PENDING) this tick
        e = expl.get(job_id)
        assert e is not None, ("I20: unexplained", job_id)
        if isinstance(e, DeviceHeldFor):
            if e.job_id in chain or e.job_id == job_id:
                return False
            return waits_legitimately(e.job_id, (*chain, job_id))
        if isinstance(e, WaitingForSibling):
            if e.job_id in chain or e.job_id == job_id:
                return False
            return waits_legitimately(e.job_id, (*chain, job_id))
        if isinstance(e, WaitingForWarmup | WaitingForIsolation | WaitingForExclusiveDevice):
            return e.device_id in busy or e.device_id in started
        return True

    for d in state.devices:
        if d in busy or d in started:
            continue
        for rt in state.jobs.values():
            if rt.state is JobState.PENDING and d in rt.job.devices:
                if capped_on(rt, d) and rt.id in tick.after.jobs:
                    after = tick.after.jobs[rt.id]
                    e = expl.get(rt.id)
                    if after.state is JobState.PENDING and isinstance(
                        e, InsufficientResources | BlockedByForeignUsage | WaitingForExclusiveDevice
                    ):  # I20 extended: a capped job on an idle device never waits for capacity
                        assert e.device_id != d, ("I20: capped job waits for capacity", rt.id, d)
                assert waits_legitimately(rt.id, ()), (
                    "I20: mutual hold",
                    tick.now,
                    d,
                    {j: expl.get(j) for j in state.jobs if state.jobs[j].state is JobState.PENDING},
                )


def check_i16(tick: Tick, raised: dict[str, bool]) -> None:
    """I16: per key, Warn and WarnCleared strictly alternate, starting with Warn."""
    for action in tick.decision.actions:
        if isinstance(action, Warn) and is_edge_triggered(action.warning):
            k = key_id(*warning_key(action.warning))
            assert not raised.get(k, False), ("raised twice", k)
            raised[k] = True
        elif isinstance(action, WarnCleared):
            k = key_id(action.kind, action.key)
            assert raised.get(k, False), ("cleared before raised", k)
            raised[k] = False


def check_groups(state: State) -> None:
    """I10: a PREEMPTED job keeps its group open."""
    for rt in state.jobs.values():
        if rt.state is JobState.PREEMPTED and rt.job.group is not None:
            assert rt.job.group not in state.completed_groups


def _deadlock_case() -> tuple[Scenario, OrderingPolicy]:
    """Found by hypothesis in CI after held-out evaluation 2 (not by results): under a
    head-of-line-blocking policy, a Rule V vacate (j4) queued ahead of an isolation retry
    (j5) closed gpu:0 for j5 while j5's isolation hold kept j4 out: a mutual hold."""

    def job(i: int, workload: Spiky | RampPlateau) -> SimJob:
        return SimJob(Job(f"j{i}", {"gpu:0": None}), workload, 0.0)

    def spiky(base: int, spike: int, every: float, duration: float) -> Spiky:
        return Spiky(
            base=Resources(vram=base),
            spike=Resources(vram=spike),
            every_s=every,
            duration_s=duration,
            checkpoint_every_s=5.0,
        )

    ramp = RampPlateau(
        duration_s=10.0,
        steps_per_s=1.0,
        checkpoint_every_s=5.0,
        load_s=1.0,
        ramp_s=1.0,
        plateau=Resources(vram=1),
    )
    jobs = (
        job(0, spiky(1, 1, 10, 10)),
        job(1, spiky(1, 1, 10, 10)),
        job(2, spiky(1, 1, 10, 10)),
        job(3, spiky(12, 1, 10, 36)),
        job(4, spiky(1, 87, 13, 18)),
        job(5, ramp),
    )
    devices = (Device("gpu:0", Resources(vram=100)), Device("gpu:1", Resources(vram=100)))
    return Scenario(devices, jobs, commands=(), foreign={}, seed=0), FifoPolicy(strict=True)


DEADLOCK_CASE = _deadlock_case()


def _capped_case() -> tuple[Scenario, OrderingPolicy]:
    """Two jobs of one template peaking at 90 of 100: the second is trusted on one observation
    and its charge 90 * 1.15 = 103.5 is capped at the device's 100 (I20 extended, I22)."""

    def job(i: int, submit: float) -> SimJob:
        ramp = RampPlateau(
            duration_s=30.0,
            checkpoint_every_s=10.0,
            load_s=1.0,
            ramp_s=2.0,
            plateau=Resources(vram=90),
        )
        return SimJob(Job(f"j{i}", {"gpu:0": None}, fingerprint=("f0",)), ramp, submit)

    devices = (Device("gpu:0", Resources(vram=100)),)
    scenario = Scenario(devices, (job(0, 0.0), job(1, 0.0), job(2, 0.0)), seed=0)
    return scenario, FifoPolicy(strict=False)


CAPPED_CASE = _capped_case()


def _sibling_hold_case() -> tuple[Scenario, OrderingPolicy]:
    """Found by hypothesis while adding round 2's q_d draw; it predates round 2 (reproduced on
    7939e8b). j3 OOMs on gpu:2 before it is stable, so the template f1 is held; at t = 26 j4
    (the measurement candidate) and j1 were started in the same tick: the hold had been
    computed before j4's start, so j1 did not wait for its now running sibling (I21)."""

    def spiky(base: int, spike: int, duration: float) -> Spiky:
        return Spiky(
            base=Resources(vram=base),
            spike=Resources(vram=spike),
            every_s=10.0,
            duration_s=duration,
            checkpoint_every_s=5.0,
        )

    def job(i: int, devices: list[str], fp: tuple[str, ...], w: Any, at: float) -> SimJob:
        return SimJob(Job(f"j{i}", dict.fromkeys(devices, None), fingerprint=fp), w, at)

    ramp = RampPlateau(
        duration_s=25.0,
        checkpoint_every_s=5.0,
        load_s=1.0,
        ramp_s=1.0,
        plateau=Resources(vram=1),
    )
    f1 = ("f1",)
    jobs = (
        job(0, ["gpu:1", "gpu:2"], f1, ramp, 0.0),
        job(1, ["gpu:0"], f1, spiky(1, 1, 10.0), 26.0),
        job(2, ["gpu:0"], (), spiky(1, 1, 10.0), 0.0),
        job(3, ["gpu:0", "gpu:2"], f1, spiky(5, 95, 11.0), 0.0),
        job(4, ["gpu:2"], f1, spiky(1, 1, 10.0), 25.0),
    )
    devices = tuple(Device(f"gpu:{i}", Resources(vram=100)) for i in range(3))
    return Scenario(devices, jobs, seed=0), FifoPolicy(strict=False)


SIBLING_HOLD_CASE = _sibling_hold_case()


def test_sibling_hold_sees_a_sibling_started_earlier_in_the_same_tick() -> None:
    scenario, policy = SIBLING_HOLD_CASE
    cfg = config_for(scenario)
    trace = run(scenario, policy)
    for tick in trace.ticks:
        check_starts(tick, policy, cfg, history=True)
    assert all(rt.state in TERMINAL_STATES for rt in trace.final.jobs.values())


def _sibling_held_case() -> tuple[Scenario, OrderingPolicy]:
    """Found by hypothesis (ci) in round 2; it predates round 2 (7939e8b). Under strict FIFO,
    j2 waits for its sibling j0 (same template, preempted) with WaitingForSibling; M1 says
    that hold never closes a device, so the later j5 starts on gpu:0. I15's checker did not
    exempt sibling-held candidates (it only exempted isolation holders)."""

    def spiky() -> Spiky:
        return Spiky(
            base=Resources(vram=1),
            spike=Resources(vram=1),
            every_s=10.0,
            duration_s=10.0,
            checkpoint_every_s=5.0,
        )

    def ramp(vram: int, duration: float) -> RampPlateau:
        return RampPlateau(
            load_s=1.0,
            ramp_s=1.0,
            plateau=Resources(vram=vram),
            duration_s=duration,
            checkpoint_every_s=5.0,
        )

    def job(i: int, w: Any, at: float, fp: tuple[str, ...] = ()) -> SimJob:
        return SimJob(Job(f"j{i}", {"gpu:0": None}, fingerprint=fp), w, at)

    jobs = (
        job(0, ramp(71, 10.0), 1.0, ("f0",)),
        job(1, spiky(), 0.0),
        job(2, spiky(), 1.0, ("f0",)),
        job(3, spiky(), 0.0),
        job(4, ramp(30, 17.0), 0.0),
        job(5, spiky(), 1.0),
    )
    commands = (
        Command(37.0, PreemptRequested("j0")),
        Command(0.0, PreemptRequested("j0")),
    )
    devices = (Device("gpu:0", Resources(vram=100)),)
    scenario = Scenario(devices, jobs, commands, foreign={"gpu:0": Resources()}, seed=0)
    return scenario, FifoPolicy(strict=True)


SIBLING_HELD_CASE = _sibling_held_case()


def test_i15_exempts_a_candidate_waiting_for_a_sibling() -> None:
    scenario, policy = SIBLING_HELD_CASE
    cfg = config_for(scenario)
    trace = run(scenario, policy)
    held = [
        t.now
        for t in trace.ticks
        if any(isinstance(e, WaitingForSibling) for e in t.decision.explanations.values())
    ]
    assert held  # the case does exercise the sibling hold
    for tick in trace.ticks:
        check_starts(tick, policy, cfg, history=True)


def _forced_vacate_case() -> tuple[Scenario, OrderingPolicy]:
    """Found by hypothesis (nightly) in round 2; it predates round 2 (reproduced on 7939e8b).
    j2 is STABLE on a 100 GiB device and its reservation grows to ~98 (UpdateReservation);
    Rule V, before admission, sees one job and vacates nothing; the forced j1 then starts in
    the same tick, and I18 (as written then) failed. Forced jobs are now left out of Rule V."""

    def spiky(base: int, spike: int, every: float, duration: float) -> Spiky:
        return Spiky(
            base=Resources(vram=base),
            spike=Resources(vram=spike),
            every_s=every,
            duration_s=duration,
            checkpoint_every_s=5.0,
        )

    def job(i: int, w: Spiky, at: float, *, force: bool = False) -> SimJob:
        return SimJob(Job(f"j{i}", {"gpu:0": None}, force=force), w, at)

    jobs = (
        job(0, spiky(1, 1, 10.0, 10.0), 0.0),
        job(1, spiky(1, 1, 10.0, 10.0), 1.0, force=True),
        job(2, spiky(3, 95, 11.0, 12.0), 0.0),
        job(3, spiky(1, 1, 10.0, 10.0), 0.0),
    )
    devices = (Device("gpu:0", Resources(vram=100)),)
    scenario = Scenario(devices, jobs, foreign={"gpu:0": Resources(vram=0.2)}, seed=0)
    return scenario, FifoPolicy(strict=False)


FORCED_VACATE_CASE = _forced_vacate_case()


def test_forced_job_starting_after_rule_v_does_not_violate_i18() -> None:
    scenario, policy = FORCED_VACATE_CASE
    cfg = config_for(scenario)
    trace = run(scenario, policy)
    for tick in trace.ticks:
        check_i18(tick, cfg)
    assert all(rt.state in TERMINAL_STATES for rt in trace.final.jobs.values())


def test_capped_charge_runs_alone_and_the_invariants_hold() -> None:
    scenario, policy = CAPPED_CASE
    trace = run(scenario, policy)
    cfg = config_for(scenario)
    capped = []
    for tick in trace.ticks:
        check_starts(tick, policy, cfg, history=True)
        check_i20(tick, cfg)
        for a in tick.decision.actions:
            if isinstance(a, Start) and a.trusted:
                capped.append(a.job_id)
                load = device_loads(tick.after, tick.now, cfg)["gpu:0"]
                assert load.warming_usage == Resources(vram=100)  # C - F, nothing else joins
    assert capped == ["j1", "j2"]
    assert all(rt.state is JobState.SUCCEEDED for rt in trace.final.jobs.values())
    assert trace.world is not None
    assert trace.world.oom_count == 0


def test_isolation_hold_takes_precedence_over_head_of_line_hold() -> None:
    """Regression (after held-out evaluation 2): the mutual hold of DEADLOCK_CASE."""
    scenario, policy = DEADLOCK_CASE
    for downtime in ((), ((1.0, 2.0),)):
        trace = simulate(scenario, policy, config=CFG, max_time=4000.0, downtime=list(downtime))
        for tick in trace.ticks:
            check_i20(tick)
        assert all(rt.state in TERMINAL_STATES for rt in trace.final.jobs.values())


@SETTINGS
@given(scenarios())
@example(DEADLOCK_CASE)
@example(CAPPED_CASE)
@example(SIBLING_HOLD_CASE)
@example(SIBLING_HELD_CASE)
@example(FORCED_VACATE_CASE)
def test_invariants_hold_in_simulation(case: tuple[Scenario, OrderingPolicy]) -> None:
    scenario, policy = case
    cfg = config_for(scenario)
    trace = run(scenario, policy)
    prev = State.initial(scenario.devices)
    reservations: dict[tuple[str, int, str], Resources] = {}
    raised: dict[str, bool] = {}
    for tick in trace.ticks:
        check_exits(prev, tick)
        check_starts(tick, policy, cfg, history=True)
        check_purity(tick, policy, cfg)
        check_i18(tick, cfg)
        check_explained(tick)
        check_i16(tick, raised)
        check_i20(tick, cfg)
        check_i23(tick, policy, cfg)
        for state in (tick.snapshot.state, tick.after):
            check_i22_accounting(state, tick.now, cfg)
            check_i1(state, cfg)
            check_groups(state)
            for rt in state.jobs.values():  # I6
                for d, r in rt.reservation.items():
                    key = (rt.id, rt.attempt, d)
                    if key in reservations:
                        assert reservations[key].fits_in(r)
                    reservations[key] = r
        prev = tick.after

    if any(rt.attempt > 1 for rt in trace.final.jobs.values()):  # I14
        reset = run(scenario, policy, reset_counters_on_resume=True)
        assert [t.decision.actions for t in reset.ticks] == [
            t.decision.actions for t in trace.ticks
        ]


# -- I11 / I11b -----------------------------------------------------------------------------------

FACTS = (JobSubmitted, JobStarted, JobExited, JobObserved, DeviceObs)


@settings(max_examples=examples(0.3))
@given(scenarios(), st.data())
def test_i11_replaying_fact_events_changes_nothing(
    case: tuple[Scenario, OrderingPolicy], data: st.DataObject
) -> None:
    scenario, policy = case
    trace = run(scenario, policy)
    facts = [e for t in trace.ticks for e in t.events if isinstance(e, FACTS)]
    n = data.draw(st.integers(0, len(facts)))
    final = trace.final
    replayed = final
    for event in facts[:n]:
        replayed = reduce(replayed, event, CFG)
    assert replace(replayed, ignored_events=()) == replace(final, ignored_events=())
    assert len(replayed.ignored_events) == len(final.ignored_events) + n


def commands_for(state: State) -> st.SearchStrategy[Event]:
    job_ids = sorted(state.jobs) or ["none"]
    dev_ids = sorted(state.devices)
    job = st.sampled_from(job_ids)
    simple = st.one_of(
        st.just(Paused()),
        st.just(Unpaused()),
        job.map(PreemptRequested),
        job.map(ResumeRequested),
        job.map(CancelRequested),
        st.builds(JobUpdated, job, position=st.integers(0, 3), priority=st.integers(0, 3)),
        st.builds(JobUpdated, job, group=st.sampled_from([None, *GROUPS])),
        st.just(DeviceAdded(Device("extra", Resources(vram=10)))),
    )
    return st.one_of(simple, st.sampled_from(dev_ids).map(DeviceRemoved)) if dev_ids else simple


@settings(max_examples=examples(0.3))
@given(scenarios(), st.data())
def test_i11b_commands_are_idempotent(
    case: tuple[Scenario, OrderingPolicy], data: st.DataObject
) -> None:
    scenario, policy = case
    trace = run(scenario, policy)
    for _ in range(5):
        tick = data.draw(st.sampled_from(trace.ticks))
        state = tick.after
        command = data.draw(commands_for(state))
        try:
            once = reduce(state, command, CFG)
        except InvalidTransition:
            continue
        twice = reduce(once, command, CFG)
        assert replace(twice, ignored_events=()) == replace(once, ignored_events=())


def test_scenarios_strategy_produces_work() -> None:
    """Sanity: a plain generated-style scenario actually starts and finishes jobs."""
    scenario = Scenario(
        (Device("gpu:0", Resources(vram=100)),),
        (
            SimJob(
                Job("j0", {"gpu:0": None}),
                RampPlateau(load_s=2, ramp_s=2, plateau=Resources(vram=40), duration_s=20),
            ),
        ),
    )
    trace = run(scenario, FifoPolicy())
    assert trace.final.jobs["j0"].state is JobState.SUCCEEDED
