"""The bench-freeze-1 held-out failures as regression tests (the L4 gates).

Each (scenario, seed) had cold `Probation` OOM outside first contact on tag
``bench-freeze-1`` (docs/benchmark.md, Freeze 1).
(b) 1002 and 1008: a sibling admitted on a lower bound alone (lower-bound
estimates now grow by ``oom_growth``). (c) 1005, 1009, 1013, 1016: trusted jobs
started next to an unknown warming job (I17). These seeds are spent: they are
replayed here, never re-reported as held-out results.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from rampgate import HistoryEstimator, InMemoryHistoryStore, JobState, Start, reduce
from rampgate.sim import STRATEGIES, run, simulate

BENCHMARKS = Path(__file__).resolve().parents[3] / "benchmarks"


@pytest.mark.parametrize(
    ("scenario", "seed"),
    [
        ("b_mixed", 1002),
        ("b_mixed", 1008),
        ("c_late_spike", 1005),
        ("c_late_spike", 1009),
        ("c_late_spike", 1013),
        ("c_late_spike", 1016),
    ],
)
def test_freeze_1_held_out_failure_has_no_oom_outside_first_contact(
    scenario: str, seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(BENCHMARKS))
    scenarios = importlib.import_module("scenarios")  # benchmarks/ is not a package

    case = scenarios.make(scenario, seed)
    rep = run(
        case.scenario,
        STRATEGIES["Probation"],
        policy=case.policy,
        max_time=case.max_time,
        **scenarios.SIM_KWARGS,
    )
    assert rep.oom_count == rep.first_contact_ooms
    assert rep.repeat_device_ooms == 0
    assert not rep.censored
    sys.modules.pop("scenarios", None)


@pytest.mark.parametrize(
    ("scenario", "seed"),
    [
        ("b_mixed", 36),  # D1: an unknown job overloaded the device once STABLE (Rule V)
        ("d_under_declared", 36),  # D1, with hints
        ("b_mixed", 19),  # D2: a mid-ramp OOM's retry was admitted on a weak bound (isolation)
    ],
)
def test_development_seed_failure_before_freeze_2_has_no_oom_outside_first_contact(
    scenario: str, seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    test_freeze_1_held_out_failure_has_no_oom_outside_first_contact(scenario, seed, monkeypatch)


@pytest.mark.parametrize(
    ("scenario", "seed"),
    [
        ("f_family", 10),
        ("f_family", 14),
        ("f_family_asc", 19),
        ("f_family_asc", 30),
        ("f_family_misspec50", 10),
        ("f_family_misspec50_asc", 11),
        ("f_family_misspec75", 10),
        ("f_family_misspec75", 14),
        ("f_family_misspec75_asc", 11),
    ],
)
def test_family_sibling_admitted_on_a_mid_ramp_bound_has_no_oom_outside_first_contact(
    scenario: str, seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Phase-3 development seeds (core-fix track, M1): a sibling of a job that OOMed
    before it was stable was admitted on its lower bound and OOMed too. It now waits
    for the sibling's isolation retry to measure the peak (sibling hold, I21)."""
    monkeypatch.syspath_prepend(str(BENCHMARKS))
    scenarios = importlib.import_module("scenarios")
    case = scenarios.make(scenario, seed)
    rep = run(
        case.scenario,
        STRATEGIES["Probation"],
        policy=case.policy,
        max_time=case.max_time,
        **scenarios.SIM_KWARGS,
    )
    assert rep.oom_count == rep.first_contact_ooms
    assert not rep.censored
    sys.modules.pop("scenarios", None)


@pytest.mark.parametrize(
    ("group", "scenario", "strategy", "seed"),
    [
        ("main", "b_mixed", "Probation", 10),
        ("main", "f_family", "Probation", 19),
        ("main", "f_family_misspec75_asc", "Probation", 12),
        ("warm", "f_family_misspec75_asc", "Probation (warm)", 10),
        # The hold ended at the retry's MarkStable, before its running record reached the
        # estimator; the condition-based hold waits for the complete record.
        ("main", "f_family_misspec50_asc", "Probation", 12),
    ],
)
def test_sibling_hold_case_under_simulator_v2_has_no_oom_outside_first_contact(
    group: str, scenario: str, strategy: str, seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Core-fix track, development seeds: under simulator v2 these runs have a
    non-first-contact OOM without the sibling hold (I21) and none with it."""
    monkeypatch.syspath_prepend(str(BENCHMARKS))
    bench = importlib.import_module("run")  # benchmarks/run.py, as the benchmark runs it
    row = bench.execute(bench.Task(group, scenario, strategy, seed, 15.0, None))
    assert row["oom_count"] == row["first_contact_ooms"]
    assert row["makespan"] is not None
    for name in ("run", "scenarios"):
        sys.modules.pop(name, None)


def _warm_trace(scenario: str, seed: int, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The trace of a `Probation (warm)` benchmark run (as ``benchmarks/run.py`` builds it:
    the store is filled by an independent run of seed + 10 000, 15 s start delay)."""
    monkeypatch.syspath_prepend(str(BENCHMARKS))
    scenarios = importlib.import_module("scenarios")
    strategy = STRATEGIES["Probation (warm)"]
    case = scenarios.make(scenario, seed)
    sim = {**scenarios.SIM_KWARGS, "start_delay_s": 15.0, "max_time": case.max_time}
    warmup = scenarios.make(scenario, seed + 10_000)
    filled = InMemoryHistoryStore()
    run(warmup.scenario, strategy, policy=warmup.policy, history_store=filled, **sim)
    store = InMemoryHistoryStore.from_json(json.loads(json.dumps(filled.to_json())))
    trace = simulate(
        case.scenario,
        case.policy,
        config=strategy.config,
        estimator=HistoryEstimator(store),
        admission=strategy.admission,
        **sim,
    )
    sys.modules.pop("scenarios", None)
    return trace


def _starts_next_to(trace: Any, late: str, early: str, device: str) -> bool:
    """Did ``late`` start on ``device`` while ``early`` was STARTING/WARMING there (judged on
    the state within the tick, so a start in the same tick counts)?"""
    for tick in trace.ticks:
        work = tick.snapshot.state
        for action in tick.decision.actions:
            if isinstance(action, Start) and action.job_id == late:
                other = work.jobs[early]
                if device in other.job.devices and other.state in (
                    JobState.STARTING,
                    JobState.WARMING,
                ):
                    return True
            work = reduce(work, action, STRATEGIES["Probation (warm)"].config)
    return False


@pytest.mark.parametrize(
    ("scenario", "seed", "late", "early", "device"),
    [
        # t = 4454 on the old code: f16 and f08 admitted in one tick, f08 on a raw 37.05 <= 37.39
        # although f16 was charged 37.05 * safety_margin (one observation); true sum 79.80 of 80.
        ("f_family", 34, "f08", "f16", "gpu:0"),
        # t = 4196 on the old code (E = 36.14, two observations).
        ("f_family_misspec75_asc", 49, "f05", "f03", "gpu:1"),
    ],
)
def test_a_trusted_candidate_is_admitted_with_its_charge_not_its_raw_estimate(
    scenario: str,
    seed: int,
    *,
    late: str,
    early: str,
    device: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Core-fix round 2 (A), `Probation (warm)`: the last job admitted onto a device was
    compared by its raw estimate while every earlier one was charged ``E * margin``."""
    trace = _warm_trace(scenario, seed, monkeypatch)
    assert not _starts_next_to(trace, late, early, device)


def test_b_a_trusted_start_with_three_observations_is_charged_the_allocator_quantum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Core-fix round 2 (B), `Probation (warm)`, f_family_misspec50 seed 0: at t = 2363 f04
    (three observations, E = 22.299) fits gpu:0 on ``E * margin`` alone (23.414 <= free 24.780)
    but not once ``Device.alloc_granularity`` is charged (25.414). The (A)-only trajectory
    starts it; with q_d it waits (f10 starts in its place). Up to t = 2362 both trajectories
    take the same actions on the same device state."""
    trace = _warm_trace("f_family_misspec50", 0, monkeypatch)
    tick = next(t for t in trace.ticks if t.now == 2363.0)
    started = [a.job_id for a in tick.decision.actions if isinstance(a, Start)]
    assert "f04" not in started
