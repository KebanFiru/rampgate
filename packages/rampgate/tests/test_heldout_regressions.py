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
import sys
from pathlib import Path

import pytest

from rampgate.sim import STRATEGIES, run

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
