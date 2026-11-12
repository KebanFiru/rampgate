"""The family scenarios of ``benchmarks/scenarios.py``:
the six variants of a seed are paired, and no job can exceed 0.95 x capacity."""

from __future__ import annotations

import math
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from rampgate.sim import RampPlateau

BENCH = Path(__file__).resolve().parents[3] / "benchmarks"
RANDOM = ("f_family", "f_family_misspec50", "f_family_misspec75")
ASCENDING = tuple(f"{n}_asc" for n in RANDOM)


@pytest.fixture(scope="module")
def scenarios() -> Iterator[Any]:
    sys.path.insert(0, str(BENCH))
    try:
        import scenarios as bench_scenarios  # type: ignore[import-not-found]  # noqa: PLC0415

        yield bench_scenarios
    finally:
        sys.path.remove(str(BENCH))


def _jobs(scenarios: Any, name: str, seed: int) -> list[Any]:
    return list(scenarios.make(name, seed).scenario.jobs)


def _plateau(sj: Any) -> float:
    assert isinstance(sj.workload, RampPlateau)
    return float(sj.workload.plateau["vram"])


def test_six_family_scenarios(scenarios: Any) -> None:
    assert set(scenarios.FAMILY_NAMES) == set(RANDOM + ASCENDING)
    assert set(scenarios.FAMILY_NAMES) <= set(scenarios.NAMES)


@pytest.mark.parametrize("seed", [0, 7, 3001])
def test_variants_share_jobs_configs_and_durations(scenarios: Any, seed: int) -> None:
    variants = {n: _jobs(scenarios, n, seed) for n in RANDOM + ASCENDING}
    ref = variants["f_family"]
    for name, jobs in variants.items():
        assert [sj.job.id for sj in jobs] == [sj.job.id for sj in ref], name
        assert [sj.job.fingerprint for sj in jobs] == [sj.job.fingerprint for sj in ref], name
        assert [sj.job.metadata for sj in jobs] == [sj.job.metadata for sj in ref], name
        assert [sj.job.placement for sj in jobs] == [sj.job.placement for sj in ref], name
        for sj, r in zip(jobs, ref, strict=True):
            w, rw = sj.workload, r.workload
            assert (w.duration_s, w.load_s, w.ramp_s, w.noise) == (
                rw.duration_s,
                rw.load_s,
                rw.ramp_s,
                rw.noise,
            ), name
    for name in RANDOM:
        assert [sj.submit_at for sj in variants[name]] == [sj.submit_at for sj in ref]
    asc = [sj.submit_at for sj in variants["f_family_asc"]]
    for name in ASCENDING:
        assert [sj.submit_at for sj in variants[name]] == asc
    # Same submit times, given out in ascending order of tokens (ties by job index).
    assert sorted(asc) == sorted(sj.submit_at for sj in ref)
    tokens = [int(sj.job.metadata["batch_size"]) * int(sj.job.metadata["seq_len"]) for sj in ref]
    order = sorted(range(len(ref)), key=lambda i: (tokens[i], i))
    assert [asc[i] for i in order] == sorted(asc)


def test_peaks_follow_the_preregistered_forms(scenarios: Any) -> None:
    families = scenarios.family_templates()
    linear = _jobs(scenarios, "f_family", 3)
    for rho, name in ((0.5, "f_family_misspec50"), (0.75, "f_family_misspec75")):
        for sj, ref in zip(_jobs(scenarios, name, 3), linear, strict=True):
            f = families[int(sj.job.metadata["family"][1:])]
            b, s = int(sj.job.metadata["batch_size"]), int(sj.job.metadata["seq_len"])
            jitter = _plateau(ref) / f.linear_base(b, s)
            assert 0.95 <= jitter <= 1.05
            assert _plateau(sj) == math.ceil(f.base(b, s, rho) * jitter / 2) * 2
            assert _plateau(sj) % 2 == 0
    # rho = 0 is the linear form; at (32, 4096) every form gives P_max.
    f = families[0]
    assert f.base(8, 1024, 0.0) == pytest.approx(f.linear_base(8, 1024))
    for rho in (0.0, 0.5, 0.75):
        assert f.base(32, 4096, rho) == pytest.approx(f.p_max)


def test_largest_possible_peak_is_at_most_95_percent_of_capacity(scenarios: Any) -> None:
    capacity = 80.0
    for p_range in (scenarios.P_MAX_RANGE, (60.0, 70.0)):
        assert max(scenarios.max_family_peak(p_range).values()) <= 0.95 * capacity
    for name in scenarios.FAMILY_NAMES:
        for seed in range(20):
            assert all(_plateau(sj) <= 0.95 * capacity for sj in _jobs(scenarios, name, seed))


def test_size_class_comes_from_the_linear_base(scenarios: Any) -> None:
    families = scenarios.family_templates()
    for sj in _jobs(scenarios, "f_family_misspec75", 11):
        f = families[int(sj.job.metadata["family"][1:])]
        b, s = int(sj.job.metadata["batch_size"]), int(sj.job.metadata["seq_len"])
        large = f.linear_base(b, s) >= 30
        lo, hi = (900, 1800) if large else (300, 900)
        assert lo <= sj.workload.duration_s <= hi


def test_only_the_misspec_variants_have_an_allocation_granularity(scenarios: Any) -> None:
    for name in (*RANDOM, *ASCENDING):
        quanta = {d.alloc_granularity["vram"] for d in scenarios.make(name, 0).scenario.devices}
        assert quanta == ({2.0} if "misspec" in name else {0}), name
    for name in scenarios.NAMES:
        if not name.startswith("f_family"):
            assert all(
                d.alloc_granularity.is_zero for d in scenarios.make(name, 0).scenario.devices
            )
