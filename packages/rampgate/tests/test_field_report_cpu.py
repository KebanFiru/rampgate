"""Findings 3 and 4 of the CPU field report
(docs/field-reports/2026-12-11-cpu-device-field-report.md):
a two-phase job and the Rule S usage floor."""

from __future__ import annotations

import warnings

import pytest

from rampgate import Config, Device, Engine, FifoPolicy, JobSample, MarkStable, Resources, Start
from rampgate.model import Job

HOST = "host"
CFG = Config(
    min_warmup_s=5,
    stable_window_s=10,
    max_warmup_s=600,
    stable_requires_epoch=False,
    stable_min_steps=0,
)
PHASE_ONE = Resources(ram=0.9, cpu=1.9)  # host-side warm-up
PHASE_TWO = Resources(ram=2.4, cpu=2.0)  # the real work, from t = 100
PHASE_CHANGE_T = 100.0


def _stable_at(floor: Resources) -> tuple[float, Resources]:
    """When the two-phase job is marked STABLE, and the peak it is reserved at."""
    device = Device(HOST, Resources(ram=15.2, cpu=16), stable_min_usage=floor)
    engine = Engine([device], FifoPolicy(), config=CFG)
    engine.submit(Job("j", {HOST: None}), t=0.0)
    assert any(isinstance(a, Start) for a in engine.tick(0.0).actions)
    engine.on_started("j", 1, 0.0)
    for i in range(1, 60):
        t = 5.0 * i
        usage = PHASE_ONE if t < PHASE_CHANGE_T else PHASE_TWO
        engine.observe_sample(HOST, t, usage, {"j": JobSample(1, usage)})
        if any(isinstance(a, MarkStable) for a in engine.tick(t).actions):
            return t, engine.state.jobs["j"].peak[HOST]
    raise AssertionError("never marked STABLE")


def test_a_floor_below_phase_one_marks_the_job_stable_before_the_phase_change() -> None:
    """Finding 3: the floor must be chosen from the most expensive phase."""
    t, peak = _stable_at(Resources(ram=0.25))
    assert t < PHASE_CHANGE_T
    assert peak["ram"] == 0.9  # the phase-one peak: siblings are admitted against it


def test_a_floor_only_phase_two_reaches_learns_the_phase_two_peak() -> None:
    t, peak = _stable_at(Resources(ram=1.3))
    assert t > PHASE_CHANGE_T
    assert peak["ram"] == 2.4


def test_a_two_dimension_floor_is_passed_by_its_easiest_dimension() -> None:
    """Finding 4: ``ram=1.3, cpu=1.5`` is passed in phase one by cpu alone."""
    with pytest.warns(UserWarning, match="any one of its dimensions"):
        t, peak = _stable_at(Resources(ram=1.3, cpu=1.5))
    assert t < PHASE_CHANGE_T
    assert peak["ram"] == 0.9


def test_a_multi_dimension_floor_warns_that_any_dimension_passes_it() -> None:
    with pytest.warns(UserWarning, match="any one of its dimensions"):
        Device(HOST, Resources(ram=15.2, cpu=16), stable_min_usage=Resources(ram=1.3, cpu=1.5))


def test_a_single_dimension_floor_does_not_warn() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Device(HOST, Resources(ram=15.2, cpu=16), stable_min_usage=Resources(ram=1.3))
