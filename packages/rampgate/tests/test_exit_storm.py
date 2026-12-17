"""Exit-storm hold (Config.exit_storm_count): field report 2026-12-13, where a Docker
daemon restart killed all 5 running jobs in one tick and rampgate refilled every slot
in that same tick."""

from __future__ import annotations

import pytest

from rampgate import (
    Config,
    Device,
    Engine,
    ExitKind,
    ExitStorm,
    ExitStormHold,
    FifoPolicy,
    Requeue,
    RequeueReason,
    Resources,
    Start,
    Warn,
    WarnCleared,
)
from rampgate.decide import ProbationAdmission
from rampgate.model import Job, JobState

GPU = "gpu0"


def _engine(config: Config) -> Engine:
    # Without Rule P, so several jobs start in one tick.
    admission = ProbationAdmission(probation=False, vacate=False, isolation=False)
    return Engine(
        [Device(GPU, Resources(vram=1000))], FifoPolicy(), config=config, admission=admission
    )


def _starts(engine: Engine, t: float) -> list[str]:
    decision = engine.tick(t)
    started = [a.job_id for a in decision.actions if isinstance(a, Start)]
    for job_id in started:
        engine.on_started(job_id, engine.state.jobs[job_id].attempt, t)
    return started


def _running(engine: Engine, n: int, queued: int) -> None:
    for i in range(n + queued):
        engine.submit(Job(f"j{i}", {GPU: Resources(vram=100)}), t=0.0)
    for i in range(n, n + queued):  # keep the queue waiting until the storm
        engine.preempt(f"j{i}")
    assert _starts(engine, 0.0) == [f"j{i}" for i in range(n)]
    for i in range(n, n + queued):
        engine.resume(f"j{i}")


def test_off_by_default_refills_every_slot_in_the_same_tick() -> None:
    engine = _engine(Config())
    _running(engine, 3, queued=3)
    for i in range(3):
        engine.on_exited(f"j{i}", 1, ExitKind.FAILURE, t=10.0)
    assert _starts(engine, 10.0) == ["j3", "j4", "j5"]
    assert engine.state.unexpected_exits == ()
    assert engine.state.storm_until is None


def test_a_storm_holds_admission_then_lost_jobs_retry_with_their_budget() -> None:
    config = Config(exit_storm_count=3, exit_storm_window_s=30, exit_storm_hold_s=60)
    engine = _engine(config)
    _running(engine, 3, queued=2)
    engine.on_exited("j0", 1, ExitKind.FAILURE, t=10.0)
    engine.on_exited("j1", 1, ExitKind.LOST, t=12.0)
    engine.on_exited("j2", 1, ExitKind.LOST, t=12.0)

    decision = engine.tick(12.0)
    assert not [a for a in decision.actions if isinstance(a, Start)]
    assert Warn(ExitStorm(3, 72.0)) in decision.actions
    requeues = {a.job_id: a.reason for a in decision.actions if isinstance(a, Requeue)}
    assert requeues == {"j1": RequeueReason.LOST, "j2": RequeueReason.LOST}
    assert decision.explanations["j3"] == ExitStormHold(72.0)
    assert engine.state.jobs["j0"].state is JobState.FAILED

    assert _starts(engine, 71.9) == []
    decision = engine.tick(72.0)
    assert next(a for a in decision.actions if isinstance(a, WarnCleared)).kind == "ExitStorm"
    started = [a.job_id for a in decision.actions if isinstance(a, Start)]
    assert started == ["j1", "j2", "j3", "j4"]  # FIFO: the LOST retries keep their place


def test_spread_out_exits_do_not_trigger_and_stopped_jobs_do_not_count() -> None:
    config = Config(exit_storm_count=3, exit_storm_window_s=30, exit_storm_hold_s=60)
    engine = _engine(config)
    _running(engine, 4, queued=0)
    engine.on_exited("j0", 1, ExitKind.FAILURE, t=10.0)
    engine.on_exited("j1", 1, ExitKind.FAILURE, t=25.0)
    engine.on_exited("j2", 1, ExitKind.FAILURE, t=41.0)  # j0 is outside 41 - 30
    assert engine.state.storm_until is None
    engine.cancel("j3")
    engine.on_exited("j3", 1, ExitKind.FAILURE, t=42.0)  # after a requested stop
    assert engine.state.storm_until is None
    assert engine.state.unexpected_exits == (25.0, 41.0)


def test_successes_and_ooms_are_not_unexpected() -> None:
    config = Config(exit_storm_count=2)
    engine = _engine(config)
    _running(engine, 2, queued=0)
    engine.on_exited("j0", 1, ExitKind.SUCCESS, t=5.0)
    engine.on_exited("j1", 1, ExitKind.OOM, t=5.0)
    assert engine.state.unexpected_exits == ()


def test_a_later_storm_extends_the_hold() -> None:
    config = Config(exit_storm_count=2, exit_storm_window_s=10, exit_storm_hold_s=20)
    engine = _engine(config)
    _running(engine, 4, queued=0)
    engine.on_exited("j0", 1, ExitKind.LOST, t=1.0)
    engine.on_exited("j1", 1, ExitKind.LOST, t=2.0)
    assert engine.state.storm_until == 22.0
    engine.on_exited("j2", 1, ExitKind.LOST, t=9.0)  # j1 and j2: a second storm
    assert engine.state.storm_until == 29.0
    assert len(engine.state.unexpected_exits) == 2  # only exit_storm_count are kept


def test_out_of_order_exits() -> None:
    config = Config(exit_storm_count=2, exit_storm_window_s=10, exit_storm_hold_s=20)
    engine = _engine(config)
    _running(engine, 2, queued=0)
    engine.on_exited("j0", 1, ExitKind.FAILURE, t=50.0)
    engine.on_exited("j1", 1, ExitKind.FAILURE, t=30.0)  # reported late: 20 s apart
    assert engine.state.storm_until is None


@pytest.mark.parametrize("value", [-1, 1.5])
def test_exit_storm_count_must_be_a_non_negative_int(value: float) -> None:
    with pytest.raises((ValueError, TypeError)):
        Config(exit_storm_count=value)  # type: ignore[arg-type]
