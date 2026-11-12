"""Benchmark scenarios (docs/simulator.md): ``make(name, seed) -> Case``.

A seed changes the scenario itself (which templates the jobs use, per-job size
jitter, durations, submit times, noise and hint errors), not only the
executor's noise. Templates (a model's base memory profile) are fixed per
scenario, like a team's set of models. Fingerprints name a job's template (and
config), never its id, so history learned from one seed applies to another.
GPUs share the device kind ``"gpu"`` for the same reason.

Units: GPU memory ``vram`` and host ``ram`` in GiB, ``cpu`` in cores, time in
seconds. Jobs carry no hints except in (d).

The family scenarios (``f_family*``, pre-registered in the design document before
they were written) give jobs features in ``Job.metadata`` (``family``,
``batch_size``, ``seq_len``) as config metadata; no other scenario does.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from rampgate import Device, FifoPolicy, Job, OrderingPolicy, Resources, StagePolicy
from rampgate.sim import EpochEval, RampPlateau, Scenario, SimJob

__all__ = ["FAMILY_NAMES", "NAMES", "SIM_KWARGS", "Case", "family_templates", "make"]

# Simulator settings shared by every scenario and strategy. A (re)start costs
# ``start_delay_s`` of process start-up (container, CUDA init, imports) before
# the job reports JobStarted; an OOM'd job pays it again on every retry.
SIM_KWARGS: dict[str, Any] = {
    "dt": 1.0,
    "start_delay_s": 15.0,
    "stop_delay_s": 1.0,
    "ckpt_save_s": 10.0,
}


@dataclass(frozen=True, slots=True)
class Case:
    name: str
    seed: int
    scenario: Scenario
    policy: OrderingPolicy
    max_time: float
    params: dict[str, Any]


def _gpus(n: int, vram: float = 80.0, quantum: float = 0.0) -> tuple[Device, ...]:
    """``quantum``: the allocation granularity ``q_d`` of ``vram`` (GiB), 0 = continuous."""
    return tuple(
        Device(
            f"gpu:{i}",
            Resources(vram=vram),
            {"kind": "gpu"},
            alloc_granularity=Resources(vram=quantum),
        )
        for i in range(n)
    )


def _ramp(rng: random.Random, plateau: Resources, duration: float) -> RampPlateau:
    return RampPlateau(
        load_s=rng.uniform(10, 30),
        ramp_s=rng.uniform(20, 60),
        plateau=plateau,
        duration_s=duration,
        noise=rng.uniform(0.0, 0.02),
        checkpoint_every_s=120.0,
    )


def _templates(scenario: str) -> random.Random:
    """The fixed generator for a scenario's templates (independent of the seed)."""
    return random.Random(f"templates:{scenario}")


def _jitter(rng: random.Random, base: float, rel: float = 0.05) -> float:
    return base * rng.uniform(1 - rel, 1 + rel)


def _small(seed: int) -> Case:
    """(a) Many small jobs: 40 jobs of 2-7 GiB on two 80 GiB GPUs, submitted in a burst."""
    rng = random.Random(seed)
    devices = _gpus(2)
    fixed = _templates("a")
    templates = {f"s{i}": fixed.uniform(2, 7) for i in range(5)}
    jobs = []
    for i in range(40):
        name = rng.choice(sorted(templates))
        vram = _jitter(rng, templates[name])
        job = Job(f"a{i:02d}", {devices[i % 2].id: None}, fingerprint=(f"tmpl:{name}",))
        workload = _ramp(rng, Resources(vram=vram), rng.uniform(300, 900))
        jobs.append(SimJob(job, workload, submit_at=round(rng.uniform(0, 60))))
    return Case("a_small", seed, Scenario(devices, tuple(jobs), seed=seed), _fifo(), 30_000, {})


def _mixed_jobs(rng: random.Random, devices: tuple[Device, ...], prefix: str) -> list[SimJob]:
    fixed = _templates("b")
    templates = {f"s{i}": fixed.uniform(3, 8) for i in range(3)}
    templates |= {f"l{i}": fixed.uniform(30, 55) for i in range(2)}
    jobs = []
    for i in range(22):
        name = rng.choice(sorted(templates)) if i >= 2 else f"l{i}"
        large = name.startswith("l")
        vram = _jitter(rng, templates[name])
        duration = rng.uniform(900, 1800) if large else rng.uniform(300, 900)
        job = Job(f"{prefix}{i:02d}", {devices[i % 2].id: None}, fingerprint=(f"tmpl:{name}",))
        jobs.append(
            SimJob(
                job,
                _ramp(rng, Resources(vram=vram), duration),
                submit_at=round(rng.uniform(0, 600)),
            )
        )
    return jobs


def _mixed(seed: int) -> Case:
    """(b) Mixed: 22 jobs, small (3-8 GiB) and large (30-55 GiB), arriving over 10 minutes."""
    rng = random.Random(seed)
    devices = _gpus(2)
    jobs = _mixed_jobs(rng, devices, "b")
    return Case("b_mixed", seed, Scenario(devices, tuple(jobs), seed=seed), _fifo(), 40_000, {})


def _late_spike(seed: int) -> Case:
    """(c) Late spikes: training jobs whose end-of-epoch evaluation adds 30-60 % memory."""
    rng = random.Random(seed)
    devices = _gpus(2)
    fixed = _templates("c")
    templates = {f"e{i}": (fixed.uniform(8, 20), fixed.uniform(0.3, 0.6)) for i in range(4)}
    jobs = []
    for i in range(20):
        name = rng.choice(sorted(templates))
        base, spike = templates[name]
        base = _jitter(rng, base)
        epoch_s = rng.uniform(120, 240)
        workload = EpochEval(
            base=Resources(vram=base),
            eval_spike=Resources(vram=base * spike),
            epoch_s=epoch_s,
            eval_s=rng.uniform(15, 30),
            load_s=rng.uniform(10, 30),
            duration_s=epoch_s * rng.randint(3, 6),
            noise=rng.uniform(0.0, 0.02),
            checkpoint_every_s=epoch_s,
        )
        job = Job(f"c{i:02d}", {devices[i % 2].id: None}, fingerprint=(f"tmpl:{name}",))
        jobs.append(SimJob(job, workload, submit_at=round(rng.uniform(0, 120))))
    return Case(
        "c_late_spike", seed, Scenario(devices, tuple(jobs), seed=seed), _fifo(), 40_000, {}
    )


def _hints(seed: int, *, under: bool) -> Case:
    """(d) Declared hints: the mixed workload of (b), hints off by a random factor."""
    rng = random.Random(seed)
    devices = _gpus(2)
    lo, hi = (0.4, 0.7) if under else (1.5, 2.5)
    jobs = []
    for sj in _mixed_jobs(rng, devices, "d"):
        assert isinstance(sj.workload, RampPlateau)
        (device,) = sj.job.placement
        # Nobody declares more than the device has: hints are capped at capacity.
        capacity = devices[0].capacity
        hint = sj.workload.plateau.scale(rng.uniform(lo, hi)).min(capacity)
        job = Job(sj.job.id, {device: hint}, fingerprint=sj.job.fingerprint)
        jobs.append(SimJob(job, sj.workload, sj.submit_at))
    name = "d_under_declared" if under else "d_over_declared"
    return Case(
        name,
        seed,
        Scenario(devices, tuple(jobs), seed=seed),
        _fifo(),
        40_000,
        {"hint_factor": [lo, hi]},
    )


def _trainq(seed: int) -> Case:
    """(e) TrainQ-like: stage barriers, a sweep of templates x configs, on_finish tests.

    Stages: ``prep`` (CPU-only data preparation), then ``sweep-1`` and
    ``sweep-2``, each running every template with two of its four configs
    (``sweep-2`` reuses what ``sweep-1`` taught the history). Every training job
    has an on_finish test job (``after=``, no group) on the GPU it trained on.
    Devices: two 80 GiB GPUs and a CPU host (256 GiB, 32 cores).
    """
    rng = random.Random(seed)
    gpus = _gpus(2)
    cpu = Device("cpu:0", Resources(ram=256, cpu=32), {"kind": "cpu"})
    devices = (*gpus, cpu)
    jobs: list[SimJob] = []
    for i in range(4):
        ram, cores = rng.uniform(16, 48), rng.randint(4, 8)
        prep = Job(f"prep{i}", {cpu.id: None}, group="prep", fingerprint=("tmpl:prep",))
        workload = _ramp(rng, Resources(ram=ram, cpu=cores), rng.uniform(120, 300))
        jobs.append(SimJob(prep, workload))
    fixed = _templates("e")
    templates = {f"t{i}": (fixed.uniform(6, 30), fixed.uniform(0.2, 0.5)) for i in range(3)}
    n = 0
    for stage, configs in (("sweep-1", (0, 1)), ("sweep-2", (2, 3))):
        for name in sorted(templates):
            base, spike = templates[name]
            for c in configs:
                scale = 1 + 0.15 * c  # bigger configs use more memory
                vram = _jitter(rng, base * scale, 0.03)
                epoch_s = rng.uniform(90, 180)
                device = gpus[n % 2].id
                n += 1
                train = Job(
                    f"{name}-c{c}",
                    {device: None},
                    group=stage,
                    position=c,
                    fingerprint=(f"tmpl:{name}:c{c}", f"tmpl:{name}"),
                )
                workload = EpochEval(
                    base=Resources(vram=vram),
                    eval_spike=Resources(vram=vram * spike),
                    epoch_s=epoch_s,
                    eval_s=rng.uniform(10, 25),
                    load_s=rng.uniform(10, 30),
                    duration_s=epoch_s * rng.randint(3, 5),
                    noise=rng.uniform(0.0, 0.02),
                    checkpoint_every_s=epoch_s,
                )
                jobs.append(SimJob(train, workload))
                test = Job(f"{name}-c{c}-test", {device: None}, fingerprint=("tmpl:test",))
                test_load = _ramp(rng, Resources(vram=rng.uniform(2, 5)), rng.uniform(60, 120))
                jobs.append(SimJob(test, test_load, after=train.id))
    policy = StagePolicy(("prep", "sweep-1", "sweep-2"))
    return Case("e_trainq", seed, Scenario(devices, tuple(jobs), seed=seed), policy, 40_000, {})


# -- family scenarios -----------------------------------------------------------------------------

BATCHES = (4, 8, 16, 32)
SEQS = (512, 1024, 2048, 4096)
_TOKENS_MAX = BATCHES[-1] * SEQS[-1]
_SEQ2_MAX = BATCHES[-1] * SEQS[-1] ** 2
# The corner peak P_max range. Rescale rule (pre-registered): at most once, to (60, 70).
P_MAX_RANGE = (50.0, 65.0)
_FAMILY_JOBS = 26
_BLOCK_GIB = 2.0


@dataclass(frozen=True, slots=True)
class FamilyTemplate:
    """A model family: fixed memory ``m`` (GiB) and the peak ``p_max`` at (32, 4096)."""

    m: float
    p_max: float

    @property
    def activations(self) -> float:
        return self.p_max - self.m

    def linear_base(self, batch: int, seq: int) -> float:
        """f_family's peak before jitter: ``M + A * b*s / T`` (also the size class)."""
        return self.m + self.activations * batch * seq / _TOKENS_MAX

    def base(self, batch: int, seq: int, rho: float) -> float:
        """The peak before jitter, with a share ``rho`` of the activations in seq**2."""
        linear = (1 - rho) * self.activations * batch * seq / _TOKENS_MAX
        quadratic = rho * self.activations * batch * seq * seq / _SEQ2_MAX
        return self.m + linear + quadratic


def family_templates(p_max_range: tuple[float, float] = P_MAX_RANGE) -> tuple[FamilyTemplate, ...]:
    """The three families, fixed for all family scenarios (``M`` then ``P_max`` per family)."""
    fixed = _templates("f")
    out = []
    for _ in range(3):
        m = fixed.uniform(8, 20)
        out.append(FamilyTemplate(m, fixed.uniform(*p_max_range)))
    return tuple(out)


def _family(seed: int, *, rho: float | None, ascending: bool) -> Case:
    """Jobs of three model families at several (batch, seq) configs.

    ``rho``: None = f_family (peak linear in tokens b*s); otherwise the misspecified
    peak with a share ``rho`` of the activations in b*s**2, rounded up to 2 GiB blocks
    after jitter. ``ascending``: the seed's submit times are given out in ascending order
    of tokens. Families, configs, jitter, shapes and durations are the same in every
    variant of a seed; durations come from their own stream.
    """
    rng = random.Random(seed)
    durations = random.Random(f"durations:{seed}")
    # The misspec variants round demand up to _BLOCK_GIB blocks: q_d is the generator's own
    # parameter. The other scenarios have continuous peaks and keep q_d = 0.
    devices = _gpus(2, quantum=0.0 if rho is None else _BLOCK_GIB)
    families = family_templates()
    drawn = []
    for i in range(_FAMILY_JOBS):
        f = rng.randrange(len(families))
        batch, seq = rng.choice(BATCHES), rng.choice(SEQS)
        jitter = rng.uniform(0.95, 1.05)
        load_s, ramp_s, noise = rng.uniform(10, 30), rng.uniform(20, 60), rng.uniform(0.0, 0.02)
        submit = round(rng.uniform(0, 1200))
        large = families[f].linear_base(batch, seq) >= 30
        duration = durations.uniform(900, 1800) if large else durations.uniform(300, 900)
        drawn.append((i, f, batch, seq, jitter, load_s, ramp_s, noise, submit, duration))
    submits = [d[8] for d in drawn]
    if ascending:
        order = sorted(range(len(drawn)), key=lambda i: (drawn[i][2] * drawn[i][3], i))
        times = sorted(submits)
        submits = [0] * len(drawn)
        for t, i in zip(times, order, strict=True):
            submits[i] = t
    jobs = []
    for (i, f, batch, seq, jitter, load_s, ramp_s, noise, _, duration), submit in zip(
        drawn, submits, strict=True
    ):
        family = families[f]
        if rho is None:
            vram = family.linear_base(batch, seq) * jitter
        else:
            vram = math.ceil(family.base(batch, seq, rho) * jitter / _BLOCK_GIB) * _BLOCK_GIB
        job = Job(
            f"f{i:02d}",
            {devices[i % 2].id: None},
            fingerprint=(f"fam:{f}:b{batch}:s{seq}",),
            metadata={"family": f"f{f}", "batch_size": str(batch), "seq_len": str(seq)},
        )
        workload = RampPlateau(
            load_s=load_s,
            ramp_s=ramp_s,
            plateau=Resources(vram=vram),
            duration_s=duration,
            noise=noise,
            checkpoint_every_s=120.0,
        )
        jobs.append(SimJob(job, workload, submit_at=submit))
    name = "f_family" + ("" if rho is None else f"_misspec{round(rho * 100)}")
    name += "_asc" if ascending else ""
    params: dict[str, Any] = {"rho": rho, "ascending": ascending, "p_max_range": P_MAX_RANGE}
    return Case(name, seed, Scenario(devices, tuple(jobs), seed=seed), _fifo(), 40_000, params)


def max_family_peak(p_max_range: tuple[float, float] = P_MAX_RANGE) -> dict[str, float]:
    """The largest possible single-job peak per variant kind (the standing constraint:
    at most 0.95 x capacity): +5 % jitter, and 2 GiB rounding in the misspec variants."""
    top = max(p_max_range) * 1.05
    return {"f_family": top, "misspec": math.ceil(top / _BLOCK_GIB) * _BLOCK_GIB}


def _fifo() -> OrderingPolicy:
    return FifoPolicy(strict=False)


_MAKERS: dict[str, Callable[[int], Case]] = {
    "a_small": _small,
    "b_mixed": _mixed,
    "c_late_spike": _late_spike,
    "d_under_declared": lambda seed: _hints(seed, under=True),
    "d_over_declared": lambda seed: _hints(seed, under=False),
    "e_trainq": _trainq,
}
_FAMILY_MAKERS: dict[str, Callable[[int], Case]] = {
    f"f_family{tag}{'_asc' if asc else ''}": (
        lambda seed, rho=rho, asc=asc: _family(seed, rho=rho, ascending=asc)
    )
    for tag, rho in (("", None), ("_misspec50", 0.5), ("_misspec75", 0.75))
    for asc in (False, True)
}
_MAKERS |= _FAMILY_MAKERS
NAMES = tuple(_MAKERS)
FAMILY_NAMES = tuple(_FAMILY_MAKERS)


def make(name: str, seed: int, *, checkpoint_s: float | None = None) -> Case:
    """Scenario ``name`` for ``seed``. ``checkpoint_s`` overrides every workload's
    checkpoint interval (the sensitivity table); by default ramp jobs checkpoint
    every 120 s and epoch-based jobs once per epoch."""
    case = _MAKERS[name](seed)
    if checkpoint_s is None:
        return case
    jobs = tuple(
        replace(sj, workload=replace(sj.workload, checkpoint_every_s=checkpoint_s))  # type: ignore[type-var]
        for sj in case.scenario.jobs
    )
    params = {**case.params, "checkpoint_s": checkpoint_s}
    return replace(case, scenario=replace(case.scenario, jobs=jobs), params=params)
