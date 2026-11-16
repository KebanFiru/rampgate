"""Run the benchmark (docs/simulator.md) and write ``results.json`` and ``results.md``.

    uv run python benchmarks/run.py                      # full run, development seeds 0-49
    uv run python benchmarks/run.py --check --no-plots   # also enforce the L4 gates
    uv run python benchmarks/run.py --no-plots           # without plots (matplotlib, `bench` group)

Groups of runs:

- ``main``: `MAIN` rows (cold) on every scenario, primary simulator settings;
- ``ablations``: `ABLATIONS`;
- ``warm``: `WARM` rows, each filled first by an independent run at ``seed + 10_000``;
- ``sensitivity``: `MAIN` rows over ``start_delay_s`` x ``checkpoint_s``;
- ``margins``: `MARGIN_SWEEP`, ``trusted_margin`` x {cold, warm} (reported, not gated).

A held-out run (``--tag``) and a gated one (``--check``) also write ``manifest.json`` next to
the results: the exact arguments, commit, tag, Python, ``uv.lock`` hash, seed ranges, UTC
timestamps and the SHA-256 of every file the run wrote. ``--tag`` refuses to run on a dirty
tree or when the tag does not point at HEAD.

The output depends only on the code and the arguments (no timestamps), so a
rerun reproduces ``results.json`` byte for byte.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from scenarios import FAMILY_NAMES, NAMES, SIM_KWARGS, make

import rampgate
from rampgate import Config, InMemoryHistoryStore, Resources
from rampgate.sim import (
    ABLATIONS,
    MAIN,
    MARGIN_SWEEP,
    STRATEGIES,
    TRUSTED_MARGINS,
    WARM,
    Strategy,
    run,
    summarize,
)

WARM_SEED_OFFSET = 10_000
START_DELAYS = (15.0, 60.0, 120.0)
CHECKPOINTS = (60.0, 120.0, 300.0)
METRICS = (
    "makespan",
    "completed",
    "oom_count",
    "first_contact_ooms",
    "first_contact_unknown",
    "first_contact_hint",
    "max_job_ooms",
    "repeat_device_ooms",
    "lost_work_step_s",
    "utilization",
    "wait_p50",
    "wait_p95",
    "vacated",
    "isolation_wait_s",
    "overcommitted_warnings",
    "min_headroom",
    "min_headroom_vram",
    "near_miss_ticks",
    "vacate_stops",
)
GROUPS: dict[str, tuple[Strategy, ...]] = {
    "main": MAIN,
    "ablations": ABLATIONS,
    "warm": WARM,
    "sensitivity": MAIN,
    "margins": MARGIN_SWEEP,
}

# The family scenarios run only these groups (pre-registered with them).
FAMILY_GROUPS = ("main", "warm")


@dataclasses.dataclass(frozen=True)
class Task:
    group: str
    scenario: str
    strategy: str
    seed: int
    start_delay_s: float
    checkpoint_s: float | None


def execute(task: Task) -> dict[str, Any]:
    strategy = STRATEGIES[task.strategy]
    case = make(task.scenario, task.seed, checkpoint_s=task.checkpoint_s)
    sim = {**SIM_KWARGS, "start_delay_s": task.start_delay_s, "max_time": case.max_time}
    store: InMemoryHistoryStore | None = None
    if strategy.warm:
        warmup = make(task.scenario, task.seed + WARM_SEED_OFFSET, checkpoint_s=task.checkpoint_s)
        filled = InMemoryHistoryStore()
        run(warmup.scenario, strategy, policy=warmup.policy, history_store=filled, **sim)
        store = InMemoryHistoryStore.from_json(json.loads(json.dumps(filled.to_json())))
    rep = run(case.scenario, strategy, policy=case.policy, history_store=store, **sim)
    return {**dataclasses.asdict(task), "total": rep.total, **rep.metrics()}


def tasks(args: argparse.Namespace) -> list[Task]:
    out: list[Task] = []
    primary = SIM_KWARGS["start_delay_s"]
    for group in args.groups:
        rows = [s for s in GROUPS[group] if not args.strategies or s.name in args.strategies]
        settings: Iterable[tuple[float, float | None]] = [(primary, None)]
        if group == "sensitivity":
            settings = [(d, c) for d in START_DELAYS for c in CHECKPOINTS]
        for scenario in args.scenarios:
            if scenario in FAMILY_NAMES and group not in FAMILY_GROUPS:
                continue
            for delay, ckpt in settings:
                for strategy in rows:
                    for seed in seeds(args):
                        out.append(Task(group, scenario, strategy.name, seed, delay, ckpt))
    return out


# -- statistics -------------------------------------------------------------------------------


def values(runs: Sequence[dict[str, Any]], metric: str) -> list[float]:
    """Metric values with censoring as +inf (makespan, waits)."""
    return [math.inf if r[metric] is None else float(r[metric]) for r in runs]


def fmt(x: float, digits: int = 0) -> str:
    if math.isinf(x):
        return "> max_time"
    return f"{x:,.{digits}f}"


def cell(runs: Sequence[dict[str, Any]], metric: str, digits: int = 0) -> str:
    q1, med, q3 = summarize(values(runs, metric))
    return f"{fmt(med, digits)} [{fmt(q1, digits)}-{fmt(q3, digits)}]"


def by(runs: Iterable[dict[str, Any]], *keys: str) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    out: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for r in runs:
        out[tuple(r[k] for k in keys)].append(r)
    return out


def median(runs: Sequence[dict[str, Any]], metric: str) -> float:
    return summarize(values(runs, metric))[1]


# -- acceptance (the L4 gates) ---------------------------------------------------------------------


def rampgate_row(strategy: str) -> bool:
    """Full rampgate (Rules P, A, O, H; cold or warm), not an ablation or a baseline."""
    return strategy.startswith("Probation")


def check(runs: list[dict[str, Any]], min_seeds: int) -> tuple[list[str], list[str]]:
    """Returns (failures, notes). Failures break the build; notes report the target."""
    failures: list[str] = []
    notes: list[str] = []
    main = by((r for r in runs if r["group"] == "main"), "scenario", "strategy")
    seeds = {len(v) for v in main.values()}
    if seeds and min(seeds) < min_seeds:
        failures.append(f"only {min(seeds)} seeds per row, need >= {min_seeds}")
    # Every OOM of a rampgate row that is not first-contact is a bug, and no job OOMs
    # twice on the same device (Rule O reaches a sufficient estimate in one step).
    for r in runs:
        if r["group"] not in ("main", "warm") or not rampgate_row(r["strategy"]):
            continue
        where = f"{r['scenario']} {r['strategy']} seed {r['seed']}"
        other = r["oom_count"] - r["first_contact_ooms"]
        if other:
            failures.append(f"{where}: {other} OOM(s) not first-contact")
        if r["repeat_device_ooms"]:
            failures.append(f"{where}: {r['repeat_device_ooms']} job(s) OOMed twice on a device")
    for scenario in ("a_small", "b_mixed", "c_late_spike"):
        rows = main.get((scenario, "Probation"), [])
        greedy = {r["seed"]: r["oom_count"] for r in main.get((scenario, "GreedyFree"), [])}
        declared = {
            r["seed"]: r["oom_count"] for r in main.get((scenario, "DeclaredReservation"), [])
        }
        for r in rows:
            fc = r["first_contact_ooms"]
            for name, baseline in (("GreedyFree", greedy), ("DeclaredReservation", declared)):
                if fc and not fc < baseline.get(r["seed"], 0):
                    failures.append(
                        f"{scenario} seed {r['seed']}: {fc} first-contact OOM(s), "
                        f"not below {name}'s {baseline.get(r['seed'])}"
                    )
    d = "d_under_declared"
    prob, serial = main.get((d, "Probation"), []), main.get((d, "Serial"), [])
    if prob and serial and not median(prob, "makespan") < median(serial, "makespan"):
        failures.append(f"{d}: Probation's median makespan is not below Serial's")
    for name in ("GreedyFree", "DeclaredReservation"):
        base = main.get((d, name), [])
        if prob and base and not median(prob, "oom_count") < median(base, "oom_count"):
            failures.append(f"{d}: Probation's median OOMs are not below {name}'s")
    # Target, not a gate: warm Probation makespan <= 1.2 x GreedyFree (medians).
    warm = by((r for r in runs if r["group"] == "warm"), "scenario", "strategy")
    for scenario in sorted({s for s, _ in warm}):
        w = warm.get((scenario, "Probation (warm)"), [])
        g = main.get((scenario, "GreedyFree"), [])
        if w and g:
            ratio = median(w, "makespan") / median(g, "makespan")
            verdict = "met" if ratio <= 1.2 else "missed"
            notes.append(
                f"{scenario}: warm Probation / GreedyFree makespan = {ratio:.2f} ({verdict})"
            )
    return failures, notes


# -- output ----------------------------------------------------------------------------------


def config_data(config: Config) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for f in dataclasses.fields(config):
        value = getattr(config, f.name)
        out[f.name] = value.to_json() if isinstance(value, Resources) else value
    return out


def seeds(args: argparse.Namespace) -> range:
    return range(args.seed_start, args.seed_start + args.seeds)


def git_commit() -> str | None:
    """HEAD (``-dirty`` if tracked files changed), or None when git cannot be queried."""
    sha = git_out("rev-parse", "HEAD")
    status = git_out("status", "--porcelain", "--untracked-files=no")
    if not sha or status is None:
        return None
    return sha + ("-dirty" if status else "")


def git_tag() -> str | None:
    """The tag on HEAD, or None (no tag, or git not available)."""
    try:
        return subprocess.run(
            ["git", "describe", "--tags", "--exact-match", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc_now() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_out(*cmd: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *cmd], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_error(commit: str | None) -> str | None:
    """Why a gated or held-out run must not start: git cannot be queried (``--commit`` does
    not waive this), or ``--commit`` names another commit than HEAD."""
    head = git_out("rev-parse", "HEAD")
    if not head or git_out("status", "--porcelain", "--untracked-files=no") is None:
        return "git is not available; a gated or held-out run needs the commit and the tree state"
    if commit and commit != head:
        return f"--commit {commit} is not HEAD ({head}); a gated or held-out run records HEAD"
    return None


def tag_error(tag: str) -> str | None:
    """Why a held-out run on ``tag`` must not start: a dirty tree, or a tag that does not
    point at HEAD (the manifest would not describe the code that ran)."""
    if git_out("status", "--porcelain", "--untracked-files=no"):
        return "the working tree is dirty; a run with --tag needs the tagged code exactly"
    head, tagged = git_out("rev-parse", "HEAD"), git_out("rev-parse", f"{tag}^{{commit}}")
    if head is None or tagged is None:
        return f"cannot resolve HEAD and tag {tag!r} with git"
    if head != tagged:
        return f"tag {tag!r} points at {tagged}, not at HEAD ({head})"
    return None


def manifest_json(
    args: argparse.Namespace,
    argv: Sequence[str],
    started: str,
    finished: str,
    written: Sequence[Path],
) -> dict[str, Any]:
    """The run manifest (a held-out run, or a gated one with --check): everything needed to
    re-execute the run and to check its result files."""
    tag = args.tag or git_tag()
    lock = Path(__file__).resolve().parent.parent / "uv.lock"
    first, n = args.seed_start, args.seeds
    return {
        "argv": [sys.argv[0], *argv],
        "git_commit": git_out("rev-parse", "HEAD"),
        "dirty": bool(git_out("status", "--porcelain", "--untracked-files=no")),
        "tag": tag,
        "tag_commit": git_out("rev-parse", f"{tag}^{{commit}}") if tag else None,
        "python": platform.python_version(),
        "uv_lock_sha256": sha256(lock) if lock.exists() else None,
        "seeds": {
            "run": [first, first + n - 1],
            "warm_store": [first + WARM_SEED_OFFSET, first + n - 1 + WARM_SEED_OFFSET],
        },
        "started_at": started,
        "finished_at": finished,
        "files": {p.name: sha256(p) for p in sorted(written)},
    }


def results_json(args: argparse.Namespace, runs: list[dict[str, Any]]) -> dict[str, Any]:
    used = sorted({r["strategy"] for r in runs})
    return {
        "meta": {
            "rampgate_version": rampgate.__version__,
            "git_commit": git_commit() if args.check or args.tag else args.commit or git_commit(),
            "tag": args.tag or git_tag(),
            "python": platform.python_version(),
            "seeds": list(seeds(args)),
            "warm_seed_offset": WARM_SEED_OFFSET,
            "sim": SIM_KWARGS,
            "max_time": {name: make(name, 0).max_time for name in args.scenarios},
            "sensitivity": {"start_delay_s": START_DELAYS, "checkpoint_s": CHECKPOINTS},
            "groups": args.groups,
        },
        "strategies": {
            name: {
                "admission": STRATEGIES[name].admission.name,
                "probation": STRATEGIES[name].admission.probation,
                "estimator": STRATEGIES[name].estimator,
                "warm": STRATEGIES[name].warm,
                "config": config_data(STRATEGIES[name].config),
            }
            for name in used
        },
        "runs": sorted(
            runs,
            key=lambda r: (
                r["group"],
                r["scenario"],
                r["start_delay_s"],
                r["checkpoint_s"] or 0,
                r["strategy"],
                r["seed"],
            ),
        ),
    }


def table(runs: list[dict[str, Any]], group: str, order: Sequence[str]) -> list[str]:
    lines: list[str] = []
    rows = by((r for r in runs if r["group"] == group), "scenario", "strategy")
    for scenario in sorted({s for s, _ in rows}):
        lines += [
            f"#### {scenario}",
            "",
            "| Strategy | Makespan (s) | Completed | OOMs | First-contact: unknown"
            " | First-contact: under-declared hint | Max OOMs / job | Repeat-device OOMs"
            " | Lost work (step-s) | Utilization | Wait p50 (s) | Wait p95 (s) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for name in order:
            rs = rows.get((scenario, name))
            if not rs:
                continue
            total = rs[0]["total"]
            lines.append(
                f"| {name} | {cell(rs, 'makespan')} | {cell(rs, 'completed')} / {total}"
                f" | {cell(rs, 'oom_count')} | {cell(rs, 'first_contact_unknown')}"
                f" | {cell(rs, 'first_contact_hint')} | {cell(rs, 'max_job_ooms')}"
                f" | {cell(rs, 'repeat_device_ooms')}"
                f" | {cell(rs, 'lost_work_step_s')} | {cell(rs, 'utilization', 2)}"
                f" | {cell(rs, 'wait_p50')} | {cell(rs, 'wait_p95')} |"
            )
        lines.append("")
    return lines


NEAR_MISS_SHARE = 0.01  # report only: a run is a near miss when its min headroom is below this


def near_miss_table(runs: list[dict[str, Any]], groups: Sequence[str]) -> list[str]:
    """Per scenario and strategy (report only, never a gate): the median over the seeds of
    the run's minimum true headroom (share of capacity, and GiB of vram), the number of runs
    whose minimum headroom is below 1 %, the sum of near-miss ticks, and the Rule V vacates."""
    rows = by((r for r in runs if r["group"] in groups), "scenario", "strategy")
    lines = [
        "True headroom `(C - true total) / C`, the run's minimum over ticks, devices and"
        " dimensions, before OOM resolution (negative = overflowing). Near-miss ticks:"
        " ticks with a headroom below 1 % of `C` in some dimension. Report only.",
        "",
        "| Scenario | Strategy | Median min headroom | (GiB vram) | Runs with min < 1 % |"
        " Near-miss ticks (sum) | Rule V vacates (sum) |",
        "|---|---|---|---|---|---|---|",
    ]
    for (scenario, name), rs in sorted(rows.items()):
        if not all("min_headroom" in r for r in rs):
            continue
        gib = [float(r["min_headroom_vram"]) for r in rs if r["min_headroom_vram"] is not None]
        low = sum(1 for r in rs if r["min_headroom"] < NEAR_MISS_SHARE)
        lines.append(
            f"| {scenario} | {name} | {median(rs, 'min_headroom'):.4f}"
            f" | {summarize(gib)[1]:.2f} |"
            f" {low} / {len(rs)} | {sum(int(r['near_miss_ticks']) for r in rs)}"
            f" | {sum(int(r['vacate_stops']) for r in rs)} |"
            if gib
            else f"| {scenario} | {name} | {median(rs, 'min_headroom'):.4f} | - |"
            f" {low} / {len(rs)} | {sum(int(r['near_miss_ticks']) for r in rs)}"
            f" | {sum(int(r['vacate_stops']) for r in rs)} |"
        )
    return [*lines, ""]


def ooms_per_job_table(runs: list[dict[str, Any]], groups: Sequence[str]) -> list[str]:
    """Per scenario and strategy: OOM kills per job -> jobs, summed over the seeds."""
    rows = by((r for r in runs if r["group"] in groups), "scenario", "strategy")
    lines = [
        "Jobs by their number of OOM kills, summed over all seeds (`k: jobs`; jobs that"
        " never OOMed are left out).",
        "",
        "| Scenario | Strategy | OOMs per job |",
        "|---|---|---|",
    ]
    for (scenario, name), rs in sorted(rows.items()):
        total: dict[int, int] = defaultdict(int)
        for r in rs:
            for k, n in r["ooms_per_job"].items():
                total[int(k)] += n
        hist = ", ".join(f"{k}: {total[k]}" for k in sorted(total) if k > 0) or "none"
        lines.append(f"| {scenario} | {name} | {hist} |")
    return [*lines, ""]


def margin_table(runs: list[dict[str, Any]]) -> list[str]:
    rows = by((r for r in runs if r["group"] == "margins"), "scenario", "strategy")
    lines = [
        "Reported only: the default `trusted_margin` (1.05) was fixed before this"
        " sweep ran. Median makespan in seconds (total OOMs over the seeds; median lost work"
        " in step-s).",
        "",
    ]
    for scenario in sorted({s for s, _ in rows}):
        lines += [
            f"#### {scenario}",
            "",
            "| trusted_margin | Cold | Warm |",
            "|---|---|---|",
        ]
        for m in TRUSTED_MARGINS:
            cells = []
            for suffix in ("", " (warm)"):
                rs = rows.get((scenario, f"Probation{suffix} [trusted_margin={m:.2f}]"), [])
                if not rs:
                    cells.append("-")
                    continue
                ooms = sum(int(r["oom_count"]) for r in rs)
                lost = median(rs, "lost_work_step_s")
                cells.append(f"{fmt(median(rs, 'makespan'))} ({ooms}; {fmt(lost)})")
            lines.append(f"| {m:.2f} | " + " | ".join(cells) + " |")
        lines.append("")
    return lines


def sensitivity_table(runs: list[dict[str, Any]]) -> list[str]:
    rows = by(
        (r for r in runs if r["group"] == "sensitivity"),
        "scenario",
        "start_delay_s",
        "checkpoint_s",
        "strategy",
    )
    names = [s.name for s in MAIN]
    lines: list[str] = []
    for scenario in sorted({k[0] for k in rows}):
        lines += [
            f"#### {scenario}",
            "",
            "Median makespan in seconds (median OOMs).",
            "",
            "| start_delay_s | checkpoint_s | " + " | ".join(names) + " |",
            "|---|---|" + "---|" * len(names),
        ]
        for delay in START_DELAYS:
            for ckpt in CHECKPOINTS:
                cells = []
                for name in names:
                    rs = rows.get((scenario, delay, ckpt, name), [])
                    if not rs:
                        cells.append("-")
                        continue
                    cells.append(f"{fmt(median(rs, 'makespan'))} ({fmt(median(rs, 'oom_count'))})")
                lines.append(f"| {delay:.0f} | {ckpt:.0f} | " + " | ".join(cells) + " |")
        lines.append("")
    return lines


def results_md(data: dict[str, Any], failures: list[str], notes: list[str]) -> str:
    runs = data["runs"]
    meta = data["meta"]
    lines = [
        "# rampgate benchmark results",
        "",
        f"rampgate {meta['rampgate_version']}, commit `{meta['git_commit'] or 'not recorded'}`,"
        f" Python {meta['python']}, seeds {meta['seeds'][0]}-{meta['seeds'][-1]}"
        f" (warm runs pre-filled from seed + {meta['warm_seed_offset']}).",
        f"Simulator: {', '.join(f'{k}={v}' for k, v in meta['sim'].items())}.",
        "Cells: median [Q1-Q3] over the seeds; `> max_time` marks censored runs.",
        "Generated by `benchmarks/run.py` from `results.json`; see docs/simulator.md.",
        "",
    ]
    if "main" in meta["groups"]:
        lines += ["## Main", "", *table(runs, "main", [s.name for s in MAIN])]
    if "ablations" in meta["groups"]:
        order = [MAIN[0].name, *(s.name for s in ABLATIONS)]
        merged = runs + [{**r, "group": "ablations"} for r in runs if r["group"] == "main"]
        lines += ["## Ablations", "", *table(merged, "ablations", order)]
    if "warm" in meta["groups"]:
        order = [MAIN[0].name, WARM[0].name, MAIN[1].name, WARM[1].name]
        merged = runs + [{**r, "group": "warm"} for r in runs if r["group"] == "main"]
        lines += ["## Cold vs warm history", "", *table(merged, "warm", order)]
    lines += ["## OOMs per job", "", *ooms_per_job_table(runs, ("main", "warm"))]
    lines += ["## Near misses (report only)", "", *near_miss_table(runs, ("main", "warm"))]
    if "sensitivity" in meta["groups"]:
        lines += ["## Sensitivity", "", *sensitivity_table(runs)]
    if "margins" in meta["groups"]:
        lines += ["## trusted_margin sweep", "", *margin_table(runs)]
    lines += ["## Acceptance (the L4 gates)", ""]
    lines += [f"- FAIL: {f}" for f in failures] or ["- All criteria met."]
    lines += ["", "Target (not a gate):", ""] + [f"- {n}" for n in notes] + [""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=50, help="number of seeds (development: 0-49)")
    parser.add_argument(
        "--seed-start",
        type=int,
        default=0,
        help="first seed: 0 = development seeds, 1000*N = held-out set of freeze N",
    )
    parser.add_argument(
        "--commit",
        help="commit to record in results.json when git is not available (not with --check, --tag)",
    )
    parser.add_argument("--tag", help="git tag to record in results.json (default: HEAD's tag)")
    parser.add_argument("--scenarios", nargs="+", default=list(NAMES), choices=NAMES)
    parser.add_argument("--strategies", nargs="+", default=[], choices=sorted(STRATEGIES))
    parser.add_argument("--groups", nargs="+", default=list(GROUPS), choices=list(GROUPS))
    parser.add_argument("--check", action="store_true", help="enforce the L4 gates")
    parser.add_argument("--min-seeds", type=int, default=10)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("docs/benchmark"))
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args(argv)
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    manifest = args.check or bool(args.tag)
    if manifest and (problem := git_error(args.commit)) is not None:
        parser.error(problem)
    if args.tag and (problem := tag_error(args.tag)) is not None:
        parser.error(problem)
    started = utc_now()
    began = time.time()

    todo = tasks(args)
    print(f"{len(todo)} runs on {args.jobs} processes", file=sys.stderr)
    if args.jobs > 1:
        with ProcessPoolExecutor(args.jobs) as pool:
            runs = list(pool.map(execute, todo, chunksize=4))
    else:
        runs = [execute(t) for t in todo]

    data = results_json(args, runs)
    failures, notes = check(data["runs"], args.min_seeds)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    (args.out / "results.md").write_text(results_md(data, failures, notes))
    if not args.no_plots:
        from plots import plot_all  # noqa: PLC0415 - matplotlib: the `bench` group

        plot_all(data, args.out)
    if manifest:  # a run without a manifest is not reported as a held-out or gated result
        written = [
            p
            for p in args.out.iterdir()
            if p.is_file() and p.name != "manifest.json" and p.stat().st_mtime >= began - 1
        ]
        (args.out / "manifest.json").write_text(
            json.dumps(manifest_json(args, raw_argv, started, utc_now(), written), indent=1) + "\n"
        )
    for note in notes:
        print(note, file=sys.stderr)
    for failure in failures:
        print(f"FAIL: {failure}", file=sys.stderr)
    return 1 if args.check and failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
