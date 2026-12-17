# Changelog — repository

## Unreleased

## 0.2.2 — 2026-12-17

Released: `rampgate` and `rampgate-docker` 0.2.2; `rampgate-psutil` stays at 0.2.1 and `rampgate-nvml` at 0.2.0 (unchanged).

From the [correlated container failure field report](docs/field-reports/2026-12-13-correlated-container-failure.md) (2026-12-13).

### Added
- Exit-storm hold, off by default: `Config.exit_storm_count`, `exit_storm_window_s` (30 s) and `exit_storm_hold_s` (60 s). That many FAILURE/LOST exits within the window, of jobs rampgate did not ask to stop, hold admission until `exit_storm_hold_s` after the last one. New warning `ExitStorm`, explanation `ExitStormHold`. State schema v9 (`State.unexpected_exits`, `State.storm_until`); v8 dumps load with no hold.
- `rampgate_docker.UsageUnavailable`: `LabelledContainerUsage.usage()` raises it when the daemon cannot list the containers.
- docs/integrating.md: jobs that run `docker run` themselves (pass the exit code on, classify it with `classify_exit`, never map a bare 137 to OOM).

### Changed
- `rampgate_docker.classify_exit`: without a requested stop, exit code 125, a runtime error in `State.Error`, and 137/143 without OOM evidence are `LOST` (were `FAILURE`), so the job is retried within `max_lost_retries` and its estimate is unchanged.

### Fixed
- `rampgate_docker.DockerEventWatcher` stopped for good when the event stream ended (a daemon restart): running jobs never got their exit. It now reconnects with backoff (`reconnect_backoff_s`), replays events `since` the last one it saw, and reconciles the attempts it saw start (exit classified from the container, or `LOST` if the container is gone). Replayed events are handed over once.
- Nightly benchmark job: `--seeds 10` passed explicitly, `timeout-minutes: 180`.

## 0.2.1 — 2026-12-12

Released: `rampgate`, `rampgate-psutil` and `rampgate-docker` 0.2.1; `rampgate-nvml` stays at 0.2.0 (unchanged).

### Added
- Field report from a first CPU/RAM run (`docs/field-reports/`, 2026-12-11) with its reproduction script and a resolution table; linked from docs/real-run/assumptions.md ("Field reports") and the README status.
- docs/algorithm.md: jobs with several phases (choose `stable_min_usage` from the most expensive phase) and the any-dimension rule of a multi-dimension floor; docs/concepts.md and docs/estimators.md point to it.
- docs/adapters.md: `obs.used_total` and `usage.usage` in the psutil example, one probe for many trees, `LabelledContainerUsage`; docs/reconciliation.md: `engine.dump()` goes to `json.dump` as is, not through `to_data`.

### Changed
- README status: CPU devices are field-tested once (with workarounds on 0.2.0), no longer listed as not yet tested.
- `./dev release-check` checks each distribution's own version (`rampgate-nvml` 0.2.0, the others 0.2.1).
- Release workflow: after CI succeeds on a push to `main`, distributions whose version has no tag yet are built and, once the `pypi` environment's deployment is approved, published; the tag is created only after the upload succeeded. Tag pushes still work.

## 0.2.0 — 2026-11-21

### Added
- Benchmark: six family scenarios (`f_family`, `f_family_misspec50`, `f_family_misspec75`, each with random and ascending arrival; three model families at (batch, seq) configurations; main and warm groups only), pre-registered before the code.
- Benchmark: run manifest (`manifest.json`: argv, commit, tag, Python, `uv.lock` hash, seed ranges, UTC timestamps, SHA-256 of the written files) for `--tag` and `--check` runs; `--tag` refuses a dirty tree or a tag that does not point at `HEAD`.
- Benchmark: report-only "Near misses" table per scenario and row (median minimum headroom, runs below 1 %, near-miss ticks, Rule V vacates); `check()` is unchanged.
- Freeze 3 (held-out) results under simulator v2: tag `bench-freeze-3`, six original scenarios (seeds 3000–3019) and family scenarios (seeds 3000–3049); both runs passed their gates. Results, manifests, plots, the run-1 retry deviation and the run conditions are in docs/benchmark.md ([Freeze 3](https://kebanfiru.github.io/rampgate/benchmark/#freeze-3-held-out)).
- docs/benchmark.md: gated development-seed results after round 2, the five-cell ablation, simulator v1/v2 attribution, both category C counts, the family-scenario caveat and the makespan-target misses; docs/prior-art.md: closest related work (CARMA, xMem, GPUMemNet).
- Git in the dev image (`safe.directory /work`).
- Badges (PyPI, CI, Python, license) in the README.

### Changed
- Gated (`--check`) and held-out (`--tag`) benchmark runs refuse to start when git cannot be queried (`--commit` does not waive this); other runs record `null` for `git_commit` when git is unavailable (was `"unknown"`).
- README status line and package READMEs: on PyPI; the package READMEs are written for PyPI (what it is for, install, use, links to the docs site, the core package and the changelog).
- Wording: rampgate itself never checkpoints; on an OOM or a preemption it requeues the job, and a runner that checkpoints keeps completed epochs (README, docs).
- `CONTRIBUTING.md` release section: generic tag names and a note that pushing a `rampgate*-v*` tag publishes to PyPI; `./dev release-check` and `scripts/check_release.sh` follow the version.

## 0.1.0 — 2026-10-30

### Added
- 0.1.0 packaging for all four distributions: version 0.1.0, adapters pinned to `rampgate>=0.1,<0.2`, project URLs, classifiers, PyPI-ready READMEs; `examples/quickstart.py` (the README quickstart); `CONTRIBUTING.md`; `.github/workflows/release.yml` (tag-driven, one distribution per tag, PyPI trusted publishing; not run yet); `./dev release-check` (builds all four, `twine check`, installs from the wheels in clean venvs, runs the quickstart) (L6).
- Docs site (mkdocs-material, `./dev docs`) and `benchmarks/trace_digest.py` (L6).
- `.github/workflows/docs.yml`: builds the docs site and deploys it to GitHub Pages on every push to `main`; `site_url` and the `Documentation` project URL point to it.
- L5 real-hardware demonstration: `examples/docker_gpu_queue.py` (one real GPU through the Engine, JSONL log), `examples/check_run_log.py` (the L5 gates), `examples/measure_preempt.py` (start-up and SIGTERM → exit / → memory-freed latency), staged and unstaged scenarios, and the recorded runs and `docs/real-run/assumptions.md`.
- `./dev integration`: Docker/GPU integration tests or a command, with the Docker socket, the host PID and cgroup namespaces and the GPUs (never used by `./dev ci`); `./dev build` also builds the GPU memory-hog image `docker/hog` (CUDA driver API via ctypes, no toolkit).
- Dev dependencies `types-docker`, `types-psutil`; pytest marker `docker`.
- Benchmark: OOM kills per job (max, distribution) and a `--check` gate: no full-rampgate job OOMs twice on the same device.
- Benchmark: first-contact OOMs split into `unknown` and `under-declared hint` (the L4 gate clarification, written after results); `--check` treats every non-first-contact OOM of a full-rampgate row as a bug in every scenario.
- `benchmarks/` (L4): scenarios (a)-(e), `run.py` (parallel grid, warm runs, median/IQR with censoring, `results.json`/`results.md`, `--check` for the L4 gates), `plots.py`; a `bench` dependency group (matplotlib); a CI smoke test and a nightly benchmark job.
- GitHub Actions CI workflow wrapping `./dev ci` on Python 3.11–3.13, plus the zero-dependency check (L2).
- Nightly workflow running the thorough `nightly` hypothesis profile; `./dev` forwards `HYPOTHESIS_PROFILE` (L2 follow-up).
- `docs/reconciliation.md`: restarting and reconciling an Engine (L3).
