# Field report: correlated container failures and masked exit codes

Date: 2026-12-13. Follow-up to `2026-12-11-cpu-device-field-report.md` (same host:
rampgate 0.2.0, rampgate-psutil 0.2.0, Python 3.14, Fedora 43, cgroup v2, 16 logical
cores / 15.2 GiB RAM, rootful Docker, `ProbationAdmission(vacate=False)`).

Context: ~130-job batch where each job is a host Python process that repeatedly
invokes `docker run` via `subprocess.run(..., check=True)`. Five jobs were running
concurrently at ~2 hours into a resumed session (`t=7844.8s`).

## Incident timeline (measured from `run.jsonl` and per-job logs)

- `t=7844.8s`: 5 jobs active, total host usage `12.45` cores / `10.25 GiB` RAM
  (per-job RAM `0.87–1.31 GiB`, CPU `1.89–1.98` cores). Host was not out of RAM.
- `t=7850.0s`: All 5 jobs' measured container CPU dropped to `0` simultaneously and
  RAM dropped to host-only levels (`0.07–0.42 GiB`), indicating their containers
  disappeared or `docker ps` became unreachable.
- `t=7850.0s -> 7866.5s`: **16.5 s** gap between ticks (normal tick interval is 5 s).
- `t=7866.5s`: All 5 jobs exited in the exact same tick with host `rc=1`:
  - 2 jobs' inner `docker run` exited with **`137`** (SIGKILL).
  - 3 jobs' inner `docker run` exited with **`125`** (Docker daemon / runtime error).
  - Exact cause of the Docker disruption (daemon restart vs. runtime kill) was not
    verified from system logs, only from the container exit codes (`137`/`125`) and
    the simultaneous drop across all 5 independent jobs.
- `t=7866.5s` (same tick): rampgate marked all 5 jobs `FAILED` (`EXITED_FAILURE`)
  and immediately emitted `Start` for 3 new jobs (and a 4th at `t=7876.6s`).

## Finding 1 — Host wrappers mask container exit codes (`137`/`125` -> `rc=1`)

When a host job invokes Docker via `subprocess.run(..., check=True)`, a container
SIGKILL (`137`, e.g. OOM killer) or Docker daemon error (`125`) raises an unhandled
`CalledProcessError`, so the host process exits with Python's generic `rc=1`.

Because the runner classifies `ExitKind` from the host process exit code (`-9`/`137`
-> `OOM`, anything else non-zero -> `FAILURE`), two things break:

1. **Container OOMs are invisible to rampgate:** `ExitKind.OOM` is never reported,
   so the estimator never bumps its RAM reservation after an inner-container OOM.
2. **Runtime/daemon errors (`125`) look identical to deterministic job bugs:** both
   arrive as `ExitKind.FAILURE`.

**Adapter / docs suggestion:**
- Document in `docs/integrating.md` / `docs/adapters.md` that host-wrapper jobs
  spawning subprocesses or containers should propagate child exit codes (or inspect
  cgroup `memory.events` `oom_kill`) rather than letting `CalledProcessError` collapse
  everything to `rc=1`.
- Consider whether `ExitKind` needs a distinct `INFRA_FAILURE` / `TRANSIENT` kind
  (distinct from both `OOM` and deterministic `FAILURE`) for runner/runtime errors
  such as Docker `125`.

## Finding 2 — Correlated simultaneous failures permanently fail jobs and re-admit immediately

All 5 independent jobs failed in the same tick (`t=7866.5s`). Two consequences:

1. **No retry on transient failure:** rampgate marks `ExitKind.FAILURE` as terminal
   for the session. The 5 affected jobs (4 of which were in the highest-priority
   group) will not run again until the scheduler is stopped and restarted from
   on-disk state.
2. **No correlated-failure guard / admission backoff:** on the very same tick that
   5/5 active jobs died, rampgate cleared `Overcommitted` and immediately admitted 3
   new jobs (and a 4th 10 s later). If the Docker daemon is still unhealthy or
   restarting, this can rapidly burn through the pending queue and mark many healthy
   jobs permanently `FAILED`.

**Design suggestions:**
- Optional per-job retry budget or a `TRANSIENT` exit kind that re-queues the job
  (without scaling estimates like `OOM`, and with a bounded retry count).
- A **correlated-failure circuit breaker** (e.g., if `k >= 2` or a high fraction of
  active jobs fail within a short window / single tick, pause new admissions for a
  short backoff or emit a warning instead of immediately refilling all slots).

## Resolution (after 0.2.1, unreleased)

Each finding is checked by unit tests, not by a rerun of the workload above. The
cause of the Docker disruption is still unverified.

| finding | checked by | resolution |
|---|---|---|
| Finding 1: wrappers mask exit codes | — (the runner is outside rampgate) | Documented in [integrating.md](../integrating.md#a-job-that-runs-docker-run-itself): pass the container's exit code on and classify it with `classify_exit`. **Do not** map a bare `137` to OOM: here host RAM was at 10.25/15.2 GiB, so the `137`s were kills from outside, and as OOMs they would have grown all five estimates. |
| Finding 1: `125` looks like a job bug | `test_classify.py` (table) | `classify_exit`: without a requested stop, `125`, `State.Error`, and `137`/`143` without OOM evidence are `LOST`. No new `ExitKind`: `LOST` already re-queues within `max_lost_retries`, with no OOM accounting and an unchanged estimate (I12). |
| Finding 2: no retry on transient failure | `test_exit_storm.py` | Covered by the `LOST` classification above. A `FAILURE` stays terminal. |
| Finding 2: no correlated-failure guard | `test_exit_storm.py` | [Exit-storm hold](../algorithm.md#exit-storm-hold), off by default: `Config(exit_storm_count=k)` holds admission after `k` unexpected exits within `exit_storm_window_s`, with `Warn(ExitStorm)` and `ExitStormHold`. A requeued `LOST` job waits for the hold to end, so its retries are not spent against a runtime that is still down. Benchmark results with the defaults are unchanged. |
| Not in the report: `DockerEventWatcher` stops at a daemon restart | `test_watcher_reconnects_since_the_last_event_and_reconciles_missed_exits` | It now reconnects with backoff, replays `since` the last event, and reconciles missed exits (`LOST` if the container is gone). Before this fix, `DockerExecutor` jobs would have stayed RUNNING after such a restart. |
| Not in the report: the 16.5 s tick gap | `test_an_unreachable_daemon_is_not_no_containers` | Probably `containers.list()` waiting on the daemon (not verified). `LabelledContainerUsage.usage()` now raises `UsageUnavailable`; the docs say to build the client with a short timeout. |
