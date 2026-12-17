# Changelog — rampgate-docker

## Unreleased

## 0.2.2 — 2026-12-17

### Added
- `UsageUnavailable`: `LabelledContainerUsage.usage()` raises it when the daemon cannot list the containers, instead of reading as "no containers" (field report 2026-12-13).

### Changed
- `classify_exit`: without a requested stop, exit code 125, a runtime error in `State.Error`, and 137/143 without OOM evidence are `LOST` (were `FAILURE`): retried within `max_lost_retries`, estimate unchanged.

### Fixed
- `DockerEventWatcher` stopped for good when the event stream ended (a daemon restart). It now reconnects with backoff (`reconnect_backoff_s`), replays events `since` the last one it saw, and reconciles missed exits (`LOST` if the container is gone).

## 0.2.1 — 2026-12-12

### Added
- `LabelledContainerUsage`: memory and CPU of running containers summed per value of a label (default `rampgate.job_id`), read from their cgroup v2 files. For jobs that start their own containers, whose processes a process-tree probe cannot see (field report 2026-12-11).

## 0.2.0 — 2026-11-21

### Changed
- Requires `rampgate>=0.2,<0.3`.
- README rewritten for PyPI (what it is for, install, use, links to the docs site, the core package and the changelog).

## 0.1.0 — 2026-10-30

### Added
- `DockerExecutor`: `Start` → labelled container (older attempts removed first), `Stop` → `stop(timeout=grace_s)` on a worker thread; `ContainerSpec` with GPUs, labels and extra create arguments (L5).
- `classify_exit` with configurable OOM patterns, memory-pressure 137, and stop-aware 143/137 (L5).
- `DockerEventWatcher`: Docker events → `JobStarted` / `JobExited` (L5).
- `ContainerUsageMapper`: probe process samples → `JobObserved` per job, attempt and device (L5).
- Package skeleton (L0).
