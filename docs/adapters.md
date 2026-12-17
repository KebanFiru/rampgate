# Adapters

The core does no I/O. Three separate distributions connect it to real machines.

## rampgate-nvml

```python
from rampgate_nvml import NvmlProbe, pid_to_container_id

with NvmlProbe({0: "gpu0"}, unit="MiB") as probe:
    devices = probe.devices()               # capacity: total memory; stable_min_usage: 256 MiB
    observed, processes = probe.sample(t)   # DeviceObserved per GPU, ProcessUsage per process
```

- `DeviceObserved.used_total` is NVML's `used`. It includes the driver's reservation: 371 MiB on the RTX 4050 we measured. rampgate counts that as foreign usage.
- Each process's usage includes its CUDA context, measured at about 82 MiB.
- `pid_to_container_id(pid)` reads `/proc/<pid>/cgroup`. It handles cgroup v1 and v2 paths of docker (systemd and cgroupfs drivers), containerd, CRI-O and podman, including paths relative to a private cgroup namespace.
- NVML lists **host** pids: a probe in a container needs `--pid=host`.

## rampgate-psutil

```python
from rampgate_psutil import HostProbe

probe = HostProbe("cpu", {"ram": "GiB", "cpu": "cores"})
device = probe.device()                      # total RAM, logical cores
obs = probe.sample(t)                        # DeviceObserved: used RAM, busy cores
used = obs.used_total                        # Resources(ram=..., cpu=...)
usage = probe.process_tree_usage(pid)        # RSS sum and cores of a process tree
tree = usage.usage                           # Resources of that tree
```

- One probe serves every job's tree: CPU windows are kept per process, cached per root pid (fixed after 0.2.0, which reported 0 cores for all but the last tree sampled). Its host CPU window is its own, so other `psutil.cpu_percent` callers do not disturb `sample`.
- The first reading of a tree reports 0 cores.
- A job whose work runs in containers it starts itself is not in its own process tree: add `rampgate_docker.LabelledContainerUsage` (below).

## rampgate-docker

- **`DockerExecutor(spec_for)`**:
  - On `Start`, it removes containers of older attempts, then starts a container labelled `rampgate.job_id` / `rampgate.attempt`. The container gets `RAMPGATE_JOB_ID`, `RAMPGATE_ATTEMPT` and `RAMPGATE_RESUME` in its environment.
  - On `Stop`, it runs `stop(timeout=grace_s)` on a worker thread.
- **`classify_exit`**:
  - `OOMKilled`, an OOM message in the log tail (`CUDA out of memory`, `torch.OutOfMemoryError`, …; configurable), or 137 under memory pressure → OOM.
  - 0 → SUCCESS.
  - 143/137 after a requested stop → PREEMPTED or CANCELLED.
  - Without a requested stop: 125 (`docker run`'s own error), a runtime error in `State.Error`, or 143/137 (killed from outside, e.g. by a daemon restart) → LOST: re-queued, bounded by `max_lost_retries`, estimate unchanged.
  - Anything else → FAILURE.

  A GPU OOM has no `OOMKilled` flag, so a job must print a recognisable message. A job stopped with SIGTERM should exit 143, not 0: 0 means it finished.
- **`DockerEventWatcher`**: follows Docker's events on a thread. `drain()` hands `JobStarted` / `JobExited` to the Engine's thread. When the stream ends (the daemon restarted or went away), it reconnects with backoff (`reconnect_backoff_s`), asks for the events `since` the last one it saw, and reconciles: an attempt it saw start whose container is no longer running gets its exit classified, and one whose container is gone exits `LOST`. A start or exit is handed over once, even when replayed. `errors` keeps what went wrong; `reconnects` counts the reconnects.
- **`ContainerUsageMapper`**: turns probe process samples into per-job usage, summed per job, attempt and device. Processes outside managed containers are left to foreign usage.
- **`LabelledContainerUsage(client, label="rampgate.job_id", dims)`**: for a job that runs `docker run` itself. Its containers' processes are children of containerd's shim, not of the job's process tree, so `HostProbe.process_tree_usage` misses them while the host total counts them, and rampgate would take the difference for foreign usage. Label each container with the job id (`docker run --label rampgate.job_id=<job id> ...`); `usage()` returns `{job id: Resources}` (cgroup v2 `memory.current` and `cpu.stat` `usage_usec`; the first CPU reading of a container is 0). Add it to the job's tree usage. `dims` take the same units as `HostProbe`. It runs on the host, or in a container with `--pid=host --cgroupns=host`. When the daemon cannot list the containers, `usage()` raises `UsageUnavailable`, which is not the same as "no containers": skip that tick's observation of those jobs (a missing sample keeps their last usage) instead of reporting their host-only usage. Build the client with a short timeout (`docker.from_env(timeout=5)`), or an unreachable daemon blocks the tick for docker-py's default of 60 s.

The Docker socket is root-equivalent. The repository's `./dev integration` mounts it for integration tests only.
