"""Usage of containers a job starts itself, read from their cgroups (docs/adapters.md).

A job that runs ``docker run`` itself has its real work in containers whose
processes are children of containerd's shim, not of the job's own process
tree, so a process-tree probe (``rampgate_psutil.HostProbe.process_tree_usage``)
misses them while the host total still counts them, and rampgate takes the
difference for foreign usage. Label each such container with the job id
(``docker run --label rampgate.job_id=<job id> ...``) and add what
`LabelledContainerUsage` reports for that job to the job's own tree usage.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from rampgate import Resources
from rampgate_docker.executor import JOB_LABEL, DockerClientLike

__all__ = ["LabelledContainerUsage", "UsageUnavailable"]


class UsageUnavailable(RuntimeError):
    """The Docker daemon could not be asked which containers run (it restarted or
    went away). Not the same as "no containers": skip this tick's observations of
    the jobs this usage serves instead of reporting their host-only usage."""


_MEMORY_UNITS: Mapping[str, int] = {"bytes": 1, "KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30}
_CPU_UNIT = "cores"


class LabelledContainerUsage:
    """Memory and CPU of running containers, summed per value of one label.

    Reads cgroup v2 files: ``memory.current`` and ``cpu.stat``'s ``usage_usec``.
    A container's cgroup is found from its main pid's ``/proc/<pid>/cgroup``, so
    any cgroup driver (systemd or cgroupfs) works. Run it on the host, or in a
    container with ``--pid=host --cgroupns=host``. ``dims`` maps a dimension
    name to a unit, as in ``rampgate_psutil.HostProbe`` (``bytes``, ``KiB``,
    ``MiB``, ``GiB``, ``cores``), so both can be added. CPU is measured between
    two calls: a container's first reading is 0 cores. Containers that exit
    while being read are skipped.

    If the daemon cannot list the containers, ``usage`` raises
    `UsageUnavailable`. Build the client with a short timeout
    (``docker.from_env(timeout=5)``): a daemon that does not answer otherwise
    blocks the caller's tick for docker-py's default of 60 s.
    """

    def __init__(
        self,
        client: DockerClientLike,
        label: str = JOB_LABEL,
        dims: Mapping[str, str] | None = None,
        *,
        proc_root: str | Path = "/proc",
        cgroup_root: str | Path = "/sys/fs/cgroup",
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        dims = dict(dims) if dims is not None else {"ram": "bytes", "cpu": "cores"}
        if not dims:
            raise ValueError("dims must name at least one dimension")
        for dim, unit in dims.items():
            if unit != _CPU_UNIT and unit not in _MEMORY_UNITS:
                units = ", ".join([*_MEMORY_UNITS, _CPU_UNIT])
                raise ValueError(f"unknown unit {unit!r} for {dim!r}; expected one of {units}")
        self.client = client
        self.label = label
        self.dims: Mapping[str, str] = dims
        self._proc_root = Path(proc_root)
        self._cgroup_root = Path(cgroup_root)
        self._clock = clock
        self._last_cpu: dict[str, tuple[float, float]] = {}  # container id -> (usec, t)

    def usage(self) -> dict[str, Resources]:
        """``{label value: summed usage}`` of the running containers that carry the label."""
        now = self._clock()
        ram: dict[str, float] = {}
        cores: dict[str, float] = {}
        seen: set[str] = set()
        try:
            containers = self.client.containers.list(filters={"label": self.label})
        except Exception as exc:  # docker.errors.APIError, requests' ConnectionError, ...
            raise UsageUnavailable(f"cannot list containers: {exc}") from exc
        for container in containers:
            value = container.labels.get(self.label)
            cid = container.id
            if value is None or cid is None:
                continue
            read = self._read(container.attrs)
            if read is None:
                continue
            mem_bytes, usec = read
            seen.add(cid)
            last = self._last_cpu.get(cid)
            self._last_cpu[cid] = (usec, now)
            used = 0.0
            if last is not None and now > last[1]:
                used = max(usec - last[0], 0.0) / 1e6 / (now - last[1])
            ram[value] = ram.get(value, 0.0) + mem_bytes
            cores[value] = cores.get(value, 0.0) + used
        for gone in set(self._last_cpu) - seen:
            del self._last_cpu[gone]
        return {value: self._resources(ram[value], cores[value]) for value in ram}

    def _read(self, attrs: Mapping[str, Any]) -> tuple[float, float] | None:
        pid = (attrs.get("State") or {}).get("Pid")
        if not pid:
            return None
        try:
            text = (self._proc_root / str(pid) / "cgroup").read_text()
            path = _cgroup_v2_path(text)
            if path is None:
                return None
            group = self._cgroup_root / path.lstrip("/")
            mem = float((group / "memory.current").read_text().strip())
            stat = (group / "cpu.stat").read_text()
        except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError):
            return None
        usec = 0.0
        for line in stat.splitlines():
            key, _, val = line.partition(" ")
            if key == "usage_usec":
                usec = float(val)
                break
        return mem, usec

    def _resources(self, ram_bytes: float, cores: float) -> Resources:
        values: dict[str, float] = {}
        for dim, unit in self.dims.items():
            if unit == _CPU_UNIT:
                values[dim] = max(cores, 0.0)
            else:
                values[dim] = max(ram_bytes, 0.0) / _MEMORY_UNITS[unit]
        return Resources(values)


def _cgroup_v2_path(text: str) -> str | None:
    """The unified (v2) cgroup path in ``/proc/<pid>/cgroup``, or None (v1 only, or ``/``)."""
    for line in text.splitlines():
        if line.startswith("0::"):
            path = line[3:].strip()
            return None if path in ("", "/") else path
    return None
