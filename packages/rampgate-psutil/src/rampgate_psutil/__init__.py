"""Host RAM/CPU probe for rampgate (psutil), docs/adapters.md.

- `HostProbe` reports the host as one rampgate device: its capacity
  (`device`), its total usage (`sample`, a `DeviceObserved`) and the usage of
  a process tree (`process_tree_usage`: RSS sum and CPU cores used).
- ``dims`` maps a dimension name to a unit. Memory units are ``bytes``,
  ``KiB``, ``MiB`` and ``GiB``; CPU is ``cores``.

CPU usage is measured between two calls, so the first reading of a process
tree reports 0 cores. One probe may serve many process trees: CPU windows are
per process and cached per root pid. The host CPU window is per instance
(``psutil.cpu_times`` deltas, not psutil's global ``cpu_percent`` window), so
other users of psutil cannot disturb it; the first ``sample`` covers the
window since construction.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import psutil

from rampgate import Device, DeviceObserved, Resources

__version__ = "0.2.1"

__all__ = ["MEMORY_UNITS", "HostProbe", "ProcessUsage"]

MEMORY_UNITS: Mapping[str, int] = {"bytes": 1, "KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30}
_CPU_UNIT = "cores"


@dataclass(frozen=True, slots=True)
class ProcessUsage:
    """What one process tree uses on a device (the root ``pid`` and its descendants)."""

    pid: int
    device_id: str
    usage: Resources


def _busy_fraction(before: Any, after: Any) -> float:
    """Busy share of the CPU between two ``psutil.cpu_times()`` readings (as psutil computes it)."""

    def total_and_busy(t: Any) -> tuple[float, float]:
        fields = t._asdict()
        total = sum(fields.values())
        # guest time is already counted in user/nice (Linux).
        total -= fields.get("guest", 0.0) + fields.get("guest_nice", 0.0)
        return total, total - fields.get("idle", 0.0) - fields.get("iowait", 0.0)

    total0, busy0 = total_and_busy(before)
    total1, busy1 = total_and_busy(after)
    d_total = total1 - total0
    if d_total <= 0:
        return 0.0
    return min(max((busy1 - busy0) / d_total, 0.0), 1.0)


class HostProbe:
    """The host's RAM and CPU as one rampgate device."""

    def __init__(
        self,
        device_id: str = "cpu",
        dims: Mapping[str, str] | None = None,
    ) -> None:
        dims = dict(dims) if dims is not None else {"ram": "bytes", "cpu": "cores"}
        if not dims:
            raise ValueError("dims must name at least one dimension")
        for dim, unit in dims.items():
            if unit != _CPU_UNIT and unit not in MEMORY_UNITS:
                units = ", ".join([*MEMORY_UNITS, _CPU_UNIT])
                raise ValueError(f"unknown unit {unit!r} for {dim!r}; expected one of {units}")
        self.device_id = device_id
        self.dims: Mapping[str, str] = dims
        # root pid -> {pid -> Process} of that root's tree; keeps cpu_percent windows per process.
        self._procs: dict[int, dict[int, psutil.Process]] = {}
        self._last_times = psutil.cpu_times()  # start this probe's host CPU window

    def device(self) -> Device:
        """The host as a `Device`: total RAM and the logical CPU count."""
        total = psutil.virtual_memory().total
        cores = psutil.cpu_count(logical=True) or 1
        return Device(self.device_id, self._resources(total, float(cores)))

    def sample(self, t: float) -> DeviceObserved:
        """Everything the host uses right now (``total - available`` RAM, busy cores)."""
        vm = psutil.virtual_memory()
        cores = psutil.cpu_count(logical=True) or 1
        times = psutil.cpu_times()
        busy = _busy_fraction(self._last_times, times) * cores
        self._last_times = times
        return DeviceObserved(self.device_id, t, self._resources(vm.total - vm.available, busy))

    def process_tree_usage(self, pid: int) -> ProcessUsage:
        """RSS sum and CPU cores of ``pid`` and its descendants.

        Processes that exit while they are being read are skipped. Raises
        ``psutil.NoSuchProcess`` if ``pid`` itself does not exist.
        """
        self._prune_roots(pid)
        rss = 0
        cores = 0.0
        seen: set[int] = set()
        for proc in self._tree(pid):
            try:
                with proc.oneshot():
                    rss += proc.memory_info().rss
                    cores += proc.cpu_percent(interval=None) / 100
            except (psutil.NoSuchProcess, psutil.ZombieProcess):
                continue
            seen.add(proc.pid)
        # Forget this tree's processes that are gone, so a reused pid starts a fresh CPU window.
        tree = self._procs.get(pid, {})
        for gone in set(tree) - seen:
            del tree[gone]
        return ProcessUsage(pid, self.device_id, self._resources(rss, cores))

    def _prune_roots(self, keep: int) -> None:
        # Drop whole trees whose root has finished, so finished jobs do not leak.
        for root in [r for r in self._procs if r != keep]:
            cached = self._procs[root].get(root)
            if cached is None or not cached.is_running():
                del self._procs[root]

    def _tree(self, pid: int) -> Iterator[psutil.Process]:
        cache = self._procs.setdefault(pid, {})
        try:
            root = self._process(cache, pid)
        except psutil.NoSuchProcess:
            self._procs.pop(pid, None)
            raise
        yield root
        try:
            children = root.children(recursive=True)
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            return
        for child in children:
            yield self._process(cache, child.pid, child)

    @staticmethod
    def _process(
        cache: dict[int, psutil.Process], pid: int, proc: psutil.Process | None = None
    ) -> psutil.Process:
        # The same Process object across calls keeps cpu_percent's window per process.
        cached = cache.get(pid)
        if cached is not None and cached.is_running():
            return cached
        proc = proc if proc is not None else psutil.Process(pid)
        cache[pid] = proc
        return proc

    def _resources(self, ram_bytes: float, cores: float) -> Resources:
        values: dict[str, float] = {}
        for dim, unit in self.dims.items():
            if unit == _CPU_UNIT:
                values[dim] = max(cores, 0.0)
            else:
                values[dim] = max(ram_bytes, 0) / MEMORY_UNITS[unit]
        return Resources(values)
