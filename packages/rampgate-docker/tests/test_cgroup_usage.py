"""`LabelledContainerUsage` on a fake client and a fake /proc and cgroup tree."""

from __future__ import annotations

from pathlib import Path

import pytest

from fakes import FakeClient, FakeContainer
from rampgate_docker import JOB_LABEL, LabelledContainerUsage, UsageUnavailable

SYSTEMD = "0::/system.slice/docker-{id}.scope\n"
CGROUPFS = "0::/docker/{id}\n"


class _Host:
    def __init__(self, root: Path) -> None:
        self.proc = root / "proc"
        self.cgroup = root / "cgroup"
        self.client = FakeClient()
        self._pids = iter(range(1000, 2000))

    def run(self, labels: dict[str, str], layout: str = SYSTEMD) -> FakeContainer:
        c = self.client.containers.create("img", None, labels=labels)
        pid = next(self._pids)
        c.state = {"Pid": pid}
        (self.proc / str(pid)).mkdir(parents=True)
        line = layout.format(id=c.id)
        (self.proc / str(pid) / "cgroup").write_text(line)
        (self.cgroup / line[3:].strip().lstrip("/")).mkdir(parents=True)
        return c

    def set(self, c: FakeContainer, mem: int, usec: int, layout: str = SYSTEMD) -> None:
        group = self.cgroup / layout.format(id=c.id)[3:].strip().lstrip("/")
        (group / "memory.current").write_text(f"{mem}\n")
        (group / "cpu.stat").write_text(f"usage_usec {usec}\nuser_usec 0\nsystem_usec 0\n")


@pytest.fixture
def host(tmp_path: Path) -> _Host:
    return _Host(tmp_path)


def _reader(host: _Host, now: list[float], **kw: object) -> LabelledContainerUsage:
    return LabelledContainerUsage(
        host.client,
        dims={"ram": "MiB", "cpu": "cores"},
        proc_root=host.proc,
        cgroup_root=host.cgroup,
        clock=lambda: now[0],
        **kw,  # type: ignore[arg-type]
    )


def test_sums_per_job_and_measures_cpu_between_calls(host: _Host) -> None:
    a1 = host.run({JOB_LABEL: "a"})
    a2 = host.run({JOB_LABEL: "a"}, CGROUPFS)
    b = host.run({JOB_LABEL: "b"})
    host.run({"other": "x"})  # not labelled: left to foreign usage
    host.set(a1, 100 << 20, 0)
    host.set(a2, 50 << 20, 0, CGROUPFS)
    host.set(b, 10 << 20, 0)
    now = [0.0]
    reader = _reader(host, now)

    first = reader.usage()
    assert set(first) == {"a", "b"}
    assert first["a"]["ram"] == 150
    assert first["a"]["cpu"] == 0  # first reading opens the window

    now[0] = 2.0
    host.set(a1, 100 << 20, 3_000_000)
    host.set(a2, 50 << 20, 1_000_000, CGROUPFS)
    host.set(b, 10 << 20, 1_000_000)
    second = reader.usage()
    assert second["a"]["cpu"] == pytest.approx(2.0)  # 4 s of CPU in 2 s
    assert second["b"]["cpu"] == pytest.approx(0.5)


def test_skips_exited_and_unreadable_containers(host: _Host) -> None:
    gone = host.run({JOB_LABEL: "a"})
    gone.state = {"Pid": 0}  # exited
    host.run({JOB_LABEL: "a"})  # running, but its cgroup files are not there
    ok = host.run({JOB_LABEL: "a"})
    host.set(ok, 1 << 20, 0)
    usage = _reader(host, [0.0]).usage()
    assert set(usage) == {"a"}
    assert usage["a"]["ram"] == 1  # only the readable container counts


def test_custom_label_and_unknown_unit(host: _Host) -> None:
    c = host.run({"pipeline.job": "x"})
    host.set(c, 2 << 20, 0)
    assert _reader(host, [0.0], label="pipeline.job").usage()["x"]["ram"] == 2
    with pytest.raises(ValueError, match="unknown unit"):
        LabelledContainerUsage(host.client, dims={"ram": "MB"})


def test_an_unreachable_daemon_is_not_no_containers(
    host: _Host, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Field report 2026-12-13: during a daemon restart, the job's containers must
    # not read as "none" (its usage would fall to the host-only part).
    usage = LabelledContainerUsage(
        host.client, proc_root=host.proc, cgroup_root=host.cgroup, clock=lambda: 1.0
    )

    def down(**_kwargs: object) -> list[FakeContainer]:
        raise ConnectionError("daemon went away")

    monkeypatch.setattr(host.client.containers, "list", down)
    with pytest.raises(UsageUnavailable, match="daemon went away") as info:
        usage.usage()
    assert isinstance(info.value.__cause__, ConnectionError)
