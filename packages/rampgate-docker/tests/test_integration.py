"""Against a real Docker daemon (`./dev integration`); skipped without one."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from rampgate import ExitKind, JobExited, JobStarted, Start, Stop
from rampgate.model import Job, StopReason
from rampgate_docker import ContainerSpec, DockerEventWatcher, DockerExecutor

IMAGE = "python:3.12-slim-bookworm"


def _client() -> Any:
    try:
        import docker  # noqa: PLC0415

        client = docker.from_env()
        client.ping()
        client.images.get(IMAGE)
    except Exception:
        return None
    return client


CLIENT = _client()
pytestmark = [
    pytest.mark.docker,
    pytest.mark.skipif(CLIENT is None, reason=f"no Docker daemon, or no {IMAGE} image"),
]


@pytest.fixture
def cleanup() -> Iterator[None]:
    yield
    for c in CLIENT.containers.list(all=True, filters={"label": "rampgate.test=1"}):
        c.remove(force=True)


def _start(job_id: str) -> Start:
    return Start(job_id, 1, ("gpu0",), False, {}, 0.0, {"gpu0": None}, frozenset())


def _wait(
    watcher: DockerEventWatcher, seen: list[Any], done: Callable[[list[Any]], bool]
) -> list[Any]:
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        seen.extend(watcher.drain())
        if done(seen):
            return seen
        time.sleep(0.1)
    raise AssertionError(f"timed out; saw {seen}")


@pytest.mark.usefixtures("cleanup")
def test_oom_message_success_and_preempt() -> None:
    scripts = {
        "oom": "echo 'RuntimeError: CUDA out of memory.'; exit 1",
        "ok": "echo done",
        # A process that saves and exits 143 on SIGTERM, like the memory hog.
        "pre": "trap 'echo saved; exit 143' TERM; while true; do sleep 0.1; done",
    }

    def spec(job: Job, start: Start) -> ContainerSpec:
        return ContainerSpec(IMAGE, ["sh", "-c", scripts[job.id]], labels={"rampgate.test": "1"})

    executor = DockerExecutor(spec, CLIENT)
    t0 = time.monotonic()
    watcher = DockerEventWatcher(
        CLIENT, clock=lambda: time.monotonic() - t0, stop_reason=executor.stop_reason
    )
    watcher.start()
    try:
        jobs = {name: Job(name, {"gpu0": None}) for name in scripts}
        executor.apply([_start(name) for name in scripts], jobs)
        seen: list[Any] = []
        _wait(watcher, seen, lambda s: sum(isinstance(e, JobStarted) for e in s) == 3)
        executor.apply([Stop("pre", 1, StopReason.PREEMPT, 10)], jobs)
        exits = _wait(watcher, seen, lambda s: sum(isinstance(e, JobExited) for e in s) == 3)
        kinds = {e.job_id: e.kind for e in exits if isinstance(e, JobExited)}
        assert kinds == {"oom": ExitKind.OOM, "ok": ExitKind.SUCCESS, "pre": ExitKind.PREEMPTED}
        executor.wait_stops(timeout=30)
    finally:
        watcher.stop()
        executor.close()


# A job that starts its own containers (field report 2026-12-11): the container's
# processes are children of containerd's shim, not of the job's process tree.
_HOLD_256_MIB = "import time; b = b'x' * (256 << 20); time.sleep(120)"


@pytest.fixture
def job_container() -> Iterator[Any]:
    container = CLIENT.containers.run(
        IMAGE,
        ["python", "-c", _HOLD_256_MIB],
        detach=True,
        labels={"rampgate.test": "1", "rampgate.job_id": "field-job"},
    )
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            container.reload()
            if container.attrs["State"].get("Pid"):
                break
            time.sleep(0.1)
        time.sleep(2.0)  # let it touch its 256 MiB
        yield container
    finally:
        container.remove(force=True)


def test_host_probe_misses_a_job_started_container(job_container: Any) -> None:
    psutil = pytest.importorskip("psutil")
    from rampgate_psutil import HostProbe  # noqa: PLC0415

    pid = job_container.attrs["State"]["Pid"]
    tree = {p.pid for p in psutil.Process().children(recursive=True)}
    assert pid not in tree
    own = HostProbe(dims={"ram": "MiB"}).process_tree_usage(psutil.Process().pid)
    # A probe of the job's own tree cannot see the container's 256 MiB.
    assert own.usage["ram"] < psutil.Process().memory_info().rss / (1 << 20) + 64


def test_container_usage_counts_a_job_started_container(job_container: Any) -> None:
    from rampgate_docker import LabelledContainerUsage  # noqa: PLC0415

    reader = LabelledContainerUsage(CLIENT, dims={"ram": "MiB", "cpu": "cores"})
    usage = reader.usage()
    assert set(usage) >= {"field-job"}
    assert usage["field-job"]["ram"] >= 256
