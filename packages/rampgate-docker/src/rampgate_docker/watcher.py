"""`DockerEventWatcher`: Docker container events as rampgate `JobStarted` / `JobExited`."""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from rampgate import ExitKind, JobExited, JobStarted
from rampgate.model import StopReason
from rampgate_docker.classify import DEFAULT_OOM_PATTERNS, classify_exit
from rampgate_docker.executor import ATTEMPT_LABEL, JOB_LABEL, DockerClientLike

__all__ = ["DockerEventWatcher", "ExitRecord"]

# Container states that are still running (docker inspect's State.Status).
_RUNNING = frozenset({"running", "paused", "restarting"})

# Called on every classified exit with what the classification saw (for logs).
ExitRecord = Callable[[Mapping[str, Any]], None]


class DockerEventWatcher:
    """Turns the events of rampgate-labelled containers into Engine events.

    ``start`` follows Docker's event stream on a background thread; ``drain``
    returns the events received since the last call, for the Engine's thread to
    apply (the Engine is single-threaded). Events are timestamped with
    ``clock()`` when they are received, so they are on the caller's clock.

    A ``die`` event is classified with `classify_exit` from the container's
    ``State``, the last ``log_tail_lines`` lines of its log, the stop rampgate
    requested (``stop_reason``, e.g. `DockerExecutor.stop_reason`) and
    ``memory_pressure`` (a callable the caller answers, e.g. from its probe).

    When the stream ends or fails (the daemon restarted or went away), the
    thread reconnects with exponential backoff (``reconnect_backoff_s``: first
    and largest wait), asking Docker for events ``since`` the last one it saw,
    then reconciles: an attempt it saw start whose container is no longer
    running gets its ``die`` classified from the container's ``State``, and one
    whose container is gone gets ``ExitKind.LOST`` (its exit is unknown). A
    start or die already handled is not handled again. Errors are kept in
    ``errors``; ``reconnects`` counts the successful reconnects.
    """

    def __init__(
        self,
        client: DockerClientLike,
        clock: Callable[[], float],
        *,
        stop_reason: Callable[[str, int], StopReason | None] = lambda _job, _attempt: None,
        memory_pressure: Callable[[str, int], bool] = lambda _job, _attempt: False,
        patterns: Sequence[str] = DEFAULT_OOM_PATTERNS,
        log_tail_lines: int = 50,
        on_exit: ExitRecord | None = None,
        reconnect_backoff_s: tuple[float, float] = (1.0, 30.0),
    ) -> None:
        first, largest = reconnect_backoff_s
        if not 0 < first <= largest:
            raise ValueError("reconnect_backoff_s must be (first, largest), 0 < first <= largest")
        self.client = client
        self._clock = clock
        self._stop_reason = stop_reason
        self._memory_pressure = memory_pressure
        self._patterns = patterns
        self._tail = log_tail_lines
        self._on_exit = on_exit
        self._queue: queue.Queue[JobStarted | JobExited] = queue.Queue()
        self._stream: Any = None
        self._thread: threading.Thread | None = None
        self.errors: list[BaseException] = []
        self.reconnects = 0
        self._backoff = (first, largest)
        self._stopping = threading.Event()
        self._lock = threading.Lock()
        self._seen: set[tuple[str, int, str]] = set()  # (job, attempt, "start" | "die")
        self._live: dict[tuple[str, int], str] = {}  # started, not yet died -> container id
        self._last_time: int | None = None  # Docker's "time" of the last event seen

    def start(self) -> None:
        self._stopping.clear()
        self._stream = self._open()
        self._thread = threading.Thread(target=self._run, name="rampgate-events", daemon=True)
        self._thread.start()

    def _open(self) -> Any:
        kwargs: dict[str, Any] = {
            "decode": True,
            "filters": {"type": "container", "label": [JOB_LABEL]},
        }
        if self._last_time is not None:
            kwargs["since"] = self._last_time
        return self.client.events(**kwargs)

    def stop(self) -> None:
        self._stopping.set()
        if self._stream is not None and hasattr(self._stream, "close"):
            self._stream.close()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def drain(self) -> list[JobStarted | JobExited]:
        events: list[JobStarted | JobExited] = []
        while True:
            try:
                events.append(self._queue.get_nowait())
            except queue.Empty:
                return events

    def handle(self, event: Mapping[str, Any]) -> JobStarted | JobExited | None:
        """Translate one decoded Docker event (also queues it). Public for tests."""
        if event.get("Type", "container") != "container":
            return None
        action = event.get("Action") or event.get("status")
        attributes = event.get("Actor", {}).get("Attributes", {})
        job_id = attributes.get(JOB_LABEL)
        attempt_text = attributes.get(ATTEMPT_LABEL)
        if job_id is None or attempt_text is None or not attempt_text.isdigit():
            return None
        attempt = int(attempt_text)
        if action not in ("start", "die"):
            return None
        container_id = event.get("id") or event.get("Actor", {}).get("ID")
        with self._lock:
            if (job_id, attempt, action) in self._seen:
                return None  # replayed after a reconnect, or found by reconcile
            self._seen.add((job_id, attempt, action))
            if action == "start":
                if (job_id, attempt, "die") not in self._seen:
                    self._live[(job_id, attempt)] = container_id
            else:
                self._live.pop((job_id, attempt), None)
        t = self._clock()
        out: JobStarted | JobExited
        if action == "start":
            out = JobStarted(job_id, attempt, t)
        else:
            out = JobExited(job_id, attempt, self._classify(event, job_id, attempt), t)
        self._queue.put(out)
        return out

    def reconcile(self) -> list[JobExited]:
        """Exits the stream missed: the attempts seen to start whose container is not running.

        Called after every reconnect; public for tests and for callers that know
        the daemon restarted. A container that is gone exits ``LOST``.
        """
        with self._lock:
            live = dict(self._live)
        if not live:
            return []
        found = {
            c.id: c for c in self.client.containers.list(all=True, filters={"label": [JOB_LABEL]})
        }
        out: list[JobExited] = []
        for (job_id, attempt), container_id in live.items():
            container = found.get(container_id)
            if container is not None:
                state = container.attrs.get("State") or {}
                if state.get("Running") or state.get("Status") in _RUNNING:
                    continue
                attributes = {JOB_LABEL: job_id, ATTEMPT_LABEL: str(attempt)}
                event = {
                    "Type": "container",
                    "Action": "die",
                    "id": container_id,
                    "Actor": {"ID": container_id, "Attributes": attributes},
                }
                exited = self.handle(event)
                if isinstance(exited, JobExited):
                    out.append(exited)
                continue
            with self._lock:
                if (job_id, attempt, "die") in self._seen:
                    continue
                self._seen.add((job_id, attempt, "die"))
                self._live.pop((job_id, attempt), None)
            lost = JobExited(job_id, attempt, ExitKind.LOST, self._clock())
            if self._on_exit is not None:
                self._on_exit(
                    {
                        "job_id": job_id,
                        "attempt": attempt,
                        "container": container_id,
                        "exit_code": None,
                        "oom_killed": False,
                        "stop_reason": None,
                        "memory_pressure": False,
                        "kind": ExitKind.LOST.value,
                        "log_tail": "",
                    }
                )
            self._queue.put(lost)
            out.append(lost)
        return out

    def _classify(self, event: Mapping[str, Any], job_id: str, attempt: int) -> ExitKind:
        container_id = event.get("id") or event.get("Actor", {}).get("ID")
        state: dict[str, Any] = {}
        tail = ""
        try:
            container = self.client.containers.get(container_id)
            state = dict(container.attrs.get("State", {}))
            tail = container.logs(tail=self._tail).decode(errors="replace")
        except Exception as exc:  # the container may be gone (auto-remove)
            self.errors.append(exc)
        if "ExitCode" not in state:
            code = event.get("Actor", {}).get("Attributes", {}).get("exitCode")
            if code is not None and str(code).lstrip("-").isdigit():
                state["ExitCode"] = int(code)
        stop = self._stop_reason(job_id, attempt)
        pressure = self._memory_pressure(job_id, attempt)
        kind = classify_exit(
            state, tail, self._patterns, stop_reason=stop, memory_pressure=pressure
        )
        if self._on_exit is not None:
            self._on_exit(
                {
                    "job_id": job_id,
                    "attempt": attempt,
                    "container": container_id,
                    "exit_code": state.get("ExitCode"),
                    "oom_killed": bool(state.get("OOMKilled")),
                    "stop_reason": None if stop is None else stop.value,
                    "memory_pressure": pressure,
                    "kind": kind.value,
                    "log_tail": tail[-2000:],
                }
            )
        return kind

    def _run(self) -> None:
        delay = self._backoff[0]
        while True:
            try:
                for event in self._stream:
                    if isinstance(event.get("time"), int):
                        self._last_time = event["time"]
                    self.handle(event)
                    delay = self._backoff[0]
            except Exception as exc:  # the stream was closed, or the daemon went away
                if self._stopping.is_set():
                    return
                self.errors.append(exc)
            # The stream ended without stop(): the daemon restarted or went away.
            while True:
                if self._stopping.wait(delay):
                    return
                delay = min(delay * 2, self._backoff[1])
                try:
                    self._stream = self._open()
                    self.reconcile()
                except Exception as exc:
                    self.errors.append(exc)
                    if self._stream is not None and hasattr(self._stream, "close"):
                        self._stream.close()
                    continue
                self.reconnects += 1
                break
