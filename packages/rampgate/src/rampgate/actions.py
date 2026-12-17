"""Output actions (docs/concepts.md), each with a deterministic ``action_id``."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum, StrEnum
from typing import Any, TypeAlias

from rampgate.model import DeviceId, GroupId, JobId, StopReason, frozen_map
from rampgate.resources import Resources

__all__ = [
    "Action",
    "CapacityExceeded",
    "ExitStorm",
    "Fail",
    "FailReason",
    "ForeignUsageHigh",
    "GroupCompleted",
    "GroupOutcome",
    "HintExceeded",
    "JobNotObserved",
    "MarkStable",
    "NoUsageObserved",
    "Overcommitted",
    "QueueStopped",
    "Requeue",
    "RequeueReason",
    "Start",
    "Stop",
    "UncleanStop",
    "Unreconciled",
    "UpdateReservation",
    "Warn",
    "WarnCleared",
    "WarningKind",
    "canonical",
    "is_edge_triggered",
    "key_id",
    "warning_key",
]


class RequeueReason(StrEnum):
    OOM = "OOM"
    START_TIMEOUT = "START_TIMEOUT"
    LOST = "LOST"
    VACATED = "VACATED"  # Rule V: stopped to relieve an overloaded device, back to PENDING


class FailReason(StrEnum):
    OOM_RETRIES_EXHAUSTED = "OOM_RETRIES_EXHAUSTED"
    LOST_RETRIES_EXHAUSTED = "LOST_RETRIES_EXHAUSTED"
    EXCEEDS_DEVICE_CAPACITY = "EXCEEDS_DEVICE_CAPACITY"
    EXITED_FAILURE = "EXITED_FAILURE"


class GroupOutcome(StrEnum):
    OK = "OK"
    HAD_FAILURES = "HAD_FAILURES"


def canonical(value: Any) -> Any:
    """Convert a value made of dataclasses, enums, mappings and Resources into plain JSON data."""
    if isinstance(value, Resources):
        return {"__resources__": value.to_json()}
    if isinstance(value, Enum):
        return value.value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            "__type__": type(value).__name__,
            **{f.name: canonical(getattr(value, f.name)) for f in dataclasses.fields(value)},
        }
    if isinstance(value, Mapping):
        return {str(k): canonical(v) for k, v in sorted(value.items())}
    if isinstance(value, tuple | list):
        return [canonical(v) for v in value]
    if isinstance(value, frozenset):
        return sorted(canonical(v) for v in value)
    if value is None or isinstance(value, bool | int | float | str):
        return value
    raise TypeError(f"cannot canonicalize {type(value).__name__}")


class _ActionMixin:
    __slots__ = ()

    @property
    def action_id(self) -> str:
        """Hash of the action's type and content (which includes the attempt, where relevant)."""
        blob = json.dumps(canonical(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()[:32]


@dataclass(frozen=True, slots=True)
class Start(_ActionMixin):
    job_id: JobId
    attempt: int
    placement: tuple[DeviceId, ...]
    resume: bool
    admitted_free: Mapping[DeviceId, Resources]
    issued_at: float
    estimate: Mapping[DeviceId, Resources | None] = field(default_factory=frozen_map)
    trusted: frozenset[DeviceId] = frozenset()
    # Per trusted device: complete observations behind the estimate (rule A, docs/algorithm.md).
    observations: Mapping[DeviceId, int] = field(default_factory=frozen_map)
    # Per trusted device: the foreign usage ``F_d`` at admission, which caps the charge for the
    # attempt (docs/algorithm.md, Rule A).
    foreign: Mapping[DeviceId, Resources] = field(default_factory=frozen_map)


@dataclass(frozen=True, slots=True)
class Stop(_ActionMixin):
    job_id: JobId
    attempt: int
    reason: StopReason
    grace_s: float
    # Rule V (docs/algorithm.md): stopped by rampgate itself; the job returns to PENDING after exit.
    vacate: bool = False


@dataclass(frozen=True, slots=True)
class MarkStable(_ActionMixin):
    job_id: JobId
    attempt: int
    reservation: Mapping[DeviceId, Resources]
    issued_at: float | None = None  # decide's ``now``; the probation slot is kept until then


@dataclass(frozen=True, slots=True)
class UpdateReservation(_ActionMixin):
    job_id: JobId
    attempt: int
    reservation: Mapping[DeviceId, Resources]


@dataclass(frozen=True, slots=True)
class Requeue(_ActionMixin):
    job_id: JobId
    next_attempt: int
    new_estimate: Mapping[DeviceId, Resources | None]
    reason: RequeueReason


@dataclass(frozen=True, slots=True)
class Fail(_ActionMixin):
    job_id: JobId
    attempt: int
    reason: FailReason


@dataclass(frozen=True, slots=True)
class GroupCompleted(_ActionMixin):
    group: GroupId
    outcome: GroupOutcome


@dataclass(frozen=True, slots=True)
class CapacityExceeded:
    """A candidate's estimate exceeds the device's capacity: it can never fit there."""

    group: GroupId | None
    device_id: DeviceId
    estimated: Resources
    available: Resources
    job_id: JobId


@dataclass(frozen=True, slots=True)
class HintExceeded:
    """A running job's observed peak exceeds its declared hint (informational, per attempt)."""

    job_id: JobId
    attempt: int
    device_id: DeviceId
    hint: Resources
    observed: Resources


@dataclass(frozen=True, slots=True)
class NoUsageObserved:
    """A WARMING job that reports no steps reached ``max_warmup_s`` without its usage on
    the device ever exceeding the device's ``stable_min_usage``: Rule S keeps it WARMING."""

    job_id: JobId
    attempt: int
    device_id: DeviceId


@dataclass(frozen=True, slots=True)
class JobNotObserved:
    """A running job has not been observed on a device for ``missing_samples_warn``
    consecutive device samples (its last known usage is still used)."""

    job_id: JobId
    attempt: int
    device_id: DeviceId


@dataclass(frozen=True, slots=True)
class Overcommitted:
    """``sum(R) > C - F`` on a device; ``capacity`` is ``C - F``."""

    device_id: DeviceId
    reserved: Resources
    capacity: Resources


@dataclass(frozen=True, slots=True)
class ForeignUsageHigh:
    """Foreign usage keeps candidates from fitting on a device; they are listed when raised."""

    device_id: DeviceId
    foreign: Resources
    blocked_job_ids: tuple[JobId, ...]


@dataclass(frozen=True, slots=True)
class UncleanStop:
    """A stopped job exited non-zero: work since its last checkpoint may be lost."""

    job_id: JobId
    attempt: int


@dataclass(frozen=True, slots=True)
class Unreconciled:
    """After a restart, nobody reported on this running job within ``reconcile_grace_s``."""

    job_id: JobId
    attempt: int


@dataclass(frozen=True, slots=True)
class QueueStopped:
    """A job of a STOP_QUEUE group failed; reducing this warning pauses the engine."""

    group: GroupId
    job_id: JobId


@dataclass(frozen=True, slots=True)
class ExitStorm:
    """``exits`` unexpected exits within ``Config.exit_storm_window_s``: admission is held
    until ``until`` (``Config.exit_storm_count``). Edge-triggered: cleared when the hold ends."""

    exits: int
    until: float


WarningKind: TypeAlias = (
    CapacityExceeded
    | Overcommitted
    | ForeignUsageHigh
    | UncleanStop
    | QueueStopped
    | Unreconciled
    | HintExceeded
    | NoUsageObserved
    | JobNotObserved
    | ExitStorm
)


EDGE_TRIGGERED: tuple[type, ...] = (
    CapacityExceeded,
    Overcommitted,
    ForeignUsageHigh,
    Unreconciled,
    HintExceeded,
    NoUsageObserved,
    JobNotObserved,
    ExitStorm,
)


def warning_key(w: WarningKind) -> tuple[str, tuple[str, ...]]:
    """``(kind, key)`` of a warning (docs/concepts.md warning table)."""
    kind = type(w).__name__
    match w:
        case CapacityExceeded():
            return kind, (w.job_id, w.device_id)
        case Overcommitted() | ForeignUsageHigh():
            return kind, (w.device_id,)
        case Unreconciled():
            return kind, (w.job_id,)
        case UncleanStop():
            return kind, (w.job_id, str(w.attempt))
        case HintExceeded() | NoUsageObserved() | JobNotObserved():
            return kind, (w.job_id, str(w.attempt), w.device_id)
        case QueueStopped():
            return kind, (w.group, w.job_id)
        case ExitStorm():
            return kind, ()


def key_id(kind: str, key: tuple[str, ...]) -> str:
    """A single string for a ``(kind, key)`` pair, used as a mapping key in the state."""
    return json.dumps([kind, *key], separators=(",", ":"))


def is_edge_triggered(w: WarningKind) -> bool:
    return isinstance(w, EDGE_TRIGGERED)


@dataclass(frozen=True, slots=True)
class Warn(_ActionMixin):
    warning: WarningKind


@dataclass(frozen=True, slots=True)
class WarnCleared(_ActionMixin):
    """The condition of an edge-triggered warning no longer holds."""

    kind: str
    key: tuple[str, ...]


Action: TypeAlias = (
    Start
    | Stop
    | MarkStable
    | UpdateReservation
    | Requeue
    | Fail
    | GroupCompleted
    | Warn
    | WarnCleared
)
