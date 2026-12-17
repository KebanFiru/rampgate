"""Docker executor, exit classification, event watcher, container usage (docs/adapters.md)."""

from rampgate_docker.cgroup import LabelledContainerUsage, UsageUnavailable
from rampgate_docker.classify import DEFAULT_OOM_PATTERNS, classify_exit
from rampgate_docker.executor import (
    ATTEMPT_LABEL,
    JOB_LABEL,
    ContainerLike,
    ContainerSpec,
    DockerClientLike,
    DockerExecutor,
)
from rampgate_docker.mapper import ContainerUsageMapper, ProcessSample
from rampgate_docker.watcher import DockerEventWatcher

__version__ = "0.2.2"

__all__ = [
    "ATTEMPT_LABEL",
    "DEFAULT_OOM_PATTERNS",
    "JOB_LABEL",
    "ContainerLike",
    "ContainerSpec",
    "ContainerUsageMapper",
    "DockerClientLike",
    "DockerEventWatcher",
    "DockerExecutor",
    "LabelledContainerUsage",
    "ProcessSample",
    "UsageUnavailable",
    "classify_exit",
]
