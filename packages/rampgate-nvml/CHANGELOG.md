# Changelog — rampgate-nvml

## Unreleased

## 0.2.0 — 2026-11-21

### Added
- `NvmlProbe(alloc_granularity_mib=20.0)`: `devices()` sets each GPU's `alloc_granularity` (`q_d`) to 20 MiB of `vram` in the probe's unit (0 turns it off), from the PyTorch caching allocator's segment sizes. Not yet validated on real hardware; the docstring states its limits.

### Changed
- Requires `rampgate>=0.2,<0.3`.
- README rewritten for PyPI (what it is for, install, use, links to the docs site, the core package and the changelog).

## 0.1.0 — 2026-10-30

### Added
- `NvmlProbe.devices()` sets each GPU's `stable_min_usage` (the Rule S usage floor) to `stable_min_usage_mib` (default 256 MiB, in the probe's unit; 0 turns it off) (L6).
- `NvmlProbe`: GPUs as devices (`devices`), and `sample` → a `DeviceObserved` per GPU plus a `ProcessUsage` per process (compute, optionally graphics), in a configurable dimension and unit (L5).
- `pid_to_container_id` / `container_id_from_cgroup`: container id from `/proc/<pid>/cgroup`, cgroup v1 and v2, docker, containerd, CRI-O and podman, tested on fixtures (L5).
- Package skeleton (L0).
