# Changelog — rampgate-psutil

## Unreleased

## 0.2.0 — 2026-11-21

### Changed
- Requires `rampgate>=0.2,<0.3`.
- README rewritten for PyPI (what it is for, install, use, links to the docs site, the core package and the changelog).

## 0.1.0 — 2026-10-30

### Added
- `HostProbe`: the host as a device (`device`), its total usage (`sample` → `DeviceObserved`) and process-tree usage (`process_tree_usage` → `ProcessUsage`: RSS sum, CPU cores), with configurable dimension names and units (L5).
- Package skeleton (L0).
