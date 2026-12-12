# rampgate-psutil

Host RAM and CPU probe for [rampgate](https://pypi.org/project/rampgate/), an admission scheduler for jobs that ramp up their memory. It treats the host as a device: it reports total RAM and logical cores, used RAM and busy cores, and the usage of a process and its descendants, all through psutil.

## Install

```sh
pip install rampgate-psutil
```

Depends on `rampgate` and `psutil`.

## Usage

```python
from rampgate_psutil import HostProbe

probe = HostProbe("cpu", {"ram": "GiB", "cpu": "cores"})
engine.add_device(probe.device())           # capacity: total RAM, logical cores
engine.observe(probe.sample(t))             # DeviceObserved: total - available RAM, busy cores
usage = probe.process_tree_usage(pid)       # RSS sum and cores of pid and its descendants
```

## What to expect

- **The first CPU sample is 0.** CPU usage is measured between two calls, so the first sample of the host or of a process reports 0 cores.
- **Set a usage floor yourself if your jobs report no steps.** Unlike `rampgate-nvml`, this probe sets no Rule S floor (`Device.stable_min_usage`).
- **Report jobs before the device total.** To feed a job's usage together with the device sample, use `engine.observe_sample`. See [Integrating rampgate](https://kebanfiru.github.io/rampgate/integrating/#sampling).

Field-tested once on a CPU/RAM host with rampgate-psutil 0.2.0 ([field report](https://kebanfiru.github.io/rampgate/field-reports/2026-12-11-cpu-device-field-report/)); the two bugs it found (CPU read as 0 when one probe serves several process trees, and a host CPU window shared with every other psutil caller) are fixed in the unreleased version.

## Links

[Documentation](https://kebanfiru.github.io/rampgate/adapters/#rampgate-psutil) · [rampgate core](https://pypi.org/project/rampgate/) · [Source](https://github.com/KebanFiru/rampgate) · [Changelog](https://github.com/KebanFiru/rampgate/blob/main/packages/rampgate-psutil/CHANGELOG.md)

Apache-2.0.
