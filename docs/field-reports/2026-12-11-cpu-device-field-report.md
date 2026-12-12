# Field report: rampgate 0.2.0 on a CPU/RAM device with containerised jobs

Date: 2026-12-11. rampgate 0.2.0, rampgate-psutil 0.2.0, Python 3.14, Fedora 43,
cgroup v2, 16 logical cores / 15.2 GiB RAM, rootful Docker.

Context: a batch of ~110 independent jobs on a single shared host. Each job is a
**host process** that does a short CPU-bound warm-up and then repeatedly launches
**Docker containers** that do the heavy work. The host is shared with an unrelated
workload, so admission has to account for foreign usage. This is the "CPU devices"
case the README lists as not yet tested, so these are first-contact findings.

What worked, unchanged, first try: probation serialised the first untrusted job,
the remaining jobs of the same fingerprint started together once history existed,
`HistoryEstimator` + `InMemoryHistoryStore.to_json()` gave durable per-fingerprint
peaks, and `ProbationAdmission(vacate=False)` was exactly the knob needed for jobs
that cannot checkpoint. `Config(stable_requires_epoch=False, stable_min_steps=0)`
plus `Device.stable_min_usage` made Rule S usable without step reporting.

## Bug 1 — `HostProbe.process_tree_usage()` zeroes other trees' CPU

**Severity: high for any multi-job host device.** CPU is reported as 0 cores for
every tree except the one most recently sampled, so observed peaks carry no CPU
dimension at all and admission over-commits the host.

Cause, in `rampgate_psutil/__init__.py`:

```python
# Forget processes that are gone, so a reused pid starts a fresh CPU window.
for gone in set(self._procs) - seen - {pid}:
    del self._procs[gone]
```

`seen` holds only the pids of **this** call's tree. When the same probe instance is
used for several roots, each call deletes the cached `psutil.Process` objects of all
the other trees. The next call for those trees recreates the objects, and
`cpu_percent(interval=None)` returns `0.0` on a fresh object. With N concurrent
trees sampled in a loop, every tree reads 0 forever. RSS is unaffected.

Reproduction: `docs/field-reports/repro_multitree_cpu.py`. Measured here:

```
one shared probe, 1 tree : [0.76]
one shared probe, 3 trees: [0, 0, 0]     <-- expected ~[1, 1, 1]
one probe per tree, 3    : [0.72, 0.63, 0.81]
```

It also showed up end to end before it was isolated: in a 4-job run the single job
that ran alone under probation measured 0.99 cores over 13 samples, while the three
that ran concurrently afterwards measured 0.00 cores over 12 samples each, and the
history store learned RAM-only peaks for them.

Suggested fix: scope the eviction to pids this probe has seen for that root, e.g.
keep `dict[int, dict[int, psutil.Process]]` keyed by root pid, or drop the eviction
and prune only entries whose `is_running()` is false. A note in `docs/adapters.md`
that one instance per tree is required would be enough as an interim measure.

Workaround used: a local tree-usage helper with a per-job cache. Note that creating
one `HostProbe` per tree is **not** a clean workaround either — the constructor
calls `psutil.cpu_percent(interval=None)`, which resets psutil's module-level
window and so perturbs the device-total CPU reading taken by the device probe.

## Bug 2 (or docs gap) — host probe cannot see containerised job usage

`process_tree_usage()` walks `children(recursive=True)`. When a job's real work
runs in a container, those processes are children of the containerd shim, not of
the job's `docker run` client, so the job's usage is massively under-reported while
`sample()` (host-wide `total - available`) still sees it. rampgate then infers the
difference as foreign usage and stops admitting.

Measured, 4 jobs whose containers were doing the work:

```
process_tree_usage() sum : 1.27 GiB, 0.00 cores
docker stats reality     : ~7.4 GiB, ~13.8 cores
```

`rampgate-docker`'s `ContainerUsageMapper` does not cover this shape either, since
the containers are created by the job itself rather than by `DockerExecutor`, so
rampgate never learns their ids.

Workaround used: label each container (`--label rampgate_job=<job id>`), list them
with `docker ps --no-trunc`, and read `memory.current` and `cpu.stat`'s `usage_usec`
from `/sys/fs/cgroup/system.slice/docker-<full id>.scope`, adding that to the host
tree usage. This is ~40 lines and worked first try; `memory.current` agreed with
`docker stats`. It may be worth shipping as an adapter — "job launches its own
containers" seems a common shape for batch pipelines.

## Finding 3 — two-phase jobs: Rule S marks stable before the phase change

**Not a bug — a configuration trap, reported because it cost a near-OOM and the
docs give no guidance for it.**

The jobs here have two resource phases: a host-side CPU warm-up (~0.9 GiB, ~1.9
cores) followed by the real work in a container (~2.4 GiB total). With
`Device.stable_min_usage` set at 0.25 GiB, the warm-up phase is already above the
floor, so Rule S saw quiet memory and marked the first job STABLE while it was
still in phase one. The history store learned
`{"cpu": 1.97, "ram": 0.89}` — the phase-one peak.

rampgate then correctly admitted 6 more jobs against that estimate. Had they all
reached phase two, the demand would have been 7 × 2.4 ≈ 17 GiB against a 15.2 GiB
device. With `vacate=False` (needed here, since these jobs cannot checkpoint)
rampgate could not have made room, so the outcome would have been an OOM that
costs hours of work rather than a requeue.

Caught by reading the run log ~3 minutes in, before any job reached phase two.
Fixed by setting the floor to a level only reachable in phase two
(`stable_min_usage = ram 1.3 GiB, cpu 1.5`) and widening the warm-up window
(`min_warmup_s` 45→120, `stable_window_s` 90→120, `max_warmup_s` 1800→7200), so a
fingerprint's first job cannot be called stable before the phase change and the
learned peak covers the expensive phase. The poisoned history file had to be
discarded as well — keeping it would have reproduced the same under-estimate on
restart.

Why this seems worth addressing in the library rather than only in the caller:

- Growth is handled (reservations grow with the peak) but growth *after*
  admission cannot be undone when `vacate=False`, so an under-learned first
  observation is unusually costly in exactly the configuration that needs
  `vacate=False`. The two features interact in a way nothing warns about.
- `stable_min_usage` currently reads like a "don't mark a job stable at zero"
  guard (that is how `rampgate-nvml`'s 256 MiB default is described). Its second,
  sharper role — "don't mark a job stable before it reaches its expensive phase"
  — is not documented, and the right value depends on the *later* phase, which a
  caller only learns by measuring.
- A possible library-side option: a warning when a job's observed usage grows
  beyond `safety_margin ×` its own reservation shortly after being marked stable,
  which is the signature of a phase change learned too early.

Suggested minimum: a paragraph in `docs/algorithm.md` or `docs/estimators.md` on
multi-phase jobs, noting that the first observation sets the estimate for the
whole fingerprint and that `stable_min_usage` must be chosen from the most
expensive phase.

## Finding 4 — a multi-dimension `stable_min_usage` is as loose as its easiest dimension

Following Finding 3 I set the floor to `Resources(ram=1.3, cpu=1.5)`, expecting a
job to need both. It did not work: the first job was again marked STABLE in phase
one and the history learned `ram 0.886 GiB`.

`stability.py`:

```python
if not any(peak[dim] > value for dim, value in floor.items()):
```

The floor is satisfied when **any** dimension is exceeded, so a multi-dimension
floor is effectively its *easiest* dimension. The phase-one warm-up used 1.87–1.97
cores, cleared `cpu=1.5` immediately, and the `ram=1.3` condition never applied.

The behaviour is stated in `stability.py`'s own docstring ("in any of its
dimensions"), but `docs/concepts.md` and `docs/algorithm.md` both describe the
floor in the singular ("its usage there has exceeded the floor") and give
single-dimension examples only, so a reader who sets two dimensions will likely
expect a conjunction. `rampgate-nvml`'s 256 MiB default is single-dimension, which
hides the issue for the GPU path.

Fixed by using a single dimension: `Resources(ram=1.3)`. Then the first job
crossed the floor only in phase two and the history learned the right peak:

| attempt | floor | when marked STABLE | learned peak |
|---|---|---|---|
| 1 | `ram=0.25` | phase one | ram 0.893 GiB |
| 2 | `ram=1.3, cpu=1.5` | phase one (cpu cleared it) | ram 0.886 GiB |
| 3 | `ram=1.3` | phase two | **ram 1.900 GiB**, cpu 1.997 |

With the correct peak, admission behaved exactly as intended: 6 jobs admitted
(6 × 1.90 × 1.15 = 13.1 GiB against a 15.2 GiB device), 100 held PENDING.

Suggested: say "in any dimension" in `docs/concepts.md` and
`docs/algorithm.md#rule-s-stability`, or consider making a multi-dimension floor a
conjunction, which seems closer to what the name suggests. Either way, a
`Warn` when a floor has more than one dimension would have saved a cycle here.

## Smaller notes

- `engine.dump()` already returns JSON-ready data; passing it through
  `serialization.to_data()` raises `TypeError: cannot serialize list`. Easy to trip
  over after reading the docker example, which calls `to_data` on actions and
  events. One line in `docs/reconciliation.md` would prevent it.
- `DeviceObserved`'s field is `used_total`; `docs/adapters.md` shows
  `obs = probe.sample(t)` without naming the field, and `.usage` is the natural
  guess given `ProcessUsage.usage`.

## Resolution (after 0.2.0, unreleased)

Each finding was first reproduced by a test or script, then fixed. The fixes are
checked by those reproductions and the test suites, not by a rerun of the
workload above.

| finding | reproduced by | resolution |
|---|---|---|
| Bug 1: one `HostProbe` zeroes other trees' CPU | `repro_multitree_cpu.py` (`[0, 0, 0]`); `test_one_probe_serves_several_trees` | Fixed in `rampgate-psutil`: CPU windows cached per root pid, finished roots pruned. After the fix the script read `[0.73, 0.92, 0.93]` for three trees on one probe. |
| Bug 1, note: constructor resets psutil's global CPU window | `test_host_cpu_window_is_per_probe` | Fixed: each `HostProbe` keeps its own host CPU window (`psutil.cpu_times` deltas). |
| Bug 2: containers started by the job are invisible | `test_host_probe_misses_a_job_started_container` (Docker) | Added `rampgate_docker.LabelledContainerUsage`: per-label memory and CPU from cgroup v2, any cgroup driver ([Adapters](../adapters.md#rampgate-docker)). |
| Finding 3: two-phase job marked STABLE in phase one | `test_a_floor_below_phase_one_marks_the_job_stable_before_the_phase_change` | Documented as designed, with guidance: [jobs with several phases](../algorithm.md#rule-s-stability). No library warning yet for growth soon after STABLE. |
| Finding 4: a multi-dimension floor is passed by any dimension | `test_a_two_dimension_floor_is_passed_by_its_easiest_dimension` | Behaviour kept and documented; a `Device` with a floor in more than one dimension now raises a `UserWarning`. |
| Smaller notes | — | `docs/reconciliation.md`: `engine.dump()` goes to `json.dump` as is; `docs/adapters.md`: `obs.used_total`, `usage.usage`. |
