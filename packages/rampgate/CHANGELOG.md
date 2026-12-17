# Changelog — rampgate

## Unreleased

## 0.2.2 — 2026-12-17

### Added
- Exit-storm hold, off by default: `Config.exit_storm_count`, `exit_storm_window_s` (30 s), `exit_storm_hold_s` (60 s). That many FAILURE/LOST exits of jobs rampgate did not ask to stop, within the window, hold admission until `exit_storm_hold_s` after the last one; re-queued LOST jobs wait instead of spending their retries. `Warn(ExitStorm)`, `ExitStormHold` explanation. State schema v9 (`State.unexpected_exits`, `State.storm_until`); v8 dumps load with no hold (field report 2026-12-13).

## 0.2.1 — 2026-12-12

### Added
- `Device` raises a `UserWarning` when `stable_min_usage` has more than one dimension: the floor is passed when usage exceeds any one of them (field report 2026-12-11, finding 4).

## 0.2.0 — 2026-11-21

### Changed
- **Breaking (state schema):** v7 adds `JobRuntime.admitted_foreign` (the device's foreign usage `F_d` recorded on `Start.foreign`; migration from v6: empty, no cap beyond `C`); v8 adds `Device.alloc_granularity` (migration from v7: off). Dumps of v6 and v7 load; a v8 dump does not load in 0.1.0.
- **Breaking (`Admission`):** `Admission.fits` receives the charge of a trusted estimate (see below) as `estimate` for trusted devices, not the raw estimate; a custom `Admission` that assumed the raw value must be adjusted.
- Rule V (vacate) considers only non-forced managed jobs: forced jobs (`force=True`, started without a capacity check by the user's choice) are left out of the device load, out of the "last non-stopping job is never vacated" count, and are never victims; their own `MarkStable` / `UpdateReservation` does not trigger Rule V. `Overcommitted` is unchanged and `force` still never skips Rule P (I18; the bug predates 0.2.0, the benchmark scenarios have no forced jobs).
- Simulator v2 (`rampgate.sim`): OOMs and their victims are decided by each process's true usage; sample noise only affects what rampgate observes (`JobObserved`, `DeviceObserved`). The victim is the process whose true usage increased the most in the tick (ties: job id), or, if none increased, the one that increased most recently. A plateau process never grows from noise and noise alone never causes an OOM. `max_overcommit` and utilization come from true usage. Simulations are not comparable one-to-one with 0.1.0 (the noise draws are unchanged).

### Added
- Sibling hold (I21): while a job of a template that OOMed has not measured its peak (the isolation flag is set until `MarkStable`, and until the estimator answers the template with a complete record), the other non-terminal jobs with the same level-0 fingerprint wait for it with the new explanation `WaitingForSibling(job_id)`, on any device; an isolated sibling with an older flag goes first, and the hold never closes a device under head-of-line blocking. The hold is released by the estimator's answer, not at a tick: `Snapshot.measured` (job, device pairs whose level-0 answer is a complete record) and `Snapshot.lower_bound`. The hold is recomputed after every `Start` within a tick, so two siblings are never started in one tick. A retry that ends without a record hands the measurement on; a preempted retry keeps it.
- `Device.alloc_granularity` (`q_d`, default off): the device's allocation granularity. The charge of a trusted estimate is `min(E × m + q_d, C_d − F_d)`; `q_d` is added once per trusted job and device, never to untrusted ones (docs/algorithm.md, Rule A). The benchmark's misspec family scenarios give their devices `q_d = 2 GiB` of `vram` (the block size they round to); every other scenario keeps 0.
- `WaitingForExclusiveDevice(device_id)` explanation (see the charge function under Fixed).
- Simulator near-miss metric (report only): `WorldStats.min_headroom`, `min_headroom_vram`, `near_miss_ticks` per device (true headroom `(C − true total) / C` before OOM resolution, once per tick) and `Report.min_headroom`, `min_headroom_vram`, `near_miss_ticks`, `vacate_stops` (`Stop(vacate=True)`, next to `vacated`); in `Report.metrics()` and in the benchmark's results rows and `results.md` for every row, baselines included.
- Invariants: I21 (sibling hold, judged within the tick), I22 (one charge function), I23 (the `Start` actions of one `decide` equal those of the sequential procedure), I18 (forced jobs and Rule V) and I15 (a candidate waiting for a sibling never closes a device under head-of-line blocking, as for isolation holders; checker and docs only), all checked by hypothesis (docs/invariants.md).

### Fixed
- Admission and accounting use one charge function (I22). A trusted candidate was admitted by comparing its raw estimate while the same job was charged `E × margin` right after its `Start`, so the last job admitted onto a device had no margin (found as a near miss: true sum 79.80 of 80 GiB). The charge is now `min(E × m + q_d, C_d − F_d)` for a trusted estimate (`m` = `trusted_margin` with `min_trusted_observations` observations, else `safety_margin`), `E` for an untrusted one; the fit check, the foreign-usage explanation, and the warming load all use it; `Warn(CapacityExceeded)` is unchanged (raw `E` against raw `C`, trusted jobs too). The cap `C_d − F_d` means a job that cannot share the device starts alone on an empty one and nothing joins it; while other managed jobs are there it waits with the new explanation `WaitingForExclusiveDevice(device_id)` (not a warning). I2 checks the charge for trusted estimates; I20 extended to capped jobs.
- Sibling hold released too early: it ended at the isolation retry's `MarkStable`, one tick before the retry's running record reached the estimator, so a sibling could be admitted on the old lower bound; it is now condition-based (see Added).
- Two siblings could be started in one tick: the sibling hold and the isolation holders were computed once before the admission loop (I21).

## 0.1.0 — 2026-10-30

### Fixed
- An isolation hold on a device takes precedence over head-of-line holds there: under `FifoPolicy(strict=True)` or `PriorityPolicy`, a job queued ahead of an isolation retry and kept out by its hold no longer closes the device for the holder (a mutual hold that left both PENDING forever). Found by hypothesis in CI after held-out evaluation 2; the benchmark's policies were not affected. New liveness invariant I20.

### Added
- `Engine.observe_sample(device_id, t, used_total, per_job)` and `JobSample`: one device sample applied atomically, the jobs' usage before the device total, so a growing job's growth is never counted as foreign (the L5 harness bug). `observe` documents the ordering requirement. A job absent from a sample keeps its last known usage (L6).
- `Config.missing_samples_warn` (default 5) and `Warn(JobNotObserved(job_id, attempt, device_id))`, edge-triggered, after that many consecutive device samples without the job (L6).
- Rule S usage floor: `Device.stable_min_usage` (default off). A job that never reported steps is not marked STABLE on a device before its usage there exceeded the floor; `max_warmup_s` does not override it, and `Warn(NoUsageObserved(job_id, attempt, device_id))` is raised at `max_warmup_s` instead. Crossing the floor starts the warm-up (`JobRuntime.floor_crossed_t`): `min_warmup_s`, the quiet window and `max_warmup_s` count from there, so a job that keeps growing after a long data-loading phase is STABLE at the crossing + `max_warmup_s` at the latest (L6).
- Simulator workloads take `reports_steps=False` (a process without a step counter).
- State schema v5: `Device.stable_min_usage`, `DeviceState.samples`, `JobRuntime.obs_sample` (migration from v4: floor off, no samples counted).
- State schema v6: `JobRuntime.floor_crossed_t` (migration from v5: unknown, so warm-up keeps counting from `warm_start`).
- Rule A: `Config.min_trusted_observations` (default 3). `trusted_margin` applies only when the level-0 key holds that many complete observations (`HistoryEntry.observation_count`, `EstimateResult.observations`, `Snapshot.observations`, `Start.observations`); with fewer, a trusted job counts with `safety_margin`. State schema v3 (migration from v2: no observations, i.e. `safety_margin`) (docs/algorithm.md).
- `Config.trusted_margin` (default 1.05): a trusted STARTING/WARMING job counts as `max(E × trusted_margin, usage)`; `safety_margin` (1.15) stays for reservations from one observation (docs/algorithm.md; changed after the first benchmark results).
- `Report.ooms_per_job`, `max_job_ooms`, `repeat_device_ooms`; `TimelineEntry.device` names the device of an OOM kill.
- `Report.first_contact_unknown` / `first_contact_hint`: first-contact means no observation-based estimate (no history record at any level, first attempt); a job admitted on its declared hint alone counts (the L4 gate clarification).
- `Warn(HintExceeded(job_id, attempt, device_id, hint, observed))`: edge-triggered, raised once per attempt when a running job's observed peak exceeds its declared hint, cleared when the attempt ends. Informational; admission ignores it (docs/concepts.md, I16).
- Simulator & benchmark (L4): `Report` (with first-contact OOMs), `run`, `quantile`/`summarize`, baselines `GreedyFree`, `DeclaredReservation`, `Serial` and the ablations as `Strategy` rows (`MAIN`, `ABLATIONS`, `WARM`), `Admission` / `PROBATION` / `measured_free`, `RejectedByAdmission`, executor ground truth (`WorldStats`: lost work, usage integrals, overcommit, timeline), `ckpt_save_s`, foreign-load schedules, `SimJob.after`. `Resources` arithmetic skips re-validation (about 3x faster simulations, identical results).
- Package skeleton (L0).
- `Resources`: immutable non-negative resource vector with `+`, `-` (raises on underflow, eps-snapping), `sub(clamp=True)`, `scale`, `max`, `min`, `fits_in`, `exceeds`, `is_zero`, JSON round-trip; `KiB`/`MiB`/`GiB`/`TiB` constants (L0).
- `Config` with every docs/algorithm.md threshold, plus `max_lost_retries` and `foreign_tolerance` (L1).
- Model: `Device`, `Job`, `JobState`, `ExitKind`, `StopReason`, and the immutable reducer `State` / `JobRuntime` / `DeviceState` (L1).
- Events (docs/concepts.md) including `JobExited.oom_dims` and an optional `JobObserved.attempt` (L1).
- Actions (docs/concepts.md) with deterministic `action_id`; `Start.admitted_free`, `UncleanStop`, `EXCEEDS_DEVICE_CAPACITY`, `LOST_RETRIES_EXHAUSTED` (L1).
- Pure `reduce(state, message, config)`: the full lifecycle, Rule S helpers (`is_stable`, `is_peak_growth`), steps baselining, monotone reservations, Rule O with `admitted_free`, LOST handling, the STOPPING exit table, stale/duplicate/out-of-order handling with `ignored_events`, the action outbox, and `drain` (L1).
- `decide(snapshot, now, config, policy) -> Decision`: Rules P and A (compared directly against capacity), gang all-or-nothing, per-device head-of-line blocking, start timeouts (`Start.issued_at`), `Stop` emission, `MarkStable`, warnings with dedup (`CapacityExceeded`, `Overcommitted`, `ForeignUsageHigh`, `QueueStopped`), `GroupCompleted`, and explanations for every waiting job (L2).
- Explanations: `WaitingForWarmup`, `InsufficientResources`, `GroupBarrier`, `EnginePaused`, `UnknownEstimateBlocked`, `GangPartiallyBlocked`, `DeviceHeldFor`, `AwaitingResume` (L2).
- Policies: `StagePolicy` (backfill, `STOP_QUEUE`), `FifoPolicy`, `PriorityPolicy` (aging, blocking), `BasePolicy` (L2).
- Estimators: `HistoryEstimator`, `InMemoryHistoryStore`, `NullEstimator`, `StaticEstimator`, `resolve_estimates`, `apply_history` (L2).
- Rule S epoch gate (`JobObserved.epoch`, `Config.stable_requires_epoch`); `JobSubmitted.t` for aging (L2).
- `rampgate.sim`: workloads (`RampPlateau`, `StepProfile`, `Spiky`, `EpochEval`), `SimExecutor` with the OOM model, `Scenario` and `simulate` (L2).

- `Engine` (L3): the docs/concepts.md API, `tick` with estimator I/O, `apply`, `unreconciled()`, versioned `dump`/`load` (L3).
- `dump_state` / `load_state`: lossless, allowlisted, versioned JSON for the whole state, with a migration table and `UnsupportedSchema` (L3).
- `InMemoryHistoryStore.to_json` / `from_json`; `simulate(..., restart_at=...)` runs through the Engine and can restart mid-run (L3).
- `Start.estimate`; `unknown_min_free` as a fraction of capacity (default 10 %); edge-triggered warnings with `WarnCleared`; `BlockedByForeignUsage` (L2 follow-up).

- `Engine.confirm`, `Config.reconcile_grace_s` and the edge-triggered `Warn(Unreconciled)`; `HistoryRecord.record_id` and idempotent `HistoryStore.put`; `simulate(restart_at=[...], downtime=[...])` (L3 follow-up).

### Changed
- **Breaking (`HistoryStore` protocol):** `get` returns `HistoryEntry(complete, lower_bound)`; stores keep each record's `lower_bound` flag and an arrival order (bumped only when a put changes a record). A lower bound counts only if it is newer than the newest complete record of its key; if it exceeds the complete value, the estimate is untrusted. `LOWER_BOUND_SUFFIX` is gone. `InMemoryHistoryStore` JSON has a new format; the old one still loads (docs/estimators.md).
- An estimate is trusted only if its level-0 key has a complete observation (`peak` or `running` record); OOM/stop lower bounds alone give the same value, untrusted (`EstimateResult.complete`). `HistoryEstimator` stores lower bounds under `key + LOWER_BOUND_SUFFIX`; Rule H running records are written with `lower_bound=False` (docs/algorithm.md, docs/estimators.md; changed after the first benchmark results).
- Rule P applies only to jobs without a trusted estimate (`Config.probation = "untrusted_only"`, default; `"all"` keeps the old behavior). An estimate is trusted when the estimator answered from the most specific fingerprint level (`EstimateResult(value, level)`, level 0) and the job has not OOMed. A trusted warming job takes no probation slot and counts as `max(E × safety_margin, usage)`; an untrusted one as `max(E, usage)`. `Start.trusted`, `JobRuntime.trusted`; `Estimator.estimate` returns `EstimateResult`; `Snapshot.trusted`. A job marked STABLE keeps its probation slot until the next tick (`MarkStable.issued_at`, `JobRuntime.stable_at`), so a sibling sees its running history record first (L4).
- Rule H also writes a `running` history record (lower bound) when a job becomes STABLE, and rewrites it with the same `record_id` when its reservation grows. `HistoryStore.put` max-merges by `record_id` (idempotent and order-independent); `InMemoryHistoryStore` keeps the merged value per record and still reads the L3 JSON format (L4).
- Rule O uses the room the device had left at OOM time (`C − F − Σ neighbours' usage`, max over `foreign_window_s`) instead of `admitted_free`, both for the lower bound and for `Fail(EXCEEDS_DEVICE_CAPACITY)`. A STABLE job that spikes next to a later neighbour now retries with growth instead of failing. `JobRuntime.usage_samples` keeps the window; state schema v2, with a migration from v1 (L4).
- `Fail(EXCEEDS_DEVICE_CAPACITY)` is decided from evidence only: the job OOMed while it had effectively the whole device free (L3 follow-up).
- Only observations naming the current attempt reconcile a job after a load (L3 follow-up).
- Unknown-estimate jobs use Rule A's direct comparison against `unknown_min_free` and are refused on overcommitted devices (L2 follow-up).
- `CapacityExceeded`, `Overcommitted` and `ForeignUsageHigh` are edge-triggered; `ForeignUsageHigh` is keyed by device and lists the blocked jobs (L2 follow-up).
- `max_lost_retries` now counts retries, like `max_oom_retries` (fails on the 4th consecutive LOST by default) (L2).
- `DeviceRemoved` of an already removed device is ignored as a duplicate (L2).
