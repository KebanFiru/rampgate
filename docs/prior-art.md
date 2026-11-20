# Prior art

rampgate builds on well-known ideas:

- **Limits learned from usage history:** Google's Autopilot and the Kubernetes Vertical Pod Autoscaler.
- **Reclaiming reserved but unused resources:** Borg.
- **Sharing GPUs between deep-learning jobs:** research systems such as Gandiva, Salus and AntMan.

Closest related work (short summaries):

- **CARMA** (arXiv 2508.19073): a collocation-aware GPU resource manager for deep-learning training. It combines pre-run memory estimators (including GPUMemNet) with a recovery mechanism that reruns OOM-crashed tasks on an exclusive GPU, and it treats a GPU as unavailable during a new task's warm-up. It is the closest related work.
- **xMem** (arXiv 2510.21048): estimates a training job's peak GPU memory before it runs.
- **GPUMemNet**: an ML-based estimator of GPU memory for training jobs, used in CARMA.

How rampgate differs (as shown by its own code and docs): it needs no pre-run estimator and no declared memory; it admits from observed usage and history; it learns from an OOM (Rule O) and retries in isolation; it requeues a preempted or OOM-killed job; with a runner that checkpoints, completed epochs are not lost. Limitation: it has been evaluated in simulation plus one real 6 GB GPU run ([Real hardware](real-run/assumptions.md)), not on a cluster trace.

Its contribution is the **combination** of serialized ramp-up (probation), observed-peak reservation and OOM feedback, packaged as a small **embeddable library** with zero runtime dependencies and a deterministic simulator. It is not a cluster manager and does not replace one. It decides only *when* a job may start on a device the caller already chose.
