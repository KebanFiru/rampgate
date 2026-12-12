"""Minimal reproduction: HostProbe.process_tree_usage() reports 0 cores for all
but one tree when called for several roots with the same probe instance.

Run:  python repro_multitree_cpu.py
"""

import subprocess
import sys
import time

from rampgate_psutil import HostProbe

SPIN = "import time\nt=time.time()\nwhile time.time()-t<12: sum(range(400000))\n"


def measure(n_children: int, probe_per_tree: bool) -> list[float]:
    procs = [subprocess.Popen([sys.executable, "-c", SPIN]) for _ in range(n_children)]
    try:
        if probe_per_tree:
            probes = [HostProbe("host", {"cpu": "cores"}) for _ in procs]
        else:
            one = HostProbe("host", {"cpu": "cores"})
            probes = [one] * len(procs)
        for pr, p in zip(probes, procs, strict=True):  # open each CPU window
            pr.process_tree_usage(p.pid)
        time.sleep(4.0)  # let them burn CPU
        pairs = zip(probes, procs, strict=True)
        return [pr.process_tree_usage(p.pid).usage["cpu"] for pr, p in pairs]
    finally:
        for p in procs:
            p.kill()
            p.wait()


print("rampgate_psutil:", __import__("rampgate_psutil").__version__)
print()
print("one shared probe, 1 tree :", [round(c, 2) for c in measure(1, False)])
shared3 = [round(c, 2) for c in measure(3, False)]
print("one shared probe, 3 trees:", shared3, " <-- expected ~[1,1,1]")
print("one probe per tree, 3    :", [round(c, 2) for c in measure(3, True)])
