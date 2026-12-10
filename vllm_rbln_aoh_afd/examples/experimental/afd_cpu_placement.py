import os
import re
from contextlib import suppress
from pathlib import Path


def parse_cpu_mask(mask: str) -> list[int]:
    if not isinstance(mask, str) or not re.fullmatch(
        "[0-9]+(?:-[0-9]+)?(?:,[0-9]+(?:-[0-9]+)?)*", mask, flags=re.ASCII
    ):
        raise ValueError("CPU affinity must be a CPU list (e.g. 8-9,12)")
    result: set[int] = set()
    for part in mask.split(","):
        ends = part.split("-")
        (first, last) = (int(ends[0]), int(ends[-1]))
        if last < first or last > 65535:
            raise ValueError("invalid CPU range")
        result.update(range(first, last + 1))
    return sorted(result)


def thread_masks():
    masks = {}
    vanished = []
    for task in Path("/proc/self/task").iterdir():
        try:
            masks[task.name] = sorted(os.sched_getaffinity(int(task.name)))
        except ProcessLookupError:
            vanished.append(int(task.name))
    return {"thread_masks": masks, "vanished_tids": vanished}


def reconcile_affinity(cpus):
    before = thread_masks()
    for _ in range(3):
        for tid in thread_masks()["thread_masks"]:
            with suppress(ProcessLookupError):
                os.sched_setaffinity(int(tid), cpus)
        after = thread_masks()
        if after["thread_masks"] and all(
            set(mask) <= set(cpus) for mask in after["thread_masks"].values()
        ):
            return {"requested_cpus": cpus, "before": before, "after": after}
    raise RuntimeError("could not reconcile every live native thread's CPU affinity")
