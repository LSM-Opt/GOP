import fcntl
import functools
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path

_state = threading.local()
_install_lock = threading.Lock()


def _configuration(slot_dir=None, slots=None):
    directory = slot_dir or os.environ.get("LONGBENCH_COMPILE_SLOT_DIR")
    if not directory:
        return None
    count = int(slots if slots is not None else os.environ.get("LONGBENCH_COMPILE_SLOTS", "2"))
    if count < 1:
        raise ValueError("LONGBENCH_COMPILE_SLOTS must be positive")
    return Path(directory).resolve(), count


@contextmanager
def compile_slot(slot_dir=None, slots=None):
    config = _configuration(slot_dir, slots)
    if config is None:
        yield None
        return
    directory, count = config
    key = (os.getpid(), str(directory), count)
    held = getattr(_state, "held", {})
    if key in held:
        yield held[key]
        return
    _state.held = held
    directory.mkdir(parents=True, exist_ok=True)
    descriptors = []
    acquired = None
    try:
        for index in range(count):
            descriptors.append(os.open(directory / f"slot-{index}.lock", os.O_CREAT | os.O_RDWR, 0o600))
        while acquired is None:
            for index, descriptor in enumerate(descriptors):
                try:
                    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                acquired = index
                break
            if acquired is None:
                time.sleep(0.1)
        held[key] = acquired
        yield acquired
    finally:
        if acquired is not None:
            held.pop(key, None)
            fcntl.flock(descriptors[acquired], fcntl.LOCK_UN)
        for descriptor in descriptors:
            os.close(descriptor)


def install():
    config = _configuration()
    if config is None:
        return False
    from torch._dynamo.output_graph import OutputGraph

    with _install_lock:
        original = OutputGraph.call_user_compiler
        if getattr(original, "_longbench_compile_guard", False):
            return True

        @functools.wraps(original)
        def guarded(*args, **kwargs):
            with compile_slot(*config):
                return original(*args, **kwargs)

        guarded._longbench_compile_guard = True
        OutputGraph.call_user_compiler = guarded
    return True
