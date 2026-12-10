from functools import wraps


def install_runtime_controls():
    import torch
    from rebel.sync_runtime import DynamoRuntime

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    original = DynamoRuntime.run
    if getattr(original, "_afd_threads", False):
        return

    @wraps(original)
    def run(runtime, *args, **kwargs):
        runtime.num_threads = runtime.cpu_threads = 1
        return original(runtime, *args, **kwargs)

    run._afd_threads = True
    DynamoRuntime.run = run
