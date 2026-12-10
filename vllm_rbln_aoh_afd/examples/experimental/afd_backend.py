import time
from types import SimpleNamespace
from unittest.mock import patch

import torch
from afd_cpu_router import CPURoutedFFN, CPUSelectedRouter, capture_cpu_routed_ffn


class LocalBackend:
    def __init__(self, profile, warmup):
        self.profile = profile
        self.workload_warmup = warmup
        self.graphs = {}
        self.router_bindings = {}
        self.ffn_runtimes = []
        self.cold_tasks = []
        self.raw_compile = torch.compile
        self.coordinator = SimpleNamespace(failed=False, retained=[])

    def validate_device_mapping(self):
        import os

        if os.environ.get("RBLN_DEVICES") != ",".join(
            map(str, self.profile.visible_devices)
        ):
            raise ValueError("device mapping differs from profile")
        return 4, list(map(str, self.profile.attention_devices))

    def prepare_layers(self, layers, options):
        if len(layers) != 24:
            raise ValueError("expected 24 decoder layers")
        self.layers, self.options = layers, options.copy()

    def compile(self):
        from rebel.async_runtime import AsyncRuntime
        from rebel.compile_context import CompileContext
        from rebel.runtime_base import RuntimeBase
        from rebel.sync_runtime import DynamoRuntime

        original = RuntimeBase.__init__

        def grouped_init(runtime, *args, **kwargs):
            kwargs["device"] = self.profile.ffn_devices
            original(runtime, *args, **kwargs)
            runtime.num_threads = runtime.cpu_threads = 1
            if list(runtime.user_devices) != self.profile.ffn_devices:
                raise RuntimeError("FFN device mapping changed")
            self.ffn_runtimes.append(runtime)

        def async_init(runtime, *args, **kwargs):
            runtime._use_compiler_output_ptr = kwargs.pop(
                "use_compiler_output_ptr", False
            )
            kwargs.update(tensor_type="pt", non_blocking_mode=True, parallel=1)
            RuntimeBase.__init__(runtime, *args, **kwargs)
            runtime._await = runtime._handle[runtime._symbol_name + "_await"]

        def cold_async(runtime, *args, out=None, **kwargs):
            if out is not None:
                raise ValueError("async runtime has no output reuse API")
            task = AsyncRuntime.run(runtime, *args, **kwargs)
            start = time.monotonic()
            try:
                result = task.wait(timeout=30)
                if time.monotonic() - start >= 30:
                    raise TimeoutError("cold async deadline")
                return result if isinstance(result, list) else [result]
            except BaseException:
                self.cold_tasks.append((task, args))
                self.coordinator.retained.append((task, args))
                self.coordinator.failed = True
                raise

        with (
            torch.inference_mode(),
            patch.object(RuntimeBase, "__init__", grouped_init),
        ):
            for index, layer in enumerate(self.layers):
                context = CompileContext(use_weight_sharing=True)
                module = CPURoutedFFN(layer.mlp).eval()
                router = CPUSelectedRouter(layer.mlp)
                for bucket, rows in enumerate(self.profile.ffn_rows):
                    options = self.options | dict(
                        compile_context=context, tensor_parallel_size=4
                    )
                    options.pop("cache_dir", None)
                    hidden = self.workload_warmup.make_input(index, rows)
                    tag = torch.zeros(
                        index * len(self.profile.ffn_rows) + bucket + 1,
                        dtype=torch.bfloat16,
                    )
                    with torch._dynamo.config.patch(error_on_recompile=False):
                        compiled = self.raw_compile(
                            module, backend="rbln", options=options, dynamic=False
                        )
                        with (
                            patch.object(DynamoRuntime, "__init__", async_init),
                            patch.object(DynamoRuntime, "run", cold_async),
                        ):
                            adapter, _ = capture_cpu_routed_ffn(
                                compiled, hidden, tag, router
                            )
                        self.router_bindings[index, rows] = adapter
                        self.graphs[index, rows] = adapter.runtime
                print(f"FFN ready: layer={index}", flush=True)
        if len(self.ffn_runtimes) != 24 * len(self.profile.ffn_rows):
            raise RuntimeError("FFN runtime count mismatch")

    def shutdown(self):
        for task, _ in tuple(self.cold_tasks):
            task.wait(timeout=30)
        self.cold_tasks.clear()
