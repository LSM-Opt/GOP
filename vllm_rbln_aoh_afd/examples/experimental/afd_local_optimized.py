import os
from contextlib import contextmanager
from unittest.mock import patch

import torch
from afd_attention_direct_runtime import capture_attention
from afd_backend import LocalBackend

from vllm_rbln.experimental.afd.local_fast import FastCoordinator, FixedLocalPipeline
from vllm_rbln.experimental.afd.local_router import RouterWorker


@contextmanager
def capture_graphs(backend):
    original = torch.compile

    def compile_model(model=None, *args, **kwargs):
        compiled = original(model, *args, **kwargs)
        if kwargs.get("backend") != "rbln" or type(model).__name__ not in (
            "FirstLayerAttention",
            "ContinuationAttention",
        ):
            return compiled
        adapter = None

        def invoke(*arguments):
            nonlocal adapter
            decode = tuple(arguments[1].shape) == (
                backend.profile.microbatch_size,
                1,
                2048,
            )
            if not decode:
                return compiled(*arguments)
            if backend.serving or adapter is not None:
                raise RuntimeError("decode must use its bound runtime")
            layer = arguments[-1].numel() - 25
            adapter, output = capture_attention(
                compiled,
                arguments,
                layer,
                batch_size=backend.profile.microbatch_size,
                max_model_len=4096,
                kv_blocks=backend.profile.kv_blocks,
                max_microbatches=backend.profile.pipeline_depth,
            )
            backend.adapters[layer] = adapter
            return output

        def bind(arguments):
            if adapter is None:
                raise RuntimeError("Attention has not been captured")
            adapter.bind_arguments(arguments)

        invoke.bind_input_arguments = bind
        return invoke

    with patch.object(torch, "compile", compile_model):
        yield


class OptimizedBackend(LocalBackend):
    def __init__(self, profile, warmup):
        super().__init__(profile, warmup)
        self.router_worker = None
        self.serving = False
        self.coordinator = FastCoordinator(self)
        self.client_type = self.coordinator.endpoint_type()
        self.adapters = {}
        self.prefill_slots = [
            torch.empty(max(profile.ffn_rows), 2048, dtype=torch.bfloat16)
            for _ in range(profile.pipeline_depth)
        ]
        from rebel.async_runtime import AsyncRuntime

        self.async_run = AsyncRuntime.run

    def compile(self):
        super().compile()
        self.router_worker = RouterWorker(
            capacity=self.profile.pipeline_depth,
            initializer=lambda: torch.set_num_threads(1),
            context=torch.inference_mode,
        )

    def shutdown(self):
        if self.router_worker is not None:
            self.router_worker.close()
        super().shutdown()

    def pipeline_factory(self, **kwargs):
        return FixedLocalPipeline(backend=self, **kwargs)

    def begin_phase(self, phase):
        if phase == "decode":
            os.environ["RBLN_NUM_THREADS"] = "1"

    def bind_calls(self, arguments, residuals, result_type):
        calls = []
        for mb in range(self.profile.pipeline_depth):
            row = []
            for layer in range(24):
                adapter = self.adapters[layer]
                if (
                    list(adapter.runtime.user_devices) != self.profile.attention_devices
                    or adapter.runtime.num_threads != 1
                    or adapter.runtime.cpu_threads != 1
                ):
                    raise RuntimeError("Attention device/thread policy changed")
                inputs = adapter.prepared_arguments[
                    tuple(map(id, arguments[mb][layer]))
                ][1]
                outputs = [torch.empty_like(x) for x in adapter.outputs]
                row.append(
                    self.make_call(adapter, inputs, outputs, residuals[mb], result_type)
                )
            calls.append(tuple(row))
        return tuple(calls)

    def make_call(self, adapter, inputs, outputs, residual, result_type):
        def invoke():
            values = adapter.run(adapter.runtime, *inputs, out=outputs)
            wire, next_residual = (values[i] for i in adapter.output_order)
            residual.copy_(next_residual)
            return result_type(
                wire.view(self.profile.microbatch_size, 2048), residual, 1
            )

        return invoke

    def execute(self, entry, tensor):
        if entry.phase == "prefill":
            owned = self.prefill_slots[self.microbatch][: tensor.shape[0]]
            owned.copy_(tensor)
            tensor = owned
            os.environ["RBLN_NUM_THREADS"] = "1"
        binding = self.router_bindings[entry.layer_index, tensor.shape[0]]
        return self.router_worker.submit(
            tensor,
            binding.inputs,
            lambda *values: self.async_run(binding.runtime, *values),
        ), None

    def validate_completion(self):
        owner = self.coordinator
        if (
            owner.failed
            or owner.retained
            or owner.counts != self.profile.logical_ffn_counts
            or any(
                c.pending is not None or c.cursor != len(c.plan) for c in owner.clients
            )
        ):
            raise RuntimeError("incomplete local generation")
        if self.router_worker.failed or self.router_worker.pending:
            raise RuntimeError("CPU router still has unfinished work")
