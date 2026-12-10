from __future__ import annotations

import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from unittest.mock import patch

import torch
from afd_common import (
    _find_decoder_layers,
    _make_minimal_kv_cache_config,
    _process_group_options,
)
from afd_local_profile import LocalProfile
from afd_workload_warmup import WorkloadWarmupInputs

from vllm_rbln.experimental.afd.local_fast import LocalTask
from vllm_rbln.experimental.afd.local_replicas import ReplicaPipeline


@dataclass(frozen=True)
class ReplicaProfile(LocalProfile):
    devices: tuple[int, ...] = tuple(range(16))

    def __post_init__(self):
        super().__post_init__()
        if (
            len(self.devices) != 16
            or self.pipeline_depth not in (2, 3)
            or self.microbatch_size % 3
            or (self.attention_rsd != 4)
            or (self.ffn_rsd != 4)
        ):
            raise ValueError("replicas require A4x3/F4, depth2/3 and equal fan-in")

    @property
    def attention_microbatch(self):
        return self.microbatch_size // 3

    def request_lanes(self, replica, microbatch):
        if replica not in range(3) or microbatch not in range(self.pipeline_depth):
            raise ValueError("replica/microbatch outside profile")
        start = microbatch * self.microbatch_size + replica * self.attention_microbatch
        return tuple(range(start, start + self.attention_microbatch))

    @property
    def ffn_devices(self):
        return list(self.devices[12:])


class FirstAttention(torch.nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, positions, hidden, tag):
        _ = tag.shape[0]
        return self.layer.forward_attention(positions, hidden, None)


class NextAttention(FirstAttention):
    def forward(self, positions, hidden, residual, tag):
        _ = tag.shape[0]
        return self.layer.forward_attention(positions, hidden, residual)


class CapturedCall:
    def __init__(self, compiled, arguments, allowed, devices):
        from rebel.sync_runtime import DynamoRuntime, Runtime

        records = []
        original = DynamoRuntime.run

        def capture(runtime, *inputs, **kwargs):
            result = original(runtime, *inputs, **kwargs)
            records.append((runtime, inputs, result))
            return result

        with patch.object(DynamoRuntime, "run", capture):
            output = compiled(*arguments)
        if len(records) != 1:
            raise RuntimeError("replica graph must be exactly one SDK runtime")
        (self.runtime, self.inputs, result) = records[0]
        semantic = output if isinstance(output, (tuple, list)) else (output,)
        if (
            list(self.runtime.user_devices) != devices
            or any(id(v) not in allowed for v in self.inputs)
            or {id(v) for v in result} != {id(v) for v in semantic}
        ):
            raise RuntimeError(
                "replica capture has transformed inputs or wrong devices"
            )
        self.order = [
            next(i for (i, x) in enumerate(result) if x is v) for v in semantic
        ]
        self.outputs = [torch.empty_like(v) for v in result]
        if not all(bool(torch.isfinite(v).all()) for v in semantic):
            raise RuntimeError("nonfinite cold replica output")
        self.runtime.num_threads = self.runtime.cpu_threads = 1
        self.run = Runtime.run
        self.compiled = compiled
        self()

    def __call__(self, replacements=None):
        inputs = (
            self.inputs
            if replacements is None
            else tuple(replacements.get(id(v), v) for v in self.inputs)
        )
        values = self.run(self.runtime, *inputs, out=self.outputs)
        if isinstance(values, torch.Tensor):
            values = (values,)
        return tuple(values[i] for i in self.order)


@contextmanager
def device_group(devices):
    from rebel.runtime_base import RuntimeBase

    original = RuntimeBase.__init__

    def initialize(runtime, *args, **kwargs):
        kwargs["device"] = devices
        original(runtime, *args, **kwargs)
        runtime.num_threads = runtime.cpu_threads = 1
        if list(runtime.user_devices) != devices:
            raise RuntimeError("SDK changed physical device group")

    with patch.object(RuntimeBase, "__init__", initialize):
        yield


class AttentionReplica:
    def __init__(self, index, model, layers, config, profile, options):
        from rebel.compile_context import CompileContext
        from vllm.forward_context import set_forward_context

        from vllm_rbln.experimental.afd.generation import (
            SingleRequestAttentionMetadataFactory,
            plan_prefill_chunks,
        )
        from vllm_rbln.experimental.afd.host_work import BatchedLogitsFinalizer
        from vllm_rbln.v1.worker.rbln_model_runner import RBLNModelRunner

        self.index = index
        self.devices = list(profile.devices[index * 4 : index * 4 + 4])
        self.batch = profile.attention_microbatch
        self.requests = profile.requests // 3
        self.model = model
        self.runner = RBLNModelRunner(config, torch.device("cpu"))
        (kv_config, _) = _make_minimal_kv_cache_config(
            config,
            self.runner.get_kv_cache_spec(),
            num_blocks=self.requests * (profile.max_model_len // 1024),
        )
        self.runner.initialize_kv_cache(kv_config)
        self.kv_ids = tuple(map(id, self.runner.kv_caches))
        self.factory = SingleRequestAttentionMetadataFactory(
            self.runner,
            decode_batch_bucket_size=self.batch,
            kv_lane_count=self.requests,
        )
        self.chunks = plan_prefill_chunks(
            profile.prompt_tokens, bucket_size=128, capacity=profile.max_model_len
        )
        self.metadata = dict(
            prefill=self.factory.build_reusable_prefill(self.chunks, bucket_size=128),
            decode=self.factory.build_batched_decode(
                128, kv_lanes=tuple(range(self.batch))
            ),
        )
        self.position = dict(
            prefill=torch.arange(128).reshape(1, 128),
            decode=torch.full((self.batch, 1), 128, dtype=torch.int64),
        )
        (self.graphs, self.buffers, self.contexts) = ({}, {}, [])
        with device_group(self.devices):
            for layer, module in enumerate(layers):
                wrapper = (FirstAttention if layer == 0 else NextAttention)(
                    module
                ).eval()
                context = CompileContext(use_weight_sharing=True)
                context.mark_static_address(
                    self.runner.kv_caches[layer], name=f"replica{index}_layer{layer}_kv"
                )
                self.contexts.append(context)
                compiled = torch.compile(
                    wrapper,
                    backend="rbln",
                    dynamic=False,
                    options=options | dict(compile_context=context),
                )
                for phase, shape in (
                    ("prefill", (1, 128, 2048)),
                    ("decode", (self.batch, 1, 2048)),
                ):
                    hidden = torch.randn(shape, dtype=torch.bfloat16)
                    residual = torch.randn_like(hidden)
                    tag = torch.zeros(
                        1 + index * 100 + layer + (24 if phase == "decode" else 0),
                        dtype=torch.bfloat16,
                    )
                    arguments = (self.position[phase], hidden)
                    if layer:
                        arguments += (residual,)
                    arguments += (tag,)
                    metadata = self.metadata[phase]
                    raw = next(iter(metadata.attn_metadata.values()))
                    allowed = {id(v) for v in arguments}
                    allowed.update(
                        id(v) for v in vars(raw).values() if isinstance(v, torch.Tensor)
                    )
                    allowed.update(map(id, self.runner.kv_caches))
                    with set_forward_context(
                        metadata.attn_metadata,
                        config,
                        num_tokens=128 if phase == "prefill" else self.batch,
                    ):
                        graph = CapturedCall(compiled, arguments, allowed, self.devices)
                    self.graphs[phase, layer] = graph
                    self.buffers[phase, layer] = (hidden, residual)
                    if phase == "prefill":
                        for lane in range(1, self.requests):
                            metadata.select_kv_lane(lane)
                            graph()
                        metadata.select_kv_lane(0)
            self.head_hidden = torch.randn(self.batch, 1, 2048, dtype=torch.bfloat16)
            self.head_residual = torch.randn_like(self.head_hidden)
            head = BatchedLogitsFinalizer(
                model.model.norm, model.lm_head, model.logits_processor, 2048
            ).eval()
            compiled = torch.compile(
                head,
                backend="rbln",
                dynamic=False,
                options=options
                | dict(compile_context=CompileContext(use_weight_sharing=True)),
            )
            args = (
                self.head_hidden,
                self.head_residual,
                torch.zeros(400 + index, dtype=torch.bfloat16),
            )
            self.head = CapturedCall(compiled, args, set(map(id, args)), self.devices)

    def attention(self, phase, step, mb, layer, state, destination):
        with torch.inference_mode():
            (hidden, residual) = state
            metadata = self.metadata[phase]
            graph = self.graphs[phase, layer]
            (original_h, original_r) = self.buffers[phase, layer]
            if phase == "prefill":
                chunk = self.chunks[step]
                metadata.update_chunk(chunk)
                self.position[phase].copy_(
                    torch.arange(chunk.start_position, chunk.start_position + 128).view(
                        1, 128
                    )
                )
                for lane in range(self.batch):
                    metadata.select_kv_lane(mb * self.batch + lane)
                    (wire, next_residual) = graph(
                        {
                            id(original_h): hidden[lane : lane + 1],
                            id(original_r): residual[lane : lane + 1],
                        }
                    )
                    destination[lane].copy_(wire[0])
                    residual[lane].copy_(next_residual[0])
            else:
                position = self.chunks[-1].end_position + step
                metadata.select_kv_lanes(
                    tuple(range(mb * self.batch, (mb + 1) * self.batch))
                )
                metadata.update_position(position)
                self.position[phase].fill_(position)
                (wire, next_residual) = graph(
                    {id(original_h): hidden, id(original_r): residual}
                )
                destination.copy_(wire)
                residual.copy_(next_residual)
        return self.index

    def finish(self, state, mb):
        from vllm_rbln.experimental.afd.host_work import select_greedy_tokens

        with torch.inference_mode():
            self.head_hidden.copy_(state[0][:, -1:])
            self.head_residual.copy_(state[1][:, -1:])
            (logits,) = self.head()
            tokens = select_greedy_tokens(logits)
            return tokens


def generate(replicas, backend, batch, profile):
    from rebel.async_runtime import AsyncRuntime

    pipe = ReplicaPipeline(depth=profile.pipeline_depth)
    backend.coordinator.failed = False
    generated = [[] for _ in range(profile.requests)]
    timings = {}
    small = replicas[0].batch
    global_batch = profile.microbatch_size
    prompts = torch.tensor(batch.prompt_ids, dtype=torch.int64)
    phases = [
        *(("prefill", i) for i in range(profile.chunks)),
        *(("decode", i) for i in range(profile.generated_tokens - 1)),
    ]
    phase_start = time.monotonic_ns()
    previous = "prefill"
    try:
        for phase, step in phases:
            if phase != previous:
                timings[previous] = time.monotonic_ns() - phase_start
                phase_start = time.monotonic_ns()
                previous = phase
            tokens_per_request = 128 if phase == "prefill" else 1
            with torch.inference_mode():
                if phase == "prefill":
                    ids = prompts[:, step * 128 : (step + 1) * 128]
                else:
                    ids = torch.tensor([row[-1] for row in generated]).view(-1, 1)
                embedding = replicas[0].model.embed_input_ids(ids).detach()
                states = []
                wires = []
                for mb in range(profile.pipeline_depth):
                    wires.append(
                        torch.empty(
                            global_batch, tokens_per_request, 2048, dtype=torch.bfloat16
                        )
                    )
                    group = []
                    for r in range(3):
                        lane = profile.request_lanes(r, mb)[0]
                        hidden = embedding[lane : lane + small].clone()
                        group.append((hidden, torch.empty_like(hidden)))
                    states.append(group)

            def attention(
                mb, layer, r, phase=phase, step=step, states=states, wires=wires
            ):
                return replicas[r].attention(
                    phase,
                    step,
                    mb,
                    layer,
                    states[mb][r],
                    wires[mb][r * small : (r + 1) * small],
                )

            def submit(mb, layer, outputs, wires=wires):
                if outputs != [0, 1, 2]:
                    raise RuntimeError("replica order lost before FFN aggregation")
                with torch.inference_mode():
                    wire = wires[mb].view(-1, 2048)
                    binding = backend.router_bindings[layer, wire.shape[0]]
                    inputs = binding.inputs(wire)
                    task = AsyncRuntime.run(binding.runtime, *inputs)
                    return LocalTask(task, inputs, backend.coordinator)

            def consume(
                mb, layer, task, states=states, tokens_per_request=tokens_per_request
            ):
                with torch.inference_mode():
                    result = task.resolve()
                    if isinstance(result, (tuple, list)):
                        result = result[0]
                    result = result.view(global_batch, tokens_per_request, 2048)
                    for r in range(3):
                        states[mb][r][0].copy_(result[r * small : (r + 1) * small])

            pipe.run(24, attention, submit, consume)
            if phase == "decode" or step == profile.chunks - 1:
                for mb in range(profile.pipeline_depth):
                    futures = [
                        pipe.attention_pool.submit(
                            replicas[r].finish, states[mb][r], mb
                        )
                        for r in range(3)
                    ]
                    rows = [f.result(timeout=30) for f in futures]
                    for r, values in enumerate(rows):
                        for local, token in enumerate(values):
                            generated[mb * global_batch + r * small + local].append(
                                token
                            )
        timings[previous] = time.monotonic_ns() - phase_start
    finally:
        pipe.close()
    if any(len(row) != profile.generated_tokens for row in generated):
        raise RuntimeError("incomplete generation")
    for replica in replicas:
        if tuple(map(id, replica.runner.kv_caches)) != replica.kv_ids:
            raise RuntimeError("KV storage identity changed")
        if (
            replica.metadata["decode"].position
            != profile.prompt_tokens + profile.generated_tokens - 2
        ):
            raise RuntimeError("final KV position incorrect")
    return dict(
        status="complete",
        seconds={p: timings[p] / 1000000000.0 for p in ("prefill", "decode")},
        generated_token_ids=generated,
        requests=profile.requests,
        pending=sum(v is not None for v in pipe.pending),
    )


def run(batch, warmup_path, devices, depth):
    from afd_backend import LocalBackend
    from vllm.config import set_current_vllm_config
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.model_loader import get_model_loader

    from vllm_rbln.experimental.afd.runtime_controls import install_runtime_controls

    install_runtime_controls()
    profile = ReplicaProfile(
        microbatch_size=len(batch.records) // depth,
        pipeline_depth=depth,
        devices=devices,
    )
    warmup = WorkloadWarmupInputs(warmup_path, profile, batch)
    config = EngineArgs(
        model=batch.data["model_id"],
        revision=batch.data["revision"],
        skip_tokenizer_init=True,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        max_model_len=4096,
        max_num_batched_tokens=128,
        max_num_seqs=profile.attention_microbatch,
        block_size=1024,
        enable_chunked_prefill=True,
    ).create_engine_config()
    backend = None
    with tempfile.TemporaryDirectory(prefix="afd-replicas-") as directory:
        try:
            with (
                set_current_vllm_config(config, check_compile=False),
                torch.inference_mode(),
            ):
                init_distributed_environment(
                    world_size=1,
                    rank=0,
                    distributed_init_method=f"file://{directory}/init",
                    local_rank=0,
                    backend="gloo",
                )
                initialize_model_parallel(1, 1)
                model = (
                    get_model_loader(config.load_config)
                    .load_model(vllm_config=config, model_config=config.model_config)
                    .eval()
                )
                (layers, _) = _find_decoder_layers(model)
                if len(layers) != 24:
                    raise ValueError("expected 24 layers")
                options = dict(
                    tensor_parallel_size=4,
                    process_group_dict=_process_group_options(),
                    guard_filter_fn=partial(
                        torch.compiler.keep_tensor_guards_unsafe, keep_parameters=True
                    ),
                    mode="strict",
                )
                torch._dynamo.config.inline_inbuilt_nn_modules = False
                torch._dynamo.config.cache_size_limit = 512
                replicas = [
                    AttentionReplica(r, model, layers, config, profile, options)
                    for r in range(3)
                ]
                if len({id(kv) for r in replicas for kv in r.runner.kv_caches}) != 72:
                    raise RuntimeError("replicas share KV storage")
                backend = LocalBackend(profile, warmup)
                backend.prepare_layers(layers, options)
                backend.compile()
                torch._dynamo.config.error_on_recompile = True
                return generate(replicas, backend, batch, profile)
        finally:
            if backend is not None:
                backend.shutdown()
            cleanup_dist_env_and_memory(shutdown_ray=True)
