from __future__ import annotations

import math
import os
import sys
import tempfile
import time
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from afd_common import (
    _find_decoder_layers,
    _make_minimal_kv_cache_config,
    _process_group_options,
    _resolve_local_snapshot,
    _set_poc_environment,
)
from afd_request_batch import file_sha256, prefill_lane_groups


def _initialize_decode_warmup_lanes(metadata, batch_size: int, run_prefill) -> int:
    if metadata.kv_lane != 0:
        raise RuntimeError("initial prefill warmup must initialize KV lane zero")
    if not 1 <= batch_size <= metadata.kv_lane_count:
        raise ValueError("decode warmup batch exceeds the available KV lanes")
    calls = 0
    try:
        for lane in range(1, batch_size):
            metadata.select_kv_lane(lane)
            run_prefill()
            calls += 1
    finally:
        metadata.select_kv_lane(0)
    return calls


def _finite_contract(name, tensor, shape, dtype) -> None:
    import torch

    if tuple(tensor.shape) != tuple(shape) or tensor.dtype != dtype:
        raise RuntimeError(f"{name}: invalid tensor shape or dtype")
    if not tensor.is_floating_point():
        raise RuntimeError(f"{name} is non-floating")
    if not bool(torch.isfinite(tensor.to(torch.float32)).all().item()):
        raise RuntimeError(f"{name} is non-floating or contains NaN/infinity")


def run(local_backend, batch):
    profile = local_backend.profile
    args = SimpleNamespace(
        model=batch.data["model_id"],
        revision=batch.data["revision"],
        seed=0,
        max_model_len=profile.max_model_len,
        prefill_num_tokens=128,
        max_new_tokens=profile.generated_tokens,
        pipeline_microbatches=profile.pipeline_depth,
        microbatch_size=profile.microbatch_size,
        decode_attention_batch_size=profile.microbatch_size,
    )
    _set_poc_environment()
    from vllm_rbln.experimental.afd.runtime_controls import install_runtime_controls

    install_runtime_controls()
    (rsd_size, mapped_devices) = local_backend.validate_device_mapping()
    if mapped_devices is None:
        raise ValueError(
            "RBLN_DEVICES must enumerate every Attention-role compiler device"
        )
    import rebel
    import torch
    from rebel.compile_context import CompileContext
    from torch import nn
    from transformers import AutoTokenizer
    from vllm.config import set_current_vllm_config
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.engine.arg_utils import EngineArgs
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.model_loader import get_model_loader

    from vllm_rbln.experimental.afd.generation import (
        SingleRequestAttentionMetadataFactory,
        plan_prefill_chunks,
        prepare_batched_decode_inputs,
        prepare_prefill_chunk_inputs,
        validate_kv_lane_plan,
    )
    from vllm_rbln.experimental.afd.host_work import (
        BatchedLogitsFinalizer,
        KVRouteSnapshot,
        OwnedDecodeState,
        SelectedTokenGenerationState,
        run_batched_finalizer_tokens,
    )

    timings = {}
    client_type = local_backend.client_type
    from vllm_rbln.experimental.afd.contracts import ModelContract, tensor_dtype_name
    from vllm_rbln.v1.worker.rbln_model_runner import RBLNModelRunner

    class FirstLayerAttention(nn.Module):
        def __init__(self, layer: nn.Module) -> None:
            super().__init__()
            self.layer = layer

        def forward(
            self,
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            graph_tag: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            output = self.layer.forward_attention(positions, hidden_states, None)
            _ = graph_tag.shape[0]
            return output

    class ContinuationAttention(nn.Module):
        def __init__(self, layer: nn.Module) -> None:
            super().__init__()
            self.layer = layer

        def forward(
            self,
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            residual: torch.Tensor,
            graph_tag: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            output = self.layer.forward_attention(positions, hidden_states, residual)
            _ = graph_tag.shape[0]
            return output

    torch.manual_seed(args.seed)
    logical_device_count = rebel.device_count()
    expected_visible = len(local_backend.profile.visible_devices)
    if logical_device_count != expected_visible:
        raise RuntimeError(
            f"expected {expected_visible} devices, found {logical_device_count}"
        )
    engine_args = EngineArgs(
        model=args.model,
        revision=args.revision,
        skip_tokenizer_init=True,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.prefill_num_tokens,
        max_num_seqs=args.decode_attention_batch_size,
        block_size=1024,
        enable_chunked_prefill=True,
    )
    vllm_config = engine_args.create_engine_config()
    layer_count = vllm_config.model_config.hf_config.num_hidden_layers
    hidden_size = vllm_config.model_config.get_hidden_size()
    vocab_size = vllm_config.model_config.hf_config.vocab_size
    dtype = vllm_config.model_config.dtype
    if (
        getattr(vllm_config.model_config.hf_config, "_commit_hash", None)
        != args.revision
    ):
        raise ValueError("model revision changed")
    snapshot = _resolve_local_snapshot(args.model, args.revision)
    config_sha = file_sha256(snapshot / "config.json")
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, use_fast=True
    )
    batch.validate_tokenizer(tokenizer)
    logical_prompt_ids = torch.tensor(batch.prompt_ids, dtype=torch.int64)
    prompt_ids = logical_prompt_ids[:1].contiguous()
    prompt_length = profile.prompt_tokens
    prefill_chunks = plan_prefill_chunks(
        prompt_length, bucket_size=args.prefill_num_tokens, capacity=args.max_model_len
    )
    generation = SelectedTokenGenerationState(
        prompt_ids[0].tolist(),
        max_new_tokens=args.max_new_tokens,
        capacity=args.max_model_len,
        vocab_size=vocab_size,
    )
    contract = ModelContract(
        model=args.model,
        revision=args.revision,
        config_hash=config_sha,
        layer_count=layer_count,
        hidden_size=hidden_size,
        dtype=tensor_dtype_name(dtype),
        prefill_bucket=args.prefill_num_tokens,
    )
    request_ids = tuple(
        f"afd-minimal-mb{microbatch_index}"
        for microbatch_index in range(args.pipeline_microbatches)
    )
    clients: list = []
    client = None
    try:
        for microbatch_index, microbatch_request_id in enumerate(request_ids):
            active_client = client_type(
                contract=contract, microbatch_index=microbatch_index
            )
            clients.append(active_client)
            from afd_common import _minimal_ffn_plan

            active_client.bind_plan(
                _minimal_ffn_plan(
                    microbatch_request_id,
                    tuple(chunk.query_length for chunk in prefill_chunks),
                    args.max_new_tokens - 1,
                    layer_count,
                    args.microbatch_size,
                    hidden_size,
                    dtype,
                )
            )
        client_type.prepare_wait_group(clients)
    except Exception:
        for active_client in clients:
            active_client.abort()
        raise
    client = clients[0]
    (dist_fd, dist_name) = tempfile.mkstemp(prefix="afd-attention-generation-")
    os.close(dist_fd)
    dist_path = Path(dist_name)
    try:
        with set_current_vllm_config(vllm_config, check_compile=False):
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"file://{dist_path}",
                local_rank=0,
                backend="gloo",
            )
            initialize_model_parallel(1, 1)
            runner = RBLNModelRunner(vllm_config, torch.device("cpu"))
            model_loader = get_model_loader(vllm_config.load_config)
            model = model_loader.load_model(
                vllm_config=vllm_config, model_config=vllm_config.model_config
            ).eval()
            (layers, layer_path) = _find_decoder_layers(model)
            if len(layers) != layer_count:
                raise RuntimeError(f"decoder layer count mismatch: {len(layers)}")
            for layer_index, layer in enumerate(layers):
                if not hasattr(layer, "forward_attention"):
                    raise RuntimeError(
                        f"decoder layer {layer_index} has no AFD Attention split"
                    )
            kv_cache_spec = runner.get_kv_cache_spec()
            logical_request_count = args.pipeline_microbatches * args.microbatch_size
            blocks_per_kv_lane = math.ceil(args.max_model_len / 1024)
            requested_kv_blocks = logical_request_count * blocks_per_kv_lane
            (kv_cache_config, kv_cache_config_budget_bytes) = (
                _make_minimal_kv_cache_config(
                    vllm_config, kv_cache_spec, num_blocks=requested_kv_blocks
                )
            )
            runner.initialize_kv_cache(kv_cache_config)
            if len(runner.kv_caches) != layer_count:
                raise RuntimeError(
                    f"expected {layer_count} KV caches, got {len(runner.kv_caches)}"
                )
            kv_cache_ids = tuple(id(cache) for cache in runner.kv_caches)
            metadata_factory = SingleRequestAttentionMetadataFactory(
                runner,
                decode_batch_bucket_size=args.decode_attention_batch_size,
                kv_lane_count=logical_request_count,
            )
            prefill_metadata = metadata_factory.build_reusable_prefill(
                prefill_chunks, bucket_size=args.prefill_num_tokens
            )
            decode_warmup_position = prefill_chunks[0].end_position
            decode_lane_metadata = metadata_factory.build_decode(decode_warmup_position)
            decode_metadata = metadata_factory.build_batched_decode(
                decode_warmup_position,
                kv_lanes=tuple(range(args.decode_attention_batch_size)),
            )
            expected_physical_block_ids = tuple(range(kv_cache_config.num_blocks))
            validate_kv_lane_plan(
                prefill_metadata,
                decode_lane_metadata,
                expected_lane_count=logical_request_count,
                expected_physical_block_ids=expected_physical_block_ids,
            )
            prefill_inputs = prepare_prefill_chunk_inputs(
                prompt_ids[0],
                prefill_chunks[0],
                bucket_size=args.prefill_num_tokens,
                capacity=metadata_factory.capacity,
                vocab_size=vocab_size,
            )
            decode_inputs = prepare_batched_decode_inputs(
                [local_backend.workload_warmup.first_token_ids[0]]
                * args.decode_attention_batch_size,
                decode_warmup_position,
                capacity=metadata_factory.capacity,
                vocab_size=vocab_size,
            )
            phase_shapes = {
                "prefill": (1, args.prefill_num_tokens, hidden_size),
                "decode": (args.decode_attention_batch_size, 1, hidden_size),
            }
            phase_metadata = {
                "prefill": prefill_metadata.attn_metadata,
                "decode": decode_metadata.attn_metadata,
            }
            phase_num_tokens = {
                "prefill": args.prefill_num_tokens,
                "decode": args.decode_attention_batch_size,
            }
            position_buffers = {
                "prefill": prefill_inputs.positions.clone(),
                "decode": decode_inputs.positions.clone(),
            }
            with torch.inference_mode():
                prefill_hidden = (
                    model.embed_input_ids(prefill_inputs.input_ids).detach().clone()
                )
            _finite_contract(
                "prefill_embedding", prefill_hidden, phase_shapes["prefill"], dtype
            )
            options = dict(
                tensor_parallel_size=rsd_size,
                process_group_dict=_process_group_options(),
                guard_filter_fn=partial(
                    torch.compiler.keep_tensor_guards_unsafe, keep_parameters=True
                ),
                mode="strict",
            )
            torch._dynamo.config.inline_inbuilt_nn_modules = False
            local_backend.prepare_layers(layers, options)
            torch._dynamo.config.cache_size_limit = max(128, layer_count * 2 + 16)
            compiled_attentions = {}
            hidden_buffers = {}
            residual_buffers = {}
            graph_tags = {}
            attention_compile_contexts = {}
            compiled_layer_count = layer_count
            for layer_index, layer in enumerate(layers[:compiled_layer_count]):
                module = (
                    FirstLayerAttention(layer).eval()
                    if layer_index == 0
                    else ContinuationAttention(layer).eval()
                )
                layer_options = options.copy()
                layer_compile_context = CompileContext(use_weight_sharing=True)
                layer_compile_context.mark_static_address(
                    runner.kv_caches[layer_index],
                    name=f"afd_attention_layer_{layer_index}_kv_cache",
                )
                attention_compile_contexts[layer_index] = layer_compile_context
                layer_options["compile_context"] = layer_compile_context
                compiled = torch.compile(
                    module, backend="rbln", options=layer_options, dynamic=False
                )
                for phase_index, phase in enumerate(("prefill", "decode")):
                    shape = phase_shapes[phase]
                    key = (phase, layer_index)
                    hidden_buffers[key] = torch.randn(shape, dtype=dtype, device="cpu")
                    if layer_index > 0:
                        residual_buffers[key] = torch.randn(
                            shape, dtype=dtype, device="cpu"
                        )
                    graph_tags[key] = torch.zeros(
                        phase_index * layer_count + layer_index + 1,
                        dtype=dtype,
                        device="cpu",
                    )

                    def run_checked_warmup(
                        key=key,
                        phase=phase,
                        layer_index=layer_index,
                        compiled=compiled,
                        shape=shape,
                    ):
                        hidden_before = hidden_buffers[key].clone()
                        tag_before = graph_tags[key].clone()
                        with (
                            torch.inference_mode(),
                            set_forward_context(
                                phase_metadata[phase],
                                vllm_config,
                                num_tokens=phase_num_tokens[phase],
                            ),
                        ):
                            if layer_index == 0:
                                warmup_outputs = compiled(
                                    position_buffers[phase],
                                    hidden_buffers[key],
                                    graph_tags[key],
                                )
                            else:
                                residual_before = residual_buffers[key].clone()
                                warmup_outputs = compiled(
                                    position_buffers[phase],
                                    hidden_buffers[key],
                                    residual_buffers[key],
                                    graph_tags[key],
                                )
                                if not torch.equal(
                                    residual_buffers[key], residual_before
                                ):
                                    raise RuntimeError(
                                        f"residual mutated: {phase}/{layer_index}"
                                    )
                        if not torch.equal(hidden_buffers[key], hidden_before):
                            raise RuntimeError(
                                f"{phase} layer {layer_index} warmup mutated hidden"
                            )
                        if not torch.equal(graph_tags[key], tag_before):
                            raise RuntimeError(
                                f"{phase} layer {layer_index} warmup mutated tag"
                            )
                        for name, output in zip(
                            ("ffn_input", "residual"), warmup_outputs
                        ):
                            _finite_contract(
                                f"{phase}_layer_{layer_index}_warmup_{name}",
                                output,
                                shape,
                                dtype,
                            )

                    run_checked_warmup()
                    if phase == "prefill":
                        with torch._dynamo.config.patch(error_on_recompile=True):
                            _initialize_decode_warmup_lanes(
                                prefill_metadata,
                                args.decode_attention_batch_size,
                                run_checked_warmup,
                            )
                    compiled_attentions[key] = compiled
            static_address_counts = [
                len(context.static_address)
                for context in attention_compile_contexts.values()
            ]
            if (
                len({id(context) for context in attention_compile_contexts.values()})
                != compiled_layer_count
            ):
                raise RuntimeError(
                    "Attention layers did not get unique compile contexts"
                )
            if static_address_counts != [1] * compiled_layer_count:
                raise RuntimeError(
                    f"invalid static KV addresses: {static_address_counts}"
                )
            finalizer_type = BatchedLogitsFinalizer
            finalizer_batch_size = args.microbatch_size
            finalizer = finalizer_type(
                model.model.norm, model.lm_head, model.logits_processor, hidden_size
            ).eval()
            finalizer_hidden = torch.randn(
                (finalizer_batch_size, 1, hidden_size), dtype=dtype
            )
            finalizer_residual = torch.randn(
                (finalizer_batch_size, 1, hidden_size), dtype=dtype
            )
            finalizer_tag = torch.zeros(layer_count * 2 + 1, dtype=dtype)
            finalizer_options = options.copy()
            finalizer_options["compile_context"] = CompileContext(
                use_weight_sharing=True
            )
            compiled_finalizer = torch.compile(
                finalizer, backend="rbln", options=finalizer_options, dynamic=False
            )
            with torch.inference_mode():
                finalizer_warmup = (
                    compiled_finalizer(
                        finalizer_hidden, finalizer_residual, finalizer_tag
                    )
                    .detach()
                    .clone()
                )
            _finite_contract(
                "finalizer_warmup_logits",
                finalizer_warmup,
                (finalizer_batch_size, vocab_size),
                dtype,
            )
            torch._dynamo.config.error_on_recompile = True
            decode_passes = 0
            selected_generation_token = None
            pipeline_generated_token_ids = [[] for _ in range(logical_request_count)]

            def abort_pipeline_clients() -> None:
                for active_client in clients:
                    active_client.abort()

            @dataclass(frozen=True)
            class MicrobatchDecoderState:
                hidden_states: tuple[torch.Tensor, ...]
                residuals: tuple[torch.Tensor | None, ...]

            @dataclass(frozen=True)
            class MicrobatchAttentionResult:
                wire_activation: torch.Tensor
                next_residuals: tuple[torch.Tensor, ...] | torch.Tensor
                logical_tokens_per_request: int

            minimal_pipelines = {}
            minimal_kv_routes = {}

            def make_minimal_pipeline(phase, logical_tokens):
                keys = tuple((phase, layer) for layer in range(layer_count))
                graphs = tuple(compiled_attentions[key] for key in keys)
                inputs = tuple(hidden_buffers[key] for key in keys)
                residual_inputs = tuple(residual_buffers.get(key) for key in keys)
                tags = tuple(graph_tags[key] for key in keys)
                positions = position_buffers[phase]
                metadata = phase_metadata[phase]
                bucket = phase_shapes[phase][1]
                aggregate = torch.empty(
                    (args.microbatch_size * logical_tokens, hidden_size), dtype=dtype
                )
                aggregate_lanes = tuple(
                    aggregate[lane * logical_tokens : (lane + 1) * logical_tokens]
                    for lane in range(args.microbatch_size)
                )
                prepared_arguments = None
                prepared_calls = None
                if phase == "decode":
                    owned_hidden = tuple(torch.empty_like(inputs[0]) for _ in clients)
                    owned_residual = tuple(torch.empty_like(inputs[0]) for _ in clients)
                    prepared_arguments = tuple(
                        tuple(
                            (positions, owned_hidden[mb], tags[layer])
                            if layer == 0
                            else (
                                positions,
                                owned_hidden[mb],
                                owned_residual[mb],
                                tags[layer],
                            )
                            for layer in range(layer_count)
                        )
                        for mb in range(len(clients))
                    )
                    for mb, client in enumerate(clients):
                        client.bind_completion_buffer(
                            owned_hidden[mb].view(args.microbatch_size, hidden_size)
                        )
                        for layer, graph in enumerate(graphs):
                            graph.bind_input_arguments(prepared_arguments[mb][layer])
                    prepared_calls = local_backend.bind_calls(
                        prepared_arguments, owned_residual, MicrobatchAttentionResult
                    )

                def attention(microbatch, layer, state):
                    if phase == "decode":
                        minimal_kv_routes[phase][microbatch].apply()
                        if layer == 0:
                            owned_hidden[microbatch].copy_(state.hidden_states)
                        return prepared_calls[microbatch][layer]()
                    residuals = []
                    for lane in range(args.microbatch_size):
                        minimal_kv_routes[phase][
                            microbatch * args.microbatch_size + lane
                        ].apply()
                        inputs[layer].copy_(state.hidden_states[lane])
                        with set_forward_context(
                            metadata, vllm_config, num_tokens=logical_tokens
                        ):
                            if layer == 0:
                                (wire, residual) = graphs[layer](
                                    positions, inputs[layer], tags[layer]
                                )
                            else:
                                residual_inputs[layer].copy_(state.residuals[lane])
                                (wire, residual) = graphs[layer](
                                    positions,
                                    inputs[layer],
                                    residual_inputs[layer],
                                    tags[layer],
                                )
                        aggregate_lanes[lane].copy_(wire[0, :logical_tokens])
                        residuals.append(residual.clone())
                    return MicrobatchAttentionResult(
                        aggregate, tuple(residuals), logical_tokens
                    )

                def submit(microbatch, layer, output):
                    clients[microbatch].submit_tensor(output.wire_activation)

                def merge(microbatch, layer, state, output, remote):
                    if phase == "decode":
                        return OwnedDecodeState(
                            remote[:, None, :], output.next_residuals
                        )
                    hidden = tuple(
                        remote[lane * bucket : (lane + 1) * bucket][None, :, :]
                        for lane in range(args.microbatch_size)
                    )
                    return MicrobatchDecoderState(hidden, output.next_residuals)

                return local_backend.pipeline_factory(
                    phase=phase,
                    microbatch_count=args.pipeline_microbatches,
                    layer_count=layer_count,
                    attention=attention,
                    submit_ffn=submit,
                    merge=merge,
                    on_error=abort_pipeline_clients,
                )

            for rows in {chunk.query_length for chunk in prefill_chunks}:
                minimal_pipelines["prefill", rows] = make_minimal_pipeline(
                    "prefill", rows
                )
            minimal_pipelines["decode", 1] = make_minimal_pipeline("decode", 1)

            def run_pipeline_decoder_phase(
                phase: str,
                step_index: int,
                initial_hidden: torch.Tensor,
                *,
                logical_token_count: int | None = None,
            ):
                logical_tokens = 1 if phase == "decode" else logical_token_count
                if phase == "decode":
                    initial_states = tuple(
                        OwnedDecodeState(
                            initial_hidden[
                                index * args.microbatch_size : (index + 1)
                                * args.microbatch_size
                            ],
                            None,
                        )
                        for index in range(args.pipeline_microbatches)
                    )
                else:
                    initial_states = tuple(
                        MicrobatchDecoderState(
                            lane_group, (None,) * args.microbatch_size
                        )
                        for lane_group in prefill_lane_groups(
                            initial_hidden,
                            args.microbatch_size,
                            args.pipeline_microbatches,
                        )
                    )
                context = (
                    set_forward_context(
                        phase_metadata[phase],
                        vllm_config,
                        num_tokens=args.microbatch_size,
                    )
                    if phase == "decode"
                    else nullcontext()
                )
                with torch.inference_mode(), context:
                    result = minimal_pipelines[phase, logical_tokens].run(
                        initial_states, phase=phase, step_index=step_index
                    )
                return (result.states, ())

            def finalize_pipeline_logits(
                states: tuple[MicrobatchDecoderState, MicrobatchDecoderState],
                *,
                token_index: int,
                generation_step: int,
            ) -> tuple[torch.Tensor, ...] | tuple[int, ...]:
                logits_by_request = []
                for microbatch_index, state in enumerate(states):
                    if isinstance(state, OwnedDecodeState):
                        hidden_batch = state.hidden_states
                        residual_batch = state.residuals
                        if residual_batch is None:
                            raise RuntimeError("finalizer state has no residual")
                    else:
                        if any(residual is None for residual in state.residuals):
                            raise RuntimeError("finalizer state has no residual")
                        hidden_batch = torch.cat(state.hidden_states, dim=0)
                        residual_batch = torch.cat(state.residuals, dim=0)
                    finalizer_hidden.copy_(
                        hidden_batch[:, token_index : token_index + 1]
                    )
                    finalizer_residual.copy_(
                        residual_batch[:, token_index : token_index + 1]
                    )
                    batch_logits = run_batched_finalizer_tokens(
                        compiled_finalizer,
                        finalizer_hidden,
                        finalizer_residual,
                        finalizer_tag,
                    )
                    logits_by_request.extend(batch_logits)
                    continue
                if len(logits_by_request) != logical_request_count:
                    raise RuntimeError("pipeline did not finalize all request lanes")
                return tuple(logits_by_request)

            def collect_tokens(
                logits_by_request: tuple[torch.Tensor, ...] | tuple[int, ...],
                *,
                generation_step: int,
            ) -> torch.Tensor | None:
                nonlocal selected_generation_token
                for history, token in zip(
                    pipeline_generated_token_ids, logits_by_request, strict=True
                ):
                    history.append(token)
                selected_generation_token = logits_by_request[0]
                return None

            minimal_decode_ids = torch.empty(
                (logical_request_count, 1), dtype=torch.int64
            )
            minimal_decode_ids_array = minimal_decode_ids.numpy()[:, 0]
            minimal_lane_groups = tuple(
                tuple(
                    range(
                        index * args.microbatch_size, (index + 1) * args.microbatch_size
                    )
                )
                for index in range(args.pipeline_microbatches)
            )
            try:
                if client is None:
                    raise RuntimeError("FFN client contract was not established")
                for microbatch_index, active_client in enumerate(clients):
                    active_client.wait_until_ready()
                prefill_pipeline_states = None
                prefill_logits_by_request = None
                prefill_full_started = time.perf_counter_ns()
                for chunk in prefill_chunks:
                    prefill_metadata.update_chunk(chunk)
                    routes = []
                    for lane in range(logical_request_count):
                        prefill_metadata.select_kv_lane(lane)
                        routes.append(
                            KVRouteSnapshot.capture(prefill_metadata.attn_metadata)
                        )
                    minimal_kv_routes["prefill"] = tuple(routes)
                    chunk_inputs = prepare_prefill_chunk_inputs(
                        prompt_ids[0],
                        chunk,
                        bucket_size=args.prefill_num_tokens,
                        capacity=metadata_factory.capacity,
                        vocab_size=vocab_size,
                    )
                    position_buffers["prefill"].copy_(chunk_inputs.positions)
                    with torch.inference_mode():
                        chunk_ids = torch.zeros(
                            (logical_request_count, args.prefill_num_tokens),
                            dtype=torch.int64,
                        )
                        chunk_ids[:, : chunk.query_length].copy_(
                            logical_prompt_ids[
                                :, chunk.start_position : chunk.end_position
                            ]
                        )
                        chunk_hidden = model.embed_input_ids(chunk_ids)
                    (prefill_pipeline_states, _) = run_pipeline_decoder_phase(
                        "prefill",
                        chunk.chunk_index,
                        chunk_hidden,
                        logical_token_count=chunk.query_length,
                    )
                    if chunk.is_last:
                        prefill_logits_by_request = finalize_pipeline_logits(
                            prefill_pipeline_states,
                            token_index=chunk.query_length - 1,
                            generation_step=0,
                        )
                if prefill_pipeline_states is None or prefill_logits_by_request is None:
                    raise RuntimeError("AFD pipeline prefill executed no chunks")
                collect_tokens(prefill_logits_by_request, generation_step=0)
                generation.accept_token(selected_generation_token)
                timings["prefill"] = time.perf_counter_ns() - prefill_full_started
                decode_full_started = time.perf_counter_ns()
                while not generation.finished:
                    (token_id, position) = generation.next_decode_input()
                    decode_step = len(generation.generated_token_ids) - 1
                    generation_step = len(generation.generated_token_ids)
                    decode_logits_by_request = None
                    decode_metadata.update_position(position)
                    position_buffers["decode"].fill_(position)
                    routes = []
                    for lanes in minimal_lane_groups:
                        decode_metadata.select_kv_lanes(lanes)
                        routes.append(
                            KVRouteSnapshot.capture(decode_metadata.attn_metadata)
                        )
                    minimal_kv_routes["decode"] = tuple(routes)
                    minimal_decode_ids_array[:] = [
                        tokens[-1] for tokens in pipeline_generated_token_ids
                    ]
                    with torch.inference_mode():
                        decode_hidden = model.embed_input_ids(minimal_decode_ids)
                    (decode_pipeline_states, _) = run_pipeline_decoder_phase(
                        "decode", decode_step, decode_hidden
                    )
                    decode_logits_by_request = finalize_pipeline_logits(
                        decode_pipeline_states,
                        token_index=0,
                        generation_step=generation_step,
                    )
                    if decode_logits_by_request is None:
                        raise RuntimeError("AFD decode produced no pipeline logits")
                    collect_tokens(
                        decode_logits_by_request, generation_step=generation_step
                    )
                    generation.accept_token(selected_generation_token)
                    decode_passes += 1
                timings["decode"] = time.perf_counter_ns() - decode_full_started
            finally:
                active_exception = sys.exc_info()[0] is not None
                if active_exception:
                    abort_pipeline_clients()
                for active_client in clients:
                    if active_exception:
                        active_client.abort()
                    else:
                        active_client.close()
            if decode_passes != args.max_new_tokens - 1 or any(
                len(row) != args.max_new_tokens for row in pipeline_generated_token_ids
            ):
                raise RuntimeError("incomplete generated token count")
            if tuple(map(id, runner.kv_caches)) != kv_cache_ids:
                raise RuntimeError("KV storage identity changed")
            return dict(
                status="complete",
                seconds={k: v / 1000000000.0 for (k, v) in timings.items()},
                generated_token_ids=pipeline_generated_token_ids,
                requests=logical_request_count,
                pending=0,
            )
    finally:
        active_exception = sys.exc_info()[0] is not None
        for active_client in clients:
            if active_exception:
                active_client.abort()
            else:
                active_client.close()
        local_backend.shutdown()
        try:
            cleanup_dist_env_and_memory(shutdown_ray=True)
        except Exception:
            if not active_exception:
                raise
        finally:
            dist_path.unlink(missing_ok=True)
