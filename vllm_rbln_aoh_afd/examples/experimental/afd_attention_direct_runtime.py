from __future__ import annotations

from unittest.mock import patch


def metadata_from_context():
    from vllm.forward_context import get_forward_context

    values = get_forward_context().attn_metadata
    if not isinstance(values, dict) or not values:
        raise RuntimeError("direct Attention requires layer metadata dictionary")
    unique = {id(value): value for value in values.values()}
    if len(unique) != 1:
        raise RuntimeError("direct Attention requires one shared metadata object")
    return next(iter(unique.values()))


class DirectAttention:
    def __init__(
        self,
        runtime,
        arguments,
        inputs,
        output_order,
        *,
        layer_index,
        output,
        run,
        max_microbatches=2,
    ):
        import torch

        self.runtime = runtime
        self.arguments = arguments
        self.inputs = inputs
        self.output_order = output_order
        self.layer_index = layer_index
        self.outputs = [torch.empty_like(value) for value in output]
        self.run = run
        self.prepared_arguments = {}
        if type(max_microbatches) is not int or max_microbatches not in (2, 3):
            raise ValueError("direct Attention supports two or three input slots")
        self.max_microbatches = max_microbatches
        runtime.num_threads = 1
        runtime.cpu_threads = 1
        if runtime.num_threads != 1 or runtime.cpu_threads != 1:
            raise RuntimeError("direct Attention requires runtime threads=1")

    def bind_arguments(self, arguments):
        if len(self.prepared_arguments) >= self.max_microbatches:
            raise RuntimeError(
                f"bind at most {self.max_microbatches} microbatches before serving"
            )
        if len(arguments) != len(self.arguments):
            raise ValueError("prepared Attention argument count changed")
        replacements = {}
        for index, (value, original) in enumerate(zip(arguments, self.arguments)):
            if index == 1 or (self.layer_index and index == 2):
                if (
                    value.shape != original.shape
                    or value.dtype != original.dtype
                    or value.device != original.device
                    or (not value.is_contiguous())
                ):
                    raise ValueError("prepared Attention buffer profile changed")
                replacements[id(original)] = value
            elif value is not original:
                raise ValueError("prepared Attention positions/tag changed")
        key = tuple(map(id, arguments))
        if key in self.prepared_arguments:
            raise ValueError("duplicate prepared Attention binding")
        self.prepared_arguments[key] = (
            tuple(arguments),
            tuple(replacements.get(id(value), value) for value in self.inputs),
        )


def capture_attention(
    compiled,
    arguments,
    layer_index,
    *,
    sdk=None,
    metadata_getter=metadata_from_context,
    batch_size=6,
    max_model_len=4096,
    kv_blocks=48,
    max_microbatches=2,
):
    import torch

    if sdk is None:
        from rebel.sync_runtime import DynamoRuntime, Runtime

        sdk = (DynamoRuntime, Runtime.run)
    (runtime_class, public_run) = sdk
    if not 0 <= layer_index < 24 or len(arguments) != (3 if layer_index == 0 else 4):
        raise ValueError("unsupported direct Attention layer/argument count")
    arguments = tuple(arguments)
    (positions, hidden) = arguments[:2]
    metadata = metadata_getter()
    kv = metadata.kv_caches[layer_index]
    dynamic = (hidden, positions, metadata.seq_lens, metadata.block_tables)
    if layer_index:
        dynamic += (arguments[2],)
    expected = (*dynamic, kv)
    if (
        tuple(hidden.shape) != (batch_size, 1, 2048)
        or hidden.dtype != torch.bfloat16
        or tuple(positions.shape) != (batch_size, 1)
        or (positions.dtype != torch.int64)
        or (tuple(metadata.seq_lens.shape) != (batch_size, max_model_len // 1024))
        or (metadata.seq_lens.dtype != torch.int16)
        or (tuple(metadata.block_tables.shape) != (batch_size, max_model_len // 1024))
        or (metadata.block_tables.dtype != torch.int32)
        or (kv.device.type != "meta")
        or (kv.dtype != torch.bfloat16)
        or (tuple(kv.shape) != (2, kv_blocks, 16, 1, 1024, 128))
        or any(
            value.device.type != "cpu" or not value.is_contiguous() for value in dynamic
        )
        or (
            layer_index
            and (
                arguments[2].shape != hidden.shape or arguments[2].dtype != hidden.dtype
            )
        )
        or (len({id(value) for value in expected}) != len(expected))
    ):
        raise RuntimeError(
            f"unsupported Attention ABI: B{batch_size}/context{max_model_len}/"
            f"static KV{kv_blocks}"
        )
    original = runtime_class.run
    records = []

    def capture(runtime, *inputs, **named):
        result = original(runtime, *inputs, **named)
        records.append((runtime, inputs, named, result))
        return result

    with patch.object(runtime_class, "run", capture):
        output = compiled(*arguments)
    if len(records) != 1:
        raise RuntimeError("direct Attention requires exactly one SDK call")
    (runtime, inputs, named, result) = records[0]
    if (
        len(inputs) != len(expected)
        or {id(value) for value in inputs} != {id(value) for value in expected}
        or set(named) != {"out"}
        or (named["out"] is not None)
        or (not isinstance(output, (tuple, list)))
        or (len(output) != 2)
        or (not isinstance(result, (tuple, list)))
        or (len(result) != 2)
        or (len({id(value) for value in result}) != 2)
        or ({id(value) for value in result} != {id(value) for value in output})
        or (len(runtime._input_profile) != len(inputs))
        or (len(runtime._output_profile) != 2)
    ):
        raise RuntimeError("unsupported direct Attention flattened ABI")
    for value, profile in zip(inputs, runtime._input_profile):
        device = "rbln" if value is kv else "cpu"
        if (
            tuple(profile.shape) != tuple(value.shape)
            or profile.dtype != value.dtype
            or str(profile.device) != device
        ):
            raise RuntimeError("direct Attention input profile mismatch")
    for value, profile in zip(result, runtime._output_profile):
        if (
            not isinstance(value, torch.Tensor)
            or value.device.type != "cpu"
            or tuple(value.shape) != (batch_size, 1, 2048)
            or (value.dtype != torch.bfloat16)
            or (tuple(profile.shape) != tuple(value.shape))
            or (profile.dtype != value.dtype)
            or (str(profile.device) != "cpu")
        ):
            raise RuntimeError("direct Attention output profile mismatch")
    order = tuple(
        next(i for (i, value) in enumerate(result) if value is out) for out in output
    )
    adapter = DirectAttention(
        runtime,
        arguments,
        inputs,
        order,
        layer_index=layer_index,
        output=result,
        run=public_run,
        max_microbatches=max_microbatches,
    )
    return (adapter, output)
