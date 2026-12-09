from dataclasses import dataclass

import torch

from vllm_rbln.duo_attention import DuoAttentionConfig


@dataclass
class _LayerPermutation:
    impl: object
    head_order: tuple[int, ...]
    qkv_weight: torch.Tensor
    output_weight: torch.Tensor
    qkv_bias: torch.Tensor | None
    query_indices: torch.Tensor
    qkv_indices: torch.Tensor


def _validate_weight(value: object, shape: tuple[int, ...], name: str) -> torch.Tensor:
    if (
        not isinstance(value, torch.Tensor)
        or tuple(value.shape) != shape
        or value.layout != torch.strided
        or value.device.type == "meta"
        or value.dtype
        not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    ):
        raise ValueError(
            f"DuoAttention weight reordering requires dense floating-point "
            f"{name} with shape {shape}"
        )
    return value


@torch.no_grad()
def reorder_duo_attention_weights(
    model: torch.nn.Module, config: DuoAttentionConfig
) -> tuple[tuple[int, ...], ...]:
    if getattr(getattr(model, "config", None), "model_type", None) != "qwen3":
        raise ValueError("DuoAttention weight reordering supports Qwen3 only")
    if getattr(model, "quant_config", None) is not None:
        raise ValueError("DuoAttention weight reordering requires unquantized weights")
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None or len(layers) != config.num_layers:
        raise ValueError("DuoAttention weight reordering requires all decoder layers")
    if len(config.layer_retrieval_heads) != config.num_layers:
        raise ValueError("DuoAttention policy layer count does not match the model")

    permutations: list[_LayerPermutation] = []
    for layer_index, layer in enumerate(layers):
        attention = getattr(layer, "self_attn", None)
        num_heads = getattr(attention, "num_heads", None)
        num_kv_heads = getattr(attention, "num_kv_heads", None)
        head_dim = getattr(attention, "head_dim", None)
        if (
            any(
                type(n) is not int or n <= 0
                for n in (num_heads, num_kv_heads, head_dim)
            )
            or num_kv_heads != config.num_kv_heads
            or num_heads % num_kv_heads
            or getattr(attention, "total_num_heads", num_heads) != num_heads
            or getattr(attention, "total_num_kv_heads", num_kv_heads) != num_kv_heads
        ):
            raise ValueError(
                f"DuoAttention layer {layer_index} requires complete TP=1 GQA heads"
            )
        impl = getattr(getattr(attention, "attn", None), "impl", None)
        if impl is None:
            raise ValueError(
                f"DuoAttention layer {layer_index} has no attention backend"
            )
        retrieval = config.retrieval_heads_for_layer(layer_index)
        if any(
            type(h) is not int or not 0 <= h < num_kv_heads for h in retrieval
        ) or len(set(retrieval)) != len(retrieval):
            raise ValueError(
                f"DuoAttention layer {layer_index} has invalid KV-head IDs"
            )
        head_order = tuple(sorted(retrieval)) + tuple(
            h for h in range(num_kv_heads) if h not in retrieval
        )

        q_size, kv_size = num_heads * head_dim, num_kv_heads * head_dim
        qkv_proj = getattr(attention, "qkv_proj", None)
        o_proj = getattr(attention, "o_proj", None)
        hidden_size = getattr(attention, "hidden_size", None)
        if type(hidden_size) is not int or hidden_size <= 0:
            raise ValueError(
                f"DuoAttention layer {layer_index} has invalid hidden size"
            )
        qkv_weight = _validate_weight(
            getattr(qkv_proj, "weight", None),
            (q_size + 2 * kv_size, hidden_size),
            f"layer {layer_index} QKV weight",
        )
        output_weight = _validate_weight(
            getattr(o_proj, "weight", None),
            (hidden_size, q_size),
            f"layer {layer_index} O weight",
        )
        qkv_bias = getattr(qkv_proj, "bias", None)
        if qkv_bias is not None:
            _validate_weight(
                qkv_bias, (q_size + 2 * kv_size,), f"layer {layer_index} QKV bias"
            )

        heads = torch.tensor(head_order, dtype=torch.long)
        query_group_size = (num_heads // num_kv_heads) * head_dim
        query_indices = (
            heads[:, None] * query_group_size + torch.arange(query_group_size)
        ).flatten()
        kv_indices = (heads[:, None] * head_dim + torch.arange(head_dim)).flatten()
        qkv_indices = torch.cat(
            (query_indices, q_size + kv_indices, q_size + kv_size + kv_indices)
        )
        permutations.append(
            _LayerPermutation(
                impl,
                head_order,
                qkv_weight,
                output_weight,
                qkv_bias,
                query_indices,
                qkv_indices,
            )
        )

    for plan in permutations:
        if plan.head_order != tuple(range(config.num_kv_heads)):
            plan.qkv_weight.copy_(
                plan.qkv_weight.index_select(
                    0, plan.qkv_indices.to(plan.qkv_weight.device)
                )
            )
            plan.output_weight.copy_(
                plan.output_weight.index_select(
                    1, plan.query_indices.to(plan.output_weight.device)
                )
            )
            if plan.qkv_bias is not None:
                plan.qkv_bias.copy_(
                    plan.qkv_bias.index_select(
                        0, plan.qkv_indices.to(plan.qkv_bias.device)
                    )
                )
        plan.impl.duo_head_order = plan.head_order
    return tuple(plan.head_order for plan in permutations)
