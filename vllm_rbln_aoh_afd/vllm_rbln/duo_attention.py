import json
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path


DUO_SINK_SIZE = 64


@dataclass(frozen=True)
class DuoAttentionConfig:
    num_layers: int
    num_kv_heads: int
    default_retrieval_heads: tuple[int, ...]
    layer_retrieval_heads: tuple[tuple[int, ...], ...]
    streaming_cache_size: int = 1024

    @property
    def has_streaming_heads(self) -> bool:
        return any(
            len(heads) < self.num_kv_heads for heads in self.layer_retrieval_heads
        )

    def retrieval_heads_for_layer(self, layer_index: int) -> tuple[int, ...]:
        if type(layer_index) is not int or not 0 <= layer_index < self.num_layers:
            raise ValueError(
                f"DuoAttention layer index must be in [0, {self.num_layers}), "
                f"got {layer_index!r}"
            )
        return self.layer_retrieval_heads[layer_index]


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate DuoAttention JSON key: {key!r}")
        result[key] = value
    return result


def _head_ids(value: object, name: str, num_kv_heads: int) -> tuple[int, ...]:
    if not isinstance(value, list):
        raise ValueError(f"DuoAttention {name} must be a list of KV-head IDs")
    if any(type(head) is not int or not 0 <= head < num_kv_heads for head in value):
        raise ValueError(
            f"DuoAttention {name} must contain integer KV-head IDs "
            f"in [0, {num_kv_heads})"
        )
    if len(set(value)) != len(value):
        raise ValueError(f"DuoAttention {name} contains duplicate KV-head IDs")
    return tuple(value)


@cache
def load_duo_attention_config(
    path: str, num_layers: int, num_kv_heads: int
) -> DuoAttentionConfig:
    for name, value in (("num_layers", num_layers), ("num_kv_heads", num_kv_heads)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"DuoAttention {name} must be a positive integer")
    try:
        policy = json.loads(
            Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_object
        )
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot load DuoAttention config {path!r}: {exc}") from exc
    if not isinstance(policy, dict):
        raise ValueError("DuoAttention config must be a JSON object")
    unknown = set(policy) - {
        "streaming_cache_size",
        "default_retrieval_heads",
        "layers",
    }
    if unknown:
        raise ValueError(f"Unknown DuoAttention config keys: {sorted(unknown)}")
    if "default_retrieval_heads" not in policy:
        raise ValueError("DuoAttention config requires default_retrieval_heads")

    cache_size = policy.get("streaming_cache_size", 1024)
    if (
        type(cache_size) is not int
        or cache_size <= DUO_SINK_SIZE
        or cache_size > 32767
        or cache_size % DUO_SINK_SIZE
    ):
        raise ValueError(
            "DuoAttention streaming_cache_size must be a multiple of 64 "
            "between 128 and 32704, including the 64 sink tokens"
        )
    default = _head_ids(
        policy["default_retrieval_heads"], "default_retrieval_heads", num_kv_heads
    )
    layers = policy.get("layers", {})
    if not isinstance(layers, dict):
        raise ValueError("DuoAttention layers must map layer indices to KV-head lists")
    resolved = [default] * num_layers
    for layer, heads in layers.items():
        if re.fullmatch(r"0|[1-9][0-9]*", layer) is None or int(layer) >= num_layers:
            raise ValueError(
                f"DuoAttention layer key must be a decimal index in "
                f"[0, {num_layers}), got {layer!r}"
            )
        resolved[int(layer)] = _head_ids(heads, f"layers[{layer!r}]", num_kv_heads)
    return DuoAttentionConfig(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        default_retrieval_heads=default,
        layer_retrieval_heads=tuple(resolved),
        streaming_cache_size=cache_size,
    )
