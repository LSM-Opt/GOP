import argparse
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open

from vllm_rbln.duo_attention import DUO_SINK_SIZE

AOH_REFERENCE = (
    "https://github.com/ernie-research/AoH/tree/"
    "5a0085dd94c698bafcb15c6e1fc60a1bf7c5291c"
)


def _positive_int(value: object, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"AoH {name} must be a positive integer")
    return value


def _validate_selection(sparsity: float, aggregation: str) -> None:
    if (
        type(sparsity) not in (int, float)
        or not math.isfinite(sparsity)
        or not 0 <= sparsity <= 1
    ):
        raise ValueError("AoH sparsity must be a finite number in [0, 1]")
    if aggregation not in ("mean", "min", "max"):
        raise ValueError("AoH aggregation must be mean, min, or max")


@torch.inference_mode()
def query_effective_ranks(
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    num_attention_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> torch.Tensor:
    for name, value in (
        ("num_attention_heads", num_attention_heads),
        ("num_kv_heads", num_kv_heads),
        ("head_dim", head_dim),
    ):
        _positive_int(value, name)
    if num_attention_heads % num_kv_heads:
        raise ValueError("AoH query head count must be divisible by KV head count")
    if (
        q_weight.ndim != 2
        or k_weight.ndim != 2
        or q_weight.shape[0] != num_attention_heads * head_dim
        or k_weight.shape != (num_kv_heads * head_dim, q_weight.shape[1])
        or q_weight.shape[1] == 0
    ):
        raise ValueError(
            "AoH Q/K weight shape does not match the model head dimensions"
        )
    groups = num_attention_heads // num_kv_heads
    for weight in (q_weight, k_weight):
        if not weight.is_floating_point():
            raise ValueError("AoH requires floating-point, non-quantized Q/K weights")
    q = q_weight.detach().to(device="cpu", dtype=torch.float32)
    k = k_weight.detach().to(device="cpu", dtype=torch.float32)
    if not torch.isfinite(q).all() or not torch.isfinite(k).all():
        raise ValueError("AoH Q/K weights must be finite in FP32")
    q = q.reshape(num_kv_heads, groups, head_dim, -1)
    k = k.reshape(num_kv_heads, head_dim, -1)
    ranks = []
    for kv_head in range(num_kv_heads):
        kk = k[kv_head] @ k[kv_head].T

        for query in q[kv_head]:
            proxy = (query @ query.T) @ kk
            if not torch.isfinite(proxy).all():
                raise ValueError("AoH Q/K Gram product overflowed in FP32")
            spectrum = torch.sqrt(torch.linalg.eigvals(proxy).abs().real + 1e-12)
            probabilities = spectrum / spectrum.sum()
            rank = torch.exp(-(probabilities * torch.log(probabilities + 1e-12)).sum())
            if not torch.isfinite(rank):
                raise ValueError("AoH effective rank is not finite")
            ranks.append(rank.item())
    return torch.tensor(ranks, dtype=torch.float64)


def classify_layer(
    query_ranks: torch.Tensor,
    num_kv_heads: int,
    sparsity: float = 0.5,
    aggregation: str = "mean",
) -> tuple[list[int], list[float]]:
    _validate_selection(sparsity, aggregation)
    _positive_int(num_kv_heads, "num_kv_heads")
    if (
        query_ranks.ndim != 1
        or query_ranks.numel() == 0
        or query_ranks.numel() % num_kv_heads
        or not torch.isfinite(query_ranks).all()
        or (query_ranks <= 0).any()
    ):
        raise ValueError("AoH query ranks must be positive, finite, and form KV groups")
    groups = query_ranks.to(device="cpu", dtype=torch.float64).reshape(num_kv_heads, -1)
    if aggregation == "mean":
        scores = groups.mean(dim=1)
    elif aggregation == "min":
        scores = groups.amin(dim=1)
    else:
        scores = groups.amax(dim=1)

    count = max(0, min(num_kv_heads, round((1 - sparsity) * num_kv_heads)))
    ordered = sorted(range(num_kv_heads), key=lambda head: (scores[head].item(), head))
    return sorted(ordered[:count]), scores.tolist()


def _checkpoint_path(model: str, revision: str | None) -> Path:
    local_path = Path(model).expanduser()
    if local_path.is_dir():
        return local_path.resolve()
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model, revision=revision, local_files_only=True))


def _weight_map(checkpoint: Path) -> dict[str, str]:
    index = checkpoint / "model.safetensors.index.json"
    if index.is_file():
        mapping = json.loads(index.read_text(encoding="utf-8")).get("weight_map")
        if not isinstance(mapping, dict):
            raise ValueError("AoH safetensors index must contain a weight_map")
        return mapping
    weights = checkpoint / "model.safetensors"
    if not weights.is_file():
        raise ValueError("AoH requires model.safetensors or its sharded index")
    with safe_open(weights, framework="pt", device="cpu") as handle:
        keys = handle.keys()
        return {key: weights.name for key in keys}


def generate_aoh_policy(
    model: str,
    *,
    sparsity: float = 0.5,
    aggregation: str = "mean",
    streaming_cache_size: int = 1024,
    revision: str | None = None,
) -> tuple[dict, dict]:
    _validate_selection(sparsity, aggregation)
    if (
        type(streaming_cache_size) is not int
        or not DUO_SINK_SIZE < streaming_cache_size <= 32704
        or streaming_cache_size % DUO_SINK_SIZE
    ):
        raise ValueError(
            "AoH streaming_cache_size must be a multiple of 64 in [128, 32704]"
        )
    checkpoint = _checkpoint_path(model, revision)
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") not in ("llama", "qwen2", "qwen3"):
        raise ValueError("AoH supports separate Q/K weights in llama, qwen2, and qwen3")
    if config.get("quantization_config") is not None:
        raise ValueError("AoH requires non-quantized checkpoint weights")
    layers = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
    heads = _positive_int(config.get("num_attention_heads"), "num_attention_heads")
    kv_heads = _positive_int(config.get("num_key_value_heads", heads), "num_kv_heads")
    hidden_size = _positive_int(config.get("hidden_size"), "hidden_size")
    if heads % kv_heads:
        raise ValueError("AoH query head count must be divisible by KV head count")
    head_dim = config.get("head_dim")
    if head_dim is None:
        if hidden_size % heads:
            raise ValueError(
                "AoH needs explicit head_dim when hidden_size % heads != 0"
            )
        head_dim = hidden_size // heads
    head_dim = _positive_int(head_dim, "head_dim")
    mapping = _weight_map(checkpoint)
    policy = {
        "streaming_cache_size": streaming_cache_size,
        "default_retrieval_heads": [],
        "layers": {},
    }
    report = {
        "algorithm": "aoh",
        "reference": AOH_REFERENCE,
        "checkpoint": str(model),
        "resolved_checkpoint": str(checkpoint),
        "revision": revision,
        "sparsity": sparsity,
        "aggregation": aggregation,
        "streaming_cache_size": streaming_cache_size,
        "num_layers": layers,
        "num_attention_heads": heads,
        "num_kv_heads": kv_heads,
        "head_dim": head_dim,
        "retrieval_heads_per_layer": round((1 - sparsity) * kv_heads),
        "score_dtype": "float32",
        "aggregation_dtype": "float64",
        "qk_norm_and_rope": False,
        "layers": [],
    }
    for layer in range(layers):
        weights = []
        for projection in ("q", "k"):
            key = f"model.layers.{layer}.self_attn.{projection}_proj.weight"
            filename = mapping.get(key)
            if not isinstance(filename, str):
                raise ValueError(f"AoH missing separate projection weight: {key}")
            with safe_open(
                checkpoint / filename, framework="pt", device="cpu"
            ) as handle:
                weight = handle.get_tensor(key)
            if weight.ndim != 2 or weight.shape[1] != hidden_size:
                raise ValueError(f"AoH weight shape does not match hidden_size: {key}")
            weights.append(weight)
        ranks = query_effective_ranks(*weights, heads, kv_heads, head_dim)
        retrieval, scores = classify_layer(ranks, kv_heads, sparsity, aggregation)
        policy["layers"][str(layer)] = retrieval
        report["layers"].append(
            {
                "layer": layer,
                "query_effective_ranks": ranks.tolist(),
                "kv_effective_ranks": scores,
                "retrieval_heads": retrieval,
                "streaming_heads": [h for h in range(kv_heads) if h not in retrieval],
            }
        )
    return policy, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify KV heads from checkpoint Q/K weights using AoH.")
    parser.add_argument(
        "--model", required=True, help="Local checkpoint or cached HF ID"
    )
    parser.add_argument("--revision", help="Revision of a locally cached HF snapshot")
    parser.add_argument("--sparsity", type=float, default=0.5)
    parser.add_argument("--aggregation", choices=("mean", "min", "max"), default="mean")
    parser.add_argument("--streaming-cache-size", type=int, default=1024)
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument(
        "--output", type=Path, required=True, help="DuoAttention policy JSON"
    )
    parser.add_argument(
        "--report", type=Path, help="Optional per-head score report JSON"
    )
    args = parser.parse_args()
    if args.report is not None and args.report.resolve() == args.output.resolve():
        parser.error("--output and --report must be different paths")
    torch.set_num_threads(_positive_int(args.num_threads, "num_threads"))
    policy, report = generate_aoh_policy(
        args.model,
        sparsity=args.sparsity,
        aggregation=args.aggregation,
        streaming_cache_size=args.streaming_cache_size,
        revision=args.revision,
    )
    for path, contents in ((args.output, policy), (args.report, report)):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n")
    print(
        f"AoH: {report['num_layers']} layers, "
        f"{report['retrieval_heads_per_layer']}/{report['num_kv_heads']} "
        f"retrieval KV heads per layer; policy: {args.output}"
    )


if __name__ == "__main__":
    main()
