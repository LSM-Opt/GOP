import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.attention_metrics import RequestRecorder, summarize_repeats, summarize_request

PROMPT = (
    "The quick brown fox jumps over the lazy dog. "
    "This is a deterministic attention performance measurement.\n"
)


def parser():
    result = argparse.ArgumentParser(
        description=(
            "Measure whole-model NPU prefill seconds, decode milliseconds per token, "
            "and request wall seconds. Three alternating-order repetitions follow "
            "512/2048-token warmups. Sixty-four output tokens give 63 decode steps."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    result.add_argument("--mode", choices=("full", "aoh", "streaming"), required=True)
    result.add_argument("--duo-layout", choices=("grouped", "reordered"),
                        default="reordered", help="Grouped calls with optional AoH weight reordering")
    result.add_argument("--device", required=True, help="One available NPU index")
    result.add_argument("--output-dir", type=Path, required=True,
                        help="New result directory; compiler caches stay below this directory")
    result.add_argument("--model", default="Qwen/Qwen3-4B", help="Cached model ID or local checkpoint directory")
    result.add_argument("--revision", default="1cfa9a7208912126459214e8b04321603b3df60c",
                        help="Locally cached model revision; ignored for local directories")
    result.add_argument("--policy", type=Path, help="Optional explicit AoH KV-head policy JSON")
    result.add_argument("--lengths", nargs="+", type=int, default=[512, 1024, 2048, 8192, 16384, 32000],
                        help="Input token counts; decode begins after this many prompt tokens")
    result.add_argument("--repeats", type=int, default=3)
    result.add_argument("--output-tokens", type=int, default=64, help="Forced generation length, ignoring EOS")
    result.add_argument("--max-model-len", type=int, default=32768)
    result.add_argument("--block-size", type=int, default=1024)
    result.add_argument("--chunk-size", type=int, default=128)
    result.add_argument("--num-gpu-blocks", type=int, default=48, help="Preallocated KV blocks; vLLM uses this name on NPU too")
    result.add_argument("--streaming-cache-size", type=int, default=1024, help="Streaming tokens, including the fixed 64-token sink")
    result.add_argument("--aoh-sparsity", type=float, default=0.5)
    result.add_argument("--aoh-aggregation", choices=("mean", "min", "max"), default="mean")
    result.add_argument("--seed", type=int, default=42)
    result.add_argument("--num-threads", type=int, default=4)
    result.add_argument("--cpu-affinity", help="Optional comma-separated CPU indices or ranges, e.g. 4-7")
    return result


def validate_args(args):
    if not args.device.isdecimal():
        raise ValueError("--device must identify one NPU index")
    if args.policy is not None and args.mode != "aoh":
        raise ValueError("--policy requires --mode aoh")
    if any(getattr(args, name) <= 0 for name in (
        "repeats", "max_model_len", "block_size", "chunk_size", "num_gpu_blocks", "num_threads"
    )) or args.output_tokens < 2:
        raise ValueError("Sizes must be positive; --output-tokens must be at least 2")
    if len(set(args.lengths)) != len(args.lengths) or any(n <= 0 for n in args.lengths):
        raise ValueError("--lengths must contain distinct positive input lengths")
    if max(*args.lengths, 2048) + args.output_tokens > args.max_model_len:
        raise ValueError("Input/warmup plus output tokens exceed --max-model-len")
    if args.block_size == args.max_model_len or args.chunk_size <= 1:
        raise ValueError("Flash attention requires block-size != max-model-len and chunk-size > 1")
    if not math.ceil(args.max_model_len / args.block_size) + 1 <= args.num_gpu_blocks <= 32768:
        raise ValueError("Insufficient or unsupported KV block count")
    window = args.streaming_cache_size
    if not 128 <= window <= 32704 or window % 64 or window % args.chunk_size or window > args.block_size or window + args.chunk_size > 32767:
        raise ValueError("Streaming cache size violates the kernel layout constraints")
    if not math.isfinite(args.aoh_sparsity) or not 0 <= args.aoh_sparsity <= 1:
        raise ValueError("--aoh-sparsity must be in [0, 1]")


def logical_kv(args, config, policy):
    layers = config.num_hidden_layers
    heads = config.num_key_value_heads
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    retrieval = ([heads] * layers if policy is None else
                 [len(policy.retrieval_heads_for_layer(i)) for i in range(layers)])
    full_tokens = args.num_gpu_blocks * args.block_size
    bytes_per_head_token = 2 * head_dim * 2
    full = layers * heads * full_tokens * bytes_per_head_token
    actual = sum(r * full_tokens + (heads - r) * args.streaming_cache_size for r in retrieval) * bytes_per_head_token
    return {
        "description": "Logical BF16 KV tensor capacity, excluding weights, host storage and runtime allocations",
        "full_gib": full / 2**30,
        "selected_gib": actual / 2**30,
        "all_streaming_gib": layers * heads * args.streaming_cache_size * bytes_per_head_token / 2**30,
        "retrieval_heads_per_layer": retrieval,
        "num_layers": layers, "num_kv_heads": heads, "head_dim": head_dim,
    }


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        validate_args(args)
    except ValueError as exc:
        cli.error(str(exc))
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        cli.error("--output-dir must be empty to keep samples and caches isolated")
    if args.cpu_affinity:
        cpus = set()
        try:
            for part in args.cpu_affinity.split(","):
                ends = part.split("-")
                if len(ends) > 2 or int(ends[0]) > int(ends[-1]):
                    raise ValueError
                cpus.update(range(int(ends[0]), int(ends[-1]) + 1))
        except ValueError:
            cli.error("--cpu-affinity expects comma-separated CPU indices or ranges")
        if not cpus or not cpus <= os.sched_getaffinity(0):
            cli.error("--cpu-affinity is outside this process's available CPUs")
        os.sched_setaffinity(0, cpus)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir.resolve()
    cache_home = output / "cache"
    os.environ.update({key: str(args.num_threads) for key in (
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS"
    )})
    os.environ.update({
        "TOKENIZERS_PARALLELISM": "false", "VLLM_RBLN_NUMA": "0",
        "TRITON_HOME": str(cache_home), "TRITON_CACHE_DIR": str(cache_home / ".triton" / "cache"),
    })
    from benchmarks.longbench.run import configure_environment, create_llm, make_policy, source_fingerprints
    configure_environment(args.mode, args.device, args.duo_layout)
    os.environ.update(VLLM_RBLN_METRICS="1", RBLN_RUNTIME_TIMER="1")
    for key in ("LONGBENCH_RUNTIME_EVIDENCE", "LONGBENCH_COMPILE_SLOT_DIR", "LONGBENCH_COMPILE_SLOTS"):
        os.environ.pop(key, None)

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoTokenizer

    torch.set_num_threads(args.num_threads)
    model_path = Path(args.model)
    if not model_path.is_dir():
        model_path = Path(snapshot_download(args.model, revision=args.revision, local_files_only=True))
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if args.policy is None:
        policy_json, _ = make_policy(args, model_path, config)
    else:
        policy_json = json.loads(args.policy.read_text(encoding="utf-8"))
    policy = None
    if policy_json is not None:
        from vllm_rbln.duo_attention import load_duo_attention_config
        policy_path = output / "policy.json"
        write_json(policy_path, policy_json)
        policy = load_duo_attention_config(str(policy_path), config.num_hidden_layers, config.num_key_value_heads)
        if policy.streaming_cache_size != args.streaming_cache_size:
            cli.error("Policy streaming cache size differs from --streaming-cache-size")
        os.environ["VLLM_RBLN_DUO_ATTENTION_CONFIG"] = str(policy_path)

    import rebel
    import vllm_rbln
    from vllm import SamplingParams
    from vllm_rbln.v1.worker.metrics import PerformanceTracker

    vllm_rbln.register_ops()
    source_hashes = source_fingerprints()
    for name in ("bench_attention.py", "attention_metrics.py"):
        source_hashes["benchmarks/" + name] = hashlib.sha256((ROOT / "benchmarks" / name).read_bytes()).hexdigest()
    metadata = {
        "mode": args.mode, "duo_layout": args.duo_layout,
        "grouped_heads": args.mode != "full",
        "reordered_weights": os.environ["VLLM_RBLN_DUO_REORDER_HEADS"] == "1",
        "revision": args.revision, "model_config_sha256": hashlib.sha256((model_path / "config.json").read_bytes()).hexdigest(),
        "config": {key: getattr(args, key) for key in (
            "max_model_len", "block_size", "chunk_size", "num_gpu_blocks", "streaming_cache_size",
            "seed", "num_threads", "lengths", "repeats", "output_tokens", "aoh_sparsity", "aoh_aggregation"
        )},
        "dtype": "bfloat16", "tensor_parallel_size": 1, "batch_size": 1,
        "warmup_input_tokens": [512, 2048], "sink_tokens": 64,
        "versions": {name: importlib.metadata.version(name) for name in ("rebel-compiler", "torch", "vllm", "transformers")},
        "source_sha256": source_hashes,
        "logical_kv": logical_kv(args, config, policy),
        "timer_units": "Raw SDK device/host/CCL microseconds; step latency seconds",
        "completed": False,
    }
    write_json(output / "summary.json", metadata)
    base_ids = tokenizer.encode(PROMPT, add_special_tokens=False)
    if not base_ids:
        raise RuntimeError("Tokenizer returned an empty synthetic prompt")

    def tokens(length):
        return (base_ids * math.ceil(length / len(base_ids)))[:length]

    sampling = SamplingParams(temperature=0, seed=args.seed, max_tokens=args.output_tokens, ignore_eos=True)
    samples = []
    with RequestRecorder(rebel, PerformanceTracker) as recorder:
        llm = create_llm(args, model_path)
        for length in (512, 2048):
            llm.generate([{"prompt_token_ids": tokens(length)}], sampling, use_tqdm=False)
        with (output / "requests.jsonl").open("w", encoding="utf-8") as stream:
            for repeat in range(args.repeats):
                for length in args.lengths if repeat % 2 == 0 else reversed(args.lengths):
                    ids = tokens(length)
                    row = {"repeat": repeat, "input_tokens": length,
                           "input_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                           "steps": [], "captures": []}
                    recorder.active = row
                    started = time.perf_counter()
                    try:
                        generated = llm.generate([{"prompt_token_ids": ids}], sampling, use_tqdm=False)[0].outputs[0]
                        row["wall_seconds"] = time.perf_counter() - started
                    finally:
                        recorder.active = None
                    row.update(output_tokens=len(generated.token_ids), output_token_ids=list(generated.token_ids))
                    row["metrics"] = summarize_request(row, args.chunk_size, args.output_tokens)
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()
                    samples.append(row)
    metadata.update(completed=True, groups=summarize_repeats(samples))
    metadata["passed_checks"] = not any(r["metrics"]["problems"] for r in samples)
    write_json(output / "summary.json", metadata)
    print(json.dumps({"logical_kv": metadata["logical_kv"], "groups": metadata["groups"],
                      "passed_checks": metadata["passed_checks"]}, indent=2), flush=True)
    if not metadata["passed_checks"]:
        raise SystemExit("Request/timer consistency checks failed; see summary.json")


if __name__ == "__main__":
    main()
