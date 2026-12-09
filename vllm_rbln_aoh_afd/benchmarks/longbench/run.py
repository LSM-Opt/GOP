import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from .data import (
    load_samples,
    prepare_dataset,
    prepare_prompt,
    select_tasks,
    sha256_file,
)
from .metrics import validate_metric_dependencies
from .report import compare_runs, fingerprint, read_predictions, score_run, write_json

ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).parent / "config"
MAX_NEW_TOKENS = json.loads(
    (CONFIG / "dataset2maxlen.json").read_text(encoding="utf-8")
)
PROMPTS = json.loads((CONFIG / "dataset2prompt.json").read_text(encoding="utf-8"))
MODES = ("full", "streaming", "aoh")
DUO_LAYOUTS = ("grouped", "reordered")


def configure_environment(mode: str, device: str, duo_layout: str = "reordered") -> None:
    if mode not in MODES or duo_layout not in DUO_LAYOUTS:
        raise ValueError("Unknown attention mode or head layout")
    for key in (
        "VLLM_RBLN_DUO_ATTENTION_CONFIG",
        "VLLM_RBLN_FORCE_SLIDING_WINDOW",
        "VLLM_RBLN_ATTN_HEAD_SPLIT",
        "VLLM_RBLN_STREAMLLM_SINK",
    ):
        os.environ.pop(key, None)
    os.environ.update(
        {
            "RBLN_DEVICES": device,
            "VLLM_RBLN_TP_SIZE": "1",
            "VLLM_USE_V1": "1",
            "VLLM_RBLN_USE_VLLM_MODEL": "1",
            "VLLM_RBLN_COMPILE_MODEL": "1",
            "VLLM_RBLN_COMPILE_STRICT_MODE": "1",
            "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
            "RBLN_USE_CUSTOM_KERNEL": "1",
            "VLLM_RBLN_FLASH_CAUSAL_ATTN": "1",
            "VLLM_RBLN_DUO_REORDER_HEADS": (
                "1" if mode == "aoh" and duo_layout == "reordered" else "0"
            ),
            "VLLM_RBLN_BATCH_ATTN_OPT": "0",
            "VLLM_RBLN_ENFORCE_MODEL_FP32": "0",
            "VLLM_RBLN_SAMPLER": "1",
            "VLLM_RBLN_ENABLE_WARM_UP": "1",
            "VLLM_DISABLE_COMPILE_CACHE": "1",
            "HF_HUB_OFFLINE": "1",
            "LONGBENCH_ATTENTION_MODE": mode,
        }
    )


def validate_args(args) -> list[str]:
    tasks = select_tasks(args.tasks)
    if args.compile_slots <= 0:
        raise ValueError("--compile-slots must be positive")
    positive = (
        "max_model_len",
        "max_input_tokens",
        "block_size",
        "chunk_size",
        "num_gpu_blocks",
        "num_threads",
        "streaming_cache_size",
    )
    if any(getattr(args, name) <= 0 for name in positive):
        raise ValueError(
            "Model, cache, input, chunk, and thread sizes must be positive"
        )
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")
    if args.max_new_tokens is not None and args.max_new_tokens <= 0:
        raise ValueError("--max-new-tokens must be positive")
    generation_budget = max(args.max_new_tokens or MAX_NEW_TOKENS[t] for t in tasks)
    if args.max_input_tokens + generation_budget > args.max_model_len:
        raise ValueError("max-input-tokens + generation budget exceeds max-model-len")
    if args.block_size == args.max_model_len or args.chunk_size <= 1:
        raise ValueError(
            "Flash attention needs block-size != model length and chunk > 1"
        )
    window = args.streaming_cache_size
    if (
        not 128 <= window <= 32704
        or window % 64
        or window % args.chunk_size
        or window > args.block_size
        or window + args.chunk_size > 32767
    ):
        raise ValueError(
            "Streaming cache size violates the existing DuoAttention limits"
        )
    if not 0 <= args.aoh_sparsity <= 1 or not math.isfinite(args.aoh_sparsity):
        raise ValueError("--aoh-sparsity must be in [0, 1]")
    required_blocks = math.ceil(args.max_model_len / args.block_size) + 1
    if not required_blocks <= args.num_gpu_blocks <= 32768:
        raise ValueError(f"--num-gpu-blocks must be in [{required_blocks}, 32768]")
    return tasks


def source_fingerprints() -> dict:
    paths = list(Path(__file__).parent.glob("*.py")) + list(CONFIG.glob("*.json"))
    paths += [
        ROOT / "vllm_rbln" / relative
        for relative in (
            "aoh.py",
            "duo_attention.py",
            "duo_attention_reorder.py",
            "rbln_envs.py",
            "models/qwen3.py",
            "v1/attention/backends/flash_attention.py",
            "v1/worker/rbln_model_runner.py",
            "triton_kernels/flash_causal_attention.py",
            "triton_kernels/sliding_window_attention.py",
            "triton_kernels/streaming_llm_attention.py",
        )
    ]
    return {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in paths
    }


def make_policy(
    args, model_path: Path, model_config
) -> tuple[dict | None, dict | None]:
    if args.mode == "full":
        return None, None
    if args.mode == "streaming":
        return {
            "streaming_cache_size": args.streaming_cache_size,
            "default_retrieval_heads": [],
            "layers": {},
        }, None
    from vllm_rbln.aoh import generate_aoh_policy

    policy, scores = generate_aoh_policy(
        str(model_path),
        sparsity=args.aoh_sparsity,
        aggregation=args.aoh_aggregation,
        streaming_cache_size=args.streaming_cache_size,
    )
    scores["checkpoint"] = args.model
    return policy, scores


def create_llm(args, model_path: Path):
    from vllm import LLM

    import vllm_rbln

    vllm_rbln.register_ops()
    from .compile_guard import install as install_compile_guard
    from .sampling_compat import install as install_sampling_compat

    if slot_dir := getattr(args, "compile_slot_dir", None):
        os.environ["LONGBENCH_COMPILE_SLOT_DIR"] = str(slot_dir)
        os.environ["LONGBENCH_COMPILE_SLOTS"] = str(args.compile_slots)
    install_compile_guard()
    install_sampling_compat()
    if evidence_path := getattr(args, "runtime_evidence", None):
        from .runtime_evidence import install

        install(Path(evidence_path), os.environ["LONGBENCH_ATTENTION_MODE"])
    return LLM(
        model=str(model_path),
        max_model_len=args.max_model_len,
        max_num_seqs=1,
        tensor_parallel_size=1,
        block_size=args.block_size,
        enable_chunked_prefill=True,
        max_num_batched_tokens=args.chunk_size,
        enable_prefix_caching=False,
        num_gpu_blocks_override=args.num_gpu_blocks,
        gpu_memory_utilization=0.9,
        seed=args.seed,
        generation_config="vllm",
        dtype="bfloat16",
    )


def sampling_kwargs(common, task) -> dict:
    if task in common.get("task_sampling", {}):
        return dict(common["task_sampling"][task])
    return {
        "temperature": 0,
        "max_tokens": common["max_new_tokens"][task],
        "stop_token_ids": list(common["stop_token_ids"]),
        "seed": common["seed"],
        "repetition_penalty": 1.0,
        "ignore_eos": False,
    }


def task_sampling_settings(tokenizer, budgets, stop_ids, seed) -> dict:
    common = {"max_new_tokens": budgets, "stop_token_ids": stop_ids, "seed": seed}
    settings = {task: sampling_kwargs(common, task) for task in budgets}
    if "samsum" in settings:
        settings["samsum"].update(
            min_tokens=1,
            stop_token_ids=[
                tokenizer.eos_token_id,
                tokenizer.encode("\n", add_special_tokens=False)[-1],
            ],
        )
    return settings


def generate_result(llm, sampling, tokenizer, row, token_ids, stats) -> dict:
    started = time.perf_counter()
    generated = llm.generate(
        [{"prompt_token_ids": token_ids}], sampling, use_tqdm=False
    )[0].outputs[0]
    decoded_text = tokenizer.decode(generated.token_ids, skip_special_tokens=True)
    return {
        "sample_id": str(row["_id"]),
        "sample_sha256": fingerprint(row),
        "prompt_sha256": fingerprint(token_ids),
        "input_tokens": len(token_ids),
        "original_prompt_tokens": stats["original_tokens"],
        "truncated": stats["truncated"],
        "pred": decoded_text.strip(),
        "decoded_text": decoded_text,
        "answers": row["answers"],
        "all_classes": row.get("all_classes", []),
        "length": row.get("length"),
        "output_token_ids": list(generated.token_ids),
        "output_tokens": len(generated.token_ids),
        "finish_reason": generated.finish_reason,
        "stop_reason": generated.stop_reason,
        "generation_seconds": time.perf_counter() - started,
    }


def run_mode(args, *, on_prepared=None) -> dict:
    tasks = validate_args(args)
    configure_environment(args.mode, args.device, args.duo_layout)
    validate_metric_dependencies(tasks)
    import torch
    from transformers import AutoConfig, AutoTokenizer

    torch.set_num_threads(args.num_threads)
    model_path = resolve_model_path(args.model, args.revision)
    dataset_metadata = args.data_dir / "dataset.json"
    dataset_version = {}
    if dataset_metadata.is_file():
        dataset_version = json.loads(dataset_metadata.read_text())
    resolved_dataset_revision = dataset_version.get("resolved_revision")
    if (args.dataset_revision and resolved_dataset_revision
            and args.dataset_revision != resolved_dataset_revision):
        raise ValueError("Dataset revision differs from --dataset-revision")
    model_config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    if model_config.model_type != "qwen3":
        raise ValueError("This LongBench runner currently supports Qwen3 dense models")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    data = {task: load_samples(args.data_dir, task) for task in tasks}
    dataset_counts = {task: len(rows) for task, rows in data.items()}
    data = {
        task: rows[: args.limit] if args.limit else rows for task, rows in data.items()
    }
    if any(not rows for rows in data.values()):
        raise ValueError("Selected LongBench tasks must contain at least one sample")
    policy, scores = make_policy(args, model_path, model_config)
    stop_ids = {tokenizer.eos_token_id}
    generation_config = model_path / "generation_config.json"
    if generation_config.exists():
        eos = json.loads(generation_config.read_text()).get("eos_token_id")
        stop_ids.update(eos if isinstance(eos, list) else [eos])
    stop_ids.discard(None)
    print(f"{args.mode}: checking checkpoint and workload fingerprints", flush=True)
    common = {
        "model": args.model,
        "model_revision": (
            model_path.name if model_path.parent.name == "snapshots" else args.revision
        ),
        "dataset_revision": args.dataset_revision or resolved_dataset_revision,
        "tasks": tasks,
        "dataset_counts": dataset_counts,
        "samples": {
            task: [
                {
                    "id": str(row["_id"]),
                    "sha256": fingerprint(row),
                    "answers": row["answers"],
                    "all_classes": row.get("all_classes", []),
                }
                for row in rows
            ]
            for task, rows in data.items()
        },
        "max_model_len": args.max_model_len,
        "max_input_tokens": args.max_input_tokens,
        "max_new_tokens": {
            task: args.max_new_tokens or MAX_NEW_TOKENS[task] for task in tasks
        },
        "block_size": args.block_size,
        "chunk_size": args.chunk_size,
        "num_gpu_blocks": args.num_gpu_blocks,
        "streaming_cache_size": args.streaming_cache_size,
        "sink_size": 64,
        "aoh_sparsity": args.aoh_sparsity,
        "aoh_aggregation": args.aoh_aggregation,
        "duo_layout": args.duo_layout,
        "seed": args.seed,
        "temperature": 0,
        "stop_token_ids": sorted(stop_ids),
        "prompt_style": "aoh-qwen3-raw",
        "prediction_postprocess": "AoH strip; unstripped decoded_text also retained",
        "generation_protocol": "official-v1",
        "min_tokens_dtype_compat": True,
        "standard_mlp": True,
        "dtype": "bfloat16",
        "device": args.device,
        "num_threads": args.num_threads,
        "source_sha256": source_fingerprints(),
        "checkpoint_metadata_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [*model_path.glob("*.json"), *model_path.glob("*.txt")]
        },
        "checkpoint_weights_sha256": {
            p.name: sha256_file(p) for p in model_path.glob("*.safetensors")
        },
        "versions": {
            name: importlib.metadata.version(name)
            for name in (
                "torch",
                "transformers",
                "vllm",
                "rebel-compiler",
                "jieba",
                "rouge",
                "fuzzywuzzy",
            )
        },
    }
    common["task_sampling"] = task_sampling_settings(
        tokenizer, common["max_new_tokens"], sorted(stop_ids), args.seed
    )
    manifest = {
        "mode": args.mode,
        "common": common,
        "workload_sha256": fingerprint(common),
        "policy": policy,
        "policy_sha256": fingerprint(policy),
    }
    run_dir = args.output_dir / args.mode
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists():
        if not args.resume:
            raise ValueError(
                f"{run_dir} already contains a run; use --resume or a new directory"
            )
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError(
                "Resume settings, data, policy, checkpoint, or source changed"
            )
    elif run_dir.exists() and any(run_dir.iterdir()):
        raise ValueError(
            "Cannot resume an output directory without its original manifest"
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(manifest_path, manifest)
    if policy is not None:
        policy_path = run_dir / "policy.json"
        write_json(policy_path, policy)
        os.environ["VLLM_RBLN_DUO_ATTENTION_CONFIG"] = str(policy_path.resolve())
        from vllm_rbln.duo_attention import load_duo_attention_config

        load_duo_attention_config.cache_clear()
        load_duo_attention_config(
            str(policy_path.resolve()),
            model_config.num_hidden_layers,
            model_config.num_key_value_heads,
        )
        if scores is not None:
            write_json(run_dir / "aoh-scores.json", scores)
    prepared = {}
    for task, rows in data.items():
        prepared[task] = []
        for row in rows:
            token_ids, stats = prepare_prompt(
                tokenizer, PROMPTS[task].format(**row), args.max_input_tokens
            )
            prepared[task].append((token_ids, stats))
    write_json(
        run_dir / "prepared.json",
        {
            "mode": args.mode,
            "workload_sha256": manifest["workload_sha256"],
            "tasks": {
                task: {
                    "samples": len(entries),
                    "truncated": sum(stats["truncated"] for _, stats in entries),
                    "max_input_tokens": max(len(ids) for ids, _ in entries),
                    "prompt_fingerprint": fingerprint([ids for ids, _ in entries]),
                }
                for task, entries in prepared.items()
            },
        },
    )
    if on_prepared is not None:
        on_prepared(manifest, data, prepared)
    if args.prepare_only:
        print(
            f"{args.mode}: inputs and policy prepared in {run_dir}; no NPU inference",
            flush=True,
        )
        return manifest
    existing = {}
    for task, rows in data.items():
        existing[task] = read_predictions(run_dir / "predictions" / f"{task}.jsonl")
        if len(existing[task]) > len(rows):
            raise ValueError(f"{task}: too many existing predictions")
        for index, cached in enumerate(existing[task]):
            expected = common["samples"][task][index]
            if (
                cached["sample_id"] != expected["id"]
                or cached["sample_sha256"] != expected["sha256"]
                or cached["prompt_sha256"] != fingerprint(prepared[task][index][0])
            ):
                raise ValueError(
                    f"{task}: existing predictions do not match this workload"
                )
    if all(len(existing[t]) == len(data[t]) for t in tasks):
        return score_run(run_dir)
    from vllm import SamplingParams

    llm = create_llm(args, model_path)
    for task, rows in data.items():
        sampling = SamplingParams(**sampling_kwargs(common, task))
        output_path = run_dir / "predictions" / f"{task}.jsonl"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("a", encoding="utf-8") as stream:
            for index in range(len(existing[task]), len(rows)):
                row = rows[index]
                token_ids, stats = prepared[task][index]
                result = generate_result(
                    llm, sampling, tokenizer, row, token_ids, stats
                )
                stream.write(
                    json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n"
                )
                stream.flush()
    return score_run(run_dir)


def resolve_model_path(model, revision=None):
    path = Path(model).expanduser()
    if not path.is_dir():
        from huggingface_hub import snapshot_download

        path = Path(snapshot_download(model, revision=revision, local_files_only=True))
    return path.resolve()


def add_workload_arguments(parser):
    before = len(parser._actions)
    parser.add_argument("--model", default="Qwen/Qwen3-4B", help="Cached model ID or local checkpoint directory")
    parser.add_argument("--revision", help="Pinned model revision; only cached checkpoints are used")
    parser.add_argument("--dataset-revision", help="Expected dataset revision; checked against dataset.json when available")
    parser.add_argument("--tasks", default="all", help="Comma-separated LongBench v1 tasks, or all 21")
    parser.add_argument("--limit", type=int, help="First N examples per task; omit for full evaluation")
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--max-input-tokens", type=int, default=32000)
    parser.add_argument("--max-new-tokens", type=int, help="Override task-specific generation limits")
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--num-gpu-blocks", type=int, default=48)
    parser.add_argument("--streaming-cache-size", type=int, default=1024, help="Sink plus rolling window capacity; sink is 64 tokens")
    parser.add_argument("--aoh-sparsity", type=float, default=0.5, help="Fraction of KV heads assigned to streaming")
    parser.add_argument("--aoh-aggregation", choices=("mean", "min", "max"), default="mean")
    parser.add_argument("--duo-layout", choices=DUO_LAYOUTS, default="reordered", help="Grouped calls, with optional AoH weight reordering")
    parser.add_argument("--seed", type=int, default=42)
    return parser._actions[before:]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="LongBench v1 on Qwen3: full, StreamingLLM and weight-selected AoH.")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Download/extract official LongBench v1 JSONL")
    prepare.add_argument("--data-dir", type=Path, required=True)
    prepare.add_argument("--archive", type=Path, help="Use an existing data.zip instead of downloading")
    prepare.add_argument("--revision", default="5e628be450b7e67fb7ae6e201bd6d8f7056f7672", help="Dataset revision")
    run = commands.add_parser("run", help="Run each selected mode in a separate process")
    add_workload_arguments(run)
    run.add_argument("--mode", choices=(*MODES, "all"), default="all")
    run.add_argument("--data-dir", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--device", required=True, help="NPU number")
    run.add_argument("--num-threads", type=int, default=4)
    run.add_argument("--compile-slot-dir", type=Path, help="Optional shared lock directory to limit concurrent compilers")
    run.add_argument("--compile-slots", type=int, default=2)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--runtime-evidence", type=Path, help="Optional output JSON for KV cache tensor shapes")
    run.add_argument("--prepare-only", action="store_true", help="Prepare inputs and policy without NPU inference")
    score = commands.add_parser("score", help="Re-score one completed mode")
    score.add_argument("--run-dir", type=Path, required=True)
    compare = commands.add_parser("compare", help="Score matching completed modes")
    compare.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main():
    args = parse_args()
    if args.command == "prepare":
        print(
            json.dumps(
                prepare_dataset(args.data_dir, args.revision, args.archive), indent=2
            )
        )
    elif args.command == "score":
        print(json.dumps(score_run(args.run_dir), indent=2))
    elif args.command == "compare":
        print(json.dumps(compare_runs(args.output_dir), indent=2))
    elif args.mode == "all":
        validate_args(args)
        for mode in MODES:
            command = [
                sys.executable,
                "-m",
                "benchmarks.longbench",
                "run",
                "--mode",
                mode,
            ]
            for name, value in vars(args).items():
                if name in ("command", "mode") or value is None or value is False:
                    continue
                if name == "runtime_evidence":
                    value = value.with_name(value.stem + "-" + mode + value.suffix)
                command.append("--" + name.replace("_", "-"))
                if value is not True:
                    command.append(str(value))
            subprocess.run(command, check=True)
        if not args.prepare_only:
            print(json.dumps(compare_runs(args.output_dir), indent=2))
    else:
        run_mode(args)


if __name__ == "__main__":
    main()
