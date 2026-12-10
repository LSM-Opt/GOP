from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import nn
DEFAULT_MODEL = "Qwen/Qwen1.5-MoE-A2.7B"
REVISION = "1a758c50ecb6350748b9ce0a99d2352fd9fc11c9"


def _resolve_local_snapshot(model: str, revision: str | None) -> Path:
    candidate = Path(model)
    if candidate.is_dir():
        return candidate.resolve()
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(repo_id=model, revision=revision, local_files_only=True)
    ).resolve()


def _set_poc_environment() -> None:
    required = {
        "VLLM_USE_V1": "1",
        "VLLM_RBLN_USE_VLLM_MODEL": "1",
        "VLLM_RBLN_COMPILE_MODEL": "1",
        "VLLM_RBLN_COMPILE_STRICT_MODE": "1",
        "VLLM_RBLN_AUTO_PORT": "0",
    }
    aliases = {"1": {"1", "true"}, "0": {"0", "false"}}
    for name, expected in required.items():
        actual = os.environ.get(name)
        if actual is not None and actual.lower() not in aliases[expected]:
            raise ValueError(
                f"{name}"
                "="
                f"{actual!r}"
                " conflicts with this compile smoke test; expected "
                f"{expected!r}"
            )
        os.environ[name] = expected


def _find_decoder_layers(model: nn.Module):
    candidates = [
        "model.layers",
        "model.model.layers",
        "language_model.model.layers",
        "language_model.layers",
    ]
    for path in candidates:
        value = model
        try:
            for name in path.split("."):
                value = getattr(value, name)
        except AttributeError:
            continue
        if len(value) > 0:
            return (value, path)
    raise RuntimeError(
        "Could not find decoder layers in loaded model; tried " + ", ".join(candidates)
    )


def _process_group_options() -> dict[str, list[int]]:
    from vllm.distributed import get_dp_group, get_pp_group, get_tp_group

    process_group_dict: dict[str, list[int]] = {}
    for group in (get_tp_group(), get_pp_group(), get_dp_group()):
        process_group_dict[group.device_group.group_name] = group.ranks
        process_group_dict[group.cpu_group.group_name] = group.ranks
    return process_group_dict


def _make_minimal_kv_cache_config(vllm_config, kv_cache_spec, num_blocks: int):
    from vllm.v1.core.kv_cache_utils import get_kv_cache_configs

    if not kv_cache_spec:
        raise RuntimeError("loaded Attention layer did not register a KV-cache spec")
    vllm_config.cache_config.num_gpu_blocks_override = num_blocks
    required_bytes = sum(
        spec.max_memory_usage_bytes(vllm_config) for spec in kv_cache_spec.values()
    )
    config = get_kv_cache_configs(vllm_config, [kv_cache_spec], [required_bytes])[0]
    if config.num_blocks != num_blocks:
        raise RuntimeError(
            "expected "
            f"{num_blocks}"
            " KV-cache blocks for smoke test, got "
            f"{config.num_blocks}"
        )
    return (config, required_bytes)


def _minimal_ffn_plan(
    request_id,
    prefill_chunk_lengths,
    decode_steps,
    layer_count,
    microbatch_size,
    hidden_size,
    dtype,
):
    from vllm_rbln.experimental.afd.contracts import FFNPlanEntry

    windows = [
        ("prefill", step, length * microbatch_size)
        for (step, length) in enumerate(prefill_chunk_lengths)
    ] + [("decode", step, microbatch_size) for step in range(decode_steps)]
    return tuple(
        FFNPlanEntry(
            request_id=request_id,
            layer_index=layer,
            phase=phase,
            step_index=step,
            logical_token_count=rows,
            padded_token_count=rows,
            shape=(rows, hidden_size),
            dtype=dtype,
        )
        for (phase, step, rows) in windows
        for layer in range(layer_count)
    )


def _source_hashes():
    root = Path(__file__).resolve().parents[2]
    paths = sorted(
        {
            *root.joinpath("vllm_rbln").rglob("*.py"),
            *root.joinpath("examples/experimental").glob("afd_*.py"),
        }
    )
    paths.extend(sorted(root.joinpath("examples/experimental/afd_data").glob("*.json")))
    paths.append(root / "pyproject.toml")
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in paths
    }


def parse_devices(value, count):
    devices = tuple(int(v) for v in value.split(","))
    if (
        len(devices) != count
        or len(set(devices)) != count
        or any(v < 0 for v in devices)
    ):
        raise ValueError(f"exactly {count} distinct nonnegative NPU IDs required")
    return devices


def digest(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def set_environment(devices, rsd=4, *, native=False):
    os.environ.update(
        VLLM_USE_V1="1",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_RBLN_USE_VLLM_MODEL="1",
        VLLM_RBLN_COMPILE_MODEL="1",
        VLLM_RBLN_COMPILE_STRICT_MODE="1",
        VLLM_RBLN_AUTO_PORT="0",
        VLLM_DISABLE_COMPILE_CACHE="1",
        VLLM_RBLN_FLASH_CAUSAL_ATTN="1",
        VLLM_RBLN_USE_MOE_TOKENS_MASK="0",
        VLLM_RBLN_BATCH_ATTN_OPT="0",
        VLLM_RBLN_TP_SIZE=str(rsd),
        RBLN_DEVICES=devices,
        RBLN_RUNTIME_TIMER="0",
        RBLN_USE_CUSTOM_KERNEL="0",
        RBLN_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        VLLM_RBLN_STREAMLLM_SINK="0",
        VLLM_RBLN_ATTN_HEAD_SPLIT="0",
        VLLM_RBLN_DUO_REORDER_HEADS="0",
    )
    os.environ.pop("VLLM_RBLN_FORCE_SLIDING_WINDOW", None)
    os.environ.pop("VLLM_RBLN_DUO_ATTENTION_CONFIG", None)
    if native:
        os.environ["VLLM_RBLN_SAMPLER"] = "1"
