import argparse
import os
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from afd_common import (
    _resolve_local_snapshot,
    parse_devices,
    set_environment,
    write_json,
)
from afd_cpu_placement import parse_cpu_mask, reconcile_affinity
from afd_request_batch import RequestBatch


class PhaseClock:
    def __init__(self):
        self.enabled = False
        self.progress = defaultdict(int)
        self.starts = {}
        self.ends = {}
        self.local = threading.local()

    @contextmanager
    def install(self, runner_class):
        original_execute = runner_class.execute_model
        original_sample = runner_class.sample_tokens

        def execute(runner, scheduler, *args, **kwargs):
            self.local.phase = None
            if not self.enabled or not scheduler.num_scheduled_tokens:
                return original_execute(runner, scheduler, *args, **kwargs)
            phases = {
                "prefill" if self.progress[str(key)] < 2048 else "decode"
                for key in scheduler.num_scheduled_tokens
            }
            if len(phases) != 1:
                raise RuntimeError("mixed prefill/decode schedule")
            phase = phases.pop()
            self.local.phase = None
            if phase not in self.starts:
                self.starts[phase] = time.monotonic_ns()
            result = original_execute(runner, scheduler, *args, **kwargs)
            for key, count in scheduler.num_scheduled_tokens.items():
                self.progress[str(key)] += count
            self.local.phase = phase
            return result

        def sample(runner, *args, **kwargs):
            phase = getattr(self.local, "phase", None)
            self.local.phase = None
            state = getattr(runner, "execute_model_state", None)
            logits = state[1] if state is not None else None
            measured = (
                self.enabled
                and phase is not None
                and logits is not None
                and logits.shape[0] > 0
            )
            result = original_sample(runner, *args, **kwargs)
            if measured:
                self.ends[phase] = time.monotonic_ns()
            return result

        with (
            patch.object(runner_class, "execute_model", execute),
            patch.object(runner_class, "sample_tokens", sample),
        ):
            yield

    def seconds(self):
        if set(self.starts) != {"prefill", "decode"} or set(self.ends) != set(
            self.starts
        ):
            raise RuntimeError("missing successful phase boundaries")
        if any(self.ends[p] <= self.starts[p] for p in self.starts):
            raise RuntimeError("invalid phase duration")
        return {p: (self.ends[p] - self.starts[p]) / 1e9 for p in self.starts}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--devices", required=True)
    parser.add_argument("--cpu-affinity", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    batch = RequestBatch(args.manifest)
    requests = len(batch.records)
    rsd = 8 if requests == 24 else 16
    devices = parse_devices(args.devices, rsd)
    if devices != tuple(range(devices[0], devices[0] + rsd)) or devices[0] % rsd:
        parser.error("Native requires an aligned contiguous RSD group")
    cpus = parse_cpu_mask(args.cpu_affinity)
    if not cpus or not set(cpus) <= os.sched_getaffinity(0):
        parser.error("allowed CPU affinity required")
    os.sched_setaffinity(0, cpus)
    moe_mask = os.environ.get("VLLM_RBLN_USE_MOE_TOKENS_MASK")
    set_environment(str(devices[0] // rsd), rsd, native=True)
    if moe_mask is None:
        os.environ.pop("VLLM_RBLN_USE_MOE_TOKENS_MASK")
    else:
        os.environ["VLLM_RBLN_USE_MOE_TOKENS_MASK"] = moe_mask
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.distributed import cleanup_dist_env_and_memory
    from vllm.inputs.data import TokensPrompt

    __import__("vllm_rbln.forward_context")

    from vllm_rbln.experimental.afd.runtime_controls import install_runtime_controls
    from vllm_rbln.v1.worker.rbln_model_runner import RBLNModelRunner

    install_runtime_controls()
    snapshot = _resolve_local_snapshot(batch.data["model_id"], batch.data["revision"])
    batch.validate_tokenizer(
        AutoTokenizer.from_pretrained(snapshot, local_files_only=True, use_fast=True)
    )
    clock = PhaseClock()
    try:
        with clock.install(RBLNModelRunner):
            llm = LLM(
                model=str(snapshot),
                dtype="bfloat16",
                max_model_len=4096,
                block_size=1024,
                num_gpu_blocks_override=requests * 4 + 1,
                enable_chunked_prefill=True,
                enable_prefix_caching=False,
                max_num_batched_tokens=128,
                long_prefill_token_threshold=128,
                max_num_seqs=requests,
                trust_remote_code=True,
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                data_parallel_size=1,
                enable_expert_parallel=False,
                seed=0,
            )
            if (
                llm.llm_engine.vllm_config.cache_config.num_gpu_blocks
                != requests * 4 + 1
            ):
                raise RuntimeError("Native KV pool changed")
            if os.environ.get("RBLN_DEVICES") != ",".join(map(str, devices)):
                raise RuntimeError("Native device group changed")
            reconcile_affinity(cpus)
            prompts = [TokensPrompt(prompt_token_ids=ids) for ids in batch.prompt_ids]
            sampling = SamplingParams(
                temperature=0, max_tokens=512, ignore_eos=True, seed=0
            )
            clock.enabled = True
            try:
                outputs = llm.generate(prompts, sampling, use_tqdm=False)
            finally:
                clock.enabled = False
        tokens = [list(o.outputs[0].token_ids) for o in outputs]
        if len(tokens) != requests or any(len(row) != 512 for row in tokens):
            raise RuntimeError("incomplete Native generation")
        write_json(
            args.output,
            dict(
                status="complete",
                seconds=clock.seconds(),
                requests=requests,
                generated_token_ids=tokens,
            ),
        )
    finally:
        cleanup_dist_env_and_memory(shutdown_ray=True)


if __name__ == "__main__":
    main()
