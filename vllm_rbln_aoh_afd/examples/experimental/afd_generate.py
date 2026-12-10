import argparse
from pathlib import Path

from afd_common import parse_devices, set_environment, write_json
from afd_request_batch import RequestBatch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--warmup", type=Path, required=True)
    parser.add_argument("--devices", required=True)
    parser.add_argument("--depth", type=int, choices=(2, 3), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    batch = RequestBatch(args.manifest)
    count = len(batch.records)
    devices = parse_devices(args.devices, 8 if count == 24 else 16)
    set_environment(",".join(map(str, devices)))
    if count == 54:
        from afd_attention_replicas import run

        result = run(batch, args.warmup, devices, args.depth)
    else:
        from afd_attention_generation import run
        from afd_local_optimized import OptimizedBackend, capture_graphs
        from afd_local_profile import LocalProfile
        from afd_workload_warmup import WorkloadWarmupInputs

        profile = LocalProfile(
            microbatch_size=24 // args.depth, pipeline_depth=args.depth, devices=devices
        )
        warmup = WorkloadWarmupInputs(args.warmup, profile, batch)
        backend = OptimizedBackend(profile, warmup)
        try:
            with capture_graphs(backend):
                result = run(backend, batch)
            backend.validate_completion()
        finally:
            backend.shutdown()
    write_json(args.output, result)
    print(result["seconds"], flush=True)


if __name__ == "__main__":
    main()
