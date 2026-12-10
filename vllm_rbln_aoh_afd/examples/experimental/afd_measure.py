import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

from afd_common import _source_hashes, parse_devices, write_json
from afd_cpu_placement import parse_cpu_mask
from afd_request_batch import RequestBatch

ROOT = Path(__file__).resolve().parents[2]


def order(requests):
    if requests == 24:
        return [("native", 1), ("depth3", 1), ("depth2", 1)]
    return [
        ("native", 1),
        ("depth3", 1),
        ("depth2", 1),
        ("depth2", 2),
        ("depth3", 2),
        ("native", 2),
    ]


def command(args, arm, output):
    prefix = ["taskset", "-c", args.cpu_affinity, sys.executable, "-u"]
    script = ROOT / "examples/experimental"
    common = [
        "--manifest",
        str(args.manifest.resolve()),
        "--devices",
        args.devices,
        "--output",
        str(output),
    ]
    if arm == "native":
        return prefix + [
            str(script / "afd_native.py"),
            *common,
            "--cpu-affinity",
            args.cpu_affinity,
        ]
    return prefix + [
        str(script / "afd_generate.py"),
        *common,
        "--warmup",
        str(args.warmup.resolve()),
        "--depth",
        arm[-1],
    ]


def state():
    data = json.loads(subprocess.check_output(["rbln-stat", "--json"], text=True))
    return dict(
        contexts=len(data["contexts"]),
        memory={str(d["npu"]): int(d["memory"]["used"]) for d in data["devices"]},
    )


def idle(value):
    return value["contexts"] == 0 and all(x == 0 for x in value["memory"].values())


def policy(cpus):
    governors = {
        str(c): (
            Path(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_governor")
            .read_text()
            .strip()
        )
        for c in cpus
    }
    if any(v != "performance" for v in governors.values()):
        raise RuntimeError("performance governor required")
    return governors


def summarize(rows):
    medians = {
        arm: {
            phase: statistics.median(run["seconds"][phase] for run in runs)
            for phase in ("prefill", "decode")
        }
        for arm, runs in rows.items()
    }
    return dict(
        medians=medians,
        native_change_percent={
            arm: {
                phase: 100 * (value / medians["native"][phase] - 1)
                for phase, value in values.items()
            }
            for arm, values in medians.items()
            if arm != "native"
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--warmup", type=Path, required=True)
    parser.add_argument("--devices", required=True)
    parser.add_argument("--cpu-affinity", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    batch = RequestBatch(args.manifest)
    requests = len(batch.records)
    devices = parse_devices(args.devices, 8 if requests == 24 else 16)
    if devices != tuple(range(devices[0], devices[0] + len(devices))) or devices[
        0
    ] % len(devices):
        parser.error("Native requires an aligned contiguous device group")
    cpus = parse_cpu_mask(args.cpu_affinity)
    if not cpus or not set(cpus) <= os.sched_getaffinity(0):
        parser.error("allowed CPU affinity required")
    commands = [
        dict(
            arm=arm,
            repeat=repeat,
            command=command(args, arm, args.output_dir / f"{arm}-r{repeat}.json"),
        )
        for arm, repeat in order(requests)
    ]
    if args.plan_only:
        print(json.dumps(commands, indent=2))
        return
    args.output_dir.mkdir(parents=True, exist_ok=False)
    frozen = _source_hashes()
    write_json(
        args.output_dir / "plan.json",
        dict(commands=commands, source=frozen, devices=devices, cpus=cpus),
    )
    rows = {name: [] for name in ("native", "depth2", "depth3")}
    env = os.environ | dict(
        PYTHONPATH=str(ROOT),
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    for item in commands:
        arm, repeat = item["arm"], item["repeat"]
        before = state()
        if not idle(before) or _source_hashes() != frozen:
            raise RuntimeError("NPUs occupied or sources changed")
        governors = policy(cpus)
        subprocess.run(["rbln-smi"], check=True)
        started = time.monotonic()
        record = dict(before=before, governors=governors)
        try:
            with (args.output_dir / f"{arm}-r{repeat}.log").open("x") as log:
                completed = subprocess.run(
                    item["command"],
                    cwd=ROOT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=args.timeout,
                )
            record["returncode"] = completed.returncode
            if completed.returncode:
                raise RuntimeError("inference failed")
            row = json.loads((args.output_dir / f"{arm}-r{repeat}.json").read_text())
            tokens = row["generated_token_ids"]
            if (
                row["status"] != "complete"
                or len(tokens) != requests
                or any(len(v) != 512 for v in tokens)
                or row.get("pending", 0) != 0
            ):
                raise RuntimeError("incomplete generation")
            rows[arm].append(dict(repeat=repeat, seconds=row["seconds"]))
        finally:
            record.update(
                after=state(),
                elapsed_seconds=time.monotonic() - started,
                source_unchanged=_source_hashes() == frozen,
            )
            write_json(args.output_dir / f"{arm}-r{repeat}-run.json", record)
        if not idle(record["after"]) or not record["source_unchanged"]:
            raise RuntimeError("cleanup or source integrity failed")
        policy(cpus)
    result = summarize(rows)
    write_json(args.output_dir / "comparison.json", dict(runs=rows, **result))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
