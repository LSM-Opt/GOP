import argparse
import copy
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import secrets
from contextlib import contextmanager, suppress
from pathlib import Path
from types import SimpleNamespace

from .report import compare_runs, fingerprint, score_run, write_json
from .run import (
    MODES,
    add_workload_arguments,
    configure_environment,
    create_llm,
    generate_result,
    make_policy,
    run_mode,
    resolve_model_path,
    sampling_kwargs,
    source_fingerprints,
)
from .run import (
    parse_args as parse_run_args,
)
from .work_queue import WorkQueue


def select_modes(raw=None):
    modes = list(MODES) if raw is None else [mode.strip() for mode in raw.split(",")]
    if not modes or len(set(modes)) != len(modes) or not set(modes) <= set(MODES):
        raise ValueError("--modes requires unique modes from full,streaming,aoh")
    return modes


def queue_modes(queue, execution, requested=None):
    stored = execution.get("modes")
    manifests = queue.manifests()
    modes = (
        select_modes(",".join(stored))
        if stored is not None
        else [mode for mode in MODES if mode in manifests]
    )
    if not modes or set(modes) != set(manifests):
        raise ValueError("Execution modes differ from the prepared queue")
    if requested is not None and select_modes(requested) != modes:
        raise ValueError("Cannot change modes when resuming a prepared queue")
    return modes


def cpu_bindings(devices, raw=None):
    available = sorted(os.sched_getaffinity(0))
    if raw:
        groups = []
        for group in raw.split(";"):
            cpus = []
            for part in group.split(","):
                ends = [int(value) for value in part.split("-")]
                if len(ends) == 1:
                    cpus.append(ends[0])
                elif len(ends) == 2 and ends[0] <= ends[1]:
                    cpus.extend(range(ends[0], ends[1] + 1))
                else:
                    raise ValueError("Invalid CPU binding")
            groups.append(cpus)
    else:
        groups = [
            available[
                i * len(available) // len(devices) : (i + 1)
                * len(available)
                // len(devices)
            ]
            for i in range(len(devices))
        ]
    flat = [cpu for group in groups for cpu in group]
    if (
        len(groups) != len(devices)
        or any(not group for group in groups)
        or len(flat) != len(set(flat))
        or not set(flat) <= set(available)
    ):
        raise ValueError("CPU bindings must be nonempty, disjoint, and available")
    return dict(zip(devices, groups))


def prepare(args):
    root = args.output_dir
    if (root / "work.sqlite3").exists():
        raise ValueError("Queue already exists; use run --resume")
    if args.data_dir is None:
        raise ValueError("--data-dir is required to prepare a queue")
    modes = select_modes(getattr(args, "modes", None))
    devices = args.devices.split(",")
    if len(set(devices)) != len(devices) or any(not d.isdigit() for d in devices):
        raise ValueError("--devices requires unique numeric NPU IDs")
    bindings = cpu_bindings(devices, args.cpu_bindings)
    run_args = parse_run_args(
        [
            "run",
            "--mode",
            "full",
            "--model",
            args.model,
            "--data-dir",
            str(args.data_dir),
            "--output-dir",
            str(root / "preparation"),
            "--num-threads",
            str(args.num_threads),
            "--device",
            devices[0],
            "--prepare-only",
        ]
    )
    for action in args.workload_actions:
        setattr(run_args, action.dest, getattr(args, action.dest))
    cases = []

    def capture(manifest, data, prepared):
        for task, rows in data.items():
            for index, row in enumerate(rows):
                token_ids, stats = prepared[task][index]
                cases.append(
                    {
                        "task": task,
                        "index": index,
                        "row": row,
                        "token_ids": token_ids,
                        "stats": stats,
                    }
                )

    baseline = run_mode(run_args, on_prepared=capture)
    baseline["common"].pop("device")
    baseline["common"].pop("num_threads")
    baseline["workload_sha256"] = fingerprint(baseline["common"])
    execution = {
        "devices": devices,
        "cpu_bindings": bindings,
        "num_threads": args.num_threads,
        "scheduler": "longest-case-first",
        "modes": modes,
        "duo_layout": args.duo_layout,
        "reorder_heads": {
            mode: int(mode == "aoh" and args.duo_layout == "reordered") for mode in modes
        },
        "compile_slots": args.compile_slots,
        "runtime_evidence": args.runtime_evidence,
    }
    manifests = {}
    for mode in modes:
        run_args.mode = mode
        policy, scores = make_policy(run_args, resolve_model_path(run_args.model, run_args.revision), None)
        manifest = copy.deepcopy(baseline)
        manifest.update(
            mode=mode,
            policy=policy,
            policy_sha256=fingerprint(policy),
            execution={
                **execution,
                "effective_reorder_heads": execution["reorder_heads"][mode],
            },
        )
        manifests[mode] = manifest
        if scores is not None:
            write_json(root / mode / "aoh-scores.json", scores)
    WorkQueue(root / "work.sqlite3").initialize(manifests, cases)
    for mode, manifest in manifests.items():
        write_json(root / mode / "manifest.json", manifest)
        if manifest["policy"] is not None:
            write_json(root / mode / "policy.json", manifest["policy"])
    write_json(root / "execution.json", execution)
    print(f"Prepared {len(cases)} cases x {len(modes)} modes", flush=True)


def verify_sources(queue):
    actual = source_fingerprints()
    for manifest in queue.manifests().values():
        if fingerprint(manifest["common"]) != manifest["workload_sha256"]:
            raise ValueError("Queue workload fingerprint does not match")
        if fingerprint(manifest["policy"]) != manifest["policy_sha256"]:
            raise ValueError("Queue policy fingerprint does not match")
        if manifest["common"]["source_sha256"] != actual:
            raise ValueError("Evaluation source changed since queue preparation")


def worker(args):
    root = args.output_dir
    queue = WorkQueue(root / "work.sqlite3")
    verify_sources(queue)
    manifest = queue.manifests()[args.mode]
    common = manifest["common"]
    configure_environment(args.mode, args.device, common["duo_layout"])
    execution = manifest["execution"]
    os.environ["LONGBENCH_COMPILE_SLOT_DIR"] = str(root / "compile-slots")
    os.environ["LONGBENCH_COMPILE_SLOTS"] = str(execution["compile_slots"])
    if manifest["policy"] is not None:
        policy_path = root / args.mode / "policy.json"
        if json.loads(policy_path.read_text()) != manifest["policy"]:
            raise ValueError("Worker policy file differs from the queue manifest")
        os.environ["VLLM_RBLN_DUO_ATTENTION_CONFIG"] = str(policy_path)
    import torch
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    torch.set_num_threads(args.num_threads)
    model_path = resolve_model_path(common["model"], common["model_revision"])
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    config = SimpleNamespace(**common)
    config.runtime_evidence = (
        root / "runtime" / f"{args.worker_id}.json"
        if execution["runtime_evidence"] else None
    )
    llm = create_llm(config, model_path)
    sampling = {
        task: SamplingParams(**sampling_kwargs(common, task))
        for task in common["max_new_tokens"]
    }
    while (case := queue.claim(args.mode, args.worker_id)) is not None:
        result = generate_result(
            llm,
            sampling[case["task"]],
            tokenizer,
            case["row"],
            case["token_ids"],
            case["stats"],
        )
        queue.complete(args.mode, case["case_id"], args.worker_id, result)


def export_mode(root, queue, mode):
    manifest = queue.manifests()[mode]
    grouped = {task: [] for task in manifest["common"]["tasks"]}
    for row in queue.results(mode):
        grouped[row["task"]].append(row)
    for task, rows in grouped.items():
        expected = manifest["common"]["samples"][task]
        if [row["index"] for row in rows] != list(range(len(expected))):
            raise ValueError(f"{mode}/{task}: incomplete or duplicate case coverage")
        path = root / mode / "predictions" / f"{task}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".jsonl.tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(
                    json.dumps(row["result"], ensure_ascii=False, allow_nan=False)
                    + "\n"
                )
        temporary.replace(path)
    return score_run(root / mode)


def run_controller(args):
    root = args.output_dir
    queue = WorkQueue(root / "work.sqlite3")
    verify_sources(queue)
    execution = json.loads((root / "execution.json").read_text())
    modes = queue_modes(queue, execution, getattr(args, "modes", None))
    session = secrets.token_hex(6)
    live = {}
    state = {
        "state": "running",
        "session": session,
        "workers": {},
        "failures": [],
        "modes": modes,
    }
    status_path = root / "status.json"
    if status_path.exists():
        old = json.loads(status_path.read_text())
        for worker_id in old.get("workers", {}):
            with worker_lock(root, worker_id):
                queue.release_worker(worker_id, "Recovering stopped controller")

    def save():
        state.update(counts=queue.counts())
        write_json(status_path, state)

    def launch(mode, device, attempt):
        worker_id = f"{session}-{mode}-{device}-{attempt}"
        cache_home = root / "caches" / f"npu-{device}"
        environment = os.environ.copy()
        environment.update(
            {
                "PYTHONUNBUFFERED": "1",
                "VLLM_RBLN_NUMA": "0",
                "OMP_NUM_THREADS": str(execution["num_threads"]),
                "MKL_NUM_THREADS": str(execution["num_threads"]),
                "OPENBLAS_NUM_THREADS": str(execution["num_threads"]),
                "RAYON_NUM_THREADS": str(execution["num_threads"]),
                "TOKENIZERS_PARALLELISM": "false",
                "TRITON_HOME": str(cache_home),
                "TRITON_CACHE_DIR": str(cache_home / ".triton" / "cache"),
            }
        )
        cpus = ",".join(map(str, execution["cpu_bindings"][device]))
        command = [
            "taskset",
            "-c",
            cpus,
            sys.executable,
            "-u",
            "-m",
            "benchmarks.longbench.parallel",
            "worker",
            "--output-dir",
            str(root),
            "--mode",
            mode,
            "--device",
            device,
            "--worker-id",
            worker_id,
            "--num-threads",
            str(execution["num_threads"]),
        ]
        log_path = root / "logs" / f"{worker_id}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w") as log:
            process = subprocess.Popen(
                command,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        info = {
            "device": device,
            "mode": mode,
            "attempt": attempt,
            "log": str(log_path.relative_to(root)),
            "state": "running",
        }
        state["workers"][worker_id] = info
        live[worker_id] = process
        print(f"Started {worker_id} cpus={cpus}", flush=True)

    try:
        for mode in modes:
            state["mode"] = mode
            counts = queue.counts()[mode]
            if counts["running"]:
                raise RuntimeError(
                    "Unowned running claims require recovery before resume"
                )
            for device in execution["devices"][: counts["pending"]]:
                launch(mode, device, 0)
            save()
            while live:
                for worker_id, process in list(live.items()):
                    code = process.poll()
                    if code is None:
                        continue
                    del live[worker_id]
                    info = state["workers"][worker_id]
                    info.update(
                        state="completed" if code == 0 else "failed", exit_code=code
                    )
                    if code:
                        error = f"{worker_id} exited with {code}"
                        queue.release_worker(worker_id, error)
                        state["failures"].append(error)
                        print(error, flush=True)
                        if info["attempt"] < 2 and queue.counts()[mode]["pending"]:
                            launch(mode, info["device"], info["attempt"] + 1)
                save()
                if live:
                    time.sleep(5)
            counts = queue.counts()[mode]
            if counts["done"] != counts["total"]:
                raise RuntimeError(
                    f"{mode}: incomplete after worker failures: {counts}"
                )
            export_mode(root, queue, mode)
        compare_runs(root)
        state["state"] = "completed"
    except BaseException as error:
        state.update(state="failed", error=repr(error))
        for worker_id, process in live.items():
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
        for worker_id, process in live.items():
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            queue.release_worker(worker_id, "Controller terminated worker")
        raise
    finally:
        save()


@contextmanager
def worker_lock(root, worker_id):
    if not worker_id or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in worker_id):
        raise ValueError("Invalid worker identifier")
    directory = root / "workers"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{worker_id}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("A worker from the previous controller is still alive") from error
        yield


def main():
    parser = argparse.ArgumentParser(description="Evaluate LongBench cases on independent NPU workers. Run prepare first for CPU-only input preparation; run --resume continues a prepared queue.")
    parser.add_argument("command", choices=("prepare", "run", "status", "worker"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    workload_actions = add_workload_arguments(parser)
    parser.add_argument("--devices", help="Comma-separated available NPU numbers; required for a new queue")
    parser.add_argument("--cpu-bindings", help="Semicolon-separated disjoint CPU lists; defaults to equal available-CPU partitions")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--compile-slots", type=int, default=2, help="Maximum concurrent compiler callbacks across workers")
    parser.add_argument("--runtime-evidence", action="store_true", help="Write optional per-worker KV cache tensor shapes")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--mode", choices=MODES, help="Internal worker mode")
    parser.add_argument("--modes", help="Comma-separated modes for a new queue; default: full,streaming,aoh")
    parser.add_argument("--device", help="Internal worker NPU number")
    parser.add_argument("--worker-id", help="Internal worker identifier")
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    args.workload_actions = workload_actions
    if args.num_threads <= 0 or args.compile_slots <= 0:
        parser.error("Thread and compiler slot counts must be positive")
    if args.command == "worker":
        if not all((args.mode, args.device is not None, args.worker_id)):
            parser.error("Worker needs mode, device, and worker-id")
        with worker_lock(args.output_dir, args.worker_id):
            worker(args)
    elif args.command == "status":
        print(json.dumps(WorkQueue(args.output_dir / "work.sqlite3").counts(), indent=2))
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with (args.output_dir / "controller.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.command == "prepare" or not (args.output_dir / "work.sqlite3").exists():
                if args.devices is None:
                    parser.error("--devices is required for a new queue")
                prepare(args)
            else:
                overrides = {option for action in workload_actions for option in action.option_strings}
                overrides.update({"--devices", "--cpu-bindings", "--num-threads", "--compile-slots", "--runtime-evidence", "--data-dir"})
                supplied = {argument.split("=", 1)[0] for argument in sys.argv[1:]}
                if not args.resume or overrides & supplied:
                    parser.error("Existing queue needs --resume and no workload overrides")
            if args.command == "run":
                run_controller(args)


if __name__ == "__main__":
    main()
