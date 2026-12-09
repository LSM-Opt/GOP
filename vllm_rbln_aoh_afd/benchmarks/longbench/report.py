import hashlib
import json
from pathlib import Path
from statistics import mean

from .data import CATEGORIES, TASKS
from .metrics import score_prediction, validate_metric_dependencies


def fingerprint(value) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def read_predictions(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def score_run(run_dir: Path) -> dict:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    common = manifest["common"]
    if fingerprint(common) != manifest["workload_sha256"]:
        raise ValueError("LongBench manifest workload fingerprint does not match")
    validate_metric_dependencies(common["tasks"])
    tasks = {}
    prompt_fingerprints = {}
    for task in common["tasks"]:
        predictions = read_predictions(run_dir / "predictions" / f"{task}.jsonl")
        expected = common["samples"][task]
        if not expected or len(predictions) != len(expected):
            raise ValueError(
                f"{task}: incomplete predictions; refusing a partial score"
            )
        for row, sample in zip(predictions, expected):
            if (
                row["sample_id"] != sample["id"]
                or row["sample_sha256"] != sample["sha256"]
                or row["answers"] != sample["answers"]
                or row.get("all_classes") != sample["all_classes"]
            ):
                raise ValueError(
                    f"{task}: prediction IDs or answers differ from manifest"
                )
        values = [
            score_prediction(task, row["pred"], row["answers"], row.get("all_classes"))
            for row in predictions
        ]
        tasks[task] = {
            "score": round(100 * mean(values), 2),
            "raw_score": 100 * mean(values),
            "samples": len(values),
            "truncated_prompts": sum(row["truncated"] for row in predictions),
            "input_tokens": sum(row["input_tokens"] for row in predictions),
            "output_tokens": sum(row["output_tokens"] for row in predictions),
            "length_limited_outputs": sum(
                row["finish_reason"] == "length" for row in predictions
            ),
        }
        prompt_fingerprints[task] = fingerprint(
            [(row["sample_id"], row["prompt_sha256"]) for row in predictions]
        )
    categories = {
        category: round(mean(tasks[task]["score"] for task in members), 2)
        for category, members in CATEGORIES.items()
        if all(task in tasks for task in members)
    }
    complete_benchmark = set(tasks) == set(TASKS) and all(
        tasks[task]["samples"] == common["dataset_counts"][task] for task in TASKS
    )
    result = {
        "mode": manifest["mode"],
        "workload_sha256": manifest["workload_sha256"],
        "prompt_fingerprints": prompt_fingerprints,
        "tasks": tasks,
        "categories": categories,
        "macro_average": round(mean(row["score"] for row in tasks.values()), 2),
        "complete_benchmark": complete_benchmark,
        "scope": "LongBench-v1-21" if complete_benchmark else "subset",
    }
    write_json(run_dir / "results.json", result)
    return result


def compare_runs(output_dir: Path, modes=None) -> dict:
    if modes is None:
        execution_path = output_dir / "execution.json"
        execution = (
            json.loads(execution_path.read_text()) if execution_path.exists() else {}
        )
        modes = execution.get("modes", ("full", "streaming", "aoh"))
    modes = tuple(modes)
    if (
        not modes
        or len(set(modes)) != len(modes)
        or not set(modes) <= {"full", "streaming", "aoh"}
    ):
        raise ValueError("Comparison requires unique full, streaming, or aoh modes")

    results = {mode: score_run(output_dir / mode) for mode in modes}
    baseline = results.get("full", results[modes[0]])
    for mode, result in results.items():
        if result["mode"] != mode:
            raise ValueError(f"{mode}: manifest contains a different attention mode")
        if result["workload_sha256"] != baseline["workload_sha256"]:
            raise ValueError("Cannot compare different models, datasets, or settings")
        if result["prompt_fingerprints"] != baseline["prompt_fingerprints"]:
            raise ValueError("Cannot compare runs with different prompt token IDs")
    comparison = {
        "scope": baseline["scope"],
        "complete_benchmark": baseline["complete_benchmark"],
        "workload_sha256": baseline["workload_sha256"],
        "modes": list(modes),
        "tasks": {
            task: {
                mode: result["tasks"][task]["score"] for mode, result in results.items()
            }
            for task in baseline["tasks"]
        },
        "categories": {
            category: {
                mode: result["categories"][category] for mode, result in results.items()
            }
            for category in baseline["categories"]
        },
        "macro_average": {
            mode: result["macro_average"] for mode, result in results.items()
        },
    }
    write_json(output_dir / "comparison.json", comparison)
    labels = {"full": "Full", "streaming": "StreamingLLM", "aoh": "AoH"}
    lines = [
        f"LongBench v1 comparison ({comparison['scope']})",
        "",
        "| Task | " + " | ".join(labels[mode] for mode in modes) + " |",
        "|---|" + "---:|" * len(modes),
    ]
    for name, scores in comparison["tasks"].items():
        lines.append(
            f"| {name} | " + " | ".join(f"{scores[mode]:.2f}" for mode in modes) + " |"
        )
    scores = comparison["macro_average"]
    lines.append(
        "| Task macro average | "
        + " | ".join(f"{scores[mode]:.2f}" for mode in modes)
        + " |"
    )
    (output_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return comparison
