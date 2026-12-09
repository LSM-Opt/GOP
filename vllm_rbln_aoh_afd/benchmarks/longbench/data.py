import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

CONFIG_DIR = Path(__file__).with_name("config")
PROMPTS = json.loads((CONFIG_DIR / "dataset2prompt.json").read_text(encoding="utf-8"))
MAX_GENERATION = json.loads(
    (CONFIG_DIR / "dataset2maxlen.json").read_text(encoding="utf-8")
)
TASKS = tuple(PROMPTS)
CATEGORIES = {
    "SQA": ("narrativeqa", "qasper", "multifieldqa_en", "multifieldqa_zh"),
    "MQA": ("hotpotqa", "2wikimqa", "musique", "dureader"),
    "Summ": ("gov_report", "qmsum", "multi_news", "vcsum"),
    "Fewshot": ("trec", "triviaqa", "samsum", "lsht"),
    "Synthetic": ("passage_count", "passage_retrieval_en", "passage_retrieval_zh"),
    "Code": ("lcc", "repobench-p"),
}


def select_tasks(raw: str) -> list[str]:
    if raw.strip() == "all":
        return list(TASKS)
    tasks = [task.strip() for task in raw.split(",")]
    unknown = set(tasks) - set(TASKS)
    if unknown:
        raise ValueError(f"Unknown LongBench tasks: {sorted(unknown)}")
    if len(set(tasks)) != len(tasks):
        raise ValueError("LongBench tasks must not contain duplicates")
    return tasks


def task_path(data_dir: Path, task: str) -> Path:
    if task not in TASKS:
        raise ValueError(f"Unknown LongBench task: {task}")
    candidates = [
        Path(data_dir) / f"{task}.jsonl",
        Path(data_dir) / "data" / f"{task}.jsonl",
    ]
    found = [path for path in candidates if path.is_file()]
    if len(found) > 1:
        raise ValueError(
            f"Ambiguous LongBench data: both {found[0]} and {found[1]} exist"
        )
    if found:
        return found[0]
    raise FileNotFoundError(
        f"LongBench data missing: {candidates[0]} (or {candidates[1]}). "
        "Run the prepare command or extract the official data.zip first."
    )


def load_samples(data_dir: Path, task: str, limit: int | None = None) -> list[dict]:
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("LongBench sample limit must be a positive integer")
    path = task_path(data_dir, task)
    samples, identifiers = [], set()
    with path.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            try:
                sample = json.loads(line)
                if not isinstance(sample, dict):
                    raise ValueError("expected a JSON object")
                for field in ("context", "input"):
                    if not isinstance(sample.get(field), str):
                        raise ValueError(f"{field} must be a string")
                answers = sample.get("answers")
                if (
                    not isinstance(answers, list)
                    or not answers
                    or not all(isinstance(answer, str) for answer in answers)
                ):
                    raise ValueError("answers must be a nonempty list of strings")
                if sample.get("dataset", task) != task:
                    raise ValueError(f"dataset must be {task!r}")
                if sample.get("all_classes") is None:
                    sample["all_classes"] = []
                classes = sample["all_classes"]
                if not isinstance(classes, list) or not all(
                    isinstance(item, str) for item in classes
                ):
                    raise ValueError("all_classes must be a list of strings")
                sample.setdefault("_id", str(index))
                identifier = sample["_id"]
                if not isinstance(identifier, str) or not identifier:
                    raise ValueError("_id must be a nonempty string")
                if identifier in identifiers:
                    raise ValueError(f"duplicate _id: {identifier!r}")
                identifiers.add(identifier)
            except (ValueError, TypeError) as error:
                raise ValueError(
                    f"Invalid LongBench row {path}:{index + 1}: {error}"
                ) from error
            samples.append(sample)
            if limit is not None and len(samples) >= limit:
                break
    if not samples:
        raise ValueError(f"LongBench task has no samples: {path}")
    return samples


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_dataset(
    data_dir: Path, revision: str = "main", archive: Path | None = None
) -> dict:

    data_dir = Path(data_dir).expanduser().absolute()
    resolved_revision = None
    if archive is None:
        from huggingface_hub import hf_hub_download

        archive = Path(
            hf_hub_download(
                "THUDM/LongBench", "data.zip", repo_type="dataset", revision=revision
            )
        )

        if archive.parent.parent.name == "snapshots":
            resolved_revision = archive.parent.name
        source = f"https://huggingface.co/datasets/THUDM/LongBench/resolve/{revision}/data.zip"
        requested_revision = revision
    else:
        archive = Path(archive).expanduser().resolve()
        source, requested_revision = archive.name, None
    archive_digest = sha256_file(archive)
    manifest_path = data_dir / "dataset.json"
    if data_dir.exists() and any(data_dir.iterdir()):
        if manifest_path.is_file():
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if existing.get("archive_sha256") == archive_digest and all(
                (data_dir / f"{task}.jsonl").is_file()
                and sha256_file(data_dir / f"{task}.jsonl")
                == existing.get("task_sha256", {}).get(task)
                for task in TASKS
            ):
                return existing
        raise FileExistsError(
            f"Refusing to overwrite different or modified LongBench data at {data_dir}"
        )
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".longbench-", dir=data_dir.parent
    ) as temporary:
        staging = Path(temporary) / "data"
        staging.mkdir()
        counts, checksums = {}, {}
        with zipfile.ZipFile(archive) as zipped:
            names = zipped.namelist()
            for task in TASKS:
                member = f"data/{task}.jsonl"
                if names.count(member) != 1:
                    raise ValueError(
                        f"LongBench archive must contain exactly one {member}"
                    )

                path = staging / f"{task}.jsonl"
                with zipped.open(member) as src, path.open("wb") as dst:
                    for chunk in iter(lambda: src.read(1024 * 1024), b""):
                        dst.write(chunk)
                counts[task] = len(load_samples(staging, task))
                checksums[task] = sha256_file(path)
        manifest = {
            "source": source,
            "requested_revision": requested_revision,
            "resolved_revision": resolved_revision,
            "archive_sha256": archive_digest,
            "task_counts": counts,
            "task_sha256": checksums,
        }
        (staging / "dataset.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if data_dir.exists():
            data_dir.rmdir()
        staging.rename(data_dir)
    return manifest


def prepare_prompt(
    tokenizer, prompt: str, max_input_tokens: int
) -> tuple[list[int], dict]:
    if type(max_input_tokens) is not int or max_input_tokens <= 0:
        raise ValueError("max_input_tokens must be a positive integer")
    token_ids = list(
        tokenizer(prompt, truncation=False, add_special_tokens=True).input_ids
    )
    original_tokens = len(token_ids)
    truncated = original_tokens > max_input_tokens
    if truncated:
        half = max_input_tokens // 2
        tail = token_ids[-half:] if half else []
        prompt = tokenizer.decode(
            token_ids[: max(1, half)], skip_special_tokens=True
        ) + tokenizer.decode(tail, skip_special_tokens=True)
        token_ids = list(
            tokenizer(prompt, truncation=False, add_special_tokens=True).input_ids
        )

    fallback = len(token_ids) > max_input_tokens
    if fallback:
        front = (max_input_tokens + 1) // 2
        back = max_input_tokens // 2
        token_ids = token_ids[:front] + (token_ids[-back:] if back else [])
    if not token_ids:
        raise ValueError("LongBench prompt tokenized to an empty input")
    return token_ids, {
        "original_tokens": original_tokens,
        "truncated": truncated,
        "final_tokens": len(token_ids),
        "retokenization_trimmed": fallback,
    }
