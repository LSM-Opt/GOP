import hashlib
import json
from pathlib import Path

from afd_common import DEFAULT_MODEL, REVISION, digest


def file_sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


class RequestBatch:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.data = json.loads(self.path.read_text())
        self.records = self.data["requests"]
        if (
            self.data["model_id"] != DEFAULT_MODEL
            or self.data["revision"] != REVISION
            or self.data["prompt_tokens"] != 2048
            or self.data["generated_tokens"] != 512
            or len(self.records) not in (24, 54)
        ):
            raise ValueError("unsupported workload")
        self.prompt_ids = [r["prompt_token_ids"] for r in self.records]
        if any(
            len(row) != 2048 or any(type(i) is not int or i < 0 for i in row)
            for row in self.prompt_ids
        ):
            raise ValueError("invalid prompt tokens")
        recipe = json.loads(
            Path(__file__).with_name("afd_data").joinpath("workloads.json").read_text()
        )
        expected = recipe["workloads"][f"b{len(self.records)}"]["input_ids_sha256"]
        if digest(self.prompt_ids) != expected:
            raise ValueError("input token IDs or order changed")
        self.prompts = [
            (self.path.parent / r["prompt_file"]).read_bytes().decode("utf-8")
            for r in self.records
        ]
        if any(
            hashlib.sha256(p.encode()).hexdigest() != r["prompt_sha256"]
            for p, r in zip(self.prompts, self.records)
        ):
            raise ValueError("prompt bytes changed")
        self.generated_tokens = 512

    def validate_tokenizer(self, tokenizer):
        if any(
            tokenizer.encode(p, add_special_tokens=False) != ids
            for p, ids in zip(self.prompts, self.prompt_ids)
        ):
            raise ValueError("tokenizer IDs changed")


def prefill_lane_groups(hidden, microbatch_size, depth):
    if hidden.shape[0] != microbatch_size * depth:
        raise ValueError("prefill request count mismatch")
    return tuple(
        tuple(
            hidden[lane : lane + 1]
            for lane in range(mb * microbatch_size, (mb + 1) * microbatch_size)
        )
        for mb in range(depth)
    )
