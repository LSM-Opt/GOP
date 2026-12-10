import json
from pathlib import Path

import torch
from afd_common import _resolve_local_snapshot, digest
from afd_request_batch import file_sha256
from safetensors import safe_open


class WorkloadWarmupInputs:
    def __init__(self, path, profile, batch):
        self.profile = profile
        self.path = Path(path)
        with safe_open(self.path, framework="pt") as source:
            meta = source.metadata()
            expected = dict(
                schema="afd.warmup.v3",
                model_id=batch.data["model_id"],
                revision=batch.data["revision"],
                input_ids_sha256=digest(batch.prompt_ids),
            )
            if any(meta.get(k) != v for k, v in expected.items()):
                raise ValueError("warmup input provenance mismatch")
            snapshot = _resolve_local_snapshot(
                batch.data["model_id"], batch.data["revision"]
            )
            if meta["config_sha256"] != file_sha256(snapshot / "config.json"):
                raise ValueError("warmup model config mismatch")
            self.first_token_ids = json.loads(meta["first_token_ids"])
            vocab = json.loads((snapshot / "config.json").read_text())["vocab_size"]
            if len(self.first_token_ids) != profile.requests or any(
                type(t) is not int or not 0 <= t < vocab for t in self.first_token_ids
            ):
                raise ValueError("invalid first decode inputs")
            keys = {
                f"{phase}.{layer}"
                for phase in ("prefill", "decode")
                for layer in range(24)
            }
            if set(source.keys()) != keys:
                raise ValueError("warmup layer/phase mismatch")
            self.tensors = {}
            for key in sorted(keys):
                value = source.get_tensor(key)
                shape = (
                    profile.requests,
                    128 if key.startswith("prefill.") else 1,
                    2048,
                )
                if (
                    value.shape != shape
                    or value.dtype != torch.bfloat16
                    or not bool(torch.isfinite(value).all())
                ):
                    raise ValueError("invalid warmup activation")
                self.tensors[key] = value

    def make_input(self, layer, rows):
        if layer not in range(24) or rows not in self.profile.ffn_rows:
            raise ValueError("warmup route outside compiled profile")
        batch = self.profile.ffn_batch_size
        phase = "decode" if rows == batch else "prefill"
        return (
            self.tensors[f"{phase}.{layer}"][:batch, : rows // batch]
            .reshape(rows, 2048)
            .clone()
        )
