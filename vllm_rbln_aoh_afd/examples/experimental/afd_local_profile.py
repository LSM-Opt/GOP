from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True)
class LocalProfile:
    microbatch_size: int
    pipeline_depth: int
    devices: tuple[int, ...]
    attention_rsd: ClassVar[int] = 4
    ffn_rsd: ClassVar[int] = 4
    prompt_tokens: ClassVar[int] = 2048
    generated_tokens: ClassVar[int] = 512
    max_model_len: ClassVar[int] = 4096
    chunks: ClassVar[int] = 16

    def __post_init__(self):
        if (
            len(self.devices) not in (8, 16)
            or len(set(self.devices)) != len(self.devices)
            or any(type(d) is not int or d < 0 for d in self.devices)
        ):
            raise ValueError("distinct nonnegative NPU IDs required")
        if type(self.pipeline_depth) is not int or self.pipeline_depth not in (2, 3):
            raise ValueError("pipeline depth must be 2 or 3")
        expected = 24 if len(self.devices) == 8 else 54
        if type(self.microbatch_size) is not int or self.requests != expected:
            raise ValueError("8/16 NPU requires 24/54 requests")

    @property
    def attention_devices(self):
        return list(self.devices[:4])

    @property
    def ffn_devices(self):
        return list(self.devices[-4:])

    @property
    def visible_devices(self):
        return list(self.devices)

    @property
    def requests(self):
        return self.pipeline_depth * self.microbatch_size

    @property
    def ffn_batch_size(self):
        return self.microbatch_size

    @property
    def ffn_rows(self):
        return (self.microbatch_size, self.microbatch_size * 128)

    @property
    def kv_blocks(self):
        return self.requests * 4

    @property
    def logical_ffn_counts(self):
        return dict(
            prefill=16 * self.pipeline_depth * 24, decode=511 * self.pipeline_depth * 24
        )
