from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, TypeVar

if TYPE_CHECKING:
    import torch
StateT = TypeVar("StateT")


@dataclass(frozen=True)
class FFNPlanEntry:
    request_id: str
    layer_index: int
    phase: str
    step_index: int
    logical_token_count: int
    padded_token_count: int
    shape: tuple[int, int]
    dtype: torch.dtype


@dataclass(frozen=True)
class ModelContract:
    model: str
    revision: str
    config_hash: str
    layer_count: int
    hidden_size: int
    dtype: str
    prefill_bucket: int


def tensor_dtype_name(dtype):
    name = str(dtype).removeprefix("torch.")
    if name not in ("bfloat16", "float16", "float32"):
        raise ValueError("unsupported activation dtype")
    return name


@dataclass(frozen=True)
class PipelineRunResult(Generic[StateT]):
    states: tuple[StateT, ...]
