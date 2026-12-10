from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import Any, Literal

import numpy as np
import torch
from vllm.v1.attention.backends.utils import CommonAttentionMetadata


def _checked_int(
    name: str, value: object, *, minimum: int = 0, maximum_exclusive: int | None = None
) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {result}")
    if maximum_exclusive is not None and result >= maximum_exclusive:
        raise ValueError(f"{name} must be less than {maximum_exclusive}, got {result}")
    return result


def _validate_token_id(name: str, value: object, vocab_size: int | None) -> int:
    maximum = (
        None
        if vocab_size is None
        else _checked_int("vocab_size", vocab_size, minimum=1)
    )
    return _checked_int(name, value, maximum_exclusive=maximum)


def _validate_host_token_tensor(
    token_ids: torch.Tensor, *, vocab_size: int | None
) -> torch.Tensor:
    if not isinstance(token_ids, torch.Tensor):
        raise TypeError(
            f"token_ids must be a torch.Tensor, got {type(token_ids).__name__}"
        )
    if token_ids.device.type != "cpu":
        raise ValueError("token_ids must be a CPU tensor for host-staged AFD")
    if token_ids.dtype is not torch.long:
        raise TypeError(f"token_ids must have dtype torch.int64, got {token_ids.dtype}")
    if token_ids.ndim != 1:
        raise ValueError(
            f"token_ids must have one-dimensional shape, got {tuple(token_ids.shape)}"
        )
    if token_ids.numel() == 0:
        raise ValueError("token_ids must not be empty")
    if bool((token_ids < 0).any().item()):
        raise ValueError("token_ids must be non-negative")
    if vocab_size is not None:
        checked_vocab_size = _checked_int("vocab_size", vocab_size, minimum=1)
        if bool((token_ids >= checked_vocab_size).any().item()):
            raise ValueError(
                f"token_ids must be less than vocab_size={checked_vocab_size}"
            )
    return token_ids.detach().contiguous()


@dataclass(frozen=True)
class FixedBucketInputs:
    phase: Literal["prefill", "decode"]
    input_ids: torch.Tensor
    positions: torch.Tensor
    num_actual_tokens: int
    start_position: int = 0
    logical_total_tokens: int | None = None

    @property
    def end_position(self) -> int:
        return self.start_position + self.num_actual_tokens


@dataclass(frozen=True)
class BatchedDecodeInputs:
    input_ids: torch.Tensor
    positions: torch.Tensor
    start_position: int
    logical_total_tokens: int

    @property
    def phase(self) -> Literal["decode"]:
        return "decode"

    @property
    def batch_size(self) -> int:
        return int(self.input_ids.shape[0])

    @property
    def num_actual_tokens(self) -> int:
        return self.batch_size

    @property
    def tokens_per_request(self) -> int:
        return 1

    @property
    def end_position(self) -> int:
        return self.start_position + 1


@dataclass(frozen=True)
class PrefillChunk:
    chunk_index: int
    num_chunks: int
    start_position: int
    query_length: int
    logical_total_tokens: int

    def __post_init__(self) -> None:
        chunk_index = _checked_int("chunk_index", self.chunk_index)
        num_chunks = _checked_int("num_chunks", self.num_chunks, minimum=1)
        start_position = _checked_int("start_position", self.start_position)
        query_length = _checked_int("query_length", self.query_length, minimum=2)
        logical_total_tokens = _checked_int(
            "logical_total_tokens", self.logical_total_tokens, minimum=2
        )
        if chunk_index >= num_chunks:
            raise ValueError(
                f"chunk_index {chunk_index} must be less than num_chunks {num_chunks}"
            )
        end_position = start_position + query_length
        if end_position > logical_total_tokens:
            raise ValueError(
                "chunk end position "
                f"{end_position}"
                " exceeds logical total "
                f"{logical_total_tokens}"
            )
        if chunk_index == num_chunks - 1:
            if end_position != logical_total_tokens:
                raise ValueError(
                    "last prefill chunk must end at logical_total_tokens: "
                    "end="
                    f"{end_position}"
                    ", total="
                    f"{logical_total_tokens}"
                )
        elif end_position >= logical_total_tokens:
            raise ValueError("a non-final prefill chunk must end before the prompt")

    @property
    def end_position(self) -> int:
        return self.start_position + self.query_length

    @property
    def cumulative_sequence_length(self) -> int:
        return self.end_position

    @property
    def is_first(self) -> bool:
        return self.chunk_index == 0

    @property
    def is_last(self) -> bool:
        return self.chunk_index == self.num_chunks - 1


def plan_prefill_chunks(
    prompt_length: int, *, bucket_size: int, capacity: int
) -> tuple[PrefillChunk, ...]:
    prompt_length = _checked_int("prompt_length", prompt_length, minimum=2)
    bucket_size = _checked_int("bucket_size", bucket_size, minimum=2)
    capacity = _checked_int("capacity", capacity, minimum=1)
    if bucket_size > capacity:
        raise ValueError(
            f"prefill bucket {bucket_size} exceeds sequence capacity {capacity}"
        )
    if prompt_length > capacity:
        raise ValueError(
            f"prompt length {prompt_length} exceeds sequence capacity {capacity}"
        )
    (full_chunks, tail) = divmod(prompt_length, bucket_size)
    lengths = [bucket_size] * full_chunks
    if tail:
        lengths.append(tail)
    if lengths[-1] == 1:
        if len(lengths) == 1 or lengths[-2] <= 2:
            raise ValueError(
                "cannot split prompt into prefill chunks of at least "
                "two tokens with bucket_size="
                f"{bucket_size}"
            )
        lengths[-2] -= 1
        lengths[-1] += 1
    chunks = []
    start_position = 0
    num_chunks = len(lengths)
    for chunk_index, query_length in enumerate(lengths):
        if start_position + bucket_size > capacity:
            raise ValueError(
                "padded chunk end "
                f"{start_position + bucket_size}"
                " exceeds sequence capacity "
                f"{capacity}"
            )
        chunks.append(
            PrefillChunk(
                chunk_index=chunk_index,
                num_chunks=num_chunks,
                start_position=start_position,
                query_length=query_length,
                logical_total_tokens=prompt_length,
            )
        )
        start_position += query_length
    if start_position != prompt_length:
        raise RuntimeError("prefill chunk planner did not cover the complete prompt")
    return tuple(chunks)


def prepare_prefill_chunk_inputs(
    prompt_token_ids: torch.Tensor,
    chunk: PrefillChunk,
    *,
    bucket_size: int,
    capacity: int,
    vocab_size: int | None = None,
) -> FixedBucketInputs:
    tokens = _validate_host_token_tensor(prompt_token_ids, vocab_size=vocab_size)
    if not isinstance(chunk, PrefillChunk):
        raise TypeError(f"chunk must be a PrefillChunk, got {type(chunk).__name__}")
    bucket_size = _checked_int("bucket_size", bucket_size, minimum=2)
    capacity = _checked_int("capacity", capacity, minimum=1)
    if bucket_size > capacity:
        raise ValueError(
            f"prefill bucket {bucket_size} exceeds sequence capacity {capacity}"
        )
    if chunk.logical_total_tokens > capacity:
        raise ValueError(
            "logical total "
            f"{chunk.logical_total_tokens}"
            " exceeds sequence capacity "
            f"{capacity}"
        )
    if chunk.start_position + bucket_size > capacity:
        raise ValueError(
            "padded chunk end "
            f"{chunk.start_position + bucket_size}"
            " exceeds sequence capacity "
            f"{capacity}"
        )
    if tokens.numel() != chunk.logical_total_tokens:
        raise ValueError(
            "prompt tensor has "
            f"{tokens.numel()}"
            " tokens but chunk plan expects "
            f"{chunk.logical_total_tokens}"
        )
    if chunk.query_length > bucket_size:
        raise ValueError(
            f"chunk length {chunk.query_length} exceeds prefill bucket {bucket_size}"
        )
    chunk_tokens = tokens[chunk.start_position : chunk.end_position]
    if chunk_tokens.numel() != chunk.query_length:
        raise RuntimeError("prefill chunk slice does not match its planned length")
    padded_ids = torch.zeros((1, bucket_size), dtype=torch.long)
    padded_positions = torch.zeros((1, bucket_size), dtype=torch.long)
    padded_ids[0, : chunk.query_length].copy_(chunk_tokens)
    padded_positions[0, : chunk.query_length].copy_(
        torch.arange(chunk.start_position, chunk.end_position, dtype=torch.long)
    )
    return FixedBucketInputs(
        phase="prefill",
        input_ids=padded_ids,
        positions=padded_positions,
        num_actual_tokens=chunk.query_length,
        start_position=chunk.start_position,
        logical_total_tokens=chunk.logical_total_tokens,
    )


def prepare_batched_decode_inputs(
    token_ids: Sequence[int],
    position: int,
    *,
    capacity: int,
    vocab_size: int | None = None,
) -> BatchedDecodeInputs:
    if isinstance(token_ids, (str, bytes)) or not isinstance(token_ids, Sequence):
        raise TypeError("token_ids must be a sequence of integers")
    if not token_ids:
        raise ValueError("token_ids must not be empty")
    checked_tokens = tuple(
        _validate_token_id(f"token_ids[{index}]", token_id, vocab_size)
        for (index, token_id) in enumerate(token_ids)
    )
    capacity = _checked_int("capacity", capacity, minimum=1)
    checked_position = _checked_int("position", position, maximum_exclusive=capacity)
    batch_size = len(checked_tokens)
    input_ids = torch.tensor(checked_tokens, dtype=torch.long).view(batch_size, 1)
    positions = torch.full((batch_size, 1), checked_position, dtype=torch.long)
    return BatchedDecodeInputs(
        input_ids=input_ids,
        positions=positions,
        start_position=checked_position,
        logical_total_tokens=checked_position + 1,
    )


class MutablePrefillAttentionMetadata:
    def __init__(
        self,
        attn_metadata: dict[str, Any],
        *,
        chunks: tuple[PrefillChunk, ...],
        bucket_size: int,
        capacity: int,
        manager_block_size: int,
        kv_lane_block_ids: tuple[tuple[int, ...], ...],
        partition_size: int,
    ) -> None:
        self.attn_metadata = attn_metadata
        self._chunks = chunks
        self._bucket_size = bucket_size
        self._capacity = capacity
        self._manager_block_size = manager_block_size
        self._kv_lane_block_ids = kv_lane_block_ids
        self._kv_lane = 0
        self._block_ids = kv_lane_block_ids[self._kv_lane]
        self._partition_size = partition_size
        self._current_chunk_index = -1
        self._current_chunk = chunks[0]
        self._validate_mutable_metadata()
        self._storage_identities = self._capture_storage_identities()
        self.update_chunk(chunks[0])

    @property
    def chunk(self) -> PrefillChunk:
        return self._current_chunk

    @property
    def chunks(self) -> tuple[PrefillChunk, ...]:
        return self._chunks

    @property
    def prompt_length(self) -> int:
        return self._current_chunk.query_length

    @property
    def query_length(self) -> int:
        return self._current_chunk.query_length

    @property
    def start_position(self) -> int:
        return self._current_chunk.start_position

    @property
    def end_position(self) -> int:
        return self._current_chunk.end_position

    @property
    def logical_total_tokens(self) -> int:
        return self._current_chunk.logical_total_tokens

    @property
    def forward_context_num_tokens(self) -> int:
        return self._bucket_size

    @property
    def kv_lane(self) -> int:
        return self._kv_lane

    @property
    def kv_lane_count(self) -> int:
        return len(self._kv_lane_block_ids)

    @property
    def selected_physical_block_ids(self) -> tuple[int, ...]:
        return self._block_ids

    def _unique_metadata(self) -> list[Any]:
        unique: dict[int, Any] = {}
        for metadata in self.attn_metadata.values():
            unique.setdefault(id(metadata), metadata)
        return list(unique.values())

    def _validate_mutable_metadata(self) -> None:
        for metadata in self._unique_metadata():
            if metadata.slot_mapping.numel() != self._bucket_size:
                raise ValueError(
                    "reusable prefill slot_mapping must match the fixed bucket"
                )
            query_start_loc = getattr(metadata, "query_start_loc", None)
            if not isinstance(query_start_loc, torch.Tensor) or tuple(
                query_start_loc.shape
            ) != (2,):
                raise ValueError(
                    "reusable prefill query_start_loc must have shape (2,)"
                )
            for name in (
                "attn_masks",
                "cache_seq_lens",
                "cache_offsets",
                "local_block_tables",
                "swa_attn_masks",
            ):
                if getattr(metadata, name, None) is not None:
                    raise NotImplementedError(
                        "compile-stable AFD chunk updates currently require "
                        "causal, non-sliding Attention; "
                        f"{name}"
                        " is populated"
                    )

    def _capture_storage_identities(self) -> tuple[tuple[int, ...], ...]:
        identities = []
        for metadata in self._unique_metadata():
            (seq_object, seq_storage) = _tensor_storage_identity(metadata.seq_lens)
            (block_object, block_storage) = _tensor_storage_identity(
                metadata.block_tables
            )
            (slot_object, slot_storage) = _tensor_storage_identity(
                metadata.slot_mapping
            )
            (query_object, query_storage) = _tensor_storage_identity(
                metadata.query_start_loc
            )
            identities.append(
                (
                    id(metadata),
                    seq_object,
                    seq_storage,
                    block_object,
                    block_storage,
                    slot_object,
                    slot_storage,
                    query_object,
                    query_storage,
                    id(metadata.kv_caches),
                )
            )
        return tuple(identities)

    def _fixed_bucket_slot_mapping(self, start_position: int) -> torch.Tensor:
        slots = []
        for position in range(start_position, start_position + self._bucket_size):
            logical_block = position // self._manager_block_size
            if logical_block >= len(self._block_ids):
                raise ValueError(
                    f"padded prefill position {position} has no allocated KV block"
                )
            slots.append(
                self._block_ids[logical_block] * self._manager_block_size
                + position % self._manager_block_size
            )
        return torch.tensor(slots, dtype=torch.int64)

    def select_kv_lane(self, lane: int) -> None:
        checked_lane = _checked_int(
            "lane", lane, maximum_exclusive=len(self._kv_lane_block_ids)
        )
        block_ids = self._kv_lane_block_ids[checked_lane]
        metadata_values = self._unique_metadata()
        for metadata in metadata_values:
            if metadata.block_tables.numel() != len(block_ids):
                raise RuntimeError(
                    "prefill block-table shape changed after metadata creation"
                )
        previous_block_ids = self._block_ids
        self._block_ids = block_ids
        try:
            slots = self._fixed_bucket_slot_mapping(self._current_chunk.start_position)
        except Exception:
            self._block_ids = previous_block_ids
            raise
        for metadata in metadata_values:
            metadata.block_tables.copy_(metadata.block_tables.new_tensor(block_ids))
            metadata.slot_mapping.copy_(slots)
        if self._capture_storage_identities() != self._storage_identities:
            raise RuntimeError(
                "prefill KV-lane selection replaced compile-stable storage"
            )
        self._kv_lane = checked_lane

    def update_chunk(self, chunk: PrefillChunk) -> None:
        if not isinstance(chunk, PrefillChunk):
            raise TypeError(f"chunk must be a PrefillChunk, got {type(chunk).__name__}")
        if (
            chunk.chunk_index >= len(self._chunks)
            or self._chunks[chunk.chunk_index] != chunk
        ):
            raise ValueError("chunk does not belong to this prefill plan")
        if chunk.chunk_index not in (
            self._current_chunk_index,
            self._current_chunk_index + 1,
        ):
            raise ValueError(
                "prefill chunks must advance contiguously: current="
                f"{self._current_chunk_index}"
                ", requested="
                f"{chunk.chunk_index}"
            )
        if chunk.start_position + self._bucket_size > self._capacity:
            raise ValueError(
                "padded chunk end "
                f"{chunk.start_position + self._bucket_size}"
                " exceeds KV capacity "
                f"{self._capacity}"
            )
        slots = self._fixed_bucket_slot_mapping(chunk.start_position)
        for metadata in self._unique_metadata():
            metadata.seq_lens.zero_()
            remaining = chunk.start_position
            for partition_index in range(metadata.seq_lens.shape[1]):
                cached = min(remaining, self._partition_size)
                metadata.seq_lens[0, partition_index] = cached
                remaining -= cached
            if remaining:
                raise ValueError(
                    f"prefill start {chunk.start_position} exceeds metadata partitions"
                )
            metadata.slot_mapping.copy_(slots)
            metadata.query_start_loc[0] = 0
            metadata.query_start_loc[1] = chunk.query_length
        if self._capture_storage_identities() != self._storage_identities:
            raise RuntimeError(
                "prefill metadata update replaced compile-stable storage"
            )
        self._current_chunk_index = chunk.chunk_index
        self._current_chunk = chunk


def _tensor_storage_identity(tensor: torch.Tensor) -> tuple[int, int]:
    return (id(tensor), tensor.untyped_storage().data_ptr())


class DecodeAttentionMetadata:
    def __init__(
        self,
        attn_metadata: dict[str, Any],
        *,
        position: int,
        capacity: int,
        manager_block_size: int,
        kv_lane_block_ids: tuple[tuple[int, ...], ...],
        partition_size: int,
    ) -> None:
        self.attn_metadata = attn_metadata
        self._capacity = capacity
        self._manager_block_size = manager_block_size
        self._kv_lane_block_ids = kv_lane_block_ids
        self._kv_lane = 0
        self._block_ids = kv_lane_block_ids[self._kv_lane]
        self._partition_size = partition_size
        self._position = position
        self._storage_identities = self._capture_storage_identities()

    @property
    def position(self) -> int:
        return self._position

    @property
    def forward_context_num_tokens(self) -> int:
        return 1

    @property
    def kv_lane(self) -> int:
        return self._kv_lane

    @property
    def kv_lane_count(self) -> int:
        return len(self._kv_lane_block_ids)

    @property
    def selected_physical_block_ids(self) -> tuple[int, ...]:
        return self._block_ids

    def _unique_metadata(self) -> list[Any]:
        unique: dict[int, Any] = {}
        for metadata in self.attn_metadata.values():
            unique.setdefault(id(metadata), metadata)
        return list(unique.values())

    def _capture_storage_identities(self) -> tuple[tuple[int, ...], ...]:
        identities = []
        for metadata in self._unique_metadata():
            (seq_object, seq_storage) = _tensor_storage_identity(metadata.seq_lens)
            (block_object, block_storage) = _tensor_storage_identity(
                metadata.block_tables
            )
            (slot_object, slot_storage) = _tensor_storage_identity(
                metadata.slot_mapping
            )
            identities.append(
                (
                    id(metadata),
                    seq_object,
                    seq_storage,
                    block_object,
                    block_storage,
                    slot_object,
                    slot_storage,
                    id(metadata.kv_caches),
                )
            )
        return tuple(identities)

    def _slot_for_position(self, position: int) -> int:
        logical_block = position // self._manager_block_size
        if logical_block >= len(self._block_ids):
            raise ValueError(f"decode position {position} has no allocated KV block")
        return (
            self._block_ids[logical_block] * self._manager_block_size
            + position % self._manager_block_size
        )

    def select_kv_lane(self, lane: int) -> None:
        checked_lane = _checked_int(
            "lane", lane, maximum_exclusive=len(self._kv_lane_block_ids)
        )
        block_ids = self._kv_lane_block_ids[checked_lane]
        metadata_values = self._unique_metadata()
        for metadata in metadata_values:
            if metadata.block_tables.ndim != 2 or metadata.block_tables.shape[1] != len(
                block_ids
            ):
                raise RuntimeError(
                    "decode block-table shape changed after metadata creation"
                )
        previous_block_ids = self._block_ids
        self._block_ids = block_ids
        try:
            slot = self._slot_for_position(self._position)
        except Exception:
            self._block_ids = previous_block_ids
            raise
        for metadata in metadata_values:
            metadata.block_tables.zero_()
            metadata.block_tables[0].copy_(metadata.block_tables.new_tensor(block_ids))
            metadata.slot_mapping.fill_(slot)
        if self._capture_storage_identities() != self._storage_identities:
            raise RuntimeError(
                "decode KV-lane selection replaced compile-stable storage"
            )
        self._kv_lane = checked_lane

    def update_position(self, position: int) -> None:
        checked_position = _checked_int(
            "position", position, maximum_exclusive=self._capacity
        )
        if checked_position < self._position:
            raise ValueError(
                "decode position cannot move backwards: current="
                f"{self._position}"
                ", requested="
                f"{checked_position}"
            )
        slot = self._slot_for_position(checked_position)
        for metadata in self._unique_metadata():
            seq_lens = metadata.seq_lens
            seq_lens.zero_()
            remaining = checked_position
            for partition_index in range(seq_lens.shape[1]):
                cached = min(remaining, self._partition_size)
                seq_lens[0, partition_index] = cached
                remaining -= cached
            if remaining:
                raise ValueError(
                    f"decode position {checked_position} exceeds metadata partitions"
                )
            metadata.slot_mapping.fill_(slot)
        if self._capture_storage_identities() != self._storage_identities:
            raise RuntimeError("decode metadata update replaced compile-stable storage")
        self._position = checked_position


class BatchedDecodeAttentionMetadata:
    def __init__(
        self,
        attn_metadata: dict[str, Any],
        *,
        position: int,
        capacity: int,
        manager_block_size: int,
        kv_lane_block_ids: tuple[tuple[int, ...], ...],
        kv_lanes: tuple[int, ...],
        partition_size: int,
    ) -> None:
        self.attn_metadata = attn_metadata
        self._capacity = capacity
        self._manager_block_size = manager_block_size
        self._kv_lane_block_ids = kv_lane_block_ids
        self._kv_lanes = kv_lanes
        self._partition_size = partition_size
        self._position = position
        self._validate_metadata()
        self._storage_identities = self._capture_storage_identities()

    @property
    def position(self) -> int:
        return self._position

    @property
    def batch_size(self) -> int:
        return len(self._kv_lanes)

    @property
    def forward_context_num_tokens(self) -> int:
        return self.batch_size

    @property
    def kv_lanes(self) -> tuple[int, ...]:
        return self._kv_lanes

    @property
    def kv_lane_count(self) -> int:
        return len(self._kv_lane_block_ids)

    @property
    def selected_physical_block_ids(self) -> tuple[tuple[int, ...], ...]:
        return tuple(self._kv_lane_block_ids[lane] for lane in self._kv_lanes)

    def _unique_metadata(self) -> list[Any]:
        unique: dict[int, Any] = {}
        for metadata in self.attn_metadata.values():
            unique.setdefault(id(metadata), metadata)
        return list(unique.values())

    def _validate_metadata(self) -> None:
        expected_query_starts = torch.arange(self.batch_size + 1, dtype=torch.int32)
        expected_blocks = torch.tensor(
            self.selected_physical_block_ids, dtype=torch.int32
        )
        for metadata in self._unique_metadata():
            if (
                metadata.seq_lens.ndim != 2
                or metadata.seq_lens.shape[0] != self.batch_size
            ):
                raise ValueError(
                    "batched decode seq_lens must have one row per request"
                )
            if tuple(metadata.block_tables.shape) != tuple(expected_blocks.shape):
                raise ValueError(
                    "batched decode block table must have shape "
                    f"{tuple(expected_blocks.shape)}"
                    ", got "
                    f"{tuple(metadata.block_tables.shape)}"
                )
            if not torch.equal(
                metadata.block_tables.to(dtype=torch.int32, device="cpu"),
                expected_blocks,
            ):
                raise ValueError(
                    "batched decode block table does not match selected KV lanes"
                )
            if tuple(metadata.slot_mapping.shape) != (self.batch_size,):
                raise ValueError(
                    "batched decode slot_mapping must have one slot per request"
                )
            valid_query_starts = isinstance(
                metadata.query_start_loc, torch.Tensor
            ) and torch.equal(
                metadata.query_start_loc.to(dtype=torch.int32, device="cpu"),
                expected_query_starts,
            )
            if not valid_query_starts:
                raise ValueError(
                    "batched decode query_start_loc must be [0, ..., batch_size]"
                )
            for name in (
                "attn_masks",
                "cache_seq_lens",
                "cache_offsets",
                "local_block_tables",
                "swa_attn_masks",
            ):
                if getattr(metadata, name, None) is not None:
                    raise NotImplementedError(
                        "compile-stable AFD batched decode currently requires "
                        "causal, non-sliding Attention; "
                        f"{name}"
                        " is populated"
                    )

    def _capture_storage_identities(self) -> tuple[tuple[int, ...], ...]:
        identities = []
        for metadata in self._unique_metadata():
            tensors = (
                metadata.seq_lens,
                metadata.block_tables,
                metadata.slot_mapping,
                metadata.query_start_loc,
            )
            tensor_identities = tuple(
                value
                for tensor in tensors
                for value in _tensor_storage_identity(tensor)
            )
            identities.append(
                (id(metadata), *tensor_identities, id(metadata.kv_caches))
            )
        return tuple(identities)

    def _slot_for_lane(self, lane: int, position: int) -> int:
        block_ids = self._kv_lane_block_ids[lane]
        logical_block = position // self._manager_block_size
        if logical_block >= len(block_ids):
            raise ValueError(
                f"decode position {position} has no allocated KV block for lane {lane}"
            )
        return (
            block_ids[logical_block] * self._manager_block_size
            + position % self._manager_block_size
        )

    def select_kv_lanes(self, kv_lanes: Sequence[int]) -> None:
        if isinstance(kv_lanes, (str, bytes)) or not isinstance(kv_lanes, Sequence):
            raise TypeError("kv_lanes must be a sequence of integers")
        checked_lanes = tuple(
            _checked_int(
                f"kv_lanes[{index}]", lane, maximum_exclusive=self.kv_lane_count
            )
            for (index, lane) in enumerate(kv_lanes)
        )
        if len(checked_lanes) != self.batch_size:
            raise ValueError(
                "KV-lane selection must preserve the compiled request "
                "batch width: lanes="
                f"{len(checked_lanes)}"
                " batch_size="
                f"{self.batch_size}"
            )
        if len(set(checked_lanes)) != len(checked_lanes):
            raise ValueError("kv_lanes must be unique")
        selected_blocks = tuple(self._kv_lane_block_ids[lane] for lane in checked_lanes)
        selected_slots = tuple(
            self._slot_for_lane(lane, self._position) for lane in checked_lanes
        )
        metadata_values = self._unique_metadata()
        for metadata in metadata_values:
            if tuple(metadata.block_tables.shape) != (
                self.batch_size,
                len(selected_blocks[0]),
            ):
                raise RuntimeError(
                    "batched decode block-table shape changed after metadata creation"
                )
            if tuple(metadata.slot_mapping.shape) != (self.batch_size,):
                raise RuntimeError(
                    "batched decode slot-mapping shape changed after metadata creation"
                )
        for metadata in metadata_values:
            metadata.block_tables.copy_(
                metadata.block_tables.new_tensor(selected_blocks)
            )
            metadata.slot_mapping.copy_(
                metadata.slot_mapping.new_tensor(selected_slots)
            )
        if self._capture_storage_identities() != self._storage_identities:
            raise RuntimeError(
                "batched decode KV-lane selection replaced compile-stable storage"
            )
        self._kv_lanes = checked_lanes

    def update_position(self, position: int) -> None:
        checked_position = _checked_int(
            "position", position, maximum_exclusive=self._capacity
        )
        if checked_position < self._position:
            raise ValueError(
                "decode position cannot move backwards: current="
                f"{self._position}"
                ", requested="
                f"{checked_position}"
            )
        slots = torch.tensor(
            [self._slot_for_lane(lane, checked_position) for lane in self._kv_lanes],
            dtype=torch.int64,
        )
        for metadata in self._unique_metadata():
            metadata.seq_lens.zero_()
            for batch_index in range(self.batch_size):
                remaining = checked_position
                for partition_index in range(metadata.seq_lens.shape[1]):
                    cached = min(remaining, self._partition_size)
                    metadata.seq_lens[batch_index, partition_index] = cached
                    remaining -= cached
                if remaining:
                    raise ValueError(
                        "decode position "
                        f"{checked_position}"
                        " exceeds metadata partitions for request row "
                        f"{batch_index}"
                    )
            metadata.slot_mapping.copy_(slots)
        if self._capture_storage_identities() != self._storage_identities:
            raise RuntimeError(
                "batched decode metadata update replaced compile-stable storage"
            )
        self._position = checked_position


def validate_kv_lane_plan(
    prefill: MutablePrefillAttentionMetadata,
    decode: DecodeAttentionMetadata,
    *,
    expected_lane_count: int,
    expected_physical_block_ids: Sequence[int],
) -> tuple[tuple[int, ...], ...]:
    if not isinstance(prefill, MutablePrefillAttentionMetadata):
        raise TypeError("prefill must be MutablePrefillAttentionMetadata")
    if not isinstance(decode, DecodeAttentionMetadata):
        raise TypeError("decode must be DecodeAttentionMetadata")
    expected_lane_count = _checked_int(
        "expected_lane_count", expected_lane_count, minimum=1
    )
    if isinstance(expected_physical_block_ids, (str, bytes)) or not isinstance(
        expected_physical_block_ids, Sequence
    ):
        raise TypeError("expected_physical_block_ids must be a sequence")
    expected_blocks = tuple(
        _checked_int(f"expected_physical_block_ids[{index}]", block_id)
        for (index, block_id) in enumerate(expected_physical_block_ids)
    )
    if not expected_blocks:
        raise ValueError("expected_physical_block_ids must not be empty")
    if len(set(expected_blocks)) != len(expected_blocks):
        raise ValueError("expected_physical_block_ids must be unique")
    for name, controller in (("prefill", prefill), ("decode", decode)):
        if controller.kv_lane_count != expected_lane_count:
            raise ValueError(
                f"{name}"
                " KV lane count mismatch: expected="
                f"{expected_lane_count}"
                " actual="
                f"{controller.kv_lane_count}"
            )
    original_prefill_lane = prefill.kv_lane
    original_decode_lane = decode.kv_lane
    lane_plan: list[tuple[int, ...]] = []
    try:
        for lane in range(expected_lane_count):
            prefill.select_kv_lane(lane)
            decode.select_kv_lane(lane)
            prefill_blocks = prefill.selected_physical_block_ids
            decode_blocks = decode.selected_physical_block_ids
            if prefill_blocks != decode_blocks:
                raise ValueError(
                    "prefill/decode physical block route mismatch for lane "
                    f"{lane}"
                    ": prefill="
                    f"{prefill_blocks!r}"
                    " decode="
                    f"{decode_blocks!r}"
                )
            if not prefill_blocks:
                raise ValueError(f"KV lane {lane} has no physical blocks")
            if len(set(prefill_blocks)) != len(prefill_blocks):
                raise ValueError(
                    f"KV lane {lane} repeats a physical block: {prefill_blocks!r}"
                )
            lane_plan.append(prefill_blocks)
    finally:
        prefill.select_kv_lane(original_prefill_lane)
        decode.select_kv_lane(original_decode_lane)
    assigned_blocks: set[int] = set()
    for lane, block_ids in enumerate(lane_plan):
        overlap = assigned_blocks.intersection(block_ids)
        if overlap:
            raise ValueError(
                "KV lane physical blocks are not pairwise disjoint: "
                "lane="
                f"{lane}"
                " overlap="
                f"{tuple(sorted(overlap))!r}"
            )
        assigned_blocks.update(block_ids)
    assigned_block_count = sum(len(block_ids) for block_ids in lane_plan)
    if assigned_block_count != len(expected_blocks):
        raise ValueError(
            "KV lane assigned block count mismatch: expected="
            f"{len(expected_blocks)}"
            " actual="
            f"{assigned_block_count}"
        )
    if assigned_blocks != set(expected_blocks):
        raise ValueError(
            "KV lane physical block set mismatch: expected="
            f"{tuple(sorted(expected_blocks))!r}"
            " actual="
            f"{tuple(sorted(assigned_blocks))!r}"
        )
    return tuple(lane_plan)


class SingleRequestAttentionMetadataFactory:
    def __init__(
        self, runner: Any, *, decode_batch_bucket_size: int = 1, kv_lane_count: int = 1
    ) -> None:
        self._runner = runner
        self.decode_batch_bucket_size = _checked_int(
            "decode_batch_bucket_size", decode_batch_bucket_size, minimum=1
        )
        self._max_model_len = _checked_int(
            "runner.max_model_len", getattr(runner, "max_model_len", None), minimum=1
        )
        cache_config = getattr(runner, "cache_config", None)
        kv_cache_config = getattr(runner, "kv_cache_config", None)
        self._manager_block_size = _checked_int(
            "runner.cache_config.block_size",
            getattr(cache_config, "block_size", None),
            minimum=1,
        )
        num_blocks = _checked_int(
            "runner.kv_cache_config.num_blocks",
            getattr(kv_cache_config, "num_blocks", None),
            minimum=1,
        )
        self.kv_lane_count = _checked_int("kv_lane_count", kv_lane_count, minimum=1)
        if self.kv_lane_count == 1:
            self._kv_lane_block_ids = (tuple(range(num_blocks)),)
            self.capacity = min(
                self._max_model_len, num_blocks * self._manager_block_size
            )
        else:
            blocks_per_lane = (
                self._max_model_len + self._manager_block_size - 1
            ) // self._manager_block_size
            required_blocks = self.kv_lane_count * blocks_per_lane
            if num_blocks < required_blocks:
                raise ValueError(
                    "runner KV cache has insufficient physical blocks for "
                    "kv_lane_count="
                    f"{self.kv_lane_count}"
                    ", blocks_per_lane="
                    f"{blocks_per_lane}"
                    ": required="
                    f"{required_blocks}"
                    " num_blocks="
                    f"{num_blocks}"
                )
            self._kv_lane_block_ids = tuple(
                tuple(range(lane * blocks_per_lane, (lane + 1) * blocks_per_lane))
                for lane in range(self.kv_lane_count)
            )
            self.capacity = self._max_model_len
        self._block_ids = self._kv_lane_block_ids[0]
        self._kv_caches = getattr(runner, "kv_caches", None)
        if not isinstance(self._kv_caches, list) or not self._kv_caches:
            raise ValueError("runner.kv_caches must be a non-empty list")
        partition_sizes = set()
        for index, cache in enumerate(self._kv_caches):
            if not isinstance(cache, torch.Tensor):
                raise TypeError(f"runner.kv_caches[{index}] must be a torch.Tensor")
            if cache.ndim < 2 or cache.shape[-2] <= 0:
                raise ValueError(
                    f"runner.kv_caches[{index}] has invalid shape {tuple(cache.shape)}"
                )
            if not cache.is_floating_point():
                raise TypeError(
                    f"runner.kv_caches[{index}] must use a floating-point dtype"
                )
            assigned_block_count = sum(map(len, self._kv_lane_block_ids))
            if self.kv_lane_count > 1 and cache.shape[1] < assigned_block_count:
                raise ValueError(
                    "runner.kv_caches["
                    f"{index}"
                    "] has insufficient physical blocks for kv_lane_count="
                    f"{self.kv_lane_count}"
                    ": required="
                    f"{assigned_block_count}"
                    " actual="
                    f"{cache.shape[1]}"
                )
            partition_sizes.add(int(cache.shape[-2]))
        if len(partition_sizes) != 1:
            raise ValueError("all AFD KV caches must use the same partition size")
        self._partition_size = partition_sizes.pop()
        self._attn_groups = getattr(runner, "attn_groups", None)
        cache_groups = getattr(kv_cache_config, "kv_cache_groups", None)
        if not isinstance(self._attn_groups, list) or not self._attn_groups:
            raise ValueError("runner.attn_groups must be a non-empty list")
        if not isinstance(cache_groups, list) or len(cache_groups) != len(
            self._attn_groups
        ):
            raise ValueError(
                "runner attention groups must match runner KV-cache groups"
            )
        for group_index, attn_groups in enumerate(self._attn_groups):
            if not isinstance(attn_groups, list) or not attn_groups:
                raise ValueError(f"runner.attn_groups[{group_index}] must not be empty")

    def _slot_mapping(self, start: int, query_length: int) -> torch.Tensor:
        slots = []
        for position in range(start, start + query_length):
            logical_block = position // self._manager_block_size
            if logical_block >= len(self._block_ids):
                raise ValueError(f"position {position} has no allocated KV block")
            slots.append(
                self._block_ids[logical_block] * self._manager_block_size
                + position % self._manager_block_size
            )
        return torch.tensor(slots, dtype=torch.int64)

    def _build(
        self,
        *,
        phase: Literal["prefill", "decode"],
        start_position: int,
        query_length: int,
        logical_total_tokens: int,
    ) -> dict[str, Any]:
        if start_position + query_length > self.capacity:
            raise ValueError(
                f"{phase}"
                " end position "
                f"{start_position + query_length}"
                " exceeds KV capacity "
                f"{self.capacity}"
            )
        query_start_loc = torch.tensor([0, query_length], dtype=torch.int32)
        seq_lens = torch.tensor([start_position + query_length], dtype=torch.int32)
        block_table = torch.tensor([self._block_ids], dtype=torch.int32)
        slot_mapping = self._slot_mapping(start_position, query_length)
        positions = torch.arange(
            start_position, start_position + query_length, dtype=torch.int64
        )
        result: dict[str, Any] = {}
        for attn_groups in self._attn_groups:
            common = CommonAttentionMetadata(
                query_start_loc=query_start_loc,
                query_start_loc_cpu=query_start_loc,
                seq_lens=seq_lens,
                num_reqs=1,
                num_actual_tokens=query_length,
                max_query_len=query_length,
                max_seq_len=start_position + query_length,
                block_table_tensor=block_table,
                slot_mapping=slot_mapping,
                logits_indices_padded=None,
                num_logits_indices=1,
                causal=True,
                encoder_seq_lens=None,
            )
            for attn_group in attn_groups:
                get_builder = getattr(attn_group, "get_metadata_builder", None)
                if not callable(get_builder):
                    raise TypeError("runner attention group has no metadata builder")
                builder = get_builder()
                build = getattr(builder, "build", None)
                if not callable(build):
                    raise TypeError("runner attention metadata builder is not callable")
                metadata = build(
                    common_prefix_len=0,
                    common_attn_metadata=common,
                    num_tokens=np.array([logical_total_tokens], dtype=np.int32),
                    positions=positions,
                    batch_pad=self.decode_batch_bucket_size,
                )
                metadata.kv_caches = self._kv_caches
                self._validate_built_metadata(metadata, phase, query_length)
                layer_names = getattr(attn_group, "layer_names", None)
                if not isinstance(layer_names, list) or not layer_names:
                    raise ValueError("runner attention group has no layer names")
                for layer_name in layer_names:
                    if not isinstance(layer_name, str) or not layer_name:
                        raise ValueError(
                            "attention layer names must be non-empty strings"
                        )
                    if layer_name in result:
                        raise ValueError(
                            f"duplicate attention layer name {layer_name!r}"
                        )
                    result[layer_name] = metadata
        if not result:
            raise RuntimeError("production builders created no attention metadata")
        return result

    def _build_batched_decode_metadata(
        self, *, position: int, kv_lanes: tuple[int, ...]
    ) -> dict[str, Any]:
        batch_size = len(kv_lanes)
        query_start_loc = torch.arange(batch_size + 1, dtype=torch.int32)
        seq_lens = torch.full((batch_size,), position + 1, dtype=torch.int32)
        selected_blocks = tuple(self._kv_lane_block_ids[lane] for lane in kv_lanes)
        block_table = torch.tensor(selected_blocks, dtype=torch.int32)
        slot_mapping = torch.tensor(
            [
                block_ids[position // self._manager_block_size]
                * self._manager_block_size
                + position % self._manager_block_size
                for block_ids in selected_blocks
            ],
            dtype=torch.int64,
        )
        positions = torch.full((batch_size,), position, dtype=torch.int64)
        logical_total_tokens = np.full((batch_size,), position + 1, dtype=np.int32)
        result: dict[str, Any] = {}
        for attn_groups in self._attn_groups:
            common = CommonAttentionMetadata(
                query_start_loc=query_start_loc,
                query_start_loc_cpu=query_start_loc,
                seq_lens=seq_lens,
                num_reqs=batch_size,
                num_actual_tokens=batch_size,
                max_query_len=1,
                max_seq_len=position + 1,
                block_table_tensor=block_table,
                slot_mapping=slot_mapping,
                logits_indices_padded=None,
                num_logits_indices=batch_size,
                causal=True,
                encoder_seq_lens=None,
            )
            for attn_group in attn_groups:
                get_builder = getattr(attn_group, "get_metadata_builder", None)
                if not callable(get_builder):
                    raise TypeError("runner attention group has no metadata builder")
                builder = get_builder()
                build = getattr(builder, "build", None)
                if not callable(build):
                    raise TypeError("runner attention metadata builder is not callable")
                metadata = build(
                    common_prefix_len=0,
                    common_attn_metadata=common,
                    num_tokens=logical_total_tokens,
                    positions=positions,
                    batch_pad=batch_size,
                )
                metadata.kv_caches = self._kv_caches
                self._validate_built_metadata(metadata, "decode", batch_size)
                layer_names = getattr(attn_group, "layer_names", None)
                if not isinstance(layer_names, list) or not layer_names:
                    raise ValueError("runner attention group has no layer names")
                for layer_name in layer_names:
                    if not isinstance(layer_name, str) or not layer_name:
                        raise ValueError(
                            "attention layer names must be non-empty strings"
                        )
                    if layer_name in result:
                        raise ValueError(
                            f"duplicate attention layer name {layer_name!r}"
                        )
                    result[layer_name] = metadata
        if not result:
            raise RuntimeError("production builders created no attention metadata")
        return result

    def _validate_built_metadata(
        self, metadata: Any, phase: Literal["prefill", "decode"], query_length: int
    ) -> None:
        for name in ("seq_lens", "block_tables", "slot_mapping", "kv_caches"):
            if not hasattr(metadata, name):
                raise TypeError(f"attention metadata is missing {name}")
        if not isinstance(metadata.seq_lens, torch.Tensor):
            raise TypeError("attention metadata seq_lens must be a tensor")
        if metadata.seq_lens.ndim != 2 or metadata.seq_lens.shape[0] < 1:
            raise ValueError(
                "attention metadata has invalid seq_lens shape "
                f"{tuple(metadata.seq_lens.shape)}"
            )
        if metadata.seq_lens.dtype not in (torch.int16, torch.int32, torch.int64):
            raise TypeError("attention metadata seq_lens must use an integer dtype")
        if not isinstance(metadata.block_tables, torch.Tensor):
            raise TypeError("attention metadata block_tables must be a tensor")
        expected_rank = 1 if phase == "prefill" else 2
        if metadata.block_tables.ndim != expected_rank:
            raise ValueError(
                f"{phase}"
                " block table must have rank "
                f"{expected_rank}"
                ", got "
                f"{metadata.block_tables.ndim}"
            )
        if metadata.block_tables.dtype not in (torch.int16, torch.int32, torch.int64):
            raise TypeError("attention metadata block_tables must use an integer dtype")
        if not isinstance(metadata.slot_mapping, torch.Tensor):
            raise TypeError("attention metadata slot_mapping must be a tensor")
        if (
            metadata.slot_mapping.ndim != 1
            or metadata.slot_mapping.numel() != query_length
        ):
            raise ValueError(
                "attention metadata slot_mapping does not match logical query length"
            )
        if metadata.slot_mapping.dtype not in (torch.int16, torch.int32, torch.int64):
            raise TypeError("attention metadata slot_mapping must use an integer dtype")
        if metadata.kv_caches is not self._kv_caches:
            raise RuntimeError(
                "attention metadata did not bind runner.kv_caches by identity"
            )

    def build_reusable_prefill(
        self, chunks: Sequence[PrefillChunk], *, bucket_size: int
    ) -> MutablePrefillAttentionMetadata:
        if isinstance(chunks, (str, bytes)) or not isinstance(chunks, Sequence):
            raise TypeError("chunks must be a sequence of PrefillChunk objects")
        planned = tuple(chunks)
        if not planned:
            raise ValueError("chunks must not be empty")
        if any(not isinstance(chunk, PrefillChunk) for chunk in planned):
            raise TypeError("chunks must contain only PrefillChunk objects")
        bucket_size = _checked_int("bucket_size", bucket_size, minimum=2)
        if bucket_size > self.capacity:
            raise ValueError(
                f"prefill bucket {bucket_size} exceeds KV capacity {self.capacity}"
            )
        logical_total = planned[0].logical_total_tokens
        expected_start = 0
        for chunk_index, chunk in enumerate(planned):
            if chunk.chunk_index != chunk_index or chunk.num_chunks != len(planned):
                raise ValueError("chunks do not form one complete indexed plan")
            if chunk.logical_total_tokens != logical_total:
                raise ValueError("all prefill chunks must use one logical total")
            if chunk.start_position != expected_start:
                raise ValueError("prefill chunks must be contiguous from position zero")
            if chunk.query_length > bucket_size:
                raise ValueError(
                    f"chunk length {chunk.query_length} exceeds bucket {bucket_size}"
                )
            if chunk.start_position + bucket_size > self.capacity:
                raise ValueError(
                    "padded chunk end "
                    f"{chunk.start_position + bucket_size}"
                    " exceeds KV capacity "
                    f"{self.capacity}"
                )
            expected_start = chunk.end_position
        if expected_start != logical_total:
            raise ValueError("prefill chunks do not cover their logical total")
        first = planned[0]
        metadata = self._build(
            phase="prefill",
            start_position=first.start_position,
            query_length=first.query_length,
            logical_total_tokens=logical_total,
        )
        fixed_slot_mapping = self._slot_mapping(first.start_position, bucket_size)
        unique: dict[int, Any] = {}
        for value in metadata.values():
            unique.setdefault(id(value), value)
        for value in unique.values():
            value.slot_mapping = fixed_slot_mapping.clone()
        return MutablePrefillAttentionMetadata(
            metadata,
            chunks=planned,
            bucket_size=bucket_size,
            capacity=self.capacity,
            manager_block_size=self._manager_block_size,
            kv_lane_block_ids=self._kv_lane_block_ids,
            partition_size=self._partition_size,
        )

    def build_decode(self, position: int) -> DecodeAttentionMetadata:
        position = _checked_int("position", position, maximum_exclusive=self.capacity)
        metadata = self._build(
            phase="decode",
            start_position=position,
            query_length=1,
            logical_total_tokens=position + 1,
        )
        return DecodeAttentionMetadata(
            metadata,
            position=position,
            capacity=self.capacity,
            manager_block_size=self._manager_block_size,
            kv_lane_block_ids=self._kv_lane_block_ids,
            partition_size=self._partition_size,
        )

    def build_batched_decode(
        self, position: int, kv_lanes: Sequence[int]
    ) -> BatchedDecodeAttentionMetadata:
        position = _checked_int("position", position, maximum_exclusive=self.capacity)
        if isinstance(kv_lanes, (str, bytes)) or not isinstance(kv_lanes, Sequence):
            raise TypeError("kv_lanes must be a sequence of integers")
        if not kv_lanes:
            raise ValueError("kv_lanes must not be empty")
        checked_lanes = tuple(
            _checked_int(
                f"kv_lanes[{index}]", lane, maximum_exclusive=self.kv_lane_count
            )
            for (index, lane) in enumerate(kv_lanes)
        )
        if len(set(checked_lanes)) != len(checked_lanes):
            raise ValueError("kv_lanes must be unique")
        if len(checked_lanes) != self.decode_batch_bucket_size:
            raise ValueError(
                "exact batched decode requires one real request per "
                "compile bucket row: lanes="
                f"{len(checked_lanes)}"
                " decode_batch_bucket_size="
                f"{self.decode_batch_bucket_size}"
            )
        metadata = self._build_batched_decode_metadata(
            position=position, kv_lanes=checked_lanes
        )
        return BatchedDecodeAttentionMetadata(
            metadata,
            position=position,
            capacity=self.capacity,
            manager_block_size=self._manager_block_size,
            kv_lane_block_ids=self._kv_lane_block_ids,
            kv_lanes=checked_lanes,
            partition_size=self._partition_size,
        )
