from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import torch
from torch import nn


def select_greedy_tokens(logits: torch.Tensor) -> list[int]:
    return logits.max(dim=-1).indices.tolist()


def run_batched_finalizer_tokens(finalizer, hidden, residual, tag) -> list[int]:
    with torch.inference_mode():
        return select_greedy_tokens(finalizer(hidden, residual, tag))


@dataclass(frozen=True)
class KVRouteSnapshot:
    copies: tuple[tuple[torch.Tensor, torch.Tensor], ...]

    @classmethod
    def capture(cls, attn_metadata) -> KVRouteSnapshot:
        seen = set()
        copies = []
        for metadata in attn_metadata.values():
            if id(metadata) in seen:
                continue
            seen.add(id(metadata))
            for destination in (metadata.block_tables, metadata.slot_mapping):
                copies.append((destination, destination.detach().clone()))
        return cls(tuple(copies))

    def apply(self) -> None:
        for destination, source in self.copies:
            destination.copy_(source)


class SelectedTokenGenerationState:
    def __init__(self, prompt_token_ids, *, max_new_tokens, capacity, vocab_size):
        if not prompt_token_ids or len(prompt_token_ids) + max_new_tokens > capacity:
            raise ValueError("generation exceeds capacity")
        self.prompt_length = len(prompt_token_ids)
        self.limit = max_new_tokens
        self.vocab_size = vocab_size
        self.generated_token_ids = []

    @property
    def finished(self):
        return len(self.generated_token_ids) == self.limit

    def accept_token(self, token_id):
        if self.finished:
            raise RuntimeError("generation finished")
        if isinstance(token_id, bool) or not isinstance(token_id, Integral):
            raise TypeError("token_id must be an integer")
        if not 0 <= token_id < self.vocab_size:
            raise ValueError("token_id outside vocabulary")
        self.generated_token_ids.append(int(token_id))

    def next_decode_input(self):
        if not self.generated_token_ids or self.finished:
            raise RuntimeError("no next decode input")
        return (
            self.generated_token_ids[-1],
            self.prompt_length + len(self.generated_token_ids) - 1,
        )


@dataclass(frozen=True)
class OwnedDecodeState:
    hidden_states: torch.Tensor
    residuals: torch.Tensor | None


class BatchedLogitsFinalizer(nn.Module):
    def __init__(
        self,
        final_norm: nn.Module,
        lm_head: nn.Module,
        logits_processor: nn.Module,
        hidden_size: int,
    ):
        super().__init__()
        self.final_norm = final_norm
        self.lm_head = lm_head
        self.logits_processor = logits_processor
        self.hidden_size = hidden_size

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        finalizer_tag: torch.Tensor,
    ) -> torch.Tensor:
        (normalized, _) = self.final_norm(hidden_states, residual)
        _ = finalizer_tag.shape[0]
        return self.logits_processor(
            self.lm_head, normalized.reshape(-1, self.hidden_size)
        )
