# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""H2O attention-contribution scoring over the live KV cache.

Prompt scoring supports either every query in a compression interval or a
bounded trailing observation window. Queries are processed in batches, so the
complete attention matrix is never materialized. Decode queries contribute at
every step and are not truncated by the prompt observation window.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from vllm.v1.attention.compression.qk_scorer_base import QKScorer
from vllm.v1.attention.compression.scorer_options import ScorerOption


class H2OScorer(QKScorer):
    """Accumulate normalized attention mass per KV head and cache position."""

    name = "h2o"
    captures_queries = True
    accumulates_slot_scores = True

    OPTIONS = (
        ScorerOption(
            "observation_window",
            int,
            32,
            "Trailing prompt queries observed per compression interval; "
            "0 scores every prefill query.",
            requirement=("a non-negative integer", lambda value: value >= 0),
        ),
        ScorerOption(
            "query_batch_size",
            int,
            128,
            "Maximum query rows scored in one attention batch.",
            requirement=("a positive integer", lambda value: value > 0),
        ),
    )

    def __init__(
        self,
        num_kv_heads: int,
        head_size: int,
        num_q_per_kv: int = 1,
        *,
        observation_window: int = 32,
        query_batch_size: int = 128,
    ) -> None:
        super().__init__()
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size
        self.num_q_per_kv = num_q_per_kv
        self.observation_window = observation_window
        self.query_batch_size = query_batch_size

    @torch.no_grad()
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor | None = None,
        *,
        module: nn.Module | None = None,
        position_offset: int = 0,
    ) -> torch.Tensor:
        """Score a self-contained causal Q/K chunk, primarily for unit use."""
        del value, module, position_offset
        qlen = query.shape[0]
        keys = key.reshape(qlen, self.num_kv_heads, self.head_size)
        keys = keys.permute(1, 0, 2)
        prefix_lens = torch.zeros(
            self.num_kv_heads, dtype=torch.long, device=query.device
        )
        return self.score_cached_queries(
            query, keys, prefix_len=prefix_lens, kv_head_start=0, is_decode=False
        )

    @torch.no_grad()
    def score_cached_queries(
        self,
        query: torch.Tensor,
        keys: torch.Tensor,
        *,
        prefix_len: int | torch.Tensor,
        kv_head_start: int,
        is_decode: bool,
    ) -> torch.Tensor:
        """Return summed normalized attention ``[group_heads, positions]``.

        Qwen-style GQA is handled by grouping each query head with its owning
        KV head, calculating probabilities per query head, then averaging only
        within that KV head. All logits and normalization are FP32.
        """
        qlen = query.shape[0]
        num_heads = keys.shape[0]
        groups = self.num_q_per_kv
        q = query.reshape(qlen, self.num_kv_heads, groups, self.head_size).float()
        q = q[:, kv_head_start : kv_head_start + num_heads]
        q = q.permute(1, 2, 0, 3)
        k = keys.float()

        query_offset = 0
        if (
            not is_decode
            and self.observation_window > 0
            and qlen > self.observation_window
        ):
            query_offset = qlen - self.observation_window
            q = q[:, :, query_offset:]
        observed_len = q.shape[2]
        if isinstance(prefix_len, torch.Tensor):
            prefix = prefix_len.to(device=query.device, dtype=torch.long)
        else:
            prefix = torch.full(
                (num_heads,), prefix_len, device=query.device, dtype=torch.long
            )
        key_positions = torch.arange(keys.shape[1], device=query.device)
        contributions = torch.zeros(
            (num_heads, keys.shape[1]), device=query.device, dtype=torch.float32
        )
        for query_start in range(0, observed_len, self.query_batch_size):
            query_end = min(query_start + self.query_batch_size, observed_len)
            logits = torch.einsum("hgtd,hnd->hgtn", q[:, :, query_start:query_end], k)
            logits.mul_(1.0 / math.sqrt(self.head_size))
            query_positions = (
                prefix[:, None]
                + torch.arange(
                    query_offset + query_start,
                    query_offset + query_end,
                    device=query.device,
                    dtype=torch.long,
                )[None, :]
            )
            causal = key_positions[None, :] <= query_positions[:, :, None]
            logits.masked_fill_(~causal[:, None, :, :], torch.finfo(logits.dtype).min)
            probabilities = torch.softmax(logits, dim=-1)
            contributions += probabilities.mean(dim=1).sum(dim=1)
        return contributions.contiguous()
