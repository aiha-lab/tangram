# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math

import numpy as np
import pytest
import torch

from vllm.v1.attention.compression.eviction_writeback import (
    SlotCompactionTarget,
    compact_slot_scores,
)
from vllm.v1.attention.compression.h2o import H2OScorer
from vllm.v1.attention.compression.qk_scorer_base import QueryChunk
from vllm.v1.attention.compression.slot_scores import (
    ChunkScoreInputs,
    H2OAccumulatedScores,
    KVCacheView,
    SlotFillTarget,
)


def test_h2o_independently_matches_causal_gqa_for_page_group_size_four():
    num_kv_heads = 8
    num_q_per_kv = 2
    query = torch.arange(16, dtype=torch.float32).reshape(1, 16, 1)
    query = query.expand(2, -1, -1).contiguous()
    keys = torch.tensor([[[0.0], [1.0]]] * num_kv_heads)
    scorer = H2OScorer(
        num_kv_heads=num_kv_heads,
        head_size=1,
        num_q_per_kv=num_q_per_kv,
        observation_window=2,
    )

    def expected_group(group_index):
        expected = []
        first_query_head = group_index * 4 * num_q_per_kv
        for kv_offset in range(4):
            q_heads = (
                first_query_head + kv_offset * num_q_per_kv,
                first_query_head + kv_offset * num_q_per_kv + 1,
            )
            # At query position 0, the causal mask leaves only key 0. At
            # position 1, the independent scalar softmax is over logits [0, q].
            key1_probabilities = [
                1.0 / (1.0 + math.exp(-float(query[1, q_head, 0])))
                for q_head in q_heads
            ]
            key1_mass = sum(key1_probabilities) / num_q_per_kv
            expected.append([2.0 - key1_mass, key1_mass])
        return torch.tensor(expected, dtype=torch.float32)

    for group_index in range(2):
        start = group_index * 4
        actual = scorer.score_cached_queries(
            query,
            keys[start : start + 4],
            prefix_len=0,
            kv_head_start=start,
            is_decode=False,
        )
        torch.testing.assert_close(
            actual, expected_group(group_index), atol=1e-6, rtol=0
        )


def test_h2o_accumulates_normalized_gqa_attention_and_tracks_compaction():
    scorer = H2OScorer(
        num_kv_heads=1, head_size=2, num_q_per_kv=2, observation_window=2
    )
    query = torch.tensor(
        [
            [[1.0, 0.0], [0.0, 1.0]],
            [[1.0, 0.0], [1.0, 1.0]],
            [[0.0, 1.0], [1.0, 0.0]],
        ]
    )
    keys = torch.tensor(
        [
            [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        ]
    )
    cache = torch.zeros(2, 1, 1, 4, 2)
    cache[0, 0, 0, :3] = keys[0]
    view = KVCacheView(
        layer_kv_caches=[cache],
        block_table_gpu=torch.zeros(1, 1, 1, dtype=torch.int32),
        row_idx=0,
        compressed_layer_ids=np.array([0]),
        num_groups=1,
        block_size=4,
    )
    buffer = torch.full((1, 1, 4), float("-inf"))
    cluster_members = np.array([[0]], dtype=np.int64)
    target = SlotFillTarget(
        buffer=buffer,
        flat=buffer.view(1, 4),
        member_to_cluster=torch.tensor([0]),
        cluster_members_cpu=cluster_members,
        num_layers=1,
        num_kv_heads=1,
        num_groups=1,
        neg_inf=float("-inf"),
    )
    pending = {
        0: [
            QueryChunk(
                query=query,
                prefix_lens=torch.zeros(1, 1, dtype=torch.long),
                is_decode=False,
            )
        ]
    }
    source = H2OAccumulatedScores(scorer)
    source.fill(
        target,
        ChunkScoreInputs(
            pending=torch.empty(1, 1, 0),
            prev_lens_cpu=np.zeros((1, 1), dtype=np.int64),
            prev_lens_device=torch.zeros(1, 1, dtype=torch.long),
            chunk_len=3,
            cache_view=view,
            pending_queries=pending,
        ),
    )

    expected = scorer.score_cached_queries(
        query, keys, prefix_len=0, kv_head_start=0, is_decode=False
    )
    torch.testing.assert_close(buffer[0, 0, :3], expected[0])
    torch.testing.assert_close(expected.sum(), torch.tensor(2.0))
    assert torch.isneginf(buffer[0, 0, 3])
    assert not pending

    decode_query = torch.tensor([[[1.0, 1.0], [0.0, 1.0]]])
    decode_keys = torch.cat([keys, torch.tensor([[[0.0, 1.0]]])], dim=1)
    cache[0, 0, 0, 3] = decode_keys[0, 3]
    decode_pending = {
        0: [
            QueryChunk(
                query=decode_query,
                prefix_lens=torch.tensor([[3]]),
                is_decode=True,
            )
        ]
    }
    source.accumulate_pending(
        target,
        ChunkScoreInputs(
            pending=torch.empty(1, 1, 0),
            prev_lens_cpu=np.array([[3]], dtype=np.int64),
            prev_lens_device=torch.tensor([[3]]),
            chunk_len=1,
            cache_view=view,
            pending_queries=decode_pending,
        ),
    )
    decode_expected = scorer.score_cached_queries(
        decode_query, decode_keys, prefix_len=3, kv_head_start=0, is_decode=True
    )
    accumulated = expected[0] + decode_expected[0, :3]
    torch.testing.assert_close(buffer[0, 0, :3], accumulated)
    torch.testing.assert_close(buffer[0, 0, 3], decode_expected[0, 3])
    torch.testing.assert_close(decode_expected.sum(), torch.tensor(1.0))

    compact_slot_scores(
        SlotCompactionTarget(
            flat=buffer.view(1, 4),
            cluster_members_cpu=cluster_members,
            neg_inf=float("-inf"),
        ),
        cluster_id=0,
        keep_positions=torch.tensor([[0, 2, 3]]),
        kept_length=3,
    )
    torch.testing.assert_close(
        buffer[0, 0, :3],
        torch.stack([accumulated[0], accumulated[2], decode_expected[0, 3]]),
    )
    assert torch.isneginf(buffer[0, 0, 3])


def _full_prefill_reference(scorer, query, keys, prefix_len):
    qlen = query.shape[0]
    scores = torch.zeros(keys.shape[0], keys.shape[1], dtype=torch.float32)
    q = query.reshape(
        qlen, scorer.num_kv_heads, scorer.num_q_per_kv, scorer.head_size
    ).float()
    key_positions = torch.arange(keys.shape[1])
    for query_index in range(qlen):
        causal = key_positions <= prefix_len + query_index
        for kv_index in range(keys.shape[0]):
            probabilities = []
            for query_group in range(scorer.num_q_per_kv):
                logits = torch.einsum(
                    "d,nd->n",
                    q[query_index, kv_index, query_group],
                    keys[kv_index].float(),
                ) / math.sqrt(scorer.head_size)
                logits.masked_fill_(~causal, torch.finfo(logits.dtype).min)
                probabilities.append(torch.softmax(logits, dim=-1))
            scores[kv_index] += torch.stack(probabilities).mean(dim=0)
    return scores


def test_h2o_full_prefill_batched_scoring_matches_full_matrix_reference():
    generator = torch.Generator().manual_seed(1234)
    scorer = H2OScorer(
        num_kv_heads=2,
        head_size=4,
        num_q_per_kv=3,
        observation_window=0,
        query_batch_size=4,
    )
    query = torch.randn(19, 6, 4, generator=generator)
    keys = torch.randn(2, 24, 4, generator=generator)

    expected = _full_prefill_reference(scorer, query, keys, 5)
    actual = scorer.score_cached_queries(
        query, keys, prefix_len=5, kv_head_start=0, is_decode=False
    )

    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
    assert int(actual.sum()) == 19 * 2


def test_h2o_receive_query_retains_all_or_trailing_split_prefill_queries():
    from types import SimpleNamespace

    from vllm.v1.attention.compression.compressor import (
        KVCompressor,
        _RequestCompressState,
    )

    split_lengths = (513, 777, 758)
    for window, expected_total, expected_prefix in (
        (0, 2048, 0),
        (32, 32, 2016),
    ):
        scorer = H2OScorer(num_kv_heads=1, head_size=1, observation_window=window)
        state = _RequestCompressState(row=0, score_store=SimpleNamespace())
        compressor = SimpleNamespace(scorers=[scorer], req_state={"req": state})
        start = 0
        for length in split_lengths:
            KVCompressor.receive_query(
                compressor,
                "req",
                0,
                torch.ones(length, 1, 1),
                torch.full((1, 1), start, dtype=torch.long),
                False,
            )
            start += length
        pending = state.pending_queries[0]
        assert sum(piece.query.shape[0] for piece in pending) == expected_total
        assert int(pending[0].prefix_lens[0, 0]) == expected_prefix


@pytest.mark.parametrize(
    ("is_decode", "observation_window"),
    [
        (False, 0),
        (True, 32),
    ],
)
def test_h2o_rejects_missing_layer_query_capture(is_decode, observation_window):
    scorer = H2OScorer(
        num_kv_heads=1,
        head_size=2,
        num_q_per_kv=1,
        observation_window=observation_window,
    )
    caches = []
    for _ in range(2):
        cache = torch.zeros(2, 1, 1, 3, 2)
        cache[0, 0, 0, :3] = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        caches.append(cache)
    view = KVCacheView(
        layer_kv_caches=caches,
        block_table_gpu=torch.zeros(1, 2, 1, dtype=torch.int32),
        row_idx=0,
        compressed_layer_ids=np.array([0, 1]),
        num_groups=1,
        block_size=3,
    )
    buffer = torch.full((2, 1, 3), float("-inf"))
    target = SlotFillTarget(
        buffer=buffer,
        flat=buffer.view(2, 3),
        member_to_cluster=torch.tensor([0, 1]),
        cluster_members_cpu=np.array([[0], [1]], dtype=np.int64),
        num_layers=2,
        num_kv_heads=1,
        num_groups=1,
        neg_inf=float("-inf"),
    )
    pending = {
        0: [
            QueryChunk(
                query=torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]], [[1.0, 1.0]]]),
                prefix_lens=torch.zeros(2, 1, dtype=torch.long),
                is_decode=is_decode,
            )
        ]
    }
    coverage = np.zeros((2, 1), dtype=np.int64)

    with pytest.raises(RuntimeError, match="query coverage for layer 1"):
        H2OAccumulatedScores(scorer).fill(
            target,
            ChunkScoreInputs(
                pending=torch.empty(2, 1, 0),
                prev_lens_cpu=np.zeros((2, 1), dtype=np.int64),
                prev_lens_device=torch.zeros(2, 1, dtype=torch.long),
                chunk_len=3,
                cache_view=view,
                pending_queries=pending,
                h2o_query_coverage=coverage,
                is_decode=is_decode,
            ),
        )
    assert np.array_equal(coverage, np.zeros((2, 1), dtype=np.int64))
    assert torch.isneginf(buffer).all()


def test_h2o_split_full_prefill_survives_compaction_and_later_queries():
    generator = torch.Generator().manual_seed(4321)
    query = torch.randn(11, 1, 3, generator=generator)
    keys = torch.randn(1, 11, 3, generator=generator)
    scorer = H2OScorer(
        num_kv_heads=1,
        head_size=3,
        num_q_per_kv=1,
        observation_window=0,
        query_batch_size=2,
    )
    cache = torch.zeros(2, 1, 1, 12, 3)
    cache[0, 0, 0, :11] = keys[0]
    view = KVCacheView(
        layer_kv_caches=[cache],
        block_table_gpu=torch.zeros(1, 1, 1, dtype=torch.int32),
        row_idx=0,
        compressed_layer_ids=np.array([0]),
        num_groups=1,
        block_size=12,
    )
    buffer = torch.full((1, 1, 12), float("-inf"))
    target = SlotFillTarget(
        buffer=buffer,
        flat=buffer.view(1, 12),
        member_to_cluster=torch.tensor([0]),
        cluster_members_cpu=np.array([[0]], dtype=np.int64),
        num_layers=1,
        num_kv_heads=1,
        num_groups=1,
        neg_inf=float("-inf"),
    )
    split = {
        0: [
            QueryChunk(query[:4], torch.zeros(1, 1, dtype=torch.long), False),
            QueryChunk(query[4:9], torch.full((1, 1), 4, dtype=torch.long), False),
            QueryChunk(query[9:], torch.full((1, 1), 9, dtype=torch.long), False),
        ]
    }
    coverage = np.zeros((1, 1), dtype=np.int64)
    H2OAccumulatedScores(scorer).fill(
        target,
        ChunkScoreInputs(
            pending=torch.empty(1, 1, 0),
            prev_lens_cpu=np.zeros((1, 1), dtype=np.int64),
            prev_lens_device=torch.zeros(1, 1, dtype=torch.long),
            chunk_len=11,
            cache_view=view,
            pending_queries=split,
            h2o_query_coverage=coverage,
        ),
    )
    expected = scorer.score_cached_queries(
        query, keys, prefix_len=0, kv_head_start=0, is_decode=False
    )[0]
    torch.testing.assert_close(buffer[0, 0, :11], expected, atol=2e-6, rtol=2e-6)

    compact_slot_scores(
        SlotCompactionTarget(
            flat=buffer.view(1, 12),
            cluster_members_cpu=np.array([[0]], dtype=np.int64),
            neg_inf=float("-inf"),
        ),
        cluster_id=0,
        keep_positions=torch.tensor([[0, 4, 7, 10]]),
        kept_length=4,
    )
    torch.testing.assert_close(
        buffer[0, 0, :4], expected[[0, 4, 7, 10]], atol=2e-6, rtol=2e-6
    )
    assert torch.isneginf(buffer[0, 0, 4:]).all()

    coverage[...] = 4
    later_query = torch.randn(2, 1, 3, generator=generator)
    later_keys = torch.randn(2, 3, generator=generator)
    cache[0, 0, 0, :4] = keys[0, [0, 4, 7, 10]]
    cache[0, 0, 0, 4:6] = later_keys
    H2OAccumulatedScores(scorer).accumulate_pending(
        target,
        ChunkScoreInputs(
            pending=torch.empty(1, 1, 0),
            prev_lens_cpu=np.array([[4]], dtype=np.int64),
            prev_lens_device=torch.tensor([[4]]),
            chunk_len=2,
            cache_view=view,
            pending_queries={
                0: [
                    QueryChunk(
                        query=later_query,
                        prefix_lens=torch.tensor([[4]], dtype=torch.long),
                        is_decode=False,
                    )
                ]
            },
            h2o_query_coverage=coverage,
        ),
    )
    kept_keys = torch.cat([keys[0, [0, 4, 7, 10]], later_keys]).unsqueeze(0)
    later_contributions = scorer.score_cached_queries(
        later_query, kept_keys, prefix_len=4, kv_head_start=0, is_decode=False
    )[0]
    expected_after_prefill = expected[[0, 4, 7, 10]]
    expected_after_prefill = torch.cat(
        [
            expected_after_prefill + later_contributions[:4],
            later_contributions[4:],
        ]
    )
    torch.testing.assert_close(
        buffer[0, 0, :6], expected_after_prefill, atol=2e-6, rtol=2e-6
    )

    decode_query = torch.randn(1, 1, 3, generator=generator)
    decode_key = torch.randn(1, 3, generator=generator)
    cache[0, 0, 0, 6] = decode_key[0]
    H2OAccumulatedScores(scorer).accumulate_pending(
        target,
        ChunkScoreInputs(
            pending=torch.empty(1, 1, 0),
            prev_lens_cpu=np.array([[6]], dtype=np.int64),
            prev_lens_device=torch.tensor([[6]]),
            chunk_len=1,
            cache_view=view,
            pending_queries={
                0: [
                    QueryChunk(
                        query=decode_query,
                        prefix_lens=torch.tensor([[6]], dtype=torch.long),
                        is_decode=True,
                    )
                ]
            },
            h2o_query_coverage=coverage,
            is_decode=True,
        ),
    )
    decode_keys = torch.cat([kept_keys, decode_key.unsqueeze(0)], dim=1)
    decode_contributions = scorer.score_cached_queries(
        decode_query, decode_keys, prefix_len=6, kv_head_start=0, is_decode=True
    )[0]
    expected_final = torch.cat(
        [
            expected_after_prefill + decode_contributions[:6],
            decode_contributions[6:],
        ]
    )
    torch.testing.assert_close(buffer[0, 0, :7], expected_final, atol=2e-6, rtol=2e-6)
    assert int(coverage[0, 0]) == 7
    H2OAccumulatedScores(scorer).accumulate_pending(
        target,
        ChunkScoreInputs(
            pending=torch.empty(1, 1, 0),
            prev_lens_cpu=np.array([[6]], dtype=np.int64),
            prev_lens_device=torch.tensor([[6]]),
            chunk_len=1,
            cache_view=view,
            h2o_query_coverage=coverage,
            is_decode=True,
        ),
    )
    torch.testing.assert_close(buffer[0, 0, :7], expected_final, atol=2e-6, rtol=2e-6)
    assert torch.isneginf(buffer[0, 0, 7:]).all()


@pytest.mark.parametrize(
    ("decode_before", "run_compression"), [(30, False), (31, True)]
)
def test_h2o_scheduler_evicts_only_at_decode_interval(
    decode_before,
    run_compression,
):
    from types import SimpleNamespace

    from vllm.config.cache import CacheConfig
    from vllm.v1.core.sched.scheduler import Scheduler

    prompt_tokens = 100
    scheduler = SimpleNamespace(
        cache_config=CacheConfig(
            compression_budget_tokens=2048,
            compression_budget_scope="uniform",
            compression_evict_current_chunk=True,
            compression_h2o_eviction_interval=32,
            compression_scorer="h2o",
            page_group_size=4,
        )
    )
    request = SimpleNamespace(
        request_id="request",
        num_prompt_tokens=prompt_tokens,
        num_computed_tokens=prompt_tokens + decode_before,
    )
    metadata = {}

    Scheduler._maybe_add_compression_metadata(
        scheduler, request, num_new_tokens=1, compression_metadata=metadata
    )

    item = metadata[request.request_id]
    assert item.is_decode
    assert item.run_compression is run_compression
    assert item.compression_chunk_len == decode_before + 1


def test_h2o_buffered_decode_matches_immediate_scores_and_retained_indices():
    generator = torch.Generator().manual_seed(5678)
    initial_len = 7
    decode_len = 32
    total_len = initial_len + decode_len
    scorer = H2OScorer(
        num_kv_heads=1,
        head_size=5,
        num_q_per_kv=1,
        observation_window=32,
        query_batch_size=8,
    )
    query = torch.randn(decode_len, 1, 5, generator=generator)
    keys = torch.randn(1, total_len, 5, generator=generator)
    cache = torch.zeros(2, 1, 1, total_len, 5)
    cache[0, 0, 0] = keys[0]
    view = KVCacheView(
        layer_kv_caches=[cache],
        block_table_gpu=torch.zeros(1, 1, 1, dtype=torch.int32),
        row_idx=0,
        compressed_layer_ids=np.array([0]),
        num_groups=1,
        block_size=total_len,
    )
    cluster_members = np.array([[0]], dtype=np.int64)
    target_members = torch.tensor([0])

    def make_target(buffer):
        return SlotFillTarget(
            buffer=buffer,
            flat=buffer.view(1, total_len),
            member_to_cluster=target_members,
            cluster_members_cpu=cluster_members,
            num_layers=1,
            num_kv_heads=1,
            num_groups=1,
            neg_inf=float("-inf"),
        )

    initial_scores = torch.arange(initial_len, dtype=torch.float32) / 10.0 + 0.25
    immediate = torch.full((1, 1, total_len), float("-inf"))
    immediate[0, 0, :initial_len] = initial_scores
    immediate_source = H2OAccumulatedScores(scorer)
    for step in range(decode_len):
        pending = {
            0: [
                QueryChunk(
                    query=query[step : step + 1],
                    prefix_lens=torch.full(
                        (1, 1), initial_len + step, dtype=torch.long
                    ),
                    is_decode=True,
                )
            ]
        }
        immediate_source.accumulate_pending(
            make_target(immediate),
            ChunkScoreInputs(
                pending=torch.empty(1, 1, 0),
                prev_lens_cpu=np.array([[initial_len + step]], dtype=np.int64),
                prev_lens_device=torch.full(
                    (1, 1), initial_len + step, dtype=torch.long
                ),
                chunk_len=1,
                cache_view=view,
                pending_queries=pending,
            ),
        )

    buffered = torch.full((1, 1, total_len), float("-inf"))
    buffered[0, 0, :initial_len] = initial_scores
    pending = {
        0: [
            QueryChunk(
                query=query[step : step + 1],
                prefix_lens=torch.full((1, 1), initial_len + step, dtype=torch.long),
                is_decode=True,
            )
            for step in range(decode_len)
        ]
    }
    H2OAccumulatedScores(scorer).accumulate_pending(
        make_target(buffered),
        ChunkScoreInputs(
            pending=torch.empty(1, 1, 0),
            prev_lens_cpu=np.array([[total_len - 1]], dtype=np.int64),
            prev_lens_device=torch.tensor([[total_len - 1]], dtype=torch.long),
            chunk_len=1,
            cache_view=view,
            pending_queries=pending,
        ),
    )

    torch.testing.assert_close(buffered[0, 0], immediate[0, 0], atol=2e-6, rtol=2e-6)
    keep = 16
    immediate_indices = (
        torch.topk(immediate[0, 0], keep, largest=True).indices.sort().values
    )
    buffered_indices = (
        torch.topk(buffered[0, 0], keep, largest=True).indices.sort().values
    )
    assert torch.equal(buffered_indices, immediate_indices)

    compact_slot_scores(
        SlotCompactionTarget(
            flat=buffered.view(1, total_len),
            cluster_members_cpu=cluster_members,
            neg_inf=float("-inf"),
        ),
        cluster_id=0,
        keep_positions=buffered_indices.unsqueeze(0),
        kept_length=keep,
    )
    torch.testing.assert_close(
        buffered[0, 0, :keep],
        immediate[0, 0, buffered_indices],
        atol=2e-6,
        rtol=2e-6,
    )
