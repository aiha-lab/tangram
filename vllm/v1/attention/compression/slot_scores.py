# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Where a live cache position's score comes from (budget regime).

A fixed budget locks nothing in, so every live position competes at every
eviction and a score must outlive its own chunk. Two ways to arrange that:
recompute it from what is cached, or persist what the position's own chunk
produced. Both write the same slot-addressed buffer, which the eviction
writeback compacts alongside the KV.

The choice is a property of the SCORER, not a tuning knob -- see
``make_slot_score_source``, which is also the one place it may be forced.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field as dataclass_field
from typing import Sequence

import numpy as np
import torch
from torch import nn

from vllm.logger import init_logger
from vllm.v1.attention.backends.ragged_layout import cluster_pages_token_major
from vllm.v1.attention.compression.qk_scorer_base import (
    RESCORE_INPUTS,
    RESCORE_KEYS,
    RESCORE_VALUES,
    CachedPositions,
    QueryChunk,
)

logger = init_logger(__name__)


@dataclass(frozen=True)
class KVCacheView:
    """Read access to one request's cached keys, addressed by COMPRESSED layer
    index and head group -- the way the compressor thinks. Built per step by the
    model runner, which owns the tensors, so a score source can read the cache
    without the compressor holding engine state.
    """
    #: KV cache tensors indexed by PHYSICAL layer.
    layer_kv_caches: list[torch.Tensor]
    #: ``[max_num_reqs, num_layers * num_groups, max_blocks_per_row]``.
    block_table_gpu: torch.Tensor
    #: This request's block-table row.
    row_idx: int
    #: Compressed position -> physical layer.
    compressed_layer_ids: np.ndarray
    num_groups: int
    block_size: int

    def materialize(
        self,
        compressed_layer_idx: int,
        group_idx: int,
        num_positions: int,
        wanted: Sequence[str],
    ) -> CachedPositions:
        """Read one head group's live slots, but only what the scorer asked for.

        ``wanted`` is the scorer's ``rescore_inputs``, so a key-only method
        pays for keys alone while one needing values gets them from the SAME
        read. The pages are strided across the pool, so this is a genuine read;
        it runs at block granularity, the trailing partial block sliced off
        after, keeping transient shapes to a few the allocator can reuse.
        """
        unknown = [name for name in wanted if name not in RESCORE_INPUTS]
        if unknown:
            raise ValueError(
                f"rescore_inputs {unknown} are not cache inputs; expected a "
                f"subset of {RESCORE_INPUTS}.")
        layer_idx = int(self.compressed_layer_ids[compressed_layer_idx])
        kv_cache = self.layer_kv_caches[layer_idx]
        block_size = self.block_size
        num_blocks = (num_positions + block_size - 1) // block_size
        block_ids = self.block_table_gpu[
            self.row_idx,
            layer_idx * self.num_groups + group_idx,
            :num_blocks,
        ].long()
        want_values = RESCORE_VALUES in wanted
        # ``key_only`` skips the value half of the page entirely when unused.
        pages = cluster_pages_token_major(
            kv_cache, block_ids, key_only=not want_values)

        def group_major(component: torch.Tensor) -> torch.Tensor:
            n_blocks, blk, page_group_size, head_size = component.shape
            flat = component.permute(2, 0, 1, 3).reshape(
                page_group_size, n_blocks * blk, head_size)
            return flat[:, :num_positions]

        keys_pages, values_pages = (
            (pages[0], pages[1]) if want_values else (pages, None))
        return CachedPositions(
            keys=group_major(keys_pages) if RESCORE_KEYS in wanted else None,
            values=(group_major(values_pages)
                    if values_pages is not None else None),
            num_positions=num_positions,
        )


def cluster_member_rows(
    cluster_members_cpu: np.ndarray, cluster_id: int, *, caller: str
) -> np.ndarray | None:
    """Member rows holding one cluster's slots, or ``None`` if it holds none.

    A cluster map assigns whole clusters, so a partly occupied one is rejected:
    its untouched members would keep scores from before the eviction and those
    would compete for retention. ``caller`` names the operation in that error.
    """
    rows = cluster_members_cpu[cluster_id]
    if not (rows < 0).any():
        return rows
    if (rows < 0).all():
        return None
    raise RuntimeError(
        f"{caller}: cluster {cluster_id} holds members in some columns but "
        f"not others ({rows.tolist()}); a cluster map must leave a cluster "
        "either full or empty.")


@dataclass
class ChunkScoreInputs:
    """Everything a score source may read for one chunk."""
    #: ``[num_layers, num_kv_heads, chunk_len]`` scores the scorer produced for
    #: the tokens just written. Zero-width when the source does not need them.
    pending: torch.Tensor
    #: ``[num_layers, num_groups]`` pre-chunk kept length per (layer, group).
    prev_lens_cpu: np.ndarray
    prev_lens_device: torch.Tensor
    chunk_len: int
    #: Read access to the cached keys; required by sources that rescore.
    cache_view: KVCacheView | None
    #: Query pieces since the previous H2O accumulation boundary.
    pending_queries: dict[int, list[QueryChunk]] = dataclass_field(
        default_factory=dict)
    #: Optional [num_layers, num_groups] endpoint through which the current
    #: H2O request has accumulated query contributions. Mutated by H2O only.
    h2o_query_coverage: np.ndarray | None = None
    #: Whether this input advances decode rather than prefill. Decode always
    #: requires complete query coverage; prefill requires it only for an
    #: observation window of zero.
    is_decode: bool = False


@dataclass(frozen=True)
class SlotFillTarget:
    """The slot-addressed buffer a source writes, plus the maps to address it."""
    #: ``[num_layers, num_kv_heads, slot_capacity]``.
    buffer: torch.Tensor
    #: The same storage as ``[num_layers * num_kv_heads, slot_capacity]``, for
    #: addressing by member row.
    flat: torch.Tensor
    #: ``[num_layers * num_kv_heads]`` member row -> flat cluster id.
    member_to_cluster: torch.Tensor
    #: ``[num_clusters, page_group_size]`` cluster + column -> member row,
    #: ``-1`` for an unfilled column. On the CPU so the per-cluster loop does
    #: not synchronise every iteration.
    cluster_members_cpu: np.ndarray
    num_layers: int
    num_kv_heads: int
    num_groups: int
    neg_inf: float


class SlotScoreSource(ABC):
    """Fills the slot-addressed score buffer for one chunk."""

    #: Stable identifier for logging.
    name: str
    #: Whether the per-chunk scorer must run at all: a recomputing source
    #: reads none of the chunk's own scores, so both its forward pass and its
    #: buffer write are skipped.
    needs_chunk_scores: bool

    #: Whether a slot's score must survive between steps. A source rewriting
    #: every live slot carries no history, so one buffer serves the whole step;
    #: one keeping what an earlier chunk wrote needs a buffer per request.
    #: ``WorkspaceSpec`` reads this to size it -- once vs ``max_num_seqs``.
    slots_persist_across_steps: bool

    @abstractmethod
    def describe(self) -> str:
        """One sentence for the startup log. The choice changes what the
        eviction ranks, so it is reported rather than left implicit -- but only
        by the caller that knows the regime consumes it."""

    @abstractmethod
    def fill(self, target: SlotFillTarget, inputs: ChunkScoreInputs) -> None:
        """Bring ``target.buffer`` up to date for every live slot.

        A source must leave a valid score at every slot in
        ``[0, prev_len + chunk_len)`` of each entry, and must neither read nor
        leave meaning beyond it: the writeback blanks that tail and the keep
        decision masks it.
        """

    def accumulate_pending(
        self, target: SlotFillTarget, inputs: ChunkScoreInputs,
    ) -> None:
        """Apply captured query contributions without making a keep decision."""
        del target, inputs


class PersistedChunkScores(SlotScoreSource):
    """Keep the score each position's own chunk produced.

    The fresh chunk's scores are scattered to ``[prev_len, prev_len + chunk)``
    and earlier slots left alone. No extra reads, but the ranking mixes scores
    calibrated against different chunks -- an approximation for any scorer whose
    score is relative to its own chunk.
    """

    name = "persist"
    needs_chunk_scores = True
    # An earlier chunk's scores are the whole point.
    slots_persist_across_steps = True

    def __init__(self, forced_over_recompute: bool = False) -> None:
        # Set only when the scorer COULD have rescored and persistence was
        # asked for anyway; it only keeps the startup line honest.
        self.forced_over_recompute = forced_over_recompute

    def describe(self) -> str:
        reason = ("although the scorer could rescore them — forced for an "
                  "ablation" if self.forced_over_recompute else
                  "the scorer cannot rescore cached positions")
        return (f"keeping each position's own chunk score ({reason}); scores "
                "from different chunks are ranked together, which is an "
                "approximation")

    def fill(self, target: SlotFillTarget, inputs: ChunkScoreInputs) -> None:
        pending = inputs.pending
        chunk_len = pending.shape[-1]
        # A member's write offset is its cluster's shared pre-chunk length.
        member_offset = inputs.prev_lens_device.reshape(-1)[
            target.member_to_cluster].view(
                target.num_layers, target.num_kv_heads, 1)
        write_idx = member_offset + torch.arange(
            chunk_len, device=pending.device, dtype=member_offset.dtype
        ).view(1, 1, chunk_len)
        target.buffer.scatter_(2, write_idx, pending)


class RecomputedCacheScores(SlotScoreSource):
    """Recompute every live position's score from the cached keys.

    What a key-similarity method (KeyDiff) actually specifies: the score is
    relative to the keys currently cached, so it is only correct against the
    present one. The keys being stored already, nothing else has to be -- the
    chunk's own scores are not needed, so the per-chunk scorer is skipped.

    Costs one read of the cached keys per eviction, ordered (layer, group) so
    only one group is materialised at a time. The writeback that follows already
    gathers and rewrites keys and values, so this is traffic already paid.
    """

    name = "recompute"
    needs_chunk_scores = False
    # ``fill`` rewrites every live slot and blanks the rest, so nothing an
    # earlier step left behind is ever read.
    slots_persist_across_steps = False

    def __init__(self, scorer: nn.Module) -> None:
        self.scorer = scorer

    def describe(self) -> str:
        return (
            f"rescoring every live position from the cached keys with "
            f"'{self.scorer.name}' "
            "at each eviction (its score is relative to the cache, so it is "
            "recomputed rather than stored)")

    def fill(self, target: SlotFillTarget, inputs: ChunkScoreInputs) -> None:
        view = inputs.cache_view
        if view is None:
            raise RuntimeError(
                "RecomputedCacheScores needs a KVCacheView: the score is a "
                "function of the cached keys, so the keep decision cannot run "
                "without read access to them.")
        live_lens = inputs.prev_lens_cpu + inputs.chunk_len
        flat = target.flat
        neg_inf = target.neg_inf
        for static_idx in range(target.num_layers):
            for group_idx in range(target.num_groups):
                cluster_id = static_idx * target.num_groups + group_idx
                rows = cluster_member_rows(
                    target.cluster_members_cpu, cluster_id, caller="fill")
                if rows is None:
                    continue
                num_positions = int(live_lens[static_idx, group_idx])
                if num_positions == 0:
                    flat[rows] = neg_inf
                    continue
                cached = view.materialize(
                    static_idx, group_idx, num_positions,
                    self.scorer.rescore_inputs)
                scores = self.scorer.score_cached(cached)
                flat[rows, :num_positions] = scores.to(flat.dtype)
                # Beyond the live extent nothing is cached; keep it unselectable
                # so a stale score can never win a rank.
                if num_positions < flat.shape[-1]:
                    flat[rows, num_positions:] = neg_inf


class H2OAccumulatedScores(SlotScoreSource):
    """Cumulative per-slot attention mass, compacted with its associated KV."""

    name = "h2o"
    needs_chunk_scores = False
    slots_persist_across_steps = True
    follows_positions = True

    def __init__(self, scorer: nn.Module) -> None:
        self.scorer = scorer

    def describe(self) -> str:
        window = getattr(self.scorer, "observation_window", 0)
        prompt = (
            "all prefill queries"
            if window == 0 else
            f"the trailing {window} prefill queries per compression interval"
        )
        return (
            "accumulating normalized attention contributions in FP32 for each "
            f"retained KV slot; prompt contributions use {prompt}")

    def fill(self, target: SlotFillTarget, inputs: ChunkScoreInputs) -> None:
        self.accumulate_pending(target, inputs)

    @staticmethod
    def _coalesce_query_chunks(
        chunks: list[QueryChunk],
        layer_idx: int,
        group_idx: int,
    ) -> list[QueryChunk]:
        """Merge contiguous decode queries into one causal scoring batch."""
        if len(chunks) < 2 or not all(chunk.is_decode for chunk in chunks):
            return chunks
        query_len = 0
        first_prefix = None
        for chunk in chunks:
            prefix = int(chunk.prefix_lens[layer_idx, group_idx])
            if first_prefix is None:
                first_prefix = prefix
            elif prefix != first_prefix + query_len:
                return chunks
            query_len += int(chunk.query.shape[0])
        return [QueryChunk(
            query=torch.cat([chunk.query for chunk in chunks], dim=0),
            prefix_lens=chunks[0].prefix_lens.clone(),
            is_decode=True,
        )]

    @staticmethod
    def _validate_query_coverage(
        target: SlotFillTarget,
        inputs: ChunkScoreInputs,
    ) -> np.ndarray:
        coverage = inputs.h2o_query_coverage
        if coverage is None:
            raise RuntimeError("H2O query coverage was not initialized")
        expected_shape = (target.num_layers, target.num_groups)
        if coverage.shape != expected_shape:
            raise RuntimeError(
                "H2O query coverage shape "
                f"{coverage.shape} != expected {expected_shape}")
        live_lens = inputs.prev_lens_cpu + inputs.chunk_len
        next_coverage = coverage.copy()
        for static_idx in range(target.num_layers):
            pending = inputs.pending_queries.get(static_idx, ())
            for group_idx in range(target.num_groups):
                covered = int(coverage[static_idx, group_idx])
                live_end = int(live_lens[static_idx, group_idx])
                cursor = covered
                if covered > live_end:
                    raise RuntimeError(
                        f"H2O query coverage for layer {static_idx}, group "
                        f"{group_idx} ends at {covered}, beyond live cache "
                        f"length {live_end}")
                for chunk_index, chunk in enumerate(pending):
                    query_len = int(chunk.query.shape[0])
                    if query_len == 0:
                        continue
                    if chunk.is_decode != inputs.is_decode:
                        raise RuntimeError(
                            f"H2O query phase mismatch for layer {static_idx}, "
                            f"chunk {chunk_index}: captured "
                            f"{'decode' if chunk.is_decode else 'prefill'} "
                            f"during {'decode' if inputs.is_decode else 'prefill'}")
                    start = int(chunk.prefix_lens[static_idx, group_idx])
                    if start != cursor:
                        raise RuntimeError(
                            f"H2O query coverage for layer {static_idx}, group "
                            f"{group_idx} starts at {start}, expected {cursor}; "
                            "a query range is missing or captured twice")
                    cursor += query_len
                    if cursor > live_end:
                        raise RuntimeError(
                            f"H2O query coverage for layer {static_idx}, group "
                            f"{group_idx} extends to {cursor}, beyond live cache "
                            f"length {live_end}")
                if cursor != live_end:
                    raise RuntimeError(
                        f"H2O query coverage for layer {static_idx}, group "
                        f"{group_idx} reached {cursor}, expected {live_end}; "
                        "captured queries do not cover every written cache slot")
                next_coverage[static_idx, group_idx] = cursor
        return next_coverage

    def accumulate_pending(
        self, target: SlotFillTarget, inputs: ChunkScoreInputs,
    ) -> None:
        full_coverage_required = (
            inputs.h2o_query_coverage is not None
            and (inputs.is_decode or self.scorer.observation_window == 0)
        )
        next_coverage = None
        if full_coverage_required:
            next_coverage = self._validate_query_coverage(target, inputs)
        if not inputs.pending_queries:
            if next_coverage is not None:
                inputs.h2o_query_coverage[...] = next_coverage
            return
        view = inputs.cache_view
        if view is None:
            raise RuntimeError(
                "H2OAccumulatedScores needs a KVCacheView after the attention "
                "forward has written the live KV.")
        live_lens = inputs.prev_lens_cpu + inputs.chunk_len
        for static_idx in range(target.num_layers):
            for group_idx in range(target.num_groups):
                cluster_id = static_idx * target.num_groups + group_idx
                rows = cluster_member_rows(
                    target.cluster_members_cpu, cluster_id,
                    caller="H2O accumulation")
                if rows is None:
                    continue
                prev_len = int(inputs.prev_lens_cpu[static_idx, group_idx])
                num_positions = int(live_lens[static_idx, group_idx])
                if num_positions > target.flat.shape[-1]:
                    raise RuntimeError(
                        f"H2O live length {num_positions} exceeds slot "
                        f"capacity {target.flat.shape[-1]}.")
                pending = inputs.pending_queries.get(static_idx, ())
                if num_positions > prev_len:
                    first_new = min(
                        (int(chunk.prefix_lens[static_idx, group_idx])
                         for chunk in pending),
                        default=prev_len,
                    )
                    target.flat[rows, first_new:num_positions] = 0.0
                cached = view.materialize(
                    static_idx, group_idx, num_positions, (RESCORE_KEYS,))
                keys = cached.require(RESCORE_KEYS)
                page_group_size = target.num_kv_heads // target.num_groups
                query_head_start = group_idx * page_group_size
                chunks = self._coalesce_query_chunks(
                    list(pending), static_idx, group_idx)
                for query_chunk in chunks:
                    prefix = query_chunk.prefix_lens[static_idx, group_idx]
                    contributions = self.scorer.score_cached_queries(
                        query_chunk.query,
                        keys,
                        prefix_len=int(prefix),
                        kv_head_start=query_head_start,
                        is_decode=query_chunk.is_decode,
                    )
                    target.flat[rows, :num_positions] = (
                        target.flat[rows, :num_positions] + contributions)
                if num_positions < target.flat.shape[-1]:
                    target.flat[rows, num_positions:] = target.neg_inf
        if next_coverage is not None:
            inputs.h2o_query_coverage[...] = next_coverage
        inputs.pending_queries.clear()


#: Valid source names, for logging and tests.
SLOT_SCORE_SOURCES: tuple[str, ...] = (
    PersistedChunkScores.name, RecomputedCacheScores.name)

#: Value asking for the source the scorer supports — the production setting.
SLOT_SCORE_SOURCE_AUTO = "auto"

#: Everything the configuration accepts: the automatic choice plus every
#: registered source, each of which can be forced for an ablation.
SLOT_SCORE_SOURCE_CHOICES: tuple[str, ...] = (
    SLOT_SCORE_SOURCE_AUTO, *SLOT_SCORE_SOURCES)


def _supports_recompute(scorer: nn.Module | None) -> bool:
    """Whether this scorer can score positions that are already in the cache."""
    return scorer is not None and getattr(scorer, "rescores_cache", False)


def make_slot_score_source(
    scorer: nn.Module | None,
    source: str = SLOT_SCORE_SOURCE_AUTO,
) -> SlotScoreSource:
    """Bind the score source, normally from what the scorer supports.

    ``"auto"``, the production setting, is not a real choice: a scorer either
    can rescore cached positions or cannot, and the wrong answer is either
    impossible or a silent accuracy loss. So recompute whenever the scorer
    offers it, persist otherwise.

    An explicit name overrides that for ONE reason, an ablation. For a rescoring
    scorer, moving from ratio to budget changes the retention target AND the
    score itself, so forcing ``"persist"`` holds the score fixed and the two can
    be measured apart. A measurement instrument, not a tuning knob -- it ranks
    by scores the method does not specify. Forcing ``"recompute"`` on a scorer
    that cannot rescore is rejected, not degraded.
    """
    if source != SLOT_SCORE_SOURCE_AUTO and source not in SLOT_SCORE_SOURCES:
        raise ValueError(
            f"slot score source must be one of {SLOT_SCORE_SOURCE_CHOICES}, "
            f"got {source!r}.")
    if scorer is not None and getattr(scorer, "accumulates_slot_scores", False):
        if source == RecomputedCacheScores.name:
            raise ValueError(
                "slot score source 'recompute' is incompatible with an "
                "accumulating scorer; H2O requires persistent slot scores.")
        return H2OAccumulatedScores(scorer)
    supports_recompute = _supports_recompute(scorer)
    if _source_class(supports_recompute, source) is RecomputedCacheScores:
        if not supports_recompute:
            scorer_name = (getattr(scorer, "name", type(scorer).__name__)
                           if scorer is not None else "none")
            raise ValueError(
                f"slot score source 'recompute' needs a scorer that can score "
                f"cached positions (sets rescores_cache and implements "
                f"score_cached), but the active scorer is "
                f"'{scorer_name}'. Use 'auto', or pick a scorer from "
                "scorer.RESCORING_QK_SCORERS.")
        return RecomputedCacheScores(scorer)
    forced_over_recompute = (supports_recompute
                            and source != SLOT_SCORE_SOURCE_AUTO)
    if forced_over_recompute:
        logger.warning(
            "KV budget eviction: slot score source forced to 'persist' while "
            "the active scorer can rescore the cache. Cached positions will be "
            "ranked by the score their own chunk produced, which is NOT what "
            "the scorer specifies — this setting is for ablations, not for "
            "serving. Unset --compression-slot-score-source to restore 'auto'.")
    return PersistedChunkScores(forced_over_recompute=forced_over_recompute)


def _source_class(
    supports_recompute: bool,
    source: str,
) -> type[SlotScoreSource]:
    """The selection RULE in one place: ``auto`` takes recompute exactly when
    the scorer can rescore, an explicit name is taken as given. Both entry
    points go through it, so the one that builds the source and the one that
    sizes its memory cannot drift apart."""
    if source == SLOT_SCORE_SOURCE_AUTO:
        return (RecomputedCacheScores if supports_recompute
                else PersistedChunkScores)
    return (RecomputedCacheScores if source == RecomputedCacheScores.name
            else PersistedChunkScores)


def slot_scores_persist_across_steps(scorer: str, source: str) -> bool:
    """Whether the slot score buffer needs one row per concurrent request,
    answered from the configuration alone.

    The workspace is allocated inside ``load_model``, before any scorer exists,
    so this cannot be asked of the source object -- and need not be: whether a
    scorer can rescore is a property of its CLASS, published as
    ``scorer.RESCORING_QK_SCORERS``, and the rule is shared with
    :py:func:`make_slot_score_source` through ``_source_class``.

    The ``"fastkvzip"`` gate is not a rescoring scorer, nor is any name outside
    the registry, so both answer True.
    """
    # Not at module scope: config validation imports this module too.
    from vllm.v1.attention.compression.scorer import (
        PERSISTENT_SLOT_QK_SCORERS,
        RESCORING_QK_SCORERS,
    )
    if scorer in PERSISTENT_SLOT_QK_SCORERS:
        return True
    cls = _source_class(scorer in RESCORING_QK_SCORERS, source)
    return cls.slots_persist_across_steps
