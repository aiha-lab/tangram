# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import field
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from pydantic import Field, SkipValidation, field_validator
from pydantic.dataclasses import dataclass

from vllm.config.utils import config
from vllm.logger import init_logger
from vllm.utils.mem_constants import GiB_bytes
from vllm.utils.mem_utils import get_cpu_memory
from vllm.config.compression import (
    validate_extended_fields,
    validate_model_support,
)

if TYPE_CHECKING:
    from vllm.config.parallel import ParallelConfig
else:
    ParallelConfig = Any

logger = init_logger(__name__)

BlockSize = Literal[1, 8, 16, 32, 64, 128, 256]
CacheDType = Literal[
    "auto",
    "bfloat16",
    "fp8",
    "fp8_e4m3",
    "fp8_e5m2",
    "fp8_inc",
    "fp8_ds_mla",
]
MambaDType = Literal["auto", "float32"]
PrefixCachingHashAlgo = Literal["sha256", "sha256_cbor"]
KVOffloadingBackend = Literal["native", "lmcache"]


@config
@dataclass
class CacheConfig:
    """Configuration for the KV cache."""

    block_size: SkipValidation[BlockSize] = None  # type: ignore
    """Size of a contiguous cache block in number of tokens. On CUDA devices,
    only block sizes up to 32 are supported.

    This config has no static default. If left unspecified by the user, it will
    be set in `Platform.check_and_update_config()` based on the current
    platform."""
    gpu_memory_utilization: float = Field(default=0.9, gt=0, le=1)
    """The fraction of GPU memory to be used for the model executor, which can
    range from 0 to 1. For example, a value of 0.5 would imply 50% GPU memory
    utilization. If unspecified, will use the default value of 0.9. This is a
    per-instance limit, and only applies to the current vLLM instance. It does
    not matter if you have another vLLM instance running on the same GPU. For
    example, if you have two vLLM instances running on the same GPU, you can
    set the GPU memory utilization to 0.5 for each instance."""
    swap_space: float = Field(default=4, ge=0)
    """Size of the CPU swap space per GPU (in GiB)."""
    cache_dtype: CacheDType = "auto"
    """Data type for kv cache storage. If "auto", will use model data type.
    CUDA 11.8+ supports fp8 (=fp8_e4m3) and fp8_e5m2. ROCm (AMD GPU) supports
    fp8 (=fp8_e4m3). Intel Gaudi (HPU) supports fp8 (using fp8_inc).
    Some models (namely DeepSeekV3.2) default to fp8, set to bfloat16 to use
    bfloat16 instead, this is an invalid option for models that do not default
    to fp8.
    """
    is_attention_free: bool = False
    """Whether the model is attention-free. This is primarily set in
    `ModelConfig` and that value should be manually duplicated here."""
    num_gpu_blocks_override: int | None = None
    """Number of GPU blocks to use. This overrides the profiled `num_gpu_blocks`
    if specified. Does nothing if `None`. Used for testing preemption."""
    sliding_window: int | None = None
    """Sliding window size for the KV cache. This is primarily set in
    `ModelConfig` and that value should be manually duplicated here."""
    enable_prefix_caching: bool = True
    """Whether to enable prefix caching."""
    prefix_caching_hash_algo: PrefixCachingHashAlgo = "sha256"
    """Set the hash algorithm for prefix caching:\n
    - "sha256" uses Pickle for object serialization before hashing.\n
    - "sha256_cbor" provides a reproducible, cross-language compatible hash. It
    serializes objects using canonical CBOR and hashes them with SHA-256."""
    cpu_offload_gb: float = Field(default=0, ge=0)
    """The space in GiB to offload to CPU, per GPU. Default is 0, which means
    no offloading. Intuitively, this argument can be seen as a virtual way to
    increase the GPU memory size. For example, if you have one 24 GB GPU and
    set this to 10, virtually you can think of it as a 34 GB GPU. Then you can
    load a 13B model with BF16 weight, which requires at least 26GB GPU memory.
    Note that this requires fast CPU-GPU interconnect, as part of the model is
    loaded from CPU memory to GPU memory on the fly in each model forward pass.
    """
    calculate_kv_scales: bool = False
    """This enables dynamic calculation of `k_scale` and `v_scale` when
    kv_cache_dtype is fp8. If `False`, the scales will be loaded from the model
    checkpoint if available. Otherwise, the scales will default to 1.0."""
    cpu_kvcache_space_bytes: int | None = None
    """(CPU backend only) CPU key-value cache space."""
    mamba_page_size_padded: int | None = None
    """ Optional override for mamba page size; used by hybrid mamba/attention
    models to ensure exact alignment with attention page size."""
    mamba_block_size: int | None = Field(default=None, gt=0)
    """Size of a contiguous cache block in number of tokens for mamba cache.
    Can be set only when prefix caching is enabled.
    Value must be a multiple of 8 to align with causal_conv1d kernel."""
    mamba_cache_dtype: MambaDType = "auto"
    """The data type to use for the Mamba cache (both the conv as well as the
    ssm state). If set to 'auto', the data type will be inferred from the model
    config."""
    mamba_ssm_cache_dtype: MambaDType = "auto"
    """The data type to use for the Mamba cache (ssm state only, conv state will
    still be controlled by mamba_cache_dtype). If set to 'auto', the data type
    for the ssm state will be determined by mamba_cache_dtype."""

    # Will be set after profiling.
    num_gpu_blocks: int | None = field(default=None, init=False)
    """The number of blocks to allocate for GPU memory."""
    num_cpu_blocks: int | None = field(default=None, init=False)
    """The number of blocks to allocate for CPU memory."""

    kv_sharing_fast_prefill: bool = False
    """This feature is work in progress and no prefill optimization takes place
    with this flag enabled currently.

    In some KV sharing setups, e.g. YOCO (https://arxiv.org/abs/2405.05254),
    some layers can skip tokens corresponding to prefill. This flag enables
    attention metadata for eligible layers to be overridden with metadata
    necessary for implementing this optimization in some models (e.g. Gemma3n)
    """

    kv_cache_memory_bytes: int | None = None
    """Size of KV Cache per GPU in bytes. By default, this is set to None
    and vllm can automatically infer the kv cache size based on
    gpu_memory_utilization. However, users may want to manually specify
    the kv cache memory size. kv_cache_memory_bytes allows more fine-grain
    control of how much memory gets used when compared with using
    gpu_memory_utilization. Note that kv_cache_memory_bytes
    (when not-None) ignores gpu_memory_utilization"""

    kv_offloading_size: float | None = None
    """Size of the KV cache offloading buffer in GiB. When TP > 1, this is
    the total buffer size summed across all TP ranks. By default, this is set
    to None, which means no KV offloading is enabled. When set with
    kv_offloading_backend, vLLM will enable KV cache offloading to CPU"""

    kv_offloading_backend: KVOffloadingBackend | None = None
    """The backend to use for KV cache offloading. Supported backends include
    'native' (vLLM native CPU offloading), 'lmcache' This option must be used
    together with kv_offloading_size."""

    # Ragged paging.
    page_group_size: int | None = 4
    """Head-group size; ``None`` disables ragged paging.
    Must divide ``num_kv_heads``."""
    head_group_cluster_map: str | None = None
    """Head-group cluster map ``.npz`` (``cluster_of`` / ``column_of`` arrays
    built by ``tools/head_group_clustering``) clustering KV heads by retention
    similarity, possibly across layers. Only physical KV placement changes, so
    at no compression the output matches the identity map. Three forms: ``None``
    (default) auto-resolves the bundled map for this model /
    ``compression_scorer`` / ``page_group_size`` /
    ``compression_budget_scope``, falling back to identity when
    none matches; an explicit path loads strictly; ``"identity"`` forces the
    identity (adjacent-head) map. Requires ``page_group_size`` set."""

    # KV cache compression. Generalized over two orthogonal axes: budget
    # scope (``compression_budget_scope``) and score producer
    # (``compression_scorer``).
    compression_ratio: float | None = None
    """Fraction of the KV cache to EVICT (KVpress convention: higher is more
    aggressive), and one of the two compression on/off switches: unset
    (default) or ``0.0`` means no compression; ``0 < r < 1`` enables it
    (requires ``page_group_size``); ``>= 1.0`` is rejected. Mutually exclusive
    with ``compression_budget_tokens`` — a run has ONE retention target. All
    internal math uses the kept fraction, ``compression_keep_ratio``."""
    compression_budget_tokens: int | None = None
    """Fixed KV cache budget in tokens per (layer, head group), and the second
    compression on/off switch (``None`` = off).

    Setting it selects the BUDGET eviction regime instead of the ratio one, the
    formulation the KeyDiff / H2O / SnapKV references use: while the cache fits
    the budget nothing is evicted; the first chunk that would overflow it cuts
    the cache back to the budget by keeping the highest-scoring positions
    outside the sink and the protected recent tail (see
    ``compression_evict_current_chunk``). Unlike ``compression_ratio`` the
    target is absolute, so it holds without knowing the prompt length in
    advance, and no position is locked in — one kept by an earlier chunk
    competes again every chunk, which is what lets a bounded cache admit later,
    more important tokens.

    As with ``compression_ratio``, ``compression_budget_scope`` decides the
    SCOPE the budget is shared over: ``"uniform"`` gives every (layer, head
    group) exactly this length, while ``"layer"`` / ``"global"`` pool it so
    strong groups keep more than weak ones at the same total. The budget applies
    during prompt processing; H2O also enforces it during decode at
    ``compression_h2o_eviction_interval`` boundaries.

    Must exceed ``compression_n_sink_tokens`` plus the protected tail, so there
    is something left to keep."""
    compression_evict_current_chunk: bool = False
    """Budget regime only: whether the chunk just written is itself an eviction
    candidate.

    ``False`` (default) protects the whole fresh chunk, so only positions from
    earlier chunks compete — the reference behaviour, and the more accurate one
    in our measurements. ``True`` protects only the always-kept
    ``compression_window_size`` recent tokens and lets the rest of the fresh
    chunk compete like any other region, which reaches the budget sooner on
    prompts whose chunk size is large relative to the budget. Requires a
    budget: the ratio regime's protected tail is always the recent window."""
    compression_slot_score_source: str = "auto"
    """Budget regime only: where a cached position's score comes from when it
    competes in a later chunk's eviction.

    ``"auto"`` (default, the only setting meant for serving) derives it from the
    scorer, which is the thing that decides it: a scorer whose score is relative
    to the cache (KeyDiff) rescores every live position from the cached keys
    (``"recompute"``); H2O keeps its cumulative attention statistics in the
    persistent slot buffer; chunk-local scorers keep each position's own chunk
    score (``"persist"``). See ``slot_scores.py``.

    Naming a source forces it, which exists for ablations: switching a KeyDiff
    run from a ratio to a budget changes the retention target AND the score
    (chunk-local anchor -> whole-cache anchor) at once, and forcing ``"persist"``
    holds the score at what the ratio regime ranks so the two effects can be
    measured apart. Forcing ``"persist"`` on a rescoring scorer therefore ranks
    positions by scores the method does not specify; forcing ``"recompute"`` on a
    scorer that cannot rescore is rejected. Requires
    ``compression_budget_tokens``: the ratio regime has no cached position to
    score, so a forced source there would silently do nothing."""
    compression_window_size: int = 32
    """Recent tokens always kept during scoring."""
    compression_n_sink_tokens: int = 4
    """Prefix sink tokens always kept during scoring."""
    compression_floor_min: int = 512
    """Per-(layer, group) ``kept_lengths`` floor in tokens; 0 disables it."""
    compression_chunk_size: int = 2048
    """Chunk size for compression-aware chunked prefill (independent from
    ``long_prefill_token_threshold``)."""
    compression_h2o_eviction_interval: int = 32
    """Generated tokens between H2O decode-time eviction decisions."""
    compression_gate_path: str = "fastkvzip"
    """Gate checkpoint (used only when ``compression_scorer == "fastkvzip"``).
    The default ``"fastkvzip"`` sentinel triggers a HuggingFace Hub download
    from ``hmkim97/tangram-gate``; a local path is also accepted."""

    # --- Compression: two orthogonal axes (budget scope + scorer) ---
    compression_budget_scope: str = "layer"
    """Axis 1 — the scope the retention budget is balanced over (the rule
    turning eval scores into a per-(layer, group) kept count). One of:

    * ``"layer"`` (default) — each layer gets an equal share of the budget,
      pooled across the head groups within it: strong groups keep more, weak
      ones less. Immune to cross-layer score-scale disparity. Needs a
      within-layer cluster map; TP=1 only.
    * ``"global"`` — one budget pooled across ALL layers and head groups, so
      important groups in any layer can keep more. Sensitive to cross-layer
      score-scale disparity (a layer with systematically larger scores
      monopolises budget). Needs a cross-layer (global) cluster map; TP=1 only.
    * ``"uniform"`` — every (layer, group) keeps the same count
      ``floor(compression_keep_ratio * eval_len)``. Positions still differ per
      head; only the kept *count* is uniform. The only scope available under
      TP>1.

    The accepted set is owned by ``budget_scope.BUDGET_SCOPES``."""
    compression_scorer: str = "snapkv"
    """Axis 2 — score producer, defaulting to ``"snapkv"``. The gate-free
    scorers need no checkpoint: SnapKV scores from observation-window attention
    over the chunk's post-RoPE query/key; H2O accumulates normalized attention
    contributions in persistent per-slot scores and also evicts during decode;
    KeyDiff scores key similarity to the chunk's mean key direction;
    StreamingLLM uses token recency, and TOVA uses last-query attention.
    ``"fastkvzip"`` instead uses the trained gate over hidden_states (needs a
    checkpoint)."""
    compression_scorer_options: dict[str, str] = field(default_factory=dict)
    """Axis 2 — settings that only the selected ``compression_scorer``
    understands, as ``{key: value}`` (CLI: ``--compression-scorer-options
    key=value,key=value``, or a JSON object).

    Each scorer DECLARES the settings it accepts, their types, their defaults
    and their help text (``QKScorer.OPTIONS``; see
    ``compression/scorer_options.py``), and this one channel carries them. That
    is deliberate: a scorer-specific configuration field would have to be added
    here, in the CLI, in the ``LLM`` entrypoint and in two factory signatures
    every time a scorer gains a setting, which is precisely what the axis-2
    registry exists to avoid. An unknown key is rejected at startup, naming the
    keys the active scorer does accept.

    Example — reproduce the KeyDiff paper's Eq. (8) anchor instead of the
    unnormalized mean its experiments use::

        --compression-scorer keydiff --compression-scorer-options anchor=normalized

    The scorer's ``OPTIONS`` own the defaults for any key not given here."""

    compression_retention_dump: str | None = None
    """Offline profiling only. When set to a directory path, the engine attaches
    a retention observer that writes each per-request keep decision into that
    directory (one ``.npz`` per decision). Used by the head-group clustering
    retention profiler (``tools/head_group_clustering/build_profile.py
    --backend vllm``) to derive a per-(layer, head) retention profile from the
    engine's own keep decision — the only approach that works for eager-only
    models whose query/key/value cannot be captured in HuggingFace transformers.
    Set ``page_group_size=1`` so each (layer, group) is a single head. ``None``
    in production: no observer, no extra work. See
    ``vllm.v1.attention.compression.profiling``."""

    # Multi-turn serving.
    multi_turn: bool = False
    """Enable multi-turn auto-advance. With this on, a request can carry
    ``multi_turn_token_ids`` and the scheduler advances turns automatically."""

    # Engine-derived; do not set manually.
    num_kv_heads: int | None = field(default=None, init=False)
    """Total KV head count; populated by ``derive_from_model``."""
    num_hidden_layers: int | None = field(default=None, init=False)
    """Total transformer layer count; populated by ``derive_from_model``."""
    num_head_groups_per_layer: int | None = field(default=None, init=False)
    """``num_kv_heads // page_group_size``."""
    num_head_groups: int | None = field(default=None, init=False)
    """``num_head_groups_per_layer * num_hidden_layers`` — the block
    table's group dimension."""

    def compute_hash(self) -> str:
        """
        WARNING: Whenever a new field is added to this config,
        ensure that it is included in the factors list if
        it affects the computation graph.

        Provide a hash that uniquely identifies all the configs
        that affect the structure of the computation
        graph from input ids/embeddings to the final hidden states,
        excluding anything before input ids/embeddings and after
        the final hidden states.
        """
        ignored_factors = {
            # Runtime/derived knobs that don't affect compiled graph shape
            "gpu_memory_utilization",
            "swap_space",
            "is_attention_free",
            "num_gpu_blocks_override",
            "enable_prefix_caching",
            "prefix_caching_hash_algo",
            # `cpu_offload_gb` does not use `torch.compile` yet.
            "cpu_offload_gb",
            "cpu_kvcache_space_bytes",
            "mamba_page_size_padded",
            # Post-init/derived counters
            "num_gpu_blocks",
            "num_cpu_blocks",
            # WIP feature toggle not impacting compiled graph shape
            "kv_sharing_fast_prefill",
            # Model-meta / runtime policy fields that don't change kernel
            # selection or compiled graph shape.
            "num_kv_heads",
            "num_hidden_layers",
            "num_head_groups",
            "num_head_groups_per_layer",
            # Runtime KV-eviction policy (scheduler / compressor, outside the
            # compiled forward) — no effect on graph shape. page_group_size
            # stays hashed (it changes graph / backend); the compression on/off
            # bit is hashed separately below via ``compression_enabled``.
            "compression_ratio",
            "compression_budget_tokens",
            "compression_evict_current_chunk",
            "compression_slot_score_source",
            "compression_floor_min",
            "compression_chunk_size",
            "compression_h2o_eviction_interval",
            "compression_window_size",
            "compression_n_sink_tokens",
            "compression_gate_path",
            "compression_budget_scope",
            "compression_scorer",
            "compression_scorer_options",
            "compression_retention_dump",
            # Cluster map relabels physical KV placement only; it does not
            # change the compiled graph shape or kernel selection.
            "head_group_cluster_map",
        }

        from vllm.config.utils import get_hash_factors, hash_factors

        factors = get_hash_factors(self, ignored_factors)
        # Hash the on/off gate (it changes the forward path), not the
        # continuous ratio, now that ``enable_compression`` is gone.
        factors["compression_enabled"] = self.compression_enabled
        # ``compression_scorer`` itself is excluded above, but its
        # hidden-states-vs-qk axis DOES change the traced graph: the
        # FastKVZip gate wraps every attention block's forward with a
        # ``vllm::tangram_gate_capture`` op node, which qk scorers (SnapKV,
        # ...) do not emit. Without this bit a compile cache written under
        # one scorer kind would be silently reused for the other, dropping
        # (or spuriously adding) the gate-capture nodes.
        factors["gate_capture_installed"] = (
            self.compression_enabled and self.compression_scorer == "fastkvzip"
        )
        return hash_factors(factors)

    def metrics_info(self):
        # convert cache_config to dict(key: str, value: str) for prometheus
        # metrics info
        return {key: str(value) for key, value in self.__dict__.items()}

    @field_validator("cache_dtype", mode="after")
    @classmethod
    def _validate_cache_dtype(cls, cache_dtype: CacheDType) -> CacheDType:
        if cache_dtype.startswith("fp8"):
            logger.info(
                "Using fp8 data type to store kv cache. It reduces the GPU "
                "memory footprint and boosts the performance. "
                "Meanwhile, it may cause accuracy drop without a proper "
                "scaling factor."
            )
        return cache_dtype

    def __post_init__(self) -> None:
        # CacheConfig can be constructed standalone, so head-count-dependent
        # checks run only once ``num_kv_heads`` / ``num_hidden_layers`` are
        # populated.
        validate_extended_fields(self)
        if self.num_kv_heads is not None and self.num_hidden_layers is not None:
            self._derive_head_groups()

    def derive_from_model(self, model_config: Any) -> None:
        """Populate KV head / layer counts from ``model_config`` and re-run
        validation."""
        self.num_kv_heads = model_config.get_total_num_kv_heads()
        self.num_hidden_layers = model_config.get_total_num_hidden_layers()
        self._derive_head_groups()
        validate_extended_fields(self)

    #: Alias fields into ``compression_scorer_options``, as
    #: ``{scorer: {option name: field name}}``. The scorer's ``OPTIONS`` hold the
    #: real defaults; a test pins the two in agreement so they cannot drift.
    @property
    def resolved_scorer_options(self) -> dict[str, str]:
        """``compression_scorer_options`` with every value normalized to the
        raw string the scorer's option declarations parse."""
        return {key: str(value)
                for key, value in self.compression_scorer_options.items()}

    @property
    def compression_enabled(self) -> bool:
        """Whether KV cache compression runs — either retention target being
        set turns it on: ``compression_ratio > 0`` (unset or ``0.0`` evicts
        nothing, the no-op baseline) or ``compression_budget_tokens`` not None.
        Single source of truth for the gate — consumers read this rather than
        re-deriving the test."""
        return CacheConfig.is_compression_enabled(
            self.compression_ratio, self.compression_budget_tokens)

    @staticmethod
    def is_compression_enabled(ratio: float | None,
                               budget_tokens: int | None) -> bool:
        """The gate, for callers holding the raw values rather than a config."""
        return bool(ratio) or budget_tokens is not None

    @property
    def compression_keep_ratio(self) -> float:
        """Fraction that SURVIVES eviction (``1 - compression_ratio``; ``1.0``
        when unset). The single point converting the public evicted-fraction
        knob into the kept fraction the eviction math is formulated in."""
        return 1.0 - (self.compression_ratio or 0.0)

    @property
    def compression_regime(self) -> str:
        """Which eviction regime the retention target selects (axis 3; see
        ``vllm.v1.attention.compression.eviction_regime``). The two targets are
        mutually exclusive, so the budget's presence decides."""
        return ("budget" if self.compression_budget_tokens is not None
                else "ratio")

    def _derive_head_groups(self) -> None:
        if self.page_group_size is None:
            return
        assert self.num_kv_heads is not None
        assert self.num_hidden_layers is not None
        self.num_head_groups_per_layer = self.num_kv_heads // self.page_group_size
        self.num_head_groups = (
            self.num_head_groups_per_layer * self.num_hidden_layers
        )


    def verify_model_support(self, architecture: str) -> None:
        """Reject ragged paging / compression on unvalidated models."""
        validate_model_support(self, architecture)

    def verify_with_parallel_config(
        self,
        parallel_config: ParallelConfig,
    ) -> None:
        swap_space_bytes = self.swap_space * GiB_bytes
        total_cpu_memory = get_cpu_memory()
        # FIXME(woosuk): Here, it is assumed that the GPUs in a tensor parallel
        # group are in the same node. However, the GPUs may span multiple nodes.
        num_gpus_per_node = parallel_config.tensor_parallel_size
        cpu_memory_usage = swap_space_bytes * num_gpus_per_node

        msg = (
            f"{cpu_memory_usage / GiB_bytes:.2f} GiB out of the "
            f"{total_cpu_memory / GiB_bytes:.2f} GiB total CPU memory "
            "is allocated for the swap space."
        )
        if cpu_memory_usage > 0.7 * total_cpu_memory:
            raise ValueError("Too large swap space. " + msg)
        elif cpu_memory_usage > 0.4 * total_cpu_memory:
            logger.warning("Possibly too large swap space. %s", msg)

        if self.compression_scorer == "h2o" and (
            parallel_config.tensor_parallel_size != 1
            or parallel_config.pipeline_parallel_size != 1
            or parallel_config.data_parallel_size != 1
        ):
            raise ValueError(
                "H2O currently supports single-GPU execution only "
                "(tensor, pipeline, and data parallel sizes must all be 1)."
            )

        # The threshold scopes decide budgets at the cluster granularity and
        # would need a cross-rank gather of sharded member scores under TP>1
        # (not implemented) — reject at startup rather than crash at runtime.
        if self.compression_enabled and parallel_config.tensor_parallel_size > 1:
            from vllm.v1.attention.compression.budget_scope import (
                TP1_ONLY_BUDGET_SCOPES,
            )

            if self.compression_budget_scope in TP1_ONLY_BUDGET_SCOPES:
                raise ValueError(
                    f"compression_budget_scope="
                    f"'{self.compression_budget_scope}' supports TP=1 only, "
                    f"got tensor_parallel_size="
                    f"{parallel_config.tensor_parallel_size}. Use "
                    f"compression_budget_scope='uniform' under tensor "
                    f"parallelism.")

    def resolve_head_group_cluster_map(
        self,
        model_config: Any,
        parallel_config: ParallelConfig,
    ) -> None:
        """Freeze ``head_group_cluster_map`` to a concrete path or ``None``
        (identity), once, so the compressor and the attention builder read the
        SAME map and placement can never disagree with scoring. Must run after
        ``verify_with_parallel_config`` (which rejects TP>1 with the threshold
        scopes). Resolves the three field forms (see its docstring) to the two
        the consumers understand: a path or ``None``.
        """
        raw = self.head_group_cluster_map
        if raw == "identity":  # explicit opt-out -> identity map
            self.head_group_cluster_map = None
            return
        if raw is not None:  # explicit path: load_cluster_map loads it strictly
            return
        # raw is None -> auto-resolve. Skip when the map is never exercised.
        if not self.compression_enabled or self.page_group_size is None:
            return

        from vllm.v1.attention.backends.cluster_map_resolver import (
            resolve_bundled_cluster_map,
        )
        from vllm.v1.attention.compression.budget_scope import (
            CLUSTER_MAP_SCOPE_BY_BUDGET_SCOPE,
        )

        self.head_group_cluster_map = resolve_bundled_cluster_map(
            scorer=self.compression_scorer,
            model_name=model_config.model,
            page_group_size=self.page_group_size,
            cluster_map_scope=CLUSTER_MAP_SCOPE_BY_BUDGET_SCOPE.get(
                self.compression_budget_scope),
            num_kv_heads=self.num_kv_heads,
            tp_world_size=parallel_config.tensor_parallel_size,
        )
