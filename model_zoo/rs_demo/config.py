from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Sequence

_repo_root = Path(__file__).resolve().parents[2]
_src_dir = str(_repo_root / "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

try:
    from python.pytorch.recstore.optim.config import OptimizationConfig
except ImportError:
    @dataclass
    class OptimizationConfig:  # pragma: no cover - fallback when optim/ pkg not present
        plugin: str = "none"
        lookahead: int = 0
        cleanup_proportion: float = 0.25
        cache_capacity: int = 0
        embedding_dim: int = 128
        plugin_config: Dict[str, Any] = field(default_factory=dict)


DEFAULT_NUM_EMBEDDINGS_PER_FEATURE = [
    40000000,
    39060,
    17295,
    7424,
    20265,
    3,
    7122,
    1543,
    63,
    40000000,
    3067956,
    405282,
    10,
    2209,
    11938,
    155,
    4,
    976,
    14,
    40000000,
    40000000,
    40000000,
    590152,
    12973,
    108,
    36,
]


def parse_num_embeddings_per_feature(value: str | Sequence[int] | None) -> list[int]:
    if value is None or value == "":
        return []
    if isinstance(value, str):
        parts = [part.strip() for part in value.split(",") if part.strip()]
        values = [int(part) for part in parts]
    else:
        values = [int(item) for item in value]
    if len(values) != len(DEFAULT_NUM_EMBEDDINGS_PER_FEATURE):
        raise ValueError(
            "num_embeddings_per_feature must contain exactly "
            f"{len(DEFAULT_NUM_EMBEDDINGS_PER_FEATURE)} values"
        )
    if any(item <= 0 for item in values):
        raise ValueError("num_embeddings_per_feature values must be positive")
    return values


def cap_default_num_embeddings_per_feature(cap: int) -> list[int]:
    cap = int(cap)
    if cap <= 0:
        raise ValueError("num_embeddings cap must be positive")
    return [min(int(vocab), cap) for vocab in DEFAULT_NUM_EMBEDDINGS_PER_FEATURE]


def resolve_num_embeddings_per_feature(
    num_embeddings: int,
    override: str | Sequence[int] | None = None,
) -> list[int]:
    parsed = parse_num_embeddings_per_feature(override)
    if parsed:
        return parsed
    return cap_default_num_embeddings_per_feature(int(num_embeddings))


def total_num_embeddings_per_feature(values: Sequence[int]) -> int:
    return sum(int(value) for value in values)


def ensure_shared_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    try:
        path.chmod(0o777)
    except OSError:
        pass


@dataclass
class RunConfig:
    num_embeddings: int = 200000
    num_embeddings_per_feature: str = ""
    embedding_dim: int = 128
    batch_size: int = 4096
    steps: int = 80
    warmup_steps: int = 5
    seed: int = 20260330
    table_name: str = "mock_perf_table"
    read_mode: str = "prefetch"
    prefetch_depth: int = 0
    prefetch_issue_depth: int = 20
    recstore_enable_fusion: bool = True
    start_server: bool = True
    server_host: str = "127.0.0.1"
    server_port0: int | None = None
    server_port1: int | None = None
    server_wait_seconds: float = 20.0
    allocator: str = "R2ShmMalloc"
    output_root: str = "/tmp/rs_demo"
    run_id: str = ""
    jsonl: str = ""
    csv: str = ""
    local_shm_server_csv: str = ""
    recstore_main_csv: str = ""
    recstore_main_agg_csv: str = ""
    recstore_runtime_dir: str = ""
    server_log: str = ""
    data_dir: str = "model_zoo/torchrec_dlrm/processed_day_0_data"
    train_ratio: float = 0.8
    fuse_k: int = 30
    dense_arch_layer_sizes: str = "512,256,128"
    over_arch_layer_sizes: str = "1024,1024,512,256,1"
    # Dense compute model: "dlrm" (default).
    model: str = "dlrm"
    backend: str = "recstore"
    nproc: int = 1
    nnodes: int = 1
    node_rank: int = 0
    nproc_per_node: int = 1
    single_node_ps_backend: str = "local_shm"
    single_node_owner_policy: str = "hash_mod_world_size"
    enable_gpu_cache: bool = False
    gpu_cache_capacity: int = 0
    enable_native_gpu_cache: bool = False
    native_gpu_cache_capacity: int = 0
    disable_gpu_cache_lookup_bypass: bool = False
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)
    master_addr: str = "127.0.0.1"
    master_port: int = 29500
    rdzv_backend: str = "c10d"
    rdzv_id: str = ""
    ps_type: str = "BRPC"
    recstore_index_type: str = "DRAM_EXTENDIBLE_HASH"
    ps_kv_backend: str = "recstore_dram"
    tiered_dram_capacity_multiplier: float = 2.0
    tiered_cache_policy: str = "clock"
    tiered_promote_min_misses: int = 0
    tiered_clock_cost_aware: bool = False
    torchrec_profiler: bool = False
    torchrec_dist_mode: str = "replicated"
    torchrec_memory_mode: str = "hbm"
    torchrec_timing_sync_mode: str = "stage"
    torchrec_align_recstore_init: bool = False
    validation_state: bool = False
    report_metrics: bool = False
    ps_pipeline_early_submit: bool = False
    ps_pipeline_dependency_split: bool = False
    dense_cuda_graph: bool = False
    torchrec_profiler_warmup: int = 0
    torchrec_profiler_active: int = 2
    torchrec_profiler_repeat: int = 1
    torchrec_trace_dir: str = ""
    recstore_profiler: bool = False
    recstore_profiler_warmup: int = 0
    recstore_profiler_active: int = 2
    recstore_profiler_repeat: int = 1
    recstore_trace_dir: str = ""
    recstore_event_log: str = ""
    torchrec_main_csv: str = ""
    torchrec_main_agg_csv: str = ""
    torchrec_trace_csv: str = ""
    torchrec_compare_recstore_csv: str = ""
    torchrec_compare_csv: str = ""
    hps_torch_model_name: str = "recstore_hps_torch"
    hps_torch_config_file: str = ""
    hps_torch_model_dir: str = ""
    hps_torch_main_csv: str = ""
    hps_torch_main_agg_csv: str = ""
    hps_torch_key_offset_mode: str = "cumulative"
    hps_torch_materialize_embeddings: bool = True
    hps_torch_force_materialize: bool = False
    hps_torch_gpucache: bool = True
    hps_torch_gpucacheper: float = 1.0
    save_checkpoint: bool = False
    checkpoint_path: str = ""
    checkpoint_all_ranks: bool = False
    sparse_checkpoint_dir: str = ""
    sparse_checkpoint_every_steps: int = 0
    sparse_checkpoint_keep: int = 2

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Modular benchmark demo based on DLRM-style data path."
    )
    parser.add_argument(
        "--run-config-json",
        type=str,
        default="",
        help=(
            "Path to a JSON dump of a RunConfig. When set, all other CLI args are "
            "ignored and the config is loaded verbatim. Used to hand a fully "
            "resolved config to distributed workers."
        ),
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="recstore",
        choices=["recstore", "torchrec", "hps_torch"],
    )
    parser.add_argument("--nproc", type=int, default=1)
    parser.add_argument("--nnodes", type=int, default=1)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--nproc-per-node", type=int, default=None)
    parser.add_argument(
        "--single-node-ps-backend",
        type=str,
        default="local_shm",
        choices=["local_shm", "hierkv"],
        help=(
            "Local PS backend used when --nnodes=1 and --ps-type resolves to "
            "LOCAL_SHM. Ignored for multi-node or explicit BRPC/GRPC/RDMA."
        ),
    )
    parser.add_argument(
        "--single-node-owner-policy",
        type=str,
        default="hash_mod_world_size",
        choices=["hash_mod_world_size"],
    )
    parser.add_argument(
        "--enable-gpu-cache",
        action="store_true",
        default=False,
        help="Enable RecStore GPU read/write training cache for local fast path.",
    )
    parser.add_argument(
        "--gpu-cache-capacity",
        type=int,
        default=0,
        help="Number of embedding rows to keep in the RecStore GPU cache.",
    )
    parser.add_argument(
        "--enable-native-gpu-cache",
        action="store_true",
        default=False,
        help=(
            "Enable the process-local RecStore GPU cache without BagPipe. "
            "Single rank only, and mutually exclusive with --enable-gpu-cache. "
            "Most useful with --read-mode direct; prefetch already materializes "
            "batches, and direct needs a local_shm slot_buffer_bytes large "
            "enough for the flat response (e.g. 128 MiB)."
        ),
    )
    parser.add_argument(
        "--native-gpu-cache-capacity",
        type=int,
        default=0,
        help=(
            "Resident embedding rows for --enable-native-gpu-cache. "
            "0 falls back to --gpu-cache-capacity, then 160000."
        ),
    )
    parser.add_argument(
        "--disable-gpu-cache-lookup-bypass",
        action="store_true",
        default=False,
        help=(
            "Keep querying the RecStore GPU cache for large low-hit lookups. "
            "Useful for planned/lookahead cache experiments."
        ),
    )
    parser.add_argument(
        "--optimization-plugin",
        type=str,
        default="none",
        help=(
            "Macro optimization strategy: none, bagpipe, lookahead, "
            "or any registered plugin. Replaces --enable-bagpipe-cache."
        ),
    )
    parser.add_argument(
        "--optimization-lookahead",
        type=int,
        default=0,
        help="Prefetch depth (shared by bagpipe / lookahead plugins).",
    )
    parser.add_argument(
        "--optimization-cleanup-proportion",
        type=float,
        default=0.25,
        help="BagPipe: fraction of lookahead batches at which to evict and write back.",
    )
    parser.add_argument(
        "--optimization-cache-capacity",
        type=int,
        default=0,
        help="BagPipe GPU cache capacity in sets of 64 embedding rows.",
    )
    parser.add_argument(
        "--optimization-prescan",
        action="store_true",
        default=False,
        help=(
            "BagPipe: precompute CPU access plans for a repeatable training "
            "sequence. GPU parameter storage remains bounded by cache capacity."
        ),
    )
    parser.add_argument(
        "--bagpipe-aggregation", choices=["ps", "collective"], default="ps",
        help="BagPipe sparse gradient aggregation: PS (phase 2) or trainer collective (phase 1).",
    )
    parser.add_argument("--master-addr", type=str, default="127.0.0.1")
    parser.add_argument("--master-port", type=int, default=29500)
    parser.add_argument("--rdzv-backend", type=str, default="c10d")
    parser.add_argument("--rdzv-id", type=str, default="")
    parser.add_argument("--output-root", type=str, default="/tmp/rs_demo")
    parser.add_argument("--run-id", type=str, default="")
    parser.add_argument(
        "--ps-type",
        type=str,
        default=None,
        choices=["BRPC", "GRPC", "LOCAL_SHM", "RDMA"],
        help=(
            "PS transport. Defaults to LOCAL_SHM for single-node RecStore runs "
            "without --recstore-runtime-dir, otherwise BRPC."
        ),
    )
    parser.add_argument(
        "--recstore-index-type",
        type=str,
        default="DRAM_EXTENDIBLE_HASH",
        choices=["DRAM_UNORDERED_MAP", "DRAM_EXTENDIBLE_HASH", "DRAM_PET_HASH"],
    )
    parser.add_argument(
        "--ps-kv-backend",
        type=str,
        default="recstore_dram",
        choices=["recstore_dram", "recstore_tiered", "hps_hash_map", "hps_rocksdb"],
        help=(
            "Server-side BaseKV backend used by the RecStore PyTorch runner. "
            "HPS options route the model through RecStore PS with an HPS KV engine."
        ),
    )
    parser.add_argument(
        "--tiered-dram-capacity-multiplier",
        type=float,
        default=2.0,
        help=(
            "DRAM allocator bytes for recstore_tiered as "
            "kv_capacity * value_size_bytes * multiplier."
        ),
    )
    parser.add_argument(
        "--tiered-cache-policy",
        type=str,
        default="clock",
        help=(
            "tiering.cache_policy for recstore_tiered: 'LRU' (read cache on), "
            "'none' (cache-off baseline), or 'clock' (hot-row exchange)."
        ),
    )
    parser.add_argument(
        "--tiered-promote-min-misses",
        type=int,
        default=0,
        help=(
            "tiering.promote_min_misses for recstore_tiered: SSD misses needed "
            "before a row is promoted. 0 keeps the library default."
        ),
    )
    parser.add_argument(
        "--tiered-clock-cost-aware",
        action="store_true",
        help=(
            "Break heat ties between CLOCK eviction candidates by SSD write "
            "cost, so clean residents are preferred over dirty ones."
        ),
    )
    parser.add_argument("--num-embeddings", type=int, default=200000)
    parser.add_argument(
        "--num-embeddings-per-feature",
        type=str,
        default="",
        help=(
            "Comma-separated cardinalities for the 26 sparse tables. "
            "When omitted, --num-embeddings is treated as a per-table cap "
            "over the default Criteo DLRM table sizes."
        ),
    )
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260330)
    parser.add_argument("--table-name", type=str, default="mock_perf_table")
    parser.add_argument(
        "--read-mode",
        type=str,
        default="prefetch",
        choices=["direct", "prefetch", "bagpipe", "ps_pipeline"],
        help=(
            "Embedding read strategy: direct=sync pull (large flat lookups need "
            "local_shm slot_buffer_bytes above the default 8 MiB, e.g. 128 MiB "
            "for a 4096-batch of 26 features); prefetch=async with "
            "prefetch_depth window (may observe stale updates; it already "
            "materializes batches, so the native GPU cache is neutral on it); "
            "bagpipe=async with update-aware stalls; ps_pipeline=cache-free "
            "reads after global SGD commits."
        ),
    )
    parser.add_argument(
        "--dense-cuda-graph", action="store_true",
        help="Capture FP32 dense forward/backward for PS pipeline or replicated TorchRec.",
    )
    parser.add_argument(
        "--ps-pipeline-early-submit", action="store_true",
        help="PS pipeline: submit sparse SGD from the gradient-ready hook.",
    )
    parser.add_argument(
        "--ps-pipeline-dependency-split", action="store_true",
        help="Two-rank PS pipeline: read next-batch clean rows before current SGD commits.",
    )
    parser.add_argument(
        "--prefetch-depth",
        type=int,
        default=0,
        help=(
            "For read_mode=prefetch|bagpipe: number of future batches to issue "
            "ahead. 0 means same-step async get only."
        ),
    )
    parser.add_argument(
        "--prefetch-issue-depth",
        type=int,
        default=20,
        help=(
            "Maximum future batches with live issued prefetch handles. "
            "The oracle may still observe --prefetch-depth batches, but this "
            "caps outstanding network/GPU-cache pressure for large windows. "
            "Use 0 to match --prefetch-depth."
        ),
    )
    parser.add_argument(
        "--disable-recstore-fusion",
        action="store_true",
        default=False,
        help="Disable RecStore fused table id path for ablation runs.",
    )
    parser.add_argument("--start-server", action="store_true", default=True)
    parser.add_argument("--no-start-server", action="store_true")
    parser.add_argument("--server-host", type=str, default="127.0.0.1")
    parser.add_argument("--server-port0", type=int, default=None)
    parser.add_argument("--server-port1", type=int, default=None)
    parser.add_argument("--server-wait-seconds", type=float, default=20.0)
    parser.add_argument("--allocator", type=str, default="R2ShmMalloc")
    parser.add_argument("--jsonl", type=str, default="")
    parser.add_argument("--csv", type=str, default="")
    parser.add_argument("--local-shm-server-csv", type=str, default="")
    parser.add_argument("--recstore-main-csv", type=str, default="")
    parser.add_argument("--recstore-main-agg-csv", type=str, default="")
    parser.add_argument("--recstore-runtime-dir", type=str, default="")
    parser.add_argument("--server-log", type=str, default="")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="model_zoo/torchrec_dlrm/processed_day_0_data",
    )
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--fuse-k", type=int, default=30)
    parser.add_argument(
        "--dense-arch-layer-sizes",
        type=str,
        default="512,256,128",
    )
    parser.add_argument(
        "--over-arch-layer-sizes",
        type=str,
        default="1024,1024,512,256,1",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="dlrm",
        choices=["dlrm"],
        help="Dense compute model.",
    )
    parser.add_argument("--torchrec-profiler", action="store_true", default=False)
    parser.add_argument(
        "--recstore-profiler",
        action="store_true",
        default=False,
        help="Record a torch profiler trace (CPU+CUDA) for the RecStore backend.",
    )
    parser.add_argument("--recstore-profiler-warmup", type=int, default=0)
    parser.add_argument("--recstore-profiler-active", type=int, default=2)
    parser.add_argument("--recstore-profiler-repeat", type=int, default=1)
    parser.add_argument(
        "--recstore-trace-dir",
        type=str,
        default="",
        help="Directory for rank<N>.pt.trace.json when --recstore-profiler is set.",
    )
    parser.add_argument(
        "--recstore-event-log",
        type=str,
        default="",
        help="Optional JSONL path for per-step host timeline events (epoch seconds).",
    )
    parser.add_argument(
        "--torchrec-dist-mode",
        type=str,
        default="replicated",
        choices=["replicated", "fair_remote"],
    )
    parser.add_argument(
        "--torchrec-memory-mode",
        type=str,
        default="hbm",
        choices=["hbm", "uvm_caching"],
        help="TorchRec embedding memory mode. hbm keeps the current GPU-resident baseline; uvm_caching uses TorchRec/FBGEMM fused UVM caching when available.",
    )
    parser.add_argument(
        "--torchrec-timing-sync-mode",
        type=str,
        default="stage",
        choices=["stage", "step", "none"],
        help="TorchRec CUDA synchronization policy for benchmark timing. stage synchronizes inside each measured stage; step synchronizes only at step boundaries; none avoids explicit timing synchronizes.",
    )
    parser.add_argument(
        "--torchrec-align-recstore-init",
        action="store_true",
        default=False,
        help=(
            "Validation mode: zero TorchRec embeddings and reset dense-module RNG "
            "to match RecStore's zero-initialized PS path."
        ),
    )
    parser.add_argument("--torchrec-profiler-warmup", type=int, default=0)
    parser.add_argument("--torchrec-profiler-active", type=int, default=2)
    parser.add_argument("--torchrec-profiler-repeat", type=int, default=1)
    parser.add_argument("--torchrec-trace-dir", type=str, default="")
    parser.add_argument("--torchrec-main-csv", type=str, default="")
    parser.add_argument(
        "--torchrec-main-agg-csv",
        type=str,
        default="",
    )
    parser.add_argument("--torchrec-trace-csv", type=str, default="")
    parser.add_argument(
        "--torchrec-compare-recstore-csv",
        type=str,
        default="",
        help="If provided, generate RecStore vs TorchRec comparison csv from this RecStore csv.",
    )
    parser.add_argument(
        "--torchrec-compare-csv",
        type=str,
        default="",
    )
    parser.add_argument("--hps-torch-model-name", type=str, default="recstore_hps_torch")
    parser.add_argument("--hps-torch-config-file", type=str, default="")
    parser.add_argument("--hps-torch-model-dir", type=str, default="")
    parser.add_argument("--hps-torch-main-csv", type=str, default="")
    parser.add_argument("--hps-torch-main-agg-csv", type=str, default="")
    parser.add_argument(
        "--hps-torch-key-offset-mode",
        type=str,
        default="cumulative",
        choices=["cumulative", "none"],
        help=(
            "How HPS table keys are written. cumulative gives each table a disjoint "
            "key range, matching HPS table-fusion requirements."
        ),
    )
    parser.add_argument(
        "--hps-torch-no-materialize-embeddings",
        action="store_true",
        default=False,
        help="Reuse existing HPS key/emb_vector files instead of generating them.",
    )
    parser.add_argument(
        "--hps-torch-force-materialize",
        action="store_true",
        default=False,
        help="Regenerate HPS key/emb_vector files even if metadata matches.",
    )
    parser.add_argument(
        "--hps-torch-disable-gpucache",
        action="store_true",
        default=False,
    )
    parser.add_argument("--hps-torch-gpucacheper", type=float, default=1.0)
    parser.add_argument(
        "--validation-state",
        action="store_true",
        help="Export exact local embedding and dense tensors for numerical validation after training.",
    )
    parser.add_argument(
        "--report-metrics",
        action="store_true",
        help="Also emit per-step e2e metrics (e2e_step table) through the configured sinks.",
    )
    parser.add_argument(
        "--save-checkpoint",
        action="store_true",
        default=False,
        help="Export model checkpoint after training completes.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default="",
        help="Checkpoint output path (.pt). Defaults to <output_root>/outputs/<run_id>/checkpoint.pt",
    )
    parser.add_argument(
        "--checkpoint-all-ranks",
        action="store_true",
        default=False,
        help="Save per-rank checkpoint files (rank0.pt, rank1.pt, ...) in distributed mode.",
    )
    parser.add_argument(
        "--sparse-checkpoint-every-steps",
        type=int,
        default=0,
        help="Rank 0 saves a committed PS (sparse) checkpoint every N steps; requires a multi-node GRPC/BRPC run, 0 disables it.",
    )
    parser.add_argument(
        "--sparse-checkpoint-dir",
        type=str,
        default="",
        help="PS checkpoint root. Defaults to <output_root>/outputs/<run_id>/sparse_checkpoints.",
    )
    parser.add_argument(
        "--sparse-checkpoint-keep",
        type=int,
        default=2,
        help="Committed PS checkpoint versions to keep (default 2).",
    )
    return parser


def _migrate_legacy_optim_fields(raw: dict) -> dict:
    """Convert old bagpipe_* / enable_bagpipe_cache fields to OptimizationConfig.

    This allows older worker JSON (serialized before the optim/ migration)
    to load under the new schema.
    """
    if "optimization" in raw:
        # New-style config; just ensure all fields are present.
        opt = raw["optimization"]
        if isinstance(opt, dict):
            opt.setdefault("plugin", "none")
            opt.setdefault("lookahead", 0)
            opt.setdefault("cleanup_proportion", 0.25)
            opt.setdefault("cache_capacity", 0)
            opt.setdefault("embedding_dim", raw.get("embedding_dim", 128))
            opt.setdefault("prescan", False)
            opt.setdefault("plugin_config", {})
        return raw

    # Legacy: build OptimizationConfig from old fields.
    enable_bagpipe = bool(raw.pop("enable_bagpipe_cache", False))
    bagpipe_lookahead = int(raw.pop("bagpipe_lookahead", 0))
    bagpipe_cleanup = float(raw.pop("bagpipe_cleanup_proportion", 0.25))
    raw["optimization"] = {
        "plugin": "bagpipe" if enable_bagpipe else "none",
        "lookahead": bagpipe_lookahead,
        "cleanup_proportion": bagpipe_cleanup,
        "cache_capacity": 0,
        "embedding_dim": raw.get("embedding_dim", 128),
        "plugin_config": {},
    }
    return raw


def parse_config(argv: list[str] | None = None) -> RunConfig:
    ns = build_parser().parse_args(argv)
    if getattr(ns, "run_config_json", ""):
        with open(ns.run_config_json, "r", encoding="utf-8") as f:
            raw = json.load(f)
        # Drop removed fields so older worker JSON still loads.
        raw.pop("enable_single_node_distributed_fast_path", None)
        raw.pop("read_before_update", None)
        raw.pop("model_args", None)
        raw = _migrate_legacy_optim_fields(raw)
        if isinstance(raw.get("optimization"), dict):
            raw["optimization"] = OptimizationConfig(**raw["optimization"])
        return RunConfig(**raw)
    cfg_kwargs = vars(ns).copy()
    cfg_kwargs.pop("run_config_json", None)
    cfg_kwargs.pop("no_start_server", None)
    cfg_kwargs.pop("read_before_update", None)
    cfg_kwargs.pop("no_read_before_update", None)
    disable_recstore_fusion = bool(cfg_kwargs.pop("disable_recstore_fusion", False))
    hps_no_materialize = bool(cfg_kwargs.pop("hps_torch_no_materialize_embeddings", False))
    hps_disable_gpucache = bool(cfg_kwargs.pop("hps_torch_disable_gpucache", False))

    # Build OptimizationConfig from flat CLI args.
    optimization = OptimizationConfig(
        plugin=str(cfg_kwargs.pop("optimization_plugin", "none")),
        lookahead=int(cfg_kwargs.pop("optimization_lookahead", 0)),
        cleanup_proportion=float(cfg_kwargs.pop("optimization_cleanup_proportion", 0.25)),
        cache_capacity=int(cfg_kwargs.pop("optimization_cache_capacity", 0)),
        embedding_dim=int(cfg_kwargs.get("embedding_dim", 128)),
        prescan=bool(cfg_kwargs.pop("optimization_prescan", False)),
        aggregation=str(cfg_kwargs.pop("bagpipe_aggregation", "ps")),
    )
    cfg_kwargs["optimization"] = optimization

    if cfg_kwargs["nproc_per_node"] is None:
        cfg_kwargs["nproc_per_node"] = cfg_kwargs.get("nproc", 1)
    if cfg_kwargs["ps_type"] is None:
        single_node_local_shm = (
            cfg_kwargs["backend"] == "recstore"
            and int(cfg_kwargs["nnodes"]) == 1
            and cfg_kwargs["single_node_ps_backend"] == "local_shm"
            and not cfg_kwargs.get("recstore_runtime_dir")
        )
        cfg_kwargs["ps_type"] = "LOCAL_SHM" if single_node_local_shm else "BRPC"
    cfg = RunConfig(**cfg_kwargs)
    if disable_recstore_fusion:
        cfg.recstore_enable_fusion = False
    if ns.no_start_server:
        cfg.start_server = False
    if hps_no_materialize:
        cfg.hps_torch_materialize_embeddings = False
    if hps_disable_gpucache:
        cfg.hps_torch_gpucache = False
    return cfg


def dump_run_config(cfg: RunConfig, path: Path) -> Path:
    """Serialize a fully-resolved RunConfig to JSON for a distributed worker."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    return path


def validate_dense_cuda_graph(cfg: RunConfig) -> None:
    if not cfg.dense_cuda_graph:
        return
    if cfg.ps_pipeline_early_submit:
        raise RuntimeError("--dense-cuda-graph cannot combine with --ps-pipeline-early-submit")
    if cfg.backend == "recstore" and cfg.read_mode.strip().lower() == "ps_pipeline":
        return
    if cfg.backend == "torchrec" and cfg.torchrec_dist_mode == "replicated":
        return
    raise RuntimeError("--dense-cuda-graph requires RecStore ps_pipeline or replicated TorchRec")


def validate_hps_torch_config(cfg: RunConfig) -> None:
    if cfg.backend != "hps_torch":
        return
    validate_dense_cuda_graph(cfg)
    resolve_num_embeddings_per_feature(cfg.num_embeddings, cfg.num_embeddings_per_feature)
    if cfg.nnodes != 1:
        raise RuntimeError("hps_torch backend currently supports single-node runs only.")
    if cfg.nproc_per_node <= 0:
        raise RuntimeError("--nproc-per-node must be greater than 0.")
    if cfg.node_rank != 0:
        raise RuntimeError("hps_torch single-node runs require --node-rank=0.")
    if cfg.hps_torch_gpucacheper < 0.0 or cfg.hps_torch_gpucacheper > 1.0:
        raise RuntimeError("--hps-torch-gpucacheper must be within [0, 1].")


def validate_torchrec_config(cfg: RunConfig) -> None:
    if cfg.backend != "torchrec":
        return
    validate_dense_cuda_graph(cfg)
    resolve_num_embeddings_per_feature(cfg.num_embeddings, cfg.num_embeddings_per_feature)

    if cfg.nnodes <= 0:
        raise RuntimeError("--nnodes must be greater than 0.")
    if cfg.nproc_per_node <= 0:
        raise RuntimeError("--nproc-per-node must be greater than 0.")
    if cfg.node_rank < 0 or cfg.node_rank >= cfg.nnodes:
        raise RuntimeError("--node-rank must be within [0, nnodes).")

    profiler_subargs_nondefault = any(
        [
            cfg.torchrec_profiler_warmup != 0,
            cfg.torchrec_profiler_active != 2,
            cfg.torchrec_profiler_repeat != 1,
        ]
    )

    if profiler_subargs_nondefault and not cfg.torchrec_profiler:
        raise RuntimeError(
            "TorchRec profiler sub-arguments require --torchrec-profiler."
        )
    if cfg.torchrec_dist_mode == "fair_remote":
        world_size = cfg.nnodes * cfg.nproc_per_node
        if world_size <= 1:
            raise RuntimeError("fair_remote requires world_size greater than 1.")


NATIVE_GPU_CACHE_DEFAULT_CAPACITY = 160_000


def resolve_native_gpu_cache_capacity(cfg: RunConfig, world_size: int) -> int:
    """Resolve the native GPU cache capacity and reject unsupported layouts.

    The native cache is process-local: one rank owns every resident row and
    invalidates it on write. A second rank would need a cross-rank invalidation
    protocol, and BagPipe already installs its own cache policy, so both are
    rejected instead of silently corrupting residency. Returns 0 when the
    native cache stays off.
    """
    if not cfg.enable_native_gpu_cache:
        return 0
    bagpipe = (
        cfg.enable_gpu_cache
        or cfg.read_mode.strip().lower() == "bagpipe"
        or cfg.optimization.plugin == "bagpipe"
    )
    if bagpipe:
        raise ValueError(
            "--enable-native-gpu-cache is mutually exclusive with the BagPipe "
            "GPU cache (--enable-gpu-cache, --read-mode bagpipe, or "
            "--optimization-plugin bagpipe)"
        )
    if int(world_size) != 1:
        raise ValueError(
            "--enable-native-gpu-cache is single-rank only: the native GPU "
            "cache has no cross-rank invalidation protocol, but "
            f"world_size={int(world_size)}"
        )
    capacity = int(
        cfg.native_gpu_cache_capacity
        or cfg.gpu_cache_capacity
        or NATIVE_GPU_CACHE_DEFAULT_CAPACITY
    )
    if capacity <= 0:
        raise ValueError("--native-gpu-cache-capacity must be positive")
    return capacity


def validate_recstore_config(cfg: RunConfig) -> None:
    if cfg.ps_pipeline_dependency_split and (
            cfg.backend != "recstore" or cfg.read_mode.strip().lower() != "ps_pipeline"
            or cfg.nnodes * cfg.nproc_per_node != 2 or cfg.steps < 1):
        raise RuntimeError("--ps-pipeline-dependency-split requires RecStore ps_pipeline, world=2, and positive steps")
    if cfg.backend != "recstore":
        return
    if cfg.sparse_checkpoint_every_steps < 0:
        raise RuntimeError("--sparse-checkpoint-every-steps must be non-negative.")
    if cfg.sparse_checkpoint_keep < 1:
        raise RuntimeError("--sparse-checkpoint-keep must be at least 1.")
    if cfg.sparse_checkpoint_every_steps > 0:
        if cfg.nnodes == 1:
            raise RuntimeError(
                "--sparse-checkpoint-every-steps requires a real PS: the "
                "single-node path runs local_shm or hierkv, neither of which "
                "has a checkpoint command"
            )
        if cfg.ps_type.upper() not in {"GRPC", "BRPC"}:
            raise RuntimeError(
                "--sparse-checkpoint-every-steps requires --ps-type GRPC or BRPC; "
                "the RDMA data plane has no checkpoint command"
            )
    validate_dense_cuda_graph(cfg)
    resolve_num_embeddings_per_feature(cfg.num_embeddings, cfg.num_embeddings_per_feature)

    recstore_profiler_subargs_nondefault = any(
        [
            cfg.recstore_profiler_warmup != 0,
            cfg.recstore_profiler_active != 2,
            cfg.recstore_profiler_repeat != 1,
        ]
    )
    if recstore_profiler_subargs_nondefault and not cfg.recstore_profiler:
        raise RuntimeError(
            "RecStore profiler sub-arguments require --recstore-profiler."
        )
    if cfg.recstore_profiler and not cfg.recstore_trace_dir:
        raise RuntimeError("--recstore-profiler requires --recstore-trace-dir.")

    if cfg.nnodes <= 0:
        raise RuntimeError("--nnodes must be greater than 0.")
    if cfg.nproc_per_node <= 0:
        raise RuntimeError("--nproc-per-node must be greater than 0.")
    if cfg.node_rank < 0 or cfg.node_rank >= cfg.nnodes:
        raise RuntimeError("--node-rank must be within [0, nnodes).")
    read_mode = str(cfg.read_mode).strip().lower()
    if read_mode not in {"direct", "prefetch", "bagpipe", "ps_pipeline"}:
        raise RuntimeError(
            "--read-mode must be one of: direct, prefetch, bagpipe, ps_pipeline"
        )
    cfg.read_mode = read_mode
    if cfg.ps_pipeline_early_submit and read_mode != "ps_pipeline":
        raise RuntimeError("--ps-pipeline-early-submit requires --read-mode ps_pipeline")
    if read_mode == "ps_pipeline":
        if cfg.optimization.plugin != "none" or cfg.enable_gpu_cache or cfg.optimization.prescan:
            raise RuntimeError("--read-mode ps_pipeline requires plugin=none, no GPU cache, and no prescan")
        if not cfg.recstore_enable_fusion:
            raise RuntimeError("--read-mode ps_pipeline requires embedding fusion")
    # When read_mode=bagpipe, auto-enable the bagpipe optimization plugin
    # so the runner picks up the BagPipeReadPath + BagPipeSparseSGD path.
    if read_mode == "bagpipe" and cfg.optimization.plugin == "none":
        cfg.optimization.plugin = "bagpipe"
        if cfg.optimization.lookahead <= 0:
            cfg.optimization.lookahead = cfg.prefetch_depth or 4
    # --enable-gpu-cache is a convenience alias for --optimization-plugin bagpipe.
    if cfg.enable_gpu_cache and cfg.optimization.plugin == "none":
        cfg.optimization.plugin = "bagpipe"
        if cfg.optimization.lookahead <= 0:
            cfg.optimization.lookahead = cfg.prefetch_depth or 4
    # Validate OptimizationConfig
    opt = cfg.optimization
    if opt.plugin == "bagpipe_planned":
        raise RuntimeError(
            "bagpipe_planned has been merged into bagpipe; use "
            "--read-mode bagpipe --optimization-prescan"
        )
    resolve_native_gpu_cache_capacity(cfg, cfg.nnodes * cfg.nproc_per_node)
    if opt.plugin != "none" and opt.lookahead <= 0:
        raise RuntimeError(
            f"--optimization-plugin {opt.plugin!r} requires --optimization-lookahead > 0"
        )
    if not (0.0 < opt.cleanup_proportion <= 1.0):
        raise RuntimeError(
            "--optimization-cleanup-proportion must be in (0.0, 1.0]"
        )
    if cfg.prefetch_depth < 0:
        raise RuntimeError("--prefetch-depth must be non-negative")
    if cfg.prefetch_issue_depth < 0:
        raise RuntimeError("--prefetch-issue-depth must be non-negative")
    if cfg.tiered_dram_capacity_multiplier < 0:
        raise RuntimeError("--tiered-dram-capacity-multiplier must be non-negative")
    policy = str(cfg.tiered_cache_policy).strip().lower()
    if policy not in {"lru", "none", "clock"}:
        raise RuntimeError("--tiered-cache-policy must be 'LRU', 'none', or 'clock'")
    cfg.tiered_cache_policy = {"lru": "LRU", "none": "none", "clock": "clock"}[policy]
    if cfg.tiered_promote_min_misses < 0:
        raise RuntimeError("--tiered-promote-min-misses must be non-negative")
    if cfg.tiered_clock_cost_aware and cfg.tiered_cache_policy != "clock":
        raise RuntimeError("--tiered-clock-cost-aware requires --tiered-cache-policy=clock")
    if cfg.nnodes == 1:
        if cfg.single_node_ps_backend not in {"local_shm", "hierkv"}:
            raise RuntimeError(
                "RecStore single-node path only supports --single-node-ps-backend=local_shm or hierkv."
            )
        if cfg.single_node_owner_policy != "hash_mod_world_size":
            raise RuntimeError(
                "RecStore single-node path only supports --single-node-owner-policy=hash_mod_world_size."
            )
    if cfg.nnodes > 1 and not cfg.recstore_runtime_dir:
        raise RuntimeError(
            "RecStore multi-node requires --recstore-runtime-dir pointing to a shared runtime directory."
        )


def ensure_run_id(cfg: RunConfig) -> None:
    if cfg.run_id:
        return
    cfg.run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")


def populate_default_paths(cfg: RunConfig) -> None:
    ensure_run_id(cfg)
    cfg.output_root = str(Path(cfg.output_root).resolve())
    outputs_base = Path(cfg.output_root) / "outputs" / cfg.run_id
    logs_base = Path(cfg.output_root) / "logs" / cfg.run_id

    if not cfg.jsonl:
        cfg.jsonl = str(outputs_base / "recstore_events.jsonl")
    if not cfg.csv:
        cfg.csv = str(outputs_base / "recstore_embupdate.csv")
    if not cfg.local_shm_server_csv:
        cfg.local_shm_server_csv = str(outputs_base / "recstore_local_shm_server.csv")
    if not cfg.recstore_main_csv:
        cfg.recstore_main_csv = str(outputs_base / "recstore_main.csv")
    if not cfg.recstore_main_agg_csv:
        cfg.recstore_main_agg_csv = str(outputs_base / "recstore_main_agg.csv")
    if not cfg.server_log:
        cfg.server_log = str(logs_base / "ps_server.log")
    if not cfg.torchrec_trace_dir:
        cfg.torchrec_trace_dir = str(outputs_base / "torchrec_traces")
    if not cfg.torchrec_main_csv:
        cfg.torchrec_main_csv = str(outputs_base / "torchrec_main.csv")
    if not cfg.torchrec_main_agg_csv:
        cfg.torchrec_main_agg_csv = str(outputs_base / "torchrec_main_agg.csv")
    if not cfg.torchrec_trace_csv:
        cfg.torchrec_trace_csv = str(outputs_base / "torchrec_trace.csv")
    if not cfg.torchrec_compare_csv:
        cfg.torchrec_compare_csv = str(outputs_base / "recstore_torchrec_compare.csv")
    if not cfg.hps_torch_model_dir:
        cfg.hps_torch_model_dir = str(outputs_base / "hps_torch_model")
    if not cfg.hps_torch_config_file:
        cfg.hps_torch_config_file = str(outputs_base / "hps_torch.json")
    if not cfg.hps_torch_main_csv:
        cfg.hps_torch_main_csv = str(outputs_base / "hps_torch_main.csv")
    if not cfg.hps_torch_main_agg_csv:
        cfg.hps_torch_main_agg_csv = str(outputs_base / "hps_torch_main_agg.csv")
    if not cfg.checkpoint_path:
        cfg.checkpoint_path = str(outputs_base / "checkpoint.pt")
    if not cfg.sparse_checkpoint_dir:
        cfg.sparse_checkpoint_dir = str(outputs_base / "sparse_checkpoints")

    cfg.recstore_main_csv = str(Path(cfg.recstore_main_csv).resolve())
    cfg.recstore_main_agg_csv = str(Path(cfg.recstore_main_agg_csv).resolve())


def ensure_parent_dirs(cfg: RunConfig) -> None:
    ensure_shared_dir(Path(cfg.jsonl).parent)
    ensure_shared_dir(Path(cfg.csv).parent)
    ensure_shared_dir(Path(cfg.local_shm_server_csv).parent)
    ensure_shared_dir(Path(cfg.recstore_main_csv).parent)
    ensure_shared_dir(Path(cfg.recstore_main_agg_csv).parent)
    ensure_shared_dir(Path(cfg.server_log).parent)
    ensure_shared_dir(Path(cfg.torchrec_trace_dir))
    ensure_shared_dir(Path(cfg.recstore_trace_dir))
    if cfg.recstore_event_log:
        ensure_shared_dir(Path(cfg.recstore_event_log).parent)
    ensure_shared_dir(Path(cfg.torchrec_main_csv).parent)
    ensure_shared_dir(Path(cfg.torchrec_main_agg_csv).parent)
    ensure_shared_dir(Path(cfg.torchrec_trace_csv).parent)
    ensure_shared_dir(Path(cfg.torchrec_compare_csv).parent)
    ensure_shared_dir(Path(cfg.hps_torch_config_file).parent)
    ensure_shared_dir(Path(cfg.hps_torch_model_dir))
    ensure_shared_dir(Path(cfg.hps_torch_main_csv).parent)
    ensure_shared_dir(Path(cfg.hps_torch_main_agg_csv).parent)
