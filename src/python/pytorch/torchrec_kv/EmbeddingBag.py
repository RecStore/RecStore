import torch
import logging
import os
import threading
import time
import weakref
import torch.nn.functional as F
from torch.autograd import Function
from typing import List, Dict, Any, Tuple
from time import perf_counter
from dataclasses import dataclass

from .fused_preload import preload_fused_rows

try:
    from torchrec.sparse.jagged_tensor import KeyedJaggedTensor, KeyedTensor
    from torchrec.modules.embedding_configs import EmbeddingBagConfig
except ImportError:
    class KeyedJaggedTensor:  # pragma: no cover - fallback typing surface
        pass

    class KeyedTensor:
        def __init__(self, *, keys: List[str], values: torch.Tensor, length_per_key: List[int]) -> None:
            self._keys = list(keys)
            self._values = values
            self._length_per_key = list(length_per_key)
            self._offsets: Dict[str, tuple[int, int]] = {}
            offset = 0
            for key, width in zip(self._keys, self._length_per_key):
                width_int = int(width)
                self._offsets[key] = (offset, offset + width_int)
                offset += width_int

        def keys(self) -> List[str]:
            return list(self._keys)

        def values(self) -> torch.Tensor:
            return self._values

        def length_per_key(self) -> List[int]:
            return list(self._length_per_key)

        def __getitem__(self, key: str) -> torch.Tensor:
            start, end = self._offsets[key]
            return self._values[:, start:end]

    @dataclass
    class EmbeddingBagConfig:
        name: str
        embedding_dim: int
        num_embeddings: int
        feature_names: List[str]
try:
    from ..recstore.KVClient import get_kv_client, RecStoreClient
    from ..recstore.single_node_exchange import (
        LookupEmbeddingResponsePayload,
        LookupIdsPayload,
        exchange_lookup_embedding_responses,
        exchange_lookup_ids,
        reassemble_lookup_embedding_responses,
    )
except ImportError:
    from recstore.KVClient import get_kv_client, RecStoreClient
    from recstore.single_node_exchange import (
        LookupEmbeddingResponsePayload,
        LookupIdsPayload,
        exchange_lookup_embedding_responses,
        exchange_lookup_ids,
        reassemble_lookup_embedding_responses,
    )

logger = logging.getLogger(__name__)

_LOCAL_FAST_PATH_BACKENDS = {"local_shm", "hierkv"}

class _RecStoreEBCFunction(Function):
    @staticmethod
    def forward(
        ctx,
        module: "RecStoreEmbeddingBagCollection",
        feature_keys: List[str],
        features_values: torch.Tensor,
        features_lengths: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(features_values, features_lengths)
        ctx.module = module
        ctx.feature_keys = feature_keys

        config = module.embedding_bag_configs()[0]
        
        all_embeddings = module.kv_client.pull(name=config.name, ids=features_values)

        all_embeddings.requires_grad = True

        local_indices = torch.arange(
            len(features_values), device=features_values.device, dtype=torch.long
        )

        offsets = torch.cat(
            [torch.tensor([0], device=features_lengths.device), torch.cumsum(features_lengths, 0)[:-1]]
        )

        pooled_output = F.embedding_bag(
            input=local_indices,
            weight=all_embeddings,
            offsets=offsets,
            mode="sum",
            sparse=False,
        )

        batch_size = features_lengths.numel() // len(module.feature_keys)
        embedding_dim = config.embedding_dim
        
        return pooled_output.view(batch_size, len(feature_keys), embedding_dim)

    @staticmethod
    def backward(
        ctx, grad_output_values: torch.Tensor
    ) -> Tuple[None, None, None, None]:
        features_values, features_lengths = ctx.saved_tensors
        module: "RecStoreEmbeddingBagCollection" = ctx.module
        feature_keys: List[str] = ctx.feature_keys

        batch_size = features_lengths.numel() // len(feature_keys)
        grad_output_reshaped = grad_output_values.view(batch_size, len(feature_keys), -1)

        lengths_cpu = features_lengths.cpu()
        values_cpu = features_values.cpu()
        
        offsets = torch.cat([torch.tensor([0]), torch.cumsum(lengths_cpu, 0)])

        for i, key in enumerate(feature_keys):
            config_name = module._config_names[key]
            
            for sample_idx in range(batch_size):
                feature_in_batch_idx = sample_idx * len(feature_keys) + i
                start, end = offsets[feature_in_batch_idx], offsets[feature_in_batch_idx + 1]
                
                num_items_in_bag = end - start
                if num_items_in_bag > 0:
                    ids_to_update = values_cpu[start:end]
                    grad_for_bag = grad_output_reshaped[sample_idx, i]
                    module._trace.append(
                        {
                            "name": config_name,
                            "ids": ids_to_update.detach(),
                            "grad": grad_for_bag.detach(),
                            "count": int(num_items_in_bag),
                        }
                    )
        return None, None, None, None


class RecStoreEmbeddingBagCollection(torch.nn.Module):
    def __init__(self, embedding_bag_configs: List[Dict[str, Any]], lr: float = 0.01,
                 enable_fusion: bool = True, fusion_k: int = 30,
                 ps_host: str = None, ps_port: int = None,
                 kv_client: RecStoreClient | None = None,
                 initialize_tables: bool = True,
                 fast_path_mode: str = "auto",
                 fused_backend_table: str | None = None,
                 backend_table_id: int | None = None):
        super().__init__()
        if fast_path_mode not in {"auto", "off"}:
            raise ValueError("fast_path_mode must be 'auto' or 'off'")
        self._embedding_bag_configs = [
            EmbeddingBagConfig(**c) for c in embedding_bag_configs
        ]
        self.kv_client: RecStoreClient = kv_client if kv_client is not None else get_kv_client()
        if ps_host is not None and ps_port is not None:
            self.kv_client.set_ps_config(ps_host, ps_port)

        self._lr = lr
        self._enable_fusion = enable_fusion
        self._fusion_k = fusion_k
        self._fused_backend_table = fused_backend_table
        if backend_table_id is not None and fused_backend_table is None:
            raise ValueError("backend_table_id requires fused_backend_table")
        if fused_backend_table is not None:
            configs = self._embedding_bag_configs
            if (not enable_fusion or not configs or type(fusion_k) is not int
                    or not 0 <= fusion_k < 56):
                raise ValueError("Fused backend requires nonempty fused tables and 0 <= fusion_k < 56")
            if (len({c.name for c in configs}) != len(configs)
                    or len({c.embedding_dim for c in configs}) != 1
                    or configs[0].embedding_dim <= 0
                    or any(c.num_embeddings <= 0 or c.num_embeddings > (1 << fusion_k) for c in configs)
                    or ((len(configs) - 1) << fusion_k) + configs[-1].num_embeddings > (1 << 56)):
                raise ValueError("Fused backend tables require unique names, equal dimensions and disjoint 56-bit ID ranges")
            if fused_backend_table != configs[0].name:
                raise ValueError("fused_backend_table must name the first embedding table")
            existing_names = self.kv_client.data_name_list()
            if set(existing_names).intersection(c.name for c in configs):
                raise ValueError("Fused backend requires unregistered table names")
            existing_ids = {self.kv_client.get_embedding_table_namespace(name)[0]
                            for name in existing_names}
            if backend_table_id is not None and backend_table_id in existing_ids:
                raise ValueError("Fused backend table ID is already used by another table")
        self.is_recstore_sparse_module = True
        
        self.feature_keys: List[str] = []
        self._config_names: Dict[str, str] = {}
        self._config_by_feature: Dict[str, EmbeddingBagConfig] = {}
        self._feature_table_indices: Dict[str, int] = {}
        self._embedding_dims: List[int] = [] 
        for table_idx, c in enumerate(self._embedding_bag_configs):
            for feature_name in c.feature_names:
                self.feature_keys.append(feature_name)
                self._config_names[feature_name] = c.name
                self._config_by_feature[feature_name] = c
                self._feature_table_indices[feature_name] = table_idx
                self._embedding_dims.append(c.embedding_dim)

        # Use the first table's config as the "master" to obtain embedding_dim
        # for fused reads/writes (backend only needs dim; name is not used).
        self._master_config = self._embedding_bag_configs[0] if len(self._embedding_bag_configs) > 0 else None

        self._trace = []
        self._prefetch_handles: Dict[str, int] = {}
        # Fused prefetch handle (single handle for all fused IDs)
        self._fused_prefetch_handle: int | None = None
        self._fused_prefetch_num_ids: int = 0
        self._fused_prefetch_issue_ts: float | None = None
        self._fused_prefetch_slots: List[Dict[str, Any]] = []
        # Prefetch performance stats
        self._prefetch_issue_ts: Dict[int, float] = {}  # handle -> issue time
        self._prefetch_sizes: Dict[int, int] = {}       # handle -> number of ids
        self._prefetch_wait_latencies: List[float] = []
        self._prefetch_issue_latencies: List[float] = []  # currently producer-side if provided
        self._prefetch_total_ids: int = 0

        # Cache for fused prefetch metadata (unique IDs and inverse) for one batch
        self._fused_ids_cpu: torch.Tensor | None = None
        self._fused_inverse: torch.Tensor | None = None
        self._fused_prefetch_full_batch: bool = False
        # CPU-side identity token of the KJT that produced the current slot.
        self._fused_batch_token: Dict[str, Any] | None = None
        # Side map from prepared (unique_ids, inverse) pairs to their KJT batch
        # identity token. Keyed by object identity; the entry holds the tensors
        # alive so their ids cannot be reused while the entry exists. Producers
        # (prepare_fused_prefetch) and consumers (set_fused_prefetch_handle) may
        # run on different threads, so every access holds the lock.
        self._prepared_batch_tokens: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._prepared_batch_tokens_lock = threading.Lock()

        self.fast_path_mode = fast_path_mode
        self.reset_perf_stats()

        for idx, config in enumerate(self._embedding_bag_configs):
            base_offset = (idx << self._fusion_k) if self._enable_fusion else 0
            if self._fused_backend_table is not None:
                if idx == 0:
                    # Every rank opens the same backend table; only the
                    # initializer writes its first feature's values.
                    self.kv_client.init_data(
                        name=config.name,
                        shape=(config.num_embeddings, config.embedding_dim),
                        dtype=torch.float32,
                        initialize_values=initialize_tables,
                        backend_table_id=backend_table_id,
                    )
                elif initialize_tables:
                    self._initialize_fused_backend_rows(config, base_offset)
                continue
            if initialize_tables:
                if self._enable_fusion and idx > 0:
                    self._preload_fused_rows(config, base_offset)
                    continue
                self.kv_client.init_data(
                    name=config.name,
                    shape=(config.num_embeddings, config.embedding_dim),
                    dtype=torch.float32,
                    base_offset=base_offset,
                )
                continue

            register_tensor_meta = getattr(self.kv_client, "register_tensor_meta", None)
            if register_tensor_meta is None:
                raise RuntimeError(
                    "initialize_tables=False requires kv_client.register_tensor_meta support"
                )
            register_tensor_meta(
                name=config.name,
                shape=(config.num_embeddings, config.embedding_dim),
                dtype=torch.float32,
                base_offset=base_offset,
            )
            # RDMA backend: the client<->server transport is established through a
            # collective QP-metadata rendezvous that the server runs per lane and
            # per client. Non-initializer ranks (which otherwise only record local
            # tensor metadata) must also open their connection here, otherwise the
            # server's rendezvous blocks forever waiting for the missing client and
            # the job deadlocks against the trainer's NCCL collectives. Calling
            # init_embedding_table only opens the connection and (idempotently)
            # registers the table; it writes no embedding data, so the
            # rank-0-only data initialization above is preserved.
            if self._remote_backend_requires_eager_connect():
                init_embedding_table = getattr(
                    self.kv_client, "init_embedding_table", None
                )
                if callable(init_embedding_table):
                    init_embedding_table(
                        config.name,
                        int(config.num_embeddings),
                        int(config.embedding_dim),
                    )

    def fused_backend_identity(self) -> Dict[str, Any]:
        if self._fused_backend_table is None:
            raise RuntimeError("Fused backend table is not enabled")
        table_id, tag = self.kv_client.get_embedding_table_namespace(self._master_config.name)
        return {
            "layout": "fused_backend_table_v1", "table_id": table_id,
            "parameter_tag": tag, "fusion_k": self._fusion_k,
            "tables": [{"name": c.name, "shape": [c.num_embeddings, c.embedding_dim],
                        "base_offset": idx << self._fusion_k}
                       for idx, c in enumerate(self._embedding_bag_configs)],
        }

    def _initialize_fused_backend_rows(self, config, base_offset: int) -> None:
        rows = int(config.num_embeddings)
        ids = torch.arange(rows, dtype=torch.int64) + base_offset
        values = torch.zeros((rows, int(config.embedding_dim)), dtype=torch.float32)
        self.kv_client.push(self._master_config.name, ids, values)

    def _preload_fused_rows(self, config, base_offset: int) -> None:
        """Create one feature's rows inside the fused key space."""
        rows = int(config.num_embeddings)
        if rows > (1 << int(self._fusion_k)):
            raise ValueError(
                f"table '{config.name}' has {rows} rows, which overflows the "
                f"fusion offset (fusion_k={self._fusion_k})"
            )
        preload_fused_rows(
            self.kv_client,
            master_name=self._master_config.name,
            name=config.name,
            num_embeddings=rows,
            embedding_dim=int(config.embedding_dim),
            base_offset=base_offset,
        )

    def _remote_backend_requires_eager_connect(self) -> bool:
        """Whether non-initializer ranks must eagerly open the PS connection.

        Only the RDMA backend needs this: its transport setup is a collective
        rendezvous across all clients, so every rank must connect during table
        setup. The single-node fast path and request-lazy backends (BRPC/GRPC)
        do not, and are left untouched.
        """
        current_ps_backend = getattr(self.kv_client, "current_ps_backend", None)
        if not callable(current_ps_backend):
            return False
        try:
            backend = str(current_ps_backend()).lower()
        except Exception:
            return False
        return "rdma" in backend

    def embedding_bag_configs(self):
        return self._embedding_bag_configs

    def reset_trace(self):
        self._trace = []

    def reset_perf_stats(self) -> None:
        # ponytail: keep only E2E-useful lookup timings.
        self._perf_stats: Dict[str, float] = {
            "lookup_ids_build_ms": 0.0,
            "lookup_wait_ms": 0.0,
            "lookup_total_ms": 0.0,
        }

    def _perf_add(self, key: str, delta_ms: float) -> None:
        self._perf_stats[key] = self._perf_stats.get(key, 0.0) + float(delta_ms)

    def consume_perf_stats(self, reset: bool = True) -> Dict[str, float]:
        stats = dict(self._perf_stats)
        if reset:
            self.reset_perf_stats()
        return stats

    def _append_trace(self, name: str, ids: torch.Tensor, grad: torch.Tensor) -> None:
        grad_view = grad.detach().to(torch.float32)
        ids_view = ids.detach().to(device=grad_view.device, dtype=torch.int64)
        if ids_view.numel() == 0:
            return
        self._trace.append(
            {
                "name": name,
                "ids": ids_view,
                "grads": grad_view,
            }
        )

    def record_pooled_grad(
        self,
        features: KeyedJaggedTensor,
        grad: torch.Tensor,
        prepared_ids: Tuple[torch.Tensor, torch.Tensor, int] | None = None,
    ) -> None:
        """Record row gradients without replaying embedding-bag autograd."""
        keys = list(features.keys())
        if grad.dim() != 3 or grad.size(1) != len(keys):
            raise ValueError("pooled gradient shape does not match sparse features")

        if prepared_ids is not None:
            if not self._enable_fusion:
                raise ValueError("prepared fused IDs require fusion")
            unique_ids, inverse, raw_count = prepared_ids
            if inverse is None:
                # A producer may omit the optional inverse metadata; preserve
                # correctness by using the ordinary length-aware path below.
                prepared_ids = None
            else:
                flat_grads = grad.reshape(-1, grad.size(2))
                if (
                    int(raw_count) != flat_grads.size(0)
                    or inverse.numel() != flat_grads.size(0)
                ):
                    raise ValueError("prepared fused IDs require one ID per bag")
                batch_inverse = inverse.view(len(keys), grad.size(0)).t().reshape(-1)
                summed_grads = torch.zeros(
                    (unique_ids.numel(), flat_grads.size(1)),
                    device=flat_grads.device,
                    dtype=flat_grads.dtype,
                )
                summed_grads.index_add_(
                    0,
                    batch_inverse.to(device=flat_grads.device, dtype=torch.long),
                    flat_grads,
                )
                self._append_trace(self._master_config.name, unique_ids, summed_grads)
                return

        lengths = features.lengths().to(device=grad.device, dtype=torch.long)
        if lengths.numel() != grad.size(0) * len(keys):
            raise ValueError("sparse lengths do not match pooled gradient batch size")
        row_grads = grad.permute(1, 0, 2).reshape(-1, grad.size(2)).repeat_interleave(
            lengths, dim=0
        )
        ids = features.values().to(device=grad.device, dtype=torch.int64)
        if ids.numel() != row_grads.size(0):
            raise ValueError("sparse values and expanded pooled gradients differ")

        rows_per_feature = lengths.view(len(keys), grad.size(0)).sum(dim=1)
        if self._enable_fusion:
            prefixes = torch.tensor(
                [self._feature_table_indices[key] << self._fusion_k for key in keys],
                device=ids.device,
                dtype=torch.int64,
            ).repeat_interleave(rows_per_feature)
            self._append_trace(self._master_config.name, ids + prefixes, row_grads)
            return

        row_counts = rows_per_feature.cpu().tolist()
        for key, feature_ids, feature_grads in zip(
            keys, ids.split(row_counts), row_grads.split(row_counts)
        ):
            self._append_trace(self._config_names[key], feature_ids, feature_grads)

    def _config_for_feature(self, key: str) -> EmbeddingBagConfig:
        return self._config_by_feature[key]

    def _dedupe_fused_ids_cpu(
        self, fused_ids_cpu: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if fused_ids_cpu.numel() > 0:
            return torch.unique(fused_ids_cpu, return_inverse=True)
        return fused_ids_cpu, fused_ids_cpu

    def _dedupe_fused_ids_for_prefetch(
        self, fused_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Deduplicate on the source device and return backend IDs on CPU."""
        if fused_ids.numel() == 0:
            return fused_ids.detach().to(device="cpu"), fused_ids
        unique_ids, inverse = torch.unique(fused_ids, return_inverse=True)
        return unique_ids.detach().to(device="cpu").contiguous(), inverse

    @staticmethod
    def _kjt_batch_signature(features: Any) -> Tuple[str, int, int, int]:
        """Cheap CPU-only fingerprint of a KJT's underlying values tensor.

        No device readback happens: ``data_ptr``, ``_version`` and ``numel`` are
        host-side metadata. Standard in-place mutations (``copy_``, indexing
        writes, optimizer kernels) bump ``_version``; a different tensor changes
        ``data_ptr``/``numel``/device. A custom extension that rewrites the
        buffer behind ``data_ptr`` without bumping ``_version`` is outside this
        fast-path check, so the prepared slot would still be treated as owned by
        that (mutated) KJT.
        """
        values = features.values()
        return (
            str(values.device),
            int(values.data_ptr()),
            int(values._version),
            int(values.numel()),
        )

    def _make_kjt_batch_token(self, features: Any) -> Dict[str, Any] | None:
        """Build a batch identity token for a KeyedJaggedTensor, if possible."""
        if features is None or not hasattr(features, "values"):
            return None
        try:
            features_ref = weakref.ref(features)
        except TypeError:
            return None
        try:
            signature = self._kjt_batch_signature(features)
        except Exception:  # noqa: BLE001 - token is an optimization only
            return None
        return {"features_ref": features_ref, "signature": signature}

    def _register_prepared_batch_token(
        self,
        unique_ids: torch.Tensor,
        inverse: torch.Tensor,
        token: Dict[str, Any] | None,
    ) -> None:
        if token is None:
            return
        key = (id(unique_ids), id(inverse))
        with self._prepared_batch_tokens_lock:
            self._prepared_batch_tokens.pop(key, None)
            # Holding the tensors keeps their ids stable while the entry lives.
            self._prepared_batch_tokens[key] = {
                "unique_ids": unique_ids,
                "inverse": inverse,
                "token": token,
            }
            while len(self._prepared_batch_tokens) > 8:
                oldest_key = next(iter(self._prepared_batch_tokens))
                self._prepared_batch_tokens.pop(oldest_key, None)

    def _pop_prepared_batch_token(
        self,
        unique_ids: torch.Tensor,
        inverse: torch.Tensor,
    ) -> Dict[str, Any] | None:
        with self._prepared_batch_tokens_lock:
            entry = self._prepared_batch_tokens.pop(
                (id(unique_ids), id(inverse)), None
            )
        return None if entry is None else entry.get("token")

    def _clear_prepared_batch_tokens(self) -> None:
        """Drop unconsumed prepared tokens so stale CUDA metadata cannot linger."""
        with self._prepared_batch_tokens_lock:
            self._prepared_batch_tokens.clear()

    def _fused_prefetch_slot_matches(
        self,
        fused_values_all: torch.Tensor,
        cpu_ids: torch.Tensor | None,
        features: Any,
    ) -> bool:
        """Check that the pending fused slot belongs to the current batch.

        Order of checks, cheapest first:
        1. Inverse length must equal the raw fused ID count.
        2. Empty batches always match.
        3. The batch identity token recorded at prepare time (same KJT object
           plus unchanged ``values()._version``) guarantees a match with zero
           CUDA synchronization.
        4. Otherwise validate the recorded unique IDs and inverse against the
           current IDs on CPU when both live on CPU (still zero CUDA syncs).
        5. Otherwise do one scalar readback on the compute device. Stale
           same-shape slots therefore raise by default; set
           ``RECSTORE_VALIDATE_PREFETCH_SLOTS=0`` to opt out explicitly.

        Step 3 is a deliberate trade-off: ``features_ref() is features`` plus
        ``values()._version`` catches the standard in-place mutations
        (``copy_`` and friends), while a custom extension that rewrites the
        values buffer through ``data_ptr`` without bumping ``_version`` is
        outside this zero-sync check and still matches.
        """
        inv = self._fused_inverse
        if inv is None:
            return True
        if inv.numel() != fused_values_all.numel():
            return False
        if fused_values_all.numel() == 0:
            return True

        token = self._fused_batch_token
        if features is not None and token is not None:
            features_ref = token.get("features_ref")
            if (
                features_ref is not None
                and features_ref() is features
                and token.get("signature") == self._kjt_batch_signature(features)
            ):
                return True

        ids_cached = self._fused_ids_cpu
        if ids_cached is None:
            return False

        if (
            cpu_ids is not None
            and ids_cached.device.type == "cpu"
            and inv.device.type == "cpu"
        ):
            cached_ids = ids_cached.detach().to(dtype=torch.int64, device="cpu").flatten()
            cached_inverse = inv.detach().to(dtype=torch.long, device="cpu").flatten()
            current_ids = cpu_ids.detach().to(dtype=torch.int64, device="cpu").flatten()
            if cached_inverse.numel() != current_ids.numel():
                return False
            if cached_ids.numel() == 0:
                return True
            if int(cached_inverse.min()) < 0 or int(cached_inverse.max()) >= cached_ids.numel():
                return False
            return torch.equal(cached_ids.index_select(0, cached_inverse), current_ids)

        if not self._prefetch_slot_validation_enabled(fused_values_all.device):
            return True

        compare_device = fused_values_all.device
        cached_ids = ids_cached.detach().to(dtype=torch.int64, device=compare_device).flatten()
        cached_inverse = inv.detach().to(dtype=torch.long, device=compare_device).flatten()
        current_ids = fused_values_all.detach().to(dtype=torch.int64, device=compare_device).flatten()
        if cached_inverse.numel() != current_ids.numel():
            return False
        if cached_ids.numel() == 0:
            return True
        # Fold the bounds check and the element-wise comparison into one
        # scalar so the whole validation costs a single host readback.
        clamped_inverse = cached_inverse.clamp(min=0, max=cached_ids.numel() - 1)
        expanded = cached_ids.index_select(0, clamped_inverse)
        in_range = (cached_inverse >= 0).all() & (
            cached_inverse < cached_ids.numel()
        ).all()
        values_equal = (expanded == current_ids).all()
        return bool((in_range & values_equal).item())

    def _gpu_cache_prefill_api(self):
        prefill = getattr(self.kv_client, "prefill_gpu_cache", None)
        is_gpu_cache_enabled = getattr(self.kv_client, "is_gpu_cache_enabled", None)
        if callable(is_gpu_cache_enabled) and not bool(is_gpu_cache_enabled()):
            return None
        if not callable(prefill):
            return None
        return prefill

    def _consume_feature_prefetch_handle(
        self, key: str, values: torch.Tensor, *, record_lookup_wait: bool = False
    ) -> torch.Tensor:
        handle = self._prefetch_handles.pop(key)
        config = self._config_for_feature(key)
        t_wait_start = perf_counter()
        emb = self.kv_client.wait_and_get(
            handle, config.embedding_dim, device=values.device
        )
        t_wait_end = perf_counter()
        if handle in self._prefetch_issue_ts:
            wait_latency = t_wait_end - t_wait_start
            issue_latency = t_wait_start - self._prefetch_issue_ts.get(
                handle, t_wait_start
            )
            self._prefetch_wait_latencies.append(wait_latency)
            self._prefetch_issue_latencies.append(issue_latency)
        if record_lookup_wait:
            self._perf_add("lookup_wait_ms", (t_wait_end - t_wait_start) * 1e3)
        return emb

    def _clear_per_feature_prefetch_state(self) -> None:
        self._prefetch_handles.clear()

    def _clear_fused_prefetch_state(self) -> None:
        self._fused_prefetch_slots.clear()
        self._sync_fused_prefetch_slot_state()
        # A dropped fused slot can no longer consume its prepared token, so the
        # map must not keep unconsumed CUDA metadata alive across resets.
        self._clear_prepared_batch_tokens()

    def _clear_prefetch_state(self) -> None:
        self._clear_per_feature_prefetch_state()
        self._clear_fused_prefetch_state()

    def _pop_current_fused_prefetch_slot(self) -> None:
        if self._fused_prefetch_slots:
            self._fused_prefetch_slots.pop(0)
        self._sync_fused_prefetch_slot_state()

    def set_prefetch_handles(self, handles: Dict[str, Any]):
        """Set prefetch handles plus optional stats metadata.

        Accepts: { feature_key: handle } OR { feature_key: (handle, num_ids, issue_ts) }
        """
        if not handles:
            self._clear_prefetch_state()
            return
        self._clear_fused_prefetch_state()
        parsed: Dict[str, int] = {}
        now = time.time()
        for k, v in handles.items():
            if isinstance(v, tuple):
                if len(v) == 3:
                    h, num_ids, t_issue = v
                elif len(v) == 2:
                    h, num_ids = v; t_issue = now
                else:
                    h = v[0]; num_ids = 0; t_issue = now
                parsed[k] = int(h)
                self._prefetch_issue_ts[int(h)] = float(t_issue)
                self._prefetch_sizes[int(h)] = int(num_ids)
                self._prefetch_total_ids += int(num_ids)
            else:
                parsed[k] = int(v)
                # Unknown size, leave stats partial
        self._prefetch_handles = parsed

    def set_fused_prefetch_handle(
        self,
        handle: int,
        num_ids: int | None = None,
        issue_ts: float | None = None,
        *,
        record_stats: bool = True,
        fused_ids_cpu: torch.Tensor | None = None,
        fused_inverse: torch.Tensor | None = None,
        invalid_fused_ids_cpu: torch.Tensor | None = None,
        full_batch: bool = False,
        batch_token: Dict[str, Any] | None = None,
    ):
        """Set a single fused prefetch handle for the upcoming forward.

        Optionally record stats: number of ids and issue timestamp for latency accounting.
        The fused ID metadata lets a full-batch consumer expand unique lookup rows
        without recomputing ``torch.unique``.

        ``batch_token`` is the CPU-side identity token of the source KJT, usually
        attached automatically by ``prepare_fused_prefetch``. It lets the
        consumer prove slot ownership without a device readback.

        Performance: the standard ``prepare_fused_prefetch`` ->
        ``issue_prepared_fused_prefetch`` path records that token, so the
        consumer stays zero-sync. A caller that uses this method directly,
        without a prepared token and without ``fused_ids_cpu``, makes the
        default ``RECSTORE_VALIDATE_PREFETCH_SLOTS=1`` check fall back to one
        scalar CUDA readback per step. Pass ``fused_ids_cpu``, supply
        ``batch_token``, or set ``RECSTORE_VALIDATE_PREFETCH_SLOTS=0`` to opt
        out of that readback.
        """
        self._clear_per_feature_prefetch_state()
        if batch_token is None and isinstance(fused_ids_cpu, torch.Tensor) and isinstance(
            fused_inverse, torch.Tensor
        ):
            batch_token = self._pop_prepared_batch_token(fused_ids_cpu, fused_inverse)
        slot = {
            "handle": int(handle),
            "num_ids": int(num_ids) if num_ids is not None else 0,
            "issue_ts": float(issue_ts) if issue_ts is not None else time.time(),
            "fused_ids_cpu": fused_ids_cpu if fused_ids_cpu is not None else None,
            "fused_inverse": fused_inverse if fused_inverse is not None else None,
            "full_batch": bool(full_batch),
            "batch_token": batch_token,
            "invalid_fused_ids_cpu": (
                invalid_fused_ids_cpu.detach().to(dtype=torch.int64, device="cpu").flatten()
                if isinstance(invalid_fused_ids_cpu, torch.Tensor)
                else None
            ),
        }
        self._fused_prefetch_slots.append(slot)
        self._sync_fused_prefetch_slot_state()
        if record_stats:
            # Track in shared stats maps for unified reporting
            self._prefetch_issue_ts[slot["handle"]] = slot["issue_ts"]
            if slot["num_ids"]:
                self._prefetch_sizes[slot["handle"]] = slot["num_ids"]
                self._prefetch_total_ids += slot["num_ids"]

    def _sync_fused_prefetch_slot_state(self) -> None:
        if self._fused_prefetch_slots:
            slot = self._fused_prefetch_slots[0]
            self._fused_prefetch_handle = slot["handle"]
            self._fused_prefetch_num_ids = slot["num_ids"]
            self._fused_prefetch_issue_ts = slot["issue_ts"]
            self._fused_ids_cpu = slot["fused_ids_cpu"]
            self._fused_inverse = slot["fused_inverse"]
            self._fused_prefetch_full_batch = bool(slot.get("full_batch", False))
            self._fused_invalid_ids_cpu = slot.get("invalid_fused_ids_cpu")
            self._fused_batch_token = slot.get("batch_token")
        else:
            self._fused_prefetch_handle = None
            self._fused_prefetch_num_ids = 0
            self._fused_prefetch_issue_ts = None
            self._fused_ids_cpu = None
            self._fused_inverse = None
            self._fused_prefetch_full_batch = False
            self._fused_invalid_ids_cpu = None
            self._fused_batch_token = None

    def _issue_fused_prefetch_from_ids(
        self,
        unique_ids: torch.Tensor,
        inverse: torch.Tensor,
        num_ids: int,
        *,
        record_handle: bool,
        full_batch: bool,
        batch_token: Dict[str, Any] | None = None,
    ) -> int | Tuple[int, int, float, torch.Tensor, torch.Tensor]:
        if unique_ids.numel() == 0:
            issue_ts = perf_counter()
            if record_handle:
                self.set_prefetch_handles({})
                return 0
            return 0, 0, issue_ts, unique_ids, inverse
        t_issue_start = perf_counter()
        set_prefetch_table_name = getattr(self.kv_client, "set_prefetch_table_name", None)
        if callable(set_prefetch_table_name):
            set_prefetch_table_name(self._master_config.name)
        handle = self.kv_client.prefetch(unique_ids)
        issue_ts = perf_counter()
        if record_handle:
            if batch_token is None:
                batch_token = self._pop_prepared_batch_token(unique_ids, inverse)
            self.set_fused_prefetch_handle(
                handle,
                num_ids=num_ids,
                issue_ts=issue_ts,
                fused_ids_cpu=unique_ids,
                fused_inverse=inverse,
                full_batch=full_batch,
                batch_token=batch_token,
            )
            return handle
        return handle, num_ids, issue_ts, unique_ids, inverse

    def prepare_fused_prefetch(
        self,
        features: KeyedJaggedTensor,
        *,
        batch_token: Dict[str, Any] | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """Build reusable unique-ID metadata for a full-batch fused prefetch.

        A CPU-side batch identity token is registered for the returned
        ``(unique_ids, inverse)`` pair so the consumer can later prove that the
        prefetched slot belongs to the same KJT without any CUDA readback. The
        caller may pass ``batch_token`` to reuse a token computed elsewhere.
        """
        if not self._enable_fusion or self._master_config is None:
            raise RuntimeError("Fused prefetch requires fusion enabled and a valid master config.")

        t_build_start = perf_counter()
        keys_in_batch = list(features.keys())
        fused_values_list: List[torch.Tensor] = []
        device = features.device()
        for key in keys_in_batch:
            kjt_per_feature = features[key]
            values = kjt_per_feature.values()
            if values.dtype != torch.int64:
                values = values.to(torch.int64)
            if values.numel() > 0:
                table_idx = self._feature_table_indices[key]
                prefix = (table_idx << self._fusion_k)
                fused_values = values + prefix
                fused_values_list.append(fused_values)
        fused_values_all = torch.cat(fused_values_list, dim=0) if len(fused_values_list) > 0 else torch.empty((0,), dtype=torch.int64, device=device)
        unique_ids, inverse = self._dedupe_fused_ids_for_prefetch(fused_values_all)
        if batch_token is None:
            batch_token = self._make_kjt_batch_token(features)
        self._register_prepared_batch_token(unique_ids, inverse, batch_token)
        self._perf_add("lookup_ids_build_ms", (perf_counter() - t_build_start) * 1e3)
        return unique_ids, inverse, int(fused_values_all.numel())

    def issue_prepared_fused_prefetch(
        self,
        unique_ids: torch.Tensor,
        inverse: torch.Tensor,
        num_ids: int,
        *,
        record_handle: bool = True,
        batch_token: Dict[str, Any] | None = None,
    ) -> int | Tuple[int, int, float, torch.Tensor, torch.Tensor]:
        """Issue a full-batch prefetch from previously prepared ID metadata."""
        return self._issue_fused_prefetch_from_ids(
            unique_ids,
            inverse,
            int(num_ids),
            record_handle=record_handle,
            full_batch=True,
            batch_token=batch_token,
        )

    def issue_fused_prefetch(
        self,
        features: KeyedJaggedTensor,
        *,
        record_handle: bool = True,
        batch_token: Dict[str, Any] | None = None,
    ) -> int | Tuple[int, int, float, torch.Tensor, torch.Tensor]:
        """Compute fused global IDs and issue a single prefetch.

        When record_handle is True (default), the handle is stored on the module and the
        handle is returned. When False, the caller receives a tuple with metadata so the
        consumer can set the handle later without touching shared state in the producer
        thread: (handle, num_ids, issue_ts, fused_ids_cpu, inverse).
        """
        prepared = self.prepare_fused_prefetch(features, batch_token=batch_token)
        return self.issue_prepared_fused_prefetch(
            *prepared,
            record_handle=record_handle,
            batch_token=batch_token,
        )

    def issue_fused_id_prefetch(
        self,
        fused_ids: torch.Tensor,
        *,
        record_handle: bool = True,
    ) -> int | Tuple[int, int, float, torch.Tensor, torch.Tensor]:
        """Issue a fused prefetch from an oracle-selected fused-id tensor."""
        if not self._enable_fusion or self._master_config is None:
            raise RuntimeError("Fused prefetch requires fusion enabled and a valid master config.")
        if not isinstance(fused_ids, torch.Tensor):
            raise TypeError("fused_ids must be a torch.Tensor")

        t_build_start = perf_counter()
        fused_ids_cpu_full = fused_ids.detach().to(dtype=torch.int64, device="cpu").flatten()
        unique_ids, inverse = self._dedupe_fused_ids_cpu(fused_ids_cpu_full)
        self._perf_add("lookup_ids_build_ms", (perf_counter() - t_build_start) * 1e3)
        return self._issue_fused_prefetch_from_ids(
            unique_ids,
            inverse,
            int(unique_ids.numel()),
            record_handle=record_handle,
            full_batch=False,
        )

    def prefill_gpu_cache_for_fused_ids(self, fused_ids: torch.Tensor) -> bool:
        """Synchronously insert oracle-selected fused ids into the GPU cache."""
        if not self._enable_fusion or self._master_config is None:
            raise RuntimeError("GPU cache prefill requires fusion enabled and a valid master config.")
        if not isinstance(fused_ids, torch.Tensor):
            raise TypeError("fused_ids must be a torch.Tensor")
        if fused_ids.numel() == 0:
            return True
        prefill = self._gpu_cache_prefill_api()
        if prefill is None:
            return False

        t_prefill_start = perf_counter()
        unique_ids = torch.unique(
            fused_ids.detach().to(dtype=torch.int64, device="cpu").flatten(),
            sorted=True,
        )
        values = self.kv_client.pull(name=self._master_config.name, ids=unique_ids)
        if torch.cuda.is_available():
            cache_device = torch.device("cuda", torch.cuda.current_device())
            prefill_ids = unique_ids.to(cache_device)
            values = values.to(cache_device)
        else:
            prefill_ids = unique_ids
        if not prefill_ids.is_contiguous():
            prefill_ids = prefill_ids.contiguous()
        if not values.is_contiguous():
            values = values.contiguous()
        prefill(self._master_config.name, prefill_ids, values)
        return True

    def invalidate_gpu_cache_for_fused_ids(self, fused_ids: torch.Tensor) -> bool:
        """Invalidate oracle-evicted fused ids from the GPU cache."""
        if not self._enable_fusion or self._master_config is None:
            raise RuntimeError("GPU cache invalidation requires fusion enabled and a valid master config.")
        if not isinstance(fused_ids, torch.Tensor):
            raise TypeError("fused_ids must be a torch.Tensor")
        if fused_ids.numel() == 0:
            return True
        invalidator = getattr(self.kv_client, "invalidate_gpu_cache", None)
        is_gpu_cache_enabled = getattr(self.kv_client, "is_gpu_cache_enabled", None)
        if callable(is_gpu_cache_enabled) and not bool(is_gpu_cache_enabled()):
            return False
        if not callable(invalidator):
            return False
        unique_ids = torch.unique(
            fused_ids.detach().to(dtype=torch.int64, device="cpu").flatten(),
            sorted=True,
        )
        if torch.cuda.is_available():
            unique_ids = unique_ids.to(torch.device("cuda", torch.cuda.current_device()))
        invalidator(self._master_config.name, unique_ids)
        return True

    def resolve_fast_path_backend(self) -> str | None:
        if self.fast_path_mode == "off":
            return None
        if self.fast_path_mode != "auto":
            raise ValueError("fast_path_mode must be 'auto' or 'off'")
        dist = getattr(torch, "distributed", None)
        if dist is None or not hasattr(dist, "is_initialized") or not dist.is_initialized():
            return None
        if not hasattr(dist, "get_world_size") or dist.get_world_size() <= 1:
            return None
        try:
            local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", ""))
        except ValueError:
            return None
        if local_world_size != int(dist.get_world_size()):
            return None
        backend = str(self.kv_client.current_ps_backend()).lower()
        return backend if backend in _LOCAL_FAST_PATH_BACKENDS else None

    def _uses_shared_local_shm_single_table(self) -> bool:
        probe = getattr(self.kv_client, "is_shared_local_shm_table", None)
        if not callable(probe):
            return False
        try:
            return bool(probe())
        except Exception:
            return False

    def _prepare_single_node_local_shm_fast_path_client(
        self,
        backend: str,
        rank: int = 0,
    ) -> None:
        current_backend = None
        if hasattr(self.kv_client, "current_ps_backend"):
            current_backend = self.kv_client.current_ps_backend()
        if backend not in _LOCAL_FAST_PATH_BACKENDS:
            raise RuntimeError("single-node fast path requires local_shm or hierkv backend")
        if hasattr(self.kv_client, "activate_shard"):
            self.kv_client.activate_shard(rank)
        if current_backend != backend:
            if hasattr(self.kv_client, "set_ps_backend"):
                self.kv_client.set_ps_backend(backend)

    def _build_lookup_request_payload(
        self,
        fused_ids: torch.Tensor,
        *,
        rank: int,
        world_size: int,
    ) -> LookupIdsPayload:
        normalized_ids = fused_ids.to(dtype=torch.int64)
        if not normalized_ids.is_contiguous():
            normalized_ids = normalized_ids.contiguous()
        device = normalized_ids.device
        if fused_ids.numel() == 0:
            empty = torch.empty((0,), dtype=torch.int64, device=device)
            return LookupIdsPayload(
                rank=rank,
                destination_ranks=empty,
                source_ranks=empty,
                row_positions=empty,
                fused_ids=empty,
            )
        row_positions = torch.arange(normalized_ids.numel(), dtype=torch.int64, device=device)
        source_ranks = torch.full(
            (normalized_ids.numel(),),
            fill_value=rank,
            dtype=torch.int64,
            device=device,
        )
        destination_ranks = torch.remainder(normalized_ids, int(world_size))
        return LookupIdsPayload(
            rank=rank,
            destination_ranks=destination_ranks,
            source_ranks=source_ranks,
            row_positions=row_positions,
            fused_ids=normalized_ids,
        )

    def _lookup_fused_embeddings_single_node_distributed(
        self,
        fused_ids: torch.Tensor,
        *,
        backend: str,
        compute_device: torch.device,
    ) -> torch.Tensor:
        dist = torch.distributed
        rank = int(dist.get_rank())
        world_size = int(dist.get_world_size())
        exchange_backend = dist
        self._prepare_single_node_local_shm_fast_path_client(backend, rank)

        local_payload = self._build_lookup_request_payload(
            fused_ids,
            rank=rank,
            world_size=world_size,
        )
        t_exchange_start = perf_counter()
        gathered_requests = exchange_lookup_ids(
            local_payload,
            world_size=world_size,
            backend=exchange_backend,
        )
        owner_source_rank_tensors = [
            payload.source_ranks for payload in gathered_requests if payload.source_ranks.numel() > 0
        ]
        owner_row_position_tensors = [
            payload.row_positions for payload in gathered_requests if payload.row_positions.numel() > 0
        ]
        owner_id_tensors = [
            payload.fused_ids for payload in gathered_requests if payload.fused_ids.numel() > 0
        ]
        payload_device = local_payload.fused_ids.device

        if owner_id_tensors:
            local_ids = torch.cat(owner_id_tensors, dim=0).contiguous()
            t_lookup_start = perf_counter()
            local_embeddings = self.kv_client.local_lookup_flat(
                self._master_config.name,
                local_ids,
            )
        else:
            local_ids = torch.empty((0,), dtype=torch.int64, device=payload_device)
            local_embeddings = torch.empty(
                (0, self._master_config.embedding_dim),
                dtype=torch.float32,
                device=payload_device,
            )
        if local_embeddings.device != compute_device:
            local_embeddings = local_embeddings.to(compute_device)

        response_payload = LookupEmbeddingResponsePayload(
            rank=rank,
            requestor_ranks=(
                torch.cat(owner_source_rank_tensors, dim=0).contiguous()
                if owner_source_rank_tensors
                else torch.empty((0,), dtype=torch.int64, device=local_ids.device)
            ),
            row_positions=(
                torch.cat(owner_row_position_tensors, dim=0).contiguous()
                if owner_row_position_tensors
                else torch.empty((0,), dtype=torch.int64, device=local_ids.device)
            ),
            embeddings=local_embeddings,
        )
        gathered_responses = exchange_lookup_embedding_responses(
            response_payload,
            world_size=world_size,
            backend=exchange_backend,
        )
        t_reassemble_start = perf_counter()
        rebuilt = reassemble_lookup_embedding_responses(
            gathered_responses,
            requestor_rank=rank,
            total_rows=int(fused_ids.numel()),
        )
        if rebuilt.device != compute_device:
            rebuilt = rebuilt.to(compute_device)
        return rebuilt

    def _lookup_fused_embeddings_shared_local_shm_single_table(
        self,
        fused_ids: torch.Tensor,
        *,
        compute_device: torch.device,
    ) -> torch.Tensor:
        dist = torch.distributed
        dist_available = (
            not hasattr(dist, "is_available") or bool(dist.is_available())
        )
        dist_initialized = (
            hasattr(dist, "is_initialized") and bool(dist.is_initialized())
        )
        rank = int(dist.get_rank()) if dist_available and dist_initialized else 0
        self._prepare_single_node_local_shm_fast_path_client("local_shm", rank)
        t_lookup_start = perf_counter()
        local_embeddings = self.kv_client.local_lookup_flat(
            self._master_config.name,
            fused_ids,
        )
        if local_embeddings.device != compute_device:
            local_embeddings = local_embeddings.to(compute_device)
        return local_embeddings

    def _lookup_fused_embeddings_gpu_cache(
        self,
        fused_ids: torch.Tensor,
        *,
        compute_device: torch.device,
    ) -> torch.Tensor:
        """Forward lookup backed by the GPU cache (any backend).

        Serves hits from the GPU cache; misses are fetched via the active
        backend (BRPC/GRPC/RDMA) and filled back into the cache.  This is
        the path used by the BagPipe controller when the local_shm fast
        path is unavailable, so the GPU cache is actually queried instead
        of bypassed by a plain pull.
        """
        t_lookup = perf_counter()
        embedding_dim = self._master_config.embedding_dim
        ids_for_query = fused_ids
        if ids_for_query.device.type != "cuda":
            ids_for_query = ids_for_query.to(compute_device)
        if not ids_for_query.is_contiguous():
            ids_for_query = ids_for_query.contiguous()

        # BagPipe's enqueue already deduplicated this exact batch. Query the
        # unique rows once, then expand back to raw feature-major order.
        prepared = getattr(self, "_bagpipe_current_prepared_ids", None)
        gather_inverse = None
        if prepared is not None:
            prepared_ids, prepared_inverse, raw_count = prepared
            if int(raw_count) != ids_for_query.numel():
                raise RuntimeError(
                    "BagPipe prepared-ID count does not match the lookup batch"
                )
            if prepared_ids.device != ids_for_query.device:
                raise RuntimeError(
                    "BagPipe prepared IDs and lookup IDs are on different devices"
                )
            ids_for_query = prepared_ids
            gather_inverse = prepared_inverse

        assume_hits = bool(getattr(self, "_bagpipe_all_cache_hits", False))
        self._bagpipe_all_cache_hits = False
        expected_generation = getattr(self, "_bagpipe_cache_generation", None)
        generation_getter = getattr(
            self.kv_client, "get_gpu_cache_generation", None
        )
        if (
            assume_hits
            and expected_generation is not None
            and callable(generation_getter)
            and int(generation_getter()) != int(expected_generation)
        ):
            assume_hits = False
            self._bagpipe_cache_generation_mismatch = True

        probe_path = os.environ.get("RS_DEMO_BAGPIPE_PROBE_LOG")
        if probe_path:
            try:
                with open(probe_path, "a", encoding="utf-8") as probe_file:
                    probe_file.write(
                        "[EBC-probe] gpu_cache_lookup "
                        f"assume_hits={assume_hits} num_ids={ids_for_query.numel()}\n"
                    )
            except OSError:
                pass
        if assume_hits:
            embeddings, miss = self.kv_client.gpu_cache_lookup_flat_assuming_hits(
                ids_for_query, embedding_dim
            )
            resident = None
            if bool(miss.any().item()):
                # Residency changed after the all-hit decision (eviction or
                # writeback invalidation).  The rows reported as misses hold
                # undefined values, so redo the lookup through the path that
                # backfills from the PS instead of feeding them to the model.
                logger.warning(
                    "[EBC] BagPipe hit-only lookup missed %d/%d rows; "
                    "backfilling through the no-evict lookup",
                    int(miss.sum().item()),
                    int(miss.numel()),
                )
                lookup_no_evict = getattr(
                    self.kv_client, "gpu_cache_lookup_flat_no_evict", None
                )
                if callable(lookup_no_evict):
                    embeddings, resident = lookup_no_evict(
                        ids_for_query, embedding_dim
                    )
                else:
                    embeddings = self.kv_client.gpu_cache_lookup_flat(
                        ids_for_query, embedding_dim
                    )
        else:
            lookup_no_evict = getattr(
                self.kv_client, "gpu_cache_lookup_flat_no_evict", None
            )
            if not callable(lookup_no_evict) and prepared is not None:
                raise RuntimeError(
                    "BagPipe requires gpu_cache_lookup_flat_no_evict to own "
                    "cache backfill"
                )
            if callable(lookup_no_evict):
                embeddings, resident = lookup_no_evict(
                    ids_for_query, embedding_dim
                )
                self._bagpipe_last_lookup_resident = (
                    ids_for_query,
                    resident,
                )
            elif prepared is None:
                embeddings = self.kv_client.gpu_cache_lookup_flat(
                    ids_for_query, embedding_dim
                )
                self._bagpipe_last_lookup_resident = None
        if assume_hits:
            self._bagpipe_last_lookup_resident = (ids_for_query, resident)
        if gather_inverse is not None:
            embeddings = embeddings.index_select(0, gather_inverse)
        if embeddings.device != compute_device:
            embeddings = embeddings.to(compute_device)
        return embeddings

    def _prefill_gpu_cache_from_fused_prefetch(
        self,
        fused_values_all: torch.Tensor,
        *,
        compute_device: torch.device,
    ) -> bool:
        if self._fused_prefetch_handle is None:
            return False
        allow_cpu_prefill = bool(getattr(self.kv_client, "allow_cpu_gpu_cache_prefill", False))
        if compute_device.type != "cuda" and not allow_cpu_prefill:
            self._pop_current_fused_prefetch_slot()
            return False
        prefill = self._gpu_cache_prefill_api()
        if prefill is None:
            self._pop_current_fused_prefetch_slot()
            return False
        ids_cached = self._fused_ids_cpu
        if ids_cached is None:
            self._pop_current_fused_prefetch_slot()
            return False
        t_prefill_start = perf_counter()
        prefill_ids = ids_cached.to(device=compute_device, dtype=torch.int64)
        if not prefill_ids.is_contiguous():
            prefill_ids = prefill_ids.contiguous()
        try:
            t_wait_start = perf_counter()
            all_embeddings = self.kv_client.wait_and_get(
                self._fused_prefetch_handle,
                self._master_config.embedding_dim,
                device=compute_device,
            )
            t_wait_end = perf_counter()
            self._prefetch_wait_latencies.append(t_wait_end - t_wait_start)
            issue_latency = t_wait_start - (self._fused_prefetch_issue_ts or t_wait_start)
            self._prefetch_issue_latencies.append(issue_latency)
            if all_embeddings.size(0) == ids_cached.numel():
                prefill_values = all_embeddings
            elif all_embeddings.size(0) == fused_values_all.numel():
                prefill_ids = fused_values_all.to(device=compute_device, dtype=torch.int64)
                prefill_values = all_embeddings
            else:
                logging.warning(
                    "[EBC] Fused prefetch prefill size mismatch: got %s rows, "
                    "expected %s unique rows or %s fused rows; falling back to "
                    "local lookup prefill.",
                    all_embeddings.size(0),
                    ids_cached.numel(),
                    fused_values_all.numel(),
                )
                prefill_values = self.kv_client.local_lookup_flat(
                    self._master_config.name,
                    prefill_ids,
                )
        except Exception as exc:
            logging.warning(
                "[EBC] Fused prefetch wait failed during GPU cache prefill; "
                "falling back to local lookup prefill: %s",
                exc,
            )
            prefill_values = self.kv_client.local_lookup_flat(
                self._master_config.name,
                prefill_ids,
            )
        if not prefill_values.is_contiguous():
            prefill_values = prefill_values.contiguous()
        prefill(self._master_config.name, prefill_ids, prefill_values)
        self._pop_current_fused_prefetch_slot()
        return True

    def _prefetch_slot_validation_enabled(self, device: torch.device) -> bool:
        """Whether to fall back to the exact fused-prefetch slot check.

        The KJT identity token and the CPU ID comparison never need a device
        readback. Only the remaining CUDA case costs one scalar readback, so it
        is enabled by default and can be disabled explicitly with
        ``RECSTORE_VALIDATE_PREFETCH_SLOTS=0``.
        """
        if device.type != "cuda":
            return True
        disabled = os.getenv("RECSTORE_VALIDATE_PREFETCH_SLOTS", "1").strip().lower()
        return disabled not in ("0", "false", "no", "off")

    def _consume_fused_prefetch_embeddings(
        self,
        fused_values_all: torch.Tensor,
        cpu_ids: torch.Tensor | None = None,
        *,
        compute_device: torch.device,
        features: Any = None,
    ) -> tuple[torch.Tensor, bool]:
        t_wait_start = perf_counter()
        t_wait_perf_start = perf_counter()
        all_embeddings = self.kv_client.wait_and_get(
            self._fused_prefetch_handle,
            self._master_config.embedding_dim,
            device=compute_device,
        )
        t_wait_end = perf_counter()
        wait_latency = t_wait_end - t_wait_start
        self._prefetch_wait_latencies.append(wait_latency)
        issue_latency = t_wait_start - (self._fused_prefetch_issue_ts or t_wait_start)
        self._prefetch_issue_latencies.append(issue_latency)
        self._perf_add("lookup_wait_ms", (perf_counter() - t_wait_perf_start) * 1e3)

        used_fused_prefetch = True
        invalid_ids = self._fused_invalid_ids_cpu
        if self._fused_prefetch_full_batch and not self._fused_prefetch_slot_matches(
            fused_values_all, cpu_ids, features
        ):
            raise RuntimeError("Fused prefetch slot does not match the current batch")
        if all_embeddings.size(0) != fused_values_all.numel():
            inv = self._fused_inverse
            ids_cached = self._fused_ids_cpu
            if inv is not None and ids_cached is not None and all_embeddings.size(0) == ids_cached.numel():
                if self._fused_prefetch_full_batch and (
                    invalid_ids is None or invalid_ids.numel() == 0
                ):
                    indexer = inv.to(device=all_embeddings.device, dtype=torch.long)
                    all_embeddings = all_embeddings.index_select(0, indexer)
                else:
                    all_embeddings = self._merge_partial_fused_prefetch_embeddings(
                        fused_values_all,
                        prefetched_ids=ids_cached,
                        prefetched_embeddings=all_embeddings,
                        invalid_ids=invalid_ids,
                        compute_device=compute_device,
                    )
            else:
                unique_ids, inverse = torch.unique(fused_values_all, return_inverse=True)
                if all_embeddings.size(0) == unique_ids.size(0) and (
                    invalid_ids is None or invalid_ids.numel() == 0
                ):
                    all_embeddings = all_embeddings.index_select(0, inverse)
                else:
                    logging.warning(
                        "[EBC] Fused prefetch result size mismatch: got %s, "
                        "expected %s, falling back to pull.",
                        all_embeddings.size(0),
                        fused_values_all.numel(),
                    )
                    all_embeddings = self._pull_fused_rows(
                        fused_values_all,
                        target_device=compute_device,
                    )
                    used_fused_prefetch = False
        elif invalid_ids is not None and invalid_ids.numel() > 0:
            unique_ids, inverse = torch.unique(
                fused_values_all.detach().to(dtype=torch.int64, device="cpu"),
                sorted=True,
                return_inverse=True,
            )
            if all_embeddings.size(0) == unique_ids.size(0):
                all_embeddings = self._merge_partial_fused_prefetch_embeddings(
                    fused_values_all,
                    prefetched_ids=unique_ids,
                    prefetched_embeddings=all_embeddings,
                    invalid_ids=invalid_ids,
                    compute_device=compute_device,
                )
            else:
                all_embeddings = self._merge_partial_fused_prefetch_embeddings(
                    fused_values_all,
                    prefetched_ids=fused_values_all.detach().to(dtype=torch.int64, device="cpu"),
                    prefetched_embeddings=all_embeddings,
                    invalid_ids=invalid_ids,
                    compute_device=compute_device,
                )
        return all_embeddings, used_fused_prefetch

    def _merge_partial_fused_prefetch_embeddings(
        self,
        fused_values_all: torch.Tensor,
        *,
        prefetched_ids: torch.Tensor,
        prefetched_embeddings: torch.Tensor,
        invalid_ids: torch.Tensor | None = None,
        compute_device: torch.device,
    ) -> torch.Tensor:
        t_merge_start = perf_counter()
        batch_ids_cpu = fused_values_all.detach().to(dtype=torch.int64, device="cpu")
        prefetched_ids_cpu = prefetched_ids.detach().to(dtype=torch.int64, device="cpu")
        unique_batch_ids = torch.unique(batch_ids_cpu, sorted=True)
        if isinstance(invalid_ids, torch.Tensor) and invalid_ids.numel() > 0:
            invalid_cpu = invalid_ids.detach().to(dtype=torch.int64, device="cpu").flatten()
            valid_prefetched_mask = ~torch.isin(prefetched_ids_cpu, invalid_cpu)
            prefetched_ids_cpu = prefetched_ids_cpu[valid_prefetched_mask]
            prefetched_embeddings = prefetched_embeddings.index_select(
                0,
                valid_prefetched_mask.nonzero(as_tuple=False).flatten().to(
                    device=prefetched_embeddings.device,
                    dtype=torch.long,
                ),
            )

        prefetched_ids_cpu, sort_index = torch.sort(prefetched_ids_cpu)
        if sort_index.numel() > 0:
            prefetched_embeddings = prefetched_embeddings.index_select(
                0,
                sort_index.to(device=prefetched_embeddings.device, dtype=torch.long),
            )

        has_prefetched = (
            torch.isin(unique_batch_ids, prefetched_ids_cpu)
            if prefetched_ids_cpu.numel() > 0
            else torch.zeros_like(unique_batch_ids, dtype=torch.bool)
        )
        missing_ids_cpu = unique_batch_ids[~has_prefetched]

        all_ids_cpu = prefetched_ids_cpu
        all_embeddings = prefetched_embeddings
        if missing_ids_cpu.numel() > 0:
            missing_tensor = missing_ids_cpu.to(device=fused_values_all.device)
            missing_embeddings = self._lookup_missing_fused_prefetch_rows(missing_tensor)
            if missing_embeddings.device != prefetched_embeddings.device:
                missing_embeddings = missing_embeddings.to(prefetched_embeddings.device)
            if missing_embeddings.dtype != prefetched_embeddings.dtype:
                missing_embeddings = missing_embeddings.to(dtype=prefetched_embeddings.dtype)
            all_ids_cpu = torch.cat([all_ids_cpu, missing_ids_cpu])
            all_embeddings = torch.cat([all_embeddings, missing_embeddings], dim=0)

        all_ids_cpu, all_sort_index = torch.sort(all_ids_cpu)
        all_embeddings = all_embeddings.index_select(
            0,
            all_sort_index.to(device=all_embeddings.device, dtype=torch.long),
        )
        positions = torch.searchsorted(all_ids_cpu, batch_ids_cpu)
        merged = all_embeddings.index_select(
            0,
            positions.to(device=all_embeddings.device, dtype=torch.long),
        )
        if merged.device != compute_device:
            merged = merged.to(compute_device)
        return merged

    def _lookup_missing_fused_prefetch_rows(self, ids: torch.Tensor) -> torch.Tensor:
        return self._pull_fused_rows(
            ids,
            target_device=ids.device,
            try_local_lookup=True,
        )

    def _pull_fused_rows(
        self,
        ids: torch.Tensor,
        *,
        target_device: torch.device,
        metric_key: str = "lookup_gpu_cache_pull_ms",
        try_local_lookup: bool = False,
    ) -> torch.Tensor:
        if try_local_lookup:
            local_lookup = getattr(self.kv_client, "local_lookup_flat", None)
            if callable(local_lookup):
                try:
                    t_lookup_start = perf_counter()
                    rows = local_lookup(self._master_config.name, ids)
                    return rows
                except RuntimeError as exc:
                    logging.debug(
                        "[EBC] local lookup unavailable for partial fused prefetch merge; "
                        "trying GPU-cache-aware pull for %s ids: %s",
                        ids.numel(),
                        exc,
                    )
        gpu_cache_pull = getattr(self.kv_client, "pull_with_gpu_cache", None)
        if callable(gpu_cache_pull):
            try:
                t_gpu_cache_pull_start = perf_counter()
                rows = gpu_cache_pull(name=self._master_config.name, ids=ids)
                self._perf_add(
                    metric_key,
                    (perf_counter() - t_gpu_cache_pull_start) * 1e3,
                )
                if rows.device != target_device:
                    rows = rows.to(target_device)
                return rows
            except RuntimeError as exc:
                logging.debug(
                    "[EBC] GPU-cache-aware fused pull unavailable; falling back "
                    "to CPU pull for %s ids: %s",
                    ids.numel(),
                    exc,
                )
        t_pull_start = perf_counter()
        rows = self.kv_client.pull(name=self._master_config.name, ids=ids.to("cpu"))
        if rows.device != target_device:
            rows = rows.to(target_device)
        return rows

    @staticmethod
    def _dedupe_lookup_ids(
        ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return unique ids and the inverse that restores the input order."""
        if ids.numel() <= 1:
            return ids, None
        unique_ids, inverse = torch.unique(ids, return_inverse=True)
        return unique_ids, inverse

    @staticmethod
    def _expand_deduped_embeddings(
        embeddings: torch.Tensor,
        inverse: torch.Tensor | None,
    ) -> torch.Tensor:
        """Expand deduplicated lookup rows back to the original per-ID order."""
        if inverse is None:
            return embeddings
        indexer = inverse.to(device=embeddings.device, dtype=torch.long)
        return embeddings.index_select(0, indexer)

    def forward(self, features: KeyedJaggedTensor) -> KeyedTensor:
        t_lookup_total_start = perf_counter()
        try:
            return self._forward_impl(features)
        finally:
            self._perf_add("lookup_total_ms", (perf_counter() - t_lookup_total_start) * 1e3)

    def _forward_impl(self, features: KeyedJaggedTensor) -> KeyedTensor:
        # Determine if we can enable fused single-call path safely
        keys_in_batch = list(features.keys())
        dims_this_batch: List[int] = [
            self._config_by_feature[k].embedding_dim for k in keys_in_batch
        ]
        can_uniform_dim = all(d == dims_this_batch[0] for d in dims_this_batch) if len(dims_this_batch) > 0 else False

        use_fused = (
            self._enable_fusion
            and self._master_config is not None
            and can_uniform_dim
        )

        if use_fused:
            # Build fused global IDs with bit-prefix encoding: fused_id = (table_id << k) | id
            fused_values_list: List[torch.Tensor] = []
            lengths_total_list: List[torch.Tensor] = []
            compute_device = features.device()  # target device (cuda or cpu)
            uses_shared_local_shm = self._uses_shared_local_shm_single_table()
            fast_path_backend = self.resolve_fast_path_backend()
            use_local_shm_direct_fast_path = (
                self.fast_path_mode != "off" and uses_shared_local_shm
            )
            use_single_node_owner_exchange_fast_path = (
                fast_path_backend is not None
                and not use_local_shm_direct_fast_path
            )
            use_single_node_fast_path = (
                use_local_shm_direct_fast_path
                or use_single_node_owner_exchange_fast_path
            )

            for key in keys_in_batch:
                kjt_per_feature = features[key]
                values = kjt_per_feature.values()
                lengths = kjt_per_feature.lengths()
                # ensure dtype int64
                if values.dtype != torch.int64:
                    values = values.to(torch.int64)

                if values.numel() > 0:
                    table_idx = self._feature_table_indices[key]
                    prefix = (table_idx << self._fusion_k)
                    fused_values = values + prefix
                    fused_values_list.append(fused_values)
                # Even if empty, we should keep lengths for offsets construction
                lengths_total_list.append(lengths)

            if len(fused_values_list) > 0:
                fused_values_all = torch.cat(fused_values_list, dim=0).to(dtype=torch.int64)
            else:
                fused_values_all = torch.empty((0,), dtype=torch.int64, device=compute_device)
            if not fused_values_all.is_contiguous():
                fused_values_all = fused_values_all.contiguous()
            if fused_values_all.device != compute_device:
                fused_values_all = fused_values_all.to(compute_device)
            if use_single_node_fast_path:
                # GPU-resident paths keep the fused IDs on device for trace and
                # lookup; they never need a CPU copy.
                trace_ids = fused_values_all
                cpu_ids = None
            else:
                cpu_ids = (
                    fused_values_all.to("cpu")
                    if fused_values_all.device.type != "cpu"
                    else fused_values_all
                )
                trace_ids = cpu_ids

            lengths_total = torch.cat(lengths_total_list, dim=0) if len(lengths_total_list) > 0 else torch.empty((0,), dtype=torch.int32, device=compute_device)

            # Obtain embeddings: prefer single-node owner lookup; else fused prefetch; else merge per-feature prefetch; else single pull
            all_embeddings: torch.Tensor
            used_fused_prefetch = False
            _gpu_cache_fn = getattr(self.kv_client, "is_gpu_cache_enabled", None)
            _gpu_cache_on = bool(_gpu_cache_fn()) if callable(_gpu_cache_fn) else False
            # [BagPipe-probe] opt-in one-shot log of which lookup branch this
            # run actually takes; written to a file because torchrun's captured
            # stdout is discarded on success.  Disabled unless
            # RS_DEMO_BAGPIPE_PROBE_LOG names a path (zero I/O otherwise).
            _probe_path = os.environ.get("RS_DEMO_BAGPIPE_PROBE_LOG")
            if _probe_path and not getattr(self, "_lookup_branch_logged", False):
                self._lookup_branch_logged = True
                if use_local_shm_direct_fast_path:
                    _branch = "local_shm_direct"
                elif use_single_node_owner_exchange_fast_path:
                    _branch = "single_node_owner_exchange"
                elif self._fused_prefetch_handle is not None:
                    _branch = "fused_prefetch"
                elif len(self._prefetch_handles) > 0:
                    _branch = "per_feature_prefetch"
                elif _gpu_cache_on:
                    _branch = "gpu_cache"
                else:
                    _branch = "pull"
                try:
                    with open(_probe_path, "a", encoding="utf-8") as _f:
                        _f.write(
                            f"[EBC-probe] lookup branch={_branch} "
                            f"gpu_cache_on={_gpu_cache_on} device={compute_device} "
                            f"num_fused_ids={int(fused_values_all.numel())}\n"
                        )
                except Exception:  # noqa: BLE001
                    pass
            if use_local_shm_direct_fast_path:
                is_gpu_cache_enabled = getattr(self.kv_client, "is_gpu_cache_enabled", None)
                gpu_cache_enabled = bool(is_gpu_cache_enabled()) if callable(is_gpu_cache_enabled) else True
                if self._fused_prefetch_handle is not None and not gpu_cache_enabled:
                    all_embeddings, used_fused_prefetch = self._consume_fused_prefetch_embeddings(
                        fused_values_all,
                        cpu_ids,
                        compute_device=compute_device,
                        features=features,
                    )
                else:
                    self._prefill_gpu_cache_from_fused_prefetch(
                        fused_values_all,
                        compute_device=compute_device,
                    )
                    lookup_ids, lookup_inverse = self._dedupe_lookup_ids(
                        fused_values_all
                    )
                    all_embeddings = self._lookup_fused_embeddings_shared_local_shm_single_table(
                        lookup_ids,
                        compute_device=compute_device,
                    )
                    all_embeddings = self._expand_deduped_embeddings(
                        all_embeddings, lookup_inverse
                    )
            elif use_single_node_owner_exchange_fast_path:
                all_embeddings = self._lookup_fused_embeddings_single_node_distributed(
                    fused_values_all,
                    backend=fast_path_backend,
                    compute_device=compute_device,
                )
            elif self._fused_prefetch_handle is not None:
                all_embeddings, used_fused_prefetch = self._consume_fused_prefetch_embeddings(
                    fused_values_all,
                    cpu_ids,
                    compute_device=compute_device,
                    features=features,
                )
            elif len(self._prefetch_handles) > 0:
                # Gather per-feature prefetched embeddings in the same order
                per_feature_embs: List[torch.Tensor] = []
                for key in keys_in_batch:
                    kjt_per_feature = features[key]
                    values = kjt_per_feature.values()
                    if key in self._prefetch_handles:
                        emb = self._consume_feature_prefetch_handle(
                            key, values, record_lookup_wait=True
                        )
                        if emb.size(0) != values.numel():
                            logging.warning(
                                f"[EBC] Prefetch result size mismatch for feature '{key}': got {emb.size(0)}, expected {values.numel()}, falling back to pull."
                            )
                            table_idx = self._feature_table_indices[key]
                            fused_ids_local = values.to(torch.int64) + (table_idx << self._fusion_k)
                            emb = self._pull_fused_rows(
                                fused_ids_local,
                                target_device=values.device,
                            )
                        per_feature_embs.append(emb)
                    else:
                        # No prefetch for this feature, do a synchronous pull with fused IDs for that feature only
                        if values.numel() == 0:
                            config = self._config_for_feature(key)
                            per_feature_embs.append(torch.empty((0, config.embedding_dim), device=features.device(), dtype=torch.float32))
                        else:
                            table_idx = self._feature_table_indices[key]
                            prefix = (table_idx << self._fusion_k)
                            fused_ids_local = values.to(torch.int64) + prefix
                            emb = self._pull_fused_rows(
                                fused_ids_local,
                                target_device=values.device,
                            )
                            per_feature_embs.append(emb)
                all_embeddings = torch.cat(per_feature_embs, dim=0) if len(per_feature_embs) > 0 else torch.empty((0, self._master_config.embedding_dim), device=features.device(), dtype=torch.float32)
            elif _gpu_cache_on:
                all_embeddings = self._lookup_fused_embeddings_gpu_cache(
                    fused_values_all,
                    compute_device=compute_device,
                )
            else:
                # Single pull for all fused IDs: dedupe first so repeated IDs
                # cost one row transfer and one backend lookup each.
                lookup_ids, lookup_inverse = self._dedupe_lookup_ids(
                    fused_values_all
                )
                all_embeddings = self._pull_fused_rows(
                    lookup_ids,
                    target_device=compute_device,
                )
                all_embeddings = self._expand_deduped_embeddings(
                    all_embeddings, lookup_inverse
                )
            all_embeddings.requires_grad_()

            def grad_hook_fused(grad, ids=trace_ids, master_name=self._master_config.name):
                self._append_trace(master_name, ids, grad)

            all_embeddings.register_hook(grad_hook_fused)

            # Pool across all bags (feature-major order)
            pool_device = all_embeddings.device
            local_indices = torch.arange(len(fused_values_all), device=pool_device, dtype=torch.long)
            offsets = torch.cat([
                torch.tensor([0], device=pool_device),
                torch.cumsum(lengths_total.to(device=pool_device), 0)[:-1]
                if lengths_total.numel() > 0
                else torch.empty((0,), device=pool_device, dtype=lengths_total.dtype)
            ])
            t_pool_start = perf_counter()
            pooled_total = F.embedding_bag(
                input=local_indices,
                weight=all_embeddings,
                offsets=offsets,
                mode="sum",
                sparse=False,
            )

            # Split back by feature (each has B_i bags = lengths.size(0))
            pooled_embs_list: List[torch.Tensor] = []
            split_sizes = [l.numel() for l in lengths_total_list]
            if sum(split_sizes) > 0:
                pieces = torch.split(pooled_total, split_sizes, dim=0)
            else:
                pieces = [torch.empty((0, dims_this_batch[0]), device=pooled_total.device, dtype=pooled_total.dtype) for _ in split_sizes]
            for piece in pieces:
                pooled_embs_list.append(piece)

            concatenated_embs = torch.cat(pooled_embs_list, dim=1) if len(pooled_embs_list) > 0 else torch.empty((0, dims_this_batch[0]), device=compute_device, dtype=torch.float32)

            length_per_key = dims_this_batch

            out = KeyedTensor(
                keys=keys_in_batch,
                values=concatenated_embs,
                length_per_key=length_per_key,
            )
            # Clear fused prefetch handle after consumption
            if used_fused_prefetch:
                self._pop_current_fused_prefetch_slot()
            return out

        # Fallback: per-feature path (original behavior)
        pooled_embs_list = []
        for key in keys_in_batch:
            config_name = self._config_names[key]
            kjt_per_feature = features[key]
            values = kjt_per_feature.values()
            lengths = kjt_per_feature.lengths()

            if values.numel() == 0:
                config = self._config_for_feature(key)
                pooled_embs = torch.zeros(len(lengths), config.embedding_dim, device=features.device(), dtype=torch.float32)
            else:
                # Prefer prefetched embeddings if provided for this feature
                ids_used = values  # default
                if key in self._prefetch_handles:
                    all_embeddings = self._consume_feature_prefetch_handle(key, values)
                    if all_embeddings.size(0) != values.numel():
                        logging.warning(
                            f"[EBC] Prefetch result size mismatch for feature '{key}': got {all_embeddings.size(0)}, expected {values.numel()}, falling back to pull."
                        )
                        # If fusion was enabled at init, IDs in storage are prefixed; add offset here
                        if self._enable_fusion:
                            table_idx = self._feature_table_indices[key]
                            prefix = (table_idx << self._fusion_k)
                            ids_used = values.to(torch.int64) + prefix
                            cpu_ids_local = ids_used.to('cpu')
                            t_pull_start = perf_counter()
                            all_embeddings = self.kv_client.pull(name=self._master_config.name, ids=cpu_ids_local)
                            if values.device.type == 'cuda':
                                all_embeddings = all_embeddings.to(values.device)
                        else:
                            ids_used = values
                            t_pull_start = perf_counter()
                            all_embeddings = self.kv_client.pull(name=config_name, ids=ids_used)
                            if values.device.type == 'cuda':
                                all_embeddings = all_embeddings.to(values.device)
                else:
                    if self._enable_fusion:
                        table_idx = self._feature_table_indices[key]
                        prefix = (table_idx << self._fusion_k)
                        ids_used = values.to(torch.int64) + prefix
                        cpu_ids_local = ids_used.to('cpu')
                        t_pull_start = perf_counter()
                        all_embeddings = self.kv_client.pull(name=self._master_config.name, ids=cpu_ids_local)
                        if values.device.type == 'cuda':
                            all_embeddings = all_embeddings.to(values.device)
                    else:
                        ids_used = values
                        t_pull_start = perf_counter()
                        all_embeddings = self.kv_client.pull(name=config_name, ids=ids_used)
                        if values.device.type == 'cuda':
                            all_embeddings = all_embeddings.to(values.device)
                all_embeddings.requires_grad_()

                def grad_hook(grad, name=(self._master_config.name if self._enable_fusion else config_name), ids=ids_used):
                    self._append_trace(name, ids, grad)
                all_embeddings.register_hook(grad_hook)

                local_indices = torch.arange(len(values), device=values.device, dtype=torch.long)
                offsets = torch.cat([torch.tensor([0], device=lengths.device), torch.cumsum(lengths, 0)[:-1]])
                t_pool_start = perf_counter()
                pooled_embs = F.embedding_bag(
                    input=local_indices,
                    weight=all_embeddings,
                    offsets=offsets,
                    mode="sum",
                    sparse=False,
                )
            pooled_embs_list.append(pooled_embs)

        concatenated_embs = torch.cat(pooled_embs_list, dim=1)
        length_per_key = [
            self._config_by_feature[key].embedding_dim for key in keys_in_batch
        ]
        return KeyedTensor(
            keys=keys_in_batch,
            values=concatenated_embs,
            length_per_key=length_per_key,
        )

    def report_prefetch_stats(self, reset: bool = True) -> Dict[str, float]:
        n = len(self._prefetch_wait_latencies)
        if n == 0:
            stats = {
                "batches_prefetched": 0,
                "avg_wait_ms": 0.0,
                "avg_issue_to_wait_ms": 0.0,
                "total_prefetched_ids": self._prefetch_total_ids,
                "embeddings_per_sec_during_wait": 0.0,
            }
        else:
            avg_wait = sum(self._prefetch_wait_latencies) / n
            avg_issue = sum(self._prefetch_issue_latencies) / n if self._prefetch_issue_latencies else 0.0
            stats = {
                "batches_prefetched": n,
                "avg_wait_ms": avg_wait * 1000.0,
                "avg_issue_to_wait_ms": avg_issue * 1000.0,
                "total_prefetched_ids": self._prefetch_total_ids,
                "embeddings_per_sec_during_wait": (self._prefetch_total_ids / sum(self._prefetch_wait_latencies)) if sum(self._prefetch_wait_latencies) > 0 else 0.0,
            }
        if reset:
            self._prefetch_issue_ts.clear()
            self._prefetch_sizes.clear()
            self._prefetch_wait_latencies.clear()
            self._prefetch_issue_latencies.clear()
            self._prefetch_total_ids = 0
        return stats

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(tables={self.feature_keys})"
