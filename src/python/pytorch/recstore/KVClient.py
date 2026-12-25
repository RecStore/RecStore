import torch
import os
import time
import json
from typing import Optional, Tuple, List, Dict, Any, Callable

from .telemetry import emit as _telemetry_emit

_KEY_TAG_BITS = 8
_KEY_TAG_SHIFT = 64 - _KEY_TAG_BITS
_MAX_KEY_TAG = (1 << _KEY_TAG_BITS) - 1
_MAX_KEY_ID = (1 << _KEY_TAG_SHIFT) - 1
_LOCAL_FAST_PATH_BACKENDS = {"local_shm", "hierkv"}
_TRUTHY_ENV_VALUES = ("1", "true", "TRUE", "yes", "YES")


def _env_flag_enabled(name: str) -> bool:
    return os.getenv(name, "") in _TRUTHY_ENV_VALUES

def report_metric(table: str, uid: str, metric: str, value: float) -> bool:
    return _telemetry_emit(table, uid, metric, value)

class RecStoreClient:
    _instance = None
    _instances: Dict[str, "RecStoreClient"] = {}

    def __new__(cls, role: str = "default", *args, **kwargs):
        # Preserve backwards compatibility with tests that reset _instance = None.
        if cls._instance is None:
            cls._instances.clear()
        inst = cls._instances.get(role)
        if inst is None:
            inst = super(RecStoreClient, cls).__new__(cls)
            inst._initialized = False
            cls._instances[role] = inst
            cls._instance = inst
        return inst

    def __init__(self, role: str = "default"):
        if self._initialized:
            return

        self.ops = torch.ops.recstore_ops

        self._part_policy = {}
        
        self._tensor_meta = {}
        self._full_data_shape = {}
        self._data_name_list = set()
        self._gdata_name_list = set()
        self._role = role
        self._next_async_handle = 1
        self._pending_async_ops = {}
        self._perf_stats: Dict[str, float] = {}
        self._gpu_cache_table_name: Optional[str] = None
        self._gpu_cache_enabled = False
        self._gpu_cache_clear_count = 0
        self._clear_gpu_cache_after_cpu_update = True
        self._prefetch_table_name: Optional[str] = None
        self._next_table_id = 0
        self._initialized = True
    @property
    def role(self) -> str:
        """Get client role"""
        return self._role

    @property
    def client_id(self) -> int:
        """Get client ID"""
        # This is a mock value as there's no RPC-based client ID.
        return 0

    def reset_perf_stats(self) -> None:
        """Drop accumulated per-call timings (one step's worth)."""
        self._perf_stats = {}

    def _perf_add(self, key: str, delta_ms: float) -> None:
        self._perf_stats[key] = self._perf_stats.get(key, 0.0) + float(delta_ms)

    def consume_perf_stats(self, reset: bool = True) -> Dict[str, float]:
        """Return accumulated timings, optionally clearing them."""
        stats = dict(self._perf_stats)
        if reset:
            self.reset_perf_stats()
        return stats

    @property
    def machine_id(self) -> int:
        """Get machine ID"""
        # This is a mock value as there's no distributed setup.
        return 0

    @property
    def part_policy(self):
        """Get part policy"""
        return self._part_policy
        
    def num_servers(self) -> int:
        """Get the number of servers"""
        # In our mock setup, this is always 1.
        return 1

    def barrier(self):
        """Barrier for all client nodes.

        This API will be blocked untill all the clients invoke this API.
        """
        # Not applicable in a non-distributed, ops-based setup.
        print("Warning: barrier() called but has no effect in ops-based implementation.")
        pass

    def register_push_handler(self, name: str, func: Callable):
        """Register UDF push function."""
        raise NotImplementedError("register_push_handler is not implemented for the ops-based client.")

    def register_pull_handler(self, name: str, func: Callable):
        """Register UDF pull function."""
        raise NotImplementedError("register_pull_handler is not implemented for the ops-based client.")

    def register_tensor_meta(
        self,
        name: str,
        shape: Tuple[int, int],
        dtype: torch.dtype,
        part_policy: Any = None,
        is_gdata: bool = True,
        base_offset: int = 0,
        initialize_backend: bool = False,
        backend_table_id: Optional[int] = None,
    ):
        """Register metadata; an explicit backend ID requires backend registration."""
        if backend_table_id is not None:
            if (
                not isinstance(backend_table_id, int)
                or isinstance(backend_table_id, bool)
                or not 0 <= backend_table_id <= _MAX_KEY_TAG
            ):
                raise ValueError(
                    "backend_table_id must be an integer in "
                    f"[0, {_MAX_KEY_TAG}]; every table consumes at least one "
                    "tag in the 8-bit key tag space"
                )
            if not initialize_backend:
                raise ValueError("backend_table_id requires initialize_backend=True")
        if name in self._tensor_meta:
            if backend_table_id is not None:
                meta = self._tensor_meta[name]
                if (not meta.get("backend_initialized", False)
                        or meta["shape"] != tuple(shape) or meta["dtype"] != dtype
                        or meta["base_offset"] != int(base_offset)
                        or meta["table_id"] != backend_table_id):
                    raise ValueError(f"Conflicting backend metadata for '{name}'")
            print(f"Tensor '{name}' already exists. Skipping initialization.")
            return

        normalized_shape = (int(shape[0]), int(shape[1]))
        backend_tag = 0
        actual_table_id = 0
        if initialize_backend:
            actual_table_id = self._next_table_id if backend_table_id is None else backend_table_id
            backend_tag = self.init_embedding_table(
                name, normalized_shape[0], normalized_shape[1], table_id=actual_table_id
            )
            self._clear_gpu_cache_if_available()
            if backend_tag < 0:
                raise RuntimeError(
                    f"Failed to initialize embedding table '{name}' on backend."
                )

        self._tensor_meta[name] = {
            "shape": normalized_shape,
            "dtype": dtype,
            "base_offset": int(base_offset),
            "tag": int(backend_tag),
            "table_id": int(actual_table_id),
            "backend_initialized": bool(initialize_backend),
            'part_policy': part_policy,
        }
        self._full_data_shape[name] = normalized_shape
        self._data_name_list.add(name)
        if is_gdata:
            self._gdata_name_list.add(name)

    def init_embedding_table(
        self,
        table_name: str,
        num_embeddings: int,
        embedding_dim: int,
        table_id: Optional[int] = None,
    ) -> int:
        meta = self._tensor_meta.get(table_name)
        if table_id is None:
            table_id = (meta["table_id"] if meta and meta.get("backend_initialized")
                        else self._next_table_id)
        table_id = int(table_id)
        if not 0 <= table_id <= _MAX_KEY_TAG:
            raise ValueError(
                f"table_id must be in [0, {_MAX_KEY_TAG}]; every table consumes "
                "at least one tag in the 8-bit key tag space"
            )
        if meta and (meta["shape"] != (int(num_embeddings), int(embedding_dim))
                or (meta.get("backend_initialized") and meta["table_id"] != table_id)):
            raise ValueError(f"Cannot change registered backend namespace for '{table_name}'")
        self._next_table_id = max(self._next_table_id, table_id + 1)
        tag = int(
            self.ops.init_embedding_table(
                table_name,
                int(num_embeddings),
                int(embedding_dim),
                table_id,
            )
        )
        if tag < 0:
            return -1
        if not 0 <= tag <= _MAX_KEY_TAG:
            raise ValueError(
                f"Backend assigned tag {tag} to '{table_name}', outside the "
                f"8-bit key tag range [0, {_MAX_KEY_TAG}]"
            )
        if meta and meta.get("backend_initialized") and meta["tag"] != tag:
            raise ValueError(f"Backend changed the registered parameter tag for '{table_name}'")
        self._reject_shared_table_tag(table_name, table_id, tag)
        if table_name in self._tensor_meta:
            self._tensor_meta[table_name]["tag"] = tag
            self._tensor_meta[table_name]["table_id"] = table_id
            self._tensor_meta[table_name]["backend_initialized"] = True
        return tag

    def _reject_shared_table_tag(
        self, table_name: str, table_id: int, tag: int
    ) -> None:
        """Reject two distinct tables resolving to one nonzero key tag.

        Registered IDs reserve the top 8 bits for the tag, so tables with the
        same tag share one key space and a lookup aimed at one table would
        silently read the other table's rows. Same-tag aliases of the same
        ``table_id`` are allowed because they name the same backend table.
        This runs once at registration, never on the lookup path.
        """
        if tag == 0:
            return
        for other_name, other_meta in self._tensor_meta.items():
            if other_name == table_name or not other_meta.get("backend_initialized"):
                continue
            if (
                int(other_meta.get("tag", 0) or 0) == tag
                and int(other_meta.get("table_id", 0)) != table_id
            ):
                raise ValueError(
                    f"Tables '{other_name}' and '{table_name}' both resolve to "
                    f"key tag {tag}; their IDs would alias across tables"
                )

    def get_embedding_table_namespace(self, name: str) -> Tuple[int, int]:
        """Return the registered backend table ID and its parameter tag."""
        meta = self._tensor_meta.get(name)
        if meta is None or not meta.get("backend_initialized", False):
            raise RuntimeError(f"Tensor '{name}' has no registered backend namespace")
        return int(meta["table_id"]), int(meta["tag"])

    def init_data(
        self,
        name: str,
        shape: Tuple[int, int],
        dtype: torch.dtype,
        part_policy: Any = None,
        init_func: Optional[Callable] = None,
        is_gdata: bool = True,
        base_offset: int = 0,
        initialize_values: bool = True,
        backend_table_id: Optional[int] = None,
        mask: Optional[torch.Tensor] = None,
    ):
        """Send message to kvserver to initialize new data tensor and mapping this
        data from server side to client side.

        Parameters
        ----------
        name : str
            data name
        shape : list or tuple of int
            data shape
        dtype : dtype
            data type
        part_policy : PartitionPolicy
            partition policy.
        init_func : func
            UDF init function
        is_gdata : bool
            Whether the created tensor is a ndata/edata or not.
        mask : tensor, optional
            Boolean mask of length ``shape[0]`` selecting the rows to write.
            This is a plain write, not insert-if-absent: rows outside the mask
            are untouched, rows inside it are overwritten even if another
            writer created them after the lookup that produced the mask.
        """
        # print(f"Initializing tensor '{name}' with shape {shape} and dtype {dtype} (base_offset={base_offset}).")

        # Validate before touching the backend: a rejected mask must not leave
        # a registered table with no values.
        if mask is not None:
            mask = torch.as_tensor(mask)
            if mask.dtype != torch.bool:
                mask = mask.bool()
            if mask.dim() != 1 or mask.numel() != shape[0]:
                raise ValueError(
                    f"init_data mask must be a 1-D boolean tensor of length {shape[0]}"
                )
            if name in self._tensor_meta:
                raise RuntimeError(
                    f"Cannot backfill '{name}' with a mask: it is already "
                    "registered, and this path only writes a new table"
                )

        # Dense initialization writes raw rows base_offset .. base_offset+rows-1.
        # Rows past the 56-bit field would be truncated into another table's key
        # space by the backend, so reject them once here.
        first_row = int(base_offset)
        row_end = first_row + int(shape[0])
        if first_row < 0 or row_end > _MAX_KEY_ID + 1:
            raise ValueError(
                f"init_data rows [{first_row}, {row_end}) for '{name}' do not "
                f"fit the 56-bit raw row space [0, {_MAX_KEY_ID}]"
            )

        if name in self._tensor_meta and backend_table_id is None:
            print(f"Tensor '{name}' already exists. Skipping initialization.")
            return
        already_registered = name in self._tensor_meta
        self.register_tensor_meta(
            name=name,
            shape=shape,
            dtype=dtype,
            part_policy=part_policy,
            is_gdata=is_gdata,
            base_offset=base_offset,
            initialize_backend=True,
            backend_table_id=backend_table_id,
        )
        if already_registered:
            return
        if not is_gdata:
            self._gdata_name_list.discard(name)

        if not initialize_values:
            return
        # Avoid materializing a full dense tensor for large embedding tables
        # unless the caller explicitly requests custom initialization data.
        if init_func is not None:
            initial_data = init_func(shape, dtype)
        else:
            initial_data = torch.zeros(shape, dtype=dtype)

        all_keys = torch.arange(shape[0], dtype=torch.int64)
        if base_offset != 0:
            all_keys = all_keys + int(base_offset)
        if mask is not None:
            mask_cpu = mask.cpu()
            if initial_data.device.type == "cpu":
                initial_data = initial_data[mask_cpu]
            else:
                initial_data = initial_data[mask.to(initial_data.device)]
            all_keys = all_keys[mask_cpu]
        self.ops.emb_write(self._encode_ids(name, all_keys), initial_data)
        self._clear_gpu_cache_if_available()


    def delete_data(self, name: str):
        """Reject tensor deletion: the ops-based backend cannot clear rows.

        Parameters
        ----------
        name : str
            data name
        """
        if name not in self._tensor_meta:
            print(f"Warning: Tensor '{name}' does not exist. Cannot delete.")
            return

        # Raise before touching the client metadata: a half-deleted local state
        # would disagree with the rows that are still in the backend.
        raise NotImplementedError(
            "delete_data is not implemented for the ops-based client; "
            "backend data is not cleared."
        )

    def map_shared_data(self, partition_book: Any):
        """Mapping shared-memory tensor from server to client.

        Parameters
        ----------
        partition_book : GraphPartitionBook
            Store the partition information
        """
        raise NotImplementedError("map_shared_data is not applicable for the ops-based client.")

    def gdata_name_list(self) -> List[str]:
        """Get all the graph data name"""
        return list(self._gdata_name_list)

    def get_partid(self, name: str, id_tensor: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        name : str
            data name
        id_tensor : tensor
            a vector storing the global data ID
        """
        raise NotImplementedError("get_partid is not applicable in a non-partitioned, ops-based implementation.")

    def pull(self, name: str, ids: torch.Tensor) -> torch.Tensor:
        """Pull message from KVServer.

        Parameters
        ----------
        name : str
            data name
        id_tensor : tensor
            a vector storing the ID list

        Returns
        -------
        tensor
            a data tensor with the same row size of id_tensor.
        """
        if name not in self._tensor_meta:
            raise RuntimeError(f"Tensor '{name}' has not been initialized.")
        
        meta = self._tensor_meta[name]
        embedding_dim = meta['shape'][1]
        ids = self._normalize_ids(ids, name=name)
            
        start_t = time.time()
        res = self.ops.emb_read(ids, embedding_dim)
        end_t = time.time()
        
        start_us = int(start_t * 1e6)
        duration_us = (end_t - start_t) * 1e6
        report_metric("embread_stages", f"KVClient::pull|{start_us}", "duration_us", duration_us)
        report_metric("embread_stages", f"KVClient::pull|{start_us}", "request_size", float(ids.numel()))
        
        return res

    def pull_with_found(self, name: str, ids: torch.Tensor):
        """Read rows and report per-row presence.

        Returns ``(values, found)`` where ``found`` is a boolean tensor of the
        same length as ``ids`` (True = the key exists). Backends that cannot
        report misses return ``(values, None)``; callers should keep the plain
        ``pull`` path in that case.
        """
        if name not in self._tensor_meta:
            raise RuntimeError(f"Tensor '{name}' has not been initialized.")
        meta = self._tensor_meta[name]
        ids = self._normalize_ids(ids, name=name)
        op = getattr(self.ops, "emb_read_with_found", None)
        if callable(op):
            try:
                return op(ids, meta["shape"][1])
            except RuntimeError as error:
                # Older backends do not implement the flat found channel; fall
                # back instead of turning every read into a hard failure.
                if "not supported by the active PS backend" not in str(error):
                    raise
        return self.pull(name, ids), None

    def init_missing(
        self,
        name: str,
        ids: torch.Tensor,
        found: torch.Tensor,
        init_func: Optional[Callable] = None,
    ) -> int:
        """Write initial values for the keys a lookup reported as missing.

        Parameters
        ----------
        name : str
            Registered table name.
        ids : tensor
            The ids that produced ``found``, in the same order.
        found : tensor
            Per-row presence flag returned by :meth:`pull_with_found`.
        init_func : func, optional
            ``init_func(shape, dtype)``; defaults to zeros.

        Rows with ``found == False`` are written, rows already present are left
        untouched, and the number of rows written is returned. This is a plain
        write of the missing rows, not an atomic insert-if-absent: a row created
        by another writer between the lookup and this call is overwritten.
        """
        if name not in self._tensor_meta:
            raise RuntimeError(f"Tensor '{name}' has not been initialized.")
        meta = self._tensor_meta[name]
        ids = self._normalize_ids(ids, name=name)
        found = torch.as_tensor(found)
        if found.dim() != 1 or found.numel() != ids.numel():
            raise ValueError(
                "init_missing found mask must be a 1-D tensor of length "
                f"{ids.numel()}"
            )
        missing_keys = ids[~found.to(device="cpu", dtype=torch.bool)]
        if missing_keys.numel() == 0:
            return 0
        shape = (int(missing_keys.numel()), int(meta["shape"][1]))
        if init_func is not None:
            initial_data = init_func(shape, meta["dtype"])
            if tuple(initial_data.shape) != shape:
                raise ValueError(
                    f"init_missing init_func must return shape {shape}, got "
                    f"{tuple(initial_data.shape)}"
                )
        else:
            initial_data = torch.zeros(shape, dtype=meta["dtype"])
        self.ops.emb_write(missing_keys, initial_data)
        self._clear_gpu_cache_if_available()
        return shape[0]

    def pull_into(self, name: str, ids: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """Read into caller-owned CPU storage, with compatibility for older ops libraries."""
        if name not in self._tensor_meta:
            raise RuntimeError(f"Tensor '{name}' has not been initialized.")
        ids = self._normalize_ids(ids, name=name)
        dim = self._tensor_meta[name]["shape"][1]
        if (values.device.type != "cpu" or values.dtype != torch.float32
                or not values.is_contiguous() or values.requires_grad
                or values.shape != (ids.numel(), dim)):
            raise ValueError("pull_into requires contiguous CPU FP32 output matching IDs and embedding dimension")
        read_into = getattr(self.ops, "emb_read_into", None)
        if callable(read_into):
            read_into(ids, values)
        else:
            values.copy_(self.ops.emb_read(ids, dim))
        return values

    def pull_with_gpu_cache(self, name: str, ids: torch.Tensor) -> torch.Tensor:
        """Pull rows while preserving CUDA ids so the backend can use GPU cache."""
        if name not in self._tensor_meta:
            raise RuntimeError(f"Tensor '{name}' has not been initialized.")

        meta = self._tensor_meta[name]
        embedding_dim = meta['shape'][1]
        ids = self._normalize_ids(ids, preserve_device=True, name=name)
        self._reject_gpu_cache_reserved_ids(ids)

        start_t = time.time()
        res = self.ops.emb_read(ids, embedding_dim)
        end_t = time.time()

        start_us = int(start_t * 1e6)
        duration_us = (end_t - start_t) * 1e6
        report_metric("embread_stages", f"KVClient::pull_with_gpu_cache|{start_us}", "duration_us", duration_us)
        report_metric(
            "embread_stages",
            f"KVClient::pull_with_gpu_cache|{start_us}",
            "request_size",
            float(ids.numel()),
        )

        return res

    def _normalize_ids(
        self,
        ids: torch.Tensor,
        *,
        preserve_device: bool = False,
        name: Optional[str] = None,
    ) -> torch.Tensor:
        if not isinstance(ids, torch.Tensor):
            raise TypeError("ids must be a torch.Tensor")
        if ids.dtype != torch.int64:
            ids = ids.to(dtype=torch.int64)
        if not ids.is_contiguous():
            ids = ids.contiguous()
        if preserve_device and ids.device.type not in ("cpu", "cuda"):
            raise RuntimeError(
                f"local_shm fast path only supports cpu or cuda tensors, got {ids.device.type}."
            )
        if not preserve_device and ids.device.type != 'cpu':
            ids = ids.to('cpu')
        if name is not None:
            ids = self._encode_ids(name, ids)
        return ids

    def _has_nonzero_table_tag(self) -> bool:
        """Return True when any registered table owns a nonzero key tag.

        A tag-0 table shares its key space with the raw 56-bit row field, so a
        high-bit ID can only alias another table when some table actually
        carries a nonzero tag. Single-table legacy deployments leave every
        registered tag at 0 and keep their untagged 64-bit hashed keys.
        """
        return any(
            int(meta.get("tag", 0) or 0) != 0
            for meta in self._tensor_meta.values()
        )

    def _encode_ids(self, name: str, ids: torch.Tensor) -> torch.Tensor:
        """OR the table's tag into the top byte of ``ids``.

        The tag keeps tables in separate key spaces, so an ID that already
        carries a foreign tag must not reach the backend: the OR would build a
        key that belongs to neither table. CUDA fast path precondition: raw IDs
        carry tag 0 or already carry this table's tag. ``ids.bitwise_or(tag_bits)``
        is idempotent for both and stays fully asynchronous, so it cannot detect
        foreign tags. Set ``RECSTORE_VALIDATE_KEY_TAGS=1`` when callers may pass
        IDs tagged for a different table.

        Tag-0 tables are migration-sensitive. Historically a single-table
        ``tag == 0`` deployment accepted arbitrary 64-bit ``int64`` keys
        (including signed negative values and values ``>= 2**56``), so that
        mode must keep returning ``ids`` untouched on CPU and CUDA. The 56-bit
        raw row check only runs when ``RECSTORE_VALIDATE_KEY_TAGS`` is set, or
        on CPU when some registered table carries a nonzero tag; in the latter
        multi-table mode a high-bit ID could genuinely alias that table's tag
        namespace. The check never runs on CUDA without the env flag, keeping
        the hot path readback-free.
        """
        meta = self._tensor_meta.get(name)
        tag = int(meta.get("tag", 0) or 0) if meta else 0
        if ids.numel() == 0:
            return ids
        if tag == 0:
            # Nothing to encode, but a raw row index wider than 56 bits would be
            # truncated into another row's key once a nonzero-tag table exists.
            validate = _env_flag_enabled("RECSTORE_VALIDATE_KEY_TAGS") or (
                ids.device.type == "cpu" and self._has_nonzero_table_tag()
            )
            if validate:
                self._reject_out_of_range_raw_ids(name, ids)
            return ids
        encode_start = time.perf_counter()
        # Torch scalars are int64: tags 128..255 would shift past bit 63 and
        # overflow. Rebuild them as the same two's-complement bit pattern, so
        # ``tag=128`` becomes ``-128`` (bit 63 set) and ``tag=255`` becomes
        # ``-1`` (bits 56..63 set).
        signed_tag = (
            tag - (1 << _KEY_TAG_BITS)
            if tag >= (1 << (_KEY_TAG_BITS - 1))
            else tag
        )
        tag_bits = signed_tag << _KEY_TAG_SHIFT
        if ids.device.type == "cuda" and not _env_flag_enabled(
            "RECSTORE_VALIDATE_KEY_TAGS"
        ):
            # Hot path: OR-ing the tag bits is idempotent for ids that already
            # carry this tag and stays fully asynchronous (scalar broadcast, no
            # device scalar tensor, no GPU->CPU readback). It assumes untagged
            # (tag 0) input or already correctly tagged input; cross-table tags
            # need RECSTORE_VALIDATE_KEY_TAGS=1.
            encoded = ids.bitwise_or(tag_bits)
            self._perf_add(
                "sparse_encode_ids_ms", (time.perf_counter() - encode_start) * 1e3
            )
            return encoded
        # Right-shifting a negative int64 is arithmetic, so bits 56..63 read
        # back as -128..-1 for tags 128..255. Mask to the unsigned 8-bit tag.
        existing = ids.bitwise_right_shift(_KEY_TAG_SHIFT).bitwise_and(_MAX_KEY_TAG)
        if bool((existing == tag).all().item()):
            self._perf_add(
                "sparse_encode_ids_ms", (time.perf_counter() - encode_start) * 1e3
            )
            return ids
        if not bool((existing == 0).all().item()):
            raise RuntimeError(
                f"ids for '{name}' already carry tag {existing.unique().tolist()}, expected {tag}"
            )
        encoded = ids.bitwise_or(tag_bits)
        self._perf_add(
            "sparse_encode_ids_ms", (time.perf_counter() - encode_start) * 1e3
        )
        return encoded

    @staticmethod
    def _reject_out_of_range_raw_ids(name: str, ids: torch.Tensor) -> None:
        """Reject row IDs that do not fit the 56-bit untagged field."""
        low, high = torch.aminmax(ids)
        low = int(low)
        high = int(high)
        if low < 0 or high > _MAX_KEY_ID:
            raise ValueError(
                f"ids for '{name}' must be raw row IDs in [0, {_MAX_KEY_ID}]; "
                f"got [{low}, {high}]. Strip table tags and keep rows inside "
                "the 56-bit key space."
            )

    def _reject_gpu_cache_reserved_ids(self, ids: torch.Tensor) -> None:
        if ids.numel() == 0:
            return
        if ids.device.type == "cuda" and os.getenv(
            "RECSTORE_VALIDATE_GPU_CACHE_KEYS", ""
        ) not in ("1", "true", "TRUE", "yes", "YES"):
            return
        empty_key = torch.iinfo(torch.int64).max
        deleted_key = empty_key - 1
        if int(ids.max().item()) >= deleted_key:
            raise RuntimeError(
                "ids contain reserved GPU cache sentinel key; "
                f"values {deleted_key} and {empty_key} are not valid RecStore GPU cache keys"
            )

    def _normalize_grads(
        self,
        grads: torch.Tensor,
        *,
        preserve_device: bool = False,
    ) -> torch.Tensor:
        if not isinstance(grads, torch.Tensor):
            raise TypeError("grads must be a torch.Tensor")
        if grads.dtype != torch.float32:
            grads = grads.to(dtype=torch.float32)
        if not grads.is_contiguous():
            grads = grads.contiguous()
        if preserve_device and grads.device.type not in ("cpu", "cuda"):
            raise RuntimeError(
                f"local_shm fast path only supports cpu or cuda tensors, got {grads.device.type}."
            )
        if not preserve_device and grads.device.type != 'cpu':
            grads = grads.to('cpu')
        return grads

    def _require_local_shm_backend(self, api_name: str) -> None:
        backend = self.current_ps_backend()
        if backend not in _LOCAL_FAST_PATH_BACKENDS:
            raise RuntimeError(
                f"{api_name} requires local_shm or hierkv backend, but current backend is {backend}."
            )

    def set_ps_backend(self, backend: str) -> None:
        if not isinstance(backend, str) or not backend:
            raise ValueError("backend must be a non-empty string")
        self.ops.set_ps_backend(backend)

    def current_ps_backend(self) -> str:
        return str(self.ops.current_ps_backend())

    def is_shared_local_shm_table(self) -> bool:
        return self.current_ps_backend().lower() == "local_shm"

    def local_lookup_flat(self, name: str, ids: torch.Tensor) -> torch.Tensor:
        if name not in self._tensor_meta:
            raise RuntimeError(f"Tensor '{name}' has not been initialized.")
        self._require_local_shm_backend("local_lookup_flat")
        self._ensure_gpu_cache_table(name)
        meta = self._tensor_meta[name]
        embedding_dim = meta['shape'][1]
        ids = self._normalize_ids(ids, preserve_device=True, name=name)
        self._reject_gpu_cache_reserved_ids(ids)
        return self.ops.local_lookup_flat(ids, int(embedding_dim))

    def warmup_local_lookup_flat_cuda_region(self) -> bool:
        self._require_local_shm_backend("warmup_local_lookup_flat_cuda_region")
        warmup = getattr(self.ops, "warmup_local_lookup_flat_cuda_region", None)
        if not callable(warmup):
            return False
        return bool(warmup())

    def enable_gpu_cache(self, capacity: int, embedding_dim: int) -> bool:
        if not isinstance(capacity, int) or isinstance(capacity, bool):
            raise ValueError("capacity must be an integer")
        if not isinstance(embedding_dim, int) or isinstance(embedding_dim, bool):
            raise ValueError("embedding_dim must be an integer")
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        self._gpu_cache_enabled = bool(
            self.ops.enable_gpu_cache(int(capacity), int(embedding_dim))
        )
        return self._gpu_cache_enabled

    def is_gpu_cache_enabled(self) -> bool:
        return bool(self._gpu_cache_enabled)

    def disable_gpu_cache(self) -> None:
        self.ops.disable_gpu_cache()
        self._gpu_cache_enabled = False

    def clear_gpu_cache(self) -> None:
        self.ops.clear_gpu_cache()
        self._gpu_cache_clear_count += 1
        self._gpu_cache_table_name = None

    def prefill_gpu_cache(self, name: str, ids: torch.Tensor, values: torch.Tensor) -> None:
        if name not in self._tensor_meta:
            raise RuntimeError(f"Tensor '{name}' has not been initialized.")
        ids = self._normalize_ids(ids, preserve_device=True, name=name)
        if values.dim() != 2:
            raise ValueError("values must be a 2-dimensional tensor")
        if ids.size(0) != values.size(0):
            raise ValueError("ids and values must have the same number of rows")
        if ids.device.type == "cpu":
            self._reject_gpu_cache_reserved_ids(ids)
        self._ensure_gpu_cache_table(name)
        self.ops.prefill_gpu_cache(ids, values)

    def prefill_gpu_cache_no_evict(
        self, name: str, ids: torch.Tensor, values: torch.Tensor
    ) -> torch.Tensor:
        """Insert rows without evicting other cache entries.

        Returns a bool tensor aligned with ``ids``; true means the row is
        resident after this stream-ordered operation.
        """
        if name not in self._tensor_meta:
            raise RuntimeError(f"Tensor '{name}' has not been initialized.")
        ids = self._normalize_ids(ids, preserve_device=True, name=name)
        if values.dim() != 2:
            raise ValueError("values must be a 2-dimensional tensor")
        if ids.size(0) != values.size(0):
            raise ValueError("ids and values must have the same number of rows")
        if ids.device.type == "cpu":
            self._reject_gpu_cache_reserved_ids(ids)
        self._ensure_gpu_cache_table(name)
        return self.ops.prefill_gpu_cache_no_evict(ids, values)

    def contains_gpu_cache(self, keys: torch.Tensor) -> torch.Tensor:
        """Return a bool residency mask for fused keys.

        Encodes the active GPU-cache table tag like the prefill and hit-only
        lookup paths do; without it the probe would use a different key space
        than the rows that were inserted whenever the table tag is non-zero.
        """
        keys = self._normalize_ids(
            keys, preserve_device=True, name=self._gpu_cache_table_name
        )
        if not keys.is_contiguous():
            keys = keys.contiguous()
        return self.ops.contains_gpu_cache(keys)

    def invalidate_gpu_cache(self, name: str, ids: torch.Tensor) -> None:
        if name not in self._tensor_meta:
            raise RuntimeError(f"Tensor '{name}' has not been initialized.")
        self._ensure_gpu_cache_table(name)
        ids = self._normalize_ids(ids, preserve_device=True, name=name)
        if ids.device.type == "cpu":
            if torch.cuda.is_available():
                ids = ids.to(torch.device("cuda", torch.cuda.current_device()))
            else:
                raise RuntimeError("invalidate_gpu_cache requires CUDA ids")
        self.ops.invalidate_gpu_cache(ids)

    def invalidate_gpu_cache_with_mask(
        self, name: str, ids: torch.Tensor
    ) -> torch.Tensor:
        """Invalidate rows and return the authoritative removal mask."""
        if name not in self._tensor_meta:
            raise RuntimeError(f"Tensor '{name}' has not been initialized.")
        self._ensure_gpu_cache_table(name)
        ids = self._normalize_ids(ids, preserve_device=True, name=name)
        if ids.device.type == "cpu":
            if torch.cuda.is_available():
                ids = ids.to(torch.device("cuda", torch.cuda.current_device()))
            else:
                raise RuntimeError(
                    "invalidate_gpu_cache_with_mask requires CUDA ids"
                )
        return self.ops.invalidate_gpu_cache_with_mask(ids)

    def apply_sgd_update_gpu_cache(
        self,
        name: str,
        ids: torch.Tensor,
        grads: torch.Tensor,
        *,
        learning_rate: float,
    ) -> bool:
        if name not in self._tensor_meta:
            raise RuntimeError(f"Tensor '{name}' has not been initialized.")
        self._ensure_gpu_cache_table(name)
        ids = self._normalize_ids(ids, preserve_device=True, name=name)
        grads = self._normalize_grads(grads, preserve_device=True)
        if grads.dim() != 2:
            raise ValueError("grads must be a 2-dimensional tensor")
        if ids.size(0) != grads.size(0):
            raise ValueError("ids and grads must have the same number of rows")
        if ids.device.type == "cpu":
            self._reject_gpu_cache_reserved_ids(ids)
        return bool(self.ops.apply_sgd_update_gpu_cache(ids, grads, float(learning_rate)))

    def apply_sgd_update_gpu_cache_best_effort(
        self,
        name: str,
        ids: torch.Tensor,
        grads: torch.Tensor,
        *,
        learning_rate: float,
    ) -> None:
        """Best-effort in-place SGD on the GPU cache: value -= lr * grad on
        present keys only; missing keys silently skipped.  No Query, no
        missing report, no device synchronization."""
        if name not in self._tensor_meta:
            raise RuntimeError(f"Tensor '{name}' has not been initialized.")
        self._ensure_gpu_cache_table(name)
        # Must encode the table tag: the cache stores tagged keys, so an
        # untagged update would look up a disjoint key space and the
        # best-effort kernel would silently skip every row.
        ids = self._normalize_ids(ids, preserve_device=True, name=name)
        grads = self._normalize_grads(grads, preserve_device=True)
        if grads.dim() != 2:
            raise ValueError("grads must be a 2-dimensional tensor")
        if ids.size(0) != grads.size(0):
            raise ValueError("ids and grads must have the same number of rows")
        if ids.device.type == "cpu":
            self._reject_gpu_cache_reserved_ids(ids)
        self.ops.apply_sgd_update_gpu_cache_best_effort(
            ids, grads, float(learning_rate)
        )

    def set_gpu_cache_lookup_bypass_enabled(self, enabled: bool) -> None:
        self.ops.set_gpu_cache_lookup_bypass_enabled(bool(enabled))

    def is_gpu_cache_lookup_bypass_enabled(self) -> bool:
        return bool(self.ops.is_gpu_cache_lookup_bypass_enabled())

    def is_gpu_cache_lookup_bypassed(self) -> bool:
        return bool(self.ops.is_gpu_cache_lookup_bypassed())

    def reset_gpu_cache_bypass_state(self) -> None:
        self.ops.reset_gpu_cache_bypass_state()

    def _clear_gpu_cache_if_available(self) -> None:
        clear = getattr(self.ops, "clear_gpu_cache", None)
        if callable(clear):
            clear()
            self._gpu_cache_clear_count += 1
        self._gpu_cache_table_name = None

    def get_gpu_cache_clear_count(self) -> int:
        return int(self._gpu_cache_clear_count)

    def set_clear_gpu_cache_after_cpu_update(self, enabled: bool) -> None:
        self._clear_gpu_cache_after_cpu_update = bool(enabled)

    def set_local_update_flat_gpu_cache_write_through(self, enabled: bool) -> None:
        """Keep resident rows instead of evicting them after local flat updates.

        When enabled, ``local_update_flat`` applies the same
        ``value -= learning_rate * grad`` to resident cache rows that the
        server applies to the PS. It is only exact for a unique-key ``SGD``
        update on a single rank, where the cache row and the PS row start
        equal and receive the identical increment. Other optimizers,
        multi-rank deployments and remote updates must keep per-key
        invalidation, so the caller owns this decision.

        It also requires a single-threaded step: no cache fill may run between
        ``EmbUpdateCached`` and ``ApplySgdUpdateBestEffortGpuCache``, because a
        fill that reads the post-update PS row would then receive the same
        increment a second time. Continuous mode overlaps steps with background
        fills and must keep per-key invalidation. The same applies to lookahead
        prefetch: with ``prefetch_depth > 0`` and a non-``direct`` read mode, the
        prefilled rows are pre-update snapshots that replace resident rows, and
        write-through never invalidates them. Only ``read_mode == "direct"`` or
        ``prefetch_depth == 0`` is safe.
        """
        setter = getattr(
            self.ops, "set_local_update_flat_gpu_cache_write_through", None
        )
        if not callable(setter):
            if enabled:
                raise RuntimeError(
                    "local_update_flat GPU cache write-through requires a "
                    "lib_recstore_ops build with GPU cache support"
                )
            return
        setter(bool(enabled))

    def is_local_update_flat_gpu_cache_write_through(self) -> bool:
        getter = getattr(
            self.ops, "is_local_update_flat_gpu_cache_write_through", None
        )
        return bool(getter()) if callable(getter) else False

    def set_prefetch_table_name(self, name: str) -> None:
        if name not in self._tensor_meta:
            raise RuntimeError(f"Tensor '{name}' has not been initialized.")
        self._prefetch_table_name = name

    def _ensure_gpu_cache_table(self, name: str) -> None:
        if self._gpu_cache_table_name is None:
            self._gpu_cache_table_name = name
            return
        if self._gpu_cache_table_name != name:
            self._clear_gpu_cache_if_available()
            self._gpu_cache_table_name = name

    def gpu_cache_lookup_flat(self, keys: torch.Tensor, embedding_dim: int) -> torch.Tensor:
        """GPU-cache-accelerated flat lookup that works with any backend.

        Serves cache hits from the GPU cache; misses are fetched via the
        active backend (BRPC/GRPC/RDMA/local_shm) and filled back into the
        cache.  Returns a [num_keys, embedding_dim] float32 tensor on the
        same device as ``keys`` (CUDA when keys are CUDA).
        """
        keys = self._normalize_ids(
            keys, preserve_device=True, name=self._gpu_cache_table_name
        )
        if not keys.is_contiguous():
            keys = keys.contiguous()
        return self.ops.gpu_cache_lookup_flat(keys, int(embedding_dim))

    def gpu_cache_lookup_flat_no_evict(
        self, keys: torch.Tensor, embedding_dim: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Lookup rows and fill misses without evicting residents.

        Returns ``(values, resident_mask)``; the mask is authoritative C++
        residency state after the stream-ordered fill.
        """
        keys = self._normalize_ids(
            keys, preserve_device=True, name=self._gpu_cache_table_name
        )
        if not keys.is_contiguous():
            keys = keys.contiguous()
        return self.ops.gpu_cache_lookup_flat_no_evict(keys, int(embedding_dim))

    def get_gpu_cache_generation(self) -> int:
        """Return a generation that changes whenever the C++ cache is reset."""
        return int(self.ops.get_gpu_cache_generation())

    def get_gpu_cache_counters(self) -> tuple[int, int]:
        """Return ``(query_rows, missing_rows)`` since the last enable/reset."""
        counters = getattr(self.ops, "get_gpu_cache_counters", None)
        if not callable(counters):
            return (0, 0)
        rows, missing = counters()
        return int(rows), int(missing)

    def reset_gpu_cache_counters(self) -> None:
        reset = getattr(self.ops, "reset_gpu_cache_counters", None)
        if callable(reset):
            reset()

    def gpu_cache_lookup_flat_assuming_hits(
        self, keys: torch.Tensor, embedding_dim: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Cache-only lookup for a caller-verified all-hit key set.

        Unlike :meth:`gpu_cache_lookup_flat`, this path does not synchronize
        to materialize missing keys.  Returns ``(values, miss_mask)``; a true
        entry in the mask means that key was not resident when the kernel ran
        (residency can change between the caller's check and this call), so the
        caller must backfill it instead of using the corresponding row.
        """
        keys = self._normalize_ids(
            keys, preserve_device=True, name=self._gpu_cache_table_name
        )
        if not keys.is_contiguous():
            keys = keys.contiguous()
        return self.ops.gpu_cache_lookup_flat_assuming_hits(
            keys, int(embedding_dim)
        )

    def query_gpu_cache(self, keys: torch.Tensor, embedding_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Query GPU cache. Returns (values, missing_keys).

        values has shape [num_keys, embedding_dim] with zeros for misses.
        missing_keys is a CPU int64 tensor of keys not found in cache."""
        keys = self._normalize_ids(
            keys, preserve_device=True, name=self._gpu_cache_table_name
        )
        if not keys.is_contiguous():
            keys = keys.contiguous()
        result = self.ops.query_gpu_cache(keys, int(embedding_dim))
        return result[0], result[1]

    def update_gpu_cache(self, ids: torch.Tensor, values: torch.Tensor) -> None:
        """Update existing GPU cache entries with new values (no eviction)."""
        self._ensure_gpu_cache_table(self._gpu_cache_table_name or "")
        ids = self._normalize_ids(ids, preserve_device=True, name=self._gpu_cache_table_name)
        values = self._normalize_grads(values, preserve_device=True)
        self.ops.update_gpu_cache(ids, values)

    def emb_write_values(self, name: str, keys: torch.Tensor, values: torch.Tensor) -> None:
        """Write (set) embedding values directly to the PS for a subset of
        keys, with per-key GPU cache invalidation (no full cache clear).

        Used by the BagPipe eviction writeback path to push locally-updated
        cache values back to the PS without disturbing other cached entries.
        """
        if name not in self._tensor_meta:
            raise RuntimeError(f"Tensor '{name}' has not been initialized.")
        if keys.numel() == 0:
            return
        self._ensure_gpu_cache_table(name)
        ids = self._normalize_ids(keys, preserve_device=True, name=name)
        if ids.device.type == "cpu":
            if torch.cuda.is_available():
                ids = ids.to(torch.device("cuda", torch.cuda.current_device()))
            else:
                raise RuntimeError("emb_write_values requires CUDA ids")
        vals = self._normalize_grads(values, preserve_device=True)
        if vals.device.type == "cpu" and torch.cuda.is_available():
            vals = vals.to(ids.device)
        self.ops.emb_write_values(ids, vals)

    def local_update_flat(
        self,
        name: str,
        ids: torch.Tensor,
        grads: torch.Tensor,
        learning_rate: float = 0.0,
    ) -> None:
        if name not in self._tensor_meta:
            raise RuntimeError(f"Tensor '{name}' has not been initialized.")

        update_start = time.perf_counter()
        self._require_local_shm_backend("local_update_flat")
        self._ensure_gpu_cache_table(name)
        ids = self._normalize_ids(ids, preserve_device=True, name=name)
        if grads.dim() != 2:
            raise ValueError("grads must be a 2-dimensional tensor")
        if ids.size(0) != grads.size(0):
            raise ValueError("ids and grads must have the same number of rows")
        if ids.device.type == "cpu":
            self._reject_gpu_cache_reserved_ids(ids)
        self.ops.local_update_flat(name, ids, grads, float(learning_rate))
        if ids.device.type == "cpu":
            self._clear_gpu_cache_if_available()
        self._perf_add(
            "sparse_local_update_ms", (time.perf_counter() - update_start) * 1e3
        )
        # Native stage split of the same call: keys/grads CUDA staging,
        # pinned-buffer wait, and the shared-memory round trip.
        profile_getter = getattr(
            self.ops, "get_last_local_update_flat_profile", None
        )
        if callable(profile_getter):
            values = profile_getter()
            if isinstance(values, (list, tuple)) and len(values) >= 4:
                self._perf_add("local_update_cpp_total_ms", float(values[0]))
                self._perf_add("local_update_keys_stage_ms", float(values[1]))
                self._perf_add("local_update_grads_stage_ms", float(values[2]))
                self._perf_add("local_update_shm_call_ms", float(values[3]))
                if len(values) > 4:
                    self._perf_add("local_update_stage_wait_ms", float(values[4]))
                if len(values) > 9:
                    # Client half of the shared-memory round trip: slot acquire,
                    # queue enqueue + wake, status wait, and the server split
                    # reported back through the slot header.
                    self._perf_add("local_update_slot_acquire_ms", float(values[5]))
                    self._perf_add("local_update_copy_enqueue_ms", float(values[6]))
                    self._perf_add("local_update_wait_ms", float(values[7]))
                    self._perf_add(
                        "local_update_server_queue_wait_ms", float(values[8])
                    )
                    self._perf_add("local_update_server_backend_ms", float(values[9]))

    def push(self, name: str, ids: torch.Tensor, data: torch.Tensor):
        """Push data to KVServer.

        Note that, the push() is an non-blocking operation that will return immediately.

        Parameters
        ----------
        name : str
            data name
        id_tensor : tensor
            a vector storing the global data ID
        data_tensor : tensor
            a tensor with the same row size of data ID
        """
        if name not in self._tensor_meta:
            raise RuntimeError(f"Tensor '{name}' has not been initialized.")
        self.ops.emb_write(self._normalize_ids(ids, name=name), data)
        self._clear_gpu_cache_if_available()

    # ---- Prefetch APIs ----
    def prefetch(self, ids: torch.Tensor, name: Optional[str] = None) -> int:
        """Initiate an async prefetch for given ids. Returns a handle (int).

        The returned handle should be consumed soon (same batch) to avoid cache pressure.
        """
        table_name = name or self._prefetch_table_name
        ids = self._normalize_ids(ids, name=table_name)
        return int(self.ops.emb_prefetch(ids))

    def wait_and_get(self, prefetch_id: int, embedding_dim: int, device: torch.device = torch.device("cpu")) -> torch.Tensor:
        """Block until prefetch completes and return embeddings of shape [N, D]."""
        start_t = time.time()
        out = self.ops.emb_wait_result(int(prefetch_id), int(embedding_dim))
        end_t = time.time()
        
        start_us = int(start_t * 1e6)
        duration_us = (end_t - start_t) * 1e6
        report_metric("embread_stages", f"KVClient::wait_and_get|{start_us}", "duration_us", duration_us)
        
        if device.type == "cuda":
            out = out.to(device)
        return out

    def update(self, name: str, ids: torch.Tensor, grads: torch.Tensor):
        """
        Pushes gradients to update the given IDs of a named tensor via embupdate.
        Backend optimizers apply their own learning rate when consuming these grads.
        Callers should pass aggregated raw gradients unless they are intentionally
        targeting a backend path that expects pre-scaled values.
        """
        handle = self.update_async(name, ids, grads)
        self.wait(handle)

    def sparse_gradient_commit_async(self, name, ids, grads, *, session, step, rank,
                            world, lr, divisor):
        ids = self._normalize_ids(ids, preserve_device=True, name=name)
        return int(self.ops.sparse_gradient_commit_async(
            name, ids, grads, session, step, rank, world, lr, divisor))

    def sparse_owner_replace_async(self, name, ids, candidates, status, *,
                                   session, step, rank, world, lr):
        """Submit exact GPU-owner candidates; the native wait includes every PS ACK."""
        ids = self._normalize_ids(ids, name=name)
        return int(self.ops.sparse_owner_replace_async(
            name, ids, candidates, status, session, step, rank, world, lr))

    def sparse_owner_replace_close(self, name, *, session, step,
                                   rank, world, lr, abort=False):
        self.ops.sparse_owner_replace_close(name, session, step, rank, world, lr, abort)

    def sparse_gradient_commit_wait(self, handle):
        self.ops.sparse_gradient_commit_wait(int(handle))

    def sparse_gradient_commit_close(self, name, *, session, step, rank, world, dim,
                            lr, divisor, abort=False):
        self.ops.sparse_gradient_commit_close(
            name, session, step, rank, world, dim, lr, divisor, abort)

    def update_async(
        self,
        name: str,
        ids: torch.Tensor,
        grads: torch.Tensor,
        learning_rate: float = 0.0,
    ) -> int:
        """Submit an embedding update and return a handle for synchronization.

        CUDA ``ids`` are kept on the device while a native GPU cache is
        enabled, so the update invalidates only the updated keys instead of
        clearing the whole cache.

        ``learning_rate`` is forwarded to the server so it can reject updates
        whose client rate does not match the server optimizer. 0 means the
        caller does not advertise a rate.
        """
        if name not in self._tensor_meta:
            raise RuntimeError(f"Tensor '{name}' has not been initialized.")

        submit_start = time.perf_counter()
        # Keep CUDA ids only when a native GPU cache is resident. The C++ op
        # stages CPU keys for the transport but forwards the original tensor to
        # CacheActions, which then invalidates just these keys. CPU keys instead
        # take the full-cache clear path, and a clear rebuilds the cache
        # (cudaFree + cudaMalloc + stream sync) on every update step.
        preserve_ids_device = bool(self._gpu_cache_enabled) and ids.device.type == "cuda"
        ids = self._normalize_ids(
            ids, preserve_device=preserve_ids_device, name=name
        )
        ids_done = time.perf_counter()
        grads = self._normalize_grads(grads, preserve_device=preserve_ids_device)
        grads_done = time.perf_counter()

        handle = self._next_async_handle
        self._next_async_handle += 1
        # ponytail: soft-optional RDMA async; staged fallback if ops lack it
        submit = getattr(self.ops, "emb_update_async", None)
        if (
            hasattr(self.ops, "current_ps_backend")
            and self.ops.current_ps_backend() == "rdma"
            and callable(submit)
        ):
            backend_handle = int(submit(name, ids.clone(), grads, float(learning_rate)))
            self._pending_async_ops[handle] = ("rdma", backend_handle)
        else:
            self._pending_async_ops[handle] = (
                "staged",
                name,
                ids.clone(),
                grads.clone(),
                float(learning_rate),
            )
        ops_done = time.perf_counter()
        self._perf_add("sparse_ids_ms", (ids_done - submit_start) * 1e3)
        self._perf_add("sparse_grads_ms", (grads_done - ids_done) * 1e3)
        self._perf_add("sparse_ops_submit_ms", (ops_done - grads_done) * 1e3)
        return handle

    def wait(self, handle: int) -> None:
        """Wait for a queued async operation and apply it if still pending."""
        handle = int(handle)
        pending = self._pending_async_ops.get(handle)
        if pending is None:
            raise RuntimeError(f"Unknown async update handle: {handle}")
        if pending[0] == "rdma":
            self.ops.emb_update_wait(int(pending[1]))
            del self._pending_async_ops[handle]
            return
        _, name, ids, grads, learning_rate = pending
        self.ops.emb_update_table(name, ids, grads, learning_rate)
        del self._pending_async_ops[handle]

    def flush_async_updates(self) -> None:
        """Synchronously apply all queued async update operations."""
        for handle in list(self._pending_async_ops.keys()):
            self.wait(handle)

    @staticmethod
    def _checkpoint_metadata_json(metadata: Any) -> str:
        if isinstance(metadata, str):
            payload = metadata
        elif isinstance(metadata, dict):
            payload = json.dumps(metadata, sort_keys=True, separators=(",", ":"))
        else:
            raise TypeError("checkpoint metadata must be a JSON string or dict")
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError as error:
            raise ValueError("checkpoint metadata must be valid JSON") from error
        if (
            not isinstance(parsed, dict)
            or not isinstance(parsed.get("identity"), dict)
            or not isinstance(parsed.get("checkpoint_id"), str)
            or not parsed["checkpoint_id"]
        ):
            raise ValueError(
                "checkpoint metadata requires identity and non-empty checkpoint_id"
            )
        return payload

    def save_checkpoint(self, path: str, metadata: Any) -> None:
        """Save all RecStore shards after applying queued sparse updates."""
        checkpoint_path = os.fspath(path)
        if not checkpoint_path:
            raise ValueError("checkpoint path must be non-empty")
        self.flush_async_updates()
        payload = self._checkpoint_metadata_json(metadata)
        save = getattr(self.ops, "save_checkpoint", None)
        if not callable(save):
            raise RuntimeError(
                "save_checkpoint requires an ops library exposing save_checkpoint()."
            )
        if not bool(save(checkpoint_path, payload)):
            raise RuntimeError("RecStore checkpoint save failed")

    def load_checkpoint(self, path: str, metadata: Any) -> None:
        """Load all RecStore shards into a fresh, unmodified parameter server."""
        checkpoint_path = os.fspath(path)
        if not checkpoint_path:
            raise ValueError("checkpoint path must be non-empty")
        if self._pending_async_ops:
            raise RuntimeError("cannot load a checkpoint with pending sparse updates")
        payload = self._checkpoint_metadata_json(metadata)
        load = getattr(self.ops, "load_checkpoint", None)
        if not callable(load):
            raise RuntimeError(
                "load_checkpoint requires an ops library exposing load_checkpoint()."
            )
        if not bool(load(checkpoint_path, payload)):
            raise RuntimeError("RecStore checkpoint load failed")
        self._checkpoint_loaded = True
        self._clear_gpu_cache_if_available()

    def get_data_meta(self, name: str) -> Tuple[torch.dtype, Tuple[int, ...]]:
        """Get meta data (data_type, data_shape)"""
        if name not in self._tensor_meta:
            raise RuntimeError(f"Tensor '{name}' does not exist.")
        meta = self._tensor_meta[name]
        return meta['dtype'], meta['shape']
        # part_policy = self._part_policy[name]
        # return meta['dtype'], self._full_data_shape[name], part_policy

    def data_name_list(self) -> List[str]:
        """Get all the data name"""
        return list(self._tensor_meta.keys())

    def count_nonzero(self, name: str) -> int:
        """Count nonzero value by pull request from KVServers.

        Parameters
        ----------
        name : str
            data name

        Returns
        -------
        int
            the number of nonzero in this data.
        """
        raise NotImplementedError("count_nonzero is not implemented for the ops-based client.")

    def set_ps_config(self, host: str, port: int):
        """
        Dynamically configure the PS Client host and port.
        This forces re-initialization of the backend PS client.
        """
        print(f"[RecStoreClient] Setting PS config to {host}:{port}")
        self.ops.set_ps_config(host, int(port))

def get_kv_client() -> RecStoreClient:
    """
    Factory function to get the singleton instance of the RecStoreClient.
    """
    return RecStoreClient()
