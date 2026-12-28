# KV binding layering

This document defines the responsibility boundary of the in-process KV binding and explains how to add engines, indexes, or value stores without touching the Python adapter.

## Goal

The KV binding only performs type conversion at the framework boundary. It owns neither table semantics nor storage semantics. New performance work belongs in `BaseKV`, `Index`, `ValueStore`, or `IndexedEmbeddingTable`, not in `src/python/bindings`.

## Layers

```text
Python / numpy / torch
        |
  src/python/bindings          pybind11, GIL, numpy <-> raw pointers, exception translation
        |
  IndexedEmbeddingTable        stable row ids, row layout, missing rows, SGD/AdamW, checkpoints
        |
  BaseKV / KVEngineComposite   key -> bytes, direct rows, range reads, bulk publish
        |
  Index / ValueStore / IO      concrete indexes, DRAM/SSD/tiered, allocators, IO backends
```

Dependencies point downward only. `BaseKV` must not know the embedding row format, and the binding must not know row-id allocation, optimizer slots, or checkpoint file layout.

## Responsibilities

| Layer | Owns | Does not own |
|-------|------|--------------|
| `src/python/bindings` | pybind11 class registration, numpy argument validation, GIL release, profile dicts | row allocation, missing-row policy, optimizer math, checkpoint format |
| `src/storage/embedding_table` | `[int64 row_id \| float embedding]` row layout, stable row ids, free lists, missing rows, SGD/AdamW, checkpoints | Python types, concrete index/value stores |
| `src/storage/kv_engine` | `BaseKV` generic KV semantics, engine factory, `BulkLoadFixedRows` | embedding row meaning |
| `src/storage/index` / `value_store` / `io_backend` | indexes, value stores, allocators, and IO | training semantics |

## Configuration injection

`LocalIndexedKV` keeps the original parameter-based constructor and also accepts a full KV engine configuration directly:

```python
import json
import _recstore_kv

config = {
    "engine_type": "KVEngineComposite",
    "capacity": 1_000_000,
    "index": {"type": "DRAM_PET_HASH", "prefetch_distance": 1},
    "value": {
        "type": "DRAM_VALUE_STORE",
        "path": "/dev/shm/recstore_kv/value",
        "default_value_size_hint": _recstore_kv.indexed_row_bytes(dim),
        "dram_allocator": {
            "type": "CONCURRENT_SLAB_MEMORY_POOL",
            "capacity_bytes": 512_000_000,
        },
    },
}

table = _recstore_kv.LocalIndexedKV(
    json.dumps(config),
    capacity=1_000_000,
    embedding_dim=dim,
    num_threads=8,
)
```

`default_value_size_hint` must equal `_recstore_kv.indexed_row_bytes(embedding_dim)`. A mismatch fails at construction time, so rows are never read or written with the wrong width. If `capacity` appears both in the config and as a parameter, the two must agree.

## Adding a backend

When adding an index, value store, or engine:

1. Register the implementation in the corresponding factory.
2. Implement the generic `BaseKV` interface. Implement `BulkLoadFixedRows` for bulk writes; the default returns `false` and callers surface the error.
3. Build the engine with `base::BuildKVEngine(config)`.
4. Run `test_indexed_embedding_table` to confirm table semantics do not depend on the concrete engine.

Neither `IndexedEmbeddingTable` nor `src/python/bindings` needs changes. Unless the addition is itself a framework-adaptation capability, for example a new dtype or a new Python API, the binding diff should be zero.

## Generic interface

`BaseKV` keeps only row-agnostic capabilities:

- `BatchGetDirectFixedRows`: returns read-only row views sized by `row_bytes`.
- `BatchGetFlatRange` / `BatchGetFlatRangeWithMissing`: reads a range and reports missing rows.
- `BulkLoadFixedRows`: publishes fixed-width rows the caller has already packed.
- `ApplySgdUpdateFlatRange`: applies SGD over a row range.

The former `BatchGetIndexedFlat` and `BulkLoadIndexedFloatRange` are removed. They baked the `int64 row_id + floats` layout into `BaseKV` and were the main source of coupling between the binding and the storage layer.

## Tests

```bash
# Table core: DRAM-index parameterized, covers lookup, missing, SGD, AdamW, and checkpoints.
ctest -R test_indexed_embedding_table -VV

# Generic direct-row read contract.
ctest -R test_indexed_flat_read -VV

# Python adapter layer and configuration injection.
ctest -R 'recstore_kv_binding_' -VV

# Pre-existing KV engine contracts.
ctest -R 'test_kvengine$|test_kvengine_checkpoint' -VV
```

## Compatibility

The current native build targets Linux x86-64 with SSE4.2, GNU-compatible linking and libiberty. The extension links a private static glog built without gflags. Hidden no-op constructors for the engine's integer and double flag registrations depend on the gflags C++ ABI. Check those symbols when changing the toolchain or gflags version.

On glibc systems where a late import exhausts static TLS, start Python with the extension in `LD_PRELOAD`, as the binding tests do. The loader hook removes entries whose filenames contain `_recstore_kv` so child processes inherit only the other preloads.

For DRAM PET Hash, `index_prefetch` defaults to 16. Set it to 0 to disable prefetching on the configurable batch read and write paths.

`_recstore_kv.LocalKV` remains as a compatibility entry point for raw key-to-value access, but new code should use `LocalIndexedKV`. The latter is the only supported path with stable row ids, missing-row allocation, sparse optimizers, and checkpoint semantics.
