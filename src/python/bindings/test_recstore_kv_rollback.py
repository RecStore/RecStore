"""Failure rollback contracts for fused missing-row initialization."""

import numpy as np
import pytest

import _recstore_kv

DIM = 4


def _engine(path):
    return _recstore_kv.LocalIndexedKV(
        capacity=8,
        embedding_dim=DIM,
        index_type="DRAM_PET_HASH",
        value_path=str(path),
        allocator_capacity=4 << 20,
        num_threads=1,
    )


def _lookup(engine, ids, initializer, release_gil=True):
    ids = np.ascontiguousarray(ids, dtype=np.int64)
    rows = np.full(ids.size, -1, dtype=np.int64)
    values = np.full((ids.size, DIM), np.nan, dtype=np.float32)
    missing = np.full(ids.size, -1, dtype=np.int64)
    profile = engine.lookup_values_rows_init_missing_into_raw(
        ids.ctypes.data,
        ids.size,
        rows.ctypes.data,
        values.ctypes.data,
        missing.ctypes.data,
        initializer,
        release_gil,
    )
    return rows, values, missing, profile


def test_initializer_failure_rolls_back_reserved_rows(tmp_path):
    engine = _engine(tmp_path / "engine")
    ids = np.array([42], dtype=np.int64)

    def fail(_count):
        raise RuntimeError("initializer failed")

    with pytest.raises(RuntimeError, match="initializer failed"):
        _lookup(engine, ids, fail)

    stats = engine.storage_stats()
    assert stats["stable_rows"] == 1
    assert stats["free_rows"] == 1
    assert engine.size() == 0

    rows, values, missing, profile = _lookup(
        engine,
        ids,
        lambda count: np.zeros((count, DIM), dtype=np.float32),
    )
    assert int(rows[0]) == 0
    assert int(missing[0]) == 0
    assert profile["missing_rows"] == 1
    np.testing.assert_array_equal(values, np.zeros((1, DIM), dtype=np.float32))
    assert engine.size() == 1
    assert engine.storage_stats()["free_rows"] == 0


def test_partial_allocation_failure_preserves_capacity(tmp_path):
    engine = _engine(tmp_path / "engine")

    def zeros(count):
        return np.zeros((count, DIM), dtype=np.float32)

    with pytest.raises(RuntimeError, match="capacity exceeded"):
        _lookup(engine, np.arange(9), zeros)
    assert engine.size() == 0
    rows, *_ = _lookup(engine, np.arange(8), zeros)
    np.testing.assert_array_equal(np.sort(rows), np.arange(8))


@pytest.mark.parametrize("write", ["put_indexed", "bulk_insert_indexed"])
def test_explicit_reuse_removes_row_from_free_list(tmp_path, write):
    engine = _engine(tmp_path / "engine")
    assert engine.worker_policy()["index_prefetch"] == 16
    insert = getattr(engine, write)
    values = np.zeros((1, DIM), dtype=np.float32)
    insert(np.array([11]), np.array([0]), values)
    insert(np.array([11]), np.array([1]), values)
    assert engine.storage_stats()["free_rows"] == 1
    insert(np.array([22]), np.array([0]), values)
    assert engine.storage_stats()["free_rows"] == 0
    rows, *_ = _lookup(engine, [11, 22, 33], lambda count: values)
    np.testing.assert_array_equal(rows, [1, 0, 2])


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("release_gil", [True, False])
def test_callback_write_survives_rollback(tmp_path, fail, release_gil):
    engine = _engine(tmp_path / "engine")
    ids = np.array([42], dtype=np.int64)
    values = np.ones((1, DIM), dtype=np.float32)

    def write_during_init(count):
        engine.put_indexed(ids, np.array([1]), values)
        if fail:
            raise RuntimeError("initializer failed")
        return np.zeros((count, DIM), dtype=np.float32)

    with pytest.raises(RuntimeError, match="initializer failed|already inserted"):
        _lookup(engine, ids, write_during_init, release_gil)
    rows, live, found = engine.lookup_indexed(ids, False)
    assert found[0] and rows[0] == 1
    np.testing.assert_array_equal(live, values)
    assert engine.storage_stats()["free_rows"] == 1
