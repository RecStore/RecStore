"""Contracts for fused lookup + reserve + initialize + insert."""

import numpy as np
import pytest

import _recstore_kv


DIM = 4


def _engine(path, threads=4):
    return _recstore_kv.LocalIndexedKV(
        capacity=1024,
        embedding_dim=DIM,
        index_type="DRAM_PET_HASH",
        value_path=str(path),
        allocator_capacity=32 << 20,
        num_threads=threads,
    )


def _seed(engine):
    ids = np.array([17, 91], dtype=np.int64)
    rows = np.array([3, 7], dtype=np.int64)
    values = np.stack(
        [np.arange(DIM, dtype=np.float32), np.arange(DIM, dtype=np.float32) + 100]
    )
    engine.bulk_insert_indexed(ids, rows, values)
    return ids, values


def _fused(engine, query, initializer):
    rows = np.full(query.size, -1, dtype=np.int64)
    values = np.full((query.size, DIM), np.nan, dtype=np.float32)
    missing = np.full(query.size, -9, dtype=np.int64)
    profile = engine.lookup_values_rows_init_missing_into_raw(
        query.ctypes.data,
        query.size,
        rows.ctypes.data,
        values.ctypes.data,
        missing.ctypes.data,
        initializer,
        True,
    )
    return rows, values, missing, profile


def test_partial_miss_initializes_and_publishes_rows(tmp_path):
    engine = _engine(tmp_path / "engine")
    _, seeded = _seed(engine)
    query = np.array([17, 42, 91, 43], dtype=np.int64)
    calls = []

    def initializer(count):
        calls.append(int(count))
        return (
            np.arange(count * DIM, dtype=np.float32).reshape(count, DIM)
            + np.float32(1000)
        )

    rows, values, missing, profile = _fused(engine, query, initializer)
    assert calls == [2]
    np.testing.assert_array_equal(missing[:2], [1, 3])
    np.testing.assert_array_equal(rows, [3, 8, 7, 9])
    np.testing.assert_array_equal(values[0], seeded[0])
    np.testing.assert_array_equal(values[2], seeded[1])
    np.testing.assert_array_equal(
        values[1], np.arange(DIM, dtype=np.float32) + np.float32(1000)
    )
    np.testing.assert_array_equal(
        values[3], np.arange(DIM, dtype=np.float32) + np.float32(1004)
    )
    assert profile["missing_rows"] == 2
    assert profile["initialized_rows"] == 2
    assert profile["fused_missing"] is True
    assert profile["init_ns"] >= 0
    assert profile["insert_ns"] >= 0
    assert engine.size() == 4
    assert engine.storage_stats()["stable_rows"] == 10

    # A second lookup must be a pure hit and preserve the inserted values.
    rows2, values2, missing2, profile2 = _fused(
        engine, query, lambda count: pytest.fail("initializer called for hits")
    )
    np.testing.assert_array_equal(rows2, rows)
    np.testing.assert_array_equal(values2, values)
    assert profile2["missing_rows"] == 0


def test_all_miss_uses_one_initializer_call(tmp_path):
    engine = _engine(tmp_path / "engine", threads=1)
    query = np.arange(1, 9, dtype=np.int64)
    calls = []

    def initializer(count):
        calls.append(int(count))
        return np.full((count, DIM), 0.25, dtype=np.float32)

    rows, values, missing, profile = _fused(engine, query, initializer)
    assert calls == [query.size]
    np.testing.assert_array_equal(rows, np.arange(query.size, dtype=np.int64))
    np.testing.assert_array_equal(
        values, np.full((query.size, DIM), 0.25, dtype=np.float32)
    )
    np.testing.assert_array_equal(missing, np.arange(query.size, dtype=np.int64))
    assert profile["missing_rows"] == query.size
    assert engine.size() == query.size


def test_duplicate_missing_ids_are_rejected(tmp_path):
    engine = _engine(tmp_path / "engine")
    query = np.array([42, 42], dtype=np.int64)
    rows = np.full(query.size, -1, dtype=np.int64)
    values = np.zeros((query.size, DIM), dtype=np.float32)
    missing = np.full(query.size, -9, dtype=np.int64)
    with pytest.raises(ValueError, match="duplicate missing key"):
        engine.lookup_values_rows_init_missing_into_raw(
            query.ctypes.data,
            query.size,
            rows.ctypes.data,
            values.ctypes.data,
            missing.ctypes.data,
            lambda count: np.zeros((count, DIM), dtype=np.float32),
            True,
        )
    assert engine.size() == 0
    assert engine.storage_stats()["stable_rows"] == 0
