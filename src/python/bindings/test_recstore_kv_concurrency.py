"""Concurrency contracts for the local indexed KV binding."""

import threading
import time

import numpy as np

import _recstore_kv

DIM = 8


def _engine(path, capacity=1_000_000, threads=8):
    return _recstore_kv.LocalIndexedKV(
        capacity=capacity,
        embedding_dim=DIM,
        index_type="DRAM_PET_HASH",
        value_path=str(path),
        allocator_capacity=256 << 20,
        num_threads=threads,
    )


def _join(threads, timeout):
    deadline = time.monotonic() + timeout
    for thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))
    alive = [thread.name for thread in threads if thread.is_alive()]
    assert not alive, f"threads did not finish: {alive}"


def test_bulk_insert_and_size_do_not_deadlock(tmp_path):
    engine = _engine(tmp_path / "engine")
    rows = 1_000_000
    ids = np.arange(rows, dtype=np.int64)
    indices = np.arange(rows, dtype=np.int64)
    values = np.zeros((rows, DIM), dtype=np.float32)
    errors = []
    started = threading.Event()

    def writer():
        started.set()
        try:
            engine.bulk_insert_indexed(ids, indices, values, True)
        except BaseException as exc:
            errors.append(exc)

    def observer():
        started.wait()
        try:
            while writer_thread.is_alive():
                engine.size()
        except BaseException as exc:
            errors.append(exc)

    writer_thread = threading.Thread(target=writer, name="bulk-writer")
    observer_thread = threading.Thread(target=observer, name="size-observer")
    writer_thread.start()
    observer_thread.start()
    _join([writer_thread, observer_thread], timeout=20)
    assert not errors, errors
    assert engine.size() == rows


def test_prefetch_lookup_and_adamw_do_not_deadlock(tmp_path):
    engine = _engine(tmp_path / "engine")
    engine.bulk_insert_indexed(
        np.array([42], dtype=np.int64),
        np.array([0], dtype=np.int64),
        np.zeros((1, DIM), dtype=np.float32),
    )
    rows = 1_000_000
    ids = np.arange(1, rows + 1, dtype=np.int64)
    stable_rows = np.empty(rows, dtype=np.int64)
    values = np.empty((rows, DIM), dtype=np.float32)
    missing_positions = np.empty(rows, dtype=np.int64)
    errors = []
    started = threading.Event()

    def prefetch():
        started.set()
        try:
            engine.lookup_values_rows_init_missing_into_raw(
                ids.ctypes.data,
                rows,
                stable_rows.ctypes.data,
                values.ctypes.data,
                missing_positions.ctypes.data,
                lambda count: np.zeros((count, DIM), dtype=np.float32),
                True,
            )
        except BaseException as exc:
            errors.append(exc)

    def optimizer():
        started.wait()
        try:
            engine.adamw_tf_update_indexed(
                np.array([42], dtype=np.int64),
                np.ones((1, DIM), dtype=np.float32),
                0.01,
                0.9,
                0.98,
                1e-8,
                0.0,
                True,
            )
        except BaseException as exc:
            errors.append(exc)

    prefetch_thread = threading.Thread(target=prefetch, name="prefetch")
    optimizer_thread = threading.Thread(target=optimizer, name="optimizer")
    prefetch_thread.start()
    optimizer_thread.start()
    _join([prefetch_thread, optimizer_thread], timeout=20)
    assert not errors, errors
    assert engine.size() == rows
