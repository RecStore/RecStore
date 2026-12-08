from __future__ import annotations

import unittest

import numpy as np
import torch

from ..sharded_client import (
    ShardedRecstoreClient,
    _city_hash64_of_uint64,
    _city_hash64_uint64_array,
)


UINT64_MAX = (1 << 64) - 1
INT64_MAX = (1 << 63) - 1
INT64_MIN = -(1 << 63)


def _reference_group_indices(
    client: ShardedRecstoreClient, keys: torch.Tensor
) -> list[tuple[int, torch.Tensor]]:
    shard_to_indices: dict[int, list[int]] = {}
    shard_order: list[int] = []
    for idx, key in enumerate(keys.tolist()):
        shard = client._shard_for_key(int(key))
        if shard not in shard_to_indices:
            shard_to_indices[shard] = []
            shard_order.append(shard)
        shard_to_indices[shard].append(idx)
    return [
        (shard, torch.tensor(shard_to_indices[shard], dtype=torch.long))
        for shard in shard_order
    ]


def _make_client(hash_method: str, num_shards: int) -> ShardedRecstoreClient:
    client = object.__new__(ShardedRecstoreClient)
    client._hash_method = hash_method
    client._num_shards = num_shards
    return client


class TestVectorizedCityHash64(unittest.TestCase):
    def test_edge_values_match_cityhash_library(self) -> None:
        keys = np.array(
            [
                0,
                1,
                2,
                255,
                256,
                (1 << 32) - 1,
                1 << 32,
                (1 << 56) - 1,
                1 << 56,
                INT64_MAX,
                1 << 63,
                UINT64_MAX - 1,
                UINT64_MAX,
                0x0123456789ABCDEF,
                0xFEDCBA9876543210,
            ],
            dtype=np.uint64,
        )
        expected = np.array(
            [_city_hash64_of_uint64(int(key)) for key in keys], dtype=np.uint64
        )
        actual = _city_hash64_uint64_array(keys)
        self.assertEqual(actual.dtype, np.uint64)
        np.testing.assert_array_equal(actual, expected)

    def test_tagged_keys_match_cityhash_library(self) -> None:
        bases = np.array([0, 1, 17, (1 << 32) + 7, (1 << 56) - 1], dtype=np.uint64)
        for tag in (0, 1, 2, 127, 255):
            keys = bases | np.uint64(tag << 56)
            expected = np.array(
                [_city_hash64_of_uint64(int(key)) for key in keys], dtype=np.uint64
            )
            np.testing.assert_array_equal(
                _city_hash64_uint64_array(keys), expected, err_msg=f"tag={tag}"
            )

    def test_negative_signed_keys_match_cityhash_library(self) -> None:
        keys_i64 = np.array(
            [INT64_MIN, INT64_MIN + 1, -2, -1, 0, 1, INT64_MAX], dtype=np.int64
        )
        expected = np.array(
            [_city_hash64_of_uint64(int(key)) for key in keys_i64], dtype=np.uint64
        )
        actual = _city_hash64_uint64_array(keys_i64.view(np.uint64))
        np.testing.assert_array_equal(actual, expected)

    def test_random_keys_match_cityhash_library(self) -> None:
        rng = np.random.default_rng(20261206)
        keys_u64 = rng.integers(0, 1 << 64, size=10_000, dtype=np.uint64)
        expected = np.array(
            [_city_hash64_of_uint64(int(key)) for key in keys_u64], dtype=np.uint64
        )
        np.testing.assert_array_equal(
            _city_hash64_uint64_array(keys_u64), expected
        )

        keys_i64 = rng.integers(
            INT64_MIN, INT64_MAX, size=10_000, dtype=np.int64, endpoint=True
        )
        expected_i64 = np.array(
            [_city_hash64_of_uint64(int(key)) for key in keys_i64], dtype=np.uint64
        )
        np.testing.assert_array_equal(
            _city_hash64_uint64_array(keys_i64.view(np.uint64)), expected_i64
        )


class TestGroupIndicesParity(unittest.TestCase):
    def _assert_same_groups(
        self,
        actual: list[tuple[int, torch.Tensor]],
        expected: list[tuple[int, torch.Tensor]],
    ) -> None:
        self.assertEqual([shard for shard, _ in actual], [shard for shard, _ in expected])
        self.assertEqual(len(actual), len(expected))
        for (actual_shard, actual_idx), (expected_shard, expected_idx) in zip(
            actual, expected
        ):
            self.assertEqual(actual_shard, expected_shard)
            self.assertEqual(actual_idx.dtype, torch.long)
            self.assertEqual(expected_idx.dtype, torch.long)
            self.assertTrue(torch.equal(actual_idx, expected_idx))

    def _cases(self) -> list[tuple[str, torch.Tensor]]:
        rng = np.random.default_rng(424242)
        random_keys = rng.integers(
            INT64_MIN, INT64_MAX, size=5_000, dtype=np.int64, endpoint=True
        )
        tagged = (rng.integers(0, 1 << 56, size=2_000, dtype=np.int64)) | (
            rng.integers(0, 255, size=2_000, dtype=np.int64) << 56
        )
        return [
            ("empty", torch.empty(0, dtype=torch.int64)),
            ("single", torch.tensor([42], dtype=torch.int64)),
            ("duplicates", torch.tensor([7, 7, 7, 1, 1, 7, 2, 2, 9], dtype=torch.int64)),
            (
                "negative",
                torch.tensor([-1, -2, -3, 0, 1, 2, 3, -4, -5, -8], dtype=torch.int64),
            ),
            (
                "extremes",
                torch.tensor(
                    [INT64_MIN, INT64_MAX, -1, 0, 1, 1 << 32, -(1 << 32)],
                    dtype=torch.int64,
                ),
            ),
            ("tagged", torch.from_numpy(tagged.astype(np.int64))),
            ("random", torch.from_numpy(random_keys)),
        ]

    def test_group_indices_matches_reference(self) -> None:
        for hash_method in ("city_hash", "simple_mod"):
            for num_shards in (1, 2, 4, 8, 16):
                client = _make_client(hash_method, num_shards)
                for name, keys in self._cases():
                    with self.subTest(
                        method=hash_method, shards=num_shards, case=name
                    ):
                        self._assert_same_groups(
                            client._group_indices(keys),
                            _reference_group_indices(client, keys),
                        )

    def test_group_indices_matches_reference_on_cuda(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA is not available")
        rng = np.random.default_rng(777)
        keys_cpu = torch.from_numpy(
            rng.integers(
                INT64_MIN, INT64_MAX, size=2_000, dtype=np.int64, endpoint=True
            )
        )
        keys_cuda = keys_cpu.to("cuda")
        for hash_method in ("city_hash", "simple_mod"):
            for num_shards in (1, 4, 8):
                client = _make_client(hash_method, num_shards)
                with self.subTest(method=hash_method, shards=num_shards):
                    actual = client._group_indices(keys_cuda)
                    expected = _reference_group_indices(client, keys_cpu)
                    self._assert_same_groups(actual, expected)
                    for _, index_tensor in actual:
                        self.assertEqual(index_tensor.device.type, "cpu")

    def test_group_indices_preserves_uint64_semantics(self) -> None:
        rng = np.random.default_rng(31337)
        random_u64 = rng.integers(0, 1 << 64, size=1_000, dtype=np.uint64)
        values = np.concatenate(
            [
                np.array(
                    [
                        0,
                        1,
                        2,
                        INT64_MAX,
                        1 << 63,
                        UINT64_MAX - 1,
                        UINT64_MAX,
                        1 << 32,
                        (1 << 32) + 1,
                    ],
                    dtype=np.uint64,
                ),
                random_u64,
            ]
        )
        keys = torch.from_numpy(values)
        self.assertEqual(keys.dtype, torch.uint64)
        for hash_method in ("city_hash", "simple_mod"):
            for num_shards in (3, 4, 5, 7, 8):
                client = _make_client(hash_method, num_shards)
                with self.subTest(method=hash_method, shards=num_shards):
                    self._assert_same_groups(
                        client._group_indices(keys),
                        _reference_group_indices(client, keys),
                    )

    def test_group_ids_by_shard_matches_reference(self) -> None:
        for hash_method in ("city_hash", "simple_mod"):
            for num_shards in (1, 4, 8):
                client = _make_client(hash_method, num_shards)
                for name, keys in self._cases():
                    with self.subTest(
                        method=hash_method, shards=num_shards, case=name
                    ):
                        expected_groups = _reference_group_indices(client, keys)
                        actual = client._group_ids_by_shard(keys)
                        self.assertEqual(
                            [shard for shard, _, _ in actual],
                            [shard for shard, _ in expected_groups],
                        )
                        for (shard, index_tensor, shard_keys), (
                            expected_shard,
                            expected_index,
                        ) in zip(actual, expected_groups):
                            self.assertEqual(shard, expected_shard)
                            self.assertTrue(torch.equal(index_tensor, expected_index))
                            self.assertEqual(index_tensor.dtype, torch.long)
                            self.assertTrue(
                                torch.equal(
                                    shard_keys, keys.index_select(0, expected_index)
                                )
                            )

    def test_group_ids_by_shard_keeps_cuda_keys(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA is not available")
        client = _make_client("city_hash", 4)
        keys_cpu = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.int64)
        grouped = client._group_ids_by_shard(keys_cpu.to("cuda"), keep_key_device=True)
        expected = _reference_group_indices(client, keys_cpu)
        self.assertEqual([shard for shard, _, _ in grouped], [s for s, _ in expected])
        for (_, index_tensor, shard_keys), (_, expected_index) in zip(
            grouped, expected
        ):
            self.assertEqual(shard_keys.device.type, "cuda")
            self.assertEqual(index_tensor.device.type, "cpu")
            self.assertTrue(
                torch.equal(shard_keys.cpu(), keys_cpu.index_select(0, expected_index))
            )


if __name__ == "__main__":
    unittest.main()
