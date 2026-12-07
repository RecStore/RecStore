import os
import unittest
from unittest import mock

import torch

from ..KVClient import RecStoreClient, _KEY_TAG_SHIFT, _MAX_KEY_ID


class _FixedTagOps:
    """Minimal backend stub that returns one tag for every table."""

    def __init__(self, tag: int):
        self.tag = tag
        self.init_calls = []

    def init_embedding_table(
        self, name, num_embeddings, embedding_dim, table_id=0
    ) -> int:
        self.init_calls.append((name, int(table_id)))
        return int(self.tag)


class TestEncodeIds(unittest.TestCase):
    def setUp(self) -> None:
        RecStoreClient._instance = None
        self.client = RecStoreClient()
        self.client._tensor_meta["t1"] = {
            "tag": 1,
            "shape": (8, 4),
            "dtype": torch.float32,
        }

    def tearDown(self) -> None:
        RecStoreClient._instance = None

    def test_cpu_encodes_untagged_ids_and_is_idempotent(self) -> None:
        ids = torch.tensor([0, 1, 3], dtype=torch.int64)

        encoded = self.client._encode_ids("t1", ids)
        self.assertTrue(
            torch.equal(
                encoded >> _KEY_TAG_SHIFT,
                torch.ones(3, dtype=torch.int64),
            )
        )

        encoded_again = self.client._encode_ids("t1", encoded)
        self.assertIs(encoded_again, encoded)
        self.assertTrue(torch.equal(encoded_again, encoded))

    def test_cpu_rejects_foreign_tag(self) -> None:
        foreign = torch.tensor(
            [(2 << _KEY_TAG_SHIFT) | 1], dtype=torch.int64
        )
        with self.assertRaisesRegex(RuntimeError, "already carry tag"):
            self.client._encode_ids("t1", foreign)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_default_path_needs_no_gpu_to_cpu_readback(self) -> None:
        ids = torch.tensor([0, 1, 3], dtype=torch.int64, device="cuda")
        with mock.patch.object(
            torch.Tensor,
            "item",
            side_effect=AssertionError("hot path must not read a scalar to host"),
        ):
            encoded = self.client._encode_ids("t1", ids)
            encoded_again = self.client._encode_ids("t1", encoded)

        self.assertTrue(
            torch.equal(
                encoded.cpu() >> _KEY_TAG_SHIFT,
                torch.ones(3, dtype=torch.int64),
            )
        )
        self.assertTrue(torch.equal(encoded_again, encoded))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_validation_env_restores_strict_checks(self) -> None:
        ids = torch.tensor([0, 1, 3], dtype=torch.int64, device="cuda")
        foreign = torch.tensor(
            [(2 << _KEY_TAG_SHIFT) | 1], dtype=torch.int64, device="cuda"
        )
        with mock.patch.dict(
            os.environ, {"RECSTORE_VALIDATE_KEY_TAGS": "1"}
        ):
            encoded = self.client._encode_ids("t1", ids)
            self.assertTrue(
                torch.equal(
                    encoded.cpu() >> _KEY_TAG_SHIFT,
                    torch.ones(3, dtype=torch.int64),
                )
            )
            with self.assertRaisesRegex(RuntimeError, "already carry tag"):
                self.client._encode_ids("t1", foreign)

    def test_registration_rejects_tag_outside_eight_bit_space(self) -> None:
        self.client.ops = _FixedTagOps(tag=1 << 8)
        with self.assertRaisesRegex(ValueError, "8-bit key tag range"):
            self.client.init_embedding_table("late", 8, 4)
        self.assertNotIn("late", self.client._tensor_meta)

        self.client.ops = _FixedTagOps(tag=-1)
        with self.assertRaisesRegex(RuntimeError, "Failed to initialize"):
            self.client.register_tensor_meta(
                "late", (8, 4), torch.float32, initialize_backend=True
            )

    def test_registration_rejects_table_ids_outside_tag_space(self) -> None:
        ops = _FixedTagOps(tag=0)
        self.client.ops = ops
        with self.assertRaisesRegex(ValueError, "table_id must be in"):
            self.client.init_embedding_table("t2", 8, 4, table_id=1 << 8)
        with self.assertRaisesRegex(ValueError, "backend_table_id"):
            self.client.register_tensor_meta(
                "t2",
                (8, 4),
                torch.float32,
                initialize_backend=True,
                backend_table_id=1 << 8,
            )
        self.assertEqual(ops.init_calls, [])

    def test_registration_rejects_distinct_tables_sharing_a_tag(self) -> None:
        self.client.ops = _FixedTagOps(tag=7)
        self.client.register_tensor_meta(
            "a", (8, 4), torch.float32, initialize_backend=True
        )
        with self.assertRaisesRegex(ValueError, "alias across tables"):
            self.client.register_tensor_meta(
                "b", (8, 4), torch.float32, initialize_backend=True
            )
        self.assertEqual(
            self.client.get_embedding_table_namespace("a"), (0, 7)
        )
        self.assertNotIn("b", self.client._tensor_meta)

    def test_multi_table_cpu_rejects_raw_ids_outside_56_bit_space(self) -> None:
        self.client._tensor_meta["t0"] = {
            "tag": 0,
            "shape": (8, 4),
            "dtype": torch.float32,
        }
        for ids in (
            torch.tensor([1 << _KEY_TAG_SHIFT], dtype=torch.int64),
            torch.tensor([-1], dtype=torch.int64),
            torch.tensor([(2 << _KEY_TAG_SHIFT) | 5], dtype=torch.int64),
        ):
            with self.subTest(ids=ids.tolist()):
                with self.assertRaisesRegex(ValueError, "56-bit key space"):
                    self.client._encode_ids("t0", ids)

    def test_single_table_tag_zero_cpu_keeps_legacy_64_bit_keys(self) -> None:
        self.client._tensor_meta.clear()
        self.client._tensor_meta["t0"] = {
            "tag": 0,
            "shape": (8, 4),
            "dtype": torch.float32,
        }
        ids = torch.tensor(
            [-1, 1 << _KEY_TAG_SHIFT, (3 << _KEY_TAG_SHIFT) | 7],
            dtype=torch.int64,
        )

        encoded = self.client._encode_ids("t0", ids)

        self.assertIs(encoded, ids)
        self.assertTrue(torch.equal(encoded, ids))

    def test_single_table_tag_zero_env_rejects_out_of_range_ids(self) -> None:
        self.client._tensor_meta.clear()
        self.client._tensor_meta["t0"] = {
            "tag": 0,
            "shape": (8, 4),
            "dtype": torch.float32,
        }
        ids = torch.tensor([1 << _KEY_TAG_SHIFT], dtype=torch.int64)
        with mock.patch.dict(
            os.environ, {"RECSTORE_VALIDATE_KEY_TAGS": "1"}
        ):
            with self.assertRaisesRegex(ValueError, "56-bit key space"):
                self.client._encode_ids("t0", ids)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_single_table_tag_zero_cuda_stays_readback_free(self) -> None:
        self.client._tensor_meta.clear()
        self.client._tensor_meta["t0"] = {
            "tag": 0,
            "shape": (8, 4),
            "dtype": torch.float32,
        }
        ids = torch.tensor(
            [-1, 1 << _KEY_TAG_SHIFT], dtype=torch.int64, device="cuda"
        )
        with mock.patch.object(
            torch.Tensor,
            "item",
            side_effect=AssertionError("untagged encoding must not read a scalar"),
        ):
            self.assertIs(self.client._encode_ids("t0", ids), ids)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_single_table_tag_zero_cuda_env_rejects_out_of_range_ids(self) -> None:
        self.client._tensor_meta.clear()
        self.client._tensor_meta["t0"] = {
            "tag": 0,
            "shape": (8, 4),
            "dtype": torch.float32,
        }
        ids = torch.tensor([1 << _KEY_TAG_SHIFT], dtype=torch.int64, device="cuda")
        with mock.patch.dict(
            os.environ, {"RECSTORE_VALIDATE_KEY_TAGS": "1"}
        ):
            with self.assertRaisesRegex(ValueError, "56-bit key space"):
                self.client._encode_ids("t0", ids)

    def _register_tagged_table(self, name: str, tag: int) -> None:
        self.client._tensor_meta[name] = {
            "tag": tag,
            "shape": (8, 4),
            "dtype": torch.float32,
        }

    def _assert_tagged_encoding(
        self, name: str, tag: int, ids: torch.Tensor
    ) -> None:
        encoded = self.client._encode_ids(name, ids)
        self.assertEqual(encoded.dtype, torch.int64)
        self.assertTrue(
            torch.equal(
                encoded.bitwise_right_shift(_KEY_TAG_SHIFT).bitwise_and(0xFF).cpu(),
                torch.full_like(ids.cpu(), tag),
            )
        )
        self.assertTrue(
            torch.equal(encoded.bitwise_and(_MAX_KEY_ID).cpu(), ids.cpu())
        )
        encoded_again = self.client._encode_ids(name, encoded)
        self.assertTrue(torch.equal(encoded_again.cpu(), encoded.cpu()))

    def test_cpu_encodes_high_tags_without_int64_overflow(self) -> None:
        ids = torch.tensor([0, 1, 3, _MAX_KEY_ID], dtype=torch.int64)
        for tag in (128, 200, 255):
            with self.subTest(tag=tag):
                self._register_tagged_table("high", tag)
                self._assert_tagged_encoding("high", tag, ids)

    def test_cpu_every_tag_keeps_its_unsigned_bit_pattern(self) -> None:
        ids = torch.tensor([0, 1, _MAX_KEY_ID], dtype=torch.int64)
        for tag in range(1, 256):
            with self.subTest(tag=tag):
                self._register_tagged_table("high", tag)
                self._assert_tagged_encoding("high", tag, ids)

    def test_cpu_high_tag_rejects_foreign_tags(self) -> None:
        self._register_tagged_table("high", 128)
        with self.assertRaisesRegex(RuntimeError, "already carry tag"):
            self.client._encode_ids(
                "high", torch.tensor([(1 << _KEY_TAG_SHIFT) | 7], dtype=torch.int64)
            )
        self._register_tagged_table("high", 255)
        with self.assertRaisesRegex(RuntimeError, "already carry tag"):
            self.client._encode_ids(
                "high",
                torch.tensor([(-(1 << 63)) | 7], dtype=torch.int64),
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_high_tags_encode_without_readback_or_overflow(self) -> None:
        ids = torch.tensor([0, 1, 3, _MAX_KEY_ID], dtype=torch.int64, device="cuda")
        for tag in (128, 255):
            with self.subTest(tag=tag):
                self._register_tagged_table("high", tag)
                with mock.patch.object(
                    torch.Tensor,
                    "item",
                    side_effect=AssertionError("hot path must not read a scalar"),
                ):
                    self._assert_tagged_encoding("high", tag, ids)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_high_tag_validation_env_rejects_foreign_tags(self) -> None:
        foreign = torch.tensor(
            [(1 << _KEY_TAG_SHIFT) | 1], dtype=torch.int64, device="cuda"
        )
        self._register_tagged_table("high", 128)
        with mock.patch.dict(
            os.environ, {"RECSTORE_VALIDATE_KEY_TAGS": "1"}
        ):
            self._assert_tagged_encoding(
                "high", 128, torch.tensor([0, 1, 3], dtype=torch.int64, device="cuda")
            )
            with self.assertRaisesRegex(RuntimeError, "already carry tag"):
                self.client._encode_ids("high", foreign)

        self._register_tagged_table("high", 255)
        tagged_128 = torch.tensor(
            [(-(1 << 63)) | 1], dtype=torch.int64, device="cuda"
        )
        with mock.patch.dict(
            os.environ, {"RECSTORE_VALIDATE_KEY_TAGS": "1"}
        ):
            with self.assertRaisesRegex(RuntimeError, "already carry tag"):
                self.client._encode_ids("high", tagged_128)

    def test_init_data_rejects_rows_outside_56_bit_space(self) -> None:
        self.client.ops = _FixedTagOps(tag=0)
        with self.assertRaisesRegex(ValueError, "56-bit raw row space"):
            self.client.init_data(
                "dense",
                (4, 2),
                torch.float32,
                base_offset=(1 << _KEY_TAG_SHIFT) - 2,
            )
        with self.assertRaisesRegex(ValueError, "56-bit raw row space"):
            self.client.init_data("dense", (4, 2), torch.float32, base_offset=-1)
        self.assertNotIn("dense", self.client._tensor_meta)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_multi_table_cuda_untagged_table_stays_readback_free(self) -> None:
        self.client._tensor_meta["t0"] = {
            "tag": 0,
            "shape": (8, 4),
            "dtype": torch.float32,
        }
        ids = torch.tensor([0, 1, 3], dtype=torch.int64, device="cuda")
        with mock.patch.object(
            torch.Tensor,
            "item",
            side_effect=AssertionError("untagged encoding must not read a scalar"),
        ):
            self.assertIs(self.client._encode_ids("t0", ids), ids)


if __name__ == "__main__":
    unittest.main()
