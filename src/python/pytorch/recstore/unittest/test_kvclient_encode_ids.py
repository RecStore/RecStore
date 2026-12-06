import os
import unittest
from unittest import mock

import torch

from ..KVClient import RecStoreClient, _KEY_TAG_SHIFT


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


if __name__ == "__main__":
    unittest.main()
