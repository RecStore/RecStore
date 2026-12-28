from __future__ import annotations

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from model_zoo.rs_demo import cli
from model_zoo.rs_demo.runtime import mfu
from model_zoo.rs_demo.runtime.worker_common import merge_rank_outputs
from tools.benchmarks import analyze_mfu


class TestMfuFlops(unittest.TestCase):
    def test_dlrm_step_flops_counts_mlp_and_bmm_interaction(self) -> None:
        flops = mfu.dlrm_step_flops(
            batch_size=5,
            dense_arch_layer_sizes="8",
            over_arch_layer_sizes=[4, 1],
            embedding_dim=4,
            num_sparse_features=2,
            dense_in_features=4,
            interaction_arch="bmm",
        )
        # dense: 2*4*8=64; interaction bmm: 2*3*3*4=72;
        # over: in=4+3*2/2=7 -> 2*7*4 + 2*4*1 = 64; forward=200; *3*5
        self.assertEqual(flops, 3000.0)

    def test_pairwise_interaction_is_smaller_than_bmm(self) -> None:
        bmm = mfu.interaction_forward_flops_per_sample(2, 4, arch="bmm")
        pairwise = mfu.interaction_forward_flops_per_sample(2, 4, arch="pairwise")
        self.assertEqual(bmm, 72.0)
        self.assertEqual(pairwise, 24.0)
        with self.assertRaises(ValueError):
            mfu.interaction_forward_flops_per_sample(2, 4, arch="bogus")

    def test_peak_flops_lookup(self) -> None:
        self.assertEqual(mfu.peak_flops_tflops("NVIDIA A100-PCIE-40GB", "fp32"), 19.5)
        self.assertEqual(mfu.peak_flops_tflops("NVIDIA A100-PCIE-40GB", "bfloat16"), 312.0)
        self.assertEqual(mfu.peak_flops_tflops("NVIDIA H100 PCIe", "bf16"), 756.0)
        self.assertEqual(mfu.peak_flops_tflops("NVIDIA H100 80GB HBM3", "tf32"), 495.0)
        self.assertIsNone(mfu.peak_flops_tflops("NVIDIA V100", "bf16"))
        self.assertIsNone(mfu.peak_flops_tflops("Unknown GPU", "fp32"))
        self.assertIsNone(mfu.peak_flops_tflops(None, "fp32"))

    def test_precision_mode_reads_param_dtype_and_tf32_flag(self) -> None:
        module = torch.nn.Linear(2, 2)
        self.assertEqual(mfu.precision_mode(torch, module), "fp32")
        module.to(torch.bfloat16)
        self.assertEqual(mfu.precision_mode(torch, module), "bf16")

        class _Matmul:
            allow_tf32 = True

        class _Cuda:
            matmul = _Matmul()

        class _Backends:
            cuda = _Cuda()

        class _FakeTorch:
            bfloat16 = torch.bfloat16
            float16 = torch.float16
            backends = _Backends()

        self.assertEqual(
            mfu.precision_mode(_FakeTorch, torch.nn.Linear(2, 2)), "tf32"
        )

    def test_run_mfu_metadata_cpu(self) -> None:
        metadata = mfu.run_mfu_metadata(
            torch, torch.device("cpu"), torch.nn.Linear(2, 2)
        )
        self.assertEqual(
            metadata, {"device_name": "cpu", "compute_precision": "fp32"}
        )

    def test_device_name_uses_cuda_device_name(self) -> None:
        fake_torch = mock.MagicMock()
        fake_torch.cuda.get_device_name.return_value = "NVIDIA A100-PCIE-40GB"
        device = mock.Mock()
        device.type = "cuda"
        self.assertEqual(
            mfu.device_name(fake_torch, device), "NVIDIA A100-PCIE-40GB"
        )
        fake_torch.cuda.get_device_name.assert_called_once_with(device)


class TestAnalyzeMfu(unittest.TestCase):
    def _write_csv(self, path: Path, rows: list[dict[str, object]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    def test_analyze_csv_excludes_warmup_and_takes_worst_rank(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "recstore_main.csv"
            base = {
                "backend": "recstore",
                "batch_size": 10,
                "device_name": "NVIDIA A100-PCIE-40GB",
                "compute_precision": "fp32",
            }
            rows = [
                {**base, "rank": 0, "step": 0, "warmup_excluded": 1,
                 "step_total_ms": 500.0, "dense_fwd_ms": 400.0, "backward_ms": 100.0},
                {**base, "rank": 0, "step": 1, "warmup_excluded": 0,
                 "step_total_ms": 100.0, "dense_fwd_ms": 40.0, "backward_ms": 60.0},
                {**base, "rank": 1, "step": 1, "warmup_excluded": 0,
                 "step_total_ms": 120.0, "dense_fwd_ms": 50.0, "backward_ms": 60.0},
                {**base, "rank": 0, "step": 2, "warmup_excluded": 0,
                 "step_total_ms": 80.0, "dense_fwd_ms": 30.0, "backward_ms": 40.0},
                {**base, "rank": 1, "step": 2, "warmup_excluded": 0,
                 "step_total_ms": 90.0, "dense_fwd_ms": 35.0, "backward_ms": 45.0},
            ]
            self._write_csv(csv_path, rows)
            config = {
                "nnodes": 1,
                "nproc_per_node": 2,
                "batch_size": 10,
                "dense_arch_layer_sizes": "8",
                "over_arch_layer_sizes": "4,1",
                "embedding_dim": 4,
                "warmup_steps": 5,
            }
            record = analyze_mfu.analyze_csv(
                csv_path,
                config=config,
                num_sparse_features=2,
                dense_in_features=4,
                interaction_arch="bmm",
            )

        per_rank_flops = mfu.dlrm_step_flops(
            batch_size=10,
            dense_arch_layer_sizes="8",
            over_arch_layer_sizes="4,1",
            embedding_dim=4,
            num_sparse_features=2,
            dense_in_features=4,
            interaction_arch="bmm",
        )
        total_flops = per_rank_flops * 2
        peak = 19.5
        expected_e2e = (
            total_flops / (2 * peak * 1e12 * 0.120) * 100.0
            + total_flops / (2 * peak * 1e12 * 0.090) * 100.0
        ) / 2
        expected_compute = (
            total_flops / (2 * peak * 1e12 * 0.110) * 100.0
            + total_flops / (2 * peak * 1e12 * 0.080) * 100.0
        ) / 2
        self.assertEqual(record["steps_measured"], 2)
        self.assertEqual(record["world_size"], 2)
        self.assertEqual(record["batch_size_per_rank"], 10)
        self.assertEqual(record["e2e_step_ms"], 105.0)
        self.assertEqual(record["dense_compute_ms"], 95.0)
        self.assertAlmostEqual(record["mfu_e2e_pct"], expected_e2e)
        self.assertAlmostEqual(record["mfu_compute_pct"], expected_compute)

    def test_analyze_csv_uses_config_file_defaults_and_cli_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            csv_path = root / "torchrec_main.csv"
            rows = [
                {"backend": "torchrec", "rank": 0, "step": 0, "batch_size": 10,
                 "warmup_excluded": 0, "step_total_ms": 100.0,
                 "dense_fwd_ms": 40.0, "backward_ms": 60.0, "world_size": 1},
                {"backend": "torchrec", "rank": 0, "step": 1, "batch_size": 10,
                 "warmup_excluded": 1, "step_total_ms": 1000.0,
                 "dense_fwd_ms": 400.0, "backward_ms": 600.0, "world_size": 1},
            ]
            self._write_csv(csv_path, rows)
            (root / "run_config.json").write_text(
                '{"nnodes": 1, "nproc_per_node": 1, "batch_size": 10, '
                '"dense_arch_layer_sizes": "8", "over_arch_layer_sizes": "4,1", '
                '"embedding_dim": 4, "warmup_steps": 5}',
                encoding="utf-8",
            )
            config = analyze_mfu.resolve_config(csv_path, None)
            record = analyze_mfu.analyze_csv(
                csv_path,
                config=config,
                device_name="NVIDIA A100-PCIE-40GB",
                precision="fp32",
                num_sparse_features=2,
                dense_in_features=4,
            )
        self.assertEqual(record["steps_measured"], 1)
        self.assertEqual(record["device_name"], "NVIDIA A100-PCIE-40GB")
        self.assertEqual(record["precision"], "fp32")
        self.assertEqual(record["peak_tflops"], 19.5)
        self.assertNotEqual(record["mfu_e2e_pct"], "")

    def test_analyze_csv_without_peak_leaves_mfu_blank(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "main.csv"
            self._write_csv(
                csv_path,
                [
                    {"backend": "torchrec", "rank": 0, "step": 0, "batch_size": 10,
                     "warmup_excluded": 0, "step_total_ms": 100.0,
                     "dense_fwd_ms": 40.0, "backward_ms": 60.0},
                ],
            )
            record = analyze_mfu.analyze_csv(
                csv_path,
                config={
                    "dense_arch_layer_sizes": "8",
                    "over_arch_layer_sizes": "4,1",
                    "embedding_dim": 4,
                },
                num_sparse_features=2,
                dense_in_features=4,
            )
        self.assertEqual(record["peak_tflops"], "")
        self.assertEqual(record["mfu_e2e_pct"], "")
        self.assertEqual(record["mfu_compute_pct"], "")

    def test_analyze_csv_uses_dense_graph_and_config_warmup_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "main.csv"
            self._write_csv(
                csv_path,
                [
                    {"backend": "recstore", "rank": 0, "step": 0, "batch_size": 10,
                     "step_total_ms": 1000.0, "dense_fwd_ms": 100.0,
                     "backward_ms": 100.0, "dense_graph_ms": 500.0},
                    {"backend": "recstore", "rank": 0, "step": 1, "batch_size": 10,
                     "step_total_ms": 80.0, "dense_fwd_ms": 100.0,
                     "backward_ms": 100.0, "dense_graph_ms": 20.0},
                ],
            )
            record = analyze_mfu.analyze_csv(
                csv_path,
                config={
                    "nnodes": 1,
                    "nproc_per_node": 1,
                    "dense_arch_layer_sizes": "8",
                    "over_arch_layer_sizes": "4,1",
                    "embedding_dim": 4,
                    "warmup_steps": 1,
                },
                num_sparse_features=2,
                dense_in_features=4,
            )
        self.assertEqual(record["steps_measured"], 1)
        self.assertEqual(record["e2e_step_ms"], 80.0)
        self.assertEqual(record["dense_compute_ms"], 20.0)

    def test_merge_rank_outputs_preserves_mfu_metadata_for_analysis(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            path0 = root / "rank0.csv"
            path1 = root / "rank1.csv"
            base = {
                "backend": "torchrec",
                "batch_size": 10,
                "warmup_excluded": 0,
                "device_name": "NVIDIA A100-PCIE-40GB",
                "compute_precision": "fp32",
                "step": 1,
                "dense_fwd_ms": 40.0,
                "backward_ms": 60.0,
            }
            self._write_csv(
                path0,
                [{**base, "rank": 0, "step_total_ms": 100.0}],
            )
            self._write_csv(
                path1,
                [{**base, "rank": 1, "step_total_ms": 120.0, "dense_fwd_ms": 50.0}],
            )
            merged_path = root / "merged.csv"
            merged_rows = merge_rank_outputs([path0, path1], merged_path)
            self.assertEqual(
                merged_rows[0]["device_name"], "NVIDIA A100-PCIE-40GB"
            )
            self.assertEqual(merged_rows[0]["compute_precision"], "fp32")
            record = analyze_mfu.analyze_csv(
                merged_path,
                config={
                    "nnodes": 1,
                    "nproc_per_node": 2,
                    "dense_arch_layer_sizes": "8",
                    "over_arch_layer_sizes": "4,1",
                    "embedding_dim": 4,
                },
                num_sparse_features=2,
                dense_in_features=4,
            )
        self.assertEqual(record["world_size"], 2)
        self.assertEqual(record["steps_measured"], 1)
        self.assertEqual(record["e2e_step_ms"], 120.0)
        self.assertEqual(record["dense_compute_ms"], 110.0)
        self.assertEqual(record["device_name"], "NVIDIA A100-PCIE-40GB")
        self.assertEqual(record["precision"], "fp32")

    def test_main_writes_summary_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            csv_path = root / "main.csv"
            self._write_csv(
                csv_path,
                [
                    {"backend": "torchrec", "rank": 0, "step": 0, "batch_size": 10,
                     "warmup_excluded": 0, "step_total_ms": 100.0,
                     "dense_fwd_ms": 40.0, "backward_ms": 60.0},
                ],
            )
            config_path = root / "run_config.json"
            config_path.write_text(
                '{"nnodes": 1, "nproc_per_node": 1, '
                '"dense_arch_layer_sizes": "8", '
                '"over_arch_layer_sizes": "4,1", "embedding_dim": 4}',
                encoding="utf-8",
            )
            out_path = root / "mfu.csv"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = analyze_mfu.main(
                    [
                        str(csv_path),
                        "--config",
                        str(config_path),
                        "--device-name",
                        "NVIDIA A100-PCIE-40GB",
                        "--precision",
                        "fp32",
                        "--num-sparse-features",
                        "2",
                        "--out",
                        str(out_path),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn("MFU_e2e=", stdout.getvalue())
            self.assertTrue(out_path.exists())
            with out_path.open("r", encoding="utf-8") as f:
                summary_rows = list(csv.DictReader(f))
            self.assertEqual(len(summary_rows), 1)
            self.assertEqual(summary_rows[0]["device_name"], "NVIDIA A100-PCIE-40GB")
            self.assertEqual(summary_rows[0]["precision"], "fp32")
            self.assertNotEqual(summary_rows[0]["mfu_e2e_pct"], "")

    def test_cli_persists_run_config_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_id = "mfu-config"

            class _FakeRunner:
                def run(self, repo_root, cfg):
                    return {"backend": "torchrec", "rows": []}

            with mock.patch.object(cli, "build_runner", return_value=_FakeRunner()):
                rc = cli.main(
                    [
                        "--backend",
                        "torchrec",
                        "--steps",
                        "1",
                        "--no-start-server",
                        "--output-root",
                        tmpdir,
                        "--run-id",
                        run_id,
                    ]
                )
            self.assertEqual(rc, 0)
            config_path = Path(tmpdir) / "outputs" / run_id / "run_config.json"
            self.assertTrue(config_path.exists())
            config = json.loads(config_path.read_text(encoding="utf-8"))
            self.assertEqual(config["dense_arch_layer_sizes"], "512,256,128")
            self.assertEqual(config["embedding_dim"], 128)


if __name__ == "__main__":
    unittest.main()
