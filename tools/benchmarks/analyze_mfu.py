#!/usr/bin/env python3
"""Compute DLRM MFU from rs_demo per-step stage CSVs.

MFU = per-step model FLOPs / (GPU peak FLOPs * step time).

Two variants are reported per CSV:
- mfu_e2e_pct: steady-state step_total_ms (warmup steps excluded), step time
  is the max across ranks;
- mfu_compute_pct: dense forward + backward stage time (dense_graph_ms when
  present), also max across ranks.

Multi-rank aggregation follows the benchmark convention: total per-step FLOPs
= per-rank analytic DLRM FLOPs * world size; step time = max across ranks.
Device name and compute precision are read from the stage CSV columns
(device_name / compute_precision) when present, with CLI overrides for older
CSVs. Run config defaults to run_config.json in the CSV's directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_zoo.rs_demo.runtime.mfu import (  # noqa: E402
    DEFAULT_NUM_SPARSE_FEATURES,
    DENSE_IN_FEATURES,
    dlrm_step_flops,
    peak_flops_tflops,
)

_DEFAULT_DENSE_LAYERS = "512,256,128"
_DEFAULT_OVER_LAYERS = "1024,1024,512,256,1"
_DEFAULT_EMBEDDING_DIM = 128


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def resolve_config(csv_path: Path, config_path: str | None) -> dict[str, Any]:
    if config_path:
        path = Path(config_path)
    else:
        path = csv_path.parent / "run_config.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _step_wall_ms(row: dict[str, Any]) -> float | None:
    for key in (
        "step_total_ms",
        "step_end_to_end_ms",
        "step_wall_ms",
        "host_step_enqueue_wall_ms",
    ):
        value = _to_float(row.get(key))
        if value is not None:
            return value
    return None


def _compute_stage_ms(row: dict[str, Any]) -> float | None:
    graph = _to_float(row.get("dense_graph_ms"))
    if graph is not None:
        return graph
    fwd = _to_float(row.get("dense_fwd_ms"))
    bwd = _to_float(row.get("backward_ms"))
    if fwd is None or bwd is None:
        return None
    return fwd + bwd


def _first_text(rows: list[dict[str, Any]], key: str) -> str | None:
    for row in rows:
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


def _resolve_world_size(
    config: dict[str, Any],
    rows: list[dict[str, Any]],
    override: int | None,
) -> int:
    if override:
        return int(override)
    nnodes = config.get("nnodes")
    nproc = config.get("nproc_per_node", config.get("nproc"))
    if nnodes is not None and nproc is not None:
        return max(1, int(nnodes) * int(nproc))
    row_world = [
        int(value)
        for value in (_to_float(row.get("world_size")) for row in rows)
        if value is not None and value > 0
    ]
    if row_world:
        return max(row_world)
    ranks = {
        int(value)
        for value in (_to_float(row.get("rank")) for row in rows)
        if value is not None
    }
    return len(ranks) or 1


def analyze_csv(
    csv_path: Path,
    *,
    config: dict[str, Any] | None = None,
    device_name: str | None = None,
    precision: str | None = None,
    peak_tflops: float | None = None,
    num_sparse_features: int | None = None,
    interaction_arch: str = "bmm",
    world_size: int | None = None,
    dense_in_features: int = DENSE_IN_FEATURES,
) -> dict[str, Any]:
    rows = load_rows(csv_path)
    if not rows:
        raise ValueError(f"no rows found in {csv_path}")
    config = config or {}

    resolved_device = device_name or _first_text(rows, "device_name")
    resolved_precision = precision or _first_text(rows, "compute_precision")
    resolved_peak = peak_tflops
    if resolved_peak is None:
        resolved_peak = peak_flops_tflops(resolved_device, resolved_precision)

    resolved_world_size = _resolve_world_size(config, rows, world_size)
    dense_layers = config.get("dense_arch_layer_sizes", _DEFAULT_DENSE_LAYERS)
    over_layers = config.get("over_arch_layer_sizes", _DEFAULT_OVER_LAYERS)
    embedding_dim = int(config.get("embedding_dim", _DEFAULT_EMBEDDING_DIM))
    sparse_features = (
        int(num_sparse_features)
        if num_sparse_features is not None
        else DEFAULT_NUM_SPARSE_FEATURES
    )
    config_warmup = int(config.get("warmup_steps", 0) or 0)
    fallback_batch_size = int(config.get("batch_size", 0) or 0)

    steps: dict[int, dict[int, dict[str, Any]]] = {}
    for row in rows:
        step_value = _to_float(row.get("step"))
        if step_value is None:
            continue
        rank_value = _to_float(row.get("rank"))
        rank = int(rank_value) if rank_value is not None else 0
        steps.setdefault(int(step_value), {})[rank] = row

    has_warmup_column = any(
        _to_float(row.get("warmup_excluded")) is not None for row in rows
    )

    e2e_mfus: list[float] = []
    compute_mfus: list[float] = []
    e2e_ms_values: list[float] = []
    compute_ms_values: list[float] = []
    per_rank_flops = 0.0
    per_rank_batch = fallback_batch_size

    for step in sorted(steps):
        rank_rows = list(steps[step].values())
        if has_warmup_column:
            if any(_to_float(row.get("warmup_excluded")) == 1.0 for row in rank_rows):
                continue
        elif step < config_warmup:
            continue

        batch_sizes = [
            value
            for value in (_to_float(row.get("batch_size")) for row in rank_rows)
            if value is not None and value > 0
        ]
        if batch_sizes:
            per_rank_batch = max(batch_sizes)
        if per_rank_batch <= 0:
            raise ValueError(f"missing batch_size in {csv_path} at step {step}")

        per_rank_flops = dlrm_step_flops(
            batch_size=per_rank_batch,
            dense_arch_layer_sizes=dense_layers,
            over_arch_layer_sizes=over_layers,
            embedding_dim=embedding_dim,
            num_sparse_features=sparse_features,
            dense_in_features=dense_in_features,
            interaction_arch=interaction_arch,
        )
        total_flops = per_rank_flops * resolved_world_size

        step_ms = [
            value
            for value in (_step_wall_ms(row) for row in rank_rows)
            if value is not None and value > 0
        ]
        if step_ms:
            worst_step_ms = max(step_ms)
            e2e_ms_values.append(worst_step_ms)
            if resolved_peak:
                e2e_mfus.append(
                    total_flops
                    / (
                        resolved_world_size
                        * resolved_peak
                        * 1e12
                        * (worst_step_ms / 1000.0)
                    )
                    * 100.0
                )

        compute_ms = [
            value
            for value in (_compute_stage_ms(row) for row in rank_rows)
            if value is not None and value > 0
        ]
        if compute_ms:
            worst_compute_ms = max(compute_ms)
            compute_ms_values.append(worst_compute_ms)
            if resolved_peak:
                compute_mfus.append(
                    total_flops
                    / (
                        resolved_world_size
                        * resolved_peak
                        * 1e12
                        * (worst_compute_ms / 1000.0)
                    )
                    * 100.0
                )

    if not e2e_ms_values:
        raise ValueError(f"no steady-state rows found in {csv_path}")

    return {
        "csv": str(csv_path),
        "backend": _first_text(rows, "backend") or "",
        "device_name": resolved_device or "",
        "precision": resolved_precision or "",
        "peak_tflops": resolved_peak if resolved_peak is not None else "",
        "world_size": resolved_world_size,
        "batch_size_per_rank": int(per_rank_batch),
        "steps_measured": len(e2e_ms_values),
        "flops_per_rank_step_tflops": per_rank_flops / 1e12,
        "total_flops_step_tflops": per_rank_flops * resolved_world_size / 1e12,
        "e2e_step_ms": round(statistics.fmean(e2e_ms_values), 3),
        "dense_compute_ms": (
            round(statistics.fmean(compute_ms_values), 3)
            if compute_ms_values
            else ""
        ),
        "mfu_e2e_pct": statistics.fmean(e2e_mfus) if e2e_mfus else "",
        "mfu_compute_pct": statistics.fmean(compute_mfus) if compute_mfus else "",
    }


def _format_record(record: dict[str, Any]) -> str:
    return (
        f"{record['csv']}: backend={record['backend']} "
        f"device={record['device_name']} precision={record['precision']} "
        f"world_size={record['world_size']} "
        f"steps={record['steps_measured']} "
        f"e2e_step_ms={record['e2e_step_ms']} "
        f"dense_compute_ms={record['dense_compute_ms']} "
        f"MFU_e2e={_format_pct(record['mfu_e2e_pct'])} "
        f"MFU_compute={_format_pct(record['mfu_compute_pct'])}"
    )


def _format_pct(value: Any) -> str:
    return f"{value:.4f}%" if isinstance(value, (int, float)) else "n/a"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+", type=Path, help="rs_demo per-step CSV file(s)")
    parser.add_argument(
        "--config",
        default=None,
        help="RunConfig JSON; defaults to <csv dir>/run_config.json when present",
    )
    parser.add_argument("--device-name", default=None, help="Override GPU device name")
    parser.add_argument(
        "--precision",
        default=None,
        help="Override compute precision (fp32, tf32, bf16, fp16)",
    )
    parser.add_argument(
        "--peak-tflops",
        type=float,
        default=None,
        help="Override per-GPU dense peak TFLOPS",
    )
    parser.add_argument(
        "--num-sparse-features",
        type=int,
        default=None,
        help=f"Number of sparse features (default {DEFAULT_NUM_SPARSE_FEATURES})",
    )
    parser.add_argument(
        "--interaction-arch",
        choices=("bmm", "pairwise"),
        default="bmm",
        help="Interaction FLOPs model matching the implementation used",
    )
    parser.add_argument(
        "--world-size",
        type=int,
        default=None,
        help="Override world size (defaults to run config or CSV ranks)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional CSV path for the per-run MFU summary",
    )
    args = parser.parse_args(argv)

    records = []
    for csv_path in args.csv:
        config = resolve_config(csv_path, args.config)
        record = analyze_csv(
            csv_path,
            config=config,
            device_name=args.device_name,
            precision=args.precision,
            peak_tflops=args.peak_tflops,
            num_sparse_features=args.num_sparse_features,
            interaction_arch=args.interaction_arch,
            world_size=args.world_size,
        )
        if record["peak_tflops"] == "":
            print(
                f"[mfu] no peak FLOPs for device={record['device_name']!r} "
                f"precision={record['precision']!r}; "
                "pass --device-name/--precision or --peak-tflops",
                file=sys.stderr,
            )
        print(_format_record(record))
        records.append(record)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(records[0].keys())
        with args.out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
