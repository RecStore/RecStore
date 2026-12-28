"""Analytic DLRM FLOPs and MFU helpers for rs_demo benchmarks."""

from __future__ import annotations

from typing import Any, Sequence

# DLRM dense input width (13 Criteo continuous features); hardcoded in
# model_zoo/rs_demo/models/dlrm.py build_dense_module.
DENSE_IN_FEATURES = 13
DEFAULT_NUM_SPARSE_FEATURES = 26

# Per-GPU dense peak throughput (TFLOPS, sparsity excluded) from NVIDIA
# datasheets. Matching is case-insensitive substring; more specific entries
# (for example "h100 pcie") must come before generic ones ("h100").
_PEAK_TFLOPS: tuple[tuple[str, dict[str, float]], ...] = (
    ("h100 pcie", {"fp32": 51.0, "tf32": 378.0, "bf16": 756.0, "fp16": 756.0}),
    ("h100", {"fp32": 67.0, "tf32": 495.0, "bf16": 989.0, "fp16": 989.0}),
    ("h200", {"fp32": 67.0, "tf32": 495.0, "bf16": 989.0, "fp16": 989.0}),
    ("h800", {"fp32": 67.0, "tf32": 495.0, "bf16": 989.0, "fp16": 989.0}),
    ("a100", {"fp32": 19.5, "tf32": 156.0, "bf16": 312.0, "fp16": 312.0}),
    ("a800", {"fp32": 19.5, "tf32": 156.0, "bf16": 312.0, "fp16": 312.0}),
    ("l40s", {"fp32": 91.6, "tf32": 366.0, "bf16": 733.0, "fp16": 733.0}),
    ("a40", {"fp32": 37.4, "tf32": 74.9, "bf16": 149.7, "fp16": 149.7}),
    ("a10", {"fp32": 31.2, "tf32": 62.5, "bf16": 125.0, "fp16": 125.0}),
    ("v100", {"fp32": 15.7, "fp16": 125.0}),
)

_PRECISION_ALIASES = {
    "fp32": "fp32",
    "float32": "fp32",
    "float": "fp32",
    "tf32": "tf32",
    "bf16": "bf16",
    "bfloat16": "bf16",
    "fp16": "fp16",
    "float16": "fp16",
    "half": "fp16",
}


def normalize_precision(value: str | None) -> str | None:
    if not value:
        return None
    return _PRECISION_ALIASES.get(str(value).strip().lower())


def peak_flops_tflops(device_name: str | None, precision: str | None) -> float | None:
    """Return per-GPU dense peak TFLOPS for a device name and precision."""
    if not device_name or not precision:
        return None
    mode = normalize_precision(precision)
    if mode is None:
        return None
    lowered = str(device_name).lower()
    for pattern, peaks in _PEAK_TFLOPS:
        if pattern in lowered:
            return peaks.get(mode)
    return None


def _parse_layer_sizes(value: str | Sequence[int]) -> list[int]:
    if isinstance(value, str):
        parts = [part.strip() for part in value.replace(",", " ").split() if part.strip()]
        if not parts:
            raise ValueError("layer sizes must not be empty")
        return [int(part) for part in parts]
    sizes = [int(item) for item in value]
    if not sizes:
        raise ValueError("layer sizes must not be empty")
    return sizes


def mlp_forward_flops(in_features: int, layer_sizes: Sequence[int]) -> float:
    """2 * sum(in * out) over the linear layers (bias add ignored)."""
    total = 0.0
    current = int(in_features)
    for out_features in layer_sizes:
        out = int(out_features)
        total += 2.0 * current * out
        current = out
    return total


def interaction_forward_flops_per_sample(
    num_sparse_features: int,
    embedding_dim: int,
    *,
    arch: str = "bmm",
) -> float:
    """Forward FLOPs per sample for the DLRM interaction module.

    The rs_demo HybridDenseArch uses the TorchRec InteractionArch, which builds
    the full n x n dot matrix with torch.bmm and then selects the strict upper
    triangle (n = num_sparse_features + 1). The pairwise variant counts only
    the strict upper-triangle dot products.
    """
    n = int(num_sparse_features) + 1
    dim = int(embedding_dim)
    if n <= 1:
        return 0.0
    if arch == "bmm":
        return 2.0 * n * n * dim
    if arch == "pairwise":
        return float(n * (n - 1) * dim)
    raise ValueError(f"unknown interaction arch {arch!r}; expected 'bmm' or 'pairwise'")


def dlrm_step_flops(
    *,
    batch_size: int | float,
    dense_arch_layer_sizes: str | Sequence[int],
    over_arch_layer_sizes: str | Sequence[int],
    embedding_dim: int,
    num_sparse_features: int = DEFAULT_NUM_SPARSE_FEATURES,
    dense_in_features: int = DENSE_IN_FEATURES,
    interaction_arch: str = "bmm",
) -> float:
    """Per-rank DLRM training FLOPs for one step (forward + backward, 3x forward)."""
    dense_fwd = mlp_forward_flops(
        dense_in_features, _parse_layer_sizes(dense_arch_layer_sizes)
    )
    interaction = interaction_forward_flops_per_sample(
        num_sparse_features, embedding_dim, arch=interaction_arch
    )
    n = int(num_sparse_features) + 1
    over_in = int(embedding_dim) + n * (n - 1) // 2
    over_fwd = mlp_forward_flops(over_in, _parse_layer_sizes(over_arch_layer_sizes))
    return 3.0 * float(batch_size) * (dense_fwd + interaction + over_fwd)


def precision_mode(torch, module: Any) -> str:
    """Infer the active compute precision for the dense module."""
    for param in getattr(module, "parameters", lambda: [])():
        dtype = getattr(param, "dtype", None)
        if dtype == torch.bfloat16:
            return "bf16"
        if dtype == torch.float16:
            return "fp16"
    matmul = getattr(getattr(torch, "backends", None), "cuda", None)
    matmul = getattr(matmul, "matmul", None)
    if getattr(matmul, "allow_tf32", False):
        return "tf32"
    return "fp32"


def device_name(torch, device: Any) -> str:
    if getattr(device, "type", None) != "cuda":
        return "cpu"
    return str(torch.cuda.get_device_name(device))


def run_mfu_metadata(torch, device: Any, dense_module: Any) -> dict[str, str]:
    """Per-run metadata persisted into rs_demo stage CSV rows for MFU analysis."""
    return {
        "device_name": device_name(torch, device),
        "compute_precision": precision_mode(torch, dense_module),
    }
