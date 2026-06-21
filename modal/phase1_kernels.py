from pathlib import Path

import modal

app = modal.App("mlsys-phase1")

# Local kernels/ dir gets copied into the container at /root/kernels.
KERNELS_DIR = Path(__file__).parent / "kernels"
REMOTE_KERNELS = "/root/kernels"

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.0-devel-ubuntu22.04", add_python="3.12"
    )
    .pip_install("torch", "numpy")
    .add_local_dir(KERNELS_DIR, remote_path=REMOTE_KERNELS)
)


def _compile_and_run(name: str) -> None:
    """Compile <name>.cu with nvcc, run the binary, print output."""
    import os
    import subprocess

    src = f"{REMOTE_KERNELS}/{name}.cu"
    out = f"/root/tmp/{name}"
    os.makedirs("/root/tmp", exist_ok=True)

    compile_result = subprocess.run(
        ["nvcc", "-O2", "-arch=sm_80", "--ptxas-options=-v", "-o", out, src],
        capture_output=True,
        text=True,
    )
    print("=== COMPILE OUTPUT (register usage here) ===")
    print(compile_result.stderr)
    if compile_result.returncode != 0:
        raise RuntimeError(f"nvcc failed for {src}")

    run_result = subprocess.run([out], capture_output=True, text=True)
    print("=== RUN OUTPUT ===")
    print(run_result.stdout)
    if run_result.returncode != 0:
        print(run_result.stderr)
        raise RuntimeError(f"{out} exited with {run_result.returncode}")
    print("=== KERNEL RUN COMPLETE ===")


@app.function(image=image, gpu="A100")
def run_naive_matmul() -> None:
    _compile_and_run("naive_matmul")


@app.function(image=image, gpu="A100")
def run_tiled_matmul() -> None:
    _compile_and_run("tiled_matmul")


@app.function(image=image, gpu="A100")
def run_vectorized_matmul() -> None:
    _compile_and_run("vectorized_matmul")


@app.function(image=image, gpu="A100")
def profile_matmul(n: int = 1024) -> None:
    """cuBLAS reference: profile torch.matmul to compare against the kernel."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    a = torch.randn(n, n, device="cuda")
    b = torch.randn(n, n, device="cuda")

    # Warmup: first matmul triggers cuBLAS algorithm selection (slow),
    # which would pollute timing if not excluded.
    for _ in range(3):
        torch.matmul(a, b)
    torch.cuda.synchronize()

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
    ) as prof:
        torch.matmul(a, b)
        torch.cuda.synchronize()

    print("=== cuBLAS PROFILE ===")
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))

    for e in prof.key_averages():
        if "gemm" in e.key.lower() or "mm" in e.key.lower():
            # PyTorch 2.x renamed cuda_time_total -> device_time_total.
            duration_us = getattr(e, "device_time_total", None)
            if duration_us is None:
                duration_us = e.cuda_time_total
            print(f"\nKernel: {e.key}, CUDA time: {duration_us} us")

            bytes_moved = 3 * n * n * 4  # read A, read B, write C, FP32
            achieved_bw_gbps = (bytes_moved / (duration_us / 1e6)) / 1e9
            print(f"Achieved bandwidth: {achieved_bw_gbps:.1f} GB/s")
            print("A100 HBM peak: 2000 GB/s")
            print(f"Fraction of peak: {achieved_bw_gbps / 2000 * 100:.1f}%")


@app.local_entrypoint()
def main() -> None:
    print("\n=== PHASE 1A: NAIVE ===")
    run_naive_matmul.remote()
    print("\n=== PHASE 1B: TILED (TILE=32) ===")
    run_tiled_matmul.remote()
    print("\n=== PHASE 1C: VECTORIZED (float4 + 4x4 register tile) ===")
    run_vectorized_matmul.remote()
    print("\n=== PHASE 1D: cuBLAS REFERENCE ===")
    profile_matmul.remote()
