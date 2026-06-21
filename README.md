# moe-kernel-lab

A personal learning lab for ML systems engineering.

The goal here is to learn how the systems side of machine learning actually
works — writing GPU kernels by hand, understanding memory and compute
bottlenecks, profiling against production libraries, and building up toward
the kind of infrastructure used to train large language models.

This is early, basic stuff. The point is the learning, not the polish.

## Setup

```bash
uv sync
```

GPU work runs on [Modal](https://modal.com), so no local GPU is needed —
authenticate once with `modal setup`.

## Running

```bash
modal run modal/phase1_kernels.py
```

## Layout

- `modal/kernels/` — hand-written CUDA kernels (`.cu` files)
- `modal/phase1_kernels.py` — Modal launcher: compiles kernels with `nvcc`,
  runs them on an A100, and profiles against cuBLAS for comparison
