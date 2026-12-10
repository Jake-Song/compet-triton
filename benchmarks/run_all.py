"""Unified CLI benchmark runner for Stages 1, 2, and 3 (Triton vs ctriton on sm_75)."""

from __future__ import annotations

import argparse
import os

from benchmarks.harness import format_results_table


def main() -> None:
    os.environ.setdefault("TRITON_CACHE_DIR", os.path.abspath(".ctriton_cache/triton"))
    parser = argparse.ArgumentParser(description="Run Compet-Triton vs Triton benchmarks on sm_75")
    parser.add_argument("--stage", choices=["1", "2", "3", "all"], default="all")
    args = parser.parse_args()

    if args.stage in ("1", "all"):
        from benchmarks.kernels.stage1 import run_stage1_benchmarks

        print("\n================ STAGE 1: Memory-Bound & Reduction ================")
        r1 = run_stage1_benchmarks(same_config=True)
        print(format_results_table(r1))

    if args.stage in ("2", "all"):
        from benchmarks.kernels.stage2_gemm import run_stage2_benchmarks

        print("\n================ STAGE 2: Turing sm_75 Tensor Core GEMM ================")
        r2, notes2 = run_stage2_benchmarks()
        print(format_results_table(r2))
        print("\n--- Winning Configs & cuBLAS Reference ---")
        for n in notes2:
            print(n)

    if args.stage in ("3", "all"):
        from benchmarks.kernels.stage3_attention import run_stage3_benchmarks

        print("\n================ STAGE 3: Register-Resident FlashAttention ================")
        r3, notes3 = run_stage3_benchmarks()
        print(format_results_table(r3))
        print("\n--- PyTorch SDPA Reference & Resource Details ---")
        for n in notes3:
            print(n)


if __name__ == "__main__":
    main()
