"""Unified CLI benchmark runner for Stages 1, 2, and 3 (Triton vs ctriton on sm_75)."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

import torch
import triton

from benchmarks.harness import L2_FLUSH_BYTES, ComparisonResult, format_results_table


def print_diagnostics(results: list[ComparisonResult]) -> None:
    for result in results:
        print(f"\n#### {result.name} | {result.shape_desc} | {result.mode}")
        for label, diag, correct, tuning in (
            ("Triton", result.triton_diagnostics, result.triton_correctness, result.triton_tuning),
            ("ctriton", result.ctriton_diagnostics, result.ctriton_correctness, result.ctriton_tuning),
        ):
            if diag is None or correct is None:
                continue
            compilation = diag.compile
            print(f"- {label} compile {compilation.wall_ms:.3f} ms ({compilation.cache_status})")
            for kind, timings in (("Stages", compilation.stages_ms), ("Passes", compilation.passes_ms)):
                if timings:
                    times = ", ".join(f"{name}={elapsed:.3f}" for name, elapsed in timings.items())
                    print(f"  - {kind} in ms | {times}")
            if compilation.ptxas_process_ms is not None:
                print(f"  - ptxas process {compilation.ptxas_process_ms:.3f} ms")
            occupancy = f"{diag.estimated_occupancy:.0%}" if diag.estimated_occupancy is not None else "-"
            print(f"  - Launch grid={diag.grid}, threads/block={diag.threads_per_block}, host call={diag.first_call_host_ms:.3f} ms")
            print(f"  - Resources | regs/thread={diag.registers_per_thread}, shared bytes/block={diag.shared_bytes_per_block}, estimated occupancy={occupancy}")
            if diag.local_words_per_thread is not None:
                print(f"  - Local memory words/thread={diag.local_words_per_thread}")
            if diag.spill_store_bytes is not None:
                print(f"  - ptxas bytes | spill stores={diag.spill_store_bytes}, spill loads={diag.spill_load_bytes}, stack frame={diag.stack_frame_bytes}")
            print(f"  - Error | max abs={correct.max_abs_err}, max rel={correct.max_rel_err}")
            if tuning is not None:
                print(f"  - Tuning {tuning.wall_ms:.3f} ms ({tuning.measured_candidates}/{tuning.candidates} candidates measured)")
            print(f"  - Requested settings | {diag.config}")


def main() -> None:
    os.environ.setdefault("TRITON_CACHE_DIR", os.path.abspath(".ctriton_cache/triton"))
    parser = argparse.ArgumentParser(description="Run Compet-Triton vs Triton benchmarks on sm_75")
    parser.add_argument("--stage", choices=["1", "2", "3", "all"], default="all")
    parser.add_argument("--gemm-mode", choices=["fixed", "tuned", "both"], default="tuned")
    parser.add_argument("--ctriton-backend", choices=["triton", "direct"], default="triton",
                        help="Select the compiler backend for the ctriton side")
    parser.add_argument("--gpu-cache", choices=["flush-l2", "warm"], default="flush-l2")
    parser.add_argument("--details", action="store_true", help="Show per-case compile, launch and resource diagnostics")
    parser.add_argument("--json", type=Path, metavar="PATH", help="Write benchmark results and diagnostics as JSON")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("An NVIDIA CUDA GPU with compute capability 7.5 is required")
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) != (7, 5):
        parser.error(f"Expected compute capability 7.5, got {major}.{minor}")
    device_name = torch.cuda.get_device_name()
    flush_l2 = args.gpu_cache == "flush-l2"
    suites = {}
    print(f"GPU cache policy | {args.gpu_cache}")
    print(f"ctriton backend | {args.ctriton_backend}")

    def report(stage, header, results, notes=()):
        print(f"\n## {header}")
        print(format_results_table(results, device_name))
        for note in notes:
            print(note)
        if args.details:
            print_diagnostics(results)
        if args.json:
            suites[stage] = [
                {
                    "name": result.name,
                    "shape": result.shape_desc,
                    "mode": result.mode,
                    "passed": result.passed,
                    "speedup": result.speedup,
                    "atol": result.atol,
                    "rtol": result.rtol,
                    "logical_bytes": result.logical_bytes,
                    "effective_flops": result.effective_flops,
                    "output_dtype": result.output_dtype,
                    "triton": {
                        "timing": asdict(result.triton),
                        "correctness": asdict(result.triton_correctness),
                        "diagnostics": asdict(result.triton_diagnostics),
                        "tuning": asdict(result.triton_tuning) if result.triton_tuning is not None else None,
                    },
                    "ctriton": {
                        "timing": asdict(result.ctriton),
                        "correctness": asdict(result.ctriton_correctness),
                        "diagnostics": asdict(result.ctriton_diagnostics),
                        "tuning": asdict(result.ctriton_tuning) if result.ctriton_tuning is not None else None,
                    },
                    "reference_timing": asdict(result.ref_timing) if result.ref_timing is not None else None,
                }
                for result in results
            ]

    if args.stage in ("1", "all"):
        from benchmarks.kernels.stage1 import run_stage1_benchmarks

        r1 = run_stage1_benchmarks(flush_l2=flush_l2, backend=args.ctriton_backend)
        report("stage1", "Stage 1 | Memory-bound and reduction", r1)

    if args.stage in ("2", "all"):
        from benchmarks.kernels.stage2_gemm import run_stage2_benchmarks

        r2, notes2 = run_stage2_benchmarks(mode=args.gemm_mode, flush_l2=flush_l2, backend=args.ctriton_backend)
        report("stage2", "Stage 2 | Tensor Core GEMM", r2, notes2)

    if args.stage in ("3", "all"):
        from benchmarks.kernels.stage3_attention import run_stage3_benchmarks

        r3, notes3 = run_stage3_benchmarks(flush_l2=flush_l2, backend=args.ctriton_backend)
        report("stage3", "Stage 3 | FlashAttention", r3, notes3)

    if args.json:
        payload = {
            "device": device_name,
            "compute_capability": [major, minor],
            "triton_version": triton.__version__,
            "ctriton_backend": args.ctriton_backend,
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "gpu_cache": args.gpu_cache,
            "l2_flush_buffer_bytes": L2_FLUSH_BYTES if flush_l2 else None,
            "suites": suites,
        }
        args.json.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
