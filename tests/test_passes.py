"""Unit tests for CompetIR optimization passes (ScalarOpt, FastMath, CodeMotion, Contiguity, Layout)."""

import torch
import triton
import triton.language as tl

from ctriton.frontend.triton_bridge import extract_raw_ttir
from ctriton.passes.code_motion import CodeMotionPass
from ctriton.passes.contiguity import ContiguityAnalysisPass
from ctriton.passes.fast_math import FastMathPass
from ctriton.passes.layout_assign import LayoutAssignPass
from ctriton.passes.reduction_opt import ReductionOptPass
from ctriton.passes.scalar_opt import ScalarOptPass
from ctriton.target.sm75 import SM75


@triton.jit
def _pass_test_softmax(out_ptr, in_ptr, stride, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(in_ptr + row * stride + cols, mask=mask, other=-float("inf"))
    m = tl.max(x, axis=0)
    num = tl.exp(x - m)
    den = tl.sum(num, axis=0)
    tl.store(out_ptr + row * stride + cols, num / den, mask=mask)


@triton.jit
def _pass_test_layernorm(x_ptr, w_ptr, b_ptr, y_ptr, stride, n_cols, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * stride + cols, mask=mask, other=0.0)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0)
    mean = tl.sum(x, axis=0) / n_cols
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(y_ptr + row * stride + cols, diff * rstd * w + b, mask=mask)


def test_fast_math_softmax_fusion() -> None:
    x = torch.randn(16, 1024, device="cuda")
    out = torch.empty_like(x)
    ext = extract_raw_ttir(_pass_test_softmax, out, x, 1024, 1024, BLOCK_SIZE=1024)
    fn = ext.module.kernel
    ScalarOptPass().run(fn, SM75)
    FastMathPass().run(fn, SM75)
    ScalarOptPass().run(fn, SM75)

    opcodes = [op.opcode for op in fn.walk_ops()]
    # exp(x - m) rewritten into fma + exp2, and tensor / splat(den) rewritten into ctriton.rcp + mulf!
    assert "math.exp" not in opcodes
    assert "math.exp2" in opcodes
    assert "math.fma" in opcodes
    assert "ctriton.rcp" in opcodes


def test_code_motion_sinks_weights_past_reductions() -> None:
    x = torch.randn(16, 1024, device="cuda")
    w = torch.randn(1024, device="cuda")
    b = torch.randn(1024, device="cuda")
    y = torch.empty_like(x)
    ext = extract_raw_ttir(_pass_test_layernorm, x, w, b, y, 1024, 1024, 1e-5, BLOCK_SIZE=1024)
    fn = ext.module.kernel
    ScalarOptPass().run(fn, SM75)
    FastMathPass().run(fn, SM75)
    ScalarOptPass().run(fn, SM75)

    # Before CodeMotion: all 3 loads occur before the 2 reductions
    ops_before = [op.opcode for op in fn.body.ops]
    first_red_before = ops_before.index("tt.reduce")
    loads_before_red = ops_before[:first_red_before].count("tt.load")
    assert loads_before_red == 3

    changed = CodeMotionPass().run(fn, SM75)
    assert changed
    ops_after = [op.opcode for op in fn.body.ops]
    last_red_after = len(ops_after) - 1 - ops_after[::-1].index("tt.reduce")
    loads_after_red = ops_after[last_red_after + 1 :].count("tt.load")
    # w and b loads were sunk past BOTH reductions!
    assert loads_after_red == 2


def test_contiguity_and_layout_128bit() -> None:
    x = torch.randn(16, 1024, device="cuda")
    out = torch.empty_like(x)
    ext = extract_raw_ttir(_pass_test_softmax, out, x, 1024, 1024, BLOCK_SIZE=1024)
    fn = ext.module.kernel
    ScalarOptPass().run(fn, SM75)
    ContiguityAnalysisPass().run(fn, SM75)
    LayoutAssignPass(num_warps=4).run(fn, SM75)
    ReductionOptPass().run(fn, SM75)

    assert fn.attrs["vec_width"] == 4
    loads = [op for op in fn.walk_ops() if op.opcode == "tt.load"]
    assert loads[0].attrs["max_vec"] == 4
    assert loads[0].attrs["mask_uniform_vec"] == 4
    reduces = [op for op in fn.walk_ops() if op.opcode == "tt.reduce"]
    assert all(r.attrs["reduce_strategy"] == "one_barrier_broadcast" for r in reduces)
