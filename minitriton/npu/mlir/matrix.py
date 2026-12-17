"""Lower a matched tensor GEMM and decode the verified physical NPU schedule."""

from __future__ import annotations

from dataclasses import dataclass

from minitriton.ir.matmul_ir import MatMulIR, SwizzleEncoding, analyze_sram_bank_conflicts
from minitriton.npu.mlir import compile_module


@dataclass(frozen=True)
class MatMulCost:
    """Predicted costs for the whole GEMM and peak VMEM for one output tile."""

    tile: tuple[int, int, int]
    num_stages: int
    swizzle: bool
    vmem_bytes: int
    mxu_compute_cycles: int
    bank_conflict_stall_cycles: int
    dma_wait_stall_cycles: int
    epilogue_cycles: int
    store_cycles: int

    @property
    def total_cycles(self) -> int:
        return (self.mxu_compute_cycles + self.bank_conflict_stall_cycles +
                self.dma_wait_stall_cycles + self.epilogue_cycles + self.store_cycles)


@dataclass(frozen=True)
class MatrixStep:
    opcode: str
    tile: int
    slot: int


def _function(m, n, k, bias, activation):
    a, b, c = (f"tensor<{r}x{s}xf32>" for r, s in ((m, k), (k, n), (m, n)))
    args = {"a": a, "b": b}
    if bias != "none":
        args["bias"] = c if bias == "matrix" else f"tensor<{n}xf32>"
    signature = ", ".join(f"%{key}: {ty}" for key, ty in args.items())
    inputs = ", ".join(f"%{key}" for key in args)
    types = ", ".join(args.values())
    return f"""
    func.func @main({signature}) -> {c} {{
      %out = "npu.matmul"({inputs}) {{activation = "{activation}"}} : ({types}) -> {c}
      return %out : {c}
    }}"""


def lower_matrix(name, m, n, k, tile, stages, swizzle, hw, epilogue, module, cost_model):
    options = dict(stages=stages or 0, capacity=hw.vmem_size_bytes)
    if cost_model:
        bm, bn, bk = tile or (None, None, None)
        options.update(cost_model=True, bm=bm or 0, bn=bn or 0, bk=bk or 0,
                       swizzle=-1 if swizzle is None else swizzle,
                       mxu_dim=hw.mxu_dim, vpu_width=hw.vpu_width,
                       dma_startup_cycles=hw.dma_startup_cycles,
                       dma_bytes_per_cycle=hw.dma_bytes_per_cycle,
                       bank_conflict_penalty=hw.bank_conflict_penalty)
    else:
        bm, bn, bk = tile or (2 * hw.mxu_dim, 2 * hw.mxu_dim, hw.mxu_dim)
        swizzle = True if swizzle is None else swizzle
        options.update(bm=bm, bn=bn, bk=bk, auto_tile=tile is None, swizzle=swizzle)
    plan, trace = compile_module(
        _function(m, n, k, epilogue.bias, epilogue.activation) if module is None else module, options,
        ("npu.matmul" if module is None else "linalg.to_npu", "npu.tile", "npu.layout", "npu.allocate", "npu.pipeline"),
        pattern=epilogue.activation if module is not None else None,
    )
    costs = ()
    if cost_model:
        costs = tuple(MatMulCost(**{**c, "tile": tuple(c["tile"])}) for c in plan["costs"])
        swizzle = costs[0].swizzle
    ops = plan["ops"]
    a, b, c = (op for op in ops if op["op"] == "npu.vmem_alloc")
    slots, bm, bk = a["shape"]
    bn = b["shape"][2]
    a_bytes, b_bytes = bm * bk * 4, bk * bn * 4
    sa = SwizzleEncoding(max_phase=a["phase"]) if swizzle else None
    sb = SwizzleEncoding(max_phase=b["phase"]) if swizzle else None
    # Preserve the simulator's public shape/statistics API as a readout of MLIR.
    ir = MatMulIR(
        name, m, n, k, block_m=bm, block_n=bn, block_k=bk, tiled=True,
        num_stages=slots, pipelined=slots > 1, swizzle_a=sa, swizzle_b=sb,
        smem_a_bytes=slots * a_bytes, smem_b_bytes=slots * b_bytes,
        total_sram_bytes=slots * (a_bytes + b_bytes),
        bank_conflicts_a_before=analyze_sram_bank_conflicts(bm, bk),
        bank_conflicts_b_before=analyze_sram_bank_conflicts(bk, bn),
        bank_conflicts_a_after=analyze_sram_bank_conflicts(bm, bk, swizzle=sa),
        bank_conflicts_b_after=analyze_sram_bank_conflicts(bk, bn, swizzle=sb),
        mlir_text=trace[-1].ir_text,
    )
    steps = []
    bias = activation = "none"
    for op in ops:
        command = op["op"]
        if command == "npu.dma_load_2d":
            load = op
        elif command == "npu.wait":
            load = ops[op["inputs"][0]]
        elif command == "npu.mxu_matmul":
            wait = ops[op["inputs"][0]]
            load = ops[wait["inputs"][0]]
        elif command == "npu.vpu_bias":
            bias = op["bias"]
            continue
        elif command == "npu.vpu_relu":
            activation = op["mode"]
            continue
        elif command in ("npu.vmem_alloc", "npu.zero", "npu.dma_store_2d"):
            continue
        else:
            raise ValueError(f"Unknown NPU operation {command}")
        steps.append(MatrixStep(command, load["kTile"], load["slot"]))
    a_offsets = [a["offset"] + i * a_bytes for i in range(slots)]
    b_offsets = [b["offset"] + i * b_bytes for i in range(slots)]
    return (ir, trace, tuple(steps), a_offsets, b_offsets, c["offset"], plan["bytes"],
            type(epilogue)(bias, activation), costs)
