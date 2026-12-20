"""Lower a matched tensor GEMM and decode the verified physical NPU schedule."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from minitriton.ir.matmul_ir import MatMulIR, SwizzleEncoding, analyze_sram_bank_conflicts
from minitriton.npu.mlir import compile_module

# Bits 0 and 1 of the native promotion mask select A and B respectively.
PLACEMENTS = ("direct", "shared_a", "shared_b", "shared")
RETENTION = ("none", "a", "b")
MAPPINGS = ("linear", "compact", "snake")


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
    split_k: int = 1
    reduction_cycles: int = 0
    shared_load_cycles: int = 0
    makespan: int | None = None
    memory_policy: str = "direct"
    shared_sram_bytes: int = 0
    hbm_bytes_read: int = 0
    bank_padding_bytes: int = 0
    bank_write_stall_cycles: int = 0
    input_reuse: str = "none"
    vmem_reused_bytes: int = 0
    dma_queue_stall_cycles: int = 0
    output_stages: int = 1
    output_wait_cycles: int = 0
    core_mapping: str = "linear"
    hbm_service_cycles: int = 0
    noc_bytes: int = 0
    busiest_link_cycles: int = 0

    @property
    def total_cycles(self) -> int:
        if self.makespan is not None:
            return self.makespan
        return (self.mxu_compute_cycles + self.bank_conflict_stall_cycles +
                self.dma_wait_stall_cycles + self.epilogue_cycles + self.store_cycles +
                self.reduction_cycles + self.shared_load_cycles + self.dma_queue_stall_cycles)


@dataclass(frozen=True)
class MatrixStep:
    opcode: str
    tile: int
    slot: int


@dataclass(frozen=True)
class MatrixGrid:
    """Output tile groups, logical core IDs and verified per-partition programs."""

    group: tuple[int, int]
    assignments: tuple[tuple[int, ...], ...]  # (pid_m, pid_n, owner, *peers)
    partitions: tuple[tuple[MatrixStep, ...], ...]
    balanced: bool
    shrink: bool
    memory_policy: str
    input_reuse: str
    bias_offset: int
    output_stages: int
    core_mapping: str
    core_order: tuple[int, ...]

    @property
    def promote_a(self):
        return self.memory_policy in ("shared_a", "shared")

    @property
    def promote_b(self):
        return self.memory_policy in ("shared_b", "shared")

    def jobs(self, ir):
        if self.assignments:
            yield from self.assignments
        else:  # Compact representation of the default single-core grid.
            for i in range((ir.m + ir.block_m - 1) // ir.block_m):
                for j in range((ir.n + ir.block_n - 1) // ir.block_n):
                    yield i, j, 0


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


def lower_matrix(name, m, n, k, tile, stages, swizzle, hw, epilogue, module, policy):
    placement = policy.memory_policy or ("shared" if hw.shared_sram_bytes else "direct")
    options = dict(stages=stages or 0, capacity=hw.vmem_size_bytes,
                   promotion=-1 if placement == "auto" else PLACEMENTS.index(placement),
                   mxu_dim=hw.mxu_dim, vpu_width=hw.vpu_width, num_cores=hw.num_cores,
                   dma_startup_cycles=hw.dma_startup_cycles, dma_bytes_per_cycle=hw.dma_bytes_per_cycle,
                   dma_channels=hw.dma_channels, dma_queue_depth=hw.dma_queue_depth,
                   output_stages=policy.output_stages or 0,
                   retain=-1 if policy.input_reuse == "auto" else RETENTION.index(policy.input_reuse),
                   bank_conflict_penalty=hw.bank_conflict_penalty,
                   interconnect_startup_cycles=hw.interconnect_startup_cycles,
                   interconnect_bytes_per_cycle=hw.interconnect_bytes_per_cycle,
                   shared_sram_bytes=hw.shared_sram_bytes, shared_bytes_per_cycle=hw.shared_bytes_per_cycle,
                   split_k=policy.split_k or (0 if policy.search else 1),
                   shrink=policy.tail_policy == "shrink", load_balance=policy.load_balance)
    if hw.sram is not None:
        options.update(**hw.sram.options(), bank_aware=policy.bank_aware)
    if hw.fabric is not None:
        mapping = -1 if policy.core_mapping == "auto" else MAPPINGS.index(policy.core_mapping)
        options.update(**asdict(hw.fabric), core_mapping=mapping)
    if policy.search:
        bm, bn, bk = tile or (None, None, None)
        options.update(cost_model=True, bm=bm or 0, bn=bn or 0, bk=bk or 0,
                       swizzle=-1 if swizzle is None else swizzle)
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
    if "costs" in plan:
        for entry in plan["costs"]:
            entry["tile"] = tuple(entry["tile"])
            entry["memory_policy"] = PLACEMENTS[entry.pop("promotion")]
            entry["input_reuse"] = RETENTION[entry.pop("retain")]
            entry["core_mapping"] = MAPPINGS[entry.pop("mapping")]
        costs = tuple(MatMulCost(**c) for c in plan["costs"])
        swizzle = costs[0].swizzle
    ops = plan["ops"]
    a, b, c = (op for op in ops if op["op"] == "npu.vmem_alloc")
    a_slots, bm, bk = a["shape"]
    slots, b_slots = plan["stages"], b["shape"][0]
    bn = b["shape"][2]
    a_bytes, b_bytes = bm * bk * 4, bk * bn * 4
    sa = SwizzleEncoding(max_phase=a["phase"]) if swizzle else None
    sb = SwizzleEncoding(max_phase=b["phase"]) if swizzle else None
    banks = dict(num_banks=hw.sram.banks, access_width=hw.sram.lanes) if hw.sram else {}
    # Preserve the simulator's public shape/statistics API as a readout of MLIR.
    ir = MatMulIR(
        name, m, n, k, block_m=bm, block_n=bn, block_k=bk, tiled=True,
        num_stages=slots, pipelined=slots > 1, swizzle_a=sa, swizzle_b=sb,
        smem_a_bytes=a_slots * a_bytes, smem_b_bytes=b_slots * b_bytes,
        total_sram_bytes=a_slots * a_bytes + b_slots * b_bytes,
        bank_conflicts_a_before=analyze_sram_bank_conflicts(bm, bk, **banks),
        bank_conflicts_b_before=analyze_sram_bank_conflicts(bk, bn, **banks),
        bank_conflicts_a_after=analyze_sram_bank_conflicts(bm, bk, swizzle=sa, **banks),
        bank_conflicts_b_after=analyze_sram_bank_conflicts(bk, bn, swizzle=sb, **banks),
        mlir_text=trace[-1].ir_text,
    )
    partitions = []
    bias = activation = "none"
    for op in ops:
        command = op["op"]
        if command == "npu.zero":
            partitions.append([])
            continue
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
        elif command in ("npu.vmem_alloc", "npu.reduce", "npu.dma_store_2d"):
            continue
        else:
            raise ValueError(f"Unknown NPU operation {command}")
        partitions[-1].append(MatrixStep(command, load["kTile"], load["slot"]))
    a_offsets = [a["offset"] + i * a_bytes for i in range(a_slots)]
    b_offsets = [b["offset"] + i * b_bytes for i in range(b_slots)]
    grid = MatrixGrid(tuple(plan["group"]), tuple(map(tuple, plan["grid"])),
                      tuple(map(tuple, partitions)), plan["balanced"], plan["shrink"], PLACEMENTS[plan["promotion"]],
                      RETENTION[plan["retain"]], plan["bias_offset"], c["shape"][0],
                      MAPPINGS[plan["mapping"]], tuple(plan.get("core_order", range(hw.num_cores))))
    return (ir, trace, grid, a_offsets, b_offsets, c["offset"], plan["bytes"],
            type(epilogue)(bias, activation), costs)
