"""Select physical ISA operations from the native schedules. No execution state."""

from dataclasses import asdict

from mininpu import Program
from minitriton.ir.elementwise import operand_roles


def machine(name, hw, args, outputs, vmem, counters, **extra):
    config = hw.hardware.v1_config()
    if not config["vpu_op_latency"]:
        del config["vpu_op_latency"]  # Absent in original v1 matrix binaries.
    if config.get("pe_dataflow") == "throughput":
        del config["pe_dataflow"]  # Keep the original v1 default encoding.
    if config.get("pe_mac") == "mul_add":
        del config["pe_mac"]
    return Program(
        dict(name=name, hw=config, args=args, outputs=outputs, vmem=vmem, counters=counters, **extra)
    )


def vector_program(mod, params):
    slots = mod.slot_map()
    outputs = sorted(
        {o.attrs["hbm_param"] for bundle in mod.vliw_bundles for o in bundle.dma_stores if "hbm_param" in o.attrs}
    )
    p = machine(
        mod.kernel_name,
        mod.target,
        params,
        outputs,
        mod.total_vmem_bytes,
        "vector",
        block=mod.block_size,
        length=mod.length_param,
        spill=mod.memory_plan.spill_bytes if mod.memory_plan else 0,
    )
    for bundle in mod.vliw_bundles:
        step = bundle.step_idx
        for op in bundle.vpu_ops:
            attrs = op.attrs
            src, constants = [], {}
            for j, role in enumerate(operand_roles(op.opcode)):
                if "imm_" + role in attrs:
                    constants[str(j)] = attrs["imm_" + role]
                    src.append(0)
                else:
                    src.append(slots[attrs["vmem_" + role]].offset_bytes)
            name = op.opcode.removeprefix("npu.vpu_").upper()
            p.emit(
                f"VPU.V{name}.F32",
                slots[attrs["vmem_dst"]].offset_bytes,
                *src,
                desc=dict(shape=[attrs["tile_elems"]], constants=constants, bundle=step, arity=len(src)),
            )
        for load, ops in ((False, bundle.dma_stores), (True, bundle.dma_loads)):
            for op in ops:
                d = dict(op.attrs)
                off = slots[d.pop("vmem_dst" if load else "vmem_src")].offset_bytes
                name = "DMA.LD.ASYNC" if load else "DMA.ST.ASYNC"
                if "spill_offset" in d:
                    name = "DMA.RELOAD" if load else "DMA.SPILL"
                p.emit(name, off, desc=dict(d, bundle=step, event=op.opcode))
        p.emit("SYNC.BARRIER")
    p.emit("HALT")
    return p


def emit_npu_assembly(mod):
    params = list(mod.hbm_params)
    if mod.length_param and mod.length_param not in params:
        params.append(mod.length_param)
    return vector_program(mod, params).assembly()


def matrix_program(kernel):
    ir, hw, g, ep = kernel.ir, kernel.hw, kernel.grid, kernel.epilogue
    bm, bn, bk = ir.block_m, ir.block_n, ir.block_k
    notes = ["SRAM_Layout=" + ("XOR_SWIZZLED" if ir.swizzle_a else "LINEAR"), "routing=" + g.noc_routing]
    if g.weight_packing:
        notes.append("Weight_Packing=PREPACKED")
    if g.input_reuse != "none":
        notes.append(f"VMEM.RETAIN {g.input_reuse} .IF_MISS")
    if g.promote_a or g.promote_b:
        notes.append(("shared[A," if g.promote_a else "hbm[A,") + (" shared[B," if g.promote_b else " hbm[B,"))
    shapes = dict(A=(ir.m, ir.k), B=(ir.k, ir.n), C=(ir.m, ir.n))
    if ep.bias != "none":
        shapes["bias"] = (ir.n,) if ep.bias == "column" else shapes["C"]
    report = dict(
        bank_conflicts_a=ir.bank_conflicts_a_after,
        bank_conflicts_b=ir.bank_conflicts_b_after,
        num_stages=ir.num_stages,
        swizzled=bool(ir.swizzle_a),
        memory_policy=g.memory_policy,
        split_k=len(g.partitions),
        useful_macs=ir.m * ir.n * ir.k,
        bank_padding_bytes=kernel.b_slot_offsets[0] - ir.smem_a_bytes,
        input_reuse=g.input_reuse,
        output_stages=g.output_stages,
        core_mapping=g.core_mapping,
        noc_routing=g.noc_routing,
        weight_packing=g.weight_packing,
        multicast=g.multicast,
        prefetch_distance=g.prefetch_distance,
    )
    # Each dispatch supplies coordinates, rank -> core and physical ring slot.
    jobs, counts = [], [0] * hw.hardware.num_cores
    previous, rows, cols = None, set(), set()
    for index, (m, n, *cores) in enumerate(g.jobs(ir)):
        group = (m // g.group[0], n // g.group[1])
        if index % hw.hardware.num_cores == 0:
            rows.clear()
            cols.clear()
        mask = 0
        if g.multicast and len(cores) == 1:
            mask = int(m in rows) + 2 * int(n in cols)
            rows.add(m)
            cols.add(n)
        r, c = m * bm, n * bn
        active = [min(bm, ir.m - r), min(bn, ir.n - c)] if g.shrink else [bm, bn]
        jobs.append(
            dict(
                tile=[m, n],
                cores=cores,
                slots=[counts[i] % g.output_stages for i in cores],
                origin=[r, c],
                extent=active,
                stage=group != previous,
                mask=mask,
                wave=index // hw.hardware.num_cores,
            )
        )
        previous = group
        for core in cores:
            counts[core] += 1
    p = machine(
        ir.name,
        hw,
        list(shapes),
        ["C"],
        kernel.total_vmem_bytes,
        "matrix",
        shapes=shapes,
        notes=notes,
        jobs=jobs,
        report=report,
        packing={"B": [bk, bn]} if g.weight_packing else {},
    )
    if g.promote_a or g.promote_b:
        p.emit(
            "DMA.STAGE",
            desc=dict(height=bm * g.group[0], width=bn * g.group[1], left=g.promote_a, right=g.promote_b),
        )
    acc = kernel.c_acc_offset
    stride = 4 * bm * bn
    layout = [asdict(x) if x else None for x in (ir.swizzle_a, ir.swizzle_b)]
    for rank, steps in enumerate(g.partitions):
        first = True
        p.emit("WAIT_OUTPUT", desc=dict(rank=rank))
        p.emit("MXU.ZERO", acc, desc=dict(rank=rank, stride=stride, pitch=bn))
        for s in steps:
            t = s.tile
            info = dict(rank=rank, k_tile=t, slot=s.slot)
            token = t if s.sync_id is None else s.sync_id
            if s.opcode == "npu.wait":
                p.emit("WAIT", desc=info, token=token)
                continue
            a = kernel.a_slot_offsets[t % len(kernel.a_slot_offsets)]
            b = kernel.b_slot_offsets[t % len(kernel.b_slot_offsets)]
            width = min(bk, ir.k - t * bk) if g.shrink else bk
            info.update(width=width, pitches=[bk, bn], layout=layout, packed=g.weight_packing)
            if s.opcode == "npu.dma_load_2d":
                p.emit(
                    "DMA.MULTICAST" if g.multicast else "DMA.LD.2D.ASYNC",
                    a,
                    b,
                    token=token,
                    desc=dict(
                        info,
                        reuse=g.input_reuse,
                        shared=[g.promote_a, g.promote_b],
                        origin=t * bk,
                        sources=["A", "B"],
                    ),
                )
            elif s.opcode == "npu.mxu_matmul":
                p.emit(
                    "MXU.MATMUL" if first else "MXU.MMA",
                    acc,
                    a,
                    b,
                    flags=1,
                    desc=dict(info, stride=stride, pitch=bn),
                )
                first = False
            else:
                raise ValueError(f"Unselected matrix operation {s.opcode}")
    info = dict(stride=stride, pitch=bn)
    if len(g.partitions) > 1:
        p.emit("SYNC.BARRIER", desc=dict(group=True))
        for peer in range(1, len(g.partitions)):
            p.emit("REDUCE.ADD.F32", acc, acc, desc=dict(info, peer=peer))
        p.emit("SYNC.BARRIER", desc=dict(group=True))
    async_out = g.output_stages > 1
    if ep.bias != "none":
        bs = 4 * bn if ep.bias == "column" else stride
        p.emit("DMA.LD.2D", g.bias_offset, desc=dict(binding="bias", column=ep.bias == "column", stride=bs))
        p.emit(
            "VPU.VADD.F32",
            acc,
            acc,
            g.bias_offset,
            desc=dict(info, rhs_stride=bs, column=ep.bias == "column", overlap=async_out),
        )
    if ep.activation != "none":
        p.emit(
            "VPU.VMAXNUM.F32" if ep.activation == "maxnum" else "VPU.VMAX.F32",
            acc,
            acc,
            desc=dict(info, constants={"1": 0.0}, overlap=async_out),
        )
    p.emit("DMA.ST.2D.ASYNC" if async_out else "DMA.ST.2D", acc, desc=dict(info, binding="C"))
    p.emit("HALT")
    return p
