"""Assemble, disassemble, or execute an image on the MiniNPU C++ simulator."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import NPUSimulator, assemble, disassemble
from .events import critical_path
from .options import CONTENTION_FIELDS, NPUSimulationOptions


def main():
    parser = argparse.ArgumentParser(prog="python -m mininpu")
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("asm", "disasm", "run"):
        cmd = sub.add_parser(action)
        cmd.add_argument("source", type=Path)
        if action == "run":
            cmd.add_argument("inputs", type=Path, help="NPZ with argument names or model input indices")
            cmd.add_argument("--grid", nargs="+", type=int, default=[1])
            cmd.add_argument("--trace", type=Path)
            for field in CONTENTION_FIELDS:
                cmd.add_argument("--" + field.replace("_", "-"), action=argparse.BooleanOptionalAction,
                                 default=True, help="Include this source of contention (default: enabled)")
            cmd.add_argument("--mxu-input-model", choices=("interval", "cycle"))
            cmd.add_argument("--dma-access-model", choices=("interval", "cycle"))
            cmd.add_argument("--vector-forwarding", action="store_true", help="Forward vector results in cycle mode")
            cmd.add_argument("--vpu-out-of-order", action="store_true", help="Issue ready independent VPU instructions")
            cmd.add_argument("--sram-access-model", choices=("interval", "cycle"),
                             default=NPUSimulationOptions.sram_access_model,
                             help="Common SRAM timing model (default: %(default)s)")
            cmd.add_argument("--vpu-pipelining", action=argparse.BooleanOptionalAction, default=True,
                             help="Enable pipelined vector execution and concurrent issue")
            cmd.add_argument("--check-bits", action="store_true", help="Verify results with the integer reference")
        cmd.add_argument("output", type=Path)
    opts = parser.parse_args()
    if opts.action == "asm":
        assemble(opts.source.read_text()).save(opts.output)
    elif opts.action == "disasm":
        opts.output.write_text(disassemble(opts.source.read_bytes()))
    else:
        sim = NPUSimulator().load_binary(opts.source)
        with np.load(opts.inputs, allow_pickle=False) as inputs:
            values = {}
            for key in sim.h["args"]:
                if str(key) in inputs:
                    value = inputs[str(key)]
                    values[key] = value if value.ndim else value.item()
        sim.bind_inputs(values)
        options = NPUSimulationOptions(trace=opts.trace is not None, check_bits=opts.check_bits,
                                       mxu_input_model=opts.mxu_input_model,
                                       dma_access_model=opts.dma_access_model,
                                       vector_forwarding=opts.vector_forwarding,
                                       vpu_out_of_order=opts.vpu_out_of_order,
                                       sram_access_model=opts.sram_access_model,
                                       vpu_pipelining=opts.vpu_pipelining,
                                       **{field: getattr(opts, field) for field in CONTENTION_FIELDS})
        stats = sim.run(grid=opts.grid, simulation=options)
        with opts.output.open("wb") as f:
            np.savez(f, **{str(key): sim.read_output(key) for key in sim.h["outputs"]})
        if opts.trace:
            opts.trace.write_text(
                json.dumps(dict(contention=stats.contention, vpuPipelining=stats.vpu_pipelining,
                                sramAccessModel=stats.sram_access_model,
                                mxuInputModel=stats.mxu_input_model, dmaAccessModel=stats.dma_access_model,
                                vectorForwarding=stats.vector_forwarding, vpuOutOfOrder=stats.vpu_out_of_order,
                                vpuCoissued=stats.vpu_coissued_instructions, vpuOverlap=stats.vpu_overlap_cycles,
                                issued=sim.history, events=[asdict(e) for e in stats.timeline],
                                critical_path=[asdict(step) for step in critical_path(stats.timeline)]))
            )
        if opts.check_bits:
            print("Bit-exact verification passed")
        print("Virtual cycles", stats.total_cycles if hasattr(stats, "total_cycles") else stats.vliw_cycles)


if __name__ == "__main__":
    main()
