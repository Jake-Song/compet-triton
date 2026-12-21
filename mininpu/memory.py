"""VMEM transfers, scatter/gather pair descriptors, shared panels and output slots."""

import numpy as np

from .units import Units, _ceil, _indices, _load, layouts


class Transfers(Units):
    def dma(self, i):
        d, core, hw = i.desc, self.core, self.hw
        if "bundle" in d:
            return self.linear(i)
        if i.op == "DMA.STAGE":
            if self.job["stage"]:
                r, c = self.job["origin"]
                size = 0
                for name, use, origin, axis, length in (
                    ("A", d["left"], r, 0, d["height"]),
                    ("B", d["right"], c, 1, d["width"]),
                ):
                    if use:
                        buf = self.mem[name]
                        panel = (buf[r : r + length] if axis == 0 else buf[:, c : c + length]).copy()
                        self.panels[name] = (origin, panel)
                        size += panel.nbytes
                if size > hw.shared_sram_bytes:
                    raise MemoryError("Shared SRAM overflow")
                self.peak_shared = max(self.peak_shared, size)
                self.read += size
                cycles = hw.dma_startup_cycles + _ceil(size, hw.dma_bytes_per_cycle)
                self.stage += cycles
                self.engine.issue(None, "SHARED_DMA", "npu.stage", cycles, tile=self.tile, nbytes=size)
            return
        if "sources" in d:
            return self.pair(i)
        buf = self.mem[d["binding"]]
        load = i.op.startswith("DMA.LD")
        if "shape" in d:
            shape = d["shape"]
            coords = d.get("origin")
            if coords is None:
                coords = [core.regs[k] for k in d["coords"]]
            local = core.view(i.dst, shape, write=load)
        else:
            shape = self.job["extent"]
            coords = self.job["origin"]
            if load:
                if d["column"]:
                    shape, coords = shape[1:], coords[1:]
                local = core.view(i.dst + self.slot * d["stride"], shape, write=True)
            else:
                local = self.acc(i.dst, d)
        external, internal = [], []
        for pos, length, limit in zip(coords, shape, buf.shape, strict=True):
            lo, hi = max(pos, 0), min(pos + length, limit)
            external.append(slice(lo, max(lo, hi)))
            internal.append(slice(lo - pos, max(lo, hi) - pos))
        region = buf[tuple(external)]
        live = local[tuple(internal)]
        size = region.nbytes if "shape" in d else local.nbytes
        cycles = hw.dma_startup_cycles + _ceil(size, hw.dma_bytes_per_cycle) if size else 0
        if load:
            self.read += size
            local.fill(d.get("other", 0.0))
            live[:] = region
            bias = "column" in d
            self.engine.issue(
                self.cid,
                "DMA_LD",
                "npu.dma_load_bias" if bias else "npu.dma_load_tile",
                cycles,
                tile=self.tile,
                nbytes=size,
            )
            if bias:
                self.epilogue += cycles
        else:
            self.written += size
            self.store += cycles
            overlap = i.op.endswith(".ASYNC")
            ready = self.engine.issue(
                self.cid,
                "DMA_ST",
                "npu.dma_store_2d",
                cycles,
                tile=self.tile,
                nbytes=size,
                asynchronous=overlap,
                after=core.chain,
            )
            if overlap:
                start = i.dst + self.slot * d["stride"]
                frozen = live.copy()
                core.outputs[self.slot] = (ready, (start, start + d["stride"]), lambda: np.copyto(region, frozen))
            else:
                region[:] = live

    def pair(self, i):
        d, core, hw = i.desc, self.core, self.hw
        rows, cols = self.job["extent"]
        r, c = self.job["origin"]
        t, start, width = d["k_tile"], d["origin"], d["width"]
        bk, bn = d["pitches"]
        sa, sb = layouts(d)
        hit = "none"
        keep = d["reuse"]
        if keep != "none":
            panel = self.tile[0 if keep == "a" else 1]
            if core.resident.get(t) == panel:
                hit = keep
            core.resident[t] = panel
        writes, spans = [], []
        direct = shared = mcast = 0
        for j, (name, addr, logical, pitch, swizzle) in enumerate(
            ((d["sources"][0], i.dst, (rows, width), bk, sa), (d["sources"][1], i.a, (width, cols), bn, sb))
        ):
            nbytes = 4 * logical[0] * logical[1]
            if hit == ("a", "b")[j]:
                self.reused += nbytes
                continue
            if d["shared"][j]:
                base, src = self.panels[name]
                shared += nbytes
            else:
                base, src = 0, self.mem[name]
                if i.op == "DMA.MULTICAST" and self.job["mask"] & (1 << j):
                    mcast += nbytes
                else:
                    direct += nbytes
            self.a_loads += int(j == 0)
            self.b_loads += int(j == 1)
            key = (name, r if j == 0 else c, start)
            broadcast = i.op == "DMA.MULTICAST" and not d["shared"][j]
            if broadcast and self.job["mask"] & (1 << j) and key in self.broadcasts:
                data = self.broadcasts[key]
            elif j == 0:
                data = src[r - base : r - base + rows, start : start + width]
            elif name in self.packed and not d["shared"][j]:
                data = self.packed[name][t, self.tile[1], :width, :cols]
            else:
                data = src[start : start + width, c - base : c - base + cols]
            if broadcast:
                self.broadcasts[key] = data
            view = core.view(addr, (logical[0], pitch), write=True)
            if any(lo < addr + view.nbytes and addr < hi for lo, hi in spans):
                raise RuntimeError("Overlapping DMA destinations")
            spans.append((addr, addr + view.nbytes))
            writes.append((view, _indices(*logical, swizzle), data, logical))
        self.read += direct
        self.multicast_saved += mcast
        self.shared_read += shared
        reused = 4 * (rows + cols) * width - direct - shared - mcast
        transfer = (
            _ceil(direct, hw.dma_bytes_per_cycle)
            + _ceil(shared, hw.shared_bytes_per_cycle)
            + _ceil(mcast, hw.interconnect_bytes_per_cycle)
        )
        write = 0
        if hw.sram:
            _, stalls = hw.sram.matrix(i.dst, i.a, rows, cols, width, bk, bn, sa, sb, hit, pack_b=d["packed"])
            write = stalls * hw.bank_conflict_penalty
            self.bank_write += write
        ready = self.engine.load(
            self.cid,
            "npu.dma_load_2d",
            transfer + write,
            min_latency=hw.dma_startup_cycles if direct else 0,
            reused_bytes=reused,
            tile=self.tile,
            k_tile=t,
            slot=d["slot"],
            nbytes=direct + shared + mcast,
            shared_bytes=shared + mcast,
            bank_stall_cycles=write,
        )
        if i.token in core.pending:
            raise RuntimeError("DMA token still in use")

        def commit():
            for item in writes:
                _load(*item)

        core.pending[i.token] = (ready, spans, commit)

    def linear(self, i):
        d, hw = i.desc, self.hw
        n = d["tile_elems"]
        load = i.op in ("DMA.LD.ASYNC", "DMA.RELOAD")
        view = self.core.view(i.dst, [n], write=load)
        base = self.idx * self.h["block"]
        start = (0 if d.get("repeat") else base) + d["tile_offset"]
        valid = n if self.length is None else max(0, min(n, self.length - start))
        if "spill_offset" in d:
            off = d["spill_offset"]
            if off < 0 or off % 4 or off + 4 * n > len(self.scratch):
                raise MemoryError("HBM spill buffer out of bounds")
            region = np.frombuffer(self.scratch, np.float32, valid, off)
        else:
            buf = self.mem[d["hbm_param"]].reshape(-1)
            if d.get("scalar") or d.get("broadcast_row"):
                start, valid = self.idx, 1
            region = buf[start : start + valid]
        if load:
            view.fill(d.get("other", 0.0))
            if len(region):
                view[: n if d.get("broadcast_row") else len(region)] = region
        else:
            region[:] = view[: len(region)]
        if not len(region):
            return
        size = region.nbytes
        stall = hw.bank_conflict_penalty * hw.sram.contiguous([i.dst], len(region), write=load) if hw.sram else 0
        cost = hw.dma_startup_cycles + _ceil(size, hw.dma_bytes_per_cycle) + stall
        meta = dict(block=self.idx, bundle=d["bundle"], nbytes=size, bank_stall_cycles=stall)
        if load:
            self.bank_write += stall
            self.engine.load(self.cid, "npu.reread" if d.get("reread") else d["event"], cost, **meta)
            self.read += size
            if d.get("reread"):
                self.reread += size
        else:
            self.bank += stall
            self.engine.issue(self.cid, "DMA_ST", d["event"], cost, asynchronous=True, **meta)
            self.written += size
        if "spill_offset" in d:
            self.spill_cycles += cost
            self.spill_read += size if load else 0
            self.spill_written += 0 if load else size
