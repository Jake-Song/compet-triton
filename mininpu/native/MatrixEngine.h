// The MLIR scheduler and the ISA interpreter issue the same timed operations.
// Only the ISA interpreter reads or writes the underlying FP32 data.
#pragma once
#include "Timing.h"

namespace npu {
struct MatrixMetrics {
  int64_t sharedBytes = 0, hbmRead = 0, mxu = 0, bank = 0, writeStalls = 0;
  int64_t peTiles = 0, peWavefront = 0, pePreload = 0;
  int64_t epilogue = 0, store = 0, reduction = 0, staging = 0, reused = 0, multicastSaved = 0;
  int64_t makespan = 0, wait = 0, queue = 0, outputWait = 0;
  int64_t hbmService = 0, nocBytes = 0, busiestLink = 0, hbmWait = 0, linkWait = 0;

  // Independent single-core tiles have no work in flight across a boundary.
  void repeat(const MatrixMetrics &tile, int64_t copies) {
    mxu += tile.mxu * copies;
    peTiles += tile.peTiles * copies;
    peWavefront += tile.peWavefront * copies;
    pePreload += tile.pePreload * copies;
    bank += tile.bank * copies;
    writeStalls += tile.writeStalls * copies;
    hbmRead += tile.hbmRead * copies;
    epilogue += tile.epilogue * copies;
    store += tile.store * copies;
    wait += tile.wait * copies;
    queue += tile.queue * copies;
    makespan += tile.makespan * copies;
  }
};

class MatrixEngine : public Timing {
  Hardware hw;
  MatrixMetrics totals;
  // Only the greedy assignment pass needs a distance estimate before the
  // full dispatch is known. Actual scoring always uses the event queue.
  FabricSpec placement{};

public:
  MatrixEngine(Hardware hw, FabricSpec fabric, int64_t routing, int64_t cores, int64_t channels,
               int64_t depth)
      : Timing(fabric, routing, cores, channels, depth, hw.startup, hw.layout, hw.bandwidth), hw(hw) {}

  void estimateDistances(FabricSpec spec) { placement = spec; }

  void beginPartition(int64_t core, const MatrixStep &first) {
    if (!placement.hbm) return;
    auto delay = placement.service(first.direct) + placement.transit(placement.home, core, first.bytes());
    auto slack = first.direct ? std::max<int64_t>(0, hw.startup - first.transfer) : 0;
    arrive(core, cursor(core) + std::max<int64_t>(0, delay - slack), false);
  }

  void stagePanel(int64_t bytes) {
    totals.sharedBytes = std::max(totals.sharedBytes, bytes);
    totals.hbmRead += bytes;
    totals.staging += hw.dma(bytes);
    stage(bytes, hw.dma(bytes) + placement.service(bytes));
  }

  Id loadPair(int64_t core, const MatrixStep &s) {
    totals.hbmRead += s.direct;
    totals.multicastSaved += s.multicast;
    totals.reused += s.reused;
    totals.writeStalls += s.write;
    return load(core, s);
  }

  void compute(int64_t core, const MatrixStep &s) {
    totals.mxu += s.pe.cycles;
    totals.peTiles += s.pe.tiles;
    totals.peWavefront += s.pe.wavefront;
    totals.pePreload += s.pe.preload;
    totals.bank += s.bank;
    issue(core, MXU, s.compute());
  }

  void reduce(int64_t owner, int64_t peer, int64_t count) {
    int64_t bytes = 4 * count;
    issue(owner, Peer, hw.peer(bytes) + placement.transit(peer, owner, bytes), bytes, 0, false, 0, peer);
    issue(owner, VPU, hw.vector(count));
    totals.reduction += hw.peer(bytes) + hw.vector(count);
  }

  void bias(int64_t core, int64_t bytes) {
    totals.hbmRead += bytes;
    totals.epilogue += hw.dma(bytes);
    issue(core, Load,
          hw.dma(bytes) + placement.service(bytes) + placement.transit(placement.home, core, bytes), bytes,
          bytes);
  }

  Id epilogue(int64_t core, int64_t count, bool overlap, Id after = 0) {
    totals.epilogue += hw.vector(count);
    return issue(core, VPU, hw.vector(count), 0, 0, overlap, after);
  }

  Id store(int64_t core, int64_t bytes, bool overlap, Id after) {
    totals.store += hw.dma(bytes);
    auto done = issue(core, Store, hw.dma(bytes), bytes, 0, overlap, after);
    if (placement.hbm)
      return arrive(core, done + placement.transit(core, placement.home, bytes) + placement.service(bytes),
                    overlap);
    return done;
  }

  MatrixMetrics complete() {
    totals.makespan = finish();
    totals.wait = inputWait;
    totals.queue = queueWait;
    totals.outputWait = outputWait;
    totals.hbmService = hbmService;
    totals.hbmWait = hbmWait;
    totals.nocBytes = nocBytes;
    totals.linkWait = linkWait;
    totals.busiestLink = busiestLink;
    return totals;
  }
};
} // namespace npu
