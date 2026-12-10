"""NVIDIA Turing (sm_75, RTX 2080 SUPER) target model & occupancy/cost calculator."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SM75Target:
    """Hardware parameters and analytical occupancy model for NVIDIA sm_75 (Turing TU104)."""

    name: str = "NVIDIA GeForce RTX 2080 SUPER"
    arch: str = "sm_75"
    ptx_version: str = "8.0"
    num_sms: int = 48
    warp_size: int = 32
    max_threads_per_block: int = 1024
    max_threads_per_sm: int = 1024
    max_warps_per_sm: int = 32
    max_blocks_per_sm: int = 16
    max_regs_per_sm: int = 65536
    max_regs_per_block: int = 65536
    max_regs_per_thread: int = 255
    reg_alloc_granularity: int = 256  # registers per warp allocation unit
    warp_alloc_granularity: int = 4   # 4 sub-partitions per Turing SM
    default_smem_per_block: int = 49152
    max_smem_per_sm: int = 65536
    smem_alloc_granularity: int = 256
    smem_num_banks: int = 32
    smem_bank_width_bytes: int = 4
    l2_cache_bytes: int = 4 * 1024 * 1024
    peak_bandwidth_gbps: float = 496.06
    peak_fp32_tflops: float = 11.34
    peak_fp16_acc32_tflops: float = 45.34
    peak_fp16_acc16_tflops: float = 90.68
    supports_cp_async: bool = False
    supports_ldmatrix: bool = True
    supports_mma_m16n8k8: bool = True

    def align_up(self, value: int, granularity: int) -> int:
        return ((value + granularity - 1) // granularity) * granularity

    def regs_per_warp(self, regs_per_thread: int) -> int:
        raw = regs_per_thread * self.warp_size
        return self.align_up(raw, self.reg_alloc_granularity)

    def max_active_blocks(
        self,
        threads_per_block: int,
        regs_per_thread: int,
        smem_bytes: int = 0,
    ) -> int:
        """Compute active CTAs/SM on Turing sm_75 considering warps, registers, and shared mem."""
        if threads_per_block <= 0 or threads_per_block > self.max_threads_per_block:
            return 0
        warps_per_block = (threads_per_block + self.warp_size - 1) // self.warp_size
        # 1. Warp limit
        blocks_by_warps = self.max_warps_per_sm // warps_per_block

        # 2. Register limit (Turing has 4 sub-partitions, 16384 regs each)
        regs_per_thread = max(1, min(regs_per_thread, self.max_regs_per_thread))
        regs_warp = self.regs_per_warp(regs_per_thread)
        regs_per_subpart = self.max_regs_per_sm // self.warp_alloc_granularity
        max_warps_per_subpart = regs_per_subpart // regs_warp
        max_warps_by_regs = max_warps_per_subpart * self.warp_alloc_granularity
        blocks_by_regs = max_warps_by_regs // warps_per_block

        # 3. Shared memory limit (64KB total per SM on Turing)
        if smem_bytes > self.max_smem_per_sm:
            return 0
        if smem_bytes > 0:
            aligned_smem = self.align_up(smem_bytes, self.smem_alloc_granularity)
            blocks_by_smem = self.max_smem_per_sm // aligned_smem
        else:
            blocks_by_smem = self.max_blocks_per_sm

        return min(
            self.max_blocks_per_sm,
            blocks_by_warps,
            blocks_by_regs,
            blocks_by_smem,
        )

    def occupancy(
        self,
        threads_per_block: int,
        regs_per_thread: int,
        smem_bytes: int = 0,
    ) -> float:
        """Theoretical warp occupancy in [0.0, 1.0]."""
        blocks = self.max_active_blocks(threads_per_block, regs_per_thread, smem_bytes)
        warps_per_block = (threads_per_block + self.warp_size - 1) // self.warp_size
        return (blocks * warps_per_block) / self.max_warps_per_sm

    def optimal_maxrregcount(
        self,
        threads_per_block: int,
        target_blocks_per_sm: int,
    ) -> int:
        """Return the maximum register budget per thread to hit target_blocks_per_sm."""
        warps_per_block = (threads_per_block + self.warp_size - 1) // self.warp_size
        target_warps = warps_per_block * target_blocks_per_sm
        if target_warps <= 0 or target_warps > self.max_warps_per_sm:
            return self.max_regs_per_thread
        warps_per_subpart = (target_warps + self.warp_alloc_granularity - 1) // self.warp_alloc_granularity
        regs_per_subpart = self.max_regs_per_sm // self.warp_alloc_granularity
        regs_per_warp = (regs_per_subpart // warps_per_subpart)
        regs_per_warp = (regs_per_warp // self.reg_alloc_granularity) * self.reg_alloc_granularity
        # Turing allocates registers in multiples of 8 per thread
        budget = min(self.max_regs_per_thread, (regs_per_warp // self.warp_size) & ~7)
        return max(24, budget)


SM75 = SM75Target()
