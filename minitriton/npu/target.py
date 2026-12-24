"""Bind compiler policy to a standalone MiniNPU hardware specification."""

from dataclasses import dataclass, fields, replace

from mininpu.hardware import NPUHardwareSpec


@dataclass(frozen=True)
class NPUCompilerPolicy:
    tile_elems: int = 256
    allow_spill: bool = False
    bank_aware: bool = True
    reorder_vpu: bool = False

    def validate(self):
        if type(self.tile_elems) is not int or not 1 <= self.tile_elems <= 2**31 - 1:
            raise ValueError("tile_elems must be a positive 32-bit integer")
        for key in ("allow_spill", "reorder_vpu", "bank_aware"):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"{key} must be boolean")


_POLICY_FIELDS = frozenset(f.name for f in fields(NPUCompilerPolicy))


@dataclass(frozen=True, init=False)
class NPUTargetConfig:
    """A compiler target. The flat v1 arguments remain accepted for existing programs."""

    hardware: NPUHardwareSpec
    policy: NPUCompilerPolicy

    _positional = (
        "name", "vmem_size_bytes", "vpu_width", "tile_elems", "dma_bytes_per_cycle",
        "dma_startup_cycles", "vpu_op_latency", "allow_spill", "sram", "bank_conflict_penalty",
        "bank_aware", "dma_channels", "dma_queue_depth", "reorder_vpu", "mxu_dim", "num_cores",
        "shared_sram_bytes", "shared_bytes_per_cycle", "interconnect_startup_cycles",
        "interconnect_bytes_per_cycle", "fabric", "pe_dataflow", "pe_mac",
    )

    def __init__(self, *args, hardware=NPUHardwareSpec(), policy=NPUCompilerPolicy(), **legacy):
        if not isinstance(hardware, NPUHardwareSpec) or not isinstance(policy, NPUCompilerPolicy):
            raise TypeError("Expected NPUHardwareSpec hardware and NPUCompilerPolicy policy")
        if len(args) > len(self._positional):
            raise TypeError(f"Too many positional arguments for {type(self).__name__}")
        for key, value in zip(self._positional, args):
            if key in legacy:
                raise TypeError(f"Multiple values for {key}")
            legacy[key] = value
        changes = {key: legacy.pop(key) for key in _POLICY_FIELDS.intersection(legacy)}
        object.__setattr__(self, "hardware", hardware.with_v1_fields(legacy) if legacy else hardware)
        object.__setattr__(self, "policy", replace(policy, **changes) if changes else policy)

    def __getattr__(self, key):
        # Only legacy callers need the flattened names.
        if key in _POLICY_FIELDS:
            return getattr(self.policy, key)
        if key not in ("hardware", "policy"):
            try:
                return self.hardware.v1_value(key)
            except KeyError:
                pass
        raise AttributeError(key)

    def validate(self):
        self.hardware.validate()
        self.policy.validate()

    def with_policy(self, **changes):
        return replace(self, policy=replace(self.policy, **changes))


@dataclass(frozen=True, init=False)
class NPUMatMulHWConfig(NPUTargetConfig):
    """Compatibility constructor retaining the original positional argument order."""

    _positional = (
        "name", "vmem_size_bytes", "mxu_dim", "dma_startup_cycles", "dma_bytes_per_cycle",
        "bank_conflict_penalty", "vpu_width", "num_cores", "shared_sram_bytes", "shared_bytes_per_cycle",
        "interconnect_startup_cycles", "interconnect_bytes_per_cycle", "sram", "dma_channels",
        "dma_queue_depth", "fabric", "pe_dataflow", "pe_mac",
    )


def as_target(config: NPUTargetConfig | NPUHardwareSpec | None) -> NPUTargetConfig:
    if config is None:
        return NPUTargetConfig()
    if isinstance(config, NPUHardwareSpec):
        return NPUTargetConfig(hardware=config)
    if not isinstance(config, NPUTargetConfig):
        raise TypeError("Expected NPUTargetConfig or NPUHardwareSpec")
    return config
