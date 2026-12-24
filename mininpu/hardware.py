"""MiniNPU chip components and their mapping to the flat v1 hardware header."""

from dataclasses import asdict, dataclass, replace
from operator import attrgetter
from typing import Literal

from .events import PE_DATAFLOWS, validate_dma
from .fabric import NPUFabricConfig
from .sram import NPUSRAMConfig


@dataclass(frozen=True)
class MXUConfig:
    dim: int = 16
    dataflow: Literal["throughput", "output_stationary", "weight_stationary"] = "throughput"
    mac: Literal["mul_add", "fma"] = "mul_add"

    def __post_init__(self):
        if self.dataflow not in PE_DATAFLOWS:
            raise ValueError(f"pe_dataflow must be one of {PE_DATAFLOWS}")
        if self.mac not in ("mul_add", "fma"):
            raise ValueError("pe_mac must be 'mul_add' or 'fma'")


@dataclass(frozen=True)
class VPUConfig:
    width: int = 128
    op_latency: int = 0


@dataclass(frozen=True)
class VMEMConfig:
    size_bytes: int = 64 * 1024
    layout: NPUSRAMConfig | None = None
    bank_conflict_penalty: int = 4


@dataclass(frozen=True)
class DMAConfig:
    bytes_per_cycle: int = 64
    startup_cycles: int = 100
    channels: int = 1
    queue_depth: int = 0


@dataclass(frozen=True)
class NPUCoreConfig:
    """Resources replicated on each core."""

    mxu: MXUConfig = MXUConfig()
    vpu: VPUConfig = VPUConfig()
    vmem: VMEMConfig = VMEMConfig()
    dma: DMAConfig = DMAConfig()

    def __post_init__(self):
        for unit, expected in ((self.mxu, MXUConfig), (self.vpu, VPUConfig),
                               (self.vmem, VMEMConfig), (self.dma, DMAConfig)):
            if not isinstance(unit, expected):
                raise TypeError(f"Expected {expected.__name__}")


@dataclass(frozen=True)
class SharedSRAMConfig:
    size_bytes: int = 0
    bytes_per_cycle: int = 256


@dataclass(frozen=True)
class InterconnectConfig:
    startup_cycles: int = 20
    bytes_per_cycle: int = 128


@dataclass(frozen=True)
class NPUHardwareSpec:
    """A homogeneous chip. Compiler policies and trace controls live outside the chip."""

    name: str = "minitpu-mxu-v1"
    num_cores: int = 1
    core: NPUCoreConfig = NPUCoreConfig()
    shared_sram: SharedSRAMConfig = SharedSRAMConfig()
    interconnect: InterconnectConfig = InterconnectConfig()
    fabric: NPUFabricConfig | None = None

    def __post_init__(self):
        for unit, expected in ((self.core, NPUCoreConfig), (self.shared_sram, SharedSRAMConfig),
                               (self.interconnect, InterconnectConfig)):
            if not isinstance(unit, expected):
                raise TypeError(f"Expected {expected.__name__}")

    def validate(self):
        core = self.core
        validate_dma(core.dma.channels, core.dma.queue_depth)
        if core.vmem.layout is not None and not isinstance(core.vmem.layout, NPUSRAMConfig):
            raise TypeError("Expected NPUSRAMConfig for sram")
        if self.fabric is not None and not isinstance(self.fabric, NPUFabricConfig):
            raise TypeError("Expected NPUFabricConfig for fabric")
        for key in ("mxu_dim", "vpu_width", "num_cores", "vmem_size_bytes", "dma_bytes_per_cycle",
                    "shared_bytes_per_cycle", "interconnect_bytes_per_cycle"):
            value = self.v1_value(key)
            if type(value) is not int or not 1 <= value <= 2**31 - 1:
                raise ValueError(f"{key} must be a positive 32-bit integer")
        for key in ("dma_startup_cycles", "vpu_op_latency", "bank_conflict_penalty",
                    "shared_sram_bytes", "interconnect_startup_cycles"):
            value = self.v1_value(key)
            if type(value) is not int or not 0 <= value <= 2**31 - 1:
                raise ValueError(f"{key} must be a nonnegative 32-bit integer")
        if self.fabric and self.fabric.hbm.memory_node >= self.num_cores:
            raise ValueError("memory_node must be an active core ID")

    def v1_value(self, key):
        return _V1_GETTERS[key](self)

    def v1_config(self):
        """Include defaults so replay overrides can reset a non-default binary."""
        self.validate()
        result = {key: read(self) for key, read in _V1_GETTERS.items()}
        if self.core.vmem.layout is not None:
            result["sram"] = asdict(self.core.vmem.layout)
        if self.fabric is not None:
            result["fabric"] = self.fabric.v1_config()
        return result

    def with_v1_fields(self, changes):
        """Apply legacy keyword arguments without replacing unrelated components."""
        def update(unit, path, value):
            key, _, rest = path.partition(".")
            if rest:
                value = update(getattr(unit, key), rest, value)
            return replace(unit, **{key: value})

        chip = self
        for key, value in changes.items():
            if key not in _V1_PATHS:
                raise TypeError(f"Unknown hardware option {key!r}")
            chip = update(chip, _V1_PATHS[key], value)
        return chip


# The compiler, standalone runtime and compatibility constructors share this ABI.
_V1_PATHS = {
    "name": "name",
    "num_cores": "num_cores",
    "mxu_dim": "core.mxu.dim",
    "pe_dataflow": "core.mxu.dataflow",
    "pe_mac": "core.mxu.mac",
    "vpu_width": "core.vpu.width",
    "vpu_op_latency": "core.vpu.op_latency",
    "vmem_size_bytes": "core.vmem.size_bytes",
    "bank_conflict_penalty": "core.vmem.bank_conflict_penalty",
    "sram": "core.vmem.layout",
    "dma_channels": "core.dma.channels",
    "dma_queue_depth": "core.dma.queue_depth",
    "dma_bytes_per_cycle": "core.dma.bytes_per_cycle",
    "dma_startup_cycles": "core.dma.startup_cycles",
    "shared_sram_bytes": "shared_sram.size_bytes",
    "shared_bytes_per_cycle": "shared_sram.bytes_per_cycle",
    "interconnect_startup_cycles": "interconnect.startup_cycles",
    "interconnect_bytes_per_cycle": "interconnect.bytes_per_cycle",
    "fabric": "fabric",
}
_V1_GETTERS = {key: attrgetter(path) for key, path in _V1_PATHS.items()}
