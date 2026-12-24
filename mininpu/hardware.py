"""MiniNPU chip components and their mapping to the flat v1 hardware header."""

from dataclasses import MISSING, asdict, dataclass, fields, replace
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
    a_fifo_depth: int = 2
    b_fifo_depth: int = 2

    def __post_init__(self):
        for name in ("a_fifo_depth", "b_fifo_depth"):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= 2**31 - 1:
                raise ValueError(f"{name} must be a positive 32-bit integer")
        if self.dataflow not in PE_DATAFLOWS:
            raise ValueError(f"pe_dataflow must be one of {PE_DATAFLOWS}")
        if self.mac not in ("mul_add", "fma"):
            raise ValueError("pe_mac must be 'mul_add' or 'fma'")


def _check_fields(config, minimum=0):
    for field in fields(config):
        value = getattr(config, field.name)
        if type(value) is not int or not minimum <= value <= 2**31 - 1:
            raise ValueError(f"{type(config).__name__}.{field.name} must be an integer in [{minimum}, 2147483647]")


@dataclass(frozen=True)
class ExecutionUnitConfig:
    """One class of parallel pipelines. Latency includes the first issue cycle."""

    width: int = 128
    latency: int = 1
    count: int = 1
    initiation_interval: int = 1
    operand_buffer_depth: int = 1
    result_buffer_depth: int = 1

    def __post_init__(self):
        _check_fields(self, 1)
        if self.lanes > 2**31 - 1:
            raise ValueError("Execution unit width times count exceeds 32-bit range")

    @property
    def lanes(self):
        return self.width * self.count


def _legacy_latency(extra):
    if type(extra) is not int or not 0 <= extra < 2**31 - 1:
        raise ValueError("vpu_op_latency must be a nonnegative integer below INT32_MAX")
    return extra + 1


@dataclass(frozen=True, init=False)
class VPUConfig:
    """Physical vector pipelines. Flat width and op_latency configure all six."""

    fp_alu: ExecutionUnitConfig
    int_alu: ExecutionUnitConfig
    fma: ExecutionUnitConfig
    sfu: ExecutionUnitConfig
    reduction: ExecutionUnitConfig
    permutation: ExecutionUnitConfig

    def __init__(self, width=MISSING, op_latency=MISSING, *,
                 fp_alu: ExecutionUnitConfig = ExecutionUnitConfig(),
                 int_alu: ExecutionUnitConfig = ExecutionUnitConfig(),
                 fma: ExecutionUnitConfig = ExecutionUnitConfig(),
                 sfu: ExecutionUnitConfig = ExecutionUnitConfig(),
                 reduction: ExecutionUnitConfig = ExecutionUnitConfig(),
                 permutation: ExecutionUnitConfig = ExecutionUnitConfig()):
        # The original flat arguments are global overrides, including when
        # dataclasses.replace supplies the six existing pipelines.
        overrides = {}
        if width is not MISSING:
            overrides.update(width=width, count=1)
        if op_latency is not MISSING:
            overrides["latency"] = _legacy_latency(op_latency)
        for field, unit in zip(fields(self), (fp_alu, int_alu, fma, sfu, reduction, permutation), strict=True):
            if not isinstance(unit, ExecutionUnitConfig):
                raise TypeError(f"VPU {field.name} requires ExecutionUnitConfig")
            object.__setattr__(self, field.name, replace(unit, **overrides) if overrides else unit)

    @property
    def width(self):
        return self.fp_alu.lanes

    @property
    def op_latency(self):
        return self.fp_alu.latency - 1


@dataclass(frozen=True)
class ControlUnitConfig:
    """Vector issue, dependency tracking and control timing. Zero capacities mean unbounded in v1."""

    branch_latency: int = 0
    loop_latency: int = 0
    loop_stack_depth: int = 0
    instruction_capacity: int = 0
    vpu_issue_width: int = 2
    vpu_queue_depth: int = 8
    scoreboard_entries: int = 16

    def __post_init__(self):
        _check_fields(self)
        if not self.vpu_issue_width:
            raise ValueError("vpu_issue_width must be positive")


@dataclass(frozen=True)
class ScalarUnitConfig:
    """Blocking register operations, including address arithmetic."""

    alu_latency: int = 0
    mul_latency: int = 0
    div_latency: int = 0

    def __post_init__(self):
        _check_fields(self)


@dataclass(frozen=True)
class RegisterFileConfig:
    """Per-core scalar slots and optional write-through vector register file."""

    scalar_registers: int = 0
    vector_registers: int = 8
    vector_register_bytes: int = 512
    vector_read_ports: int = 2
    vector_write_ports: int = 1
    forwarding_latency: int = 0

    def __post_init__(self):
        _check_fields(self)
        if not self.vector_register_bytes or self.vector_register_bytes % 4:
            raise ValueError("vector_register_bytes must be a positive multiple of 4")
        if not self.vector_read_ports or not self.vector_write_ports:
            raise ValueError("vector_read_ports and vector_write_ports must be positive")


def normalize_core_config(config):
    """Expand old v1 headers without mutating the image or accepting partial unit tables."""
    for name, default in (("mxu_a_fifo_depth", 2), ("mxu_b_fifo_depth", 2), ("dma_fifo_depth", 2)):
        value = config.setdefault(name, default)
        if type(value) is not int or not 1 <= value <= 2**31 - 1:
            raise ValueError(f"{name} must be a positive 32-bit integer")
    for name, default in (("dma_sram_bytes_per_cycle", 64), ("dma_burst_bytes", 256)):
        value = config.setdefault(name, default)
        if type(value) is not int or not 4 <= value <= 2**31 - 1 or value % 4:
            raise ValueError(f"{name} must be a positive 32-bit multiple of 4")
    if "vpu_units" in config:
        table = config["vpu_units"]
        if not isinstance(table, dict) or set(table) != {f.name for f in fields(VPUConfig)}:
            raise ValueError("Invalid vpu_units table")
        vpu = VPUConfig(**{name: ExecutionUnitConfig(**unit) for name, unit in table.items()})
    else:
        vpu = VPUConfig(config["vpu_width"], config.get("vpu_op_latency", 0))
    # The full table is authoritative for both the vector and GEMM clocks.
    config.update(vpu_units=asdict(vpu), vpu_width=vpu.width, vpu_op_latency=vpu.op_latency)
    for name, cls in (("control", ControlUnitConfig), ("scalar", ScalarUnitConfig),
                      ("register_file", RegisterFileConfig)):
        config[name] = asdict(cls(**config.get(name, {})))


@dataclass(frozen=True)
class VMEMConfig:
    size_bytes: int = 64 * 1024
    layout: NPUSRAMConfig = NPUSRAMConfig()
    bank_conflict_penalty: int = 4

    def __post_init__(self):
        if not isinstance(self.layout, NPUSRAMConfig):
            raise TypeError("VMEM layout requires NPUSRAMConfig. Set contention in NPUSimulationOptions.")


@dataclass(frozen=True)
class DMAConfig:
    bytes_per_cycle: int = 64
    startup_cycles: int = 100
    channels: int = 1
    queue_depth: int = 0
    fifo_depth: int = 2
    sram_bytes_per_cycle: int = 64
    burst_bytes: int = 256

    def __post_init__(self):
        for name in ("sram_bytes_per_cycle", "burst_bytes"):
            value = getattr(self, name)
            if type(value) is not int or not 4 <= value <= 2**31 - 1 or value % 4:
                raise ValueError(f"{name} must be a positive 32-bit multiple of 4")
        if type(self.fifo_depth) is not int or not 1 <= self.fifo_depth <= 2**31 - 1:
            raise ValueError("fifo_depth must be a positive 32-bit integer")


@dataclass(frozen=True)
class NPUCoreConfig:
    """Resources replicated on each core."""

    mxu: MXUConfig = MXUConfig()
    vpu: VPUConfig = VPUConfig()
    vmem: VMEMConfig = VMEMConfig()
    dma: DMAConfig = DMAConfig()
    control: ControlUnitConfig = ControlUnitConfig()
    scalar: ScalarUnitConfig = ScalarUnitConfig()
    register_file: RegisterFileConfig = RegisterFileConfig()

    def __post_init__(self):
        for unit, expected in ((self.mxu, MXUConfig), (self.vpu, VPUConfig),
                               (self.vmem, VMEMConfig), (self.dma, DMAConfig),
                               (self.control, ControlUnitConfig), (self.scalar, ScalarUnitConfig),
                               (self.register_file, RegisterFileConfig)):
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
    fabric: NPUFabricConfig = NPUFabricConfig()

    def __post_init__(self):
        for unit, expected in ((self.core, NPUCoreConfig), (self.shared_sram, SharedSRAMConfig),
                               (self.interconnect, InterconnectConfig), (self.fabric, NPUFabricConfig)):
            if not isinstance(unit, expected):
                raise TypeError(f"Expected {expected.__name__}")

    def validate(self):
        core = self.core
        validate_dma(core.dma.channels, core.dma.queue_depth)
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
        if self.fabric.hbm.memory_node >= self.num_cores:
            raise ValueError("memory_node must be an active core ID")

    def v1_value(self, key):
        return _V1_GETTERS[key](self)

    def v1_config(self):
        """Include defaults so replay overrides can reset a non-default binary."""
        self.validate()
        result = {key: read(self) for key, read in _V1_GETTERS.items()}
        result["vpu_units"] = asdict(self.core.vpu)
        result["control"] = asdict(self.core.control)
        result["scalar"] = asdict(self.core.scalar)
        result["register_file"] = asdict(self.core.register_file)
        result["sram"] = asdict(self.core.vmem.layout)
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
    "mxu_a_fifo_depth": "core.mxu.a_fifo_depth",
    "mxu_b_fifo_depth": "core.mxu.b_fifo_depth",
    "dma_fifo_depth": "core.dma.fifo_depth",
    "dma_sram_bytes_per_cycle": "core.dma.sram_bytes_per_cycle",
    "dma_burst_bytes": "core.dma.burst_bytes",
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
