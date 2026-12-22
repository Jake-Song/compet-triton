"""Operand conventions shared by TTIR selection, VLIW printing and execution."""

MATH_UNARY = (
    "sin cos tan asin acos atan sinh cosh erf erfc exp2 log2 expm1 log1p "
    "reciprocal floor ceil round trunc sign isinf isnan"
).split()
UNARY = {
    **{name: f"math.{name}" for name in MATH_UNARY},
    "neg": "arith.negf", "abs": "math.absf", "exp": "math.exp", "log": "math.log",
    "sqrt": "math.sqrt", "rsqrt": "math.rsqrt", "tanh": "math.tanh", "sigmoid": "tt.sigmoid",
}
CMPF = {
    "lt": "arith.cmpf_lt", "le": "arith.cmpf_le", "gt": "arith.cmpf_gt",
    "ge": "arith.cmpf_ge", "eq": "arith.cmpf_eq", "ne": "arith.cmpf_ne",
}
REDUCTIONS = ("sum", "mean", "max", "min")
VPU_OPS = {
    "arith.addf": "npu.vpu_add", "arith.subf": "npu.vpu_sub",
    "arith.mulf": "npu.vpu_mul", "arith.divf": "npu.vpu_div",
    "arith.maximumf": "npu.vpu_max", "arith.minimumf": "npu.vpu_min",
    "math.atan2": "npu.vpu_atan2", "arith.remf": "npu.vpu_fmod",
    "math.powf": "npu.vpu_pow", "arith.fma": "npu.vpu_fma",
    "arith.select": "npu.vpu_select",
    **{op: f"npu.vpu_cmp{pred}" for pred, op in CMPF.items()},
    **{op: f"npu.vpu_{name}" for name, op in UNARY.items()},
    **{f"tt.reduce_{name}": f"npu.vpu_reduce_{name}" for name in REDUCTIONS},
}


def operand_roles(opcode: str) -> tuple[str, ...]:
    if opcode == "npu.vpu_fma":
        return ("a", "b", "c")
    if opcode == "npu.vpu_select":
        return ("cond", "lhs", "rhs")
    if opcode.removeprefix("npu.vpu_") in UNARY or opcode.startswith("npu.vpu_reduce_"):
        return ("lhs",)
    return ("lhs", "rhs")
