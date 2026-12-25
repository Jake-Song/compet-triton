"""Compare public tensor operations in the DSL and both TorchDynamo backends.

Run with python -m examples.torch_op_parity [--json]. The DSL expressions below
are independent of the Linalg-to-DSL printer. The CLI and pytest share cases.
"""

import argparse
import ast
from dataclasses import dataclass
import json
import sys
from typing import Callable

import torch
import torch.nn.functional as F

import minitriton as mt
from minitriton.frontend.ast_to_ttir import ParamSpec
from minitriton.ir.types import BUFFER_TYPES, PointerType, TensorType


# Classify these explicitly. A new public symbol must be tested or classified.
TYPES = {"constexpr", "float32", "float16", "bfloat16", "int32", "int64", "bool_"}
KERNEL_ONLY = {
    "program_id", "num_programs", "make_block_ptr", "advance", "load", "store", "load_tile", "store_tile",
    "atomic_add", "atomic_and", "atomic_cas", "atomic_max", "atomic_min", "atomic_or", "atomic_xchg", "atomic_xor",
}
PATHS = ("dsl", "npu_backend", "DSLBackend")


@dataclass(frozen=True)
class Case:
    name: str
    expression: str
    eager: Callable
    inputs: tuple[torch.Tensor, ...]
    # The DSL returns int32 positions. PyTorch's index ABI requires int64.
    indices: tuple[int, ...] = ()


def cases():
    """Small deterministic examples with distinct values along ordering axes."""
    x = torch.tensor([[0.5, -0.7, 0.2, -0.4, 0.9], [-0.3, 0.6, -0.8, 0.1, 0.7],
                      [0.8, 0.3, 0.4, -0.6, -0.5]])
    y = x.abs() + 0.25
    positive = (y,)
    unary = (x,)
    pair = (x, y)
    ids = torch.tensor([[3, 1], [4, 0], [2, 3]])
    rows = torch.tensor([2, 0, 2])
    w = torch.arange(20, dtype=torch.float32).reshape(5, 4) / 16
    batch = (x.repeat(2, 1, 1), w.repeat(2, 1, 1))
    for name, fn in [
        ("abs", lambda x: torch.abs(x)), ("neg", lambda x: torch.neg(x)),
        ("sin", lambda x: torch.sin(x)), ("cos", lambda x: torch.cos(x)),
        ("tan", lambda x: torch.tan(x)), ("asin", lambda x: torch.asin(x)),
        ("acos", lambda x: torch.acos(x)), ("atan", lambda x: torch.atan(x)),
        ("sinh", lambda x: torch.sinh(x)), ("cosh", lambda x: torch.cosh(x)),
        ("erf", lambda x: torch.erf(x)), ("erfc", lambda x: torch.erfc(x)),
        ("exp", lambda x: torch.exp(x)), ("exp2", lambda x: torch.exp2(x)),
        ("expm1", lambda x: torch.expm1(x)), ("log", lambda x: torch.log(x)),
        ("log2", lambda x: torch.log2(x)), ("log1p", lambda x: torch.log1p(x)),
        ("sqrt", lambda x: torch.sqrt(x)), ("rsqrt", lambda x: torch.rsqrt(x)),
        ("reciprocal", lambda x: torch.reciprocal(x)), ("floor", lambda x: torch.floor(x)),
        ("ceil", lambda x: torch.ceil(x)), ("round", lambda x: torch.round(x)),
        ("trunc", lambda x: torch.trunc(x)), ("sign", lambda x: torch.sign(x)),
        ("isinf", lambda x: torch.isinf(x)), ("isnan", lambda x: torch.isnan(x)),
        ("tanh", lambda x: torch.tanh(x)), ("sigmoid", lambda x: torch.sigmoid(x)),
        ("relu", lambda x: F.relu(x)), ("silu", lambda x: F.silu(x)),
        ("softplus", lambda x: F.softplus(x)), ("gelu", lambda x: F.gelu(x, approximate="tanh")),
        ("softmax", lambda x: F.softmax(x, -1)), ("log_softmax", lambda x: F.log_softmax(x, -1)),
        ("layernorm", lambda x: F.layer_norm(x, (5,))), ("rmsnorm", lambda x: F.rms_norm(x, (5,), eps=1e-5)),
    ]:
        args = positive if name in {"log", "log2", "sqrt", "rsqrt"} else unary
        if name in {"isinf", "isnan"}:
            args = (torch.tensor([[float("inf"), float("-inf"), float("nan"), 0., 1.]]),)
        yield Case(name, f"mt.{name}(a)", fn, args)

    yield Case("maximum", "mt.maximum(a, b)", lambda x, y: torch.maximum(x, y), pair)
    yield Case("minimum", "mt.minimum(a, b)", lambda x, y: torch.minimum(x, y), pair)
    yield Case("pow", "mt.pow(a, 2.5)", lambda x: x.pow(2.5), positive)
    yield Case("atan2", "mt.atan2(a, b)", lambda x, y: torch.atan2(x, y), pair)
    yield Case("fmod", "mt.fmod(a, b)", lambda x, y: torch.fmod(x, y), (x, y * 0.5))
    yield Case("fma", "mt.fma(a, b, c)", lambda x, y, z: torch.addcmul(z, x, y), (x, y, x.flip([1])))
    yield Case("clamp", "mt.clamp(a, -0.2, 0.4)", lambda x: x.clamp(-0.2, 0.4), unary)
    yield Case("where", "mt.where(a < 0.2, a, b)", lambda x, y: torch.where(x < 0.2, x, y), pair)
    yield Case("cast", "mt.cast(a, mt.float16)", lambda x: x.half(), unary)
    yield Case("to", "mt.to(a, mt.bfloat16)", lambda x: x.bfloat16(), unary)
    yield Case("bitcast", "mt.bitcast(a, mt.int32)", lambda x: x.view(torch.int32), unary)

    for name, fn in [
        ("sum", lambda x: x.sum(0)), ("mean", lambda x: x.mean(0)),
        ("max", lambda x: x.amax(0)), ("min", lambda x: x.amin(0)),
        ("prod", lambda x: x.prod(0)), ("logsumexp", lambda x: x.logsumexp(0)),
        ("std", lambda x: x.std(0, correction=0)), ("var", lambda x: x.var(0, correction=0)),
        ("argmax", lambda x: x.argmax(0)), ("argmin", lambda x: x.argmin(0)),
        ("any", lambda x: x.any(0)), ("all", lambda x: x.all(0)),
        ("cumsum", lambda x: x.cumsum(0)), ("cumprod", lambda x: x.cumprod(0)),
        ("cummax", lambda x: x.cummax(0).values), ("cummin", lambda x: x.cummin(0).values),
    ]:
        args = (x > 0,) if name in {"any", "all"} else unary
        yield Case(name, f"mt.{name}(a, axis=0)", fn, args, (0,) if name in {"argmax", "argmin"} else ())
    yield Case("reduce", 'mt.reduce(a, axis=1, combine_fn="prod")', lambda x: x.prod(1), unary)
    yield Case("scan", 'mt.scan(a, axis=1, op="max")', lambda x: x.cummax(1).values, unary)
    yield Case("associative_scan", 'mt.associative_scan(a, axis=1, combine_fn="sum", reverse=True)',
               lambda x: x.flip([1]).cumsum(1).flip([1]), unary)
    yield Case("topk", "mt.topk(a, 2)", lambda x: x.topk(2), unary, (1,))
    yield Case("sort", "mt.sort(a, axis=0, return_indices=True)", lambda x: x.sort(dim=0), unary, (1,))
    yield Case("argsort", "mt.argsort(a, descending=True)", lambda x: x.argsort(descending=True), unary, (0,))
    yield Case("gather", "mt.gather(a, b, axis=1)", lambda x, y: x.gather(1, y), (x, ids))
    yield Case("scatter", "mt.scatter(a, b, c, axis=1)", lambda x, y, z: x.scatter(1, y, z),
               (x, ids, y[:, :2].contiguous()))
    yield Case("index_select", "mt.index_select(a, 0, b)", lambda x, y: x.index_select(0, y), (x, rows))
    yield Case("embedding", "mt.embedding(x, b)", lambda x, y: F.embedding(y, x), (x, rows))

    yield Case("cat", "mt.cat((a, b), axis=1)", lambda x, y: torch.cat((x, y), 1), pair)
    yield Case("stack", "mt.stack((a, b), axis=0)", lambda x, y: torch.stack((x, y)), pair)
    yield Case("split", "mt.split(a, (2, 3), axis=-1)", lambda x: x.split((2, 3), dim=-1), unary)
    yield Case("join", "mt.join(a, b)", lambda x, y: torch.stack((x, y), -1), pair)
    yield Case("interleave", "mt.interleave(a, b)", lambda x, y: torch.stack((x, y), -1).flatten(-2), pair)
    yield Case("slice", "mt.slice(a, (0, 1), (3, 2), (1, 2))", lambda x: x[:, 1::2], unary)
    yield Case("flip", "mt.flip(a, axis=0)", lambda x: x.flip([0]), unary)
    yield Case("repeat", "mt.repeat(a, (1, 2))", lambda x: x.repeat(1, 2), unary)
    yield Case("expand_dims", "mt.expand_dims(a, 1)", lambda x: x.unsqueeze(1), unary)
    yield Case("unsqueeze", "mt.unsqueeze(a, -1)", lambda x: x.unsqueeze(-1), unary)
    yield Case("squeeze", "mt.squeeze(a, 1)", lambda x: x.squeeze(1), (x[:, None, :],))
    yield Case("broadcast_to", "mt.broadcast_to(a, (3, 5))", lambda x: torch.broadcast_to(x, (3, 5)), (x[:1],))
    yield Case("broadcast", "mt.broadcast(a, b)", lambda x, y: torch.broadcast_tensors(x, y),
               (x[:, :1].contiguous(), y[:1]))
    yield Case("reshape", "mt.reshape(a, (5, 3))", lambda x: x.reshape(5, 3), unary)
    yield Case("view", "mt.view(a, (5, 3))", lambda x: x.view(5, 3), unary)
    yield Case("flatten", "mt.flatten(a)", lambda x: x.flatten(), unary)
    yield Case("permute", "mt.permute(a, (1, 2, 0))", lambda x: x.permute(1, 2, 0), (batch[0],))
    yield Case("trans", "mt.trans(a)", lambda x: x.T, unary)
    yield Case("transpose", "mt.transpose(a)", lambda x: x.transpose(0, 1), unary)
    yield Case("zeros", "mt.zeros((3, 5))", lambda x: torch.zeros_like(x), unary)
    yield Case("full", "mt.full((3, 5), -2.5)", lambda x: torch.full_like(x, -2.5), unary)
    yield Case("arange", "a + mt.arange(0, 8)", lambda x: x + torch.arange(8, dtype=torch.int32),
               (torch.arange(8, dtype=torch.int32).flip([0]),))
    yield Case("dot", "mt.dot(x, y)", lambda x, y: x @ y, (x, w))
    yield Case("matmul", "mt.matmul(x, y)", lambda x, y: torch.matmul(x, y), (x, w))
    yield Case("bmm", "mt.bmm(x, y)", lambda x, y: torch.bmm(x, y), batch)


def inventory(probes):
    names = set()
    for case in probes:
        calls = {node.func.attr for node in ast.walk(ast.parse(case.expression, mode="eval"))
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
        if case.name in names or case.name not in calls:
            raise ValueError(f"Duplicate or mismatched DSL probe for {case.name}")
        names.add(case.name)
    public = set(mt.language.__all__)
    gap = public ^ (names | TYPES | KERNEL_ONLY)
    if gap or names & (TYPES | KERNEL_ONLY):
        raise ValueError(f"Unclassified or stale DSL symbols {sorted(gap | (names & (TYPES | KERNEL_ONLY)))}")


def _outputs(value):
    return tuple(value) if isinstance(value, (list, tuple)) else (value,)


def _dsl(case, inputs, expected):
    """Compile an independent one-tile DSL program through the @mt.jit frontend."""
    outputs = [torch.empty_like(t, memory_format=torch.contiguous_format) for t in expected]
    args = [*inputs, *outputs]
    params = list("xyz"[:len(inputs)]) + [f"out{i}" for i in range(len(outputs))]
    specs = [ParamSpec(p, TensorType(tuple(t.shape), PointerType(BUFFER_TYPES[str(t.dtype).split(".")[-1]])))
             for p, t in zip(params, args, strict=True)]
    values = [f"v{i}" for i in range(len(outputs))]
    body = [f"@mt.jit\ndef probe_{case.name}({', '.join(params)}):"]
    used = {n.id for n in ast.walk(ast.parse(case.expression, mode="eval")) if isinstance(n, ast.Name)}
    for name, ptr in zip("abc", "xyz", strict=True):
        if name in used:
            body.append(f"    {name} = mt.load({ptr})")
    body.append(f"    {', '.join(values)} = {case.expression}")
    for i, value in enumerate(values):
        if i in case.indices:
            value = f"mt.cast({value}, mt.int64)"
        body.append(f"    mt.store(out{i}, {value})")
    kernel = mt.compile_npu_kernel("\n".join(body), specs, {})
    kernel.launch((1,), args)
    return tuple(outputs)


def _dynamo(case, inputs, emit):
    backend = mt.DSLBackend() if emit else mt.npu_backend
    programs = []

    def capture(gm, args):
        before = str(gm.graph)
        program = backend(gm, args)
        if str(gm.graph) != before:
            raise AssertionError("Dynamo FX graph was modified")
        programs.append(program)
        return program

    compiled = torch.compile(case.eager, backend=capture, dynamic=False, fullgraph=True)
    result = compiled(*inputs)
    if len(programs) != 1 or not programs[0].binary:
        raise AssertionError("Expected a single compiled MiniNPU graph")
    if emit != bool(programs[0].dsl_source):
        raise AssertionError("Unexpected DSL emission mode")
    return _outputs(result)


@torch.no_grad()
def compare(case):
    """Run each path independently so one error cannot hide the other paths."""
    expected = _outputs(case.eager(*case.inputs))
    failures = {}
    for path in PATHS:
        inputs = tuple(x.clone() for x in case.inputs)
        try:
            actual = _dsl(case, inputs, expected) if path == "dsl" else _dynamo(case, inputs, path == "DSLBackend")
            for result, ref in zip(actual, expected, strict=True):
                rtol, atol = (1e-5, 2e-6) if ref.is_floating_point() else (0, 0)
                torch.testing.assert_close(result, ref, rtol=rtol, atol=atol)
            torch.testing.assert_close(inputs, case.inputs, rtol=0, atol=0, equal_nan=True)
        except Exception as exc:
            failures[path] = f"{type(exc).__name__} {exc}"
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Write machine-readable results")
    args = parser.parse_args()
    probes = list(cases())
    inventory(probes)
    rows = {}
    if not args.json:
        print(f"{'Operation':<20}" + "".join(f"{path:>14}" for path in PATHS))
    for case in probes:
        errors = compare(case)
        rows[case.name] = {path: errors.get(path, "pass") for path in PATHS}
        if not args.json:
            print(f"{case.name:<20}" + "".join(f"{'FAIL' if p in errors else 'pass':>14}" for p in PATHS))
            for path, error in errors.items():
                print(f"{case.name} ({path}) {error}", file=sys.stderr)
    counts = {path: sum(row[path] == "pass" for row in rows.values()) for path in PATHS}
    if args.json:
        print(json.dumps(dict(operations=rows, passed=counts, kernel_only=sorted(KERNEL_ONLY), types=sorted(TYPES)),
                         indent=2))
    else:
        print(f"{'Passed':<20}" + "".join(f"{n:>10}/{len(rows)}" for n in counts.values()))
        print(f"Excluded {len(KERNEL_ONLY)} kernel primitives and {len(TYPES)} type or compile-time symbols.")
    return int(any(n != len(rows) for n in counts.values()))


if __name__ == "__main__":
    raise SystemExit(main())
