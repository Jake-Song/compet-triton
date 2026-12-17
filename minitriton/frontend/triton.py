"""Import masked vectors and row-major block-pointer GEMMs from a subset of upstream Triton 3.5 TTIR.

The Python bindings don't expose all TTIR attributes. Decode canonical SSA
from str_nodebug, explicitly checking access maps, padding and loop-carried
values before reconstructing a tensor operation. Reject unknown ops.
"""

import re

from triton._C.libtriton import ir, passes
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, make_backend
from triton.runtime.jit import JITFunction

from minitriton.ir.linalg import gemm_module, vector_module
from minitriton.passes.pass_manager import PassSnapshot


def _ttir(kernel, shapes, tile):
    if not isinstance(kernel, JITFunction):
        raise TypeError("Expected a @triton.jit kernel")
    names = kernel.arg_names
    count = len(shapes) + 1  # inputs followed by the output pointer
    signature = dict.fromkeys(names[:count], "*fp32")
    if len(shapes[0]) == 1:
        if len(names) != count + 2:
            raise ValueError("Expected vector inputs, output, length and constexpr block size")
        signature[names[count]] = "i32"
        constants = {names[-1]: tile[0]}
    else:
        (m, k), (_, n), *_ = shapes
        constants = dict(zip(("M", "N", "K", "BM", "BN", "BK"), (m, n, k, *tile), strict=True))
    start = len(signature)
    if set(names[start:]) != constants.keys() or list(kernel.constexprs) != list(range(start, len(names))):
        raise ValueError(f"Expected trailing constexpr parameters {list(constants)}")
    signature.update(dict.fromkeys(names[start:], "constexpr"))
    src = ASTSource(kernel, signature=signature, constexprs=constants)
    # Only source-to-TTIR needs a frontend target. Never compile PTX or launch on CUDA.
    target = GPUTarget("cuda", 80, 32)
    backend = make_backend(target)
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    options = backend.parse_options({})
    module = src.make_ir(target, options, backend.get_codegen_implementation(options),
                         backend.get_module_map(), context)
    pm = ir.pass_manager(context)
    passes.common.add_inliner(pm)
    passes.common.add_canonicalizer(pm)
    passes.common.add_cse(pm)
    pm.run(module)
    return module.str_nodebug()


def _instructions(text):
    for line in map(str.strip, text.splitlines()):
        if line in ("", "module {", "}", "tt.return") or line.startswith("tt.func public "):
            continue
        result, _, op = line.partition(" = ") if line.startswith("%") else ("", "", line)
        operands = re.findall(r"%[\w-]+", op)
        yield result, op, operands


def _match_gemm(text, shapes, tile):
    (m, k), (_, n), *bias = shapes
    bm, bn, bk = tile
    # A tuple describes the physical layout and the global origin of each tile.
    row, col = ("x", bm), ("y", bn)
    reduction = "iv" if k > bk else 0
    expected = [
        ((m, k), (k, 1), (row, reduction), (bm, bk)),
        ((k, n), (n, 1), (reduction, col), (bk, bn)),
    ]
    output = ((m, n), (n, 1), (row, col), (bm, bn))
    if bias:
        expected.append(((n,), (1,), (col,), (bn,)) if bias[0] == (n,) else output)
    expected.append(output)
    values = {f"%arg{i}": ("base", i) for i in range(len(expected))}
    loop = None
    stored = None
    for result, op, operands in _instructions(text):
        if op.startswith("scf.for "):
            if loop is not None or k <= bk or len(operands) != 6:
                raise ValueError("Expected a single K reduction")
            iv, lo, hi, step, acc, init = operands
            if [values[x] for x in (lo, hi, step, init)] != [0, k, bk, "zero"]:
                raise ValueError("Expected a zero-initialized reduction over 0:K:BK")
            values[iv], values[acc] = "iv", "acc"
            loop = result
            continue
        args = [values[x] for x in operands]
        opcode = op.split()[0]
        if match := re.fullmatch(r"arith.constant (\d+) : i(?:32|64)", op):
            value = int(match[1])
        elif re.fullmatch(r"arith.constant dense<0\.0+e\+00> : tensor<\d+x\d+xf32>", op):
            value = "zero"
        elif opcode == "tt.get_program_id":
            value = op.split()[1]
        elif opcode == "arith.muli" and args[0] in ("x", "y"):
            value = tuple(args)
        elif opcode == "tt.make_tensor_ptr":
            base, *indices = args
            if not isinstance(base, tuple) or base[0] != "base":
                raise ValueError("Expected a direct argument pointer")
            index = base[1]
            dims, strides, offsets, block = expected[index]
            shape = "x".join(map(str, block))
            if indices != [*dims, *strides, *offsets] or not op.endswith(f"<tensor<{shape}xf32>>"):
                raise ValueError(f"Unsupported TTIR layout or offset for argument {index}")
            value = ("ptr", index)
        elif opcode in ("tt.load", "tt.store"):
            ptr = args[0]
            if not isinstance(ptr, tuple) or ptr[0] != "ptr":
                raise ValueError("Expected a block pointer")
            index = ptr[1]
            axes = "0" if len(expected[index][0]) == 1 else "0, 1"
            if f"boundaryCheck = array<i32: {axes}>" not in op:
                raise ValueError("All block dimensions must be boundary checked")
            if opcode == "tt.store":
                if stored is not None or index != len(shapes) or loop is not None:
                    raise ValueError("Expected one final store to the output")
                stored = args[1]
                continue
            if "padding = 1 : i32" not in op or index == len(shapes):
                raise ValueError("Expected zero-padded input loads")
            value = ("load", index)
        elif opcode == "tt.dot":
            if args != [("load", 0), ("load", 1), "acc" if loop else "zero"] or "inputPrecision" in op:
                raise ValueError("Expected tl.dot(A, B, acc, input_precision='ieee')")
            value = "dot" if loop else "mm"
        elif opcode == "scf.yield" and loop and args == ["dot"]:
            values[loop] = "mm"
            loop = None
            continue
        elif opcode == "tt.expand_dims" and args == [("load", 2)] and "axis = 0 " in op:
            value = "row_bias"
        elif opcode == "tt.broadcast" and args == ["row_bias"]:
            value = "broadcast"
        elif opcode == "arith.addf" and bias and args == ["mm", "broadcast" if bias[0] == (n,) else ("load", 2)]:
            value = "sum"
        elif opcode in ("arith.maximumf", "arith.maxnumf") and args == ["sum" if bias else "mm", "zero"]:
            value = "relu" if opcode == "arith.maximumf" else "maxnum"
        else:
            raise ValueError(f"Unsupported TTIR operation or dataflow: {op}")
        values[result] = value

    if stored == ("sum" if bias else "mm"):
        return "none"
    if stored in ("relu", "maxnum"):
        return stored
    raise ValueError("Expected a complete GEMM result in the output store")


def _match_vector(text, count, width):
    """Prove loads and the sole store use pid * width + lane and the same tail mask."""
    values = {f"%arg{i}": f"base{i}" for i in range(count + 1)}
    values[f"%arg{count + 1}"] = "length"
    stored = False
    for result, op, operands in _instructions(text):
        args = [values[x] for x in operands]
        opcode = op.split()[0]
        if op == f"arith.constant {width} : i32":
            value = "width"
        elif re.fullmatch(r"arith.constant dense<0\.0+e\+00> : tensor<\d+xf32>", op):
            value = "zero"
        elif op == "tt.get_program_id x : i32":
            value = "pid"
        elif opcode == "arith.muli" and args == ["pid", "width"]:
            value = "start"
        elif op.startswith(f"tt.make_range {{end = {width} : i32, start = 0 : i32}}"):
            value = "lane"
        elif opcode == "tt.splat":
            value = args[0]
        elif opcode == "arith.addi" and args == ["start", "lane"]:
            value = "offset"
        elif op.startswith("arith.cmpi slt,") and args == ["offset", "length"]:
            value = "mask"
        elif opcode == "tt.addptr" and args[0].startswith("base") and args[1] == "offset":
            value = args[0].replace("base", "ptr")
        elif (opcode == "tt.load" and args[0] in [f"ptr{i}" for i in range(count)]
              and args[1:] in (["mask"], ["mask", "zero"])):
            value = args[0].replace("ptr", "input")
        elif opcode == "arith.addf" and args == ["input0", "input1"]:
            value = "add"
        elif opcode == "arith.mulf" and args == ["input0", "input1"]:
            value = "mul"
        elif opcode == "arith.addf" and args == ["mul", "input2"]:
            value = "affine"
        elif opcode == "arith.maximumf" and args == ["affine", "zero"]:
            value = "relu"
        elif opcode == "tt.store" and not stored and args == [f"ptr{count}", "relu" if count == 3 else "add", "mask"]:
            stored = True
            continue
        else:
            raise ValueError(f"Unsupported TTIR vector operation or access: {op}")
        values[result] = value
    if not stored:
        raise ValueError("Expected one masked vector store")


def import_triton(kernel, shapes, tile):
    text = _ttir(kernel, shapes, tile)
    if len(shapes[0]) == 1:
        _match_vector(text, len(shapes), tile[0])
        module = vector_module(shapes[0][0], len(shapes) == 3)
    else:
        activation = _match_gemm(text, shapes, tile)
        module = gemm_module(shapes, activation)
    return module, [PassSnapshot("triton.ttir", text)]
