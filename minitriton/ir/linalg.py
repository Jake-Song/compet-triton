"""Static FP32 Linalg patterns for PyTorch to NPU conversion."""

from minitriton._mlir import ir, passmanager


def optimize(module: ir.Module) -> None:
    """Fuse compatible elementwise producers before selecting an MXU epilogue."""
    # Folding reshape operations into a contraction first can turn it into
    # a generic region with extra producers in its multiply-accumulate body.
    pipeline = ("builtin.module(canonicalize,cse,npu-select-batch-matmul,canonicalize,"
                "func.func(linalg-fuse-elementwise-ops),canonicalize,cse)")
    passmanager.PassManager.parse(pipeline).run(module.operation)
    module.operation.verify()


def gemm_module(shapes, activation: str) -> ir.Module:
    """Build a real Linalg-on-tensors module, with separate add and activation."""
    (m, k), (_, n), *bias = shapes
    a, b, c = (f"tensor<{r}x{s}xf32>" for r, s in ((m, k), (k, n), (m, n)))
    identity = "affine_map<(i,j) -> (i,j)>"
    column = "affine_map<(i,j) -> (j)>"
    args = f"%a: {a}, %b: {b}"
    operations = [
        "%zero = arith.constant 0.0 : f32",
        f"%empty = tensor.empty() : {c}",
        f"%init = linalg.fill ins(%zero : f32) outs(%empty : {c}) -> {c}",
        f"%mm = linalg.matmul ins(%a, %b : {a}, {b}) outs(%init : {c}) -> {c}",
    ]
    value = "%mm"
    if bias:
        ty, index = (f"tensor<{n}xf32>", column) if bias[0] == (n,) else (c, identity)
        args += f", %bias: {ty}"
        operations.append(f"""
          %sum = linalg.generic {{indexing_maps = [{identity}, {index}, {identity}],
                  iterator_types = ["parallel", "parallel"]}}
              ins(%mm, %bias : {c}, {ty}) outs(%empty : {c}) {{
            ^bb0(%x: f32, %y: f32, %dst: f32):
              %r = arith.addf %x, %y : f32
              linalg.yield %r : f32
          }} -> {c}""")
        value = "%sum"
    if activation != "none":
        # Torch ReLU propagates NaNs. maxnumf ignores NaNs.
        body = {
            "relu": "%p = arith.cmpf ugt, %x, %zero : f32\n%r = arith.select %p, %x, %zero : f32",
            "maxnum": "%r = arith.maxnumf %x, %zero : f32",
        }[activation]
        operations.append(f"""
          %out = linalg.generic {{indexing_maps = [{identity}, {identity}],
                  iterator_types = ["parallel", "parallel"]}}
              ins({value} : {c}) outs(%empty : {c}) {{
            ^bb0(%x: f32, %dst: f32):
              {body}
              linalg.yield %r : f32
          }} -> {c}""")
        value = "%out"
    operations.append(f"return {value} : {c}")
    body = "\n".join(operations)
    return ir.Module.parse(f"module {{ func.func @main({args}) -> {c} {{\n{body}\n}} }}")


def vector_module(n: int, affine: bool) -> ir.Module:
    """One parallel elementwise region over two or three equal-length vectors."""
    ty = f"tensor<{n}xf32>"
    args = ["%x", "%y", "%b"] if affine else ["%x", "%y"]
    signature = ", ".join(f"{arg}: {ty}" for arg in args)
    maps = ", ".join(["affine_map<(i) -> (i)>"] * (len(args) + 1))
    operands = ", ".join(args)
    types = ", ".join([ty] * len(args))
    body = """
        %mul = arith.mulf %a, %w : f32
        %sum = arith.addf %mul, %bias : f32
        %p = arith.cmpf ugt, %sum, %zero : f32
        %r = arith.select %p, %sum, %zero : f32
    """ if affine else "%r = arith.addf %a, %w : f32"
    return ir.Module.parse(f"""
      module {{
        func.func @main({signature}) -> {ty} {{
          %zero = arith.constant 0.0 : f32
          %empty = tensor.empty() : {ty}
          %res = linalg.generic {{indexing_maps = [{maps}], iterator_types = ["parallel"]}}
              ins({operands} : {types}) outs(%empty : {ty}) {{
            ^bb0(%a: f32, %w: f32, {"%bias: f32, " if affine else ""}%dst: f32):
              {body}
              linalg.yield %r : f32
          }} -> {ty}
          return %res : {ty}
        }}
      }}""")
