"""Build the compiler and its Python bindings from a pinned LLVM checkout."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
BUILD = HERE.parents[2] / "build"
SRC = BUILD / "src"
LLVM = "20.1.2"
TORCH = "169032010793ee7fe3e305ab920e4119fdfc3b11"


def run(*args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def checkout(repo, ref, digest, *parts):
    """Extract only verified upstream archives. Reuse the local trees offline."""
    root = SRC / (repo + "-" + ref.split("/")[-1])
    if root.is_dir():
        return root
    SRC.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=SRC) as tmp:
        archive = Path(tmp) / "source.tar.gz"
        run("curl", "-fsSL", "--retry", "3", "-o", archive,
            f"https://codeload.github.com/llvm/{repo}/tar.gz/{ref}")
        with archive.open("rb") as data:
            if hashlib.file_digest(data, "sha256").hexdigest() != digest:
                raise RuntimeError(f"Checksum mismatch for {repo} {ref}")
        run("tar", "-xzf", archive, "-C", tmp, *(root.name + "/" + part for part in parts))
        (Path(tmp) / root.name).rename(root)
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, help=f"Use an existing LLVM/MLIR {LLVM} build")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    llvm = checkout("llvm-project", f"refs/tags/llvmorg-{LLVM}",
                    "9ee597456405ddf4809bcf66a4765137a68a85361347ca2a4bb13d9176e932ab",
                    "cmake", "llvm", "mlir", "third-party")
    torch = checkout("torch-mlir", TORCH,
                     "0f25459b0d6828983c8aa78d139adad4325508bff150b57e97345e9798377dd3")
    jobs = ["--parallel", str(args.jobs)]
    common = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release"]
    prefix = args.prefix.resolve() if args.prefix else BUILD / "llvm"
    if args.prefix and (prefix / "bin/clang++").is_file():
        os.environ.setdefault("CC", str(prefix / "bin/clang"))
        os.environ.setdefault("CXX", str(prefix / "bin/clang++"))
    if not args.prefix:
        run("cmake", "-S", llvm / "llvm", "-B", prefix, *common,
            "-DLLVM_ENABLE_PROJECTS=mlir", "-DLLVM_TARGETS_TO_BUILD=Native",
            "-DLLVM_LINK_LLVM_DYLIB=ON", "-DLLVM_INCLUDE_TESTS=OFF",
            "-DLLVM_INCLUDE_BENCHMARKS=OFF", "-DLLVM_ENABLE_ASSERTIONS=OFF",
            "-DLLVM_ENABLE_RTTI=ON", "-DLLVM_PARALLEL_LINK_JOBS=1")
        run("cmake", "--build", prefix, *jobs, "--target", "LLVM", "MLIR", "mlir-tblgen",
            "MLIRCAPIIR", "MLIRCAPIDebug", "MLIRCAPIInterfaces", "MLIRCAPITransforms", "MLIRCAPIFunc")

    out = BUILD / "native"
    run("cmake", "-S", HERE, "-B", out, *common, f"-DMLIR_PREFIX={prefix}",
        f"-DPython_EXECUTABLE={sys.executable}", f"-DLLVM_MAIN_SRC_DIR={llvm / 'llvm'}",
        f"-DTORCH_MLIR_SOURCE_DIR={torch}", "-DCMAKE_CXX_FLAGS_RELEASE=-O0 -DNDEBUG")
    run("cmake", "--build", out, *jobs, "--target", "npu-opt", "TorchMLIRPythonModules")
    # A shared object can link successfully with unresolved references.
    run(sys.executable, "-c", "from minitriton._mlir import ir, native; "
        "print('MiniTriton LLVM', native.llvm_version); "
        "ctx = ir.Context(); "
        "assert all(ctx.is_registered_operation(op) for op in "
        "('torch.aten.matmul', 'linalg.matmul', 'npu.matmul'))", cwd=BUILD.parent)


if __name__ == "__main__":
    main()
