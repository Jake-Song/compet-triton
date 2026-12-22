#include "NPU.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/MemoryBuffer.h"

int main(int argc, char **argv) {
  if (argc > 2) {
    llvm::errs() << "usage: npu-opt [--compile|--lower-graph|--select-tiles] < kernel.mlir\n";
    return 1;
  }
  mlir::DialectRegistry registry;
  npu::registerDialects(registry);
  mlir::MLIRContext ctx(registry);
  auto input = llvm::MemoryBuffer::getSTDIN();
  if (!input)
    return 1;
  auto module = mlir::parseSourceString<mlir::ModuleOp>((*input)->getBuffer(), &ctx);
  return !module || mlir::failed(npu::run(*module, argc == 2 ? argv[1] : "", llvm::outs()));
}
