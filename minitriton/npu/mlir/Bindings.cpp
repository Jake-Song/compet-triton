// Use MLIR's typed Python capsules. The Python owner retains the original module
// for structural matches and subsequent autotuning trials.
#include "NPU.h"
#include "NPUPass.h"
#include <nanobind/stl/map.h>
#include "mlir/Bindings/Python/NanobindAdaptors.h"
#include "mlir/CAPI/IR.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Transforms/Passes.h"
#include "torch-mlir/InitAll.h"
#include "torch-mlir/Dialect/Torch/Transforms/Passes.h"
#include "torch-mlir/Dialect/TorchConversion/Transforms/Passes.h"
#include "llvm/Config/llvm-config.h"

namespace nb = nanobind;
using namespace mlir;

namespace {
struct Diagnostics {
  std::string text;
  ScopedDiagnosticHandler handler;

  explicit Diagnostics(MLIRContext *ctx) : handler(ctx, [this](Diagnostic &d) {
    llvm::raw_string_ostream stream(text);
    d.print(stream);
    stream << '\n';
    for (auto &note : d.getNotes()) {
      note.print(stream);
      stream << '\n';
    }
    return success();
  }) {}
};

std::string run(ModuleOp module, const std::string &mode, const Diagnostics &diag) {
  std::string result;
  llvm::raw_string_ostream out(result);
  if (!module || failed(npu::run(module, mode, out)))
    throw nb::value_error(diag.text.empty() ? "MLIR compilation failed" : diag.text.c_str());
  return result;
}
} // namespace

NB_MODULE(_site_initialize_0, m) {
  m.attr("llvm_version") = LLVM_VERSION_STRING;
  m.attr("disable_multithreading") = true;
  PassPipelineRegistration<torch::Torch::TorchLoweringPipelineOptions>(
      "torch-function-to-torch-backend-pipeline", "Lower FX functions to the Torch backend",
      torch::Torch::createTorchFunctionToTorchBackendPipeline);
  PassPipelineRegistration<>(
      "torch-backend-to-linalg-on-tensors-backend-pipeline", "Lower Torch to Linalg",
      torch::TorchConversion::createTorchBackendToLinalgOnTensorsBackendPipeline);
  PassPipelineRegistration<>(
      "npu-prepare-torch", "Legalize Torch operators for static MiniNPU inference",
      [](OpPassManager &pm) { pm.addPass(std::make_unique<npu::NPUPass<npu::prepareTorch>>()); });
  PassPipelineRegistration<>(
      "npu-select-batch-matmul", "Preserve batched products before Linalg fusion",
      [](OpPassManager &pm) { pm.addPass(std::make_unique<npu::NPUPass<npu::selectBatchMatmul>>()); });
  PassPipelineRegistration<>(
      "npu-lower-attention", "Lower TMTensor attention to MXU products and masked softmax",
      [](OpPassManager &pm) { pm.addPass(std::make_unique<npu::NPUPass<npu::lowerAttention>>()); });
  PassPipelineRegistration<>(
      "npu-fuse-rows", "Fuse elementwise operations while keeping views and permutations explicit",
      [](OpPassManager &pm) { pm.addPass(std::make_unique<npu::NPUPass<npu::fuseRows>>()); });
  registerTransformsPasses();
  registerLinalgPasses();
  m.def("register_dialects", [](MlirDialectRegistry handle) {
    auto &registry = *unwrap(handle);
    npu::registerDialects(registry);
    mlir::torch::registerAllDialects(registry);
    mlir::torch::registerAllExtensions(registry);
  });
  m.def("equivalent", [](MlirModule a, MlirModule b) {
    return OperationEquivalence::isEquivalentTo(
        unwrap(a), unwrap(b), OperationEquivalence::IgnoreLocations);
  });
  m.def("run_module", [](MlirModule handle, const std::string &mode,
                         const std::string &pattern, const std::map<std::string, int64_t> &options) {
    OwningOpRef<ModuleOp> module(unwrap(handle).clone());
    Diagnostics diag(module->getContext());
    if (!pattern.empty())
      (*module)->setAttr("npu.pattern", StringAttr::get(module->getContext(), pattern));
    for (const auto &[key, value] : options)
      npu::set(*module, "npu." + key, value);
    return run(*module, mode, diag);
  });
  m.def("run_text", [](const std::string &source, const std::string &mode) {
    DialectRegistry registry;
    npu::registerDialects(registry);
    MLIRContext ctx(registry, MLIRContext::Threading::DISABLED);
    Diagnostics diag(&ctx);
    auto module = parseSourceString<ModuleOp>(source, &ctx);
    return run(module.get(), mode, diag);
  });
}
