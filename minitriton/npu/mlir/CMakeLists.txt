cmake_minimum_required(VERSION 3.22)
project(MiniTriton LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# Never fall through to another installation on PATH or a stale CMake cache.
include("${LLVM_MAIN_SRC_DIR}/../cmake/Modules/LLVMVersion.cmake")
set(version "${LLVM_VERSION_MAJOR}.${LLVM_VERSION_MINOR}.${LLVM_VERSION_PATCH}")
set(LLVM_DIR "${MLIR_PREFIX}/lib/cmake/llvm")
set(MLIR_DIR "${MLIR_PREFIX}/lib/cmake/mlir")
find_package(LLVM ${version} EXACT REQUIRED CONFIG PATHS "${LLVM_DIR}" NO_DEFAULT_PATH)
find_package(MLIR ${version} EXACT REQUIRED CONFIG PATHS "${MLIR_DIR}" NO_DEFAULT_PATH)
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)
set(LLVM_RUNTIME_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/bin)
set(LLVM_LIBRARY_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/lib)
include_directories(${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
set(TORCH_MLIR_ENABLE_REFBACKEND OFF CACHE BOOL "")
set(TORCH_MLIR_ENABLE_STABLEHLO OFF CACHE BOOL "")
set(MLIR_ENABLE_BINDINGS_PYTHON OFF)
add_subdirectory(${TORCH_MLIR_SOURCE_DIR} torch-mlir EXCLUDE_FROM_ALL)
add_custom_target(TorchMLIRPythonModules)

# Use the same shared MLIR for all bindings, Torch-MLIR passes and the CLI.
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
                OUTPUT_VARIABLE nanobind_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
                COMMAND_ERROR_IS_FATAL ANY)
find_package(nanobind CONFIG REQUIRED)
set(MLIR_SRC "${LLVM_MAIN_SRC_DIR}/../mlir")
set(PKG "${CMAKE_BINARY_DIR}/python")
set(PY_SRC "${MLIR_SRC}/python/mlir")
foreach(file ir.py passmanager.py _mlir_libs/__init__.py dialects/func.py dialects/_ods_common.py)
  configure_file("${PY_SRC}/${file}" "${PKG}/${file}" COPYONLY)
endforeach()
configure_file("${TORCH_MLIR_SOURCE_DIR}/python/torch_mlir/extras/fx_importer.py"
               "${PKG}/extras/fx_importer.py" COPYONLY)
set(LLVM_TARGET_DEFINITIONS "${PY_SRC}/dialects/FuncOps.td")
mlir_tablegen(python/dialects/_func_ops_gen.py -gen-python-op-bindings -bind-dialect=func)
add_public_tablegen_target(FuncPython)

set(LLVM_TARGET_DEFINITIONS NPUOps.td)
foreach(mode dialect-decls dialect-defs typedef-decls typedef-defs op-decls op-defs)
  mlir_tablegen(${mode}.inc -gen-${mode})
endforeach()
add_public_tablegen_target(NPUOpsGen)
add_library(NPU STATIC NPU.cpp NPUOps.cpp Graph.cpp TileLowering.cpp VectorMemory.cpp)
target_include_directories(NPU PUBLIC "${CMAKE_CURRENT_BINARY_DIR}" ../../../mininpu/native)
add_dependencies(NPU NPUOpsGen)
target_link_libraries(NPU PUBLIC MLIR LLVM)
target_compile_options(NPU PRIVATE -O1)
add_executable(npu-opt Driver.cpp)
target_link_libraries(npu-opt PRIVATE NPU)
set_target_properties(npu-opt PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/../npu")

set(bindings MainModule.cpp IRAffine.cpp IRAttributes.cpp IRCore.cpp IRInterfaces.cpp
             IRModule.cpp IRTypes.cpp Pass.cpp Rewrite.cpp)
list(TRANSFORM bindings PREPEND "${MLIR_SRC}/lib/Bindings/Python/")
nanobind_add_module(_mlir NB_DOMAIN minitriton NOMINSIZE ${bindings})
add_dependencies(_mlir FuncPython)
# Link the C wrappers without transitively importing static copies of MLIR.
foreach(lib MLIRCAPIDebug MLIRCAPIInterfaces MLIRCAPITransforms MLIRCAPIFunc MLIRCAPIIR)
  target_link_libraries(_mlir PRIVATE $<TARGET_FILE:${lib}>)
endforeach()
target_link_libraries(_mlir PRIVATE MLIR LLVM)
nanobind_add_module(_site_initialize_0 NB_DOMAIN minitriton NOMINSIZE
  Bindings.cpp Torch.cpp TorchKernels.cpp TorchMath.cpp)
target_include_directories(_site_initialize_0 PRIVATE
  "${TORCH_MLIR_SOURCE_DIR}/include" "${CMAKE_BINARY_DIR}/torch-mlir/include")
# Select only the FX -> Linalg pipelines. Linking object targets avoids
# transitive static LLVM/MLIR archives and unrelated ONNX and TOSA backends.
foreach(lib TorchDialect TorchConversionDialect TMTensorDialect TorchUtils
            TorchPasses TorchConversionPasses ConversionUtils TorchToArith
            TorchToLinalg TorchToSCF TorchToTensor TorchToTMTensor
            TorchConversionToMLProgram InitAll)
  set(obj obj.TorchMLIR${lib})
  if(lib MATCHES "Passes|InitAll")
    target_compile_options(${obj} PRIVATE -ffunction-sections -fdata-sections)
  endif()
  add_dependencies(${obj} mlir-headers)
  target_sources(_site_initialize_0 PRIVATE $<TARGET_OBJECTS:${obj}>)
endforeach()
add_dependencies(_site_initialize_0 mlir-headers TorchMLIRTorchPassIncGen
                 TorchMLIRTorchConversionPassIncGen)
# Export just the Python entry point so the linker can discard pipeline
# registrations that would otherwise require the full Torch-MLIR toolchain.
set(exports "${CMAKE_CURRENT_SOURCE_DIR}/bindings.map")
set_property(TARGET _site_initialize_0 APPEND PROPERTY LINK_DEPENDS "${exports}")
target_link_options(_site_initialize_0 PRIVATE -Wl,--gc-sections "-Wl,--version-script=${exports}")
target_link_libraries(_site_initialize_0 PRIVATE NPU)
foreach(module _mlir _site_initialize_0)
  target_compile_definitions(${module} PRIVATE MLIR_PYTHON_PACKAGE_PREFIX=minitriton._mlir.)
  set_target_properties(${module} PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${PKG}/_mlir_libs")
endforeach()
add_dependencies(TorchMLIRPythonModules _mlir _site_initialize_0)
