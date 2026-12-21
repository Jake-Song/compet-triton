# Usage: make -C minitriton/npu/mlir [MLIR_PREFIX=/usr/lib/llvm-20]
OUT := $(abspath ../../../build/npu)
LOCAL := $(abspath ../../../build/mlir-20/usr/lib/llvm-20)
MLIR_PREFIX ?= $(if $(wildcard $(LOCAL)/include/mlir),$(LOCAL),/usr/lib/llvm-20)
TBLGEN := $(MLIR_PREFIX)/bin/mlir-tblgen
CPPFLAGS := -I$(MLIR_PREFIX)/include -I$(OUT)
CXXFLAGS := -std=c++17 -O1 -DNDEBUG -fno-rtti
LDFLAGS := -L$(MLIR_PREFIX)/lib -Wl,-rpath,$(MLIR_PREFIX)/lib
LDLIBS := -lMLIR -lLLVM-20

GEN := $(addprefix $(OUT)/,dialect-decls.inc dialect-defs.inc typedef-decls.inc typedef-defs.inc op-decls.inc op-defs.inc)
all: $(OUT)/npu-opt

$(OUT)/npu-opt: $(OUT)/NPU.o $(OUT)/NPUOps.o $(OUT)/VectorMemory.o $(OUT)/Graph.o $(OUT)/TileLowering.o
	$(CXX) $^ $(LDFLAGS) $(LDLIBS) -o $@.tmp
	mv $@.tmp $@

$(OUT)/NPU.o $(OUT)/NPUOps.o: MatmulCost.h FabricCost.h
$(OUT)/NPU.o $(OUT)/NPUOps.o $(OUT)/VectorMemory.o: BankLayout.h
$(OUT)/NPUOps.o $(OUT)/VectorMemory.o: VectorMemory.h

$(OUT)/%.o: %.cpp NPU.h $(GEN) Makefile
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(GEN): $(OUT)/%.inc: NPUOps.td
	mkdir -p $(OUT)
	$(TBLGEN) $(CPPFLAGS) -gen-$* $< -o $@

.PHONY: all
