# Reuse a local matching SDK if present, or build LLVM from the pinned sources.
ROOT := $(abspath ../../..)
PYTHON ?= $(ROOT)/.venv/bin/python
JOBS ?= 3
LOCAL := $(ROOT)/build/mlir-20/usr/lib/llvm-20
MLIR_PREFIX ?= $(if $(wildcard $(LOCAL)/lib/cmake/mlir/MLIRConfig.cmake),$(LOCAL))
.PHONY: all compiler simulator from-source
all: compiler

compiler: simulator
	$(PYTHON) build_compiler.py --jobs $(JOBS) $(if $(MLIR_PREFIX),--prefix $(MLIR_PREFIX))

from-source: MLIR_PREFIX :=
from-source: all

simulator:
	$(MAKE) -C $(ROOT)/mininpu PYTHON=$(PYTHON)
