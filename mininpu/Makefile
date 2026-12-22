# Standalone MiniNPU needs C++17, Python headers and pybind11 (also bundled with torch).
PYTHON ?= $(if $(wildcard ../.venv/bin/python),../.venv/bin/python,python3)
EXT := $(shell $(PYTHON) -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
INCLUDES := $(shell $(PYTHON) -m pybind11 --includes 2>/dev/null || $(PYTHON) -c "import sysconfig; print('-I'+sysconfig.get_path('include'), '-I'+sysconfig.get_path('purelib')+'/torch/include')")
_native$(EXT): native/Machine.cpp $(wildcard native/*.h) Makefile
	$(CXX) $(CXXFLAGS) -std=c++17 -O2 -fno-fast-math -ffp-contract=off -fPIC -fvisibility=hidden -shared $(INCLUDES) $< -o $@.tmp
	mv $@.tmp $@
