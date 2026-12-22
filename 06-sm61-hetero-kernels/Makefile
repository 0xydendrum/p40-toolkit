CXX ?= g++
NVCC ?= nvcc
CUDA_ARCHS ?= 61 86
GENCODES := $(foreach a,$(CUDA_ARCHS),-gencode arch=compute_$(a),code=sm_$(a))
BUILD ?= build

# Canonical IEEE arithmetic: keep -ffp-contract=off and --fmad=false (no fast-math)
# so CPU AVX2, CPU scalar, sm_61 (P40), and sm_86 (Ampere) produce identical bits.
# Required flags use `override` so environment CXXFLAGS/NVFLAGS cannot silently drop them.
CXXFLAGS ?= -O2
NVFLAGS ?= -O2
override CXXFLAGS += -std=c++17 -mavx2 -mfma -ffp-contract=off -Iinclude -pthread
override NVFLAGS += -std=c++17 $(GENCODES) --fmad=false -Xcompiler -ffp-contract=off,-pthread -Iinclude

CPU_SRC := src/nc_cpu_mx.cpp src/nc_cpu_ref.cpp src/nc_cpu_ref2.cpp src/lanes/nc_cpu_lane.cpp
CPU_HDR := include/nc_common.hpp include/nc_cpu_kernels.hpp include/lanes/nc_cpu_lane.hpp
GPU_SRC := src/nc_mx.cu src/nc_gemv.cu src/nc_resid.cu src/nc_gdp.cu src/nc_dsa.cu src/lanes/nc_gpu_lanes.cu
GPU_HDR := include/nc_kernels.cuh include/lanes/nc_gpu_lanes.cuh

.PHONY: all cpu gpu test-cpu test-gpu clean

all: cpu gpu

cpu: $(BUILD)/test_cpu $(BUILD)/test_batch_inv_cpu

gpu: $(BUILD)/test_lanes $(BUILD)/test_batch_inv $(BUILD)/test_gemv_sweep

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/test_cpu: tests/test_cpu.cpp $(CPU_SRC) $(CPU_HDR) tests/nc_test_util.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ tests/test_cpu.cpp $(CPU_SRC)

$(BUILD)/test_batch_inv_cpu: tests/test_batch_inv_cpu.cpp $(CPU_SRC) $(CPU_HDR) tests/nc_test_util.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ tests/test_batch_inv_cpu.cpp $(CPU_SRC)

$(BUILD)/test_lanes: tests/test_lanes.cu $(GPU_SRC) $(GPU_HDR) $(CPU_SRC) $(CPU_HDR) tests/nc_test_util.hpp | $(BUILD)
	$(NVCC) $(NVFLAGS) -o $@ tests/test_lanes.cu $(GPU_SRC) $(CPU_SRC)

$(BUILD)/test_batch_inv: tests/test_batch_inv.cu $(GPU_SRC) $(GPU_HDR) $(CPU_SRC) $(CPU_HDR) tests/nc_test_util.hpp | $(BUILD)
	$(NVCC) $(NVFLAGS) -o $@ tests/test_batch_inv.cu $(GPU_SRC) $(CPU_SRC)

$(BUILD)/test_gemv_sweep: tests/test_gemv_sweep.cu $(GPU_SRC) $(GPU_HDR) $(CPU_SRC) $(CPU_HDR) tests/nc_test_util.hpp | $(BUILD)
	$(NVCC) $(NVFLAGS) -o $@ tests/test_gemv_sweep.cu $(GPU_SRC) $(CPU_SRC)

test-cpu: cpu
	$(BUILD)/test_cpu
	$(BUILD)/test_batch_inv_cpu

test-gpu: gpu
	CUDA_DEVICE_ORDER=PCI_BUS_ID $(BUILD)/test_lanes
	CUDA_DEVICE_ORDER=PCI_BUS_ID $(BUILD)/test_batch_inv
	CUDA_DEVICE_ORDER=PCI_BUS_ID $(BUILD)/test_gemv_sweep

clean:
	rm -rf $(BUILD)
