CC ?= gcc
NVCC ?= nvcc
CUDA_ARCHS ?= 61 86
GENCODES := $(foreach a,$(CUDA_ARCHS),-gencode arch=compute_$(a),code=sm_$(a))

.PHONY: all clean

all: ram-stream pcie-bench

ram-stream: ram-stream.c
	$(CC) -O3 -Wall -Wextra -fopenmp -o $@ $<

pcie-bench: pcie-bench.cu
	$(NVCC) -O2 $(GENCODES) -o $@ $<

clean:
	rm -f ram-stream pcie-bench
