# Pulsar Engine Makefile
#
# Targets:
#   make              → pulsar (CPU, OpenMP+AVX2 when available)
#   make CUDA=1       → pulsar-cuda
#   make VULKAN=1     → pulsar-vulkan  (Vulkan 1.2 required)
#   make METAL=1      → pulsar-metal   (macOS only)
#   make clean
#
# SPDX-License-Identifier: Apache-2.0

CC      ?= gcc
CXX     ?= g++
LD      ?= $(CC)
AR      ?= ar

BUILD   ?= release
ifeq ($(BUILD),debug)
  OPT   := -g -O0
else
  OPT   := -O3 -DNDEBUG
endif

CFLAGS  := $(OPT) -std=c17 -Wall -Wextra -Wno-unused-parameter \
           -Iinclude
LDFLAGS := -lm

SRCS := src/main.c src/forward.c src/tok.c src/sample.c src/serve.c
OBJS := $(SRCS:src/%.c=build/%.o)
BIN  := pulsar

# ── Detect OS ────────────────────────────────────────────────────────────
UNAME := $(shell uname -s)
ifeq ($(UNAME),Darwin)
  CFLAGS  += -DPLATFORM_MACOS
  LDFLAGS += -framework Accelerate
else ifeq ($(findstring MINGW,$(UNAME)),MINGW)
  CFLAGS  += -DPLATFORM_WINDOWS -D_WIN32
  LDFLAGS += -lws2_32
  BIN     := pulsar.exe
else
  CFLAGS  += -DPLATFORM_LINUX -D_GNU_SOURCE -pthread
  LDFLAGS += -pthread
endif

# ── CPU SIMD ─────────────────────────────────────────────────────────────
# Try to detect AVX2 support; fall back gracefully if not available
ifeq ($(UNAME),Darwin)
  ARCH := $(shell uname -m)
  ifeq ($(ARCH),arm64)
    CFLAGS += -mcpu=native -DUSE_NEON
  else
    CFLAGS += -mavx2 -mfma -DUSE_AVX2
  endif
else
  HAS_AVX2 := $(shell $(CC) -mavx2 -mfma -dM -E - </dev/null 2>/dev/null | grep -c '__AVX2__')
  ifneq ($(HAS_AVX2),0)
    CFLAGS += -mavx2 -mfma -DUSE_AVX2
  endif
  HAS_NEON := $(shell $(CC) -dM -E - </dev/null 2>/dev/null | grep -c '__ARM_NEON')
  ifneq ($(HAS_NEON),0)
    CFLAGS += -DUSE_NEON
  endif
endif

# ── OpenMP ───────────────────────────────────────────────────────────────
ifndef NO_OPENMP
  HAS_OMP := $(shell $(CC) -fopenmp -dM -E - </dev/null 2>&1 | grep -c '_OPENMP')
  ifneq ($(HAS_OMP),0)
    CFLAGS  += -fopenmp -D_OPENMP
    LDFLAGS += -fopenmp
  endif
endif

# ── CUDA backend ─────────────────────────────────────────────────────────
ifdef CUDA
  NVCC     := nvcc
  CUDA_DIR ?= /usr/local/cuda
  CFLAGS   += -DUSE_CUDA -I$(CUDA_DIR)/include
  LDFLAGS  += -L$(CUDA_DIR)/lib64 -lcuda -lcudart -lcublas
  BIN      := pulsar-cuda
  # CUDA kernels would go in src/cuda/
  # Minimal stub: forward_cuda.cu included if present
  CUDA_SRCS := $(wildcard src/cuda/*.cu)
  CUDA_OBJS := $(CUDA_SRCS:src/cuda/%.cu=build/cuda/%.o)
  OBJS      += $(CUDA_OBJS)
build/cuda/%.o: src/cuda/%.cu | build/cuda
	$(NVCC) -O3 -arch=native -Iinclude -c $< -o $@
build/cuda:
	mkdir -p $@
endif

# ── Vulkan backend ───────────────────────────────────────────────────────
ifdef VULKAN
  CFLAGS  += -DUSE_VULKAN
  LDFLAGS += -lvulkan
  BIN     := pulsar-vulkan
endif

# ── Metal backend (macOS) ────────────────────────────────────────────────
ifdef METAL
  ifeq ($(UNAME),Darwin)
    CFLAGS  += -DUSE_METAL
    LDFLAGS += -framework Metal -framework Foundation -framework MetalPerformanceShaders
    BIN     := pulsar-metal
  else
    $(error Metal backend requires macOS)
  endif
endif

# ── Build rules ──────────────────────────────────────────────────────────
.PHONY: all clean install

all: $(BIN)

$(BIN): $(OBJS)
	$(CC) $(OBJS) -o $@ $(LDFLAGS)
	@echo ""
	@echo "  Built: $@"

build/%.o: src/%.c | build
	$(CC) $(CFLAGS) -c $< -o $@

build:
	mkdir -p build

clean:
	rm -rf build $(BIN) pulsar-cuda pulsar-vulkan pulsar-metal pulsar.exe

install: $(BIN)
	install -m 755 $(BIN) /usr/local/bin/pulsar

# ── Info ─────────────────────────────────────────────────────────────────
info:
	@echo "CC      = $(CC)"
	@echo "CFLAGS  = $(CFLAGS)"
	@echo "LDFLAGS = $(LDFLAGS)"
	@echo "BIN     = $(BIN)"
	@echo "SRCS    = $(SRCS)"
