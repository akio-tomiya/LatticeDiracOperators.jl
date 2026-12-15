BACKEND ?= cpu
BUILD_ROOT ?= build
ifeq ($(filter cpu qxs qxs-acle gpu,$(BACKEND)),)
$(error Expected BACKEND=cpu, qxs, qxs-acle or gpu)
endif
ifneq ($(words $(abspath $(BUILD_ROOT))),1)
$(error Choose a nonempty BUILD_ROOT without whitespace)
endif
GF_WRAPPER ?= $(shell julia --startup-file=no -e 'print(joinpath(dirname(dirname(Base.find_package("Gaugefields"))), "optional", "bridgepp-c"))')
GF := $(abspath $(GF_WRAPPER))
ifeq ($(wildcard $(GF)/src/bridge_internal.hpp),)
$(error Set GF_WRAPPER to the optional/bridgepp-c directory from Gaugefields.jl v1.1.18 or later)
endif
DIR := $(BUILD_ROOT)/$(BACKEND)
BRIDGE := $(DIR)/bridge-ldo/build
LIB := $(DIR)/libbridge_ldo.so
ifeq ($(BACKEND),qxs-acle)
CFLAGS += -Nclang
ifeq ($(origin CC),default)
CC = mpifccpx
endif
MPICC ?= mpifccpx
endif
MPICC ?= mpicc
MPIRUN ?= mpirun
ifeq ($(BACKEND),gpu)
export OMPI_CXX=nvc++
endif

.PHONY: all check check-mpi
all: $(LIB) $(DIR)/test_wilson $(DIR)/example

# Only trust make.inc once Bridge++ has finished writing the archive.
include $(DIR)/bridge-ldo.mk
$(DIR)/bridge-ldo.mk: $(GF)/build-bridge.sh $(GF)/bridge-2.1.3.patch solvers-2.1.3.patch
	bash "$(GF)/build-bridge.sh" "$(BACKEND)" "$(abspath $(DIR))/bridge-ldo" "$(abspath solvers-2.1.3.patch)"
	cp $(BRIDGE)/make.inc $@

SOURCES := $(GF)/src/bridge_c.cpp src/bridge_fermion.cpp
HEADERS := $(GF)/include/bridge_c.h $(GF)/src/bridge_internal.hpp include/bridge_fermion_c.h
$(LIB): $(SOURCES) $(HEADERS) $(GF)/exports.map exports.map $(DIR)/bridge-ldo.mk $(BRIDGE)/libbridge.a
	$(CXX) $(CXXFLAGS) -Iinclude -I$(GF)/include -I$(GF)/src -shared -Wl,-z,defs -Wl,--version-script=$(GF)/exports.map -Wl,--version-script=exports.map -o $@ $(SOURCES) $(LDLIBS)

CFLAGS += -std=c11 -O2 -Wall -Wextra -Iinclude -I$(GF)/include
ifneq ($(filter qxs qxs-acle,$(BACKEND)),)
TEST_FLAGS = -DTEST_QXS
endif
C_LIBS = -L$(DIR) -lbridge_ldo -lm -Wl,-rpath,'$$ORIGIN'

$(DIR)/example: example.c $(LIB)
	$(CC) $(CFLAGS) $< -o $@ $(C_LIBS)

$(DIR)/test_wilson: tests/test_wilson.c $(LIB)
	$(CC) $(CFLAGS) $(TEST_FLAGS) $< -o $@ $(C_LIBS)

$(DIR)/test_mpi: tests/test_wilson.c $(LIB)
	$(MPICC) $(CFLAGS) $(TEST_FLAGS) -DEXTERNAL_MPI $< -o $@ $(C_LIBS)

check: all
	OMP_NUM_THREADS=1 $(DIR)/test_wilson

check-mpi: $(DIR)/test_mpi
	OMP_NUM_THREADS=1 $(MPIRUN) -n 2 $(DIR)/test_mpi 2
