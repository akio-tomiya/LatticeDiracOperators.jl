.DEFAULT_GOAL := all
GF_WRAPPER ?= $(shell julia --startup-file=no -e 'print(joinpath(dirname(dirname(Base.find_package("Gaugefields"))), "optional", "bridgepp-c"))')
GF := $(abspath $(GF_WRAPPER))
ifeq ($(wildcard $(GF)/src/bridge_internal.hpp),)
$(error Set GF_WRAPPER to the optional/bridgepp-c directory from Gaugefields.jl v1.1.18 or later)
endif
LIB = $(DIR)/libbridge_ldo.so
include $(GF)/wrapper.mk

.PHONY: all check check-mpi
all: $(LIB) $(DIR)/test_wilson $(DIR)/example

SOURCES := $(GF)/src/bridge_c.cpp src/bridge_fermion.cpp
HEADERS := src/chiral.hpp $(GF)/include/bridge_c.h $(GF)/src/bridge_internal.hpp include/bridge_fermion_c.h
ifeq ($(BACKEND),gpu)
# The kernel instantiation headers are distributed with the source tree.
BRIDGE_ACCEL_SRC ?= $(abspath $(BRIDGE)/../src/lib_alt_Accel/BridgeOpenACC/src)
FULL_KERNELS := $(DIR)/links_double.o $(DIR)/links_float.o
KERNEL_HEADERS := $(wildcard $(BRIDGE_ACCEL_SRC)/*.h $(BRIDGE_ACCEL_SRC)/inc/*.h)
$(DIR)/links_%.o: src/openacc_full_links.cpp $(KERNEL_HEADERS) $(LIB).input $(BRIDGE)/make.inc Makefile
	@test -f "$(BRIDGE_ACCEL_SRC)/mult_Wilson_openacc-inc.h" || { echo "Set BRIDGE_ACCEL_SRC to the matching src/lib_alt_Accel/BridgeOpenACC/src"; exit 1; }
	$(CXX) $(CXXFLAGS) -I$(BRIDGE_ACCEL_SRC) -DBRIDGE_SCALAR=$* -fPIC -c $< -o $@

# nvlink scans every archive member. Select only the remaining upstream
# objects for this wrapper, leaving the user's libbridge.a unchanged.
override BRIDGE_LIB := $(DIR)/wrapper_objects.a
$(BRIDGE_LIB): $(BRIDGE)/libbridge.a $(LIB).input Makefile
	printf '%s\n' 'create $@.tmp' 'addlib $<' \
	    'delete bridgeACC_Wilson_double.o bridgeACC_Wilson_float.o bridgeACC_Clover_double.o bridgeACC_Clover_float.o' \
	    'save' 'end' | $(AR) -M
	mv $@.tmp $@
SOURCES += $(FULL_KERNELS)
HEADERS += $(BRIDGE_LIB)
endif
$(LIB): $(SOURCES) $(HEADERS) $(GF)/exports.map exports.map
	$(CXX) $(CXXFLAGS) -fPIC -Iinclude -I$(GF)/include -I$(GF)/src -shared -Wl,-z,defs -Wl,--version-script=$(GF)/exports.map -Wl,--version-script=exports.map -o $@ $(SOURCES) $(LDLIBS)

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
ifeq ($(BACKEND),cpu)
	@status=0; OMP_NUM_THREADS=1 $(DIR)/test_wilson --exhaust >$(DIR)/exhaust.log 2>&1 || status=$$?; \
	test "$$status" = 1 && grep -qF 'Solver_BiCGStab_Cmplx: not converged' $(DIR)/exhaust.log || \
	{ cat $(DIR)/exhaust.log; exit 1; }
	@echo "Verified Bridge++ CPU exit on iteration exhaustion."
endif

check-mpi: $(DIR)/test_mpi
	OMP_NUM_THREADS=1 $(MPIRUN) -n 2 $(DIR)/test_mpi 2
