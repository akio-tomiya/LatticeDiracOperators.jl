# Use the build directory from the combined wrapper Makefile.
BACKEND ?= cpu
DIR := $(abspath $(BUILD_ROOT)/$(BACKEND))
LF := $(abspath ../../../optional/bridgepp-c)
GF := $(abspath $(GF_WRAPPER))
include $(DIR)/upstream/build/make.inc
override BRIDGE_LIB := $(DIR)/upstream/build/libbridge.a
ifeq ($(BACKEND),gpu)
export OMPI_CXX=nvc++
override BRIDGE_LIB := $(DIR)/wrapper_objects.a
EXTRAOBJ := $(DIR)/links_double.o $(DIR)/links_float.o
LDLIBS += -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcudart
endif
FLAGS := -I$(LF)/include -I$(GF)/include -I$(GF)/src -I$(LF)/src
MAPS := $(GF)/exports.map $(LF)/exports.map hops.map
$(DIR)/libhops.so: hops.cpp $(LF)/src/bridge_fermion.cpp $(GF)/src/bridge_c.cpp $(MAPS)
	$(CXX) $(CXXFLAGS) -fPIC $(FLAGS) -shared -Wl,-z,defs $(foreach m,$(MAPS),-Wl,--version-script=$(m)) -o $@ $(GF)/src/bridge_c.cpp hops.cpp $(EXTRAOBJ) $(LDLIBS)
