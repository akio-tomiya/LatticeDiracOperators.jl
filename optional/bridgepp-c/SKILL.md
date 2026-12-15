---
name: bridgepp-fermion-c
description: Build and verify the optional Bridge++ 2.1.3 C interface for Wilson and Clover operators, fermion fields and solvers in LatticeDiracOperators.jl.
---

# Build the combined Bridge++ library

Use the [build guide](README.md) from this directory. This target includes
the gauge runtime in the same shared object. Pass one explicit absolute
path to Julia for the entire process.

1. Locate the configured Bridge++ 2.1.3 source tree. Check the version,
   Makefile and compiler wrappers. Keep the original source tree unchanged.
2. Locate Gaugefields.jl 1.1.18 or a compatible version in the Julia
   environment. Set `GF_WRAPPER` to its `optional/bridgepp-c` directory for
   checkout builds or C-only use. Check for `src/bridge_internal.hpp`.
3. Export `BRIDGE_SOURCE`, a fresh writable `BUILD_ROOT`, and `BACKEND`.
   Select `cpu`, `qxs`, `qxs-acle` or `gpu` for the intended machine.
   Use the same MPI implementation for the compiler, launcher and MPI.jl.
   On NVIDIA nodes check `OMPI_CXX=nvc++ mpic++ --showme`, `GPU_ARCH`
   and the device visibility for each local rank.
4. Run the commands below on a compatible execution host. Run the
   two-rank checks when two ranks are available.

```sh
export OMP_NUM_THREADS=1
make
lib="$BUILD_ROOT/$BACKEND/libbridge_ldo.so"
ldd "$lib"
nm -D --defined-only "$lib" | grep -E 'bridge_(abi_version|fermion_abi_version|solver_create_fermion|solve_native)'
make check
make check-mpi
```

For Julia integration use the active project containing both packages,
JACC and MPI. Use a fresh process for each test.

```sh
julia ../../examples/bridgepp/wilson_solver.jl "$lib"
julia ../../test/bridgepp/test_clover.jl "$lib"
mpirun -n 2 julia ../../test/bridgepp/test_clover.jl "$lib"
```

Report the absolute library path for `BridgeContext(lib, U)`, backend,
versions, test results and any untested targets. Check
`$BUILD_ROOT/$BACKEND/bridge-ldo.mk` for toolchain mismatches. The
combined library must expose gauge ABI 2 and fermion ABI 1.
