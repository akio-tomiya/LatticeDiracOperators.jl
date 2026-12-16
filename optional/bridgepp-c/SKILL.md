---
name: bridgepp-fermion-c
description: Build and verify the optional Bridge++ C interface for Wilson, Wilson-Clover, staggered, domain-wall, Möbius and overlap operators in LatticeDiracOperators.jl.
---

# Build the combined Bridge++ library

Use the [Make instructions](README.md) or the [Julia build guide](bridge.md#build-the-combined-library). This target includes
the gauge runtime in the same shared object. Pass one explicit absolute
path to Julia for the entire process.

Standard CPU solvers in Bridge++ 2.1.3 exit the calling process on
iteration exhaustion. Multishift CG does so on every backend.
Run failure checks in a separate process.
`make check` isolates the CPU exit test and checks its diagnostic.

1. Prefer a compatible Bridge++ build directory containing `make.inc`,
   `include/bridge/` and a position-independent `libbridge.a`. Alternatively
   use a source tree with a Makefile or configuration script. Never patch
   Bridge++ sources or headers. The tested release is 2.1.3.
2. Use the registered Gaugefields.jl 1.1.18 or a compatible version.
   Set `JULIA_PROJECT` to the environment containing both packages so Make
   can find Gaugefields. For a C-only build set `GF_WRAPPER` to the
   Gaugefields `optional/bridgepp-c` directory. Check for `src/bridge_internal.hpp`.
3. Export `BRIDGE_BUILD` for a prebuilt archive or `BRIDGE_SOURCE` for a
   source build. Unset the unused variable. Set `BUILD_ROOT` and `BACKEND`.
   Select `cpu`, `qxs`, `qxs-acle` or `gpu` for the intended machine.
   Use the same MPI implementation for the compiler, launcher and MPI.jl.
   On NVIDIA nodes check `OMPI_CXX=nvc++ mpic++ --showme`, `GPU_ARCH`
   and the device visibility for each local rank. Check GNU ar and
   the matching OpenACC kernel sources for full-row Wilson and Clover
   links. If the archive is installed separately, set `BRIDGE_ACCEL_SRC`
   to the source tree's `src/lib_alt_Accel/BridgeOpenACC/src` directory.
   For a custom compiler, set `BRIDGE_CXX` and `BRIDGE_CXXFLAGS` before
   building the archive or pass `cxx` and `cxxflags` to `Gaugefields.build_bridge`.
   Confirm the compiler settings in `make.inc` before linking the wrapper.
4. Run the commands below on a compatible execution host. Run the
   two-rank checks when two ranks are available.

```sh
export OMP_NUM_THREADS=1
make
lib="$BUILD_ROOT/$BACKEND/libbridge_ldo.so"
ldd "$lib"
nm -D --defined-only "$lib" | grep -E 'bridge_(abi_version|fermion_abi_version|solver_create_fermion|solve_native|fermion_force_udiv|staggered_rational_udiv|chiral_solver|wall_force_udiv|overlap_sign)'
make check
make check-mpi
```

For a wrapper-only build use `make wrapper` with `BRIDGE_BUILD` set, or
`LatticeDiracOperators.build_bridge_wrapper(bridge; backend=:cpu)` from Julia.
Use `Gaugefields.build_bridge(source; backend=:cpu)` to create an archive first
if needed. For Julia integration use the active project containing both packages,
JACC and MPI. Use a fresh process for each test.

```sh
julia ../../examples/bridgepp/wilson_solver.jl "$lib"
julia ../../test/bridgepp/test_clover.jl "$lib"
julia ../../test/bridgepp/test_smearing.jl "$lib"
julia ../../test/bridgepp/test_chiral_solvers.jl "$lib"
mpirun -n 2 julia ../../test/bridgepp/test_chiral.jl "$lib"
mpirun -n 2 julia ../../test/bridgepp/test_overlap.jl "$lib"
mpirun -n 2 julia ../../test/bridgepp/test_clover.jl "$lib"
mpirun -n 2 julia ../../test/bridgepp/test_smearing.jl "$lib"
mpirun -n 2 julia ../../test/bridgepp/test_normal.jl "$lib"
mpirun -n 2 julia ../../test/bridgepp/test_parameters.jl "$lib"
mpirun -n 2 julia ../../test/bridgepp/test_hmc.jl "$lib"
mpirun -n 2 julia ../../test/bridgepp/test_staggered_hmc.jl "$lib"
```

Report the absolute library path for `BridgeContext(lib, U)`, backend,
versions, test results and any untested targets. Check
`make.inc` in the selected Bridge++ build directory for toolchain mismatches. The
combined library must expose gauge ABI 2 and fermion ABI 1.
