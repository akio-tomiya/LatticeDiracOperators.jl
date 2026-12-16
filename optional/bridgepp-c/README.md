# Build the Bridge++ fermion wrapper

Build **one library**, `libbridge_ldo.so`, for both gauge fields and fermions.
The Makefile compiles the runtime and gauge sources from Gaugefields.jl
together with this package's fermion, operator and solver sources. It links
one copy of Bridge++ into the library. Pass that same file to `BridgeContext`
on every rank. Skip the standalone Gaugefields build when using this library.

> [!WARNING]
> On the standard CPU backend, Bridge++ 2.1.3 calls `exit(EXIT_FAILURE)`
> on iteration exhaustion. This terminates the calling C or Julia process
> and may end the MPI job. No status code reaches the caller in this case.
> RHMC multishift CG also exits on exhaustion on QXS and OpenACC.
> See [iteration limits](bridge.md#what-happens-at-the-iteration-limit).

Agent build instructions are in [SKILL.md](SKILL.md).

The wrapper is optional. Installation and the default Julia tests require
no C compiler or Bridge++ library.

For the Julia build helpers, solver examples and MPI setup, see the
[Bridge++ guide](bridge.md#build-the-combined-library).

## 1. Prepare the source and toolchain

- Use a Linux host with GNU Make, Bash, a C11 compiler, an MPI
  C++ compiler and OpenMP. The C API is in [bridge_fermion_c.h](include/bridge_fermion_c.h).
  Its implementation uses the Bridge++ C++ classes.
- For a source build supply the [Bridge++](https://bridge.kek.jp/Lattice-code/)
  tree with `VERSION`, `Makefile_target.inc`, `src/` and either `Makefile`
  or `Makefile.in` with `makeconfig.sh`. The build configures and compiles
  unmodified sources in `$BUILD_ROOT/$BACKEND/upstream`.
- Use Gaugefields.jl **1.1.18** and LatticeDiracOperators.jl **1.1.10**
  or compatible versions. The standalone Gaugefields 1.1.17 wrapper has
  an incompatible ABI.
- Use one MPI implementation for `mpicc`, `mpic++`, `mpirun` and MPI.jl.
  Check `mpic++ --showme` (or `mpic++ -show`) and `mpirun --version`.

## 2. Locate the wrapper sources

Run the following commands from the directory containing this README.
An installed copy is at
`joinpath(pkgdir(LatticeDiracOperators), "optional", "bridgepp-c")`.

**Using a Julia environment**. Set the absolute environment directory before
running Make. The Makefile finds Gaugefields with `Base.find_package`.

```sh
export JULIA_PROJECT=/absolute/path/to/julia-environment
julia -e 'using Gaugefields, LatticeDiracOperators; @show pkgdir(Gaugefields) pkgdir(LatticeDiracOperators)'
```

**Using source checkouts or building for C only**. Set the following
variable to bypass Julia discovery. This is the directory containing
`include/bridge_c.h`, `src/bridge_internal.hpp` and `build-bridge.sh`.

```sh
export GF_WRAPPER=/absolute/path/to/Gaugefields.jl/optional/bridgepp-c
```

With this variable set, compiling, linking and running the C examples
requires no Julia executable. Use paths without whitespace for the wrapper
sources and output directory.

## 3. Compile and test

### Link an existing archive

Choose one of the two build paths. If you already have a compatible
archive, link only the wrapper and use a writable output root.

```sh
unset BRIDGE_SOURCE
export BRIDGE_BUILD=/absolute/path/to/BridgePP/build
export BUILD_ROOT="$HOME/bridgepp-build/ldo"
export BACKEND=cpu OMP_NUM_THREADS=1
make wrapper
lib="$BUILD_ROOT/$BACKEND/libbridge_ldo.so"
make check
make check-mpi
```

A linker diagnostic about relocations or `-fPIC` means that a compatible
archive is needed. Build a fresh archive in another directory. When moving
to a new Bridge++ release, verify its generated `make.inc`, headers and C++
API with the optional tests. These instructions were tested with 2.1.3.
No patches or exact version checks are applied. Use an output root outside
the source and archive directories. For manual loading keep the library
resident until process exit. Bridge++ 2.1.3 installs a process-wide C++
termination handler. `BridgeContext` uses `RTLD_NODELETE` for this reason.

### Build Bridge++ from source

For a custom MPI C++ driver or compiler flags, export `BRIDGE_CXX` and
`BRIDGE_CXXFLAGS` before `make bridge`. The wrapper reuses the settings
in the generated `make.inc`. Keep the same compiler and MPI modules loaded.

```sh
unset BRIDGE_BUILD
export BRIDGE_SOURCE=/absolute/path/to/BridgePP
export BUILD_ROOT="$HOME/bridgepp-build/ldo"
export BACKEND=cpu JOBS=8 OMP_NUM_THREADS=1
make bridge   # Create $BUILD_ROOT/$BACKEND/upstream/build/libbridge.a.
make          # Link the wrapper and build the C examples.
out="$BUILD_ROOT/$BACKEND"
lib="$out/libbridge_ldo.so"
"$out/example"
make check
make check-mpi
```

The default output directory is `./build/cpu`. `JOBS` controls the number
of Bridge++ compiler processes and defaults to 12. Use a new build root
when changing the compiler, MPI, source version or GPU architecture.
Use separate build roots for standalone and combined tests. Override
the launcher with `make check-mpi MPIRUN=mpiexec` if necessary.

The example solves a Wilson point source. The C tests compare an independent
Wilson stencil, round-trip standard and native fields and check convergence,
iteration limits and handle lifetimes. On the standard CPU backend,
`make check` also launches a separate process with a one-iteration limit
and verifies its exit status and diagnostic. `check-mpi` runs two ranks.

### QXS and NVIDIA builds

Keep the same `BRIDGE_SOURCE` and `BUILD_ROOT`. Each target has its own
subdirectory. Select a target and repeat the tests.

```sh
# Portable QXS General with GNU C++
export BACKEND=qxs
make
make check
make check-mpi

# NVIDIA HPC SDK, Open MPI and two visible H100 GPUs
export BACKEND=gpu GPU_ARCH=cc90 CUDA_VISIBLE_DEVICES=0,1
command -v nvc++
OMPI_CXX=nvc++ mpic++ --showme
make
make check
make check-mpi
```

- The GPU target uses NVIDIA OpenACC. Put the HPC SDK compilers on PATH
  and its runtime libraries on the loader search path. Set `GPU_ARCH` to
  the target architecture. The default is `cc90`. The wrapper assigns
  GPUs by node-local rank modulo the visible device count. Keep
  `OMP_NUM_THREADS=1` for GPU runs.
- For Fujitsu SVE use `make BACKEND=qxs-acle` with `mpiFCCpx` and
  `mpifccpx`. Run the example and checks on the target hardware.
- QXS requires the local x and y extents to be multiples of 4 and 2.
  For mixed precision both must be multiples of 4. Even-odd solves require
  all global extents to be even and local x to be even, or a multiple of 8
  for QXS. Use `bridge_solvers(ctx; fermion=:Clover)` to query the build.

### OpenACC Wilson and Clover links

For GPU builds, keep the matching Bridge++ source tree available during
wrapper compilation. The source build above already provides it. For a
prebuilt archive the default is
`$BRIDGE_BUILD/../src/lib_alt_Accel/BridgeOpenACC/src`. If you installed the
archive separately, set the path before running Make or the Julia helper.

```sh
export BRIDGE_ACCEL_SRC=/path/to/BridgePP/src/lib_alt_Accel/BridgeOpenACC/src
make -j2 wrapper
```

Use a fresh `BUILD_ROOT` when switching source trees. GNU ar with MRI
support (`ar -M`) is required. Bridge++ 2.1.3 compiles its OpenACC Wilson
and Clover kernels with SU(3) third-row reconstruction. nHYP produces
U(3) links and needs all three rows. The wrapper compiles the full-row
branch of the original kernels in both precisions. It creates a local
`wrapper_objects.a` containing the remaining archive members to avoid
duplicate device symbols. The input archive and source tree are read-only
inputs. This choice applies to all Wilson and Clover calls in the GPU
wrapper, including ordinary solves. The staggered kernels are unchanged.

## 4. Link a C program

Use the selected backend in all paths. If Make found Gaugefields automatically,
set the header path in your shell as well.

```sh
if [ -z "$GF_WRAPPER" ]; then
    GF_WRAPPER=$(julia -e 'using Gaugefields; print(joinpath(pkgdir(Gaugefields), "optional", "bridgepp-c"))')
fi
out="$BUILD_ROOT/$BACKEND"
lib="$out/libbridge_ldo.so"
cc -std=c11 -Iinclude -I"$GF_WRAPPER/include" example.c \
   -L"$out" -lbridge_ldo -lm -Wl,-rpath,"$out" -o "$out/point"
"$out/point"
ldd "$lib"
nm -D --defined-only "$lib" | grep -E 'bridge_(abi_version|fermion_abi_version|gauge_create|solve_native)'
```

The public header includes the Gaugefields C header. A C client links only
`-lbridge_ldo`. The required versions are gauge ABI 2 and fermion ABI 1.
For undefined symbols, check `make.inc` in the Bridge++ build directory and the MPI
compiler selection. Resolve any missing libraries reported by `ldd`.

## 5. Run from Julia

Use a Julia environment containing Gaugefields, LatticeDiracOperators,
JACC, MPI, MPIPreferences and Test. The [benchmark project](../../benchmark/bridgepp/)
lists these dependencies. To test this LatticeDiracOperators
checkout with the registered Gaugefields package, run the following from
this wrapper directory. Use the same Gaugefields version for the build
and the Julia tests.

```sh
export JULIA_PROJECT="$PWD/../../benchmark/bridgepp"
julia -e 'using Pkg; Pkg.develop(path=abspath("../..")); Pkg.instantiate()'
julia -e 'using MPIPreferences; MPIPreferences.use_system_binary()'
julia -e 'using MPI; MPI.versioninfo()'
```

The MPI preference takes effect in a new process. For Julia GPU runs, use
a CUDA-enabled JACC environment on the same devices. Selecting an OpenACC
library controls the Bridge++ backend independently of the Julia backend.

```sh
lib="$BUILD_ROOT/$BACKEND/libbridge_ldo.so"
julia ../../examples/bridgepp/wilson_solver.jl "$lib"
julia ../../test/bridgepp/test_clover.jl "$lib"
mpirun -n 2 julia ../../test/bridgepp/test_clover.jl "$lib"
mpirun -n 2 julia ../../test/bridgepp/test_normal.jl "$lib"
mpirun -n 2 julia ../../test/bridgepp/test_parameters.jl "$lib"
mpirun -n 2 julia ../../test/bridgepp/test_staggered_hmc.jl "$lib"
julia ../../test/bridgepp/test_chiral.jl "$lib"
julia ../../test/bridgepp/test_chiral_solvers.jl "$lib"
julia ../../test/bridgepp/test_overlap.jl "$lib"
```

The Clover check compares Wilson and Wilson-Clover multiplication and
inversion with the Julia operators for each available solver combination.
See the [test matrix](../../test/bridgepp/) for adjoints, multiple sources
and HMC with Wilson, Wilson-Clover, one-link staggered and wall fermions.
Rebuild the combined library for the [wall and overlap entry points](bridge.md#domain-wall-and-möbius-operators).
The installed archive must include the Bridge++ wall, sign, overlap, IR
Lanczos and force objects. The packed builds also need the corresponding
template headers from the same release.

## Layout, lifetime and solver behavior

- The caller supplies local interiors. Standard Field_G uses 72 doubles
  per site. Wilson and Clover use 24 doubles in the Chiral basis.
  Staggered uses 6 doubles per site. Color varies fastest.
  QXS basis rotation is part of Wilson and Clover application. Native
  spinors can stay packed between calls. Standard Julia buffers use host
  transfers.
- `bridge_solver_create_fermion` takes a gauge handle and copies its links.
  The combined build can access the gauge's host mirror and packed data
  directly. Clover prepares its own field strength and packed links.
  Refresh the solver with `set_gauge!` after a link update. The solver
  owns its working storage. Use distinct native source and output handles.
- Use the main thread and perform collective calls in matching order on all
  ranks in MPI_COMM_WORLD. Close every handle before shutting down the
  context. The process that started MPI retains finalization responsibility.
  Start a fresh process to switch libraries.
- Use `bridge_staggered_create` for native one-component fields. Pass
  `BRIDGE_STAGGERED` and the mass in the hopping-parameter slot of
  `bridge_solver_create_fermion`. Set the Clover coefficient to zero.
- `bridge_apply`, `bridge_apply_adjoint` and `bridge_apply_normal` apply
  D, D† and D†D. With `BRIDGE_CG`, `bridge_solve` and `bridge_solve_native`
  solve D†D. `bridge_fermion_force` takes the solution of D†D x = ϕ and
  outputs the Wilson, Clover or staggered force in Bridge++ normalization.
  For staggered HMC, use `bridge_staggered_even_adjoint` to form ϕ from
  Gaussian noise for four flavors and `bridge_apply_adjoint` for eight.
  Both paths use full-volume buffers with six doubles per site and require
  even global lattice extents.
- Rebuild the combined library for [link smearing](bridge.md#link-smearing).
  `bridge_fermion_force_udiv` returns the unprojected matrix B from
  `Force::force_udiv`. For a link V the existing projected force is
  −2 TA(V B). `bridge_staggered_rational_udiv` returns the weighted sum of
  these matrices for a single multishift solve. Both output buffers use
  standard Field_G order and contain 72 doubles per local site. Pass the
  buffer size in bytes. The Julia adapter takes B† before the pullback.
- The native counterparts `bridge_apply_adjoint_native`,
  `bridge_apply_normal_native` and `bridge_solve_adjoint_native` accept
  distinct spinor handles. For a composed normal solve use
  `bridge_solve_factor` or `bridge_solve_factor_native` once per factor
  and verify the residual of the full product.
- Rebuild the combined library before using [direct GPU transfers](bridge.md#direct-gpu-transfers).
  `bridge_fermion_allocate` creates a zeroed field and
  `bridge_fermion_device_view` borrows its OpenACC address and reports
  the device, block width, padded site count and real component count.
  The address belongs to the field. Never free it separately. Complete
  external work before reusing the handle or destroying it.
- `bridge_staggered_rational_native` accepts a native source. Set
  `retain=0` to write the rational combination into a distinct native
  field. Set `retain=1` with a null destination to retain the solutions
  for the JACC force. Call `bridge_staggered_shift_copy` with a zero-based
  shift index before another rational solve or operator update.
- `bridge_fermion_dot` returns the global complex inner product.
  `bridge_fermion_axpby` supports complex coefficients and aliased fields.
  `bridge_fermion_element` accesses a zero-based local complex element
  in standard order without MPI communication. Packed fields use the
  host mirror for scalar access.
- `bridge_solver_set_parameters` takes a pointer to the solver handle.
  It preserves the gauge and may replace the handle on success.
  `bridge_staggered_rational` accepts a constant, weights and ascending
  positive shifts. It returns a spinor for `force=0` or a weighted
  Bridge++ force in Field_G storage for `force=1`. The QXS build needs
  the unmodified `lib/Solver/ashiftsolver_CG-tmpl.h` header.
- Standard CPU solves call the Bridge++ `Solver` classes directly. The
  wrapper passes the iteration limit and squared tolerance to Bridge++.
  It checks the full residual when the solver returns.
- QXS and OpenACC use Bridge++ ASolver classes. The OpenACC Clover adapter
  forms the adjoint from D and gamma-five to preserve Chiral spin signs.
  It uses the same composition for the normal operator in CGNR and CG.
- Each solve checks the full relative residual after reconstruction.
  On failure inspect the returned residual before using the output.
  See the [upstream license](BridgePP-LICENSE.txt).
- See the [Julia interface](bridge.md#solver-selection-and-convergence) for convergence
  criteria and [the C tests](tests/test_wilson.c) for the calling sequence.
