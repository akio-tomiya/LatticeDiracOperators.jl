# Build the Bridge++ fermion wrapper

Build **one library**, `libbridge_ldo.so`, for both gauge fields and fermions.
The Makefile compiles the runtime and gauge sources from Gaugefields.jl
together with this package's fermion, operator and solver sources. It links
one copy of Bridge++ into the library. Pass that same file to `BridgeContext`
on every rank. Skip the standalone Gaugefields build when using this library.

Agent build instructions are in [SKILL.md](SKILL.md).

The wrapper is optional. Installation and the default Julia tests require
no C compiler or Bridge++ library.

## 1. Prepare the source and toolchain

- Use a Linux host with GNU Make, GNU patch, Bash, a C11 compiler, an MPI
  C++ compiler and OpenMP. The C API is in [bridge_fermion_c.h](include/bridge_fermion_c.h).
  Its implementation uses the Bridge++ C++ classes.
- Supply the [Bridge++](https://bridge.kek.jp/Lattice-code/) **2.1.3** source
  directory. Check for `VERSION`, `Makefile`, `Makefile_target.inc` and
  `src/Makefile`. If needed, run `./makeconfig.sh` in that directory first.
  The build needs sources to patch and compile a private copy.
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

```sh
export BRIDGE_SOURCE=/absolute/path/to/BridgePP-2.1.3
export BUILD_ROOT="$HOME/bridgepp-build/ldo"
export BACKEND=cpu JOBS=8 OMP_NUM_THREADS=1
make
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
iteration limits and handle lifetimes. `check-mpi` runs two ranks.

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
For undefined symbols, check the generated `$out/bridge-ldo.mk` and the MPI
compiler selection. Resolve any missing libraries reported by `ldd`.

## 5. Run from Julia

Use a Julia environment containing Gaugefields, LatticeDiracOperators,
JACC, MPI, MPIPreferences and Test. The [benchmark project](../../benchmark/bridgepp/)
lists these dependencies. To test two local checkouts before release, run
the following from this wrapper directory with `GF_WRAPPER` set.

```sh
export JULIA_PROJECT="$PWD/../../benchmark/bridgepp"
julia -e 'using Pkg; Pkg.develop([Pkg.PackageSpec(path=abspath(ENV["GF_WRAPPER"], "../..")), Pkg.PackageSpec(path=abspath("../.."))]); Pkg.instantiate()'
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
```

The Clover check compares Wilson and Wilson-Clover multiplication and
inversion with the Julia operators for each available solver combination.
See the [test matrix](../../test/bridgepp/) for adjoints, multiple sources
and Wilson HMC.

Given a gauge configuration `U`, a Wilson spinor `b` and the explicit
shared library path `lib`, use the same native handles for repeated solves.

```julia
using Gaugefields, LatticeDiracOperators
ctx = BridgeContext(lib, U)
g = to_bridge_native(U, ctx)
rhs = to_bridge_native(b, ctx)
x = to_bridge_native(b, ctx)
s = BridgeSolver(g; fermion=:Clover, kappa=0.08, csw=1.2,
                 solver=:BiCGStab, preconditioner=:EvenOdd)
result = solve!(x, s, rhs)
solution = similar(b)
substitute_fermion!(solution, to_bridge(x))
close(s)
close(x)
close(rhs)
close(g)
close(ctx)
result.converged || error("Inversion failed")
```

## Layout, lifetime and patches

- The caller supplies local interiors. Standard Field_G uses 72 doubles
  per site and Field_F uses 24 in Chiral components with color varying
  fastest. QXS basis rotation is part of operator application. Native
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
- The build applies the Gaugefields MPI patch and this package's
  [solver patch](solvers-2.1.3.patch) under `$out/bridge-ldo`. The latter
  handles iteration exhaustion and exact intermediate solutions. It also
  restores the gamma-five signs of the lower two Chiral components in
  the OpenACC Clover H kernel used by CGNR. The original Bridge++ sources
  remain unchanged. See the [upstream license](BridgePP-LICENSE.txt).
- See the [Julia interface](../../src/WilsonFermion/README.md) for convergence
  criteria and [the C tests](tests/test_wilson.c) for the calling sequence.
