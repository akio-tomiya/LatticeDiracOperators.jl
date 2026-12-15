# Build the Bridge++ fermion wrapper

Build **one library**, `libbridge_ldo.so`, for both gauge fields and fermions.
The Makefile compiles the runtime and gauge sources from Gaugefields.jl
together with this package's fermion, operator and solver sources. It links
one copy of Bridge++ into the library. Pass that same file to `BridgeContext`
on every rank. Skip the standalone Gaugefields build when using this library.

Agent build instructions are in [SKILL.md](SKILL.md).

The wrapper is optional. Installation and the default Julia tests require
no C compiler or Bridge++ library.

## Build from Julia

Use an existing Bridge++ build directory containing `libbridge.a`, `make.inc`
and `include/bridge/`. The archive must contain position-independent code
(`-fPIC`) for the selected backend. Use the MPI, OpenMP, SU(3) and
standard C++ complex settings of the supplied build script. Keep the
compiler and MPI environment used to build it. The wrapper reads the build configuration and links the
archive into the shared library. It never runs Make inside the supplied tree.

```julia
using Gaugefields, LatticeDiracOperators

bridge = "/absolute/path/to/BridgePP/build"
root = joinpath(homedir(), "bridge-libs")
lib = LatticeDiracOperators.build_bridge_wrapper(bridge; backend=:cpu, build_root=root)
println(lib)            # Absolute path for BridgeContext(lib, U)
println(basename(lib))  # libbridge_ldo.so
@assert isfile(lib)
```

To build Bridge++ from source first, replace the `bridge = ...` line with

```julia
bridge = Gaugefields.build_bridge("/absolute/path/to/BridgePP"; backend=:cpu, jobs=8)
```

`build_bridge` returns a directory. `build_bridge_wrapper` returns
an absolute library path for `BridgeContext(lib, U)`. Call them once before
starting MPI ranks. Use the same `backend` for both steps. Supported choices
are `:cpu`, `:qxs`, `Symbol("qxs-acle")` and `:gpu`. Pass `gpu_arch="cc90"`
to `build_bridge` for H100. Both functions accept `build_root`. By default,
each creates a separate temporary directory that persists after Julia exits.
Choose a fresh root for a new archive. Reuse the directory returned by
`build_bridge` to rebuild wrappers without recompiling Bridge++.

### Select the compiler and flags

Both compiler options are optional. For a CPU build on the execution host,
use the MPI C++ driver on PATH or supply its absolute path.

```julia
bridge = Gaugefields.build_bridge(
    "/absolute/path/to/BridgePP";
    backend=:cpu,
    cxx="mpic++",
    cxxflags="-O3 -march=native -fopenmp -fPIC",
    jobs=16,
)
```

`cxxflags` replaces the backend defaults. Use a space-separated string
of compiler options without shell quoting or Make expressions. The build
adds `-fPIC` when omitted. For cross-compilation choose an explicit target
architecture. For OpenACC include the GPU target in custom flags, for
example `-O3 -std=c++14 -mp -acc -gpu=cc90 -fPIC`. The `gpu_arch` keyword
applies to the default flags.

Bridge++ records the compiler and flags in `make.inc`. Both wrapper builds
reuse those settings. Keep the same MPI modules loaded. With Open MPI,
`mpic++ --showme:command` reports the underlying compiler. The GPU backend
sets `OMPI_CXX=nvc++`. For the equivalent Make source build, export
`BRIDGE_CXX` and `BRIDGE_CXXFLAGS` before `make bridge`. Choose a fresh
`BUILD_ROOT` when changing compiler settings.

### Reuse the wrapper in another Julia session

With an explicit `build_root`, the file is stored under the selected backend.
Use the path printed above, or reconstruct it for the CPU example once you
have a gauge configuration `U`. This step runs no compiler.

```julia
lib = joinpath(homedir(), "bridge-libs", "cpu", "libbridge_ldo.so")
@assert isfile(lib)
ctx = BridgeContext(lib, U)
```

## Link an existing archive with Make

Run from this wrapper directory with a writable output root. Set
`GF_WRAPPER` as described below for a C-only build.

```sh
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

## 3. Compile from source and test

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
For undefined symbols, check `make.inc` in the Bridge++ build directory and the MPI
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

## Layout, lifetime and solver behavior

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
- The standard CPU solvers in Bridge++ 2.1.3 can terminate the process
  on iteration exhaustion. The [CPU iteration routines](src/cpu_krylov.hpp)
  use Bridge++ fields, reductions and Wilson or Clover operators. They
  return control to Julia or C on nonconvergence. Counts and timing can
  differ from the standalone Bridge++ solvers.
- QXS and OpenACC use Bridge++ ASolver classes. The OpenACC Clover adapter
  forms the adjoint from D and gamma-five to preserve Chiral spin signs.
  It uses the same composition for the normal operator in CGNR.
- Each solve checks the full relative residual after reconstruction.
  On failure inspect the returned residual before using the output.
  See the [upstream license](BridgePP-LICENSE.txt).
- See the [Julia interface](../../src/WilsonFermion/README.md) for convergence
  criteria and [the C tests](tests/test_wilson.c) for the calling sequence.
