# Bridge++ benchmarks

## Julia environment

From this directory, develop the local checkout and select the same MPI
implementation that was used to build the wrapper. For a system MPI run

```sh
julia --project=. -e 'using Pkg; Pkg.develop(path="../.."); Pkg.instantiate()'
julia --project=. -e 'using MPIPreferences; MPIPreferences.use_system_binary()'
export OMP_NUM_THREADS=1 JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
lib=/absolute/path/to/libbridge_ldo.so
```

Follow the [combined wrapper build instructions](../../optional/bridgepp-c/). Keep MPI ranks,
CPU affinity and thread counts fixed across runs. Choose a time extent
divisible by the rank count. Start a new process for each library.

## Wilson storage layouts

See the [Wilson layout and CG measurements](../../docs/src/wilson_layouts.md)
and the [single-parity comparison](../../docs/src/wilson_parity.md) for
results, methodology and reproduction commands.

```sh
mpirun -n 1 julia --project=. wilson_layouts.jl "$lib" 12 native eo split32 eosplit32
```

## GPU spinor transfers and RHMC force

Use a separate environment with CUDA.jl, JACC configured for CUDA, MPI.jl,
Gaugefields and this LDO checkout. Rebuild the combined OpenACC library.
Run one benchmark at a time on otherwise idle GPUs.

```sh
julia device.jl "$lib" 12
mpirun -n 2 julia device.jl "$lib" 12
```

The device benchmark checks that direct transfer is active, compares the
input and output paths for Wilson and staggered products and solves, then
compares one staggered RHMC force evaluation using each backend. Each
`ms` row includes the median followed by 11 samples after two warm-ups.
Each sample uses the slowest rank and includes device synchronization.
The force measurement includes the gauge upload. It excludes the rest of
the MD trajectory.

## Two-flavor staggered RHMC with and without stout smearing

```sh
julia smeared_rhmc.jl "$lib" 12 3
mpirun -n 2 julia smeared_rhmc.jl "$lib" 12 3
```

The arguments are the combined library, lattice extent and an odd sample
count. Use `LDO_REQUIRE_DIRECT=true` to assert CUDA/OpenACC spinor transfers.
On CPU and QXS the same script uses the standard transfer path.

The two cases use the same hot start, momenta and Gaussian noise with
mass 0.6 and β = 5.5. The second case applies two stout steps with ρ = 0.08.
Each trial resets the gauge configuration and refreshes the pseudofermion
before timing. The first trial warms up compilation. Each remaining row
reports the case, index, slowest rank time in seconds, ΔH, proposal
plaquette and maximum solve residual. The median covers a length-one
MD trajectory with endpoint Hamiltonians, 50 Sexton–Weingarten outer steps
and eight inner gauge subdivisions. Refresh, the plaquette measurement
and the Metropolis decision are outside the timing. Each timing repeats the same proposal.

## Repeated Wilson solves

```sh
mpirun --bind-to core -n 2 julia --project=. wilson_solver.jl "$lib" 12
```

The extent L selects an L × L × L × 2L lattice. The script constructs
a source with the Julia operator at κ = 0.12 and reuses one BiCGStab
solver. After two warm-up solves, each `sample` row reports L, ranks, sample
index, maximum solve time across ranks in milliseconds, `nconv` and the
relative residual. Timing includes the wrapper's standard spinor transfers.
The final `check` row gives the relative residual and solution error computed
in Julia.

## Paired HMC trajectories

```sh
mpirun --bind-to core -n 2 julia --project=. wilson_hmc.jl "$lib" 12 3
```

The last two arguments select the extent in all four directions and the
number of measured trajectories. The script discards one short warm-up
proposal. Both paths use the same hot SU(3) links, momentum, pseudofermion
noise and acceptance draw. The order alternates between trajectories.
The Julia path uses LatticeMatrices and CG. The other path uses Bridge++
BiCGStab for the inversions and Bridge++ for D† and the fermion force.
Julia handles the gauge action, integration, noise and acceptance on both paths.

Both paths use the plaquette action at β = 5.5, two unsmeared Wilson
flavors at κ = 0.08, and antiperiodic temporal fermion boundaries. A
unit-length trajectory uses Sexton–Weingarten PQP integration with 50
outer steps and 8 inner subdivisions. The Julia CG tolerance on the
squared residual is 1e-24. The Bridge++ relative tolerance is 1e-12.

The CSV header identifies total and MD times in seconds, each maximized
over ranks. Total time covers momentum and pseudofermion refresh, MD,
and the acceptance decision. It excludes driver construction and the copies
used to restore the common input. The script checks the initial energy, ΔH,
accept/reject decision, proposed links, solve count and residuals. It
compares the proposals even when both are rejected. On rejection the
saved initial configuration stays unchanged for the next pair.

## Standalone Bridge++ HMC

This CPU comparison uses Bridge++ 2.1.3 directly. Supply an original
source tree with its build files. The script builds a separate copy.

```sh
export BRIDGE_SOURCE=/absolute/path/to/BridgePP-2.1.3
export RUN=$(mktemp -d)
bash native/build.sh
export OMP_NUM_THREADS=1
mpirun --bind-to core -n 2 "$RUN/native_hmc" 12 50 8 1 3 CG
```

The arguments are L, outer steps, inner subdivisions, trajectory length,
trajectory count and solver (`CG` or `BiCGStab_Cmplx`). Bridge++ generates
its own hot links and random numbers, integrates the two action levels and
runs Metropolis without Julia or the wrapper. The physical parameters match
the paired run. The independent random streams produce different trajectories.
Compare timings across implementations and use the paired run for numerical
agreement. Each `native` row gives L, ranks, outer and inner counts, length,
solver, trajectory, maximum wall time in seconds for `HMC_General::update`
and the final plaquette.
