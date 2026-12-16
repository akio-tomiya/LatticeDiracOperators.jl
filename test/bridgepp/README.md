# Optional Bridge++ integration tests

Use a Julia environment with LatticeDiracOperators, Gaugefields with
Bridge++ support, JACC and MPI.jl. Build the [combined C wrapper](../../optional/bridgepp-c/). Use the same MPI implementation for Julia and the wrapper.

Run from this directory. Each command starts a fresh Julia process.

```sh
export JULIA_PROJECT=/path/to/julia-environment
export OMP_NUM_THREADS=1
lib=/path/to/libbridge_ldo.so
julia test_julia_serial.jl "$lib"
julia test_chiral.jl "$lib"
julia test_chiral_solvers.jl "$lib"
julia test_overlap.jl "$lib"
julia test_julia_wilson.jl "$lib"
julia test_julia.jl "$lib"
julia test_clover.jl "$lib"
julia test_operators.jl "$lib"
julia test_parity.jl "$lib"
julia test_device.jl "$lib"
julia test_hmc.jl "$lib"
julia test_staggered_hmc.jl "$lib"
julia test_smearing.jl "$lib"
julia test_smeared_hmc.jl "$lib"
julia test_normal.jl "$lib"
julia test_parameters.jl "$lib"
mpirun -n 2 julia test_julia_wilson.jl "$lib"
mpirun -n 2 julia test_chiral.jl "$lib"
mpirun -n 2 julia test_overlap.jl "$lib"
mpirun -n 2 julia test_julia.jl "$lib"
mpirun -n 2 julia test_clover.jl "$lib"
mpirun -n 2 julia test_operators.jl "$lib"
mpirun -n 2 julia test_parity.jl "$lib"
mpirun -n 2 julia test_device.jl "$lib"
mpirun -n 2 julia test_hmc.jl "$lib"
mpirun -n 2 julia test_staggered_hmc.jl "$lib"
mpirun -n 2 julia test_smearing.jl "$lib"
mpirun -n 2 julia test_smeared_hmc.jl "$lib"
mpirun -n 2 julia test_normal.jl "$lib"
mpirun -n 2 julia test_parameters.jl "$lib"
```

The wall tests compare the updated physical factor, Pauli–Villars factor
and ratio with a fresh generalized domain-wall operator. They also check
the force against finite differences with and without stout smearing.

To test compilation separately, run `julia test_build.jl /path/to/build cpu`.
Supply a Bridge++ source directory instead to include the upstream build.
The test builds both wrappers, checks their ABI versions and verifies that
the input archive and configuration timestamps stay unchanged.
To check compiler selection and automatic PIC flags, run

```sh
julia test_build.jl /path/to/BridgePP cpu mpicxx "-O2 -std=gnu++14 -fopenmp"
```

The serial test lets the wrapper initialize MPI. The Wilson test builds
the right-hand side with the Julia operator and checks the solution error
and residual across ranks. The integration test exercises field transfers,
solver selection and resource lifetimes. On QXS and OpenACC the tests
also exercise recoverable iteration exhaustion. On standard CPU,
Bridge++ 2.1.3 terminates the process in this case. The wrapper's
`make check` verifies that behavior in an isolated process.

The device test exercises the optional transfer path and compares the
JACC force with the original Bridge++ force. It runs on CPU and QXS via
standard storage as well. Set `LDO_REQUIRE_DIRECT=true` with the CUDA
JACC backend and OpenACC library to require direct GPU conversion on
every rank. The staggered HMC test also checks the JACC force, Hamiltonian
and reversibility for one- and two-flavor RHMC.

Rebuild the wrapper before running the two smearing tests.
`test_smearing.jl` differentiates the MD action along a random momentum,
keeping the pseudofermion fixed. It checks all five link smearings for
Wilson, Wilson-Clover and two-flavor staggered RHMC. Two stout steps also
exercise staggered flavors 1, 4 and 8. The RHMC test compares the JACC
derivative against the unprojected Bridge++ derivative after pullback.
`test_smeared_hmc.jl` checks the two-flavor trajectory against the Julia
staggered action and integrates backwards to test reversibility.

The parity test checks dictionary construction, independent link updates,
native complex vector operations, rank-local indexing and all three native
products and solves. It also samples and evaluates a native pseudofermion.
The HMC tests compare trajectories made through the common constructors with
Julia trajectories, including one- and two-flavor staggered RHMC.

The operator test compares D, D† and D†D with the Julia implementation.
It checks sequential solves, updated links, native and standard spinors,
zero sources, boundary mismatches and inconsistent batch sizes across ranks.

The normal operator test checks Wilson, Wilson-Clover and staggered fields
on an 8 × 4 × 4 × 8 lattice. It compares all three products against Julia,
recovers a known solution with direct Bridge++ CG on standard and native
fields and checks staggered D and D† solves with and without even-odd
preconditioning. On packed backends this test deliberately stops CG
after one iteration and checks the returned status and iteration count.
The corresponding `not converged` messages are expected.

The parameter test checks physical and solver updates, rejected changes,
a mass scan, multishift CG and nondefault rational orders and bounds.
The staggered HMC test checks one, two, four and eight flavors. It compares
the source, potential, projected force, Hamiltonian change and updated links
against Julia on the same hot gauge and tests reversibility.

The short Wilson and Wilson-Clover HMC test compares initial energies, energy changes, links
and reversibility on a 4⁴ lattice. It also checks incompatible operators,
closed handles and recoverable failures on packed backends. Use the [benchmarks](../../benchmark/bridgepp/)
for longer trajectories. Only the standard spinor conversion tests in
`../bridge_fermions.jl` run in the default suite. They require no shared
library.

The Clover test checks all advertised configurations against Julia operators,
including full-field solutions reconstructed from even-odd solves.
For a negative test, run `julia test_gauge_only.jl /path/to/libbridge_c.so`
with the standalone Gaugefields ABI 2 library. It checks that gauge transfers
still work after an attempted fermion call reports the missing extension.
