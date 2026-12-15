# Optional Bridge++ integration tests

Use a Julia environment with LatticeDiracOperators, Gaugefields with
Bridge++ support, JACC and MPI.jl. Build the C wrapper in
`joinpath(pkgdir(Gaugefields), "optional", "bridgepp-c")` according to its
README. Use the same MPI implementation for Julia and the wrapper.

Run from this directory. Each command starts a fresh Julia process.

```sh
export JULIA_PROJECT=/path/to/julia-environment
export OMP_NUM_THREADS=1
lib=/path/to/libbridge_c.so
julia test_julia_serial.jl "$lib"
julia test_julia_wilson.jl "$lib"
julia test_julia.jl "$lib"
julia test_operators.jl "$lib"
julia test_hmc.jl "$lib"
mpirun -n 2 julia test_julia_wilson.jl "$lib"
mpirun -n 2 julia test_julia.jl "$lib"
mpirun -n 2 julia test_operators.jl "$lib"
mpirun -n 2 julia test_hmc.jl "$lib"
```

The serial test lets the wrapper initialize MPI. The Wilson test builds
the right-hand side with the Julia operator and checks the solution error
and residual across ranks. The integration test exercises field transfers,
solver selection, nonconvergence and resource lifetimes.

The operator test compares D, D† and D†D with the Julia implementation.
It checks sequential solves, updated links, native and standard spinors,
zero sources, boundary mismatches and inconsistent batch sizes across ranks.

The short HMC test compares initial energies, energy changes, links
and reversibility on a 4⁴ lattice. It also checks incompatible operators,
closed handles and failed inversions. Use the [benchmarks](../../benchmark/bridgepp/)
for longer trajectories. Only the standard spinor conversion tests in
`../bridge_fermions.jl` run in the default suite. They require no shared
library.
