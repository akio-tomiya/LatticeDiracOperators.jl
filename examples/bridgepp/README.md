# Wilson spinors and Bridge++ solvers

Run these examples from the repository root. The conversion example only
uses Julia packages and needs no MPI or Bridge++ installation.

```sh
julia --project=. examples/bridgepp/conversion.jl
```

For the other examples, use an environment with MPI.jl, JACC, Gaugefields
and LatticeDiracOperators. The [benchmark environment](../../benchmark/bridgepp/)
is one option. Build the optional C wrapper following the README in
`joinpath(pkgdir(Gaugefields), "optional", "bridgepp-c")`. Use the same
MPI implementation for Julia and the wrapper. Start a fresh Julia process
for each example and supply the library path explicitly.

```sh
export JULIA_PROJECT="$PWD/benchmark/bridgepp"
export OMP_NUM_THREADS=1
lib=/absolute/path/to/libbridge_c.so
julia examples/bridgepp/wilson_solver.jl "$lib"
julia examples/bridgepp/wilson_operator.jl "$lib"
julia examples/bridgepp/solver_reuse.jl "$lib"
mpirun -n 2 julia examples/bridgepp/wilson_hmc.jl "$lib" 12 3
```

- [Wilson solve](wilson_solver.jl) constructs a known solution, forms the
  source in Julia and verifies the Bridge++ solution with the Julia operator.
- [Operator interface](wilson_operator.jl) uses ordinary JuliaQCD Wilson
  fields for D, D†, D†D and a pair of right-hand sides.
- [Solver reuse](solver_reuse.jl) replaces the gauge configuration, updates
  the solver and solves a second system using native spinors.
- [Wilson HMC](wilson_hmc.jl) takes the lattice extent and trajectory count
  after the library path. Defaults are 12 sites per direction and one
  trajectory. Each rank uses the same Metropolis draw. A rejected proposal
  restores the last accepted gauge field.

The MPI examples partition the time direction. Choose a rank count that
divides its extent. See the [Wilson API](../../src/WilsonFermion/README.md)
for field layouts, solver options and the order in which to close handles.
