# Bridge++ fermion examples

Run these examples from the repository root. The conversion example only
uses Julia packages and needs no MPI or Bridge++ installation.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. examples/bridgepp/conversion.jl
```

For the other examples, use an environment with MPI.jl, JACC, Gaugefields
and LatticeDiracOperators. The [benchmark environment](../../benchmark/bridgepp/)
is one option. Build the [combined C wrapper](../../optional/bridgepp-c/bridge.md#build-the-combined-library).
The commands below assume the wrapper uses the system MPI.
Start a fresh Julia process for each example and supply the library path
explicitly. On standard CPU, Bridge++ 2.1.3
[terminates the process](../../optional/bridgepp-c/bridge.md#what-happens-at-the-iteration-limit)
if a solver exhausts its iterations.

```sh
export JULIA_PROJECT="$PWD/benchmark/bridgepp"
julia -e 'using Pkg; Pkg.develop(path=pwd()); Pkg.instantiate()'
julia -e 'using MPIPreferences; MPIPreferences.use_system_binary()'
export OMP_NUM_THREADS=1
lib=/absolute/path/to/libbridge_ldo.so
julia examples/bridgepp/wilson_solver.jl "$lib"
julia examples/bridgepp/wilson_operator.jl "$lib"
julia examples/bridgepp/solver_reuse.jl "$lib"
mpirun -n 2 julia examples/bridgepp/wilson_hmc.jl "$lib" 12 3
mpirun -n 2 julia examples/bridgepp/clover_hmc.jl "$lib" 12 3
mpirun -n 2 julia examples/bridgepp/staggered_hmc.jl "$lib" 12 3 4
julia examples/bridgepp/common_interface.jl "$lib" 12
julia examples/bridgepp/device_rhmc.jl "$lib" 12
julia examples/bridgepp/smeared_rhmc.jl "$lib" 12
julia examples/bridgepp/domainwall_hmc.jl "$lib"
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
- [Wilson-Clover HMC](clover_hmc.jl) uses the same trajectory parameters
  with cSW = 1.2, direct Bridge++ CG on D†D and the Bridge++ Clover force.
- [Staggered HMC](staggered_hmc.jl) uses the one-link operator at mass
  0.7. The final argument selects one or two flavors (RHMC with multishift
  CG), four flavors (default, even sites) or eight flavors (full lattice).
- [Common interface](common_interface.jl) changes the staggered mass
  and runs one two-flavor RHMC trajectory. [Device transfers](device_rhmc.jl)
  and [stout smearing](smeared_rhmc.jl) use the same driver with a JACC
  force. Direct GPU transfers require JACC CUDA and the OpenACC wrapper.
- [Möbius domain-wall HMC](domainwall_hmc.jl) runs one two-flavor
  trajectory on a 4⁴ lattice with L5 = 4 and two stout steps. See the
  [generalized operator example](../../optional/bridgepp-c/bridge.md#update-generalized-domain-wall-coefficients)
  to change the coefficients on each layer.

The MPI examples partition the time direction. Choose a rank count that
divides its extent. See the [Bridge++ guide](../../optional/bridgepp-c/bridge.md)
for field layouts, solver options and the order in which to close handles.
