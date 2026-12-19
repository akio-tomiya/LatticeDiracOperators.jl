# Public v1 API index

This page collects docstrings for the recommended LDO v1 entry points. The
package intentionally retains a much larger exported compatibility surface;
those names are not part of the v1 backend contract.

## Standard fields and operators

```@docs
Initialize_pseudofermion_fields
WilsonFermion_4D_MPILattice
StaggeredFermion_4D_MPILattice
DomainwallFermion_5D_MPILattice
Dirac_operator
DdagD_operator
OverlapDiracOperator
overlap_lowmodes
set_lowmodes!
set_parameters!
set_solver_parameters!
```

## Solvers

```@docs
solve_DinvX!
SolverDiagnostics
```

Gaussian initialization is performed with
`gauss_distribution_fermion!(field)`. The method is defined for each standard
field so it can respect the field's storage and halo representation.

## Actions and forces

```@docs
FermiAction
TopologyFixingAction
evaluate_FermiAction
gauss_sampling_in_action!
sample_pseudofermions!
calc_UdSfdU
calc_UdSfdU!
PseudofermionMDAction
refresh_pseudofermion!
```

## Optional Bridge++ interface

See [Wilson and Wilson--clover](wilson.md#Optional-Bridge-integration)
for the distinction between standard storage and a native solve. The
combined wrapper also supports staggered, Shamir, Möbius, generalized
domain-wall and overlap operators. Use `set_lowmodes!(D, modes)` to project
the modes returned by `bridge_lowmodes` and `set_lowmodes!(D, nothing)`
to disable projection. Recompute them after changing the links or parameters.

```@docs
WilsonFermion_4D_Bridge
StaggeredFermion_4D_Bridge
DomainwallFermion_5D_Bridge
bridge_fermion
LatticeDiracOperators.build_bridge_wrapper
BridgeNativeFermion
BridgeSolver
bridge_solvers
solve!
set_gauge!
BridgeDiracOperator
BridgeWallOperator
apply_sign!
bridge_lowmodes
apply_rational!
set_rational_parameters!
BridgePseudofermionMDAction
```

## User-defined operators

```@docs
GeneralFermion
DdagDgeneral
GeneralFermionAction
```

`mul_AshiftB!`, `mul_shiftAshiftB!`, `γ1`, `γ2`, `γ3`, and `γ4` are
re-exported from LatticeMatrices for callback construction. Their low-level
field semantics follow the LatticeMatrices API.

## Domain-wall measurements

```@docs
solve_domainwall_physical_propagator!
domainwall_physical_point_propagators
domainwall_residual_mass_correlator
import_domainwall_physical_source!
domainwall_residual_mass_gradient
Renew
```

See [Legacy API and examples](howtouse.md) for the pre-v1 concrete types and
low-level exported helpers that remain available for compatibility.
