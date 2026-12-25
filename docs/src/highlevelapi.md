# High-level API parameters

The standard API keeps the existing string-keyed parameter dictionaries. This
page records the v1 MPILattice interpretation of those keys.

## Field initialization

```julia
x = Initialize_pseudofermion_fields(U[1], family; L5=2)
```

| `family` | Returned standard field | Notes |
| --- | --- | --- |
| `"Wilson"` | `WilsonFermion_4D_MPILattice` | also used by Wilson--clover |
| `"Overlap"` | `WilsonFermion_4D_MPILattice` | [Julia overlap and low modes](overlap.md) |
| `"staggered"` | `StaggeredFermion_4D_MPILattice` | also used by HISQ |
| `"Domainwall"` | `DomainwallFermion_5D_MPILattice` | Shamir coefficients |
| `"MobiusDomainwall"` | `DomainwallFermion_5D_MPILattice` | scalar Möbius coefficients |
| `"GeneralizedDomainwall"` | `DomainwallFermion_5D_MPILattice` | slice-dependent coefficients |

`L5` is used only by domain-wall families. Geometry, halo width, process grid,
communicator, precision and storage layout are inherited from the Gaugefields v1 link.

## Fermion storage layouts

Omit `layout` in `Initialize_pseudofermion_fields` to inherit the gauge
link's storage layout. Gaugefields 1.2 or later supports choosing a link
layout. With native gauge links the spinor keeps its original padded
matrix type. To override the link layout, pass a layout explicitly.
`layout=nothing` requests the original padded type and `StandardLayout()`
uses the same memory order with the general matrix type.

```julia
using Gaugefields, LatticeDiracOperators, LatticeMatrices

U = gauge_configuration((8,8,8,8); halo=1, start=:hot, seed=31, layout=EvenOddLayout())
x = Initialize_pseudofermion_fields(U[1], "Wilson")
@assert lattice_layout(x) === lattice_layout(U[1].U)
gauss_distribution_fermion!(x; seed=23)
y = similar(x)                         # same layout, independent storage
z = similar(x; layout=SplitComplexLayout{32}())
reorder!(z, x)                         # copy logical values and refresh halos
@assert lattice_layout(z) == SplitComplexLayout{32}()
native = Initialize_pseudofermion_fields(U[1], "Wilson"; layout=nothing)
reorder!(native, z)
```

Wilson, Overlap, staggered and all three domain-wall families inherit the
link layout. When inheriting `EvenOddLayout()`, domain-wall fields use
`parity_ndims=4` so every slice has the same parity as the gauge links.
Passing `layout=EvenOddLayout()` explicitly includes the fifth coordinate.
`GeneralFermion(NC, NG, global_size, process_grid; layout)` has no gauge
link and defaults to native storage. The layout controls storage only.
Even-odd preconditioning remains an independent solver option.

`SiteFirstLayout()`, `BlockedLayout{B}()` and `SplitComplexLayout{B}()`
can also be wrapped in `EvenOddLayout(...)`. The block width must divide
the local volume, or half of it for even-odd storage. LatticeMatrices
validates these constraints at construction. See the
[LatticeMatrices layout guide](https://github.com/cometscome/LatticeMatrices.jl/blob/main/LAYOUTS.md)
for custom layouts.

Construct the operator with the layout used for the solve. Its temporary
fields, solution and source must have matching layouts. After converting
a field, build the operator from the new field. Use `lattice_layout(x)`
to inspect the order and `layout_storage(x)` for the physical buffer.
Prefer `reorder!` for transfers between fields on the same process grid.
It keeps the destination boundary phases and applies them to the new halo.

### Wilson hopping on one parity

For a three-color Wilson operator with unit factor, `wilson_hop!` computes
the positive hopping term in D = I − κH. With the even-odd spinor `x`
and its workspace `y` above, compute only the even sites as follows.

```julia
D = Dirac_operator(U, x, Dict("Dirac_operator"=>"Wilson", "κ"=>0.08))
wilson_hop!(evenodd_view(y, true), D, evenodd_view(x, false))
```

The odd sites of `y` are unchanged. Swap the two flags for odd output.
The result excludes the diagonal term. Call `set_wing_fermion!(y)` when
you need a complete output halo. All global extents and the local x extent
must be even. For a full D use `mul!(y, D, x)` with `LinearAlgebra`.
See the [single-parity comparison](https://github.com/akio-tomiya/LatticeDiracOperators.jl/blob/master/benchmark/bridgepp/parity/README.md).

## Common operator parameters

```julia
D = Dirac_operator(U, x, parameters)
DdagD = DdagD_operator(U, x, parameters)
```

| Key | Default | Meaning |
| --- | --- | --- |
| `"Dirac_operator"` | required | formulation selector |
| `"eps_CG"` | `1e-19` | iterative-solver tolerance; production code should normally set this explicitly |
| `"MaxCGstep"` | `3000` | maximum Krylov iterations |
| `"method_CG"` | `"bicg"` | direct Dirac solver method |
| `"verbose_level"` | `2` | solver diagnostic verbosity; use `0` for quiet runs |
| `"boundarycondition"` | `[1, 1, 1, -1]` | spatially periodic, temporally antiperiodic phases |
| `"numtempvec_CG"` | formulation dependent | number of preallocated Krylov fields |

For staggered and domain-wall fields, a supplied boundary condition must agree
with the phases stored in the fermion's LatticeMatrix. Prefer setting phases
when the field is initialized rather than changing them only in the operator
dictionary.

## Wilson and Wilson--clover

| Key | Wilson | Wilson--clover | Meaning |
| --- | --- | --- | --- |
| `"Dirac_operator"` | `"Wilson"` | `"WilsonClover"` | selector |
| `"κ"` | required | required | hopping parameter |
| `"cSW"` | unused | `1.5612` | clover coefficient |
| `"r"` | `1.0` | `1.0` | Wilson parameter; the LM fast path currently requires one |
| `"factor"` | `1` | `1` | overall application factor |

The MPILattice Wilson path always selects the LatticeMatrices wrapper.
Compatibility flags such as `"faster version"` and `"improved gpu"` should
not be used to choose a v1 backend.

## Staggered and HISQ

| Key | Staggered | HISQ | Meaning |
| --- | --- | --- | --- |
| `"Dirac_operator"` | `"staggered"` | `"HISQ"` | selector |
| `"mass"` | required | required | fermion mass |
| `"naik_epsilon"` | unused | `0.0` | species-dependent Naik correction |

HISQ supports SU(N). Operator application supports `halo=0` or `halo>=3`;
its dynamical force requires `halo>=3`.

## Domain wall

Common keys:

| Key | Default | Meaning |
| --- | --- | --- |
| `"mass"` | required | physical mass |
| `"L5"` | required | fifth-coordinate extent; must match the field |
| `"M"` | `-1` | domain-wall height convention used by the LM operator |

Möbius parameters:

| Key | Default | Meaning |
| --- | --- | --- |
| `"b"` | `2` | scalar Möbius coefficient |
| `"c"` | `1` | scalar Möbius coefficient |

`"Domainwall"` overrides these to the Shamir preset `b=1`, `c=1`.

Generalized parameters:

| Key | Default | Meaning |
| --- | --- | --- |
| `"as"` | `ones(L5)` | left normalization by fifth slice |
| `"bs"` | `fill(1.5, L5)` | Wilson coefficient by fifth slice |
| `"cs"` | `fill(0.5, L5)` | shifted Wilson coefficient by fifth slice |

Each vector must have length `L5`.

## Action parameters

```julia
action = FermiAction(D, action_parameters)
```

| Formulation | Required action parameters |
| --- | --- |
| Wilson / Wilson--clover | none |
| Staggered / HISQ | `"Nf" => integer` |
| Domain-wall variants | none |

Staggered `Nf=4` and `Nf=8` have direct action paths. Other flavor counts use
the package's RHMC rational approximations.

## GeneralFermionAction keywords

```julia
action = GeneralFermionAction(
    U, x, apply_D!, apply_Ddag!;
    numcg=4,
    num=10,
    numg=10,
    eps_CG=1e-12,
    maxsteps=10000,
    verbose_level=2,
    numtemp=5,
)
```

`numtemp` is the number of callback work fields passed from the preallocated
pools. `num`, `numg`, and `numcg` size the fermion, gauge, and solver pools.
Increase them when a callback or nested action borrows more temporaries.

## Update an operator

Call `set_parameters!` between operations. Apply the same update on each MPI
rank. The Julia object retains its gauge links. Adjoints and normal operators
that refer to it observe changes on the next call.

```julia
import JACC
JACC.@init_backend
using LatticeDiracOperators, Gaugefields, LinearAlgebra
U = gauge_configuration((4,4,4,4); start=:hot, seed=31)
x = Initialize_pseudofermion_fields(U[1], "staggered")
gauss_distribution_fermion!(x; seed=23)
y = similar(x)
D = Dirac_operator(U, x, Dict("Dirac_operator" => "staggered", "mass" => 0.1))
for m in (0.1, 0.2, 0.3)
    set_parameters!(D; mass=m)
    mul!(y, D, x)
    @show m real(dot(y, y))
end
set_solver_parameters!(D; tolerance=1e-10, maxiter=2000)
```

| Standard Julia operator | Physical parameters |
| --- | --- |
| Staggered | `mass`, `boundary` |
| HISQ | `mass`, `naik_epsilon`, `boundary` |
| Wilson | `kappa` (or `κ`), `boundary` |
| Wilson-Clover | `kappa`, `csw` (or `cSW`), `boundary` |
| Domainwall and MobiusDomainwall | `mass`, `M`, `b`, `c`. Keep `b=c=1` for Shamir |
| GeneralizedDomainwall | `mass`, `M`, `as`, `bs`, `cs`. Keep the length equal to L5 |

For example, `set_parameters!(D; kappa=0.11, csw=1.24)` updates a Clover
operator. Domain-wall updates keep the Pauli–Villars mass at one and refresh
the generalized even-odd blocks when enabled. Reacquire inner kernels such
as `D.D5DW` after changing the parent. A separate operator constructed by
calling `D(U)` keeps its previous scalar parameters.

A change such as `set_parameters!(D; boundary=(1,1,1,1))` replaces the
four-dimensional scratch fields. Create matching source and destination
fields with `similar(x; boundarycondition=(1,1,1,1))`. Recreate actions that
own fields with the old phases. Never change physical parameters during
a trajectory. Refresh the pseudofermions before the next trajectory.

For Julia solvers, `tolerance` sets the absolute residual norm threshold.
To specify its square use `set_solver_parameters!(D; eps_CG=1e-20, MaxCGstep=2000)`.
Bridge++ uses relative residuals. Its generalized domain-wall operator
supports updates to `mass`, `M`, `bs`, `cs` and `boundary` at fixed L5.
The Bridge++ wrapper requires every `as` entry to be one. See
`optional/bridgepp-c/bridge.md` for build instructions and examples.
