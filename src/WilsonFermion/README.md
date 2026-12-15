# Wilson implementation layout

The v1 standard path is:

- `WilsonFermion_4D_MPILattice.jl`: the `LatticeMatrices.jl`-backed field.
- `WilsonFermion_improved.jl`: the wrapper around
  the LatticeMatrices Wilson-family operators.
- `WilsonFermion_clover.jl`: the standard wrapper around
  `LatticeMatrices.WilsonDiracCloverOperator4D`.
- `WilsonFermion_4D.jl`: common four-dimensional Wilson interfaces.

The optional Bridge++ storage is in `WilsonFermion_4D_Bridge.jl`.
Older implementations are kept in `deprecated/` and are still
included for public Julia API compatibility.

## Bridge++ Wilson storage

`WilsonFermion_4D_Bridge` represents a single four-spin Wilson field in
standard Bridge++ Field_F order. It stores local sites without halos in
a contiguous host array of `ComplexF64`. The logical Julia index order
remains `b[color,x,y,z,t,spin]`. The underlying `bridge_buffer(b)` has
the order `(color,spin,x,y,z,t)`, with x the fastest site coordinate.
The conversion preserves the spin components and performs no basis change.
Use a compatible gamma-matrix convention in the operator.

```julia
using Gaugefields, LatticeDiracOperators
U = gauge_configuration((4, 4, 4, 8))
x = Initialize_pseudofermion_fields(U[1], "Wilson")
gauss_distribution_fermion!(x; seed=23)
b = to_bridge(x)
y = similar(x)              # allocate a matching JuliaQCD spinor
substitute_fermion!(y, b)    # copy the Bridge++ spinor into y
substitute_fermion!(b, x)    # reuse b for another JuliaQCD-to-Bridge++ copy
```

`from_bridge(b, x)` is shorthand for the allocation and copy into `y`.
Only `b` supplies values. The prototype `x` determines the storage type,
precision, halo, process grid and boundary phases where available. Omitting the prototype selects
LatticeMatrices with its default Wilson boundary phases. Conversions copy
the interior, remap MPI Cartesian ranks to the default Bridge++ x-fastest
mapping, and refresh the destination halo. Use the same grid and communicator
on all ranks. Local indexing and `size(b)` use local extents.
`setindex_global!` accepts global coordinates. The constructor
`WilsonFermion_4D_Bridge(3, nx, ny, nz, nt; PEs, comm)` takes global extents.
Use `bridge_fermion(raw; owner, PEs, comm)` to wrap an existing standard
buffer. Keep the owner and data alive at a fixed address.

A `Gaugefields_4D_Bridge` link also selects
this storage through `Initialize_pseudofermion_fields`. Use the same C
wrapper session for gauge and spinor conversions. Configure MPI.jl with
the same MPI library as the wrapper. The library selects the standard CPU,
QXS or OpenACC layout. Pass the wrapper file explicitly on every context
creation, including when attaching with `initialize=false`. Relative paths
are resolved against the working directory. The internal
`Gaugefields.BridgePP` module loads the shared library and manages the
runtime. LatticeDiracOperators owns the fermion and solver bindings.
Build the [combined wrapper](../../optional/bridgepp-c/) once. Standard
spinor storage and conversion work without a wrapper.

```julia
B = to_bridge(U)
dest = Initialize_pseudofermion_fields(B[1], "Wilson")
lib = "/path/to/libbridge_ldo.so"  # replace with the desired wrapper file
ctx = BridgeContext(lib, B)
native = to_bridge_native(b, ctx)
copy_bridge!(dest, native)
@assert bridge_buffer(dest) == bridge_buffer(b)
copy_bridge!(native, b)
restored = to_bridge(native)
close(native)
close(ctx)
```

Use `to_bridge_native(x, ctx)` directly for a Wilson spinor that supports
`to_bridge(x)`. Passing an existing standard spinor avoids the staging copy.
The native field owns its data. The do-block releases it on exit.
For longer lifetimes call `close(native)` explicitly before closing the
session. Pass `bridge_handle(native)` to native C calls while it remains
open. Use distinct source and destination handles.

## Bridge++ Wilson solvers

The wrapper accepts `fermion=:Wilson` or `fermion=:Clover` with `csw` and
solves D x = b.
The selected method changes how the system is solved. For instance, `:CGNR`
forms the normal equations internally and reports the residual of D x = b.
Select `preconditioner=:EvenOdd` for Schur complement inversion with
full-field reconstruction. Query `bridge_solvers(ctx; fermion=:Clover)`
collectively to list supported combinations.

Use a C wrapper exposing `bridge_solver_create_fermion`. A native gauge
selects the context and backend. The solver owns its own copy of the links.
Use `set_gauge!(s, g)` after updating `g`. Both spinors can use standard
Bridge++ storage, or both can be native fields in the same context.

```julia
using Gaugefields, LatticeDiracOperators, LinearAlgebra
rhs_bridge = to_bridge(source)
solution_bridge = similar(rhs_bridge)
clear_fermion!(solution_bridge)
lib = "/path/to/libbridge_ldo.so"  # replace with the desired wrapper file
ctx = BridgeContext(lib, U)
@show bridge_solvers(ctx)
g = to_bridge_native(U, ctx)
solver = BridgeSolver(g; fermion=:Wilson, solver=:CGNR, kappa=0.07,
                      maxiter=1000, tolerance=1e-12)
result = solve!(solution_bridge, solver, rhs_bridge)
close(solver)
close(g)
close(ctx)

@show result.converged result.residual result.nconv
result.converged || error("Wilson solve did not converge")
solution = similar(source)
substitute_fermion!(solution, solution_bridge)
```

`solve!` writes the solution of D x = b into `solution_bridge`. The returned
`result` reports convergence, the relative Wilson residual and `nconv`,
whose meaning depends on the solver. On the standard CPU backend,
LatticeDiracOperators controls the iteration using Bridge++ field operations.
The count records CG steps or Krylov operator applications, excluding
restart residuals and final checks. `maxiter` limits outer cycles for
GMRES(m) and BiCGStab(L). QXS and OpenACC use Bridge++ solver counts.
Check `result.converged` before using the output. The copy into `solution` uses only
Julia-owned storage, so it can run after closing the context.

Close handles in reverse order of creation. If an exception interrupts
the example, close any remaining open handles before reusing the library.
`mul!(y, s, x)` applies D with an open solver. The default boundary is
(1, 1, 1, -1).

The default `:BiCGStab` uses complex inner products. All backends also
support `:CGNR`. The standard CPU build adds `:CGNE`, `:GMRES`,
`:BiCGStab_L`, `:BiCGStab_DS_L`, and `:BiCGStab_IDS_L`. Set
`krylov_dim` for the GMRES restart length (default 16) or L (default 2).
QXS and OpenACC add `:BiCGStab_real` and mixed precision `:FBiCGStab`.
For a native gauge `g` and native spinors `xn`, `bn`, use

```julia
BridgeSolver(g; kappa=0.07, solver=:FBiCGStab,
             preconditioner=:MixedPrecision, inner_precision=Float32,
             inner_solver=:BiCGStab, inner_maxiter=100, inner_tolerance=1e-4) do s
    solve!(xn, s, bn)
end
```

The inner solver can also be `:CGNR`. The outer solve uses Float64.
QXS mixed precision requires each local x and y extent to be a multiple
of four. `bridge_solvers(ctx)` returns supported combinations as named
tuples that can be splatted into `BridgeSolver(g; kappa, config...)`.

For MPI, use the same MPI implementation for Julia and Bridge++. Use
MPI.COMM_WORLD and run the same operations in the same order on all ranks
from the main thread. Pass identical solver settings and each rank's local
fields. Bridge++ handles halo communication and global reductions. Close
the context before finalizing MPI. If Julia started MPI, Julia retains
responsibility for finalization.

## Bridge++ operators on JuliaQCD spinors

`BridgeDiracOperator(U, ctx; kappa, kwargs...)` copies the current links
into a new `BridgeSolver` and reuses three standard spinor buffers.
Alternatively use `BridgeDiracOperator(g; kappa, kwargs...)` with a native
gauge. D accepts distinct native spinors for `mul!` and `solve_DinvX!`.
For D, its adjoint and the normal operator, use ordinary 4D Wilson spinors
or `WilsonFermion_4D_Bridge` buffers.
For LatticeMatrices spinors the boundary phases must match the solver.
A call with Julia spinors can use the same source and destination because it first copies
the source into private storage.

```julia
D = BridgeDiracOperator(U, ctx; kappa=0.12, tolerance=1e-12)
normal = DdagD_operator(D)      # also D' * D
mul!(y, D', x)
r = solve_DinvX!(x, normal, y)
set_gauge!(D, updated_links)
results = solve_DinvX!(solutions, D, sources)
close(D)
```

The adjoint uses γ₅ D γ₅. A normal solve first inverts D† and then D.
The relative residual is evaluated for the full product over all ranks.
If it exceeds the requested tolerance, the solver applies the inverse to
the residual once and checks again. The reported `nconv` sums Bridge++
counts for all constituent solves. Residuals refer to double precision
before rounding the result into a lower-precision destination.
A failed `solve_DinvX!` raises an error and leaves that destination unchanged.

For multiple sources, pass equal-length vectors of independent fields on
all ranks. The solves run sequentially in input order. They share the
operator's storage and return one result per source. Avoid overlapping
outputs with later inputs. To continue after a nonconverged solve, use
`solve!(solutions, solver, sources)` with the low-level `BridgeSolver`
and standard or native Bridge++ spinors.

The adjoint and normal operators borrow D. They see any subsequent
`set_gauge!(D, U)` update. Use separate operators for concurrent calls and
close D before ctx. See the [executable example](../../examples/bridgepp/wilson_operator.jl).

## Bridge++ inversions in Wilson HMC

Construct `pf` as a regular two-flavor `PseudofermionMDAction`. With a
native gauge field and an open solver for the same Wilson operator, use

```julia
fermion = BridgePseudofermionMDAction(pf, links, solver)
actions = MDActionSet(; gauge, fermion)
integrator = SextonWeingarten(; slow=:fermion, fast=:gauge, n_fast=8, ordering=PQP())
driver = md_driver(U, actions; steps=50, trajectory_length=1.0, integrator)
refresh_pseudofermion!(fermion, U, noise; seed=UInt64(23), sweep=1)
h = md_trajectory!(U, p, driver)
```

The provider borrows `links` and `solver`. Both must stay open. It checks
for a full, unsmeared 4D Wilson operator with no clover term, unit
normalization, `r=1`, matching κ and matching boundary signs. Each
potential or force evaluation uploads the current links and calls
`set_gauge!`. The standard buffers are reused across evaluations.

For a fixed pseudofermion ϕ, the potential is ‖y‖² with
y = γ₅ D⁻¹ γ₅ ϕ. The force also requires x = D⁻¹ y. Julia copies x back
into a Wilson field and uses the existing Wilson force contraction.
A failed inversion raises an error. The fields `fermion.solves` and
`fermion.max_residual` track successful inversions since the last refresh
or call to `reset_trajectory_state!`.

See [the full HMC example](../../examples/bridgepp/wilson_hmc.jl) for
momentum refresh, Metropolis acceptance, rollback and resource cleanup.

## Wilson--clover

For an MPILattice gauge field, the existing string/Dict API selects the
LatticeMatrices-backed clover operator without changing public function names:

```julia
fermion = Initialize_pseudofermion_fields(U[1], "Wilson")
parameters = Dict(
    "Dirac_operator" => "WilsonClover",
    "κ" => 0.12,
    "cSW" => 1.17,
)
D = Dirac_operator(U, fermion, parameters)
mul!(result, D, fermion)
mul!(result, D', fermion)
DdagD = DdagD_operator(U, fermion, parameters)
```

The wrapper uses the explicit-link cached LatticeMatrices entry points, so an
in-place gauge update refreshes the clover field on the next application.
Direct mutations of a link's `.A` storage must follow the LatticeMatrices
contract and call `mark_halo_dirty!`.

The standard force calls LatticeMatrices' analytic
`wilson_clover_link_pullback!` for the explicit-link cached clover application
and returns the same `U * (dS/dU)'` convention as the other LDO actions. The
action-level regression test compares this force with a Lie-direction finite
difference of the complete pseudofermion action. Forward, adjoint, `D†D`, and
force calculations all work without loading an automatic-differentiation
package.

## `linearalgebra_4D.jl`

This is a transitional collection of `LatticeMatrix` methods used by the
MPILattice wrapper. LatticeMatrices v1.1 already provides overlapping generic
implementations for `axpby!`, `dot`, scalar and matrix `mul!`, shifted
operations, and the `Oneγ` spin operators.

The exact duplicates of `axpby!`, scalar `mul!`, and the four-dimensional
`Oneγμ` kernels are kept commented during the v1 transition.  Their active
call sites use the corresponding LatticeMatrices implementations.  The local
code still needed here includes the three-field `add_matrix!` operation, the
LDO-only γ₅ projector, `MMatrix` helpers for `LatticeMatrices.Oneγ`, and
several spinor outer-product/right-multiplication methods.  These should be
replaced by existing LatticeMatrices APIs or moved upstream before this file is
removed.
