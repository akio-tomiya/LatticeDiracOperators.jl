# Wilson implementation layout

The v1 standard path is:

- `WilsonFermion_4D_MPILattice.jl`: the `LatticeMatrices.jl`-backed field.
- `WilsonFermion_improved.jl`: the wrapper around
  the LatticeMatrices Wilson-family operators.
- `WilsonFermion_clover.jl`: the standard wrapper around
  `LatticeMatrices.WilsonDiracCloverOperator4D`.
- `WilsonFermion_4D.jl`: common four-dimensional Wilson interfaces.

Implementations outside this path are kept in `deprecated/` and are still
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
y = from_bridge(b, x)
substitute_fermion!(b, x)
substitute_fermion!(y, b)
```

`from_bridge(b, x)` allocates like the prototype, preserving its precision,
halo and boundary phases where available. Omitting the prototype selects
LatticeMatrices with its default Wilson boundary phases. Conversions copy
the interior, remap MPI Cartesian ranks to the default Bridge++ x-fastest
mapping, and refresh the destination halo. Use the same grid and communicator
on all ranks. Local indexing and `size(b)` use local extents.
`setindex_global!` accepts global coordinates. The constructor
`WilsonFermion_4D_Bridge(3, nx, ny, nz, nt; PEs, comm)` takes global extents.
Use `bridge_fermion(raw; owner, PEs, comm)` to wrap an existing standard
buffer. Keep the owner and data alive at a fixed address.

With the Bridge++ API in Gaugefields, a standard gauge link also selects
this storage through `Initialize_pseudofermion_fields`. Use the same C
wrapper session for gauge and spinor conversions. Configure MPI.jl with
the same MPI library as the wrapper. The library selects the standard CPU,
QXS or OpenACC layout. Pass the wrapper file explicitly on every context
creation, including when attaching with `initialize=false`. Relative paths
are resolved against the working directory. The internal
`Gaugefields.BridgePP` module handles loading and all C calls. Standard
spinor storage and conversion work without a wrapper.

```julia
B = to_bridge(U)
dest = Initialize_pseudofermion_fields(B[1], "Wilson")
lib = "/path/to/libbridge_c.so"  # replace with the desired wrapper file
ctx = BridgeContext(lib, B)
try
    to_bridge_native(b, ctx) do native
        copy_bridge!(dest, native)
        @assert bridge_buffer(dest) == bridge_buffer(b)
        copy_bridge!(native, b)
        restored = to_bridge(native)
    end
finally
    close(ctx)
end
```

Use `to_bridge_native(x, ctx)` directly for a Wilson spinor that supports
`to_bridge(x)`. Passing an existing standard spinor avoids the staging copy.
The native field owns its data. The do-block releases it on exit.
For longer lifetimes call `close(native)` explicitly before closing the
session. Pass `bridge_handle(native)` to native C calls while it remains
open. Use distinct source and destination handles.

## Bridge++ Wilson solvers

Use a C wrapper exposing `bridge_solver_create_native_ex`. A native gauge
selects the context and backend. The solver owns its own copy of the links.
Use `set_gauge!(s, g)` after updating `g`. Both spinors can use standard
Bridge++ storage, or both can be native fields in the same context.

```julia
using Gaugefields, LatticeDiracOperators, LinearAlgebra
B, b = to_bridge(U), to_bridge(source)
x = Initialize_pseudofermion_fields(B[1], "Wilson")
lib = "/path/to/libbridge_c.so"  # replace with the desired wrapper file
ctx = BridgeContext(lib, B)
try
    @show bridge_solvers(ctx)
    to_bridge_native(B, ctx) do g
        BridgeSolver(g; fermion=:Wilson, solver=:CGNR, kappa=0.07,
                     maxiter=1000, tolerance=1e-12) do s
            result = solve!(x, s, b)
            @show result.converged result.residual result.nconv
            result.converged || error("Wilson solve did not converge")
        end
    end
finally
    close(ctx)
end
```

`mul!(y, s, x)` applies D. The default boundary is (1, 1, 1, -1).
`solve!` solves D x = b and returns the relative Wilson residual. The
meaning of `nconv` depends on the solver. On nonconvergence, x contains the
last iterate. Explicitly close every solver and field outside do-blocks.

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
