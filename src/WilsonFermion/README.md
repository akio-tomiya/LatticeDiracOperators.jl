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
the same MPI library as the wrapper. The library selects the CPU or
OpenACC layout.

```julia
B = to_bridge(U)
dest = Initialize_pseudofermion_fields(B[1], "Wilson")
ctx = BridgeContext(ENV["BRIDGE_C_LIBRARY"], B)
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

The native field owns its data. The do-block releases it on exit.
For longer lifetimes call `close(native)` explicitly before closing the
session. Pass `bridge_handle(native)` to native C calls while it remains
open. Use distinct source and destination handles.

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
