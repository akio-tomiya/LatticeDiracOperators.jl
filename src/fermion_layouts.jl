# Explicit StandardLayout and omitted layout have the same order but distinct
# concrete matrix types. Temporalfields requires similar(x) to retain the type.
_fermion_layout(::LatticeMatrices.LatticeMatrix_standard) = nothing
_fermion_layout(f::LatticeMatrices.LatticeMatrix_general) = lattice_layout(f)

# Preserve the gauge checkerboard on every fifth-dimensional slice.
_domainwall_layout(layout) = layout
_domainwall_layout(::LatticeMatrices.EvenOddLayout{nothing,L}) where {L} =
    LatticeMatrices.EvenOddLayout(L(); parity_ndims=4)

const _LatticeFermion = Union{WilsonFermion_4D_MPILattice,
    StaggeredFermion_4D_MPILattice, DomainwallFermion_5D_MPILattice, GeneralFermion}
_fermion_matrix(x::_LatticeFermion) = x.f
_fermion_matrix(x::GeneralFermion) = x.field

LatticeMatrices.lattice_layout(x::_LatticeFermion) = lattice_layout(_fermion_matrix(x))
LatticeMatrices.layout_storage(x::_LatticeFermion) = layout_storage(_fermion_matrix(x))

"""Copy logical components between layouts and refresh the destination halo."""
function LatticeMatrices.reorder!(dest::_LatticeFermion, src::_LatticeFermion)
    f = _fermion_matrix(dest)
    reorder!(f, _fermion_matrix(src))
    set_halo!(f)
    return dest
end

LatticeMatrices.evenodd_view(x::_LatticeFermion, even::Bool) =
    evenodd_view(_fermion_matrix(x), even)

"""
    wilson_hop!(evenodd_view(y, true), D, evenodd_view(x, false))

Write the positive hopping term κH from odd to even sites for a unit-factor
Wilson operator D = I - κH. Swap both parities for the reverse direction.
The other output parity is untouched and the output halo is left dirty.
"""
function LatticeMatrices.wilson_hop!(
    dst::LatticeMatrices.EvenOddParityView,
    D::Wilson_Dirac_operator_improved{4,T,F,<:WilsonDiracOperator4D},
    src::LatticeMatrices.EvenOddParityView,
) where {T,F}
    isone(D.factor) || throw(ArgumentError("wilson_hop! requires a unit Wilson factor"))
    for field in (parent(src), parent(dst))
        all(D.boundarycondition .== field.phases) ||
            throw(ArgumentError("Wilson hopping boundary phases must match the operator"))
    end
    return wilson_hop!(dst, D.D, src)
end
