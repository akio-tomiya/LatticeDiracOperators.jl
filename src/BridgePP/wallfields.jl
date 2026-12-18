export DomainwallFermion_5D_Bridge
import Gaugefields: bridge_buffer, from_bridge
import .Dirac_operators: bridge_fermion

"""Halo-free local Bridge++ wall field in (color, spin, x, y, z, t, layer) order."""
struct DomainwallFermion_5D_Bridge{NC,C} <: Dirac_operators.AbstractFermionfields_5D{NC}
    f::Array{ComplexF64,7}
    NC::Int
    NG::Int
    L5::Int
    PN::NTuple{4,Int}
    PEs::NTuple{4,Int}
    coords::NTuple{4,Int}
    comm::C
end
const _WallField = DomainwallFermion_5D_Bridge
const _WallLattice = DomainwallFermion_5D_MPILattice

function bridge_fermion(data::Array{ComplexF64,7}; PEs=nothing, comm=nothing)
    size(data,1) == 3 && size(data,2) == 4 && size(data,7) >= 2 && !isempty(data) ||
        throw(DimensionMismatch("expected (3,4,nx,ny,nz,nt,L5) with L5 ≥ 2"))
    comm = Dirac_operators.prepare_communicator(Dirac_operators.resolve_communicator(comm))
    grid = Dirac_operators._spinor_grid(PEs, comm)
    coords = Tuple(CartesianIndices(grid)[Dirac_operators.comm_rank(comm) + 1]) .- 1
    return _WallField{3,typeof(comm)}(data, 3, 4, size(data,7), size(data)[3:6], grid, coords, comm)
end
function DomainwallFermion_5D_Bridge(nc, nx, ny, nz, nt, L5; PEs=nothing, comm=nothing)
    comm = Dirac_operators.prepare_communicator(Dirac_operators.resolve_communicator(comm))
    grid = Dirac_operators._spinor_grid(PEs, comm)
    dims = (nx,ny,nz,nt)
    all(iszero, dims .% grid) || throw(DimensionMismatch("grid must divide the lattice"))
    return bridge_fermion(zeros(ComplexF64, nc, 4, (dims .÷ grid)..., L5); PEs=grid, comm)
end
bridge_buffer(x::_WallField) = x.f
Base.size(x::_WallField) = (3, x.PN..., 4, x.L5)
Base.length(x::_WallField) = length(x.f)
Base.eltype(::Type{<:_WallField}) = ComplexF64
Base.similar(x::_WallField) = bridge_fermion(similar(x.f); x.PEs, x.comm)
Dirac_operators._spinor_view(x::_WallField) = PermutedDimsArray(x.f,(1,3,4,5,6,2,7))
Base.getindex(x::_WallField, i::Vararg{Integer}) = Dirac_operators._spinor_view(x)[i...]
Base.setindex!(x::_WallField, v, i::Vararg{Integer}) = (Dirac_operators._spinor_view(x)[i...] = v)
clear_fermion!(x::_WallField) = (fill!(x.f, 0); x)
set_wing_fermion!(::_WallField, args...) = nothing

function Dirac_operators._check_spinor(a::_WallField, b::_WallField)
    size(a) == size(b) && a.PEs == b.PEs && a.comm == b.comm ||
        throw(DimensionMismatch("incompatible wall fields"))
end
function Dirac_operators._check_spinor(a::_WallField, b::_WallLattice)
    b.NC == 3 && (a.PN..., a.L5) == b.f.PN && (a.PEs..., 1) == b.f.dims &&
        (prod(a.PEs) == 1 || a.comm == b.f.comm) || throw(DimensionMismatch("incompatible wall geometry"))
end
function substitute_fermion!(a::_WallField, b::_WallField)
    Dirac_operators._check_spinor(a,b)
    copyto!(a.f,b.f)
    return a
end
@inline function _wall_site!(site, buf, field, indexer, nw, pack)
    pos = LatticeMatrices.delinearize(indexer, site, nw)
    @inbounds for s in 1:4, c in 1:3
        k = c + 3*(s-1) + 12*(site-1)
        if pack
            buf[k] = field[c,s,pos...]
        else
            field[c,s,pos...] = buf[k]
        end
    end
end
function _wall_copy!(b, x, pack)
    Dirac_operators._check_spinor(b,x)
    f = x.f
    coords = (b.coords..., 0)
    reorder = coords != f.coords
    host = reorder ? similar(b.f) : b.f
    reorder && !pack && Dirac_operators._exchange_spinor!(host, b.f, f, coords, false)
    if layout_storage(f) isa Array
        ranges = ntuple(d -> (f.nw+1):(f.nw+f.PN[d]), 5)
        core = view(f.A, :, :, ranges...)
        pack ? copyto!(host, core) : copyto!(core, host)
    else
        device = similar(layout_storage(f), ComplexF64, length(host))
        pack || copyto!(device, vec(host))
        JACC.parallel_for(prod(f.PN), _wall_site!, device, f.A, f.indexer, f.nw, pack)
        JACC.synchronize()
        pack && copyto!(vec(host), device)
    end
    reorder && pack && Dirac_operators._exchange_spinor!(b.f, host, f, coords, true)
    if !pack
        Dirac_operators._mark_halo_dirty!(f)
        set_wing_fermion!(x)
    end
    return pack ? b : x
end
substitute_fermion!(b::_WallField, x::_WallLattice) = _wall_copy!(b,x,true)
substitute_fermion!(x::_WallLattice, b::_WallField) = _wall_copy!(b,x,false)
to_bridge(x::_WallLattice) = substitute_fermion!(
    bridge_fermion(Array{ComplexF64}(undef, 3, 4, x.f.PN...); PEs=x.f.dims[1:4], x.f.comm), x)
to_bridge(x::_WallField) = substitute_fermion!(similar(x),x)
from_bridge(x::_WallField, prototype::_WallLattice) = substitute_fermion!(similar(prototype), x)
function from_bridge(x::_WallField)
    y = _WallLattice(3, (x.PN .* x.PEs)..., x.L5; x.PEs, x.comm)
    return substitute_fermion!(y, x)
end
function gauss_distribution_fermion!(x::_WallField; kwargs...)
    y = _WallLattice(3, (x.PN .* x.PEs)..., x.L5; x.PEs, x.comm)
    gauss_distribution_fermion!(y; kwargs...)
    return substitute_fermion!(x, y)
end

function convert_to_normalvector(x::_WallField)
    prod(x.PEs) == 1 && return vec(Array(Dirac_operators._spinor_view(x)))
    global_field = LatticeMatrices.gather_and_bcast_matrix(from_bridge(x).f)
    return vec(permutedims(global_field, (1,3,4,5,6,2,7)))
end
function substitute_fermion!(x::_WallField, values::AbstractVector)
    dims = (3, (x.PN .* x.PEs)..., 4, x.L5)
    length(values) == prod(dims) || throw(DimensionMismatch("expected a global wall vector"))
    ranges = ntuple(d -> (x.coords[d]*x.PN[d]+1):((x.coords[d]+1)*x.PN[d]), 4)
    core = view(reshape(Array(values), dims), :, ranges..., :, :)
    permutedims!(x.f, core, (1,6,2,3,4,5,7))
    return x
end
