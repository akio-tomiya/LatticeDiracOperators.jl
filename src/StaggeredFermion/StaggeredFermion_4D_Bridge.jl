"""
    StaggeredFermion_4D_Bridge(nc, nx, ny, nz, nt; PEs=nothing, comm=nothing)

One-component Bridge++ spinor. The host buffer stores (color, 1, x, y, z, t)
with no halo. Supply global extents and a process grid.
"""
struct StaggeredFermion_4D_Bridge{NC,O,C} <: AbstractFermionfields_4D{NC}
    f::Array{ComplexF64,6}
    owner::O
    NC::Int
    NX::Int
    NY::Int
    NZ::Int
    NT::Int
    NG::Int
    NDW::Int
    Dirac_operator::String
    PEs::NTuple{4,Int}
    PN::NTuple{4,Int}
    coords::NTuple{4,Int}
    comm::C
end

function StaggeredFermion_4D_Bridge(nc, nx, ny, nz, nt; PEs=nothing, comm=nothing, nowing=true)
    nowing || throw(ArgumentError("Bridge++ spinors have no halo"))
    comm = prepare_communicator(resolve_communicator(comm))
    grid = _spinor_grid(PEs, comm)
    dims = (nx, ny, nz, nt)
    nc > 0 && all(>(0), dims) && all(iszero, dims .% grid) ||
        throw(DimensionMismatch("expected positive sizes divisible by the process grid"))
    return bridge_fermion(zeros(ComplexF64, nc, 1, (dims .÷ grid)...); PEs=grid, comm)
end

const _BridgeStag = StaggeredFermion_4D_Bridge
bridge_buffer(x::_BridgeStag) = x.f
Base.eltype(::Type{<:_BridgeStag}) = ComplexF64
Base.eltype(::_BridgeStag) = ComplexF64
Base.size(x::_BridgeStag) = (x.NC, x.PN..., 1)
Base.length(x::_BridgeStag) = length(x.f)
Base.similar(x::_BridgeStag) = bridge_fermion(similar(x.f); x.PEs, x.comm)
get_myrank(x::_BridgeStag) = comm_rank(x.comm)
get_nprocs(x::_BridgeStag) = comm_size(x.comm)
barrier(x::_BridgeStag) = communicator_barrier(x.comm)
set_wing_fermion!(::_BridgeStag, args...) = nothing
function clear_fermion!(x::_BridgeStag)
    GC.@preserve x fill!(x.f, 0)
    return x
end
for N in (1, 6)
    @eval begin
        Base.getindex(x::_BridgeStag, I::Vararg{Any,$N}) = GC.@preserve x _spinor_view(x)[I...]
        function Base.setindex!(x::_BridgeStag, v, I::Vararg{Any,$N})
            GC.@preserve x _spinor_view(x)[I...] = v
            return v
        end
    end
end
_spinor_layout(x::_BridgeStag) = (x.PEs, x.comm)
_spinor_layout(x::StaggeredFermion_4D_MPILattice) = (x.f.dims, x.f.comm)
function to_bridge(x::Union{StaggeredFermion_4D_MPILattice,_BridgeStag})
    grid, comm = _spinor_layout(x)
    b = _BridgeStag(x.NC, x.NX, x.NY, x.NZ, x.NT; PEs=grid, comm)
    return substitute_fermion!(b, x)
end
function from_bridge(b::_BridgeStag)
    x = StaggeredFermion_4D_MPILattice(b.NC, b.NX, b.NY, b.NZ, b.NT; b.PEs, b.comm)
    return substitute_fermion!(x, b)
end
from_bridge(b::_BridgeStag, x::StaggeredFermion_4D_MPILattice) = substitute_fermion!(similar(x), b)
function substitute_fermion!(a::_BridgeStag, b::_BridgeStag)
    _check_spinor(a, b)
    GC.@preserve a b copyto!(a.f, b.f)
    return a
end
substitute_fermion!(b::_BridgeStag, x::StaggeredFermion_4D_MPILattice) = _lattice_spinor!(b, x, true)
substitute_fermion!(x::StaggeredFermion_4D_MPILattice, b::_BridgeStag) = _lattice_spinor!(b, x, false)
