import Gaugefields
import LatticeMatrices: SerialCommunicator

# Share the conversion API when the installed Gaugefields provides it.
@static if isdefined(Gaugefields, :to_bridge)
    import Gaugefields: to_bridge, from_bridge, bridge_buffer
end

"""
    WilsonFermion_4D_Bridge(nc, nx, ny, nz, nt; PEs=nothing, comm=nothing)

Zero-initialized, halo-free Wilson spinor in standard Bridge++ Field_F order.
Logical indexing is local (color, x, y, z, t, spin). The contiguous host
buffer has shape (color, spin, x, y, z, t). Dimensions passed to the
constructor are global. Boundary signs are applied by the operator.
"""
struct WilsonFermion_4D_Bridge{NC,O,C} <: WilsonFermion_4D{NC}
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

function _spinor_grid(PEs, comm)
    grid = isnothing(PEs) ? (1, 1, 1, comm_size(comm)) : Tuple(Int.(PEs))
    length(grid) == 4 && all(>(0), grid) && prod(grid) == comm_size(comm) ||
        throw(ArgumentError("expected four positive process counts matching the communicator"))
    return grid
end

"""
    bridge_fermion(data::Array{ComplexF64,6}; owner=data, PEs=nothing, comm=nothing)

Wrap a local Field_F buffer without copying. For borrowed memory retain its
owner and keep the field open and at a fixed address while views are live.
"""
function bridge_fermion(data::Array{ComplexF64,6}; owner=data, PEs=nothing, comm=nothing)
    size(data, 2) == 4 && !isempty(data) ||
        throw(DimensionMismatch("expected a nonempty array with four spin components"))
    comm = prepare_communicator(resolve_communicator(comm))
    grid = _spinor_grid(PEs, comm)
    coords = Tuple(CartesianIndices(grid)[comm_rank(comm) + 1]) .- 1
    nc, pn = size(data, 1), size(data)[3:6]
    return WilsonFermion_4D_Bridge{nc,typeof(owner),typeof(comm)}(
        data, owner, nc, (pn .* grid)..., 4, 0, "Wilson", grid, pn, coords, comm)
end

function WilsonFermion_4D_Bridge(nc, nx, ny, nz, nt; PEs=nothing, comm=nothing)
    comm = prepare_communicator(resolve_communicator(comm))
    grid = _spinor_grid(PEs, comm)
    dims = (nx, ny, nz, nt)
    nc > 0 && all(>(0), dims) && all(iszero, dims .% grid) ||
        throw(DimensionMismatch("expected positive sizes divisible by the process grid"))
    return bridge_fermion(zeros(ComplexF64, nc, 4, (dims .÷ grid)...); PEs=grid, comm)
end

@static if isdefined(Gaugefields, :Gaugefields_4D_Bridge)
    function Initialize_WilsonFermion(u::Gaugefields.Gaugefields_4D_Bridge; nowing=true)
        nowing || throw(ArgumentError("Bridge++ Field_F storage has no halo"))
        return WilsonFermion_4D_Bridge(u.NC, u.NX, u.NY, u.NZ, u.NT; u.PEs, u.comm)
    end
    function Initialize_pseudofermion_fields(u::Gaugefields.Gaugefields_4D_Bridge,
                                            family::String; kwargs...)
        family == "Wilson" || throw(ArgumentError("Field_F requires a Wilson spinor"))
        return Initialize_WilsonFermion(u; kwargs...)
    end
end

bridge_buffer(x::WilsonFermion_4D_Bridge) = x.f
Base.eltype(::Type{<:WilsonFermion_4D_Bridge}) = ComplexF64
Base.eltype(::WilsonFermion_4D_Bridge) = ComplexF64
Base.size(x::WilsonFermion_4D_Bridge) = (x.NC, x.PN..., 4)
Base.length(x::WilsonFermion_4D_Bridge) = length(x.f)
Base.similar(x::WilsonFermion_4D_Bridge) = bridge_fermion(similar(x.f); x.PEs, x.comm)
get_myrank(x::WilsonFermion_4D_Bridge) = comm_rank(x.comm)
get_nprocs(x::WilsonFermion_4D_Bridge) = comm_size(x.comm)
barrier(x::WilsonFermion_4D_Bridge) = communicator_barrier(x.comm)
set_wing_fermion!(::WilsonFermion_4D_Bridge, bc) = nothing
function clear_fermion!(x::WilsonFermion_4D_Bridge)
    GC.@preserve x fill!(x.f, 0)
    return x
end

const _spin_last = (1, 3, 4, 5, 6, 2)
@inline _spinor_view(x) = PermutedDimsArray(x.f, _spin_last)
for N in (1, 6)
    @eval begin
        Base.@propagate_inbounds function Base.getindex(x::WilsonFermion_4D_Bridge, I::Vararg{Any,$N})
            GC.@preserve x _spinor_view(x)[I...]
        end
        Base.@propagate_inbounds function Base.setindex!(x::WilsonFermion_4D_Bridge, v, I::Vararg{Any,$N})
            GC.@preserve x _spinor_view(x)[I...] = v
            return v
        end
    end
end

function setindex_global!(a::WilsonFermion_4D_Bridge, v, c, x, y, z, t, spin)
    pos = (x, y, z, t)
    checkbounds(Bool, CartesianIndices((a.NC, a.NX, a.NY, a.NZ, a.NT, 4)),
                c, pos..., spin) || throw(BoundsError(a, (c, pos..., spin)))
    loc = pos .- a.coords .* a.PN
    all(d -> 1 <= loc[d] <= a.PN[d], 1:4) && (a[c, loc..., spin] = v)
    return v
end
setvalue_fermion!(a::WilsonFermion_4D_Bridge, v, c, x, y, z, t, s) =
    setindex_global!(a, v, c, x, y, z, t, s)

_spinor_layout(x::WilsonFermion_4D_MPILattice) = (x.f.dims, x.f.comm)
_spinor_layout(x::WilsonFermion_4D_Bridge) = (x.PEs, x.comm)
_spinor_layout(::WilsonFermion_4D) = ((1, 1, 1, 1), SerialCommunicator())
_spinor_size(x) = (x.NC, x.NX, x.NY, x.NZ, x.NT, x.NG)

function _check_spinor(a, b)
    _spinor_size(a) == _spinor_size(b) || throw(DimensionMismatch("spinor dimensions differ"))
    grid, comm = _spinor_layout(a)
    other_grid, other_comm = _spinor_layout(b)
    grid == other_grid || throw(DimensionMismatch("process grids differ"))
    prod(grid) == 1 || comm == other_comm || throw(ArgumentError("communicators differ"))
end

"""Copy a 4D Wilson spinor into a new Bridge++ standard host buffer."""
function to_bridge(x::WilsonFermion_4D)
    grid, comm = _spinor_layout(x)
    b = WilsonFermion_4D_Bridge(x.NC, x.NX, x.NY, x.NZ, x.NT; PEs=grid, comm)
    substitute_fermion!(b, x)
    return b
end

"""Copy into independent storage matching the supplied Wilson prototype."""
function from_bridge(b::WilsonFermion_4D_Bridge, prototype::WilsonFermion_4D)
    x = similar(prototype)
    substitute_fermion!(x, b)
    return x
end

function from_bridge(b::WilsonFermion_4D_Bridge)
    x = WilsonFermion_4D_MPILattice(b.NC, b.NX, b.NY, b.NZ, b.NT; b.PEs, b.comm)
    substitute_fermion!(x, b)
    return x
end

function convert_to_normalvector(b::WilsonFermion_4D_Bridge)
    get_nprocs(b) == 1 || return convert_to_normalvector(from_bridge(b))
    return GC.@preserve b vec(Array(_spinor_view(b)))
end

function substitute_fermion!(b::WilsonFermion_4D_Bridge, values::AbstractVector)
    dims = _spinor_size(b)
    length(values) == prod(dims) || throw(DimensionMismatch("expected a global Wilson vector"))
    ranges = ntuple(d -> (b.coords[d]*b.PN[d]+1):((b.coords[d]+1)*b.PN[d]), 4)
    core = view(reshape(Array(values), dims), :, ranges..., :)
    GC.@preserve b permutedims!(b.f, core, (1, 6, 2, 3, 4, 5))
    return b
end

function substitute_fermion!(a::WilsonFermion_4D_Bridge, b::WilsonFermion_4D_Bridge)
    _check_spinor(a, b)
    GC.@preserve a b copyto!(a.f, b.f)
    return a
end

function _legacy_spinor!(b, x, pack)
    _check_spinor(b, x)
    ranges = ntuple(d -> (x.NDW + 1):(x.NDW + b.PN[d]), 4)
    core = view(x.f, :, ranges..., :)
    GC.@preserve b begin
        if pack
            permutedims!(b.f, core, (1, 6, 2, 3, 4, 5))
        else
            permutedims!(core, b.f, _spin_last)
            set_wing_fermion!(x)
        end
    end
    return pack ? b : x
end

const _SerialWilson = Union{WilsonFermion_4D_nowing,WilsonFermion_4D_wing}
substitute_fermion!(b::WilsonFermion_4D_Bridge, x::_SerialWilson) = _legacy_spinor!(b, x, true)
substitute_fermion!(x::_SerialWilson, b::WilsonFermion_4D_Bridge) = _legacy_spinor!(b, x, false)

function _blocked_spinor!(b, x, pack)
    _check_spinor(b, x)
    buf = pack ? Array(x.f) : Array{eltype(x.f)}(undef, size(x.f))
    GC.@preserve b begin
        if ndims(buf) == 3
            pack ? copyto!(b.f, buf) : copyto!(buf, b.f)
        else
            for r in axes(buf, 4), k in axes(buf, 3)
                pos = fourdim_cordinate(k, r, x.blockinfo)
                for s in 1:4, c in 1:b.NC
                    if pack
                        b.f[c, s, pos...] = buf[c, s, k, r]
                    else
                        buf[c, s, k, r] = b.f[c, s, pos...]
                    end
                end
            end
        end
    end
    pack || copyto!(x.f, buf)
    return pack ? b : x
end
# Match the device-specific compatibility methods on both arguments.
for backend in (:none, :jacc, :cuda)
    @eval substitute_fermion!(b::WilsonFermion_4D_Bridge{NC},
        x::WilsonFermion_4D_accelerator{NC,T,N,$(QuoteNode(backend))}) where {NC,T,N} =
        _blocked_spinor!(b, x, true)
end
for backend in (:none, :jacc)
    @eval substitute_fermion!(x::WilsonFermion_4D_accelerator{NC,T,N,$(QuoteNode(backend))},
        b::WilsonFermion_4D_Bridge{NC}) where {NC,T,N} = _blocked_spinor!(b, x, false)
end

function _exchange_spinor! end

@inline function _spinor_site!(site, buf, field, indexer, nw, nc, pack)
    x, y, z, t = LatticeMatrices.delinearize(indexer, site, nw)
    @inbounds for s in 1:4, c in 1:nc
        k = c + nc * (s - 1 + 4 * (site - 1))
        if pack
            buf[k] = field[c, s, x, y, z, t]
        else
            field[c, s, x, y, z, t] = buf[k]
        end
    end
    return nothing
end

function _lattice_spinor!(b, x, pack)
    _check_spinor(b, x)
    f = x.f
    reorder = b.coords != f.coords
    host = reorder ? similar(b.f) : b.f
    GC.@preserve b begin
        reorder && !pack && _exchange_spinor!(host, b.f, f, b.coords, false)
        if f.A isa Array
            ranges = ntuple(d -> (f.nw + 1):(f.nw + f.PN[d]), 4)
            core = view(f.A, :, :, ranges...)
            pack ? copyto!(host, core) : copyto!(core, host)
        else
            device = similar(f.A, ComplexF64, length(host))
            pack || copyto!(device, vec(host))
            JACC.parallel_for(prod(f.PN), _spinor_site!, device, f.A, f.indexer, f.nw, b.NC, pack)
            JACC.synchronize()
            pack && copyto!(vec(host), device)
        end
        reorder && pack && _exchange_spinor!(b.f, host, f, b.coords, true)
    end
    if !pack
        _mark_halo_dirty!(f)
        set_wing_fermion!(x)
    end
    return pack ? b : x
end
substitute_fermion!(b::WilsonFermion_4D_Bridge, x::WilsonFermion_4D_MPILattice) =
    _lattice_spinor!(b, x, true)
substitute_fermion!(x::WilsonFermion_4D_MPILattice, b::WilsonFermion_4D_Bridge) =
    _lattice_spinor!(b, x, false)

@static if isdefined(Gaugefields, :BridgeNativeField)
    Gaugefields._bridge_location(x::WilsonFermion_4D_Bridge) = x
    Gaugefields._bridge_kind(::WilsonFermion_4D_Bridge) = :spinor

    function to_bridge(native::Gaugefields.BridgeNativeField{:spinor})
        ctx = native.context
        data = Array{ComplexF64}(undef, 3, 4, ctx.PN...)
        return Gaugefields.copy_bridge!(bridge_fermion(data; ctx.PEs, ctx.comm), native)
    end
end
