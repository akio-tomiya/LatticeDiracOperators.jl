import Gaugefields: BridgePP, to_bridge, to_bridge_native, copy_bridge!, bridge_handle

const _StandardSpinor = Union{_WallField,WilsonFermion_4D_Bridge,StaggeredFermion_4D_Bridge}
BridgePP.field_location(x::_StandardSpinor) = x

"""Owned Bridge++ fermion storage. Wilson and Clover share the four-spinor layout."""
mutable struct BridgeNativeFermion{F,C}
    context::C
    handle::Ptr{Cvoid}
end

Base.isopen(x::BridgeNativeFermion) = x.handle != C_NULL
Base.deepcopy_internal(::BridgeNativeFermion, ::IdDict) =
    throw(ArgumentError("Bridge++ handles cannot be duplicated by deepcopy"))

function bridge_handle(x::BridgeNativeFermion)
    isopen(x) || throw(ArgumentError("closed Bridge++ fermion"))
    return x.handle
end

function Base.close(x::BridgeNativeFermion)
    isopen(x) || return
    BridgeFermionAPI.destroy_fermion(x.context, x.handle)
    x.handle = C_NULL
    return nothing
end

function to_bridge_native(x::Union{Dirac_operators.WilsonFermion_4D,StaggeredFermion_4D_MPILattice,StaggeredFermion_4D_Bridge}, ctx::BridgeContext)
    standard = x isa _StandardSpinor ? x : to_bridge(x)
    data = BridgePP.checked_buffer(ctx, standard)
    handle = GC.@preserve standard BridgeFermionAPI.create_fermion(ctx, data)
    family = standard.NG == 1 ? :Staggered : :Wilson
    return BridgeNativeFermion{family,typeof(ctx)}(ctx, handle)
end

function _transfer_spinor!(native, standard, operation)
    ctx = native.context
    data = BridgePP.checked_buffer(ctx, standard)
    GC.@preserve standard BridgePP.transfer_field!(ctx, operation, bridge_handle(native), data)
end

function copy_bridge!(dst::BridgeNativeFermion{:Wilson}, src::WilsonFermion_4D_Bridge)
    _transfer_spinor!(dst, src, :bridge_fermion_write)
    return dst
end
function copy_bridge!(dst::WilsonFermion_4D_Bridge, src::BridgeNativeFermion{:Wilson})
    _transfer_spinor!(src, dst, :bridge_fermion_read)
    return dst
end

function copy_bridge!(dst::BridgeNativeFermion{:Staggered}, src::StaggeredFermion_4D_Bridge)
    _transfer_spinor!(dst, src, :bridge_fermion_write)
    return dst
end
function copy_bridge!(dst::StaggeredFermion_4D_Bridge, src::BridgeNativeFermion{:Staggered})
    _transfer_spinor!(src, dst, :bridge_fermion_read)
    return dst
end

function to_bridge(native::BridgeNativeFermion{F}) where {F}
    F isa Int && return copy_bridge!(_standard_buffer(native),native)
    ctx = native.context
    data = Array{ComplexF64}(undef, 3, F === :Staggered ? 1 : 4, ctx.PN...)
    return copy_bridge!(bridge_fermion(data; ctx.PEs, ctx.comm), native)
end

# Standard buffers are local, spin-first, and may borrow storage from owner.
# Generate noise with the same global site counters as the JACC fields.
function gauss_distribution_fermion!(x::_StandardSpinor; kwargs...)
    T = x.NG == 1 ? StaggeredFermion_4D_MPILattice : WilsonFermion_4D_MPILattice
    tmp = T(x.NC, x.NX, x.NY, x.NZ, x.NT; x.PEs, x.comm)
    gauss_distribution_fermion!(tmp; kwargs...)
    return substitute_fermion!(x, tmp)
end

function gauss_distribution_fermion!(x::_StandardSpinor, randomfunc, σ=1)
    GC.@preserve x for i in eachindex(x.f)
        x.f[i] = σ * sqrt(-log(max(randomfunc(), floatmin(Float64)))) * cispi(2 * randomfunc())
    end
    return x
end

set_wing_fermion!(::WilsonFermion_4D_Bridge) = nothing

function LinearAlgebra.dot(x::_StandardSpinor, y::_StandardSpinor)
    Dirac_operators._check_spinor(x, y)
    value = GC.@preserve x y LinearAlgebra.dot(vec(x.f), vec(y.f))
    return Gaugefields.Communication.allreduce_sum(value, x.comm)
end

function LinearAlgebra.axpby!(a::Number, x::_StandardSpinor, b::Number, y::_StandardSpinor)
    Dirac_operators._check_spinor(x, y)
    GC.@preserve x y LinearAlgebra.axpby!(a, vec(x.f), b, vec(y.f))
    return y
end

function add_fermion!(y::_StandardSpinor, a::Number, x::_StandardSpinor, b::Number, z::_StandardSpinor)
    Dirac_operators._check_spinor(y, x)
    Dirac_operators._check_spinor(y, z)
    GC.@preserve x y z y.f .+= a .* x.f .+ b .* z.f
    return y
end

for T in (_StandardSpinor, BridgeNativeFermion)
    @eval begin
        LinearAlgebra.norm(x::$T) = sqrt(real(LinearAlgebra.dot(x, x)))
        LinearAlgebra.axpy!(a::Number, x::$T, y::$T) = LinearAlgebra.axpby!(a, x, 1, y)
        add_fermion!(y::$T, a::Number, x::$T) = LinearAlgebra.axpy!(a, x, y)
    end
end

const _BridgeSpinor = Union{BridgeNativeFermion,_StandardSpinor}

function setindex_global!(a::_BridgeSpinor, v, c, x, y, z, t, spin)
    length(size(a)) == 6 || throw(ArgumentError("supply the fifth coordinate of a wall spinor"))
    layout = a isa BridgeNativeFermion ? a.context : a
    pos = (x, y, z, t)
    checkbounds(Bool, CartesianIndices((first(size(a)), (layout.PN .* layout.PEs)..., last(size(a)))),
                c, pos..., spin) || throw(BoundsError(a, (c, pos..., spin)))
    loc = pos .- layout.coords .* layout.PN
    all(d -> 1 <= loc[d] <= layout.PN[d], 1:4) && (a[c, loc..., spin] = v)
    return v
end
setvalue_fermion!(a::_BridgeSpinor, v, c, x, y, z, t, s) =
    setindex_global!(a, v, c, x, y, z, t, s)

function convert_to_normalvector(b::_StandardSpinor)
    prod(b.PEs) == 1 || return convert_to_normalvector(from_bridge(b))
    return GC.@preserve b vec(Array(Dirac_operators._spinor_view(b)))
end

function substitute_fermion!(b::_StandardSpinor, values::AbstractVector)
    dims = Dirac_operators._spinor_size(b)
    length(values) == prod(dims) || throw(DimensionMismatch("expected a global spinor vector"))
    ranges = ntuple(d -> (b.coords[d]*b.PN[d]+1):((b.coords[d]+1)*b.PN[d]), 4)
    core = view(reshape(Array(values), dims), :, ranges..., :)
    GC.@preserve b permutedims!(b.f, core, (1, 6, 2, 3, 4, 5))
    return b
end

Base.eltype(::Type{<:BridgeNativeFermion}) = ComplexF64
Base.size(x::BridgeNativeFermion{F}) where {F} = F isa Int ? (3, x.context.PN...,4,F) : (3, x.context.PN..., F === :Staggered ? 1 : 4)
Base.length(x::BridgeNativeFermion) = prod(size(x))
Base.size(x::_BridgeSpinor, d::Integer) = d > length(size(x)) ? 1 : size(x)[d]
Base.firstindex(::_BridgeSpinor, d...) = 1
Base.lastindex(x::_BridgeSpinor) = length(x)
Base.lastindex(x::_BridgeSpinor, d::Integer) = size(x, d)
function LinearAlgebra.norm(x::_BridgeSpinor, p::Real)
    p == 2 && return LinearAlgebra.norm(x)
    return LinearAlgebra.norm(convert_to_normalvector(x), p)
end

function _standard_buffer(x::BridgeNativeFermion)
    bridge_handle(x)
    ctx = x.context
    length(size(x)) == 7 && return bridge_fermion(zeros(ComplexF64, 3,4,ctx.PN...,last(size(x))); ctx.PEs,ctx.comm)
    return bridge_fermion(zeros(ComplexF64, 3, last(size(x)), ctx.PN...); ctx.PEs, ctx.comm)
end

Base.similar(x::BridgeNativeFermion) = to_bridge_native(_standard_buffer(x), x.context)
set_wing_fermion!(::BridgeNativeFermion, args...) = nothing

# Scalar access uses Julia's spin-last linear order and is local to the rank.
function _native_index(x, I...)
    if length(size(x)) == 7
        c,i,j,k,t,s,l = Tuple(CartesianIndices(size(x))[I...])
        return LinearIndices((3,4,x.context.PN...,last(size(x))))[c,s,i,j,k,t,l]
    end
    c, i, j, k, t, s = Tuple(CartesianIndices(size(x))[I...])
    return LinearIndices((3, last(size(x)), x.context.PN...))[c, s, i, j, k, t]
end
Base.getindex(x::BridgeNativeFermion, I::Vararg{Integer}) =
    BridgeFermionAPI.element!(x.context, bridge_handle(x), _native_index(x, I...), 0, false)
Base.setindex!(x::BridgeNativeFermion, v, I::Vararg{Integer}) =
    BridgeFermionAPI.element!(x.context, bridge_handle(x), _native_index(x, I...), v, true)

function gauss_distribution_fermion!(x::BridgeNativeFermion, args...; kwargs...)
    b = _standard_buffer(x)
    gauss_distribution_fermion!(b, args...; kwargs...)
    return copy_bridge!(x, b)
end

function LinearAlgebra.dot(x::BridgeNativeFermion{F}, y::BridgeNativeFermion{F}) where {F}
    return BridgeFermionAPI.dot(x.context, bridge_handle(x), _solver_field(x, y))
end

function LinearAlgebra.axpby!(a::Number, x::BridgeNativeFermion{F}, b::Number,
                              y::BridgeNativeFermion{F}) where {F}
    BridgeFermionAPI.axpby!(y.context, a, _solver_field(y, x), b, bridge_handle(y))
    return y
end

clear_fermion!(y::BridgeNativeFermion) = LinearAlgebra.axpby!(0, y, 0, y)
substitute_fermion!(y::BridgeNativeFermion, x::BridgeNativeFermion) =
    LinearAlgebra.axpby!(1, x, 0, y)
const _JuliaSpinor{NC} = Union{_WallField{NC},_WallLattice{NC},Dirac_operators.WilsonFermion_4D{NC},
                               StaggeredFermion_4D_MPILattice{NC},StaggeredFermion_4D_Bridge{NC}}
substitute_fermion!(y::BridgeNativeFermion, x::_JuliaSpinor) =
    copy_bridge!(y, x isa _StandardSpinor ? x : to_bridge(x))
substitute_fermion!(y::_JuliaSpinor, x::BridgeNativeFermion) =
    y isa _StandardSpinor ? copy_bridge!(y, x) : substitute_fermion!(y, to_bridge(x))
substitute_fermion!(y::BridgeNativeFermion, values::AbstractVector) =
    copy_bridge!(y, substitute_fermion!(_standard_buffer(y), values))
convert_to_normalvector(x::BridgeNativeFermion) = convert_to_normalvector(to_bridge(x))

function add_fermion!(y::BridgeNativeFermion{F}, a::Number, x::BridgeNativeFermion{F},
                      b::Number, z::BridgeNativeFermion{F}) where {F}
    _solver_field(y, x)
    _solver_field(y, z)
    # Consume the original y first if it also occurs on the right.
    z === y && return LinearAlgebra.axpby!(a, x, 1+b, y)
    LinearAlgebra.axpy!(a, x, y)
    return LinearAlgebra.axpy!(b, z, y)
end

function _native_wall(ctx, L5)
    out = Ref{Ptr{Cvoid}}(C_NULL)
    rc = ccall(BridgePP.symbol(ctx, :bridge_wall_allocate), Cint,
               (Ref{Ptr{Cvoid}}, Cint), out, L5)
    BridgePP.check_status(rc, :bridge_wall_allocate)
    ctx.handles += 1
    return BridgeNativeFermion{Int(L5),typeof(ctx)}(ctx, out[])
end
function copy_bridge!(n::BridgeNativeFermion, x::_WallField)
    size(n) == size(x) || throw(DimensionMismatch("wrong wall shape"))
    _transfer_spinor!(n, x, :bridge_fermion_write)
    return n
end
function copy_bridge!(x::_WallField, n::BridgeNativeFermion)
    size(n) == size(x) || throw(DimensionMismatch("wrong wall shape"))
    _transfer_spinor!(n, x, :bridge_fermion_read)
    return x
end
function to_bridge_native(x::_WallField, ctx::BridgeContext)
    BridgePP.checked_buffer(ctx,x)
    n = _native_wall(ctx,x.L5)
    try
        return copy_bridge!(n,x)
    catch
        close(n)
        rethrow()
    end
end

function setindex_global!(a::_BridgeSpinor, v, c, x, y, z, t, spin, layer)
    layout = a isa BridgeNativeFermion ? a.context : a
    pos = (x,y,z,t)
    dims = (3, (layout.PN .* layout.PEs)..., 4, size(a,7))
    length(size(a)) == 7 && checkbounds(Bool, CartesianIndices(dims), c, pos..., spin, layer) ||
        throw(BoundsError(a, (c, pos..., spin, layer)))
    loc = pos .- layout.coords .* layout.PN
    all(d -> 1 <= loc[d] <= layout.PN[d], 1:4) && (a[c, loc..., spin, layer] = v)
    return v
end
setvalue_fermion!(a::_BridgeSpinor, v, c, x, y, z, t, s, l) =
    setindex_global!(a, v, c, x, y, z, t, s, l)
