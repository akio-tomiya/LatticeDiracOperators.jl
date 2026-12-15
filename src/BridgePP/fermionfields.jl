import Gaugefields: BridgePP, to_bridge, to_bridge_native, copy_bridge!, bridge_handle

BridgePP.field_location(x::WilsonFermion_4D_Bridge) = x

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

function Base.close(x::BridgeNativeFermion{:Wilson})
    isopen(x) || return
    BridgeFermionAPI.destroy_fermion(x.context, x.handle)
    x.handle = C_NULL
    return nothing
end

function to_bridge_native(x::Dirac_operators.WilsonFermion_4D, ctx::BridgeContext)
    standard = x isa WilsonFermion_4D_Bridge ? x : to_bridge(x)
    data = BridgePP.checked_buffer(ctx, standard)
    handle = GC.@preserve standard BridgeFermionAPI.create_fermion(ctx, data)
    return BridgeNativeFermion{:Wilson,typeof(ctx)}(ctx, handle)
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

function to_bridge(native::BridgeNativeFermion{:Wilson})
    ctx = native.context
    data = Array{ComplexF64}(undef, 3, 4, ctx.PN...)
    return copy_bridge!(bridge_fermion(data; ctx.PEs, ctx.comm), native)
end
