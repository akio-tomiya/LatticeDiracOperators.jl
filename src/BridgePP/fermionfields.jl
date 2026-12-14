import Gaugefields: BridgePP, to_bridge

BridgePP.field_location(x::WilsonFermion_4D_Bridge) = x
BridgePP.field_kind(::WilsonFermion_4D_Bridge) = :spinor
BridgePP.standard_field(x::WilsonFermion_4D_Bridge) = x

function to_bridge(native::BridgeNativeField{:spinor})
    ctx = native.context
    data = Array{ComplexF64}(undef, 3, 4, ctx.PN...)
    return copy_bridge!(bridge_fermion(data; ctx.PEs, ctx.comm), native)
end
