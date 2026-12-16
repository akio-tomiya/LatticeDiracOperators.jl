"""
    LatticeDiracOperators.build_bridge_wrapper(bridge; backend=:cpu, build_root=nothing)

Build only the combined gauge and fermion wrapper. Supply the directory
returned by Gaugefields.build_bridge or a compatible existing Bridge++ build.
Pass the returned absolute path to libbridge_ldo.so to BridgeContext.
"""
function build_bridge_wrapper(bridge::AbstractString; kwargs...)
    wrapper = joinpath(pkgdir(@__MODULE__), "optional", "bridgepp-c")
    return Gaugefields.BridgePP.build_wrapper(wrapper, "libbridge_ldo.so", bridge; kwargs...)
end
