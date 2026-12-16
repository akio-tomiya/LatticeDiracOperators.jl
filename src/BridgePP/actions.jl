# The action borrows the operator. Gauge updates during MD use the same solver.
struct BridgeFermiAction{D,F} <: FermiAction{4,D,F,BridgeNativeGaugefield}
    diracoperator::D
    Nf::Int
    rational::Union{Nothing,_BridgeRHMC}
end

function FermiAction(D::BridgeDiracOperator, parameters; covneuralnet=nothing)
    bridge_handle(D.solver)
    isnothing(covneuralnet) || throw(ArgumentError("Bridge++ actions require unsmeared links"))
    stag = D.solver.fermion === :Staggered
    nf = get(parameters, "Nf", stag ? nothing : 2)
    nf isa Integer || throw(ArgumentError("expected an integer flavor count Nf"))
    if stag
        nf in (1, 2, 4, 8) || throw(ArgumentError("set staggered Nf to 1, 2, 4 or 8"))
        all(iseven, D.solver.context.PN .* D.solver.context.PEs) ||
            throw(ArgumentError("staggered HMC requires even global extents"))
    else
        nf == 2 || throw(ArgumentError("Wilson and Wilson-Clover require Nf=2"))
    end
    rational = if stag && nf in (1, 2)
        _BridgeRHMC(Rhmc.RHMC(nf//16; n=15), Rhmc.RHMC(nf//8; n=10), 0.0004, 64.0, 42)
    end
    return BridgeFermiAction{typeof(D),typeof(D.source)}(D, nf, rational)
end

function PseudofermionMDAction(action::BridgeFermiAction, phi, smearing)
    isnothing(smearing) || throw(ArgumentError("Bridge++ actions require unsmeared links"))
    pf = PseudofermionMDAction{typeof(action),typeof(phi),Nothing}(action, phi, nothing)
    return BridgePseudofermionMDAction(pf, nothing, action.diracoperator.solver)
end

function gauss_sampling_in_action!(noise::Union{_JuliaSpinor,BridgeNativeFermion}, U, action::BridgeFermiAction; kwargs...)
    _check_bridge_spinor(action.diracoperator, noise)
    return gauss_distribution_fermion!(noise; kwargs...)
end

function sample_pseudofermions!(phi::Union{_JuliaSpinor,BridgeNativeFermion}, U, action::BridgeFermiAction, noise)
    _sample_bridge!(PseudofermionMDAction(action, phi), U, noise)
    return phi
end

function evaluate_FermiAction(action::BridgeFermiAction, U, phi::Union{_JuliaSpinor,BridgeNativeFermion})
    pf = PseudofermionMDAction(action, phi)
    return md_potential(pf, U, md_action_workspace(pf, U))
end

function calc_UdSfdU!(out::Vector{<:Gaugefields.AbstractGaugefields}, ::BridgeFermiAction,
                      U::Vector{<:Gaugefields.AbstractGaugefields}, phi::Union{_JuliaSpinor,BridgeNativeFermion})
    throw(ArgumentError("Bridge++ returns a projected force. Use md_force! with PseudofermionMDAction"))
end
