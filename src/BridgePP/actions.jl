# The action borrows the operator. Gauge updates during MD use the same solver.
struct BridgeFermiAction{D,F} <: FermiAction{4,D,F,BridgeNativeGaugefield}
    diracoperator::D
    Nf::Int
    force_backend::Symbol
    rational::Union{Nothing,_BridgeRHMC}
end

_raw_dirac(D::BridgeDiracOperator) = D
_raw_dirac(D::BridgeWallOperator) = D.D5DW
function FermiAction(D::Union{BridgeDiracOperator,BridgeWallOperator}, parameters; covneuralnet=nothing)
    d = _raw_dirac(D)
    bridge_handle(d.solver)
    d.solver.fermion === :Overlap && throw(ArgumentError("no Bridge++ overlap force is available"))
    _iswall(d.solver.fermion) && !(D isa BridgeWallOperator) &&
        throw(ArgumentError("pass the complete wall operator including the Pauli-Villars factor"))
    isnothing(covneuralnet) || throw(ArgumentError("pass a link smearing to PseudofermionMDAction(action, phi, smearing)"))
    stag = d.solver.fermion === :Staggered
    nf = get(parameters, "Nf", stag ? nothing : 2)
    backend = get(parameters, "force_backend", :BridgePP)
    code = backend === :BridgePP ? 0 : backend === :JACC ? 1 : 2
    flavors = nf isa Integer && nf in (1, 2, 4, 8) ? Int(nf) : 0
    _bridge_collective_choice(d.solver.context, 3*flavors + code, "flavor count or force backend")
    nf isa Integer || throw(ArgumentError("expected an integer flavor count Nf"))
    if stag
        nf in (1, 2, 4, 8) || throw(ArgumentError("set staggered Nf to 1, 2, 4 or 8"))
        all(iseven, d.solver.context.PN .* d.solver.context.PEs) ||
            throw(ArgumentError("staggered HMC requires even global extents"))
    else
        nf == 2 || throw(ArgumentError("Wilson, Wilson-Clover and wall actions require Nf=2"))
    end
    backend in (:BridgePP, :JACC) || throw(ArgumentError("expected force_backend=:BridgePP or :JACC"))
    if backend === :JACC && !(stag && nf in (1, 2))
        throw(ArgumentError("the JACC force requires one- or two-flavor staggered RHMC"))
    end
    rational = if stag && nf in (1, 2)
        _BridgeRHMC(Rhmc.RHMC(nf//16; n=15), Rhmc.RHMC(nf//8; n=10), 0.0004, 64.0, 42)
    end
    return BridgeFermiAction{typeof(D),typeof(d.source)}(D, nf, backend, rational)
end

function PseudofermionMDAction(action::BridgeFermiAction, phi, smearing)
    pf = PseudofermionMDAction{typeof(action),typeof(phi),typeof(smearing)}(action, phi, smearing)
    return BridgePseudofermionMDAction(pf, nothing, _raw_dirac(action.diracoperator).solver)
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

function calc_UdSfdU!(out::Vector{<:Gaugefields.AbstractGaugefields}, action::BridgeFermiAction,
                      U::Vector{<:Gaugefields.AbstractGaugefields}, phi::Union{_JuliaSpinor,BridgeNativeFermion})
    pf = PseudofermionMDAction(action, phi)
    w = md_action_workspace(pf, U)
    _bridge_link_derivative!(pf, U, w)
    for mu in eachindex(out, U)
        mul!(out[mu], U[mu], w.derivative[mu]')
    end
    set_wing_U!(out)
    return nothing
end
