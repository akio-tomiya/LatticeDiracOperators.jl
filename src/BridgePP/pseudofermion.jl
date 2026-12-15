"""
    BridgePseudofermionMDAction(pf::PseudofermionMDAction, gauge, solver)

Use Bridge++ for the inversions of a two-flavor, unsmeared 4D Wilson action.
The Julia operator must have r = 1, unit normalization, and the same hopping
parameter and boundary signs as the solver. Julia performs the refresh and
the force contraction. Each evaluation uploads the current links.

The provider borrows the native gauge and solver. Keep both open throughout
the trajectory. `solves` and `max_residual` count successful solves and track
their largest relative residual since refresh or reset.
"""
mutable struct BridgePseudofermionMDAction{P,G,S}
    const pf::P
    const gauge::G
    const solver::S
    solves::Int
    max_residual::Float64

    function BridgePseudofermionMDAction(
        pf::PseudofermionMDAction, gauge::BridgeNativeField{:gauge}, solver::BridgeSolver,
    )
        bridge_handle(solver)
        _solver_field(solver, gauge)
        action = pf.action
        action isa Dirac_operators.WilsonFermiAction{4} &&
            isnothing(pf.smearing) && !action.hascovnet && !action.hascloverterm ||
            throw(ArgumentError("expected an unsmeared 4D Wilson action without clover"))
        D = action.diracoperator
        if D isa Dirac_operators.Wilson_Dirac_operator_improved{4}
            D.D isa LatticeMatrices.WilsonDiracOperator4D && D.factor == 1 ||
                throw(ArgumentError("expected the full Wilson operator with unit normalization"))
        elseif !(D isa Dirac_operators.Wilson_Dirac_operator{4})
            throw(ArgumentError("expected a standard 4D Wilson operator"))
        end
        D.r == 1 || throw(ArgumentError("Bridge++ Wilson requires r=1"))
        D.κ == solver.kappa && all(==(solver.kappa), D.hopp) && all(==(solver.kappa), D.hopm) ||
            throw(ArgumentError("Wilson hopping parameters differ from the Bridge++ solver"))
        Tuple(D.boundarycondition) == solver.boundary ||
            throw(ArgumentError("Wilson boundary conditions differ from the Bridge++ solver"))
        return new{typeof(pf),typeof(gauge),typeof(solver)}(pf, gauge, solver, 0, 0.0)
    end
end

function reset_trajectory_state!(a::BridgePseudofermionMDAction)
    reset_trajectory_state!(a.pf)
    a.solves = 0
    a.max_residual = 0
    return a
end

function refresh_pseudofermion!(a::BridgePseudofermionMDAction, U, noise; kwargs...)
    refresh_pseudofermion!(a.pf, U, noise; kwargs...)
    a.solves = 0
    a.max_residual = 0
    return a
end

function md_action_workspace(a::BridgePseudofermionMDAction, U)
    phi = a.pf.pseudofermion
    b = to_bridge(phi)
    links = to_bridge(U)
    BridgePP.checked_buffer(a.solver.context, b, :spinor)
    BridgePP.checked_buffer(a.solver.context, links, :gauge)
    return (; links, b, y=similar(b), x=similar(b), X=similar(phi), Y=similar(phi),
            derivative=map(similar, U))
end

function _bridge_gamma5!(b)
    @views bridge_buffer(b)[:, 1:2, :, :, :, :] .*= -1
    return b
end

function _bridge_invert!(out, a, rhs)
    clear_fermion!(out)
    result = solve!(out, a.solver, rhs)
    result.converged || error("Bridge++ Wilson inversion failed: $result")
    a.solves += 1
    a.max_residual = max(a.max_residual, result.residual)
    return out
end

function _bridge_adjoint_solution!(a, U, w)
    copy_configuration!(w.links, U)
    copy_bridge!(a.gauge, w.links)
    set_gauge!(a.solver, a.gauge)
    # (D†)⁻¹ ϕ = γ₅ D⁻¹ γ₅ ϕ. Only the workspace copy of ϕ is modified.
    substitute_fermion!(w.b, a.pf.pseudofermion)
    _bridge_invert!(w.y, a, _bridge_gamma5!(w.b))
    return _bridge_gamma5!(w.y)
end

function md_potential(a::BridgePseudofermionMDAction, U, w)
    y = _bridge_adjoint_solution!(a, U, w)
    return Gaugefields.Communication.allreduce_sum(sum(abs2, bridge_buffer(y)), a.solver.context.comm)
end

function md_force!(force, a::BridgePseudofermionMDAction, U, w)
    length(force) == length(U) == length(w.derivative) == 4 ||
        throw(DimensionMismatch("expected four directions for Wilson MD"))
    _bridge_adjoint_solution!(a, U, w)
    _bridge_invert!(w.x, a, w.y)
    substitute_fermion!(w.X, w.x)
    clear_U!(w.derivative)
    Dirac_operators.calc_UdSfdU_fromX!(w.derivative, w.Y, a.pf.action, U, w.X)
    set_wing_U!(w.derivative)
    for mu in eachindex(U)
        clear_U!(force[mu])
        Traceless_antihermitian_add!(force[mu], -1, w.derivative[mu])
    end
    return nothing
end
