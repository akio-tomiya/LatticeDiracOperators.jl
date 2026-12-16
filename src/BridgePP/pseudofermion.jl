"""
    BridgePseudofermionMDAction(pf::PseudofermionMDAction, gauge, solver)

Use Bridge++ for unsmeared 4D Wilson or Wilson-Clover (two flavors) or
one-link staggered fermions (four or eight flavors). Wilson requires r = 1
and unit normalization. Staggered requires even global extents. The Julia
action and solver must agree on parameters and boundary signs. Bridge++
applies D† to the noise, keeps only even sites for four staggered flavors
and evaluates the fermion force on the host. Each evaluation uploads the
current links.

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
        pf::PseudofermionMDAction, gauge::BridgeNativeGaugefield, solver::BridgeSolver,
    )
        bridge_handle(solver)
        _solver_field(solver, gauge)
        action = pf.action
        action isa Union{Dirac_operators.WilsonFermiAction{4},StaggeredFermiAction{4}} &&
            isnothing(pf.smearing) && !action.hascovnet ||
            throw(ArgumentError("expected an unsmeared 4D Wilson, Wilson-Clover or staggered action"))
        D = action.diracoperator
        if action isa StaggeredFermiAction
            D isa Dirac_operators.Staggered_Dirac_operator_MPILattice &&
                pf.pseudofermion isa StaggeredFermion_4D_MPILattice &&
                solver.fermion === :Staggered ||
                throw(ArgumentError("expected matching one-link staggered fields and solver"))
            action.Nf in (4, 8) ||
                throw(ArgumentError("Bridge++ staggered HMC supports Nf=4 or 8. Nf=1 and 2 require RHMC."))
            all(iseven, solver.context.PN .* solver.context.PEs) ||
                throw(ArgumentError("staggered HMC requires even global extents"))
            D.mass == solver.mass || throw(ArgumentError("staggered masses differ"))
            Tuple(pf.pseudofermion.f.phases) == solver.boundary ||
                throw(ArgumentError("staggered pseudofermion boundary signs differ from the solver"))
        else
            _check_bridge_wilson_action(action, D, solver)
        end
        Tuple(D.boundarycondition) == solver.boundary ||
            throw(ArgumentError("fermion boundary signs differ from the Bridge++ solver"))
        return new{typeof(pf),typeof(gauge),typeof(solver)}(pf, gauge, solver, 0, 0.0)
    end
end

function _check_bridge_wilson_action(action, D, solver)
    if action.hascloverterm
        solver.fermion in (:Clover, :WilsonClover) && Dirac_operators._is_lm_clover(D) &&
            D.D.cSW == solver.csw && D.factor == 1 ||
            throw(ArgumentError("Clover operator or coefficient differs from the solver"))
    else
        solver.fermion === :Wilson || throw(ArgumentError("expected a Wilson solver"))
        if D isa Dirac_operators.Wilson_Dirac_operator_improved{4}
            D.D isa LatticeMatrices.WilsonDiracOperator4D && D.factor == 1 ||
                throw(ArgumentError("expected the full Wilson operator with unit normalization"))
        elseif !(D isa Dirac_operators.Wilson_Dirac_operator{4})
            throw(ArgumentError("expected a standard 4D Wilson operator"))
        end
    end
    D.r == 1 || throw(ArgumentError("Bridge++ Wilson requires r=1"))
    D.κ == solver.kappa && all(==(solver.kappa), D.hopp) && all(==(solver.kappa), D.hopm) ||
        throw(ArgumentError("Wilson hopping parameters differ from the Bridge++ solver"))
    return nothing
end

function reset_trajectory_state!(a::BridgePseudofermionMDAction)
    reset_trajectory_state!(a.pf)
    a.solves = 0
    a.max_residual = 0
    return a
end

function refresh_pseudofermion!(a::BridgePseudofermionMDAction, U, noise; kwargs...)
    clear_fermion!(noise)
    operation = :bridge_apply_adjoint
    if a.pf.action isa StaggeredFermiAction
        # The Julia Nf=4 sampler also performs a solve. Use raw noise here
        # and let Bridge++ form the projected source directly.
        gauss_distribution_fermion!(noise; kwargs...)
        a.pf.action.Nf == 4 && (operation = :bridge_staggered_even_adjoint)
    else
        gauss_sampling_in_action!(noise, U, a.pf.action; kwargs...)
    end
    copy_bridge!(a.gauge, to_bridge(U))
    set_gauge!(a.solver, a.gauge)
    b = to_bridge(noise)
    phi = similar(b)
    dst, src = _solver_buffers(a.solver, phi, b)
    BridgeFermionAPI.apply_operator!(a.solver.context, bridge_handle(a.solver), dst, src, operation)
    substitute_fermion!(a.pf.pseudofermion, phi)
    a.solves = 0
    a.max_residual = 0
    return a
end

function md_action_workspace(a::BridgePseudofermionMDAction, U)
    phi = a.pf.pseudofermion
    b = to_bridge(phi)
    links = to_bridge(U)
    BridgePP.checked_buffer(a.solver.context, b)
    BridgePP.checked_buffer(a.solver.context, links)
    return (; links, b, y=similar(b), x=similar(b), derivative=map(similar, U))
end

function _bridge_invert!(out, a, rhs; adjoint=false)
    result = adjoint ? _bridge_adjoint_solve!(out, a.solver, rhs) : solve!(out, a.solver, rhs)
    result.converged || error("Bridge++ $(a.solver.fermion) inversion failed: $result")
    a.solves += 1
    a.max_residual = max(a.max_residual, result.residual)
    return out
end

function _bridge_md_solution!(a, U, w)
    copy_configuration!(w.links, U)
    copy_bridge!(a.gauge, w.links)
    set_gauge!(a.solver, a.gauge)
    substitute_fermion!(w.b, a.pf.pseudofermion)
    a.solver.method === :CG && return _bridge_invert!(w.x, a, w.b)
    return _bridge_invert!(w.y, a, w.b; adjoint=true)
end

function md_potential(a::BridgePseudofermionMDAction, U, w)
    y = _bridge_md_solution!(a, U, w)
    value = if a.solver.method === :CG
        sum(i -> real(conj(w.b.f[i]) * w.x.f[i]), eachindex(w.b.f))
    else
        sum(abs2, bridge_buffer(y))
    end
    return Gaugefields.Communication.allreduce_sum(value, a.solver.context.comm)
end

function md_force!(force, a::BridgePseudofermionMDAction, U, w)
    length(force) == length(U) == length(w.derivative) == 4 ||
        throw(DimensionMismatch("expected four directions for Bridge++ MD"))
    _bridge_md_solution!(a, U, w)
    a.solver.method === :CG || _bridge_invert!(w.x, a, w.y)
    # The next evaluation repacks U, so reuse the standard gauge buffer.
    BridgeFermionAPI.fermion_force!(a.solver.context, bridge_handle(a.solver),
                                    bridge_buffer(w.links), bridge_buffer(w.x))
    copy_configuration!(w.derivative, w.links)
    # Force::mult_generator includes -2 times the anti-Hermitian projection.
    # Gaugefields MD uses -1 times the projection of the same derivative.
    for mu in eachindex(U)
        clear_U!(force[mu])
        Traceless_antihermitian_add!(force[mu], 0.5, w.derivative[mu])
    end
    return nothing
end
