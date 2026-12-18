_bridge_physics(s) = (something(s.mass, s.kappa), s.csw, s.boundary, s.chiral)

"""
    BridgePseudofermionMDAction(pf::PseudofermionMDAction, gauge, solver; force_backend=:BridgePP)

Use Bridge++ for 4D Wilson or Wilson-Clover (two flavors) or
one-link staggered fermions (one, two, four or eight flavors). Wilson requires r = 1
and unit normalization. Staggered requires even global extents. The Julia
action and solver must agree on parameters and boundary signs. Bridge++
uses multishift CG for one or two staggered flavors and D† on the noise
otherwise, keeping only even sites for four staggered flavors. The default
force is evaluated on the host. For staggered RHMC the common constructor
`FermiAction(D, Dict{String,Any}("Nf"=>2, "force_backend"=>:JACC))` selects
the JACC force. Each evaluation uploads the current links.

For an unsmeared double-precision SU(3) Wilson action on LatticeMatrices
fields, pass `force_backend=:JACC` to this constructor to keep the CG solve
in Bridge++ and form the force from its solution using the Julia Wilson
kernel. The default `:BridgePP` keeps the upstream force implementation.

Use `PseudofermionMDAction(action, phi, smearing)` to smear every link seen
by the fermion operator, including the clover term. The MD driver updates
the thin links. APE and HYP require `projection=:polar`.

The provider borrows the native gauge and solver. Keep both open throughout
the trajectory. `solves` and `max_residual` count successful solves and track
their largest relative residual since refresh or reset.
"""
mutable struct BridgePseudofermionMDAction{P,G,S}
    const pf::P
    const gauge::G
    const solver::S
    const jacc_wilson_force::Bool
    rational::Union{Nothing,_BridgeRHMC}
    sampled_parameters::Union{Nothing,Tuple{Float64,Float64,NTuple{4,Cint},Union{Nothing,BridgeFermionAPI.ChiralOptions}}}
    solves::Int
    max_residual::Float64

    function BridgePseudofermionMDAction(
        pf::PseudofermionMDAction, gauge::Union{Nothing,BridgeNativeGaugefield}, solver::BridgeSolver;
        force_backend=:BridgePP,
    )
        bridge_handle(solver)
        action = pf.action
        _check_bridge_smearing(solver.context, pf.smearing)
        use_jacc = force_backend === :JACC
        _bridge_collective_choice(solver.context, use_jacc ? 1 : force_backend === :BridgePP ? 0 : 2,
                                  "Wilson force backend")
        force_backend in (:BridgePP, :JACC) || throw(ArgumentError("expected force_backend=:BridgePP or :JACC"))
        if use_jacc
            !isnothing(gauge) && isnothing(pf.smearing) && solver.fermion === :Wilson &&
                solver.method === :CG && action isa Dirac_operators.WilsonFermiAction{4} &&
                pf.pseudofermion isa WilsonFermion_4D_MPILattice{3} ||
                throw(ArgumentError("the JACC Wilson force requires an unsmeared SU(3) Wilson action with CG"))
        end
        if isnothing(gauge)
            action isa BridgeFermiAction && _raw_dirac(action.diracoperator).solver === solver || throw(ArgumentError("expected a matching Bridge++ action"))
            _check_bridge_spinor(action.diracoperator, pf.pseudofermion)
            return new{typeof(pf),Nothing,typeof(solver)}(
                pf, nothing, solver, false, action.rational, _bridge_physics(solver), 0, 0.0)
        end
        _solver_field(solver, gauge)
        action isa Union{Dirac_operators.WilsonFermiAction{4},StaggeredFermiAction{4}} &&
            !action.hascovnet ||
            throw(ArgumentError("expected a 4D Wilson, Wilson-Clover or staggered action without a nested network"))
        D = action.diracoperator
        if action isa StaggeredFermiAction
            D isa Dirac_operators.Staggered_Dirac_operator_MPILattice &&
                pf.pseudofermion isa StaggeredFermion_4D_MPILattice &&
                solver.fermion === :Staggered ||
                throw(ArgumentError("expected matching one-link staggered fields and solver"))
            action.Nf in (1, 2, 4, 8) ||
                throw(ArgumentError("expected one, two, four or eight staggered flavors"))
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
        rational = if action isa StaggeredFermiAction && action.Nf in (1, 2)
            _BridgeRHMC(action.rhmc_info_for_action, action.rhmc_info_for_MD, 0.0004, 64.0, 42)
        end
        return new{typeof(pf),typeof(gauge),typeof(solver)}(
            pf, gauge, solver, use_jacc, rational, _bridge_physics(solver), 0, 0.0)
    end
end

# Preserve the public fields of PseudofermionMDAction for driver code.
function Base.getproperty(a::BridgePseudofermionMDAction, name::Symbol)
    if name === :action || name === :pseudofermion || name === :smearing || name === :initial
        return getproperty(getfield(a, :pf), name)
    end
    return getfield(a, name)
end

function _initial_parameters(a::BridgePseudofermionMDAction)
    s = a.solver
    s.method === :CG && s.fermion in (:Wilson, :Clover, :WilsonClover) || return nothing
    return (:bridge, _bridge_physics(s), s.generation)
end
Base.propertynames(a::BridgePseudofermionMDAction, private::Bool=false) =
    (fieldnames(typeof(a))..., :action, :pseudofermion, :smearing)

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

"""
    set_rational_parameters!(a; action_order, md_order, lambda_low, lambda_high, precision)

Change the RHMC approximation between trajectories. Omitted values are
preserved. Bounds refer to the spectrum of D†D. Refresh the pseudofermion
before evaluating the next action or force.
"""
function set_rational_parameters!(a::BridgePseudofermionMDAction;
        action_order=nothing, md_order=nothing, lambda_low=nothing, lambda_high=nothing,
        precision=nothing)
    r = a.rational
    isnothing(r) && throw(ArgumentError("expected a one- or two-flavor staggered RHMC action"))
    nf = a.pf.action.Nf
    lo, hi = Float64(something(lambda_low, r.low)), Float64(something(lambda_high, r.high))
    digits = something(precision, r.precision)
    action = Rhmc.RHMC(nf//16; n=something(action_order, Rhmc.get_order(r.action)),
                        lambda_low=lo, lambda_high=hi, precision=digits)
    md = Rhmc.RHMC(nf//8; n=something(md_order, Rhmc.get_order(r.md)),
                    lambda_low=lo, lambda_high=hi, precision=digits)
    a.rational = _BridgeRHMC(action, md, lo, hi, digits)
    a.sampled_parameters = nothing
    return a
end

function _check_bridge_parameters(a)
    action, s = a.pf.action, a.solver
    D = action.diracoperator
    action isa BridgeFermiAction && return _check_bridge_spinor(D, a.pf.pseudofermion)
    if action isa StaggeredFermiAction
        Tuple(a.pf.pseudofermion.f.phases) == s.boundary ||
            throw(ArgumentError("staggered pseudofermion boundary signs differ from the solver"))
        D.mass == s.mass || throw(ArgumentError("staggered masses differ"))
    else
        _check_bridge_wilson_action(action, D, s)
    end
    Tuple(D.boundarycondition) == s.boundary ||
        throw(ArgumentError("fermion boundary signs differ from the Bridge++ solver"))
end

function _bridge_md_rational!(out, a, b, coeffs; force=false, unprojected=false)
    result = _bridge_rational!(out, a.solver, b, coeffs; force, unprojected)
    a.solves += 1
    a.max_residual = max(a.max_residual, result.residual)
    return out
end

function reset_trajectory_state!(a::BridgePseudofermionMDAction)
    a.initial[] = nothing
    isnothing(a.gauge) || reset_trajectory_state!(a.pf)
    a.solves = 0
    a.max_residual = 0
    return a
end

function refresh_pseudofermion!(a::BridgePseudofermionMDAction, U, noise;
        workspace=nothing, reuse_noise::Bool=true, kwargs...)
    a.initial[] = nothing
    _check_bridge_parameters(a)
    a.sampled_parameters = nothing
    V = if isnothing(workspace)
        isnothing(a.smearing) ? U : Gaugefields.smear(U, a.smearing)
    else
        _bridge_md_links!(a, U, workspace)
    end
    clear_fermion!(noise)
    if a.solver.fermion === :Staggered
        # Bridge++ performs the even-site projection for four flavors.
        gauss_distribution_fermion!(noise; kwargs...)
    else
        gauss_sampling_in_action!(noise, V, a.pf.action; kwargs...)
    end
    _sample_bridge!(a, V, noise)
    reuse_noise && _remember_initial!(a, U, noise)
    return a
end

function _upload_bridge_links!(a, links)
    if isnothing(a.gauge)
        ctx = a.solver.context
        data = BridgePP.checked_buffer(ctx, links)
        GC.@preserve links BridgeFermionAPI.set_standard_gauge!(ctx, bridge_handle(a.solver), data)
    else
        copy_bridge!(a.gauge, links)
        set_gauge!(a.solver, a.gauge)
    end
end

function _sample_bridge!(a, U, noise)
    if a.pf.action isa BridgeFermiAction
        _check_bridge_spinor(a.pf.action.diracoperator, noise)
    end
    operation = a.solver.fermion === :Staggered && a.pf.action.Nf == 4 ?
                :bridge_staggered_even_adjoint : :bridge_apply_adjoint
    D = a.action.diracoperator
    if D isa BridgeWallOperator
        set_gauge!(D,U)
        mul!(a.pseudofermion,D',noise)
        a.solves = 0
        a.max_residual = 0
        a.sampled_parameters = _bridge_physics(a.solver)
        return a
    end
    _upload_bridge_links!(a, to_bridge(U))
    native = a.action isa BridgeFermiAction && D.device_transfer &&
             operation !== :bridge_staggered_even_adjoint
    if native
        b, phi = _native_buffers(D)
        _stage_native!(D, b, noise, true)
        operation = :bridge_apply_adjoint_native
    else
        b = to_bridge(noise)
        phi = similar(b)
    end
    a.solves = 0
    a.max_residual = 0
    if isnothing(a.rational)
        dst, src = _solver_buffers(a.solver, phi, b)
        BridgeFermionAPI.apply_operator!(a.solver.context, bridge_handle(a.solver), dst, src, operation)
    else
        _bridge_md_rational!(phi, a, b, a.rational.action.coeffs)
    end
    _bridge_finish!(D, a.pseudofermion, phi)
    a.sampled_parameters = _bridge_physics(a.solver)
    return a
end

_jacc_force(a) = a.action isa BridgeFermiAction && a.action.force_backend === :JACC

function _jacc_force_workspace(a, U)
    links = getproperty.(U, :U)
    all(link -> link isa LatticeMatrices.LatticeMatrix{4} && link.nw >= 1, links) ||
        throw(ArgumentError("the JACC force needs LatticeMatrices links with halo width >= 1"))
    ctx = a.solver.context
    x = StaggeredFermion_4D_MPILattice(3, (ctx.PN .* ctx.PEs)...;
        ctx.PEs, ctx.comm, NDW=links[1].nw, elementtype=eltype(links[1].A),
        boundarycondition=a.solver.boundary)
    return (; x, y=similar(x))
end

# A projected Wilson force is consumed site by site. When the two rank
# orderings agree, no neighbour ever reads its halo. Keep the normal GF
# conversion for a permutation of ranks, including ranks that map to themselves.
function _bridge_projection_buffer(a, U, links)
    a.solver.fermion === :Wilson && !a.jacc_wilson_force && isnothing(a.smearing) &&
        first(U) isa Gaugefields.AbstractGaugefields_module.Gaugefields_4D_MPILattice{3} &&
        isdefined(LatticeMatrices, :kernel_4d_Traceless_antihermitian_add!) || return nothing
    lattice = first(U).U
    eltype(lattice.A) === ComplexF64 || return nothing
    mismatch = Int(first(links).coords != lattice.coords)
    iszero(Gaugefields.Communication.allreduce_sum(mismatch, a.solver.context.comm)) || return nothing
    return similar(LatticeMatrices.layout_storage(lattice), ComplexF64, size(bridge_buffer(links)))
end

function _project_bridge_force!(force, buffer, links)
    copyto!(buffer, bridge_buffer(links))
    for mu in eachindex(force)
        clear_U!(force[mu])
        c = force[mu].a
        # Field_G stores column before row and has no ghosts.
        src = PermutedDimsArray(selectdim(buffer, 7, mu), (2, 1, 3, 4, 5, 6))
        LatticeMatrices.parallel_for_mutating!(c, prod(c.PN),
            LatticeMatrices.kernel_4d_Traceless_antihermitian_add!,
            c.A, src, 0.5, c.indexer, Val(8), Val(3), Val(c.nw), Val(0))
    end
    return nothing
end

function md_action_workspace(a::BridgePseudofermionMDAction, U)
    b = if a.action isa BridgeFermiAction
        D = a.action.diracoperator
        _check_bridge_spinor(D, a.pseudofermion)
        similar(_raw_dirac(D).source)
    else
        to_bridge(a.pseudofermion)
    end
    links = to_bridge(U)
    BridgePP.checked_buffer(a.solver.context, b)
    BridgePP.checked_buffer(a.solver.context, links)
    jacc = _jacc_force(a) ? _jacc_force_workspace(a, U) : nothing
    smear = _bridge_smearing_workspace(a.smearing, U)
    temp = isnothing(jacc) && isnothing(smear) && !_iswall(a.solver.fermion) ? nothing : similar(U[1])
    projection = _bridge_projection_buffer(a, U, links)
    return (; links, b, y=similar(b), x=similar(b), derivative=map(similar, U), jacc, smear, temp, projection)
end

function _bridge_invert!(out, a, rhs; adjoint=false)
    result = adjoint ? _bridge_adjoint_solve!(out, a.solver, rhs) : solve!(out, a.solver, rhs)
    result.converged || error("Bridge++ $(a.solver.fermion) inversion failed: $result")
    a.solves += 1
    a.max_residual = max(a.max_residual, result.residual)
    return out
end

function _check_sampled_parameters(a)
    _check_bridge_parameters(a)
    a.sampled_parameters == _bridge_physics(a.solver) ||
        throw(ArgumentError("refresh the pseudofermion after changing physical or rational parameters"))
end

function _bridge_md_solution!(a, U, w; force=false, unprojected=false)
    _check_sampled_parameters(a)
    copy_configuration!(w.links, U)
    D = a.action.diracoperator
    if D isa BridgeWallOperator
        set_gauge!(D,w.links)
        substitute_fermion!(w.b,a.pseudofermion)
        r = solve_DinvX!(w.y,D',w.b)
        a.solves += 1
        a.max_residual = max(a.max_residual,r.residual)
        if force
            r = _wall_inverse!(w.x,D.D5DW,w.y,false)
            a.solves += 1
            a.max_residual = max(a.max_residual,r.residual)
        end
        return w.y
    end
    _upload_bridge_links!(a, w.links)
    if force && _jacc_force(a)
        src = first(_native_buffers(D))
        _stage_native!(D, src, a.pseudofermion, true)
        return _bridge_md_rational!(nothing, a, src, a.rational.md.coeffs_inverse; force=true)
    elseif !force && a.action isa BridgeFermiAction && D.device_transfer
        src, dst = _native_buffers(D)
        _stage_native!(D, src, a.pseudofermion, true)
        if !isnothing(a.rational)
            return _bridge_md_rational!(dst, a, src, a.rational.action.coeffs_inverse)
        end
        return _bridge_invert!(dst, a, src; adjoint=a.solver.method !== :CG)
    end
    substitute_fermion!(w.b, a.pseudofermion)
    if !isnothing(a.rational)
        r = force ? a.rational.md : a.rational.action
        return _bridge_md_rational!(force ? w.links : w.y, a, w.b, r.coeffs_inverse; force, unprojected)
    end
    a.solver.method === :CG && return _bridge_invert!(w.x, a, w.b)
    return _bridge_invert!(w.y, a, w.b; adjoint=true)
end

function md_potential(a::BridgePseudofermionMDAction, U, w)
    V = _bridge_md_links!(a, U, w)
    if !isnothing(a.initial[])
        bridge_handle(a.solver)
        isnothing(a.gauge) || bridge_handle(a.gauge)
        _check_sampled_parameters(a)
        initial = _take_initial!(a, U)
        isnothing(initial) || return initial
    end
    y = _bridge_md_solution!(a, V, w)
    if y isa BridgeNativeFermion
        # Bridge++ dotc includes the MPI reduction.
        lhs = isnothing(a.rational) && a.solver.method === :CG ?
              first(_native_buffers(a.action.diracoperator)) : y
        return real(LinearAlgebra.dot(lhs, y))
    end
    value = if !_iswall(a.solver.fermion) && isnothing(a.rational) && a.solver.method === :CG
        sum(i -> real(conj(w.b.f[i]) * w.x.f[i]), eachindex(w.b.f))
    else
        sum(abs2, bridge_buffer(y))
    end
    return Gaugefields.Communication.allreduce_sum(value, a.solver.context.comm)
end

# The native multishift solver retains its solutions until the next gauge
# update or rational solve. Form D*x with the same Bridge++ operator. The
# pullback is linear in each residue, so project the sum only once.
function _jacc_staggered_derivative!(a, U, w)
    D = a.action.diracoperator
    s = D.solver
    src, dst = _native_buffers(D)
    x, y = w.jacc.x, w.jacc.y
    _check_bridge_spinor(D, x)
    n, weights, _ = BridgeFermionAPI.sorted_coefficients(a.rational.md.coeffs_inverse)
    gradients = getproperty.(w.derivative, :U)
    links = getproperty.(U, :U)
    clear_U!(w.derivative)
    for j in 1:n
        BridgeFermionAPI.shift_copy!(s.context, bridge_handle(s), bridge_handle(src), j)
        mul!(dst, D, src)
        _stage_native!(D, src, x, false)
        _stage_native!(D, dst, y, false)
        LatticeMatrices.staggered_link_pullback!(gradients, links, y.f, x.f;
                                                 coefficient=weights[j])
    end
    return w.derivative
end

function _bridge_host_force!(a, w; unprojected=false)
    if _iswall(a.solver.fermion)
        pv = a.action.diracoperator.D5DW_PV.solver
        links = bridge_buffer(w.links)
        rc = ccall(BridgePP.symbol(a.solver.context,:bridge_wall_force_udiv),Cint,
                   (Ptr{Cvoid},Ptr{Cvoid},Ptr{ComplexF64},Csize_t,Ptr{ComplexF64},Ptr{ComplexF64}),
                   bridge_handle(a.solver),bridge_handle(pv),links,sizeof(links),w.x.f,w.b.f)
        BridgePP.check_status(rc,:bridge_wall_force_udiv)
    elseif isnothing(a.rational)
        a.solver.method === :CG || _bridge_invert!(w.x, a, w.y)
        BridgeFermionAPI.fermion_force!(a.solver.context, bridge_handle(a.solver),
                                        bridge_buffer(w.links), bridge_buffer(w.x); unprojected)
    end
    !unprojected && !isnothing(w.projection) && return w.links
    unprojected && _adjoint_bridge_links!(bridge_buffer(w.links))
    copy_configuration!(w.derivative, w.links)
    return w.derivative
end

function _bridge_link_derivative!(a, V, w)
    _bridge_md_solution!(a, V, w; force=true, unprojected=true)
    _jacc_force(a) && return _jacc_staggered_derivative!(a, V, w)
    return _bridge_host_force!(a, w; unprojected=true)
end

function _bridge_wilson_force!(force, a, U, w)
    action = a.action
    W = action.diracoperator(U)
    Dirac_operators._with_wilson_temporary_fields(action._temporary_fermionfields, 2) do fields
        x, y = fields
        a.solver.method === :CG && Dirac_operators._can_fuse_wilson_force(w.derivative, W, x, y) ||
            throw(ArgumentError("the JACC Wilson force requires double-precision links and spinors with halo width one and CG"))
        _bridge_md_solution!(a, U, w; force=true)
        substitute_fermion!(x, w.x)
        Dirac_operators._wilson_force_links!(w.derivative, W, x, y)
    end
    return _project_md_derivative!(force, w.derivative)
end

function md_force!(force, a::BridgePseudofermionMDAction, U, w)
    a.initial[] = nothing
    length(force) == length(U) == length(w.derivative) == 4 ||
        throw(DimensionMismatch("expected four directions for Bridge++ MD"))
    V = _bridge_md_links!(a, U, w)
    a.jacc_wilson_force && return _bridge_wilson_force!(force, a, V, w)
    if !isnothing(w.smear) || _jacc_force(a) || _iswall(a.solver.fermion)
        gradient = _bridge_link_derivative!(a, V, w)
        thin = _bridge_pullback!(w.smear, gradient, U)
        for mu in eachindex(U)
            mul!(w.temp, U[mu], thin[mu]')
            clear_U!(force[mu])
            Traceless_antihermitian_add!(force[mu], -1, w.temp)
        end
        return nothing
    end
    # Keep the upstream projected force for unsmeared host evaluations.
    _bridge_md_solution!(a, U, w; force=true)
    _bridge_host_force!(a, w)
    # Force::mult_generator includes -2 times the anti-Hermitian projection.
    # Gaugefields MD uses -1 times the projection of the same derivative.
    isnothing(w.projection) || return _project_bridge_force!(force, w.projection, w.links)
    for mu in eachindex(U)
        clear_U!(force[mu])
        Traceless_antihermitian_add!(force[mu], 0.5, w.derivative[mu])
    end
    return nothing
end
