struct OverlapFermiAction{D,F,G,S} <: FermiAction{4,D,F,G}
    diracoperator::D
    covneuralnet::S
    _temporary_fermionfields::Temporalfields{F}
    left::Vector{F}
end

function _check_overlap_action(D)
    D.kernel.κ == 1/(8+2D.M) || throw(ArgumentError("overlap kernel κ no longer matches M"))
    isempty(D.modes) || throw(ArgumentError(
        "overlap MD requires a fixed rational approximation without low-mode projection"))
end

"""
    FermiAction(D::OverlapDiracOperator, parameters; covneuralnet=nothing)

Two-flavor action for the unprojected rational overlap operator. Keep the mass,
Wilson kernel and rational parameters fixed throughout each trajectory.
"""
function FermiAction(D::OverlapDiracOperator{W,F}, parameters; covneuralnet=nothing) where {W,F}
    get(parameters, "Nf", 2) == 2 || throw(ArgumentError("overlap requires Nf=2"))
    _check_overlap_action(D)
    pool = _with_wilson_temporary_fields(D._temporary_fermi, 1) do fields
        x = only(fields)
        _check_force_kernel(D.kernel, x)
        Temporalfields(x; num=4)
    end
    return OverlapFermiAction{typeof(D),F,eltype(D.kernel.U),typeof(covneuralnet)}(
        D, covneuralnet, pool, F[])
end

# Rebind the links but keep the large pole workspace on the same device.
function _action_overlap(a, U, phi)
    original = a.diracoperator
    _check_overlap_action(original)
    D = original(U)
    _check_operator_field_boundaries(D, phi, phi)
    setfield!(D, :work, _overlap_work!(original, phi))
    return D
end

gauss_sampling_in_action!(noise::AbstractFermionfields, U, ::OverlapFermiAction; kwargs...) =
    gauss_distribution_fermion!(noise; kwargs...)

function sample_pseudofermions!(phi::AbstractFermionfields, U, a::OverlapFermiAction, noise)
    D = _action_overlap(a, U, phi)
    mul!(phi, D', noise)
    set_wing_fermion!(phi)
    return nothing
end

function _overlap_action_solve!(fields, D, phi)
    if _uses_outer_cg(D)
        x, r, p, q = fields
        _overlap_outer!(x, D, phi, r, p, q, D.eps_CG, D.MaxCGstep; zero_start=true)
        return x
    end
    # The one-shift path starts from zero and verifies the true outer residual.
    x, r, p, q = fields
    shiftedcg([x], [0.0], x, DdagD_operator(D), phi; eps=D.eps_CG,
        maxsteps=D.MaxCGstep, workspace=(r,p,q,[p]))
    set_wing_fermion!(x)
    return x
end

function evaluate_FermiAction(a::OverlapFermiAction, U, phi::AbstractFermionfields)
    D = _action_overlap(a, U, phi)
    return _with_wilson_temporary_fields(a._temporary_fermionfields, 4) do fields
        x = _overlap_action_solve!(fields, D, phi)
        return real(dot(phi,x))
    end
end

function calc_UdSfdU!(out::Vector{<:AbstractGaugefields}, a::OverlapFermiAction,
                      U::Vector{<:AbstractGaugefields}, phi::AbstractFermionfields)
    D = _action_overlap(a, U, phi)
    _with_wilson_temporary_fields(a._temporary_fermionfields, 4) do fields
        x = _overlap_action_solve!(fields, D, phi)
        y, tmp = fields[2], fields[3]
        W, w = D.kernel, D.work
        b = -D.M - D.mass/2
        # dS = -2 Re(y† dD x), y = D x, D = a I + b W R(W†W).
        total = _overlap_rational!(w, D, x, real(dot(x,x)))
        mul!(y, W, total)
        axpby!(-D.M + D.mass/2, x, b, y)
        set_wing_fermion!(y)
        _wilson_bilinear!(out, W, total, y, b, Val(false))

        # t_j = (W†W+s_j)⁻¹ x, z_j = (W†W+s_j)⁻¹ W†y.
        # Re(z† d(W†W) t) = Re((Wz)† dW t + (Wt)† dW z).
        # The direct term has consumed total, so the two solves share CG storage.
        mul!(w.rhs, W', y)
        if length(a.left) != length(w.solutions)
            empty!(a.left)
            for _ in w.solutions
                push!(a.left, similar(x))
            end
        end
        _overlap_poles!(a.left, D, w.rhs, real(dot(w.rhs,w.rhs)), w.cg)
        for (weight, t, z) in zip(D.rational.weights, w.solutions, a.left)
            mul!(tmp, W, z)
            _wilson_bilinear!(out, W, t, tmp, -b*weight, Val(true))
            mul!(tmp, W, t)
            _wilson_bilinear!(out, W, z, tmp, -b*weight, Val(true))
        end
        set_wing_U!(out)
    end
    return nothing
end

# Compatibility with integrators that accumulate directly into gauge momenta.
function calc_p_UdSfdU!(p, a::Union{TopologyFixingAction,OverlapFermiAction},
                       U::Vector{<:AbstractGaugefields}, phi::AbstractFermionfields, coeff=1)
    force = calc_UdSfdU(a, U, phi)
    for mu in eachindex(p, force)
        Traceless_antihermitian_add!(p[mu], coeff, force[mu])
    end
    return nothing
end
