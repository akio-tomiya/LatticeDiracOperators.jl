"""
    TopologyFixingAction(D; mu=0.1, tolerance=1e-12, maxiter=2000, covneuralnet=nothing)

Add det(H²)/det(H² + δ²) for the negative-mass Wilson kernel of an overlap
operator or a normalized Wilson operator. H = γ₅W and δ = 2κ mu. The tolerance
is relative to the right-hand side. Use a separate pseudofermion field for
this factor. Monitor topology during MD since a finite step can jump a zero.
"""
struct TopologyFixingAction{W,F,G,S} <: FermiAction{4,W,F,G}
    diracoperator::W
    kappa::Float64
    delta::Float64
    tolerance::Float64
    maxiter::Int
    covneuralnet::S
    _temporary_fermionfields::Temporalfields{F}
end

TopologyFixingAction(D::OverlapDiracOperator; kwargs...) = TopologyFixingAction(D.kernel; kwargs...)

function TopologyFixingAction(W::Wilson_Dirac_operator_improved{4,G,F};
        mu=0.1, tolerance=1e-12, maxiter=2000, covneuralnet=nothing) where {G,F}
    W.D isa WilsonDiracOperator4D && isone(W.factor) && isone(W.r) &&
        isfinite(W.κ) && W.κ > 1/8 ||
        throw(ArgumentError("expected a full normalized Wilson kernel with -4 < M < 0"))
    delta = 2W.κ * _finite_parameter(mu, "mu")
    tol = _finite_parameter(tolerance, "tolerance")
    delta > 0 && 0 < delta^2 < Inf && 0 < tol < 1 && maxiter isa Integer && maxiter > 0 ||
        throw(ArgumentError("invalid topology-fixing mass or solver parameters"))
    pool = _with_wilson_temporary_fields(W._temporary_fermi, 1) do fields
        _check_force_kernel(W, only(fields))
        Temporalfields(only(fields); num=4)
    end
    return TopologyFixingAction{typeof(W),F,G,typeof(covneuralnet)}(
        W, W.κ, delta, tol, Int(maxiter), covneuralnet, pool)
end

function _check_force_kernel(W, x)
    _can_fuse_wilson_force(W.U, W, x, x) ||
        throw(ArgumentError("expected SU(3) ComplexF64 Wilson fields with halo=1"))
end

gauss_sampling_in_action!(noise::AbstractFermionfields, U, ::TopologyFixingAction; kwargs...) =
    gauss_distribution_fermion!(noise; kwargs...)

# Use the same true-residual check for the heatbath and the unshifted action.
function _topology_solve!(a, W, fields, b, shift)
    x, r, p, q = fields
    W.κ == a.kappa || throw(ArgumentError("rebuild TopologyFixingAction after changing κ"))
    _check_operator_field_boundaries(W, b, x)
    b2 = real(dot(b,b))
    if iszero(b2)
        clear_fermion!(x; sethalo=true)
    else
        shiftedcg([x], [shift], x, DdagD_Wilson_operator(W), b; seed_shift=shift,
            eps=a.tolerance^2*b2, maxsteps=a.maxiter, workspace=(r,p,q,[p]))
    end
    return x
end

function sample_pseudofermions!(phi::AbstractFermionfields, U, a::TopologyFixingAction, noise)
    W = a.diracoperator(U)
    _check_operator_field_boundaries(W, noise, phi)
    _with_wilson_temporary_fields(a._temporary_fermionfields, 4) do fields
        # H (H - iδ)⁻¹ η = η - δ² z + iδ H z, z = (H² + δ²)⁻¹ η
        z = _topology_solve!(a, W, fields, noise, a.delta^2)
        hz = fields[2]
        mul!(hz, γ5D(W), z)
        phi === noise || substitute_fermion!(phi, noise)
        axpby!(-a.delta^2, z, 1, phi)
        axpby!(im*a.delta, hz, 1, phi)
        set_wing_fermion!(phi)
    end
    return nothing
end

function evaluate_FermiAction(a::TopologyFixingAction, U, phi::AbstractFermionfields)
    W = a.diracoperator(U)
    return _with_wilson_temporary_fields(a._temporary_fermionfields, 4) do fields
        x = _topology_solve!(a, W, fields, phi, 0.0)
        real(dot(phi,phi)) + a.delta^2 * real(dot(phi,x))
    end
end

function calc_UdSfdU!(out::Vector{<:AbstractGaugefields}, a::TopologyFixingAction,
                      U::Vector{<:AbstractGaugefields}, phi::AbstractFermionfields)
    W = a.diracoperator(U)
    _with_wilson_temporary_fields(a._temporary_fermionfields, 4) do fields
        x = _topology_solve!(a, W, fields, phi, 0.0)
        y = fields[2]
        mul!(y, W, x)
        _wilson_bilinear!(out, W, x, y, a.delta^2, Val(false))
        set_wing_U!(out)
    end
    return nothing
end
