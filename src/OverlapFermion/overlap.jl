# Normalized Wilson kernel W = 1 - κ Hhop, κ = 1/(8+2M).
# Only the scalar setup uses BigFloat. The lattice operations stay on the
# Wilson field's backend throughout both Krylov iterations.
import Gaugefields: set_parameters!

struct _OverlapRational
    lower::Float64
    upper::Float64
    constant::Float64
    weights::Vector{Float64}
    shifts::Vector{Float64}
end

# R(t) = c0 * prod((t + zero_j)/(t + pole_j)), normalized at t = lo^2.
# Evaluate sn²/cn² at j*K/(2n+1) via the descending arithmetic-geometric
# mean. Keeping the products in BigFloat avoids cancellation near the poles.
function _zolotarev(n, lower, upper)
    n isa Integer && n > 0 || throw(ArgumentError("number_of_poles must be positive"))
    lo, hi = Float64(lower), Float64(upper)
    0 < lo < hi && isfinite(hi) || throw(ArgumentError("expected 0 < lower_bound < upper_bound < Inf"))
    l, h = BigFloat(lo), BigFloat(hi)
    a, b = one(l), l/h
    ratios = BigFloat[]
    while abs(a-b) > 4eps(a)
        push!(ratios, (a-b)/(a+b))
        a, b = (a+b)/2, sqrt(a*b)
    end
    function root(j)
        phi = ldexp(big(pi)*j/(2*(2n+1)), length(ratios))
        for r in Iterators.reverse(ratios)
            phi = (phi + asin(r*sin(phi)))/2
        end
        return (l*tan(phi))^2
    end
    poles = root.(1:2:2n)
    roots = root.(2:2:2n)
    c0 = prod((l^2 .+ poles) ./ (l^2 .+ roots))/l
    weights = [c0 * prod(roots .- p) /
        prod(q-p for q in poles if q != p; init=one(l)) for p in poles]
    c = _OverlapRational(lo, hi, Float64(c0), Float64.(weights), Float64.(poles))
    all(v -> isfinite(v) && v > 0, (c.constant, c.weights..., c.shifts...)) ||
        throw(ArgumentError("Zolotarev coefficients outside Float64 range"))
    return c
end

include("jacc_shifts.jl")
include("jacc_projection.jl")
include("jacc_blocked.jl")
include("jacc_mixed.jl")

struct _OverlapWork{F}
    shifted::Union{Nothing,_JACCShifts}
    projection::Union{Nothing,_JACCProjection}
    block::Union{Nothing,_JACCBlock}
    correction::Union{Nothing,_JACCCorrection}
    rhs::F
    result::F
    solutions::Vector{F}
    cg::Tuple{F,F,F,Vector{F}}
end
function _OverlapWork(D, x)
    shifts = D.rational.shifts
    n = length(shifts)
    ws = _uses_fused_shifts(D) ? _jacc_shifts(x, shifts) : nothing
    pr = _uses_device_projection(D) ? _jacc_projection(x, length(D.modes)) : nothing
    block = _uses_blocked_shifts(D) ? _jb_workspace(x, n) : nothing
    correction = _uses_outer_cg(D) ? _jacc_correction(x, D, block) : nothing
    # The seed reuses p. In the blocked solver the other directions live
    # in the compact matrix and the per-pole residual repair uses only p.
    p = similar(x)
    directions = isnothing(block) ? [j == 1 ? p : similar(x) for j in 1:n] : [p]
    return _OverlapWork(ws, pr, block, correction, similar(x), similar(x),
        [similar(x) for _ in 1:n], (similar(x), p, similar(x), directions))
end

"""
    Dirac_operator(U, x, Dict{String,Any}("Dirac_operator"=>"Overlap",
        "mass"=>0.1, "M"=>-1.0, "lower_bound"=>0.1, "upper_bound"=>3.0))

Four-dimensional Julia overlap operator. Bounds refer to the absolute
eigenvalues of γ5 W after projecting low modes. The Wilson hopping parameter
is 1/(8+2M). Use one operator per simultaneous solve. Rebuild with D(U)
after changing links, then register fresh low modes if needed.

Select the algorithm with "overlap_solver". The default is "standard".
Use "blocked_multi_shift_cg" for products, "fused_outer_cg" for normal
equations, or "mixed_precision_cg" for iterative refinement. The latter
two also apply to the two-flavor action. The effective choice is available
as D.overlap_solver. Unsupported explicit choices raise ArgumentError.
"""
mutable struct OverlapDiracOperator{W,F} <: Dirac_operator{4}
    kernel::W
    M::Float64
    mass::Float64
    rational::_OverlapRational
    sign_tolerance::Float64
    sign_maxiter::Int
    overlap_solver::Symbol
    work::Union{Nothing,_OverlapWork{F}}
    modes::Vector{F}
    values::Vector{Float64}
    # The standard outer solvers can borrow the Wilson pools. The inner
    # shifted solves only need private work and one Wilson stencil temporary.
    _temporary_fermi::Temporalfields{F}
    _temporary_fermion_forCG::Temporalfields{F}
    boundarycondition::Vector{Int8}
    eps_CG::Float64
    MaxCGstep::Int
    method_CG::String
    verbose_print::Verbose_print
end

# Each algorithm uses the preceding product optimizations. A single
# selection avoids conflicting combinations of independent switches.
const _overlap_solvers = (:standard, :fused_multi_shift_cg, :device_projection,
                          :blocked_multi_shift_cg, :fused_outer_cg, :mixed_precision_cg)
_uses_fused_shifts(D) = D.overlap_solver !== :standard
_uses_device_projection(D) = !(D.overlap_solver in (:standard, :fused_multi_shift_cg))
_uses_blocked_shifts(D) = D.overlap_solver in (:blocked_multi_shift_cg, :fused_outer_cg, :mixed_precision_cg)
_uses_outer_cg(D) = D.overlap_solver in (:fused_outer_cg, :mixed_precision_cg)
_uses_mixed_precision(D) = D.overlap_solver === :mixed_precision_cg

function _overlap_solver(U, x, p)
    # Accept settings from earlier development builds, but never silently
    # override a named solver or downgrade an unsupported request.
    old = ("jacc_shifted", "jacc_projected", "jacc_blocked", "jacc_outer", "jacc_mixed")
    if any(k -> haskey(p,k), old)
        haskey(p,"overlap_solver") && throw(ArgumentError("specify overlap_solver only once"))
        flags = map(k -> get(p,k,false), old)
        all(v -> v isa Bool, flags) || throw(ArgumentError("overlap switches must be Bool"))
        level = something(findlast(identity,flags), 0) + 1
        solver = _overlap_solvers[level]
    else
        name = get(p,"overlap_solver",:standard)
        name isa Union{Symbol,AbstractString} || throw(ArgumentError("expected an overlap_solver name"))
        solver = Symbol(name)
        solver in _overlap_solvers || throw(ArgumentError(
            "unknown overlap_solver $name, choose one of $(join(_overlap_solvers, ", "))"))
    end
    solver === :standard && return solver
    f = x.f
    pkgversion(JACC) >= v"1.5.1" && isdefined(JACC, :reducer) ||
        throw(ArgumentError("$solver requires JACC 1.5.1 or later"))
    f.NC1 == 3 && f.NC2 == 4 && f.nw == 1 &&
        length(layout_storage(f)) <= typemax(Int32) &&
        eltype(layout_storage(f)) === ComplexF64 ||
        throw(ArgumentError("$solver requires ComplexF64 SU(3) spinors with halo=1 and 32-bit indexing"))
    if solver !== :fused_multi_shift_cg
        lattice_layout(f) isa StandardLayout ||
            throw(ArgumentError("$solver requires standard spinor storage"))
    end
    if solver in (:blocked_multi_shift_cg, :fused_outer_cg, :mixed_precision_cg)
        all(z -> z == 1 || z == -1, f.phases) ||
            throw(ArgumentError("$solver requires periodic or antiperiodic boundaries"))
        all(u -> lattice_layout(u.U) isa StandardLayout && u.U.nw == 1 &&
            u.U.PN == f.PN && u.U.dims == f.dims && u.U.coords == f.coords &&
            eltype(u.U.A) === ComplexF64, U) ||
            throw(ArgumentError("$solver requires matching standard ComplexF64 links with halo=1"))
    end
    return solver
end

function _overlap_operator(U, x, p)
    x isa WilsonFermion_4D_MPILattice && eltype(U) <: Gaugefields_4D_MPILattice ||
        throw(ArgumentError("Overlap requires 4D LatticeMatrices Wilson fields"))
    eltype(x.f.A) === ComplexF64 || throw(ArgumentError("Overlap requires ComplexF64 spinors"))
    get(p, "r", 1) == get(p, "factor", 1) == 1 && !get(p, "Donly", false) ||
        throw(ArgumentError("Overlap requires the full Wilson kernel with r=factor=1"))
    M = _finite_parameter(get(p, "M", -1), "M")
    -4 < M < 0 || throw(ArgumentError("expected -4 < M < 0 for a positive Wilson normalization"))
    mass = _finite_parameter(get(p, "mass", 0), "mass")
    all(k -> haskey(p,k), ("lower_bound","upper_bound")) ||
        throw(ArgumentError("specify lower_bound and upper_bound for |γ5 W|"))
    c = _zolotarev(get(p, "number_of_poles", 16), p["lower_bound"], p["upper_bound"])
    tol = _finite_parameter(get(p, "sign_tolerance", 1e-12), "sign_tolerance")
    steps = get(p, "sign_maxiter", 2000)
    0 < tol < 1 && steps isa Integer && steps > 0 ||
        throw(ArgumentError("invalid shifted CG tolerance or iteration limit"))
    method = get(p, "method_CG", "bicg")
    method in ("bicg","bicgstab") || throw(ArgumentError("use bicg or bicgstab for D, or solve D' * D with CG"))
    wp = Dict{String,Any}("Dirac_operator"=>"Wilson", "κ"=>1/(8+2M),
        "boundarycondition"=>get(p, "boundarycondition", x.f.phases),
        "verbose_level"=>get(p, "verbose_level", 2),
        "numtempvec_CG"=>get(p, "numtempvec_CG", 7))
    W = Dirac_operator(U, x, wp)
    solver = _overlap_solver(U, x, p)
    D = OverlapDiracOperator(W, M, mass, c, tol, Int(steps), solver, nothing,
        typeof(x)[], Float64[], W._temporary_fermi, W._temporary_fermion_forCG,
        W.boundarycondition, W.eps_CG, W.MaxCGstep, method, W.verbose_print)
    return set_solver_parameters!(D; eps_CG=get(p, "eps_CG", nothing),
        MaxCGstep=get(p, "MaxCGstep", nothing), maxiter=get(p, "maxiter", nothing),
        tolerance=get(p, "tolerance", nothing))
end

function (D::OverlapDiracOperator{W,F})(U) where {W,F}
    return OverlapDiracOperator(D.kernel(U), D.M, D.mass, D.rational,
        D.sign_tolerance, D.sign_maxiter, D.overlap_solver, nothing, F[], Float64[],
        D._temporary_fermi, D._temporary_fermion_forCG, D.boundarycondition,
        D.eps_CG, D.MaxCGstep, D.method_CG, D.verbose_print)
end

function set_parameters!(D::OverlapDiracOperator; mass)
    setfield!(D, :mass, _finite_parameter(mass, "mass"))
    return D
end

function set_rational_parameters!(D::OverlapDiracOperator;
        number_of_poles=length(D.rational.shifts), lower_bound=D.rational.lower,
        upper_bound=D.rational.upper, sign_tolerance=D.sign_tolerance,
        sign_maxiter=D.sign_maxiter)
    tol = _finite_parameter(sign_tolerance, "sign_tolerance")
    0 < tol < 1 && sign_maxiter isa Integer && sign_maxiter > 0 ||
        throw(ArgumentError("invalid shifted CG tolerance or iteration limit"))
    steps = Int(sign_maxiter)
    c = _zolotarev(number_of_poles, lower_bound, upper_bound)
    if length(c.shifts) != length(D.rational.shifts) ||
       (_uses_fused_shifts(D) && c.shifts != D.rational.shifts)
        setfield!(D, :work, nothing)
    end
    setfield!(D, :rational, c)
    setfield!(D, :sign_tolerance, tol)
    setfield!(D, :sign_maxiter, steps)
    return D
end

struct _OverlapAdjoint{D} <: Adjoint_Dirac_operator
    parent::D
end
struct _OverlapNormal{D} <: DdagD_operator
    dirac::D
end
Base.adjoint(D::OverlapDiracOperator) = _OverlapAdjoint(D)
Base.size(A::_OverlapAdjoint) = size(A.parent)
Base.adjoint(A::_OverlapNormal) = A
DdagD_operator(D::OverlapDiracOperator) = _OverlapNormal(D)
function Base.:*(A::_OverlapAdjoint, D::OverlapDiracOperator)
    A.parent === D || throw(ArgumentError("expected the same overlap operator"))
    return DdagD_operator(D)
end
function _check_operator_field_boundaries(D::OverlapDiracOperator{W,F}, x, y) where {W,F}
    x isa F && y isa F || throw(DimensionMismatch("expected matching overlap spinor layouts"))
    grid = first(D.kernel.U).U.dims
    x.f.dims == y.f.dims == grid || throw(DimensionMismatch("overlap process grids differ"))
    _check_operator_field_boundaries(D.kernel, x, y)
end

"""Clear the low-mode correction. The approximation interval must cover all remaining modes."""
function set_lowmodes!(D::OverlapDiracOperator, ::Nothing)
    empty!(D.modes)
    empty!(D.values)
    return D
end

"""
    set_lowmodes!(D::OverlapDiracOperator, values, vectors; tolerance=1e-8)

Copy and verify orthonormal eigenpairs of γ5D(D.kernel) in the JuliaQCD
convention. Check residuals before replacing the previous projection.
"""
function set_lowmodes!(D::OverlapDiracOperator{W,F}, values, vectors; tolerance=1e-8) where {W,F}
    length(values) == length(vectors) || throw(DimensionMismatch("expected one eigenvalue per vector"))
    0 < tolerance < 1 || throw(ArgumentError("invalid mode tolerance"))
    modes, eigenvalues = F[], Float64[]
    H = γ5D(D.kernel)
    for (λ, u) in zip(values, vectors)
        _check_operator_field_boundaries(D, u, u)
        isfinite(λ) && abs(imag(λ)) <= tolerance && !iszero(real(λ)) ||
            throw(ArgumentError("expected a nonzero real kernel eigenvalue"))
        abs(dot(u,u)-1) <= tolerance && all(v -> abs(dot(v,u)) <= tolerance, modes) ||
            throw(ArgumentError("low modes must be orthonormal"))
        v = similar(u)
        mul!(v, H, u)
        axpby!(-real(λ), u, 1, v)
        real(dot(v,v)) <= tolerance^2 || throw(ArgumentError("low-mode residual exceeds tolerance"))
        substitute_fermion!(v, u)
        push!(modes, v)
        push!(eigenvalues, real(λ))
    end
    setfield!(D, :modes, modes)
    setfield!(D, :values, eigenvalues)
    return D
end

function _overlap_work!(D, x)
    w = D.work
    if isnothing(w) || (_uses_device_projection(D) && length(w.projection.amplitudes) < length(D.modes))
        w = _OverlapWork(D, x)
        setfield!(D, :work, w)
    end
    return w
end

function _overlap_poles!(solutions, D, rhs, b2, cg)
    c = D.rational
    if b2 isa Number && iszero(b2)
        for solution in solutions
            clear_fermion!(solution; sethalo=true)
        end
        return
    end
    if _uses_fused_shifts(D)
        w = D.work
        # The force supplies a scalar norm. Projected products pass the
        # resident norm buffer, with the threshold already computed on device.
        tol2 = b2 isa Number ? D.sign_tolerance^2*b2 : w.projection.threshold
        prediction = _uses_device_projection(D) ? w.projection.predicted : nothing
        return _jacc_poles!(w.shifted, DdagD_Wilson_operator(D.kernel), rhs,
            solutions, cg, c.shifts, b2, tol2, D.sign_maxiter, prediction, w.block)
    end
    shiftedcg(solutions, c.shifts, first(solutions), DdagD_Wilson_operator(D.kernel), rhs;
        seed_shift=first(c.shifts), eps=D.sign_tolerance^2*b2,
        maxsteps=D.sign_maxiter, workspace=cg)
end

# Retain the individual shifted solutions for the derivative of R(W†W).
function _overlap_rational!(w, D, rhs, b2)
    c = D.rational
    _overlap_poles!(w.solutions, D, rhs, b2, w.cg)
    total = first(w.cg)
    mul!(total, c.constant, rhs)
    for (weight, solution) in zip(c.weights, w.solutions)
        _ss_axpby!(weight, solution, 1, total)
    end
    set_wing_fermion!(total)
    return total
end

# Apply V = W R(W'W) = γ5 sign(γ5 W). In the projected case use
# P sign(H) P + Q sign(Λ) Q' with P = I - QQ' to retain Hermiticity.
function _overlap_product!(y, D, x; adj=false, sign_only=false)
    _check_operator_field_boundaries(D, x, y)
    w = _overlap_work!(D, x)
    rhs, v = w.rhs, w.result
    if _uses_fused_shifts(D)
        # Do not copy an immutable RHS or stage an unaliased output.
        !adj && isempty(D.modes) && (rhs = x)
        (sign_only || y !== x) && (v = y)
    end
    rhs === x || substitute_fermion!(rhs, x)
    adj && apply_γ5!(rhs)
    if _uses_device_projection(D)
        b2 = _jp_input!(w.projection, w.shifted, D, rhs)
    else
        amplitudes = [dot(u, rhs) for u in D.modes]
        for (u, a) in zip(D.modes, amplitudes)
            axpby!(-a, u, 1, rhs)
        end
        b2 = real(dot(rhs,rhs))
    end
    if !_uses_device_projection(D) && iszero(b2)
        clear_fermion!(v; sethalo=true)
    else
        total = _overlap_rational!(w, D, rhs, b2)
        mul!(v, D.kernel, total)
    end
    # V† = γ5 V γ5. For an adjoint product the right γ5 was
    # applied to rhs above. For sign_only the left γ5 turns V into sign(H).
    if sign_only || adj || !isempty(D.modes)
        apply_γ5!(v)
        if _uses_device_projection(D)
            _jp_output!(w.projection, D, v)
        else
            for (u, λ, a) in zip(D.modes, D.values, amplitudes)
                axpby!(sign(λ)*a - dot(u,v), u, 1, v)
            end
        end
        !sign_only && !adj && apply_γ5!(v)
    end
    if !sign_only
        axpby!(-D.M + D.mass/2, x, -D.M - D.mass/2, v)
    end
    v === y ? set_wing_fermion!(y) : substitute_fermion!(y, v)
    return y
end

LinearAlgebra.mul!(y::WilsonFermion_4D_MPILattice, D::OverlapDiracOperator,
    x::WilsonFermion_4D_MPILattice) = _overlap_product!(y, D, x)
LinearAlgebra.mul!(y::WilsonFermion_4D_MPILattice, A::_OverlapAdjoint,
    x::WilsonFermion_4D_MPILattice) = _overlap_product!(y, A.parent, x; adj=true)

"""Apply sign(γ5 W) using JuliaQCD's γ5 = diag(-1,-1,1,1)."""
apply_sign!(y::WilsonFermion_4D_MPILattice, D::OverlapDiracOperator,
    x::WilsonFermion_4D_MPILattice) = _overlap_product!(y, D, x; sign_only=true)

"""
    overlap_lowmodes(D; threshold=D.rational.lower, seed=17, tolerance=1e-8, kwargs...)

Find low modes of γ5D(D.kernel) using the Sakurai–Sugiura contour solver.
The result has fields `values`, `vectors` and `residuals`. Register it with
`set_lowmodes!(D, modes.values, modes.vectors)`. Keyword arguments such as
`Nq`, `M`, `L0` and `epsCG` control the contour solve. Residuals check the
returned modes only. Verify completeness before raising the lower bound.
"""
function overlap_lowmodes(D::OverlapDiracOperator{W,F}; threshold=D.rational.lower,
        seed=17, tolerance=1e-8, L0=4, Nq=64, M=6, κ=4, δ=1e-10,
        epsCG=1e-22, kwargs...) where {W,F}
    isfinite(threshold) && threshold > 0 || throw(ArgumentError("expected a positive threshold"))
    0 < tolerance < 1 || throw(ArgumentError("invalid mode tolerance"))
    H = γ5D(D.kernel)
    sweep = Ref(0)
    z2!(v) = Z2_distribution_fermion!(v; seed, sweep=(sweep[] += 1))
    gaussian!(v) = gauss_distribution_fermion!(v; seed, sweep=(sweep[] += 1))
    pool = D._temporary_fermion_forCG
    x, slot = get_temp(pool)
    local candidates
    try
        _, _, candidates, _ = eigensystem(H, x, threshold, 0.0im, z2!, gaussian!;
            L0, Nq, M, κ, δ, epsCG, residual_tolerance=tolerance, kwargs...)
    finally
        unused!(pool, slot)
    end

    # The contour solver returns unnormalized, possibly nonorthogonal vectors.
    # Orthonormalize twice and diagonalize H restricted to their span.
    basis = F[]
    for u in candidates
        initial = real(dot(u,u))
        for _ in 1:2, v in basis
            _ss_axpy!(-dot(v,u), v, u)
        end
        n2 = real(dot(u,u))
        n2 > eps(Float64)*initial || error("linearly dependent overlap modes")
        v = similar(u)
        mul!(v, inv(sqrt(n2)), u)
        set_wing_fermion!(v)
        push!(basis, v)
    end
    n = length(basis)
    values, vectors, residuals = Float64[], F[], Float64[]
    n == 0 && return (; values, vectors, residuals)
    tmp = similar(first(basis))
    small = Matrix{ComplexF64}(undef, n, n)
    for j in 1:n
        mul!(tmp, H, basis[j])
        for i in 1:j
            small[i,j] = dot(basis[i],tmp)
        end
    end
    λ, rotation = eigen(Hermitian(small, :U))
    for j in sortperm(abs.(λ))
        abs(λ[j]) < threshold || continue
        u = zero(tmp)
        for i in 1:n
            _ss_axpy!(rotation[i,j], basis[i], u)
        end
        set_wing_fermion!(u)
        mul!(tmp, H, u)
        _ss_axpy!(-λ[j], u, tmp)
        residual = sqrt(real(dot(tmp,tmp)))
        residual <= tolerance || error("overlap eigenpair residual exceeds tolerance")
        push!(values, λ[j])
        push!(vectors, u)
        push!(residuals, residual)
    end
    return (; values, vectors, residuals)
end

include("jacc_outer.jl")
