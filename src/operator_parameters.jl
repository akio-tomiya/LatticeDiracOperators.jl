import Gaugefields: set_parameters!

const _Wilson4DOrLegacy = Union{Wilson_Dirac_operator, Wilson_Dirac_operator_faster,
                                Wilson_Dirac_operator_improved}
const _Staggered4DOrLegacy = Union{Staggered_Dirac_operator,
    Staggered_Dirac_operator_MPILattice, HISQ_Dirac_operator_MPILattice}
const _LMWalls = Union{
    MobiusDomainwall_Dirac_operator{D,T,F} where {D,T,F<:DomainwallFermion_5D_MPILattice},
    GeneralizedDomainwall_Dirac_operator{D,T,F} where {D,T,F<:DomainwallFermion_5D_MPILattice}}
const _ConfigurableDirac = Union{_Wilson4DOrLegacy, _Staggered4DOrLegacy, _LMWalls, OverlapDiracOperator}

# The public wrapper and the kernel carry some of the same coefficients.
# Direct field assignment could leave a force and an inversion inconsistent.
Base.setproperty!(::_ConfigurableDirac, ::Symbol, value) =
    throw(ArgumentError("use set_parameters! or set_solver_parameters! on a Dirac operator"))

function _finite_parameter(value, name)
    value = Float64(value)
    isfinite(value) || throw(ArgumentError("$name must be finite"))
    return value
end

function _parameter_alias(value, alias, default, name)
    isnothing(value) || isnothing(alias) || throw(ArgumentError("specify $name only once"))
    return something(value, alias, default)
end

# Boundary phases belong to the spinor storage. Create matching scratch pools
# only when the phases change. D(U) may still be using the original pools.
function _boundary_update(D, boundary)
    boundary === nothing && return nothing
    length(boundary) == length(D.boundarycondition) &&
        all(v -> v in (-1, 0, 1), boundary) ||
        throw(ArgumentError("expected one boundary sign (0, +1 or -1) per direction"))
    all(D.boundarycondition .== boundary) && return nothing
    bc = convert(typeof(D.boundarycondition), collect(real.(boundary)))
    if D isa Union{Wilson_Dirac_operator_improved, Staggered_Dirac_operator_MPILattice,
                   HISQ_Dirac_operator_MPILattice}
        field = similar(D._temporary_fermi[1]; boundarycondition=bc)
        work = Temporalfields(field; num=length(D._temporary_fermi))
        cg = Temporalfields(field; num=length(D._temporary_fermion_forCG))
        return (; boundarycondition=bc, _temporary_fermi=work, _temporary_fermion_forCG=cg)
    elseif D isa Wilson_Dirac_operator_faster
        terms = [typeof(t)(t.U, t.μ, bc, t._temporary_fermi) for t in D.D]
        return (; boundarycondition=bc, D=terms)
    end
    return (; boundarycondition=bc)
end

function _install_boundary!(D, update)
    if !isnothing(update)
        for (key, value) in pairs(update)
            setfield!(D, key, value)
        end
    end
    return D
end

"""
    set_parameters!(D; mass, boundary)
    set_parameters!(D; kappa, csw, boundary)

Update a Julia Dirac operator between calls, preserving its gauge links.
Wilson accepts `κ` and Clover accepts `cSW` as aliases. HISQ also accepts
`naik_epsilon`. Adjoint and normal operators referencing D see the update.
Use the same settings on every rank. Supply fields with matching phases
after a boundary change and rebuild actions that own spinor workspaces.
"""
function set_parameters!(D::_Staggered4DOrLegacy; mass=D.mass, boundary=nothing,
                         naik_epsilon=nothing)
    m = _finite_parameter(mass, "mass")
    isnothing(naik_epsilon) || D isa HISQ_Dirac_operator_MPILattice ||
        throw(ArgumentError("naik_epsilon requires HISQ"))
    update = _boundary_update(D, boundary)
    if D isa Staggered_Dirac_operator_MPILattice
        setfield!(D, :D, StaggeredDiracOperator4D(_staggered_lm_links(D.U), m))
    elseif D isa HISQ_Dirac_operator_MPILattice
        e = _finite_parameter(something(naik_epsilon, D.naik_epsilon), "naik_epsilon")
        cache = HISQDiracCache4D(_staggered_lm_links(D.U), m; naik_epsilon=e)
        setfield!(D, :cache, cache)
        setfield!(D, :naik_epsilon, e)
    end
    setfield!(D, :mass, m)
    return _install_boundary!(D, update)
end

function set_parameters!(D::_Wilson4DOrLegacy; kappa=nothing, κ=nothing,
                         csw=nothing, cSW=nothing, boundary=nothing)
    k = _finite_parameter(_parameter_alias(kappa, κ, D.κ, "kappa"), "kappa")
    if !_is_lm_clover(D) && (!isnothing(csw) || !isnothing(cSW))
        throw(ArgumentError("csw requires WilsonClover"))
    end
    update = _boundary_update(D, boundary)
    if _is_lm_clover(D)
        c = _finite_parameter(_parameter_alias(csw, cSW, D.D.cSW, "csw"), "csw")
        # The field strength depends only on the links. Preserve its cache
        # and epoch tracking while replacing the two scalar coefficients.
        old = D.D
        wilson = WilsonDiracOperator4D(_wilson_lm_links(D.U), k)
        setfield!(D, :D, typeof(old)(wilson, c, old.clover, old.cache_state))
    elseif D isa Wilson_Dirac_operator_improved
        setfield!(D, :D, _rebuild_Wilson_LM_operator(D.D, D.U, k))
    end
    setfield!(D, :κ, k)
    # D(U) can share these arrays. Do not change another operator's force.
    setfield!(D, :hopp, fill(ComplexF64(k), length(D.hopp)))
    setfield!(D, :hopm, fill(ComplexF64(k), length(D.hopm)))
    return _install_boundary!(D, update)
end

"""
    set_solver_parameters!(D; tolerance, maxiter)

For Julia solvers, `tolerance` is the absolute residual norm threshold.
Pass `eps_CG` instead to set the squared threshold directly. `MaxCGstep`
is an alias for `maxiter`. Bridge++ uses a relative norm threshold.
"""
function set_solver_parameters!(D::_ConfigurableDirac; tolerance=nothing, maxiter=nothing,
                                eps_CG=nothing, MaxCGstep=nothing)
    n = _parameter_alias(maxiter, MaxCGstep, D.MaxCGstep, "maxiter")
    n isa Integer && 0 < n <= typemax(Int64) || throw(ArgumentError("expected a positive iteration limit"))
    if !isnothing(tolerance)
        isnothing(eps_CG) || throw(ArgumentError("specify tolerance or eps_CG"))
        tol = _finite_parameter(tolerance, "tolerance")
        tol > 0 || throw(ArgumentError("tolerance must be positive"))
        eps_CG = tol^2
    end
    eps = _finite_parameter(something(eps_CG, D.eps_CG), "eps_CG")
    eps > 0 || throw(ArgumentError("eps_CG must be positive"))
    if D isa _LMWalls
        _update_wall_solvers!(D, eps, Int64(n))
    end
    setfield!(D, :eps_CG, eps)
    setfield!(D, :MaxCGstep, Int64(n))
    return D
end

# Prepare both kernels before committing either change. The PV mass stays one.
function _renew_wall(D::D5DW_MobiusDomainwall_operator_MPILattice, mass, M, b, c, eps, maxiter)
    R = typeof(D.D.mass)
    m, height, b, c = R(mass), R(M), R(b), R(c)
    all(isfinite, (m, height, b, c)) || throw(ArgumentError("invalid domain-wall parameters"))
    kernel = D5DW_MobiusDomainwallOperator5D([u.U for u in D.U], D.L5, m, height, b, c)
    return typeof(D)(D.U, kernel, m, D._temporary_fermi, D.L5, eps, maxiter,
        D.verbose_level, D.method_CG, D.verbose_print, D._temporary_fermion_forCG,
        D.boundarycondition, b, c, height)
end

function _install_walls!(D, physical, pv)
    setfield!(D, :D5DW, physical)
    setfield!(D, :D5DW_PV, pv)
    setfield!(D, :mass, Float64(physical.mass))
    return D
end

function set_parameters!(D::MobiusDomainwall_Dirac_operator{Dim,T,F};
        mass=D.mass, M=D.D5DW.M, b=D.b, c=D.c) where {Dim,T,F<:DomainwallFermion_5D_MPILattice}
    physical = _renew_wall(D.D5DW, mass, M, b, c, D.eps_CG, D.MaxCGstep)
    pv = _renew_wall(D.D5DW_PV, 1, M, b, c, D.eps_CG, D.MaxCGstep)
    _install_walls!(D, physical, pv)
    setfield!(D, :b, physical.b)
    setfield!(D, :c, physical.c)
    return D
end

function set_parameters!(D::GeneralizedDomainwall_Dirac_operator{Dim,T,F};
        mass=D.mass, M=D.D5DW.M, as=D.D5DW.as, bs=D.bs, cs=D.cs
    ) where {Dim,T,F<:DomainwallFermion_5D_MPILattice}
    physical = _renew_wall(D.D5DW, mass, M, as, bs, cs, D.eps_CG, D.MaxCGstep)
    pv = _renew_wall(D.D5DW_PV, 1, M, as, bs, cs, D.eps_CG, D.MaxCGstep)
    _install_walls!(D, physical, pv)
    setfield!(D, :bs, Float64.(physical.bs))
    setfield!(D, :cs, Float64.(physical.cs))
    return D
end

# A change of solver limits leaves the fifth-dimensional kernels and EO caches intact.
function _with_wall_limits(D, eps, maxiter)
    values = map(fieldnames(typeof(D))) do key
        key === :eps_CG ? eps : key === :MaxCGstep ? maxiter : getfield(D, key)
    end
    return typeof(D)(values...)
end

function _update_wall_solvers!(D, eps, maxiter)
    physical = _with_wall_limits(D.D5DW, eps, maxiter)
    pv = _with_wall_limits(D.D5DW_PV, eps, maxiter)
    return _install_walls!(D, physical, pv)
end
