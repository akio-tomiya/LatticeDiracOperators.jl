import LatticeMatrices: WilsonDiracOperator4D, WilsonDiracOperator4D_Donly
mutable struct Wilson_Dirac_operator_improved{Dim,T,fermion,TD} <:
       Wilson_Dirac_operators{Dim} where {T<:AbstractGaugefields}
    U::Array{T,1}
    D::TD
    κ::Float64 #Hopping parameter
    _temporary_fermi::Temporalfields{fermion}#Vector{fermion}
    factor::Float64
    boundarycondition::Vector{Int8}
    eps_CG::Float64
    MaxCGstep::Int64
    verbose_level::Int8
    method_CG::String
    verbose_print::Verbose_print
    _temporary_fermion_forCG::Temporalfields{fermion}#Vector{fermion}

    γ::Array{ComplexF64,3}
    rplusγ::Array{ComplexF64,3}
    rminusγ::Array{ComplexF64,3}
    r::Float64 #Wilson term
    hopp::Array{ComplexF64,1}
    hopm::Array{ComplexF64,1}

end

@inline function _wilson_lm_links(U)
    length(U) == 4 || throw(ArgumentError(
        "the LatticeMatrices Wilson backend requires four gauge links"))
    return [link.U for link in U]
end

function _wilson_lm_boundarycondition(x, parameters)
    phases = x.f.phases
    boundarycondition = get(parameters, "boundarycondition", phases)
    length(boundarycondition) == 4 || throw(ArgumentError(
        "Wilson boundarycondition must contain four entries"))
    all(phase -> phase == 0 || phase == 1 || phase == -1, boundarycondition) || throw(ArgumentError(
        "Wilson boundarycondition must contain only 0, +1 or -1"))
    all(boundarycondition .== phases) || throw(ArgumentError(
        "Wilson boundarycondition must match the fermion field phases; " *
        "initialize the field with the requested boundarycondition"))
    return Int8.(real.(collect(boundarycondition)))
end

function _check_operator_field_boundaries(A::Wilson_Dirac_operator_improved, x, y)
    for field in (x, y)
        all(A.boundarycondition .== field.f.phases) || throw(ArgumentError(
            "Wilson operator boundarycondition must match input and output field phases"))
    end
    return nothing
end

function _build_Wilson_Dirac_operator_LM(
    U::Array{<:AbstractGaugefields{NC,Dim},1},
    x,
    parameters,
    lm_operator,
) where {NC,Dim}
    T = eltype(U)
    xtype = typeof(x)
    @assert haskey(parameters, "κ") "parameters should have the keyword κ"

    κ = parameters["κ"]
    #@assert κ == 1 "In this improved Dirac operator, κ should be 1. Now κ = $κ"
    @assert Dim == 4 "This improved Wilson Dirac operator is implemented only for 4D lattice. Now Dim = $Dim"

    boundarycondition = _wilson_lm_boundarycondition(x, parameters)

    num = 5
    _temporary_fermi = Temporalfields(x; num)

    factor = check_parameters(parameters, "factor", 1)#1/2κ)

    numcg = check_parameters(parameters, "numtempvec_CG", 12)
    _temporary_fermion_forCG = Temporalfields(x; num=numcg)#Array{xtype,1}(undef, numcg)

    eps_CG = check_parameters(parameters, "eps_CG", default_eps_CG)
    #println("eps_CG = ",eps_CG)
    MaxCGstep = check_parameters(parameters, "MaxCGstep", default_MaxCGstep)

    verbose_level = check_parameters(parameters, "verbose_level", 2)
    #verbose_print = Verbose_print(verbose_level)

    verbose_print = Verbose_print(verbose_level, myid=get_myrank(x))

    method_CG = check_parameters(parameters, "method_CG", "bicg")

    r = check_parameters(parameters, "r", 1.0)
    @assert r == 1 "In fast Wilson mode, r should be 1. Now r = $r"

    if Dim == 4
        γ, rplusγ, rminusγ = mk_gamma(r)
        hopp = zeros(ComplexF64, 4)
        hopm = zeros(ComplexF64, 4)
        hopp .= κ
        hopm .= κ
    elseif Dim == 2
        γ, rplusγ, rminusγ = mk_sigma(r)
        hopp = zeros(ComplexF64, 2)
        hopm = zeros(ComplexF64, 2)
        hopp .= κ
        hopm .= κ
    end



    return Wilson_Dirac_operator_improved{Dim,T,xtype,typeof(lm_operator)}(
        U,
        lm_operator,
        κ,
        _temporary_fermi,
        factor,
        boundarycondition,
        eps_CG,
        MaxCGstep,
        verbose_level,
        method_CG,
        verbose_print,
        _temporary_fermion_forCG,
        γ,#::Array{ComplexF64,3}
        rplusγ,#::Array{ComplexF64,3}
        rminusγ,#::Array{ComplexF64,3}
        r,#::Float64 #Wilson term
        hopp,#::Array{ComplexF64,1}
        hopm,#::Array{ComplexF64,1})
    )


end

function Wilson_Dirac_operator_improved(
    U::Array{<:AbstractGaugefields{NC,Dim},1},
    x,
    parameters,
) where {NC,Dim}
    @assert haskey(parameters, "κ") "parameters should have the keyword κ"
    κ = parameters["κ"]
    links = _wilson_lm_links(U)
    lm_operator = if check_parameters(parameters, "Donly", false)
        WilsonDiracOperator4D_Donly(links)
    else
        WilsonDiracOperator4D(links, κ)
    end
    return _build_Wilson_Dirac_operator_LM(U, x, parameters, lm_operator)
end

function _replace_Wilson_LM_operator(
    D::Wilson_Dirac_operator_improved{Dim,T,fermion},
    U::Array{Tnew,1},
    lm_operator,
) where {Dim,T,fermion,Tnew}
    return Wilson_Dirac_operator_improved{Dim,Tnew,fermion,typeof(lm_operator)}(
        U,
        lm_operator,
        D.κ,
        D._temporary_fermi,
        D.factor,
        D.boundarycondition,
        D.eps_CG,
        D.MaxCGstep,
        D.verbose_level,
        D.method_CG,
        D.verbose_print,
        D._temporary_fermion_forCG,
        D.γ,#::Array{ComplexF64,3}
        D.rplusγ,#::Array{ComplexF64,3}
        D.rminusγ,#::Array{ComplexF64,3}
        D.r,#::Float64 #Wilson term
        D.hopp,#::Array{ComplexF64,1}
        D.hopm,#::Array{ComplexF64,1})
    )
end

function new_UinDonly(D::Wilson_Dirac_operator_improved, U)
    lm_operator = WilsonDiracOperator4D_Donly(_wilson_lm_links(U))
    return _replace_Wilson_LM_operator(D, U, lm_operator)
end

function _rebuild_Wilson_LM_operator(
    ::WilsonDiracOperator4D, U, κ,
)
    return WilsonDiracOperator4D(_wilson_lm_links(U), κ)
end

function _rebuild_Wilson_LM_operator(
    ::WilsonDiracOperator4D_Donly, U, κ,
)
    return WilsonDiracOperator4D_Donly(_wilson_lm_links(U))
end


function (D::Wilson_Dirac_operator_improved)(U)
    lm_operator = _rebuild_Wilson_LM_operator(D.D, U, D.κ)
    return _replace_Wilson_LM_operator(D, U, lm_operator)
end

has_cloverterm(::Wilson_Dirac_operator_improved) = false
_is_lm_clover(::Any) = false
_is_lm_clover(::Wilson_Dirac_operator_improved) = false

@inline function _mul_Wilson_LM!(result, lm_operator, U, source)
    return mul!(result, lm_operator, source)
end

@inline function _mul_Wilson_LM_adjoint!(result, lm_operator, U, source)
    return mul!(result, adjoint(lm_operator), source)
end

struct Adjoint_Wilson_Dirac_operator_improved{T} <: Adjoint_Dirac_operator
    parent::T
end

function Base.adjoint(A::T) where {T<:Wilson_Dirac_operator_improved}
    Adjoint_Wilson_Dirac_operator_improved{typeof(A)}(A)
end

"""
ψ_n - κ sum_ν U_n[ν](1 - γν)*ψ_{n+ν} + U_{n-ν}[-ν]^+ (1 + γν)*ψ_{n-ν}
"""
function LinearAlgebra.mul!(
    y::T1,
    A::Wilson_Dirac_operator_improved{Dim,T,fermion},
    x::T3,
) where {T1<:AbstractFermionfields,T,Dim,fermion,T3<:AbstractFermionfields}
    _apply_wilson!(y, A, x, _mul_Wilson_LM!)
end

function LinearAlgebra.mul!(y::AbstractFermionfields,
    A::Adjoint_Wilson_Dirac_operator_improved, x::AbstractFermionfields)
    _apply_wilson!(y, A.parent, x, _mul_Wilson_LM_adjoint!)
end

function _apply_wilson!(y, A, x, stencil::F) where F
    _check_operator_field_boundaries(A, x, y)
    # The Wilson stencil overwrites every physical site. Keep a temporary for
    # scaling and for aliased fields, where neighbouring inputs must survive.
    if A.D isa WilsonDiracOperator4D && isone(A.factor) && y.f.A !== x.f.A
        stencil(y.f, A.D, A.U, x.f)
    else
        tmp, slot = get_temp(A._temporary_fermi)
        try
            stencil(tmp.f, A.D, A.U, x.f)
            clear_fermion!(y)
            add_fermion!(y, A.factor, tmp)
        finally
            unused!(A._temporary_fermi, slot)
        end
    end
    set_wing_fermion!(y)
end

# Krylov vector algebra reads only physical sites. LatticeMatrices marks a field
# dirty when a kernel writes it, and the Wilson and Wilson--clover stencils call
# ensure_halo! on their input, so inside a solve a halo is exchanged only where an
# operator reads the field, not after every vector update. The values equal those of
# the public field operations, which refresh the halo after each update; the
# solution leaves the solver with its halo set.
_solver_copy!(::Wilson_Dirac_operator_improved, y, x) =
    LatticeMatrices.substitute!(y.f, x.f)
_solver_axpby!(::Wilson_Dirac_operator_improved, a, x, b, y) =
    LinearAlgebra.axpby!(a, x.f, b, y.f)
_solver_finish!(::Wilson_Dirac_operator_improved, x) =
    LatticeMatrices.ensure_halo!(x.f)

# Solver scratch fields need no output halo until a stencil reads them.
function _solver_mul!(y, A::Wilson_Dirac_operator_improved, x)
    isone(A.factor) || return mul!(y, A, x)
    _check_operator_field_boundaries(A, x, y)
    _mul_Wilson_LM!(y.f, A.D, A.U, x.f)
    return y
end

# Krylov vector algebra reads only physical sites. LatticeMatrices marks a field
# dirty when a kernel writes it, and the Wilson and Wilson--clover stencils call
# ensure_halo! on their input, so inside a solve a halo is exchanged only where an
# operator reads the field, not after every vector update. The values equal those of
# the public field operations, which refresh the halo after each update; the
# solution leaves the solver with its halo set.
_solver_copy!(::Wilson_Dirac_operator_improved, y, x) =
    LatticeMatrices.substitute!(y.f, x.f)
_solver_axpby!(::Wilson_Dirac_operator_improved, a, x, b, y) =
    LinearAlgebra.axpby!(a, x.f, b, y.f)
_solver_finish!(::Wilson_Dirac_operator_improved, x) =
    LatticeMatrices.ensure_halo!(x.f)

# With factor 1 the public mul! (clear y, apply the stencil to a temporary, add it
# to y, set the halo of y) gives the stencil output itself; the solver writes it
# into y directly.
function _solver_mul!(y, A::Wilson_Dirac_operator_improved, x)
    isone(A.factor) || return mul!(y, A, x)
    _check_operator_field_boundaries(A, x, y)
    _mul_Wilson_LM!(y.f, A.D, A.U, x.f)
    return y
end


function D4x!(xout::T1, U::Array{G,1}, x::T2, A::TA, Dim) where {T1,T2,G<:AbstractGaugefields,
    TA<:Wilson_Dirac_operator_improved}

    _check_operator_field_boundaries(A, x, xout)
    Dwilson = new_UinDonly(A, U)
    mul!(xout.f, Dwilson.D, x.f)
    set_wing_fermion!(xout)
end

function D4dagx!(
    xout::T1,
    U::Array{G,1},
    x::T2,
    A::TA,
    Dim,
) where {T1,T2,G<:AbstractGaugefields,TA<:Wilson_Dirac_operator_improved}
    _check_operator_field_boundaries(A, x, xout)
    Dwilson = new_UinDonly(A, U)
    mul!(xout.f, Dwilson.D', x.f)
    set_wing_fermion!(xout)
end
