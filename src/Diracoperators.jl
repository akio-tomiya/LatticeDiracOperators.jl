module Dirac_operators
using JACC
using Random
import LatticeMatrices
import ..Communication:
    broadcast!,
    comm_rank,
    comm_size,
    prepare_communicator,
    resolve_communicator
import ..Communication: barrier as communicator_barrier
import Gaugefields.Temporalfields_module: Temporalfields, unused!, get_temp

@static if isdefined(LatticeMatrices, :mark_halo_dirty!)
    @inline _mark_halo_dirty!(lattice) = LatticeMatrices.mark_halo_dirty!(lattice)
else
    @inline _mark_halo_dirty!(lattice) = nothing
end

import Gaugefields: barrier, get_myrank, get_nprocs

import Gaugefields:
    AbstractGaugefields,
    Abstractfields,
    CovNeuralnet,
    shift_U,
    clear_U!,
    set_wing_U!,
    add_U!,
    AbstractGaugefields_module.Gaugefields_4D_MPILattice
#import Gaugefields:Verbose_level,Verbose_3,Verbose_2,Verbose_1,println_verbose3
#import Gaugefields:Verbose_level,Verbose_3,Verbose_2,Verbose_1,println_verbose3
using LinearAlgebra
import Gaugefields.Verboseprint_mpi:
    Verbose_print, println_verbose_level1, println_verbose_level2, println_verbose_level3
using SparseArrays



include("./cgmethods.jl")
include("./SakuraiSugiura/SakuraiSugiuramethod.jl")

abstract type Operator#<: AbstractMatrix{ComplexF64}
end

abstract type Dirac_operator{Dim} <: Operator end

abstract type DdagD_operator <: Operator end

abstract type γ5D_operator <: Operator #hermitian matrix
end

struct γ5D{Dirac} <: γ5D_operator
    dirac::Dirac
    function γ5D(D)
        return new{typeof(D)}(D)
    end
end

has_cloverterm(D::Dirac_operator) = false

abstract type Adjoint_Dirac_operator <: Operator end

function Base.size(D::Operator)
    error("Base.size(D::T)  is not implemented in type $(typeof(D))")
end

function Base.size(D::Dirac_operator)
    temps = get_temporaryvectors_forCG(D)
    x, it_x = get_temp(temps)
    #x = get_temporaryvectors_forCG(D)[1]
    NN = length(x)
    unused!(temps, it_x)
    return (NN, NN)
end

function Base.size(D::DdagD_operator)
    return size(D.dirac)
end

function Base.size(D::γ5D_operator)
    return size(D.dirac)
end


function Base.adjoint(A::Dirac_operator{Dim}) where {Dim}
    error("Base.adjoint(A::T)  is not implemented in type $(typeof(A))")
end

Base.adjoint(A::Adjoint_Dirac_operator) = A.parent

Base.adjoint(A::γ5D_operator) = A
get_boundarycondition(A::γ5D) = get_boundarycondition(A.dirac)


function get_temporaryvectors_forCG(A::T) where {T<:Dirac_operator}
    return A._temporary_fermion_forCG
end

function get_temporaryvectors(A::T) where {T<:Dirac_operator}
    return A._temporary_fermi
end

function get_temporaryvectors_forCG(A::T) where {T<:Adjoint_Dirac_operator}
    return A.parent._temporary_fermion_forCG
end

function get_temporaryvectors_forCG(A::T) where {T<:γ5D_operator}
    return A.dirac._temporary_fermion_forCG
end

function get_boundarycondition(A::T) where {T<:Dirac_operator}
    return A.boundarycondition
end

function get_boundarycondition(A::T) where {T<:Adjoint_Dirac_operator}
    return A.parent.boundarycondition
end

const default_eps_CG = 1e-19
const default_MaxCGstep = 3000
const _PSEUDOFERMION_STREAM_TAG = UInt32(0x50464552)

function _shared_fermion_noise_seed(lattice, seed)
    root_seed = if comm_rank(lattice.comm) == 0
        seed === nothing ? rand(UInt64) : UInt64(seed)
    else
        UInt64(0)
    end
    seed_buffer = Ref(root_seed)
    broadcast!(seed_buffer, 0, lattice.comm)
    return seed_buffer[]
end


include("./AbstractFermions.jl")
include("./StaggeredFermion/StaggeredFermion.jl")
include("./WilsonFermion/WilsonFermion.jl")
include("./StaggeredFermion/StaggeredFermion_4D_Bridge.jl")
include("./DomainwallFermion/DomainwallFermion.jl")
include("./MobiusDomainwallFermion/MobiusDomainwallFermion.jl")
include("./GeneralizedDomainwallFermion/GeneralizedDomainwallFermion.jl")
include("./GeneralizedDomainwallFermion/GeneralizedDomainwall_evenodd.jl")
include("./GeneralFermion/generalFermion.jl")
include("fermion_layouts.jl")
include("./WilsonFermion/wilson_sources.jl")

include("./Z4Noise.jl")


include("./action/FermiAction.jl")
include("OverlapFermion/overlap.jl")
include("action/TopologyFixingAction.jl")
include("action/OverlapFermiAction.jl")
include("operator_parameters.jl")


function _bridge_dirac_operator end

"""
    Dirac_operator(U, field, parameters)

Construct a lattice Dirac operator for gauge links `U` and `field`.
`parameters["Dirac_operator"]` selects `"Wilson"`, `"Overlap"`, `"WilsonClover"`,
`"staggered"`, `"HISQ"`, `"Domainwall"`, `"MobiusDomainwall"`, or
`"GeneralizedDomainwall"`. Formulation-specific and solver parameters use the
same string-keyed dictionary; see the high-level parameter reference in the
manual.

Gaugefields v1 MPILattice input selects the LatticeMatrices-backed v1 path.
"""
function Dirac_operator(
    U::Array{<:AbstractGaugefields{NC,Dim},1},
    x,
    parameters,
) where {NC,Dim}
    get(parameters, "backend", nothing) === :BridgePP && return _bridge_dirac_operator(U, x, parameters)
    @assert haskey(parameters, "Dirac_operator") "parameters should have Dirac_operator keyword!"
    if parameters["Dirac_operator"] == "staggered"
        Staggered_Dirac_operator(U, x, parameters)
    elseif parameters["Dirac_operator"] in ("HISQ", "hisq")
        HISQ_Dirac_operator(U, x, parameters)
    elseif parameters["Dirac_operator"] == "Overlap"
        return _overlap_operator(U, x, parameters)
    elseif parameters["Dirac_operator"] == "Wilson"
        if check_parameters(parameters, "hasclover", false)
            Base.depwarn("Use Dirac_operator=\"WilsonClover\" for Clover; " *
                "initialize all fields with the LatticeMatrices backend.", :Dirac_operator)
            return Wilson_Dirac_operator_clover(U, x, parameters)
        end
        if Dim == 4
            fasterversion = check_parameters(parameters, "faster version", true)
        else
            fasterversion = check_parameters(parameters, "faster version", false)
            if fasterversion
                error("Faster version of the Wilson Dirac operator can be used only for Dim=4. Now Dim=$Dim")
            end
        end
        #if fasterversion == false
        #    @warn "now only fasterversion=true is supported. "
        #end

        #improved_gpu = check_parameters(parameters, "improved gpu", false)
        improved_gpu = check_parameters(parameters, "improved gpu", true)
        #@info fasterversion
        if improved_gpu && eltype(U) <: Gaugefields_4D_MPILattice
            Wilson_Dirac_operator_improved(U, x, parameters)
        else
            if fasterversion && Dim == 4
                #println("faster version is used")
                Wilson_Dirac_operator_faster(U, x, parameters)
            else
                #println("faster version is not used")
                Wilson_Dirac_operator(U, x, parameters)
            end
        end
    elseif parameters["Dirac_operator"] == "WilsonClover"
        fasterversion = check_parameters(parameters, "faster version", false)
        if fasterversion
            @warn "The faster version is not supported but now \"faster version\" is true. We ignore it. "
        end
        Wilson_Dirac_operator_clover(U, x, parameters)
    elseif parameters["Dirac_operator"] == "Wilson_general"
        Wilson_GeneralDirac_operator(U, x, parameters)
    elseif parameters["Dirac_operator"] == "Domainwall"
        Domainwall_Dirac_operator(U, x, parameters)
    elseif parameters["Dirac_operator"] == "MobiusDomainwall"
        MobiusDomainwall_Dirac_operator(U, x, parameters)
    elseif parameters["Dirac_operator"] == "GeneralizedDomainwall"
        GeneralizedDomainwall_Dirac_operator(U, x, parameters)
    else
        error("$(parameters["Dirac_operator"]) is not supported")
    end
end

"""
    DdagD_operator(U, field, parameters)

Construct the positive composite operator `D†D` corresponding to
[`Dirac_operator`](@ref). It supports the same formulation and solver
parameters and can be applied with `mul!` or inverted with
[`solve_DinvX!`](@ref).
"""
function DdagD_operator(
    U::Array{<:AbstractGaugefields{NC,Dim},1},
    x,
    parameters,
) where {NC,Dim}
    get(parameters, "backend", nothing) === :BridgePP && return _bridge_dirac_operator(U, x, parameters; normal=true)
    @assert haskey(parameters, "Dirac_operator") "parameters should have Dirac_operator keyword!"
    if parameters["Dirac_operator"] in ("staggered", "HISQ", "hisq")
        DdagD_Staggered_operator(Dirac_operator(U, x, parameters))
    elseif parameters["Dirac_operator"] == "Overlap"
        return DdagD_operator(Dirac_operator(U, x, parameters))
    elseif parameters["Dirac_operator"] == "Wilson"
        if Dim == 4 && eltype(U) <: Gaugefields_4D_MPILattice
            DdagD_Wilson_operator(Dirac_operator(U, x, parameters))
        else
            DdagD_Wilson_operator(U, x, parameters)
        end
    elseif parameters["Dirac_operator"] == "WilsonClover"
        DdagD_Wilson_operator(Dirac_operator(U, x, parameters))
    elseif parameters["Dirac_operator"] == "Domainwall"
        domainwall = Dirac_operator(U, x, parameters)
        domainwall isa MobiusDomainwall_Dirac_operator ?
            DdagD_MobiusDomainwall_operator(domainwall) :
            DdagD_Domainwall_operator(domainwall)
    elseif parameters["Dirac_operator"] == "MobiusDomainwall"
        DdagD_MobiusDomainwall_operator(Dirac_operator(U, x, parameters))
    elseif parameters["Dirac_operator"] == "GeneralizedDomainwall"
        DdagD_GeneralizedDomainwall_operator(Dirac_operator(U, x, parameters))
    else
        error("$(parameters["Dirac_operator"]) is not supported")
    end
end

function get_temporaryvectors_forCG(A::T) where {T<:DdagD_operator}
    return A.dirac._temporary_fermion_forCG
end

# Backends with field-owned phases validate their operator/field contract here.
_check_operator_field_boundaries(A, x, y) = nothing
_check_operator_field_boundaries(A::Adjoint_Dirac_operator, x, y) =
    _check_operator_field_boundaries(A.parent, x, y)
_check_operator_field_boundaries(A::DdagD_operator, x, y) =
    _check_operator_field_boundaries(A.dirac, x, y)

"""
    solve_DinvX!(solution, operator, source)

Overwrite `solution` with the iterative solution of
`operator * solution = source`. The tolerance, iteration limit, solver method,
and verbosity are taken from the operator constructed by [`Dirac_operator`](@ref)
or [`DdagD_operator`](@ref).
"""
function solve_DinvX!(
    y::T1,
    A::T2,
    x::T3,
) where {T1<:AbstractFermionfields,T2<:Operator,T3<:AbstractFermionfields}
    error(
        "solve_DinvX!(y,A,x) (y = A^{-1} x) is not implemented in type y:$(typeof(y)),A:$(typeof(A)) and x:$(typeof(x))",
    )
end

function solve_DinvX!(
    y::T1,
    A::T2,
    x::T3,
) where {T1<:AbstractFermionfields,T2<:γ5D_operator,T3<:AbstractFermionfields}
    x2 = deepcopy(x)
    apply_γ5!(x2)
    solve_DinvX!(y, A.dirac, x2)
end

function solve_DinvX!(
    y::T1,
    A::T2,
    x::T3,
) where {T1<:AbstractFermionfields,T2<:Dirac_operator,T3<:AbstractFermionfields}
    _check_operator_field_boundaries(A, x, y)
    #println("print $(A.verbose_print)")
    diagnostics = if A.method_CG == "bicg"
        bicg(y, A, x; eps=A.eps_CG, maxsteps=A.MaxCGstep, verbose=A.verbose_print)#set_verbose(A.verbose_level)) 
    elseif A.method_CG == "bicgstab"
        bicgstab(y, A, x; eps=A.eps_CG, maxsteps=A.MaxCGstep, verbose=A.verbose_print)
    elseif A.method_CG == "preconditiond_bicgstab"
        #@assert A.Dirac_operator == "Wilson" "preconditiond_bicgstab is supported only in Wilson Dirac operator"
        WW = Wilson_Dirac_operator_evenodd(A)
        bout = similar(x)
        calc_beff!(bout, A.U, x, A)
        iseven = true
        isodd = false

        #bout = x
        #bicgstab(y,WW,bout;eps=A.eps_CG,maxsteps = A.MaxCGstep,verbose = set_verbose(A.verbose_level)) 
        evenodd_diagnostics = bicgstab_evenodd(
            y,
            WW,
            bout,
            iseven;
            eps=A.eps_CG,
            maxsteps=A.MaxCGstep,
            verbose=A.verbose_print,
        )
        temps = A._temporary_fermi
        Tx, it_Tx = get_temp(temps)
        try
            set_wing_fermion!(y, A.boundarycondition, iseven)
            Toex!(Tx, A.U, y, A, iseven)
            add_fermion!(y, 1, x, 1, Tx, isodd)
            set_wing_fermion!(y, A.boundarycondition, isodd)
        finally
            unused!(temps, it_Tx)
        end

        #Toex!(y,U,x,A,iseven)
        #xo = K Toe xe + b0
        evenodd_diagnostics
    else
        error("A.method_CG = $(A.method_CG) is not supported")
    end

    if A.method_CG != "preconditiond_bicgstab"
        set_wing_fermion!(y, A.boundarycondition)
    end
    return diagnostics
end

function solve_DinvX!(
    y::T1,
    A::T2,
    x::T3,
) where {T1<:AbstractFermionfields,T2<:Adjoint_Dirac_operator,T3<:AbstractFermionfields}
    _check_operator_field_boundaries(A, x, y)
    diagnostics = if A.parent.method_CG == "bicg"
        bicg(
            y,
            A,
            x;
            eps=A.parent.eps_CG,
            maxsteps=A.parent.MaxCGstep,
            verbose=A.parent.verbose_print,
        )
    elseif A.parent.method_CG == "bicgstab"
        #println("Adag")
        bicgstab(
            y,
            A,
            x;
            eps=A.parent.eps_CG,
            maxsteps=A.parent.MaxCGstep,
            verbose=A.parent.verbose_print,
        )
    elseif A.parent.method_CG == "preconditiond_bicgstab"
        bicgstab(
            y,
            A,
            x;
            eps=A.parent.eps_CG,
            maxsteps=A.parent.MaxCGstep,
            verbose=A.parent.verbose_print,
        )
        #=
        #@assert A.Dirac_operator == "Wilson" "preconditiond_bicgstab is supported only in Wilson Dirac operator"
        WWdag = Wilson_Dirac_operator_evenodd(A.parent)'
        #b = A._temporary_fermi[6]
        #substitute_fermion!(beff,x)
        bout = A.parent._temporary_fermi[7]
        #calc_beff!(bout,A.parent.U,x,A.parent)
        calc_beff_dag!(bout,A.parent.U,x,A.parent)
        iseven = true

        #bout = x
        #bicgstab(y,WW,bout;eps=A.eps_CG,maxsteps = A.MaxCGstep,verbose = set_verbose(A.verbose_level)) 
        bicgstab_evenodd(y,WW',bout,iseven;eps=A.parent.eps_CG,maxsteps = A.parent.MaxCGstep,verbose = set_verbose(A.parent.verbose_level)) 
        Tx = A.parent._temporary_fermi[6]
        set_wing_fermion!(y,A.parent.boundarycondition)
        Tdagoex!(Tx,A.parent.U,y,A.parent,iseven)
        #set_wing_fermion!(Tx,A.boundarycondition)
        add_fermion!(y,1,x,1,Tx,isodd)
        =#

    else
        error("A.parent.method_CG = $(A.parent.method_CG) is not supported for an adjoint solve")
    end

    set_wing_fermion!(y, A.parent.boundarycondition)
    return diagnostics
end


function get_eps(A::T2) where {T2<:DdagD_operator}
    return A.dirac.eps_CG
end

function get_maxsteps(A::T2) where {T2<:DdagD_operator}
    return A.dirac.MaxCGstep
end

function get_verbose(A::T2) where {T2<:DdagD_operator}
    return A.dirac.verbose_print
end

function get_boundarycondition(A::T2) where {T2<:DdagD_operator}
    return A.dirac.boundarycondition
end

function solve_DinvX!(
    y::T1,
    A::T2,
    x::T3,
) where {T1<:AbstractFermionfields,T2<:DdagD_operator,T3<:AbstractFermionfields}
    _check_operator_field_boundaries(A, x, y)
    eps = get_eps(A)
    maxsteps = get_maxsteps(A)
    verbose = get_verbose(A)

    #cg(
    #    y,
    #    A,
    #    x;
    #    eps=A.dirac.eps_CG,
    #    maxsteps=A.dirac.MaxCGstep,
    #    verbose=A.dirac.verbose_print,
    #)
    cg(
        y,
        A,
        x;
        eps,
        maxsteps,
        verbose,
    )
    boundarycondition = get_boundarycondition(A)
    set_wing_fermion!(y, boundarycondition)
end



function LinearAlgebra.mul!(
    y::T1,
    A::T2,
    x::T3,
) where {T1<:AbstractFermionfields,T2<:Operator,T3<:AbstractFermionfields}
    error(
        "LinearAlgebra.mul!(y,A,x) is not implemented in type y:$(typeof(y)),A:$(typeof(A)) and x:$(typeof(x))",
    )
end

function LinearAlgebra.mul!(
    y::AbstractFermionfields{NC,Dim},
    A::T,
    x::AbstractFermionfields{NC,Dim},
) where {T<:DdagD_operator,NC,Dim} #y = A*x
    _check_operator_field_boundaries(A, x, y)
    temporary_fields = get_temporaryvectors(A.dirac)
    temp, it_temp = get_temp(temporary_fields)
    try
        if A.dirac isa Wilson_Dirac_operator_improved &&
           A.dirac.D isa WilsonDiracOperator4D && isone(A.dirac.factor) &&
           x isa WilsonFermion_4D_MPILattice{3} && typeof(x) === typeof(y) === typeof(temp) &&
           eltype(x.f.A) === ComplexF64 && isdefined(LatticeMatrices, :try_wilson_normal!)
            _check_operator_field_boundaries(A.dirac, x, temp)
            _check_operator_field_boundaries(A.dirac, temp, y)
            LatticeMatrices.try_wilson_normal!(y.f, A.dirac.D, x.f, temp.f) && return nothing
        end
        mul!(temp, A.dirac, x)
        # Both public Wilson stencils return a complete halo, including phases.
        if !(A.dirac isa Wilson_Dirac_operator_improved)
            set_wing_fermion!(temp, get_boundarycondition(A))
        end
        any(isnan, temp.f) && error("NaN detected in array temp!")
        mul!(y, A.dirac', temp)
    finally
        unused!(temporary_fields, it_temp)
    end
    return
end

function LinearAlgebra.mul!(
    y::AbstractFermionfields{NC,Dim},
    A::T,
    x::AbstractFermionfields{NC,Dim},
) where {T<:γ5D_operator,NC,Dim} #y = A*x
    mul!(y, A.dirac, x)
    apply_γ5!(y)
    return
end




function check_parameters(parameters, key, initial)
    if haskey(parameters, key)
        value = parameters[key]
    else
        value = initial
    end
    return value
end

include("./DomainwallFermion/physical_propagator.jl")
include("./DomainwallFermion/residual_mass_gradient.jl")

function check_important_parameters(parameters, key, sample=nothing)
    if sample == nothing
        errstring = ""
    else
        errstring = "sample is $sample"
    end

    @assert haskey(parameters, key) "\"parameters\" should have the keyword $key. $errstring. Now \"parameters\" have $parameters"
    return parameters[key]
end

function set_verbose(verbose_level)
    if verbose_level == 1
        verbose = Verbose_1()
    elseif verbose_level == 2
        verbose = Verbose_2()
    elseif verbose_level == 3
        verbose = Verbose_3()
    else
        error("verbose_level = $verbose_level is not supported")
    end
    return verbose
end

function _sparsematrix_basis!(field, j, basis)
    clear_fermion!(field)
    field[j] = 1
    return field
end

_sparsematrix_column(field) = [field[i] for i in 1:length(field)]

const _BulkSparseMatrixField = Union{
    WilsonFermion_4D_MPILattice, StaggeredFermion_4D_MPILattice, GeneralFermion}

function _sparsematrix_basis!(field::_BulkSparseMatrixField, j, basis)
    basis[j] = 1
    try
        substitute_fermion!(field, basis)
    finally
        basis[j] = 0
    end
    return field
end

_sparsematrix_column(field::_BulkSparseMatrixField) = convert_to_normalvector(field)

"""
    construct_sparsematrix(D::Operator)

Construct a host sparse matrix in the field's global, halo-free vector order.
For distributed fields, all ranks must call collectively; every rank receives
the complete matrix. LatticeMatrix-backed Wilson, staggered, and GeneralFermion
fields use bulk transfers through JACC and the existing distributed gather
operation, including on GPUs.
"""
function construct_sparsematrix(D::Operator) # D_ij = e_i D e_j
    NN, _ = size(D)
    mat_D = spzeros(ComplexF64, NN, NN)
    temps = get_temporaryvectors_forCG(D)
    temp1, it_temp1 = get_temp(temps)
    try
        temp2, it_temp2 = get_temp(temps)
        try
            boundarycondition = get_boundarycondition(D)
            basis = zeros(ComplexF64, NN)
            for j = 1:NN
                _sparsematrix_basis!(temp1, j, basis)
                set_wing_fermion!(temp1, boundarycondition)
                mul!(temp2, D, temp1)
                column = _sparsematrix_column(temp2)
                for i in eachindex(column)
                    iszero(column[i]) || (mat_D[i, j] = column[i])
                end
            end
        finally
            unused!(temps, it_temp2)
        end
    finally
        unused!(temps, it_temp1)
    end
    return mat_D
end


end
