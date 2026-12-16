export BridgeDiracOperator

"""
    BridgeDiracOperator(U, ctx::BridgeContext; kappa, kwargs...)
    BridgeDiracOperator(g::BridgeNativeGaugefield; kappa, kwargs...)

Create a Bridge++ operator with a private copy of the links and the options
of [`BridgeSolver`](@ref). Wall families return [`BridgeWallOperator`](@ref)
with raw factors `D5DW` and `D5DW_PV`. Use `set_gauge!(D, U)` after updating the links.
`D'` and `DdagD_operator(D)` borrow the solver and its work buffers.
For Staggered pass `fermion=:Staggered, mass=...` instead of `kappa`.
For direct CG pass `solver=:CG` and solve with `solve_DinvX!(x, D' * D, b)`.
Use one operator per simultaneous call. Close D before closing ctx.
With `device_transfer=true`, CUDA spinors on matching OpenACC devices and
rank layouts use JACC conversion in device memory. Other combinations
use standard host buffers. Rebuild the optional wrapper before enabling it.
Standard CPU solvers in Bridge++ 2.1.3 can terminate Julia on nonconvergence.
"""
struct BridgeDiracOperator{S,F,N} <: Dirac_operator{4}
    solver::S
    source::F
    solution::F
    work::F
    device_transfer::Bool
    native::Vector{N}
end

function _bridge_operator(s, b, x, tmp, device_transfer)
    family = b isa _WallField ? b.L5 : b.NG == 1 ? :Staggered : :Wilson
    native = BridgeNativeFermion{family,typeof(s.context)}[]
    return BridgeDiracOperator(s, b, x, tmp, device_transfer, native)
end

# Lazily allocated, owned by D and independent of solver handle replacement.
function _native_buffers(D)
    bridge_handle(D.solver)
    while length(D.native) < 3
        push!(D.native, D.source isa _WallField ? _native_wall(D.solver.context, D.source.L5) :
                         _native_spinor(D.solver.context, D.source.NG))
    end
    return D.native
end

function BridgeDiracOperator(U, ctx::BridgeContext; kwargs...)
    return to_bridge_native(U, ctx) do links
        BridgeDiracOperator(links; kwargs...)
    end
end

function BridgeDiracOperator(links::BridgeNativeGaugefield; device_transfer::Bool=false, kwargs...)
    ctx = links.context
    _bridge_collective_choice(ctx, device_transfer, "device_transfer")
    if _iswall(get(kwargs,:fermion,:Wilson))
        return _wall_operator(links, device_transfer; kwargs...)
    end
    ns = get(kwargs, :fermion, :Wilson) === :Staggered ? 1 : 4
    b = bridge_fermion(Array{ComplexF64}(undef, 3, ns, ctx.PN...); ctx.PEs, ctx.comm)
    x, tmp = similar(b), similar(b)
    return _bridge_operator(BridgeSolver(links; kwargs...), b, x, tmp, device_transfer)
end

BridgeDiracOperator(f::Function, U, ctx::BridgeContext; kwargs...) =
    _with_bridge_operator(f, BridgeDiracOperator(U, ctx; kwargs...))
BridgeDiracOperator(f::Function, g::BridgeNativeGaugefield; kwargs...) =
    _with_bridge_operator(f, BridgeDiracOperator(g; kwargs...))

function _with_bridge_operator(f, D)
    try
        return f(D)
    finally
        close(D)
    end
end

struct BridgeAdjoint{D<:BridgeDiracOperator} <: Dirac_operators.Adjoint_Dirac_operator
    parent::D
end
struct BridgeNormal{D<:BridgeDiracOperator} <: DdagD_operator
    dirac::D
    owns_dirac::Bool
end

const _BridgeOperator = Union{BridgeDiracOperator,BridgeAdjoint,BridgeNormal}

_bridge_parent(D::BridgeDiracOperator) = D
_bridge_parent(A::BridgeAdjoint) = A.parent
_bridge_parent(A::BridgeNormal) = A.dirac

Base.adjoint(D::BridgeDiracOperator) = BridgeAdjoint(D)
Base.adjoint(A::BridgeNormal) = A
DdagD_operator(D::BridgeDiracOperator) = BridgeNormal(D, false)
function Base.:*(A::BridgeAdjoint, D::BridgeDiracOperator)
    A.parent === D || throw(ArgumentError("D' * D requires the same BridgeDiracOperator"))
    return DdagD_operator(D)
end

Base.isopen(A::_BridgeOperator) = isopen(_bridge_parent(A).solver)
function Base.close(D::BridgeDiracOperator)
    foreach(close, D.native)
    empty!(D.native)
    close(D.solver)
end
function Base.size(D::BridgeDiracOperator)
    n = 3 * D.source.NG * size(D.source,7) * prod(D.solver.context.PN .* D.solver.context.PEs)
    return (n, n)
end
Base.size(A::BridgeAdjoint) = size(A.parent)
Base.size(A::BridgeNormal) = size(A.dirac)
Base.close(A::BridgeNormal) = A.owns_dirac ? close(A.dirac) : nothing
Base.adjoint(A::BridgeAdjoint) = A.parent
Dirac_operators.get_boundarycondition(A::BridgeAdjoint) = Dirac_operators.get_boundarycondition(A.parent)
Dirac_operators.get_boundarycondition(D::BridgeDiracOperator) = collect(D.solver.boundary)
Dirac_operators.get_boundarycondition(A::BridgeNormal) = Dirac_operators.get_boundarycondition(A.dirac)

function set_gauge!(D::BridgeDiracOperator, links::BridgeNativeGaugefield)
    set_gauge!(D.solver, links)
    return D
end

function set_gauge!(D::BridgeDiracOperator, U)
    bridge_handle(D.solver)
    return to_bridge_native(U, D.solver.context) do links
        set_gauge!(D, links)
    end
end

function _check_bridge_spinor(D, field)
    bridge_handle(D.solver)
    if field isa BridgeNativeFermion
        _solver_field(D.solver, field)
        size(field) == size(D.source) || throw(DimensionMismatch("wrong spinor family"))
    else
        (D.source isa _WallField) == (field isa Union{_WallField,_WallLattice}) ||
            throw(DimensionMismatch("wrong spinor dimension"))
        Dirac_operators._check_spinor(D.source, field)
        if field isa _WallLattice
            all(D.solver.boundary .== field.f.phases[1:4]) || throw(ArgumentError("boundary mismatch"))
        end
        if field isa Union{WilsonFermion_4D_MPILattice,StaggeredFermion_4D_MPILattice}
            all(D.solver.boundary .== field.f.phases) ||
                throw(ArgumentError("Fermion boundary signs differ from the Bridge++ solver"))
        end
    end
end

function _bridge_prepare!(D, x, b)
    _check_bridge_spinor(D, x)
    _check_bridge_spinor(D, b)
    if D.device_transfer
        src, dst = _native_buffers(D)
        _stage_native!(D, src, b, true)
        return dst, src
    end
    substitute_fermion!(D.source, b)
    return D.solution, D.source
end

function _bridge_finish!(D, field, dst)
    if dst isa BridgeNativeFermion
        _stage_native!(D, dst, field, false)
    else
        substitute_fermion!(field, dst)
    end
    return field
end

# The standard-buffer C API supports aliasing. Only private buffers are mutated.
_bridge_apply!(out, D::BridgeDiracOperator, b) = mul!(out, D.solver, b)
function _bridge_apply!(out, A::Union{BridgeAdjoint,BridgeNormal}, b)
    solver = _bridge_parent(A).solver
    dst, src = _solver_buffers(solver, out, b)
    name = if dst isa Ptr
        A isa BridgeNormal ? :bridge_apply_normal_native : :bridge_apply_adjoint_native
    else
        A isa BridgeNormal ? :bridge_apply_normal : :bridge_apply_adjoint
    end
    GC.@preserve out b BridgeFermionAPI.apply_operator!(solver.context, bridge_handle(solver), dst, src, name)
    return out
end

function _bridge_solve!(out, D::BridgeDiracOperator, b)
    D.solver.method === :CG && throw(ArgumentError("use D' * D with solver=:CG"))
    return _bridge_checked_solve!(out, D, b)
end
function _bridge_checked_solve!(out, D, b)
    r = solve!(out, D.solver, b)
    r.converged || error("Bridge++ $(D.solver.fermion) inversion failed: $r")
    return r
end
function _bridge_adjoint_solve!(out, solver, b)
    solver.method === :CG && throw(ArgumentError("use D' * D with solver=:CG"))
    dst, src = _solver_buffers(solver, out, b)
    r = GC.@preserve out b BridgeFermionAPI.solve_system!(
        solver.context, bridge_handle(solver), dst, src, dst isa Ptr ? :bridge_solve_adjoint_native : :bridge_solve_adjoint)
    r.converged || error("Bridge++ adjoint inversion failed: $r")
    return r
end
_bridge_solve!(out, A::BridgeAdjoint, b) = _bridge_adjoint_solve!(out, A.parent.solver, b)

function _solve_factor!(out, s, b, adjoint)
    dst, src = _solver_buffers(s, out, b)
    return GC.@preserve out b BridgeFermionAPI.solve_factor!(
        s.context, bridge_handle(s), dst, src, adjoint)
end

function _solve_product!(out, A, b, w)
    s = A.dirac.solver
    bn = LinearAlgebra.norm(b)
    if iszero(bn)
        clear_fermion!(out)
        return (; converged=true, residual=0.0, nconv=0)
    end
    # Compose the two upstream solves once and verify the full product.
    nconv = _solve_factor!(w, s, b, true)
    nconv += _solve_factor!(out, s, w, false)
    _bridge_apply!(w, A, out)
    LinearAlgebra.axpy!(-1, b, w)
    residual = LinearAlgebra.norm(w) / bn
    residual <= s.tolerance ||
        error("Bridge++ D†D inversion failed with relative residual $residual")
    return (; converged=true, residual, nconv)
end

function _bridge_solve!(out, A::BridgeNormal, b)
    D = A.dirac
    D.solver.method === :CG && return _bridge_checked_solve!(out, D, b)
    w = b isa BridgeNativeFermion ? _native_buffers(D)[3] : D.work
    return _solve_product!(out, A, b, w)
end

# The native C path bypasses the Julia spinor staging buffers.
mul!(y::BridgeNativeFermion, D::BridgeDiracOperator, x::BridgeNativeFermion) =
    mul!(y, D.solver, x)
solve_DinvX!(x::BridgeNativeFermion, D::BridgeDiracOperator, b::BridgeNativeFermion) =
    _bridge_solve!(x, D, b)

# Specialize each operator separately to take precedence over the existing
# generic Dirac, adjoint and normal-equation methods.
for Op in (BridgeDiracOperator, BridgeAdjoint, BridgeNormal)
    @eval function mul!(y::_JuliaSpinor{NC}, A::$Op, x::_JuliaSpinor{NC}) where {NC}
        D = _bridge_parent(A)
        dst, src = _bridge_prepare!(D, y, x)
        _bridge_apply!(dst, A, src)
        return _bridge_finish!(D, y, dst)
    end
    @eval function solve_DinvX!(x::_JuliaSpinor{NC}, A::$Op, b::_JuliaSpinor{NC}) where {NC}
        D = _bridge_parent(A)
        dst, src = _bridge_prepare!(D, x, b)
        result = _bridge_solve!(dst, A, src)
        _bridge_finish!(D, x, dst)
        return result
    end
end

mul!(y::BridgeNativeFermion, A::Union{BridgeAdjoint,BridgeNormal}, x::BridgeNativeFermion) =
    _bridge_apply!(y, A, x)
solve_DinvX!(x::BridgeNativeFermion, A::BridgeAdjoint, b::BridgeNativeFermion) =
    _bridge_solve!(x, A, b)

function solve_DinvX!(x::BridgeNativeFermion, A::BridgeNormal, b::BridgeNativeFermion)
    D = A.dirac
    D.solver.method === :CG && return _bridge_checked_solve!(x, D, b)
    _solver_buffers(D.solver, x, b)
    return _solve_product!(x, A, b, _native_buffers(D)[3])
end

function _bridge_batch(f, xs, A, bs, solver)
    bridge_handle(solver)
    comm = solver.context.comm
    count = Ref(length(bs))
    Communication.broadcast!(count, 0, comm)
    mismatch = length(xs) != length(bs) || count[] != length(bs)
    iszero(Gaugefields.Communication.allreduce_sum(Int(mismatch), comm)) ||
        throw(DimensionMismatch("expected the same number of sources and destinations on all ranks"))
    return [f(x, A, b) for (x, b) in zip(xs, bs)]
end

"""
    solve_DinvX!(solutions, A, sources)

Solve one system per source, in order, using the same Bridge++ solver.
A can be D, D' or DdagD_operator(D). Use independent output buffers, with
the same number of sources on every rank. Returns one result per source.
A failed residual check raises an error. Native outputs may already be modified.
On standard CPU, Bridge++ 2.1.3 exits the process on iteration exhaustion.
"""
function solve_DinvX!(xs::AbstractVector{<:Union{_JuliaSpinor,BridgeNativeFermion}}, A::_BridgeOperator,
                      bs::AbstractVector{<:Union{_JuliaSpinor,BridgeNativeFermion}})
    return _bridge_batch(solve_DinvX!, xs, A, bs, _bridge_parent(A).solver)
end

function solve!(xs::AbstractVector{<:_BridgeSpinor}, s::BridgeSolver,
                bs::AbstractVector{<:_BridgeSpinor})
    return _bridge_batch(solve!, xs, s, bs, s)
end

function set_parameters!(D::BridgeDiracOperator; kwargs...)
    set_parameters!(D.solver; kwargs...)
    return D
end

function set_solver_parameters!(D::BridgeDiracOperator; kwargs...)
    set_solver_parameters!(D.solver; kwargs...)
    return D
end

# Like the Julia operators, D(U) leaves D usable on its original links.
function (D::BridgeDiracOperator)(links::BridgeNativeGaugefield)
    s = D.solver
    bridge_handle(s)
    g = _solver_field(s, links)
    b, x, tmp = similar(D.source), similar(D.solution), similar(D.work)
    handle = BridgeFermionAPI.create_solver(s.context, g, s.fermion, s.csw,
        something(s.mass, s.kappa), collect(s.boundary), s.maxiter, s.tolerance, s.options, s.chiral)
    solver = BridgeSolver(s.context, handle, s.fermion, s.csw, s.kappa, s.mass,
                          s.method, s.maxiter, s.tolerance, s.boundary, s.options, s.chiral, 0)
    return _bridge_operator(solver, b, x, tmp, D.device_transfer)
end

function (D::BridgeDiracOperator)(U)
    bridge_handle(D.solver)
    return to_bridge_native(U, D.solver.context) do links
        D(links)
    end
end

function Dirac_operators._bridge_dirac_operator(U, x, p; normal=false)
    ctx = get(p, "context", nothing)
    ctx isa BridgeContext || throw(ArgumentError("supply an explicit BridgeContext as context"))
    x isa Union{_JuliaSpinor,BridgeNativeFermion} ||
        throw(ArgumentError("expected a Wilson, staggered or wall spinor"))
    name = p["Dirac_operator"]
    family = if name == "WilsonClover" || (name == "Wilson" && get(p, "hasclover", false))
        :Clover
    elseif name in ("Domainwall","MobiusDomainwall","GeneralizedDomainwall","Overlap")
        Symbol(name)
    elseif name == "Wilson"
        :Wilson
    elseif name == "staggered"
        :Staggered
    else
        throw(ArgumentError("unsupported Bridge++ family $name"))
    end
    get(p, "r", 1) == get(p, "factor", 1) == 1 && !get(p, "Donly", false) ||
        throw(ArgumentError("Bridge++ requires the full operator with r=factor=1"))
    haskey(p, "eps_CG") && !haskey(p, "tolerance") &&
        throw(ArgumentError("set a relative tolerance for Bridge++ instead of eps_CG"))
    method = get(p, "solver", get(p, "method_CG", normal && !_iswall(family) ? :CG : :BiCGStab))
    index = findfirst(m -> lowercase(string(m)) == lowercase(string(method)), BridgeFermionAPI.solver_methods)
    isnothing(index) && throw(ArgumentError("unsupported Bridge++ solver $method"))
    solver = BridgeFermionAPI.solver_methods[index]
    field_bc = x isa _WallLattice ? x.f.phases[1:4] : x isa Union{WilsonFermion_4D_MPILattice,StaggeredFermion_4D_MPILattice} ?
               x.f.phases : (1, 1, 1, -1)
    extra = if _iswall(family)
        (:M, :b, :c, :bs, :cs, :as, :L5)
    elseif family === :Overlap
        (:M, :lower_bound, :upper_bound, :sign_maxiter, :sign_tolerance, :number_of_poles)
    else
        ()
    end
    options = (; (key => p[string(key)] for key in
        (:preconditioner, :inner_solver, :inner_precision, :inner_maxiter,
         :inner_tolerance, :krylov_dim, extra...) if haskey(p, string(key)))...)
    uses_mass = _iswall(family) || family in (:Staggered,:Overlap)
    D = BridgeDiracOperator(U, ctx; fermion=family, solver,
        device_transfer=get(p, "device_transfer", false),
        mass=uses_mass ? p["mass"] : nothing,
        kappa=uses_mass ? nothing : get(p, "κ", get(p, "kappa", nothing)),
        csw=family === :Clover ? get(p, "cSW", get(p, "csw", 1.5612)) : 0.0,
        maxiter=get(p, "maxiter", get(p, "MaxCGstep", 1000)),
        tolerance=get(p, "tolerance", 1e-12),
        boundary=get(p, "boundarycondition", field_bc), options...)
    try
        _check_bridge_spinor(D, x)
    catch
        close(D)
        rethrow()
    end
    return normal ? (_iswall(family) ? BridgeWallNormal(D,true) : BridgeNormal(D,true)) : D
end
