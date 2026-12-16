export BridgeDiracOperator

"""
    BridgeDiracOperator(U, ctx::BridgeContext; kappa, kwargs...)
    BridgeDiracOperator(g::BridgeNativeGaugefield; kappa, kwargs...)

Create a Wilson, Wilson-Clover or Staggered operator with a private copy of the links and the options
of [`BridgeSolver`](@ref). Use `set_gauge!(D, U)` after updating the links.
`D'` and `DdagD_operator(D)` borrow the solver and its work buffers.
For Staggered pass `fermion=:Staggered, mass=...` instead of `kappa`.
For direct CG pass `solver=:CG` and solve with `solve_DinvX!(x, D' * D, b)`.
Use one operator per simultaneous call. Close D before closing ctx.
Standard CPU solvers in Bridge++ 2.1.3 can terminate Julia on nonconvergence.
"""
struct BridgeDiracOperator{S,F} <: Dirac_operator{4}
    solver::S
    source::F
    solution::F
    work::F
end

function BridgeDiracOperator(U, ctx::BridgeContext; kwargs...)
    return to_bridge_native(U, ctx) do links
        BridgeDiracOperator(links; kwargs...)
    end
end

function BridgeDiracOperator(links::BridgeNativeGaugefield; kwargs...)
    ctx = links.context
    ns = get(kwargs, :fermion, :Wilson) === :Staggered ? 1 : 4
    b = bridge_fermion(Array{ComplexF64}(undef, 3, ns, ctx.PN...); ctx.PEs, ctx.comm)
    x, tmp = similar(b), similar(b)
    return BridgeDiracOperator(BridgeSolver(links; kwargs...), b, x, tmp)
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
end

const _BridgeOperator = Union{BridgeDiracOperator,BridgeAdjoint,BridgeNormal}
const _JuliaSpinor{NC} = Union{Dirac_operators.WilsonFermion_4D{NC},StaggeredFermion_4D_MPILattice{NC},StaggeredFermion_4D_Bridge{NC}}

_bridge_parent(D::BridgeDiracOperator) = D
_bridge_parent(A::BridgeAdjoint) = A.parent
_bridge_parent(A::BridgeNormal) = A.dirac

Base.adjoint(D::BridgeDiracOperator) = BridgeAdjoint(D)
Base.adjoint(A::BridgeNormal) = A
DdagD_operator(D::BridgeDiracOperator) = BridgeNormal(D)
function Base.:*(A::BridgeAdjoint, D::BridgeDiracOperator)
    A.parent === D || throw(ArgumentError("D' * D requires the same BridgeDiracOperator"))
    return DdagD_operator(D)
end

Base.isopen(A::_BridgeOperator) = isopen(_bridge_parent(A).solver)
Base.close(D::BridgeDiracOperator) = close(D.solver)
function Base.size(D::BridgeDiracOperator)
    n = 3 * D.source.NG * prod(D.solver.context.PN .* D.solver.context.PEs)
    return (n, n)
end
Base.size(A::BridgeAdjoint) = size(A.parent)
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

function _bridge_prepare!(D, x, b)
    bridge_handle(D.solver)
    for field in (x, b)
        Dirac_operators._check_spinor(D.source, field)
        if field isa Union{WilsonFermion_4D_MPILattice,StaggeredFermion_4D_MPILattice}
            all(D.solver.boundary .== field.f.phases) ||
                throw(ArgumentError("Fermion boundary signs differ from the Bridge++ solver"))
        end
    end
    substitute_fermion!(D.source, b)
end

# The standard-buffer C API supports aliasing. Only private buffers are mutated.
_bridge_apply!(out, D::BridgeDiracOperator, b) = mul!(out, D.solver, b)
function _bridge_apply!(out, A::Union{BridgeAdjoint,BridgeNormal}, b)
    solver = _bridge_parent(A).solver
    dst, src = _solver_buffers(solver, out, b)
    name = A isa BridgeNormal ? :bridge_apply_normal : :bridge_apply_adjoint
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
        solver.context, bridge_handle(solver), dst, src, :bridge_solve_adjoint)
    r.converged || error("Bridge++ adjoint inversion failed: $r")
    return r
end
_bridge_solve!(out, A::BridgeAdjoint, b) = _bridge_adjoint_solve!(out, A.parent.solver, b)

function _bridge_solve!(out, A::BridgeNormal, b)
    D = A.dirac
    D.solver.method === :CG && return _bridge_checked_solve!(out, D, b)
    w = D.work
    substitute_fermion!(w, b)
    norm2(v) = Gaugefields.Communication.allreduce_sum(
        sum(abs2, bridge_buffer(v)), D.solver.context.comm)
    b2 = norm2(b)
    if iszero(b2)
        clear_fermion!(out)
        return (; converged=true, residual=0.0, nconv=0)
    end
    # Compose the two upstream solves once and verify the full product.
    first = _bridge_solve!(w, D', w)
    second = _bridge_solve!(out, D, w)
    _bridge_apply!(w, A, out)
    bridge_buffer(w) .-= bridge_buffer(b)
    residual = sqrt(norm2(w) / b2)
    residual <= D.solver.tolerance ||
        error("Bridge++ D†D inversion failed with relative residual $residual")
    return (; converged=true, residual, nconv=first.nconv + second.nconv)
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
        _bridge_prepare!(D, y, x)
        _bridge_apply!(D.solution, A, D.source)
        substitute_fermion!(y, D.solution)
        return y
    end
    @eval function solve_DinvX!(x::_JuliaSpinor{NC}, A::$Op, b::_JuliaSpinor{NC}) where {NC}
        D = _bridge_parent(A)
        _bridge_prepare!(D, x, b)
        result = _bridge_solve!(D.solution, A, D.source)
        substitute_fermion!(x, D.solution)
        return result
    end
end

function solve_DinvX!(x::BridgeNativeFermion, A::BridgeNormal, b::BridgeNativeFermion)
    A.dirac.solver.method === :CG || throw(ArgumentError("native normal solves require solver=:CG"))
    return _bridge_checked_solve!(x, A.dirac, b)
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
A failed residual check raises an error before copying that solution.
On standard CPU, Bridge++ 2.1.3 exits the process on iteration exhaustion.
"""
function solve_DinvX!(xs::AbstractVector{<:_JuliaSpinor}, A::_BridgeOperator,
                      bs::AbstractVector{<:_JuliaSpinor})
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
