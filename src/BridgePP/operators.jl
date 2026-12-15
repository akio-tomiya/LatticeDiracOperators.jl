export BridgeDiracOperator

"""
    BridgeDiracOperator(U, ctx::BridgeContext; kappa, kwargs...)
    BridgeDiracOperator(g::BridgeNativeGaugefield; kappa, kwargs...)

Create a Wilson or Wilson-Clover operator with a private copy of the links and the options
of [`BridgeSolver`](@ref). Use `set_gauge!(D, U)` after updating the links.
`D'` and `DdagD_operator(D)` borrow the solver and its work buffers.
Use one operator per simultaneous call. Close D before closing ctx.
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
    b = bridge_fermion(Array{ComplexF64}(undef, 3, 4, ctx.PN...); ctx.PEs, ctx.comm)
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
const _WilsonSpinor = Dirac_operators.WilsonFermion_4D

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
    n = 12 * prod(D.solver.context.PN .* D.solver.context.PEs)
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

function _bridge_gamma5!(b)
    @views bridge_buffer(b)[:, 1:2, :, :, :, :] .*= -1
    return b
end

function _bridge_prepare!(D, x, b)
    bridge_handle(D.solver)
    for field in (x, b)
        Dirac_operators._check_spinor(D.source, field)
        if field isa WilsonFermion_4D_MPILattice
            all(D.solver.boundary .== field.f.phases) ||
                throw(ArgumentError("Wilson boundary signs differ from the Bridge++ solver"))
        end
    end
    substitute_fermion!(D.source, b)
end

# The standard-buffer C API supports aliasing. Only private buffers are mutated.
_bridge_apply!(out, D::BridgeDiracOperator, b) = mul!(out, D.solver, b)
function _bridge_apply!(out, A::BridgeAdjoint, b)
    mul!(out, A.parent.solver, _bridge_gamma5!(b))
    return _bridge_gamma5!(out)
end
function _bridge_apply!(out, A::BridgeNormal, b)
    _bridge_apply!(out, A.dirac, b)
    return _bridge_apply!(out, A.dirac', out)
end

function _bridge_solve!(out, D::BridgeDiracOperator, b)
    r = solve!(out, D.solver, b)
    r.converged || error("Bridge++ $(D.solver.fermion) inversion failed: $r")
    return r
end
function _bridge_solve!(out, A::BridgeAdjoint, b)
    r = _bridge_solve!(out, A.parent, _bridge_gamma5!(b))
    _bridge_gamma5!(out)
    return r
end

function _bridge_solve!(out, A::BridgeNormal, b)
    D = A.dirac
    w = D.work
    substitute_fermion!(w, b)
    norm2(v) = Gaugefields.Communication.allreduce_sum(
        sum(abs2, bridge_buffer(v)), D.solver.context.comm)
    b2 = norm2(b)
    if iszero(b2)
        clear_fermion!(out)
        return (; converged=true, residual=0.0, nconv=0)
    end
    nconv = 0
    # Apply the inverse to b, then to the residual if the two individual
    # tolerances do not suffice for the product. Keep b for the true residual.
    for pass in 1:2
        nconv += _bridge_solve!(w, D', w).nconv
        nconv += _bridge_solve!(w, D, w).nconv
        if pass == 1
            substitute_fermion!(out, w)
        else
            bridge_buffer(out) .+= bridge_buffer(w)
        end
        _bridge_apply!(w, A, out)
        bridge_buffer(w) .= bridge_buffer(b) .- bridge_buffer(w)
        residual = sqrt(norm2(w) / b2)
        residual <= D.solver.tolerance && return (; converged=true, residual, nconv)
        pass == 2 && error("Bridge++ D†D inversion failed with relative residual $residual")
    end
end

# The native C path bypasses the Julia spinor staging buffers.
mul!(y::BridgeNativeFermion{:Wilson}, D::BridgeDiracOperator, x::BridgeNativeFermion{:Wilson}) =
    mul!(y, D.solver, x)
solve_DinvX!(x::BridgeNativeFermion{:Wilson}, D::BridgeDiracOperator, b::BridgeNativeFermion{:Wilson}) =
    _bridge_solve!(x, D, b)

# Specialize each operator separately to take precedence over the existing
# generic Dirac, adjoint and normal-equation methods.
for Op in (BridgeDiracOperator, BridgeAdjoint, BridgeNormal)
    @eval function mul!(y::_WilsonSpinor{NC}, A::$Op, x::_WilsonSpinor{NC}) where {NC}
        D = _bridge_parent(A)
        _bridge_prepare!(D, y, x)
        _bridge_apply!(D.solution, A, D.source)
        substitute_fermion!(y, D.solution)
        return y
    end
    @eval function solve_DinvX!(x::_WilsonSpinor{NC}, A::$Op, b::_WilsonSpinor{NC}) where {NC}
        D = _bridge_parent(A)
        _bridge_prepare!(D, x, b)
        result = _bridge_solve!(D.solution, A, D.source)
        substitute_fermion!(x, D.solution)
        return result
    end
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

Solve one system per Wilson source, in order, using the same Bridge++ solver.
A can be D, D' or DdagD_operator(D). Use independent output buffers, with
the same number of sources on every rank. Returns one result per source.
A failed inversion raises an error before copying that solution.
"""
function solve_DinvX!(xs::AbstractVector{<:_WilsonSpinor}, A::_BridgeOperator,
                      bs::AbstractVector{<:_WilsonSpinor})
    return _bridge_batch(solve_DinvX!, xs, A, bs, _bridge_parent(A).solver)
end

function solve!(xs::AbstractVector{<:_BridgeSpinor}, s::BridgeSolver,
                bs::AbstractVector{<:_BridgeSpinor})
    return _bridge_batch(solve!, xs, s, bs, s)
end
