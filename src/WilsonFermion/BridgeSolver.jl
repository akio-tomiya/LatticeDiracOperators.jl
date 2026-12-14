import LinearAlgebra: mul!
import Gaugefields: bridge_handle, _bridge_symbol, _bridge_status, _checked_buffer

export BridgeSolver, bridge_solvers, solve!, set_gauge!

# Match BridgeMethod and BridgeSolverOptions in bridge_c.h.
const _bridge_methods = (:BiCGStab, :CGNR, :CGNE, :GMRES, :BiCGStab_L,
                         :BiCGStab_DS_L, :BiCGStab_IDS_L, :BiCGStab_real, :FBiCGStab)
_bridge_method(name) = Cint(something(findfirst(isequal(name), _bridge_methods), 0) - 1)
_bridge_count(n) = n isa Integer && 0 <= n <= typemax(Cint) ? Cint(n) : Cint(-1)

struct _BridgeSolverOptions
    method::Cint
    preconditioner::Cint
    inner_method::Cint
    inner_max_iterations::Cint
    inner_tolerance::Cdouble
    krylov_dim::Cint
end

"""Return the available Wilson solver configurations for this library and local lattice."""
function bridge_solvers(ctx::BridgeContext)
    supported = _bridge_symbol(ctx, :bridge_solver_supported)
    configs = NamedTuple[]
    for method in _bridge_methods
        for inner in (nothing, :BiCGStab, :CGNR)
            mixed = inner !== nothing
            ok = ccall(supported, Cint, (Cint, Cint, Cint), _bridge_method(method),
                       mixed, mixed ? _bridge_method(inner) : 0)
            iszero(ok) && continue
            push!(configs, (; solver=method, preconditioner=mixed ? :MixedPrecision : :none,
                              inner_solver=inner))
        end
    end
    return configs
end

"""
    BridgeSolver(gauge; kappa, fermion=:Wilson, solver=:BiCGStab, maxiter=1000,
                 tolerance=1e-12, boundary=(1,1,1,-1), preconditioner=:none, ...)

Own a Wilson solver and a copy of a native gauge field. Use the same settings on
all ranks. Call `close` before closing the context, or use the do-block form.
For `:FBiCGStab` specify `preconditioner=:MixedPrecision`. The default inner
solve uses Float32 BiCGStab with tolerance 1e-4 and at most 100 iterations.
"""
mutable struct BridgeSolver{C}
    context::C
    handle::Ptr{Cvoid}
end

function BridgeSolver(gauge::BridgeNativeField{:gauge}; kappa, fermion=:Wilson,
                      solver=:BiCGStab, maxiter=1000, tolerance=1e-12,
                      boundary=(1, 1, 1, -1), preconditioner=:none,
                      inner_solver=nothing, inner_precision=nothing,
                      inner_maxiter=nothing, inner_tolerance=nothing,
                      krylov_dim=nothing)
    ctx = gauge.context
    mixed = preconditioner === :MixedPrecision
    basis = solver in (:GMRES, :BiCGStab_L, :BiCGStab_DS_L, :BiCGStab_IDS_L)
    dim = something(krylov_dim, solver === :GMRES ? 16 : basis ? 2 : 0)
    inner = something(inner_solver, :BiCGStab)
    valid = isopen(gauge) && fermion === :Wilson && length(boundary) == 4 &&
            all(x -> x == 1 || x == -1, boundary) &&
            (basis || isnothing(krylov_dim)) &&
            (mixed ? something(inner_precision, Float32) === Float32 :
                preconditioner === :none && all(isnothing,
                    (inner_solver, inner_precision, inner_tolerance, inner_maxiter)))
    # Submit an invalid method collectively so a bad option on one rank cannot
    # strand the other ranks inside the constructor.
    opts = _BridgeSolverOptions(valid ? _bridge_method(solver) : -1, mixed,
        _bridge_method(inner), _bridge_count(something(inner_maxiter, mixed ? 100 : 0)),
        something(inner_tolerance, mixed ? 1e-4 : 0.0), _bridge_count(dim))
    bc = valid ? Cint[boundary...] : zeros(Cint, 4)
    out = Ref{Ptr{Cvoid}}(C_NULL)
    rc = ccall(_bridge_symbol(ctx, :bridge_solver_create_native_ex), Cint,
        (Ref{Ptr{Cvoid}}, Ptr{Cvoid}, Cdouble, Ptr{Cint}, Cint, Cdouble, Ref{_BridgeSolverOptions}),
        out, gauge.handle, kappa, bc, _bridge_count(maxiter), tolerance, opts)
    rc == 1 && throw(ArgumentError("invalid or inconsistent Wilson solver settings or gauge on at least one rank. Check bridge_solvers(ctx)"))
    _bridge_status(rc, :bridge_solver_create_native_ex)
    ctx.fields += 1
    return BridgeSolver(ctx, out[])
end

function BridgeSolver(f::Function, g::BridgeNativeField{:gauge}; kwargs...)
    s = BridgeSolver(g; kwargs...)
    try
        return f(s)
    finally
        close(s)
    end
end

Base.isopen(s::BridgeSolver) = s.handle != C_NULL
Base.deepcopy_internal(::BridgeSolver, ::IdDict) =
    throw(ArgumentError("Bridge++ solvers cannot be duplicated by deepcopy"))

function bridge_handle(s::BridgeSolver)
    isopen(s) || throw(ArgumentError("closed Bridge++ solver"))
    return s.handle
end

function Base.close(s::BridgeSolver)
    isopen(s) || return
    rc = ccall(_bridge_symbol(s.context, :bridge_solver_destroy), Cint, (Ptr{Cvoid},), s.handle)
    _bridge_status(rc, :bridge_solver_destroy)
    s.handle = C_NULL
    s.context.fields -= 1
    return nothing
end

function _solver_field(s, field)
    field.context === s.context || throw(ArgumentError("different Bridge++ contexts"))
    return bridge_handle(field)
end

"""Refresh the solver's gauge copy, including the single precision operator if present."""
function set_gauge!(s::BridgeSolver, g::BridgeNativeField{:gauge})
    rc = ccall(_bridge_symbol(s.context, :bridge_solver_set_gauge_native), Cint,
               (Ptr{Cvoid}, Ptr{Cvoid}), bridge_handle(s), _solver_field(s, g))
    _bridge_status(rc, :bridge_solver_set_gauge_native)
    return s
end

function _solver_buffers(s, x::BridgeNativeField{:spinor}, b::BridgeNativeField{:spinor})
    x === b && throw(ArgumentError("native spinors must be distinct"))
    return _solver_field(s, x), _solver_field(s, b)
end

function _solver_buffers(s, x::WilsonFermion_4D_Bridge, b::WilsonFermion_4D_Bridge)
    return _checked_buffer(s.context, x, :spinor), _checked_buffer(s.context, b, :spinor)
end

const _BridgeSpinor = Union{BridgeNativeField{:spinor},WilsonFermion_4D_Bridge}

function mul!(x::_BridgeSpinor, s::BridgeSolver, b::_BridgeSpinor)
    dst, src = _solver_buffers(s, x, b)
    name = x isa BridgeNativeField ? :bridge_apply_native : :bridge_apply
    rc = GC.@preserve x b ccall(_bridge_symbol(s.context, name), Cint,
        (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}), bridge_handle(s), dst, src)
    _bridge_status(rc, name)
    return x
end

"""
    solve!(x, solver::BridgeSolver, b)

Solve D x = b in standard or native storage. Return `converged`, `residual`
(the relative Wilson residual) and Bridge++'s method-specific `nconv`.
On iteration exhaustion, x holds the last iterate.
"""
function solve!(x::_BridgeSpinor, s::BridgeSolver, b::_BridgeSpinor)
    dst, src = _solver_buffers(s, x, b)
    name = x isa BridgeNativeField ? :bridge_solve_native : :bridge_solve
    residual, nconv = Ref{Cdouble}(), Ref{Cint}()
    rc = GC.@preserve x b ccall(_bridge_symbol(s.context, name), Cint,
        (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ref{Cdouble}, Ref{Cint}),
        bridge_handle(s), dst, src, residual, nconv)
    rc == 3 || _bridge_status(rc, name)
    return (; converged=iszero(rc), residual=residual[], nconv=Int(nconv[]))
end
