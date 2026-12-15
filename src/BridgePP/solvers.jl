import LinearAlgebra: mul!
import Gaugefields: BridgePP, bridge_handle

export BridgeSolver, bridge_solvers, solve!, set_gauge!

"""Return the available Wilson solver configurations for this library and local lattice."""
function bridge_solvers(ctx::BridgeContext)
    configs = NamedTuple[]
    for method in BridgePP.solver_methods
        for inner in (nothing, :BiCGStab, :CGNR)
            mixed = inner !== nothing
            BridgePP.solver_supported(ctx, method, inner) || continue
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
    const kappa::Float64
    const tolerance::Float64
    const boundary::NTuple{4,Cint}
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
    opts = BridgePP.SolverOptions(valid ? BridgePP.method_id(solver) : -1, mixed,
        BridgePP.method_id(inner), BridgePP.count_arg(something(inner_maxiter, mixed ? 100 : 0)),
        something(inner_tolerance, mixed ? 1e-4 : 0.0), BridgePP.count_arg(dim))
    bc = valid ? Cint[boundary...] : zeros(Cint, 4)
    handle = BridgePP.create_solver(ctx, gauge.handle, kappa, bc, maxiter, tolerance, opts)
    return BridgeSolver(ctx, handle, Float64(kappa), Float64(tolerance), Tuple(bc))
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
    BridgePP.destroy_solver(s.context, s.handle)
    s.handle = C_NULL
    return nothing
end

function _solver_field(s, field)
    field.context === s.context || throw(ArgumentError("different Bridge++ contexts"))
    return bridge_handle(field)
end

"""Refresh the solver's gauge copy, including the single precision operator if present."""
function set_gauge!(s::BridgeSolver, g::BridgeNativeField{:gauge})
    BridgePP.set_solver_gauge!(s.context, bridge_handle(s), _solver_field(s, g))
    return s
end

function _solver_buffers(s, x::BridgeNativeField{:spinor}, b::BridgeNativeField{:spinor})
    x === b && throw(ArgumentError("native spinors must be distinct"))
    return _solver_field(s, x), _solver_field(s, b)
end

function _solver_buffers(s, x::WilsonFermion_4D_Bridge, b::WilsonFermion_4D_Bridge)
    return BridgePP.checked_buffer(s.context, x, :spinor), BridgePP.checked_buffer(s.context, b, :spinor)
end

const _BridgeSpinor = Union{BridgeNativeField{:spinor},WilsonFermion_4D_Bridge}

function mul!(x::_BridgeSpinor, s::BridgeSolver, b::_BridgeSpinor)
    dst, src = _solver_buffers(s, x, b)
    GC.@preserve x b BridgePP.apply_operator!(s.context, bridge_handle(s), dst, src)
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
    return GC.@preserve x b BridgePP.solve_system!(s.context, bridge_handle(s), dst, src)
end
