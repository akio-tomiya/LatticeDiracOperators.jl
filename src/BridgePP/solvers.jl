import LinearAlgebra: mul!

export BridgeSolver, bridge_solvers, solve!, set_gauge!

"""Collectively query the solver configurations for the selected operator and local lattice."""
function bridge_solvers(ctx::BridgeContext; fermion=:Wilson)
    BridgeFermionAPI.require_fermions(ctx)
    configs = NamedTuple[]
    for method in BridgeFermionAPI.solver_methods
        for (p, inner) in ((:none, nothing), (:EvenOdd, nothing),
                           (:MixedPrecision, :BiCGStab), (:MixedPrecision, :CGNR))
            BridgeFermionAPI.solver_supported(ctx, fermion, method, p, inner) || continue
            push!(configs, (; solver=method, preconditioner=p, inner_solver=inner))
        end
    end
    return configs
end

"""
    BridgeSolver(gauge; kappa, fermion=:Wilson, csw=0.0, solver=:BiCGStab, maxiter=1000,
                 tolerance=1e-12, boundary=(1,1,1,-1), preconditioner=:none, ...)

Use `fermion=:Clover` with `csw` for Wilson-Clover. Select `preconditioner=:EvenOdd`
for a Schur complement solve with full-field reconstruction.
Own a solver and a copy of a native gauge field. Use the same settings on
all ranks. Call `close` before closing the context, or use the do-block form.
For `:FBiCGStab` specify `preconditioner=:MixedPrecision`. The default inner
solve uses Float32 BiCGStab with tolerance 1e-4 and at most 100 iterations.

!!! warning
    Standard CPU solvers in Bridge++ 2.1.3 terminate the calling process on
    iteration exhaustion. Julia cannot catch this exit. An MPI job may also stop.
"""
mutable struct BridgeSolver{C}
    context::C
    handle::Ptr{Cvoid}
    const fermion::Symbol
    const csw::Float64
    const kappa::Float64
    const tolerance::Float64
    const boundary::NTuple{4,Cint}
end

function BridgeSolver(gauge::BridgeNativeGaugefield; kappa, fermion=:Wilson, csw=0.0,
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
    valid = isopen(gauge) && BridgeFermionAPI.fermion_id(fermion) >= 0 && length(boundary) == 4 &&
            all(x -> x == 1 || x == -1, boundary) &&
            (basis || isnothing(krylov_dim)) &&
            (mixed ? something(inner_precision, Float32) === Float32 :
                preconditioner in (:none, :EvenOdd) && all(isnothing,
                    (inner_solver, inner_precision, inner_tolerance, inner_maxiter)))
    # Submit an invalid method collectively so a bad option on one rank cannot
    # strand the other ranks inside the constructor.
    opts = BridgeFermionAPI.SolverOptions(valid ? BridgeFermionAPI.method_id(solver) : -1,
        BridgeFermionAPI.preconditioner_id(preconditioner),
        BridgeFermionAPI.method_id(inner), BridgeFermionAPI.count_arg(something(inner_maxiter, mixed ? 100 : 0)),
        something(inner_tolerance, mixed ? 1e-4 : 0.0), BridgeFermionAPI.count_arg(dim))
    bc = valid ? Cint[boundary...] : zeros(Cint, 4)
    handle = BridgeFermionAPI.create_solver(ctx, gauge.handle, fermion, csw, kappa, bc, maxiter, tolerance, opts)
    return BridgeSolver(ctx, handle, fermion, Float64(csw), Float64(kappa), Float64(tolerance), Tuple(bc))
end

function BridgeSolver(f::Function, g::BridgeNativeGaugefield; kwargs...)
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
    BridgeFermionAPI.destroy_solver(s.context, s.handle)
    s.handle = C_NULL
    return nothing
end

function _solver_field(s, field)
    field.context === s.context || throw(ArgumentError("different Bridge++ contexts"))
    return bridge_handle(field)
end

"""Refresh the solver's gauge copy, including the single precision operator if present."""
function set_gauge!(s::BridgeSolver, g::BridgeNativeGaugefield)
    BridgeFermionAPI.set_solver_gauge!(s.context, bridge_handle(s), _solver_field(s, g))
    return s
end

function _solver_buffers(s, x::BridgeNativeFermion{:Wilson}, b::BridgeNativeFermion{:Wilson})
    x === b && throw(ArgumentError("native spinors must be distinct"))
    return _solver_field(s, x), _solver_field(s, b)
end

function _solver_buffers(s, x::WilsonFermion_4D_Bridge, b::WilsonFermion_4D_Bridge)
    return BridgePP.checked_buffer(s.context, x), BridgePP.checked_buffer(s.context, b)
end

const _BridgeSpinor = Union{BridgeNativeFermion{:Wilson},WilsonFermion_4D_Bridge}

function mul!(x::_BridgeSpinor, s::BridgeSolver, b::_BridgeSpinor)
    dst, src = _solver_buffers(s, x, b)
    GC.@preserve x b BridgeFermionAPI.apply_operator!(s.context, bridge_handle(s), dst, src)
    return x
end

"""
    solve!(x, solver::BridgeSolver, b)

Solve D x = b in standard or native storage. Return `converged`, `residual`
(the full relative residual) and a method-specific `nconv`.
Check `converged` before using x. CPU GMRES and BiCGStab(L) limit outer cycles.
On standard CPU, Bridge++ 2.1.3 exits the process on iteration exhaustion
before this function can return a result.
"""
function solve!(x::_BridgeSpinor, s::BridgeSolver, b::_BridgeSpinor)
    dst, src = _solver_buffers(s, x, b)
    return GC.@preserve x b BridgeFermionAPI.solve_system!(s.context, bridge_handle(s), dst, src)
end
