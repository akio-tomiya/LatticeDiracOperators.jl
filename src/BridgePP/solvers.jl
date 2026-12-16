import LinearAlgebra: mul!

export BridgeSolver, bridge_solvers, solve!, set_gauge!

"""
    bridge_solvers(ctx; fermion=:Wilson, system=:D)

Query solver configurations for the local lattice collectively. Use
`system=:DdagD` for the direct normal-equation CG solver.
"""
function bridge_solvers(ctx::BridgeContext; fermion=:Wilson, system=:D)
    system in (:D, :DdagD) || throw(ArgumentError("expected :D or :DdagD"))
    BridgeFermionAPI.require_fermions(ctx)
    configs = NamedTuple[]
    for method in BridgeFermionAPI.solver_methods
        (method === :CG) == (system === :DdagD) || continue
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

Use `fermion=:Clover` with `csw` for Wilson-Clover or `fermion=:Staggered`
with `mass` in place of `kappa`. Choose `solver=:CG` for D†D and use
`bridge_solvers(ctx; fermion, system=:D)` for solves of D. Select `preconditioner=:EvenOdd`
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
    csw::Float64
    kappa::Union{Nothing,Float64}
    mass::Union{Nothing,Float64}
    const method::Symbol
    maxiter::Int
    tolerance::Float64
    boundary::NTuple{4,Cint}
end

function BridgeSolver(gauge::BridgeNativeGaugefield; kappa=nothing, mass=nothing, fermion=:Wilson, csw=0.0,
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
    staggered = fermion === :Staggered
    parameter = staggered ? mass : kappa
    valid = !isnothing(parameter) && isnothing(staggered ? kappa : mass) && isopen(gauge) && BridgeFermionAPI.fermion_id(fermion) >= 0 && length(boundary) == 4 &&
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
    handle = BridgeFermionAPI.create_solver(ctx, gauge.handle, fermion, csw, something(parameter, 0.0), bc, maxiter, tolerance, opts)
    return BridgeSolver(ctx, handle, fermion, Float64(csw),
                        staggered ? nothing : Float64(kappa), staggered ? Float64(mass) : nothing,
                        solver, Int(maxiter), Float64(tolerance), Tuple(bc))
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
    setfield!(s, :handle, Ptr{Cvoid}(C_NULL))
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

function _solver_buffers(s, x::BridgeNativeFermion{F}, b::BridgeNativeFermion{F}) where {F}
    (F === :Staggered) == (s.fermion === :Staggered) || throw(DimensionMismatch("wrong spinor family"))
    x === b && throw(ArgumentError("native spinors must be distinct"))
    return _solver_field(s, x), _solver_field(s, b)
end

function _solver_buffers(s, x::_StandardSpinor, b::_StandardSpinor)
    x.NG == b.NG == (s.fermion === :Staggered ? 1 : 4) || throw(DimensionMismatch("wrong spinor family"))
    return BridgePP.checked_buffer(s.context, x), BridgePP.checked_buffer(s.context, b)
end

const _BridgeSpinor = Union{BridgeNativeFermion,_StandardSpinor}

function mul!(x::_BridgeSpinor, s::BridgeSolver, b::_BridgeSpinor)
    dst, src = _solver_buffers(s, x, b)
    GC.@preserve x b BridgeFermionAPI.apply_operator!(s.context, bridge_handle(s), dst, src)
    return x
end

"""
    solve!(x, solver::BridgeSolver, b)

Solve D†D x = b for `:CG`, or D x = b otherwise, in standard or native storage. Return `converged`, `residual`
(the full relative residual) and a method-specific `nconv`.
Check `converged` before using x. CPU GMRES and BiCGStab(L) limit outer cycles.
On standard CPU, Bridge++ 2.1.3 exits the process on iteration exhaustion
before this function can return a result.
"""
function solve!(x::_BridgeSpinor, s::BridgeSolver, b::_BridgeSpinor)
    dst, src = _solver_buffers(s, x, b)
    return GC.@preserve x b BridgeFermionAPI.solve_system!(s.context, bridge_handle(s), dst, src)
end

# Changing one Julia field directly would silently detach it from the C handle.
Base.setproperty!(::BridgeSolver, ::Symbol, value) =
    throw(ArgumentError("use set_parameters! or set_solver_parameters! to update Bridge++"))

function _bridge_reconfigure!(s, kappa, mass, csw, boundary, maxiter, tolerance)
    staggered = s.fermion === :Staggered
    parameter = staggered ? mass : kappa
    valid = !isnothing(parameter) && isnothing(staggered ? kappa : mass) &&
            length(boundary) == 4 && all(x -> x == 1 || x == -1, boundary)
    bc = valid ? Cint[boundary...] : zeros(Cint, 4)
    value = Float64(something(parameter, 0.0))
    csw, tolerance = Float64(csw), Float64(tolerance)
    handle = BridgeFermionAPI.set_parameters!(s.context, bridge_handle(s), value,
                                              csw, bc, maxiter, tolerance)
    setfield!(s, :handle, handle)
    setfield!(s, staggered ? :mass : :kappa, value)
    setfield!(s, :csw, csw)
    setfield!(s, :boundary, Tuple(bc))
    setfield!(s, :maxiter, Int(maxiter))
    setfield!(s, :tolerance, tolerance)
    return s
end

"""
    set_parameters!(D; mass, kappa, csw, boundary)

Change the supplied physical parameters of a BridgeDiracOperator or BridgeSolver
collectively. Keep the current gauge and solver options. Reacquire raw handles
after any change. An HMC action still requires a matching Julia operator.
"""
function set_parameters!(s::BridgeSolver; mass=s.mass, kappa=s.kappa, csw=s.csw,
                         boundary=s.boundary)
    return _bridge_reconfigure!(s, kappa, mass, csw, boundary, s.maxiter, s.tolerance)
end

"""Change the outer tolerance or iteration limit on every rank, preserving the method."""
function set_solver_parameters!(s::BridgeSolver; maxiter=s.maxiter, tolerance=s.tolerance)
    return _bridge_reconfigure!(s, s.kappa, s.mass, s.csw, s.boundary, maxiter, tolerance)
end
