module BridgeFermionAPI
import Gaugefields.BridgePP: symbol, check_status, require_api

require_fermions(ctx) = require_api(ctx, :bridge_fermion_abi_version, 1,
                                    "LatticeDiracOperators libbridge_ldo.so")

function create_fermion(ctx, data)
    require_fermions(ctx)
    out = Ref{Ptr{Cvoid}}(C_NULL)
    name = size(data, 2) == 1 ? :bridge_staggered_create : :bridge_fermion_create
    rc = ccall(symbol(ctx, name), Cint,
        (Ref{Ptr{Cvoid}}, Ptr{ComplexF64}, Csize_t), out, data, sizeof(data))
    check_status(rc, name)
    ctx.handles += 1
    return out[]
end

function allocate_fermion(ctx, spins)
    require_fermions(ctx)
    out = Ref{Ptr{Cvoid}}(C_NULL)
    rc = ccall(symbol(ctx, :bridge_fermion_allocate), Cint,
        (Ref{Ptr{Cvoid}}, Cint), out, spins)
    check_status(rc, :bridge_fermion_allocate)
    ctx.handles += 1
    return out[]
end

function destroy_fermion(ctx, handle)
    rc = ccall(symbol(ctx, :bridge_fermion_destroy), Cint, (Ptr{Cvoid},), handle)
    check_status(rc, :bridge_fermion_destroy)
    ctx.handles -= 1
end

fermion_id(name) = name === :Staggered ? 2 : name === :Wilson ? 0 : name in (:Clover, :WilsonClover) ? 1 :
                   name === :Domainwall ? 3 : name === :MobiusDomainwall ? 4 : name === :Overlap ? 5 : name === :GeneralizedDomainwall ? 6 : -1
preconditioner_id(p) = p === :none ? 0 : p === :MixedPrecision ? 1 : p === :EvenOdd ? 2 : -1

# Match BridgeMethod and BridgeSolverOptions in bridge_fermion_c.h.
const solver_methods = (:BiCGStab, :CGNR, :CGNE, :GMRES, :BiCGStab_L,
                        :BiCGStab_DS_L, :BiCGStab_IDS_L, :BiCGStab_real, :FBiCGStab, :CG)
method_id(name) = Cint(something(findfirst(isequal(name), solver_methods), 0) - 1)
count_arg(n) = n isa Integer && 0 <= n <= typemax(Cint) ? Cint(n) : Cint(-1)

struct SolverOptions
    method::Cint
    preconditioner::Cint
    inner_method::Cint
    inner_max_iterations::Cint
    inner_tolerance::Cdouble
    krylov_dim::Cint
end

function solver_supported(ctx, fermion, method, preconditioner, inner)
    rc = ccall(symbol(ctx, :bridge_fermion_supported), Cint, (Cint, Cint, Cint, Cint),
               fermion_id(fermion), method_id(method), preconditioner_id(preconditioner), isnothing(inner) ? 0 : method_id(inner))
    return !iszero(rc)
end

struct CChiralOptions
    layers::Cint
    poles::Cint
    sign_maxiter::Cint
    height::Cdouble
    b::Cdouble
    c::Cdouble
    lower::Cdouble
    upper::Cdouble
    sign_tolerance::Cdouble
    bs::Ptr{Cdouble}
    cs::Ptr{Cdouble}
end

# Only construct pointers for the duration of a call. Solver copies and
# parameter updates keep immutable coefficient tuples.
struct ChiralOptions
    layers::Int
    poles::Int
    sign_maxiter::Int
    height::Float64
    b::Float64
    c::Float64
    lower::Float64
    upper::Float64
    sign_tolerance::Float64
    bs::Tuple
    cs::Tuple
end

function chiral_solver(ctx, gauge, handle, fermion, mass, bc, maxiter, tolerance, opts, ch)
    out = Ref(Ptr{Cvoid}(handle))
    bs, cs = collect(Float64,ch.bs), collect(Float64,ch.cs)
    config = CChiralOptions(ch.layers, ch.poles, ch.sign_maxiter, ch.height, ch.b, ch.c,
        ch.lower,ch.upper,ch.sign_tolerance, isempty(bs) ? C_NULL : pointer(bs),
        isempty(cs) ? C_NULL : pointer(cs))
    rc = GC.@preserve bs cs ccall(symbol(ctx, :bridge_chiral_solver), Cint,
        (Ref{Ptr{Cvoid}}, Ptr{Cvoid}, Cint, Cdouble, Ptr{Cint}, Cint, Cdouble,
         Ref{SolverOptions}, Ref{CChiralOptions}),
        out, gauge, fermion_id(fermion), mass, bc, count_arg(maxiter), tolerance, opts, config)
    rc == 1 && throw(ArgumentError("invalid or inconsistent Bridge++ wall or overlap parameters"))
    check_status(rc, :bridge_chiral_solver)
    handle == C_NULL && (ctx.handles += 1)
    return out[]
end

function create_solver(ctx, gauge, fermion, csw, kappa, bc, maxiter, tolerance, opts::SolverOptions, ch=nothing)
    require_fermions(ctx)
    isnothing(ch) || return chiral_solver(ctx, gauge, C_NULL, fermion, kappa, bc, maxiter, tolerance, opts, ch)
    out = Ref{Ptr{Cvoid}}(C_NULL)
    rc = ccall(symbol(ctx, :bridge_solver_create_fermion), Cint,
        (Ref{Ptr{Cvoid}}, Ptr{Cvoid}, Cint, Cdouble, Cdouble, Ptr{Cint}, Cint, Cdouble, Ref{SolverOptions}),
        out, gauge, fermion_id(fermion), csw, kappa, bc, count_arg(maxiter), tolerance, opts)
    rc == 1 && throw(ArgumentError("invalid or inconsistent fermion solver settings or gauge on at least one rank. Check bridge_solvers(ctx)"))
    check_status(rc, :bridge_solver_create_fermion)
    ctx.handles += 1
    return out[]
end

function destroy_solver(ctx, handle)
    rc = ccall(symbol(ctx, :bridge_solver_destroy), Cint, (Ptr{Cvoid},), handle)
    check_status(rc, :bridge_solver_destroy)
    ctx.handles -= 1
end

function set_solver_gauge!(ctx, solver, gauge)
    rc = ccall(symbol(ctx, :bridge_solver_set_gauge_native), Cint,
               (Ptr{Cvoid}, Ptr{Cvoid}), solver, gauge)
    check_status(rc, :bridge_solver_set_gauge_native)
end

function fermion_force!(ctx, solver, force, x; unprojected=false)
    name = unprojected ? :bridge_fermion_force_udiv : :bridge_fermion_force
    rc = ccall(symbol(ctx, name), Cint,
               (Ptr{Cvoid}, Ptr{ComplexF64}, Csize_t, Ptr{ComplexF64}), solver, force, sizeof(force), x)
    check_status(rc, name)
end

function apply_operator!(ctx, solver, dst, src, name=dst isa Ptr ? :bridge_apply_native : :bridge_apply)
    rc = ccall(symbol(ctx, name), Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}), solver, dst, src)
    check_status(rc, name)
end

function solve_system!(ctx, solver, dst, src, name=dst isa Ptr ? :bridge_solve_native : :bridge_solve)
    residual, nconv = Ref{Cdouble}(), Ref{Cint}()
    rc = ccall(symbol(ctx, name), Cint,
        (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ref{Cdouble}, Ref{Cint}),
        solver, dst, src, residual, nconv)
    rc == 3 || check_status(rc, name)
    return (; converged=iszero(rc), residual=residual[], nconv=Int(nconv[]))
end

function solve_factor!(ctx, solver, dst, src, adjoint)
    name = dst isa Ptr ? :bridge_solve_factor_native : :bridge_solve_factor
    residual, nconv = Ref{Cdouble}(), Ref{Cint}()
    rc = ccall(symbol(ctx, name), Cint,
        (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ref{Cdouble}, Ref{Cint}, Cint),
        solver, dst, src, residual, nconv, adjoint)
    rc == 3 && error("Bridge++ factor solve failed with relative residual $(residual[])")
    check_status(rc, name)
    return Int(nconv[])
end

function set_parameters!(ctx, handle, parameter, csw, bc, maxiter, tolerance)
    ptr = Ref(handle)
    rc = ccall(symbol(ctx, :bridge_solver_set_parameters), Cint,
        (Ref{Ptr{Cvoid}}, Cdouble, Cdouble, Ptr{Cint}, Cint, Cdouble),
        ptr, parameter, csw, bc, count_arg(maxiter), tolerance)
    rc == 1 && throw(ArgumentError("invalid or inconsistent Bridge++ parameters across ranks"))
    check_status(rc, :bridge_solver_set_parameters)
    return ptr[]
end

function sorted_coefficients(coeffs)
    n = coeffs.n
    a, b = coeffs.α, coeffs.β
    if length(a) != n || length(b) != n
        n = -1 # reject collectively before reading either input array
    elseif !issorted(b)
        order = sortperm(b)
        a, b = a[order], b[order]
    end
    return n, a, b
end

function rational!(ctx, handle, out, source, coeffs, force; unprojected=false)
    n, a, b = sorted_coefficients(coeffs)
    residual, nconv = Ref{Cdouble}(), Ref{Cint}()
    rc = if unprojected
        ccall(symbol(ctx, :bridge_staggered_rational_udiv), Cint,
            (Ptr{Cvoid}, Ptr{ComplexF64}, Csize_t, Ptr{ComplexF64}, Cint,
             Ptr{Cdouble}, Ptr{Cdouble}, Ref{Cdouble}, Ref{Cint}),
            handle, out, sizeof(out), source, count_arg(n), a, b, residual, nconv)
    elseif source isa Ptr
        ccall(symbol(ctx, :bridge_staggered_rational_native), Cint,
            (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Cint, Cint, Cdouble,
             Ptr{Cdouble}, Ptr{Cdouble}, Ref{Cdouble}, Ref{Cint}),
            handle, out, source, force, count_arg(n), coeffs.α0, a, b, residual, nconv)
    else
        ccall(symbol(ctx, :bridge_staggered_rational), Cint,
            (Ptr{Cvoid}, Ptr{ComplexF64}, Csize_t, Ptr{ComplexF64}, Cint, Cint, Cdouble,
             Ptr{Cdouble}, Ptr{Cdouble}, Ref{Cdouble}, Ref{Cint}),
            handle, out, sizeof(out), source, force, count_arg(n), coeffs.α0, a, b, residual, nconv)
    end
    rc == 1 && throw(ArgumentError("expected consistent finite coefficients and distinct positive shifts on all ranks"))
    rc == 3 && error("Bridge++ multishift CG failed the true residual check: $(residual[])")
    check_status(rc, :bridge_staggered_rational)
    return (; converged=true, residual=residual[], nconv=Int(nconv[]))
end

function shift_copy!(ctx, solver, out, i)
    rc = ccall(symbol(ctx, :bridge_staggered_shift_copy), Cint,
        (Ptr{Cvoid}, Ptr{Cvoid}, Cint), solver, out, i-1)
    check_status(rc, :bridge_staggered_shift_copy)
end

function device_view(ctx, handle)
    ptr = Ref{Ptr{Cdouble}}()
    device, width, volume, components = ntuple(_ -> Ref{Cint}(), 4)
    rc = ccall(symbol(ctx, :bridge_fermion_device_view), Cint,
        (Ptr{Cvoid}, Ref{Ptr{Cdouble}}, Ref{Cint}, Ref{Cint}, Ref{Cint}, Ref{Cint}),
        handle, ptr, device, width, volume, components)
    check_status(rc, :bridge_fermion_device_view)
    return (; ptr=ptr[], device=Int(device[]), width=Int(width[]),
            volume=Int(volume[]), components=Int(components[]))
end

function element!(ctx, x, i, value, write)
    pair = Ref{ComplexF64}(value)
    rc = ccall(symbol(ctx, :bridge_fermion_element), Cint,
        (Ptr{Cvoid}, Csize_t, Ref{ComplexF64}, Cint), x, i-1, pair, write)
    check_status(rc, :bridge_fermion_element)
    return pair[]
end

function dot(ctx, x, y)
    z = Ref{ComplexF64}()
    rc = ccall(symbol(ctx, :bridge_fermion_dot), Cint,
        (Ptr{Cvoid}, Ptr{Cvoid}, Ref{ComplexF64}), x, y, z)
    check_status(rc, :bridge_fermion_dot)
    return z[]
end

function axpby!(ctx, a, x, b, y)
    rc = ccall(symbol(ctx, :bridge_fermion_axpby), Cint,
        (Ptr{Cvoid}, Ptr{Cvoid}, Cdouble, Cdouble, Cdouble, Cdouble),
        y, x, real(a), imag(a), real(b), imag(b))
    check_status(rc, :bridge_fermion_axpby)
end

function set_standard_gauge!(ctx, solver, links)
    rc = ccall(symbol(ctx, :bridge_solver_set_gauge_field_g), Cint,
        (Ptr{Cvoid}, Ptr{ComplexF64}, Csize_t), solver, links, sizeof(links))
    check_status(rc, :bridge_solver_set_gauge_field_g)
end

end
