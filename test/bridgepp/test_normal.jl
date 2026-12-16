# Compare the three Bridge++ operators and direct normal solves against Julia.
import JACC
JACC.@init_backend
using Gaugefields, LatticeDiracOperators, LinearAlgebra, MPI, Test
MPI.Initialized() || MPI.Init()
const comm = MPI.COMM_WORLD
globalnorm(v) = sqrt(MPI.Allreduce(sum(abs2, v), +, comm))
function relative_error(x, y)
    a, b = bridge_buffer(to_bridge(x)), bridge_buffer(to_bridge(y))
    return globalnorm(a - b) / globalnorm(b)
end

function check_family(ctx, U, family)
    stag = family === :Staggered
    name = stag ? "staggered" : family === :Wilson ? "Wilson" : "WilsonClover"
    x = Initialize_pseudofermion_fields(U[1], stag ? "staggered" : "Wilson")
    gauss_distribution_fermion!(x; seed=23)
    opts = stag ? (; mass=0.7) : (; kappa=0.08, csw=family === :Wilson ? 0.0 : 1.2)
    params = Dict{String,Any}("Dirac_operator"=>name, "κ"=>0.08, "cSW"=>1.2, "mass"=>0.7)
    ref = Dirac_operator(U, x, params)
    y, b, expected = similar(x), similar(x), similar(x)
    @test bridge_solvers(ctx; fermion=family, system=:DdagD) ==
        [(solver=:CG, preconditioner=:none, inner_solver=nothing)]
    D = BridgeDiracOperator(U, ctx; fermion=family, solver=:CG, opts...)
    @test size(D) == ntuple(_ -> length(bridge_buffer(to_bridge(x))) * MPI.Comm_size(comm), 2)
    for (A, B) in ((D, ref), (D', ref'), (D' * D, DdagD_operator(U, x, params)))
        mul!(b, B, x)
        mul!(expected, A, x)
        @test relative_error(expected, b) < 1e-12
    end
    @test_throws ArgumentError solve_DinvX!(y, D, b)
    r = solve_DinvX!(y, D' * D, b)
    @test r.converged && r.residual <= 1e-12
    @test relative_error(y, x) < 1e-10
    xn = to_bridge_native(x, ctx)
    yn = to_bridge_native(b, ctx)
    @test bridge_buffer(to_bridge(xn)) == bridge_buffer(to_bridge(x))
    @test solve_DinvX!(xn, D' * D, yn).converged
    @test relative_error(to_bridge(xn), x) < 1e-10
    if any(c -> c.solver === :BiCGStab_real, bridge_solvers(ctx))
        # Packed CG returns to the caller on exhaustion. The count must
        # reflect the failed solve even when the solver object is reused.
        BridgeDiracOperator(U, ctx; fermion=family, solver=:CG, maxiter=1, opts...) do short
            for _ in 1:2
                failed = solve!(xn, short.solver, yn)
                @test !failed.converged && failed.nconv == 1
            end
        end
    end
    mul!(y, D, x)
    mul!(b, ref, x)
    @test relative_error(y, b) < 1e-12
    close(D)
    if !stag
        A = BridgeDiracOperator(U, ctx; fermion=family, opts...)
        mul!(expected, ref', x)
        @test solve_DinvX!(y, A', expected).converged
        @test relative_error(y, x) < 1e-10
        close(A)
    else
        @test bridge_buffer(to_bridge(from_bridge(to_bridge(x), x))) == bridge_buffer(to_bridge(x))
        @test_throws ArgumentError BridgeDiracOperator(U, ctx; fermion=family, kappa=0.1)
        configs = bridge_solvers(ctx; fermion=family)
        @test any(c -> c.preconditioner === :EvenOdd, configs)
        for config in configs
            A = BridgeDiracOperator(U, ctx; fermion=family, opts..., config...)
            @test solve_DinvX!(y, A, b).converged
            @test relative_error(y, x) < 1e-10
            mul!(expected, ref', x)
            @test solve_DinvX!(y, A', expected).converged
            @test relative_error(y, x) < 1e-10
            close(A)
        end
    end
    close(yn)
    close(xn)
end

@testset "Bridge++ D, adjoint, DdagD and direct CG" begin
    grid = (1, 1, 1, MPI.Comm_size(comm))
    U = gauge_configuration((8,4,4,8); process_grid=grid, start=:hot, seed=31)
    ctx = BridgeContext(only(ARGS), U)
    for family in (:Wilson, :Clover, :Staggered)
        @testset "$family" begin
            check_family(ctx, U, family)
        end
    end
    close(ctx)
end
