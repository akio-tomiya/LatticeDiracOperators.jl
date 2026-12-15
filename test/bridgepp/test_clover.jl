import JACC
JACC.@init_backend
using Test, MPI, LinearAlgebra, Gaugefields, LatticeDiracOperators

MPI.Initialized() || MPI.Init()
const comm = MPI.COMM_WORLD
norm2_global(a) = MPI.Allreduce(sum(abs2, a), +, comm)
function check_error(native, reference)
    a, b = bridge_buffer(to_bridge(native)), bridge_buffer(to_bridge(reference))
    return sqrt(norm2_global(a - b) / norm2_global(b))
end

@testset "Bridge++ Wilson-Clover and even-odd reconstruction" begin
    # QXS needs a full SIMD tile on each checkerboard.
    dims = (8, 4, 4, 8)
    grid = (1, 1, 1, MPI.Comm_size(comm))
    U = gauge_configuration(dims; process_grid=grid, start=:hot, seed=31)
    x = Initialize_pseudofermion_fields(U[1], "Wilson")
    gauss_distribution_fermion!(x; seed=23)
    b = similar(x)
    ctx = BridgeContext(only(ARGS), U)
    g = to_bridge_native(U, ctx)
    X = to_bridge_native(x, ctx)
    Y = to_bridge_native(x, ctx)
    @test_throws ArgumentError BridgeSolver(g; kappa=0.08, csw=1.0)
    @test_throws ArgumentError BridgeSolver(g; kappa=0.08, fermion=:Clover, csw=NaN)
    if MPI.Comm_size(comm) > 1
        csw = iszero(MPI.Comm_rank(comm)) ? 1.0 : 1.2
        @test_throws ArgumentError BridgeSolver(g; kappa=0.08, fermion=:Clover, csw)
    end
    for (fermion, csw) in ((:Wilson, 0.0), (:Clover, 1.2))
        params = fermion === :Wilson ? Dict("Dirac_operator"=>"Wilson", "κ"=>0.08) :
            Dict("Dirac_operator"=>"WilsonClover", "κ"=>0.08, "cSW"=>csw)
        mul!(b, Dirac_operator(U, x, params), x)
        BridgeDiracOperator(g; kappa=0.08, fermion, csw) do D
            copy_bridge!(X, to_bridge(x))
            @test mul!(Y, D, X) === Y
            @test check_error(Y, b) < 1e-12
            @test solve_DinvX!(X, D, Y).converged
            @test check_error(X, x) < 1e-10
            @test solve_DinvX!(similar(x), D, b).converged
        end
        configs = bridge_solvers(ctx; fermion)
        @test any(c -> c.preconditioner == :EvenOdd, configs)
        for config in configs
            @testset "$fermion $config" begin
                BridgeSolver(g; kappa=0.08, fermion, csw, config...) do solver
                    copy_bridge!(X, to_bridge(x))
                    mul!(Y, solver, X)
                    @test check_error(Y, b) < 1e-12
                    copy_bridge!(Y, to_bridge(b))
                    result = solve!(X, solver, Y)
                    @test result.converged && result.residual <= 1e-12
                    @test check_error(X, x) < 1e-10
                end
            end
        end
    end
    close(Y)
    close(X)
    close(g)
    close(ctx)
end
