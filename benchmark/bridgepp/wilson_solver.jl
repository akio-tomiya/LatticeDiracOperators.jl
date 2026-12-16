# Usage: julia --project=... wilson_solver.jl /absolute/path/libbridge_ldo.so 12
# Use a fresh Julia process per lattice size and library.
import JACC
JACC.@init_backend
using Gaugefields, LatticeDiracOperators, LinearAlgebra, MPI, Test

function relerr(a, ref, comm)
    u, v = bridge_buffer(to_bridge(a)), bridge_buffer(to_bridge(ref))
    norm2(z) = MPI.Allreduce(sum(abs2, z), +, comm)
    sqrt(norm2(u - v) / norm2(v))
end

function run_benchmark(lib, L)
    comm = MPI.COMM_WORLD
    ranks = MPI.Comm_size(comm)
    grid = (1, 1, 1, ranks)
    κ, tol = 0.12, 1e-12
    U = gauge_configuration((L,L,L,2L); process_grid=grid, start=:hot, seed=31)
    xtrue = Initialize_pseudofermion_fields(U[1], "Wilson")
    gauss_distribution_fermion!(xtrue; seed=23)
    D = Dirac_operator(U, xtrue, Dict("Dirac_operator"=>"Wilson", "κ"=>κ))
    rhs = similar(xtrue)
    mul!(rhs, D, xtrue)
    rhs_bridge = to_bridge(rhs)
    solution_bridge = similar(rhs_bridge)
    ctx = BridgeContext(lib, U)
    G = to_bridge_native(U, ctx)
    solver = BridgeSolver(G; solver=:BiCGStab, kappa=κ, tolerance=tol)

    for i in -1:11
        clear_fermion!(solution_bridge)
        MPI.Barrier(comm)
        t0 = MPI.Wtime()
        result = solve!(solution_bridge, solver, rhs_bridge)
        elapsed = MPI.Wtime() - t0
        slowest_ms = 1000 * MPI.Allreduce(elapsed, max, comm)
        @test result.converged && result.residual <= tol
        if i > 0 && MPI.Comm_rank(comm) == 0
            println("sample,$L,$ranks,$i,$slowest_ms,$(result.nconv),$(result.residual)")
        end
    end
    close(solver)
    close(G)
    close(ctx)

    solution = similar(rhs)
    substitute_fermion!(solution, solution_bridge)
    check = similar(rhs)
    mul!(check, D, solution)
    residual = relerr(check, rhs, comm)
    error_x = relerr(solution, xtrue, comm)
    if MPI.Comm_rank(comm) == 0
        println("check,$L,$ranks,$residual,$error_x")
    end
    @test residual <= tol
    @test error_x < 1e-10
end

MPI.Initialized() || MPI.Init()
run_benchmark(ARGS[1], parse(Int, ARGS[2]))
