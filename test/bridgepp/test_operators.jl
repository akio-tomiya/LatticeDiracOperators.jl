import JACC
JACC.@init_backend
using Test, MPI, LinearAlgebra, Gaugefields, LatticeDiracOperators

MPI.Initialized() || MPI.Init()
const comm = MPI.COMM_WORLD

function relative_error(x, ref)
    a = bridge_buffer(to_bridge(x))
    b = bridge_buffer(to_bridge(ref))
    norm2(v) = MPI.Allreduce(sum(abs2, v), +, comm)
    return sqrt(norm2(a - b) / norm2(b))
end

function check_operator(A, reference, sources)
    rhs = map(similar, sources)
    solutions = map(similar, sources)
    for (x, b) in zip(sources, rhs)
        mul!(b, reference, x)
        tmp = similar(x)
        @test mul!(tmp, A, x) === tmp
        @test relative_error(tmp, b) < 1e-12
    end
    original = [copy(bridge_buffer(to_bridge(b))) for b in rhs]
    results = solve_DinvX!(solutions, A, rhs)
    @test length(results) == length(sources)
    for (i, r) in enumerate(results)
        @test r.converged && r.residual <= 1e-12
        @test relative_error(solutions[i], sources[i]) < 1e-10
        check = similar(rhs[i])
        mul!(check, reference, solutions[i])
        @test relative_error(check, rhs[i]) <= 1.01e-12
        @test bridge_buffer(to_bridge(rhs[i])) == original[i]
    end
    packed = to_bridge(rhs[1])
    @test solve_DinvX!(packed, A, packed).converged
    @test relative_error(packed, sources[1]) < 1e-10
    clear_fermion!(packed)
    @test solve_DinvX!(packed, A, packed).nconv == 0
    @test iszero(bridge_buffer(packed))
end

@testset "Bridge++ operators and multiple right-hand sides" begin
    dims = (4, 4, 4, 8)
    grid = (1, 1, 1, MPI.Comm_size(comm))
    U = gauge_configuration(dims; process_grid=grid, start=:hot, seed=31)
    x = Initialize_pseudofermion_fields(U[1], "Wilson")
    y = similar(x)
    gauss_distribution_fermion!(x; seed=23)
    gauss_distribution_fermion!(y; seed=34)
    params = Dict("Dirac_operator" => "Wilson", "κ" => 0.12)
    reference = Dirac_operator(U, x, params)
    ctx = BridgeContext(only(ARGS), U)
    D = BridgeDiracOperator(U, ctx; kappa=0.12, tolerance=1e-12)
    @test D'' === D
    @test D' * D === DdagD_operator(D)
    @test size(D) == size(D') == size(D' * D) == (12prod(dims), 12prod(dims))
    check_operator(D, reference, [x, y])
    check_operator(D', reference', [x, y])
    check_operator(D' * D, DdagD_operator(U, x, params), [x, y])
    @test_throws DimensionMismatch solve_DinvX!([similar(x)], D, [x, y])
    if MPI.Comm_size(comm) > 1
        # Allocate the same number of distributed fields on each rank before slicing.
        outputs = [similar(x), similar(y)]
        bs = iszero(MPI.Comm_rank(comm)) ? [x] : [x, y]
        @test_throws DimensionMismatch solve_DinvX!(outputs[1:length(bs)], D, bs)
    end
    bs = to_bridge.([x, y])
    xs = map(similar, bs)
    @test all(r -> r.converged, solve!(xs, D.solver, bs))
    for (s, b) in zip(xs, bs)
        mul!(s, D, s)
        @test relative_error(s, b) <= 1.01e-12
    end
    native_b = [to_bridge_native(b, ctx) for b in bs]
    native_x = [to_bridge_native(x, ctx) for x in xs]
    @test all(r -> r.converged, solve!(native_x, D.solver, native_b))
    for (s, b) in zip(native_x, bs)
        check = to_bridge(s)
        mul!(check, D, check)
        @test relative_error(check, b) <= 1.01e-12
    end
    foreach(close, native_x)
    foreach(close, native_b)
    V = gauge_configuration(dims; process_grid=grid, start=:hot, seed=37)
    @test set_gauge!(D, V) === D
    check_operator(D', Dirac_operator(V, x, params)', [x])
    BridgeDiracOperator(U, ctx; kappa=0.12, maxiter=1) do short
        if any(c -> c.solver == :BiCGStab_real, bridge_solvers(ctx))
            @test_throws ErrorException solve_DinvX!(similar(x), short, x)
        end
        @test_throws ArgumentError short' * D
    end
    BridgeDiracOperator(U, ctx; kappa=0.12, boundary=(1, 1, 1, 1)) do periodic
        @test_throws ArgumentError mul!(similar(x), periodic, x)
    end
    close(D)
    @test !isopen(D')
    @test_throws ArgumentError solve_DinvX!(similar(x), D, x)
    close(ctx)
end
