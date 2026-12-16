import JACC
JACC.@init_backend
using Test, LinearAlgebra, Gaugefields, LatticeDiracOperators, MPI
MPI.Initialized() || MPI.Init()
const comm = MPI.COMM_WORLD

function check_fields(ctx, D, x, U)
    b = to_bridge(x)
    nx = to_bridge_native(x, ctx)
    ny, nz = similar(nx), similar(nx)
    @test size(nx) == size(b) && length(nx) == length(b)
    @test eltype(nx) === ComplexF64
    gauss_distribution_fermion!(ny; seed=23)
    @test norm(ny, 2) ≈ norm(b)
    setindex_global!(ny, 5, 1, 1, 1, 1, 1, 1)
    @test first(convert_to_normalvector(ny)) == 5
    substitute_fermion!(ny, x)
    @test bridge_buffer(to_bridge(ny)) == bridge_buffer(b)
    if MPI.Comm_rank(comm) == 0
        @test ny[end] == b[end]
        ny[2,1,1,1,1,1] = 3im
        @test ny[2] == 3im
    end
    substitute_fermion!(ny, nx)
    axpy!(2im, nx, ny)
    @test dot(nx, ny) ≈ (1 + 2im) * dot(b, b)
    axpby!(1, nx, -1, ny)
    add_fermion!(ny, 2im, nx)
    @test norm(ny) < 1e-12
    add_fermion!(ny, 1, nx, 1, ny)
    @test bridge_buffer(to_bridge(ny)) ≈ bridge_buffer(b)
    axpby!(1, nx, 2im, ny)
    @test bridge_buffer(to_bridge(ny)) ≈ (1+2im) .* bridge_buffer(b)
    clear_fermion!(ny)
    @test norm(ny) == 0
    for A in (D, D', D' * D)
        expected = similar(b)
        mul!(expected, A, b)
        mul!(ny, A, nx)
        @test bridge_buffer(to_bridge(ny)) ≈ bridge_buffer(expected) rtol=1e-12
        @test solve_DinvX!(nz, A, ny).converged
        @test bridge_buffer(to_bridge(nz)) ≈ bridge_buffer(b) rtol=1e-9
    end
    action = FermiAction(D, Dict("Nf"=>D.solver.fermion === :Staggered ? 8 : 2))
    pf = PseudofermionMDAction(action, ny)
    @test pf.action === action && pf.pseudofermion === ny && isnothing(pf.smearing)
    gauss_sampling_in_action!(nx, U, action; seed=23)
    sample_pseudofermions!(ny, U, action, nx)
    @test evaluate_FermiAction(action, U, ny) ≈ real(dot(b, b)) rtol=1e-10
    close.((nz, ny, nx))
    @test_throws ArgumentError similar(nx)
end

function check_operator(ctx, U, V, name)
    stag = name == "staggered"
    x = Initialize_pseudofermion_fields(U[1], stag ? name : "Wilson")
    gauss_distribution_fermion!(x; seed=23)
    p = Dict{String,Any}("Dirac_operator"=>name, "mass"=>0.7, "κ"=>0.08, "cSW"=>1.2)
    ref, other = Dirac_operator(U, x, p), Dirac_operator(V, x, p)
    p["backend"] = :BridgePP
    @test_throws ArgumentError Dirac_operator(U, x, p)
    p["context"] = ctx
    D = Dirac_operator(U, x, p)
    @test D isa BridgeDiracOperator
    if name == "WilsonClover"
        legacy = Dirac_operator(U, x, merge(p, Dict("Dirac_operator"=>"Wilson", "hasclover"=>true)))
        @test legacy.solver.fermion === :Clover
        close(legacy)
    end
    check_fields(ctx, D, x, U)
    E = D(V)
    y, z = similar(x), similar(x)
    for (A, B) in ((E, other), (D, ref))
        mul!(y, A, x)
        mul!(z, B, x)
        @test bridge_buffer(to_bridge(y)) ≈ bridge_buffer(to_bridge(z)) rtol=1e-12
    end
    close(E)
    @test isopen(D)
    @test_throws ArgumentError Dirac_operator(U, x, merge(p, Dict("eps_CG"=>1e-24)))
    @test_throws ArgumentError Dirac_operator(U, x, merge(p, Dict("Donly"=>true)))
    @test_throws ArgumentError FermiAction(D, Dict("Nf"=>3))
    A = DdagD_operator(U, to_bridge(x), p)
    mul!(y, A, x)
    @test solve_DinvX!(z, A, y).converged
    @test bridge_buffer(to_bridge(z)) ≈ bridge_buffer(to_bridge(x)) rtol=1e-9
    close(A)
    close(D)
end

@testset "Bridge++ common interface" begin
    grid = (1, 1, 1, MPI.Comm_size(comm))
    U = gauge_configuration((8,4,4,8); process_grid=grid, start=:hot, seed=31)
    V = gauge_configuration((8,4,4,8); process_grid=grid, start=:hot, seed=32)
    ctx = BridgeContext(only(ARGS), U)
    for name in ("Wilson", "WilsonClover", "staggered")
        @testset "$name" begin
            check_operator(ctx, U, V, name)
        end
    end
    close(ctx)
end
