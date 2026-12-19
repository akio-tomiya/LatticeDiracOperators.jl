module JuliaOverlapTests
import JACC
JACC.@init_backend
using Gaugefields, LatticeDiracOperators, LatticeMatrices, LinearAlgebra, Test
include("test_communicator.jl")
const DO = LatticeDiracOperators.Dirac_operators
const flat = convert_to_normalvector

@testset "Zolotarev inverse square root" begin
    for (n, lo, hi, err) in ((12, 0.1, 3.0, 6e-11), (16, 0.05, 2.0, 1e-12))
        c = DO._zolotarev(n, lo, hi)
        @test issorted(c.shifts) && all(>(0), c.shifts)
        approx(t) = t * (c.constant + sum(c.weights ./ (t^2 .+ c.shifts)))
        @test maximum(abs(approx(t)-1) for t in range(lo, hi, length=1001)) < err
    end
    @test_throws ArgumentError DO._zolotarev(0, 0.1, 2.0)
    @test_throws ArgumentError DO._zolotarev(12, 0., 2.0)
    @test_throws ArgumentError DO._zolotarev(12, 2., 1.0)
end

function setup(; layout=nothing, start=:hot)
    grid = (1,1,1,ldo_test_comm_size())
    U = gauge_configuration((2,2,2,2*grid[4]); halo=1, process_grid=grid, comm=LDO_TEST_COMM,
        start, seed=31, verbose=0, layout)
    b = Initialize_pseudofermion_fields(U[1], "Overlap")
    gauss_distribution_fermion!(b; seed=42)
    p = Dict{String,Any}("Dirac_operator"=>"Overlap", "mass"=>0.5, "M"=>-1.0,
        "number_of_poles"=>12, "lower_bound"=>0.1, "upper_bound"=>3.0,
        "sign_tolerance"=>1e-12, "eps_CG"=>1e-16, "verbose_level"=>0)
    return U, b, p
end

@testset "Julia overlap on $(JACC.backend)" begin
    U, b, p = setup()
    D = Dirac_operator(U, b, p)
    @test D isa OverlapDiracOperator
    @test D.kernel.κ == 1/6
    @test_throws ArgumentError Dirac_operator(U,b,merge(p,Dict("factor"=>2.0)))
    periodic = Initialize_pseudofermion_fields(U[1], "Overlap"; boundarycondition=[1,1,1,1])
    @test_throws ArgumentError mul!(periodic,D,b)
    @test size(D) == (length(b),length(b))
    @test adjoint(D') === D
    @test FermiAction(D, Dict()) isa FermiAction
    @test_throws ArgumentError Dirac_operator(U,b,merge(p,Dict("M"=>0.)))
    @test_throws ArgumentError Dirac_operator(U,b,merge(p,Dict("sign_tolerance"=>0.)))
    @test_throws ArgumentError set_rational_parameters!(D; lower_bound=-1)
    @test_throws ArgumentError D' * D(U)
    @test DdagD_operator(U,b,p) isa DO.DdagD_operator
    y, z, r = similar(b), similar(b), similar(b)
    v = flat(b)
    g = Diagonal(repeat([-1.,-1.,1.,1.], inner=length(b)÷4))
    mul!(y, D.kernel, b)
    mul!(z, γ5D(D.kernel), b)
    @test flat(z) ≈ g*flat(y)
    apply_sign!(y,D,b)
    work = D.work
    @test first(work.cg[4]) === work.cg[2]
    @test all(x -> !LatticeMatrices.halo_is_dirty(x.f), work.solutions)
    apply_sign!(z,D,y)
    @test D.work === work
    @test flat(z) ≈ v rtol=2e-10
    mul!(z,D,b)
    @test flat(z) ≈ 1.25v + 0.75g*flat(y) rtol=1e-12
    substitute_fermion!(r,b)
    mul!(r,D,r)
    @test flat(r) ≈ flat(z)
    mul!(r,D',z)
    mul!(y,D'*D,b)
    @test flat(y) ≈ flat(r) rtol=1e-11
    @test dot(b,r) ≈ dot(z,z) rtol=1e-10
    mul!(r,D,zero(b))
    @test iszero(real(dot(r,r)))
    @test !LatticeMatrices.halo_is_dirty(r.f)
    set_parameters!(D; mass=0)
    mul!(y,D,b)
    mul!(z,D',y)
    mul!(r,D',b)
    @test flat(y)+flat(r) ≈ flat(z) rtol=2e-10

    if ldo_test_comm_size() == 1 && JACC.backend == "threads"
        set_parameters!(D; mass=0.5)
        mat = Matrix(construct_sparsematrix(D.kernel))
        f = svd(mat)
        @test 0.1 < minimum(f.S) <= maximum(f.S) < 3
        V = f.U * f.Vt
        exact = 1.25I + 0.75V
        mul!(y,D,b)
        @test flat(y) ≈ exact*v rtol=1e-10
        mul!(y,D',b)
        @test flat(y) ≈ exact'*v rtol=1e-10
        F = eigen(Hermitian(g*mat))
        indices = findall(abs.(F.values) .< 0.4)
        @test !isempty(indices)
        modes = [similar(b) for _ in indices]
        for (u,j) in zip(modes,indices)
            substitute_fermion!(u,F.vectors[:,j])
        end
        action = FermiAction(D, Dict())
        set_lowmodes!(D,F.values[indices],modes)
        @test_throws ArgumentError FermiAction(D, Dict())
        @test_throws ArgumentError evaluate_FermiAction(action,U,b)
        @test_throws ArgumentError set_lowmodes!(D,-F.values[indices],modes)
        @test_throws ArgumentError set_lowmodes!(D,[0.0],[first(modes)])
        @test isempty(D(U).modes)
        set_rational_parameters!(D; lower_bound=0.4, sign_tolerance=1e-13)
        apply_sign!(y,D,b)
        @test flat(y) ≈ g*V*v rtol=1e-12
        mul!(y,D',b)
        @test flat(y) ≈ exact'*v rtol=1e-12
        found = overlap_lowmodes(D; seed=77, tolerance=1e-7)
        @test sort(found.values) ≈ F.values[indices] atol=1e-8
        @test maximum(found.residuals) < 1e-7
        set_lowmodes!(D, found.values, found.vectors; tolerance=1e-7)
        apply_sign!(y,D,b)
        @test flat(y) ≈ g*V*v rtol=1e-7
        set_lowmodes!(D,nothing)
        set_rational_parameters!(D; lower_bound=0.1, number_of_poles=14)
        @test isnothing(D.work)
        set_solver_parameters!(D; tolerance=1e-8, maxiter=200)
        for op in (D,D',D'*D)
            mul!(y,op,b)
            clear_fermion!(z; sethalo=true)
            solve_DinvX!(z,op,y)
            mul!(r,op,z)
            @test norm(flat(r)-flat(y)) < 2e-8
            @test flat(z) ≈ v rtol=1e-8
        end
        set_rational_parameters!(D; sign_maxiter=1)
        @test_throws ErrorException mul!(z,D,b)
        set_rational_parameters!(D; sign_maxiter=2000)
        mul!(z,D,b)
        @test flat(z) ≈ exact*v rtol=1e-10
    end
end

@testset "Cold overlap inverse" begin
    U, b, p = setup(; start=:cold)
    p["method_CG"] = "bicgstab"
    p["M"] = -1.2
    D = Dirac_operator(U,b,p)
    y, z = similar(b), zero(b)
    mul!(y,D,b)
    solve_DinvX!(z,D,y)
    @test flat(z) ≈ flat(b) rtol=1e-8
end

@testset "Packed overlap" begin
    U, b, p = setup(; layout=EvenOddLayout(BlockedLayout{4}()))
    D = Dirac_operator(U,b,p)
    y = similar(b)
    apply_sign!(y,D,b)
    apply_sign!(y,D,y)
    @test flat(y) ≈ flat(b) rtol=2e-10
end
end
