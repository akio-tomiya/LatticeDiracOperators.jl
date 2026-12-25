module OverlapOuterTests
import JACC
JACC.@init_backend
using Gaugefields, LatticeDiracOperators, LatticeMatrices, LinearAlgebra, Test
include("test_communicator.jl")
const DO = LatticeDiracOperators.Dirac_operators
const flat = convert_to_normalvector

function check_outer()
    dims = (2,2,2,4)
    U = gauge_configuration(dims; halo=1, process_grid=(1,1,1,1),
        comm=LDO_TEST_COMM, start=:hot, seed=31, verbose=0)
    b = Initialize_pseudofermion_fields(U[1], "Overlap"; boundarycondition=(1,1,1,1))
    gauss_distribution_fermion!(b; seed=41)
    input = flat(b)
    params = Dict{String,Any}("Dirac_operator"=>"Overlap", "M"=>-1.0, "mass"=>0.9,
        "lower_bound"=>0.1, "upper_bound"=>3.0, "number_of_poles"=>5,
        "sign_tolerance"=>1e-13, "tolerance"=>1e-9, "verbose_level"=>0)
    ref = Dirac_operator(U,b,merge(params,Dict("overlap_solver"=>"optimized")))
    @test ref.overlap_solver == :optimized
    @test_throws ArgumentError Dirac_operator(U,b,merge(params,Dict("overlap_solver"=>1)))
    x, r, expected = zero(b), similar(b), zero(b)
    solve_DinvX!(expected,ref'*ref,b)
    @test isnothing(ref.work.correction)
    for option in (:fused_outer_cg,:mixed_precision)
        D = option == :fused_outer_cg ? DO._overlap_operator(U,b,params,option) :
            Dirac_operator(U,b,merge(params,Dict("overlap_solver"=>option)))
        @test D.overlap_solver == option
        @test D(U).overlap_solver == option
        A = D'*D
        clear_fermion!(x; sethalo=true)
        solve_DinvX!(x,A,b)
        @test !halo_is_dirty(x.f)
        @test flat(b) == input
        @test flat(x) ≈ flat(expected) rtol=2e-10
        mul!(r,ref'*ref,x)
        @test norm(flat(r)-input) <= 1e-9
        @test (D.work.correction.block !== D.work.block) == (option == :mixed_precision)
        @test D.work.correction.predicted[] > 0
        if (option == :mixed_precision)
            @test eltype(D.work.correction.block.p) === ComplexF32
        end
        # A converged initial guess must survive even a one-step limit.
        saved = flat(x)
        set_solver_parameters!(D; maxiter=1)
        solve_DinvX!(x,A,b)
        @test flat(x) == saved
        clear_fermion!(x; sethalo=true)
        @test_throws ErrorException solve_DinvX!(x,A,b)
        @test !any(D._temporary_fermion_forCG._data._flagusing)
        set_solver_parameters!(D; maxiter=200)
        clear_fermion!(x; sethalo=true)
        solve_DinvX!(x,A,zero(b))
        @test iszero(norm(flat(x)))
        substitute_fermion!(x,b)
        solve_DinvX!(x,A,x)
        @test flat(x) ≈ saved rtol=2e-10
    end

    # Replace links in place and add a verified mode after first use.
    D = Dirac_operator(U,b,merge(params,Dict("overlap_solver"=>"mixed_precision")))
    solve_DinvX!(zero(b),D'*D,b)
    V = gauge_configuration(dims; halo=1, process_grid=(1,1,1,1),
        comm=LDO_TEST_COMM, start=:cold, verbose=0)
    copy_configuration!(U,V)
    data = zeros(ComplexF64,3,dims...,4)
    data[1,:,:,:,:,1] .= inv(sqrt(prod(dims)))
    mode = similar(b)
    substitute_fermion!(mode,vec(data))
    for op in (D,ref)
        set_lowmodes!(op,[1/3],[mode])
        set_rational_parameters!(op; number_of_poles=6)
    end
    clear_fermion!(x; sethalo=true)
    solve_DinvX!(x,D'*D,b)
    mul!(r,ref'*ref,x)
    @test norm(flat(r)-input) <= 1e-9
    # Force the correction stencil to fail and verify the Float64 restart.
    # The next solve repacks links, so corrupt only the cached correction weights.
    fill!(D.work.correction.weights, NaN)
    clear_fermion!(x; sethalo=true)
    solve_DinvX!(x,D'*D,b)
    mul!(r,ref'*ref,x)
    @test norm(flat(r)-input) <= 1e-9
end

if ldo_test_comm_size() == 1 && pkgversion(JACC) >= v"1.5.1"
    @testset "Overlap outer CG and refinement on $(JACC.backend)" begin
        check_outer()
    end
end
end
