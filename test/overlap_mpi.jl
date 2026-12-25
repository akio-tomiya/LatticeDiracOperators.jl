module OverlapMPITests
import JACC
JACC.@init_backend
using Gaugefields, LatticeDiracOperators, LatticeMatrices, LinearAlgebra, Test
include("test_communicator.jl")
const flat = convert_to_normalvector

function test_operator(U, b, params, name)
    if name in (:fused_multi_shift_cg, :device_projection, :fused_outer_cg)
        return LatticeDiracOperators.Dirac_operators._overlap_operator(U,b,params,name)
    end
    return Dirac_operator(U,b,merge(params,Dict("overlap_solver"=>name)))
end

# Use exactly the same links and source on COMM_SELF and on the full grid.
# The serial reference has no knowledge of rank boundaries.
function compare_grid(grid)
    dims = 2 .* grid
    U = gauge_configuration(dims; halo=1, process_grid=grid, comm=LDO_TEST_COMM,
                            start=:hot, seed=31, verbose=0)
    V = gauge_configuration(dims; halo=1, process_grid=(1,1,1,1), comm=MPI.COMM_SELF,
                            start=:cold, verbose=0)
    for mu in 1:4
        data = Array(V[mu].U.A)
        ranges = map(n -> 2:n+1, dims)
        data[:,:,ranges...] .= LatticeMatrices.gather_and_bcast_matrix(U[mu].U)
        copyto!(V[mu].U.A,data)
        LatticeMatrices.mark_halo_dirty!(V[mu].U)
    end
    set_wing_U!(V)
    b = Initialize_pseudofermion_fields(U[1],"Overlap")
    src = Initialize_pseudofermion_fields(V[1],"Overlap")
    gauss_distribution_fermion!(b; seed=42)
    substitute_fermion!(src,flat(b))
    params = Dict{String,Any}("Dirac_operator"=>"Overlap", "M"=>-1., "mass"=>1.2,
        "lower_bound"=>0.1, "upper_bound"=>3.0, "number_of_poles"=>5,
        "sign_tolerance"=>1e-12, "tolerance"=>1e-9, "verbose_level"=>0)
    ref = Dirac_operator(V,src,params)
    expected, result = similar(src), similar(b)
    mul!(expected,ref,src)
    for name in (:fused_multi_shift_cg, :device_projection, :optimized,
                 :fused_outer_cg, :mixed_precision)
        D = test_operator(U,b,params,name)
        @test D.overlap_solver == name
        mul!(result,D,b)
        @test flat(result) ≈ flat(expected) rtol=1e-11
        @test !isnothing(D.work.shifted)
        if name in (:optimized, :fused_outer_cg, :mixed_precision)
            @test all(d -> (grid[d] > 1) == !isnothing(D.work.block.faces[d]), 1:4)
            x = zero(b)
            solve_DinvX!(x,D'*D,b)
            if name == :optimized
                @test isnothing(D.work.correction)
            else
                @test D.work.correction.predicted[] > 0
            end
            y = similar(src)
            substitute_fermion!(y,flat(x))
            mul!(y,ref'*ref,y)
            @test norm(flat(y)-flat(src)) <= 1.01e-9
        end
    end
end

function check_projection(grid)
    dims = 2 .* grid
    U = gauge_configuration(dims; halo=1, process_grid=grid, comm=LDO_TEST_COMM,
                            start=:cold, verbose=0)
    b = Initialize_pseudofermion_fields(U[1],"Overlap"; boundarycondition=(1,1,1,1))
    gauss_distribution_fermion!(b; seed=46)
    data = zeros(ComplexF64,3,dims...,4)
    data[1,:,:,:,:,1] .= inv(sqrt(prod(dims)))
    mode, y = similar(b), similar(b)
    substitute_fermion!(mode,vec(data))
    params = Dict{String,Any}("Dirac_operator"=>"Overlap", "M"=>-1., "mass"=>1.2,
        "lower_bound"=>0.1, "upper_bound"=>3.0, "number_of_poles"=>5,
        "sign_tolerance"=>1e-12, "tolerance"=>1e-9, "verbose_level"=>0)
    ref = Dirac_operator(U,b,params)
    set_lowmodes!(ref,[1/3],[mode])
    expected = similar(b)
    apply_sign!(expected,ref,b)
    for name in (:device_projection, :mixed_precision)
        D = test_operator(U,b,params,name)
        set_lowmodes!(D,[1/3],[mode])
        apply_sign!(y,D,b)
        @test flat(y) ≈ flat(expected) rtol=1e-11
        @test dot(mode,y) ≈ dot(mode,b) atol=1e-11
        if name == :mixed_precision
            x = zero(b)
            solve_DinvX!(x,D'*D,b)
            mul!(y,ref'*ref,x)
            @test norm(flat(y)-flat(b)) <= 1.01e-9
        end
    end
end

if ldo_test_comm_size() > 1 && pkgversion(JACC) >= v"1.5.1"
    @testset "Distributed overlap on $(JACC.backend)" begin
        n = ldo_test_comm_size()
        compare_grid((1,1,1,n))
        compare_grid((n,1,1,1))
        check_projection((1,1,1,n))
        if n > 2 && iseven(n)
            compare_grid((n÷2,1,1,2))
        end
    end
end
end
