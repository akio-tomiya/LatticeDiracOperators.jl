module WilsonForceFusionTests
using Test, LinearAlgebra, Gaugefields, LatticeMatrices, LatticeDiracOperators, JACC
JACC.@init_backend
include("test_communicator.jl")
const DO = LatticeDiracOperators.Dirac_operators

function check_force(layout, bc; links=nothing)
    grid = (1, 1, 1, ldo_test_comm_size())
    U = gauge_configuration((4, 2, 2, 2 * grid[4]); halo=1, process_grid=grid,
        start=:hot, layout=links, seed=31, comm=LDO_TEST_COMM, verbose=0)
    x = Initialize_pseudofermion_fields(U[1], "Wilson"; layout, boundarycondition=bc)
    gauss_distribution_fermion!(x; seed=23)
    params = Dict{String,Any}("Dirac_operator"=>"Wilson", "κ"=>0.08,
        "method_CG"=>"cg", "eps_CG"=>1e-24, "verbose_level"=>0)
    W = Dirac_operator(U, x, params)
    action = FermiAction(W, Dict("Nf"=>2))
    y = similar(x)
    expected, actual = map(similar, U), map(similar, U)
    @test DO._can_fuse_wilson_force(actual, W, x, y)
    # Compare all matrix entries with the original four-spin expression
    # before the anti-Hermitian projection can mask a discrepancy.
    clear_U!(expected)
    DO.calc_UdSfdU_fromX!(expected, y, action, U, x)
    set_wing_U!(expected)
    copy_configuration!(actual, U)
    DO._wilson_force_links!(actual, W, x, y)
    @test all(u -> halo_is_dirty(u.U), actual)
    set_wing_U!(actual)
    for mu in 1:4
        @test Array(actual[mu].U.A) ≈ Array(expected[mu].U.A) rtol=1e-13
    end

    provider = PseudofermionMDAction(action, x)
    work = md_action_workspace(provider, U)
    force, reference = initialize_TA_Gaugefields(U), initialize_TA_Gaugefields(U)
    calc_UdSfdU!(actual, action, U, x)
    @test all(u -> !halo_is_dirty(u.U), actual)
    md_force!(force, provider, U, work)
    @test all(u -> halo_is_dirty(u.U), work.derivative)
    clear_U!(reference)
    for mu in 1:4
        Traceless_antihermitian_add!(reference[mu], -1, actual[mu])
        @test Array(force[mu].a.A) ≈ Array(reference[mu].a.A) rtol=1e-11
    end
end

@testset "Wilson link force and local MD projection" begin
    check_force(nothing, (1, 1, 1, -1))
    check_force(EvenOddLayout(), (1, 1, 1, 0))
    check_force(nothing, (1, 1, 1, -1); links=EvenOddLayout())
    check_force(EvenOddLayout(), (1, 1, 1, -1); links=EvenOddLayout())
end
end
