using MPI
using Test

@testset "LatticeDiracOperators MPI integration" begin
    project_directory = dirname(Base.active_project())
    one_rank_files = ["mpi_lifecycle.jl", "mpi_legacy_lifecycle.jl"]
    for test_file in one_rank_files
        test_path = joinpath(@__DIR__, test_file)
        julia_command = `$(Base.julia_cmd()) --startup-file=no --project=$(project_directory) $test_path`
        command = `$(MPI.mpiexec()) -n 1 $julia_command`
        process = run(ignorestatus(command))
        @test process.exitcode == 0
    end

    test_files = [
        "bridge_fermions.jl",
        "fermion_layouts.jl",
        "operator_parameters.jl",
        "rhmc_tables.jl",
        "rhmc_backends.jl",
        "shiftedcg.jl",
        "overlap.jl",
        "overlap_jacc.jl",
        "overlap_mpi.jl",
        "overlap_action.jl",
        "sakurai_sugiura_generalfermion.jl",
        joinpath("MPIJACC", "halo_epoch.jl"),
        joinpath("MPIJACC", "ad.jl"),
        joinpath("MPIJACC", "pseudofermion_md_action.jl"),
        "wilson_clover_wrapper.jl",
        "wilson_cg_action.jl",
        "wilson_force_fusion.jl",
        "clover_migration.jl",
        "wilson_mpilattice_boundaries.jl",
        "wilson_lm_callback_ad.jl",
        "staggered_mpialattice.jl",
        "hisq_mpialattice.jl",
        "runtests_domainwall.jl",
    ]
    for test_file in test_files
        @info "Running isolated two-rank test" test_file
        julia_command = `$(Base.julia_cmd()) --startup-file=no --project=$(project_directory) $(joinpath(@__DIR__, test_file))`
        command = `$(MPI.mpiexec()) -n 2 $julia_command`
        process = run(ignorestatus(addenv(
            command,
            "LDO_TEST_EXPECT_NO_ENZYME" => "false",
            "LDO_TEST_MPI" => "true",
            "LDO_TEST_EXPECT_RANKS" => "2",
            "LDO_EO_BENCH_REPEATS" => get(ENV, "LDO_EO_BENCH_REPEATS", "1"),
        )))
        @test process.exitcode == 0
    end
end
