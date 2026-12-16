# julia common_interface.jl /absolute/path/to/libbridge_ldo.so [L]
# One two-flavor staggered RHMC proposal, including the Metropolis decision.
include("hmc_common.jl")
using LinearAlgebra

function common_interface(lib, L=12; device_transfer=false, force_backend=:BridgePP, smearing=nothing)
    LatticeDiracOperators.LatticeMatrices.select_device_by_mpi_rank!(MPI.COMM_WORLD)
    U, gauge = hot_plaquette_system(L, 5.5)
    x = Initialize_pseudofermion_fields(U[1], "staggered")
    gauss_distribution_fermion!(x; seed=23)
    ctx = BridgeContext(lib, U)
    parameters = Dict{String,Any}(
        "Dirac_operator" => "staggered", "mass" => 0.7,
        "backend" => :BridgePP, "context" => ctx, "device_transfer" => device_transfer,
    )
    D = Dirac_operator(U, x, parameters)
    b, y = similar(x), similar(x)
    mul!(b, D, x)
    result = solve_DinvX!(y, D, b)
    set_parameters!(D; mass=0.6)

    action = FermiAction(D, Dict{String,Any}("Nf" => 2, "force_backend" => force_backend))
    fermion = PseudofermionMDAction(action, similar(x), smearing)
    driver = bridge_md_driver(U, gauge, fermion; steps=50, trajectory_length=1.0)
    workspace = driver.action_workspace.terms.fermion
    refresh_pseudofermion!(fermion, U, x; seed=23, sweep=1, workspace)
    p = gaussian_momenta(U; seed=UInt64(42), sweep=1)
    saved = map(similar, U)
    copy_configuration!(saved, U)
    h = md_trajectory!(U, p, driver)
    root = MPI.Comm_rank(MPI.COMM_WORLD) == 0
    draw = MPI.bcast(root ? rand(MersenneTwister(2026)) : 0.0, 0, MPI.COMM_WORLD)
    accepted = draw < min(1.0, exp(-h.delta_hamiltonian))
    accepted || copy_configuration!(U, saved)
    plaquette = measure_plaquette(U)
    root && @show result.residual h.delta_hamiltonian accepted plaquette fermion.max_residual
    close(D)
    close(ctx)
end

if abspath(PROGRAM_FILE) == @__FILE__
    MPI.Initialized() || MPI.Init()
    common_interface(ARGS[1], parse.(Int, ARGS[2:end])...)
end
