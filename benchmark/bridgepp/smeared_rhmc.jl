# Time a complete MD proposal, including the endpoint Hamiltonians.
include("../../examples/bridgepp/hmc_common.jl")
MPI.Initialized() || MPI.Init()
const comm = MPI.COMM_WORLD
const root = MPI.Comm_rank(comm) == 0

function measure_trajectory(U, gauge, D, noise, smearing, label, samples)
    action = FermiAction(D, Dict{String,Any}("Nf"=>2, "force_backend"=>:JACC))
    pf = PseudofermionMDAction(action, similar(noise), smearing)
    driver = bridge_md_driver(U, gauge, pf; steps=50, trajectory_length=1.0)
    workspace = driver.action_workspace.terms.fermion
    initial = map(similar, U)
    copy_configuration!(initial, U)
    p = gaussian_momenta(U; seed=UInt64(42), sweep=1)
    times = Float64[]
    for sample in 0:samples
        copy_configuration!(U, initial)
        gaussian_momenta!(p; seed=UInt64(42), sweep=1)
        refresh_pseudofermion!(pf, U, noise; seed=23, sweep=1, workspace)
        JACC.synchronize()
        MPI.Barrier(comm)
        start = MPI.Wtime()
        h = md_trajectory!(U, p, driver)
        JACC.synchronize()
        elapsed = MPI.Allreduce(MPI.Wtime() - start, max, comm)
        sample == 0 && continue
        push!(times, elapsed)
        plaq = measure_plaquette(U)
        @assert isfinite(h.delta_hamiltonian) && pf.max_residual <= 1e-12
        root && println("sample,$label,$sample,$elapsed,$(h.delta_hamiltonian),$plaq,$(pf.max_residual)")
    end
    copy_configuration!(U, initial)
    root && println("median_seconds,$label,", sort(times)[cld(samples, 2)])
    flush(stdout)
end

function benchmark(lib, L=12, samples=3)
    samples > 0 && isodd(samples) || error("choose a positive odd sample count")
    LatticeDiracOperators.LatticeMatrices.select_device_by_mpi_rank!(comm)
    U, gauge = hot_plaquette_system(L, 5.5)
    noise = Initialize_pseudofermion_fields(U[1], "staggered")
    ctx = BridgeContext(lib, U)
    D = BridgeDiracOperator(U, ctx; fermion=:Staggered, mass=0.6, device_transfer=true)
    if get(ENV, "LDO_REQUIRE_DIRECT", "false") == "true"
        clear_fermion!(noise)
        to_bridge_native(noise, ctx; device_transfer=true) do native
            @assert LatticeDiracOperators._bridge_device_transfer!(native, noise, true)
        end
    end
    root && println("L=$L ranks=$(MPI.Comm_size(comm)) steps=50 n_fast=8")
    measure_trajectory(U, gauge, D, noise, nothing, "thin", samples)
    measure_trajectory(U, gauge, D, noise, StoutSmearing(rho=0.08, iterations=2), "stout2", samples)
    close(D)
    close(ctx)
end

benchmark(ARGS[1], parse.(Int, ARGS[2:end])...)
