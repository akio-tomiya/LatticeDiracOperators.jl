# Two-flavor Wilson HMC. Run with a wrapper path and optionally L and trajectories.
import JACC
JACC.@init_backend
using MPI, Gaugefields, LatticeDiracOperators, Random

function wilson_system(L; kappa=0.08, beta=5.5, csw=nothing)
    grid = (1, 1, 1, MPI.Comm_size(MPI.COMM_WORLD))
    U = gauge_configuration((L, L, L, L); process_grid=grid, halo=1,
                            start=:hot, seed=31, verbose=0)
    noise = Initialize_pseudofermion_fields(U[1], "Wilson")
    parameters = Dict{String,Any}(
        "Dirac_operator" => "Wilson", "κ" => kappa, "method_CG" => "cg",
        "eps_CG" => 1e-24, "MaxCGstep" => 2000, "verbose_level" => 0,
    )
    if !isnothing(csw)
        parameters["Dirac_operator"] = "WilsonClover"
        parameters["cSW"] = csw
    end
    D = Dirac_operator(U, noise, parameters)
    pf = PseudofermionMDAction(FermiAction(D, Dict("Nf" => 2)), similar(noise))
    gauge = GaugeAction(U)
    plaquettes = make_loops_fromname("plaquette", Dim=4)
    append!(plaquettes, plaquettes')
    push!(gauge, beta / 2, plaquettes)
    return (; U, noise, pf, gauge, kappa)
end

function wilson_driver(U, gauge, fermion; steps=50, trajectory_length=1.0)
    actions = MDActionSet(; gauge, fermion)
    integrator = SextonWeingarten(; slow=:fermion, fast=:gauge, n_fast=8, ordering=PQP())
    return md_driver(U, actions; steps, trajectory_length, integrator)
end

function wilson_chain(lib, L=12, trajectories=1; csw=nothing, method=:BiCGStab)
    comm = MPI.COMM_WORLD
    root = MPI.Comm_rank(comm) == 0
    rng = MersenneTwister(2026)
    (; U, noise, pf, gauge, kappa) = wilson_system(L; csw)
    saved = map(similar, U)
    p = gaussian_momenta(U; seed=UInt64(42))

    ctx = BridgeContext(lib, U)
    links = to_bridge_native(U, ctx)
    family = isnothing(csw) ? :Wilson : :Clover
    solver = BridgeSolver(links; kappa, fermion=family, csw=something(csw, 0.0),
                          solver=method, tolerance=1e-12)
    fermion = BridgePseudofermionMDAction(pf, links, solver)
    driver = wilson_driver(U, gauge, fermion)

    for sweep in 1:trajectories
        copy_configuration!(saved, U)
        gaussian_momenta!(p; seed=UInt64(42), sweep)
        refresh_pseudofermion!(fermion, U, noise; seed=UInt64(23), sweep)
        h = md_trajectory!(U, p, driver)
        probability = min(1.0, exp(-h.delta_hamiltonian))
        draw = MPI.bcast(root ? rand(rng) : 0.0, 0, comm)
        accepted = draw < probability
        accepted || copy_configuration!(U, saved)
        plaquette = measure_plaquette(U)
        root && @show sweep h.delta_hamiltonian accepted plaquette fermion.max_residual
    end

    close(solver)
    close(links)
    close(ctx)
end

if abspath(PROGRAM_FILE) == @__FILE__
    MPI.Initialized() || MPI.Init()
    wilson_chain(ARGS[1], parse.(Int, ARGS[2:end])...)
end
