# Apply MPI.jl's defaults before any library loads UCX. Julia uses SIGSEGV
# for thread synchronization. Preserve site-specific settings.
get!(ENV, "UCX_ERROR_SIGNALS", "SIGILL,SIGBUS,SIGFPE")
get!(ENV, "UCX_MEMTYPE_CACHE", "no")
using MPI
import JACC
JACC.@init_backend
using Gaugefields, LatticeDiracOperators, Random

function hot_plaquette_system(L, beta)
    grid = (1, 1, 1, MPI.Comm_size(MPI.COMM_WORLD))
    U = gauge_configuration((L, L, L, L); process_grid=grid, halo=1,
                            start=:hot, seed=31, verbose=0)
    gauge = GaugeAction(U)
    plaquettes = make_loops_fromname("plaquette", Dim=4)
    append!(plaquettes, plaquettes')
    push!(gauge, beta / 2, plaquettes)
    return U, gauge
end

function bridge_md_driver(U, gauge, fermion; steps=50, trajectory_length=1.0)
    actions = MDActionSet(; gauge, fermion)
    integrator = SextonWeingarten(; slow=:fermion, fast=:gauge, n_fast=8, ordering=PQP())
    return md_driver(U, actions; steps, trajectory_length, integrator)
end

function bridge_chain(lib, system, trajectories; options...)
    (; U, noise, pf, gauge) = system
    comm = MPI.COMM_WORLD
    root = MPI.Comm_rank(comm) == 0
    rng = MersenneTwister(2026)
    saved = map(similar, U)
    p = gaussian_momenta(U; seed=UInt64(42))

    ctx = BridgeContext(lib, U)
    links = to_bridge_native(U, ctx)
    solver = BridgeSolver(links; tolerance=1e-12, options...)
    fermion = BridgePseudofermionMDAction(pf, links, solver)
    driver = bridge_md_driver(U, gauge, fermion)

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
