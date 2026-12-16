# Each pair starts with identical links, random streams and Metropolis draw.
include("../../examples/bridgepp/wilson_hmc.jl")

function timed_update!(U, initial, p, driver, fermion, noise, sweep, draw)
    comm = MPI.COMM_WORLD
    copy_configuration!(U, initial)
    JACC.synchronize()
    MPI.Barrier(comm)
    start = MPI.Wtime()
    gaussian_momenta!(p; seed=UInt64(42), sweep)
    refresh_pseudofermion!(fermion, U, noise; seed=UInt64(23), sweep)
    JACC.synchronize()
    t0 = MPI.Wtime()
    h = md_trajectory!(U, p, driver)
    JACC.synchronize()
    t1 = MPI.Wtime()
    accepted = draw < min(1.0, exp(-h.delta_hamiltonian))
    JACC.synchronize()
    total = MPI.Allreduce(MPI.Wtime() - start, max, comm)
    md = MPI.Allreduce(t1 - t0, max, comm)
    return (; h, total, md, accepted)
end

function compare_hmc(lib, L=12, trajectories=3)
    comm = MPI.COMM_WORLD
    root = MPI.Comm_rank(comm) == 0
    (; U, noise, pf, gauge, kappa) = wilson_system(L)
    initial, V = map(similar, U), map(similar, U)
    copy_configuration!(initial, U)
    copy_configuration!(V, U)
    ctx = BridgeContext(lib, U)
    links = to_bridge_native(U, ctx)
    solver = BridgeSolver(links; kappa, tolerance=1e-12)
    fermion = BridgePseudofermionMDAction(pf, links, solver)
    p = gaussian_momenta(U; seed=UInt64(42))
    q = gaussian_momenta(V; seed=UInt64(42))
    rng = MersenneTwister(2026)
    root && println("L,ranks,sweep,bridge_s,julia_s,bridge_md_s,julia_md_s," *
                    "bridge_deltaH,julia_deltaH,accepted,max_link_error,max_residual,solves")
    for i in 0:trajectories
        # Discard a short warm-up and alternate the order of the timed runs.
        steps = i == 0 ? 1 : 50
        trajectory_length = steps / 50
        driver = bridge_md_driver(U, gauge, fermion; steps, trajectory_length)
        reference = bridge_md_driver(V, gauge, pf; steps, trajectory_length)
        draw = MPI.bcast(root && i > 0 ? rand(rng) : 0.0, 0, comm)
        if isodd(i)
            br = timed_update!(U, initial, p, driver, fermion, noise, i, draw)
            lm = timed_update!(V, initial, q, reference, pf, noise, i, draw)
        else
            lm = timed_update!(V, initial, q, reference, pf, noise, i, draw)
            br = timed_update!(U, initial, p, driver, fermion, noise, i, draw)
        end
        # Compare proposals before rejection can hide a discrepancy.
        diff = bridge_buffer(to_bridge(U)) .- bridge_buffer(to_bridge(V))
        err = MPI.Allreduce(maximum(abs, diff), max, comm)
        @assert fermion.solves == 2steps + 4 && fermion.max_residual <= 1e-12
        @assert abs(br.h.delta_hamiltonian - lm.h.delta_hamiltonian) < 1e-6
        @assert abs(br.h.initial_hamiltonian - lm.h.initial_hamiltonian) < 1e-6
        @assert br.accepted == lm.accepted && err < 1e-8
        i == 0 && continue
        root && println(join((L, MPI.Comm_size(comm), i, br.total, lm.total, br.md, lm.md,
                             br.h.delta_hamiltonian, lm.h.delta_hamiltonian, br.accepted,
                             err, fermion.max_residual, fermion.solves), ","))
        br.accepted && copy_configuration!(initial, U)
    end
    close(solver)
    close(links)
    close(ctx)
end

MPI.Initialized() || MPI.Init()
compare_hmc(ARGS[1], parse.(Int, ARGS[2:end])...)
