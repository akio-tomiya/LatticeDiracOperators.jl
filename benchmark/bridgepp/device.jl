# Julia GPU arrays with the standard host path and direct OpenACC transfers.
import JACC
JACC.@init_backend
using CUDA, MPI, LinearAlgebra, Gaugefields, LatticeDiracOperators
import Gaugefields: md_action_workspace, md_force!
import LatticeDiracOperators.LatticeMatrices: gather_and_bcast_matrix
MPI.Initialized() || MPI.Init()
const comm = MPI.COMM_WORLD
const rank = MPI.Comm_rank(comm)

function measure(f, label)
    f()
    f()
    times = Float64[]
    for _ in 1:11
        CUDA.device_synchronize()
        MPI.Barrier(comm)
        t = MPI.Wtime()
        f()
        CUDA.device_synchronize()
        push!(times, MPI.Allreduce((MPI.Wtime() - t) * 1000, max, comm))
    end
    rank == 0 && println("ms,$label,", sort(times)[6], ",", join(times, ","))
end

function compare_force(U, x, D, ref)
    pf = PseudofermionMDAction(FermiAction(D,
        Dict{String,Any}("Nf"=>2, "force_backend"=>:JACC)), similar(x))
    other = PseudofermionMDAction(FermiAction(ref, Dict("Nf"=>2)), similar(x))
    refresh_pseudofermion!(pf, U, x; seed=23, sweep=1)
    substitute_fermion!(other.pseudofermion, pf.pseudofermion)
    w, w0 = md_action_workspace(pf, U), md_action_workspace(other, U)
    F, G = gauge_momenta(U), gauge_momenta(U)
    measure(() -> md_force!(F, other, U, w0), "RHMC-BridgePP")
    measure(() -> md_force!(G, pf, U, w), "RHMC-JACC")
    err = maximum(eachindex(F)) do mu
        maximum(abs, gather_and_bcast_matrix(F[mu].a) - gather_and_bcast_matrix(G[mu].a))
    end
    @assert err < 1e-10
    rank == 0 && @show err pf.max_residual
end

function run_device(lib, L)
    LatticeDiracOperators.LatticeMatrices.select_device_by_mpi_rank!(comm)
    grid = (1, 1, 1, MPI.Comm_size(comm))
    U = gauge_configuration((L,L,L,L); process_grid=grid, halo=1, start=:hot, seed=31)
    ctx = BridgeContext(lib, U)
    @show rank CUDA.device() CUDA.name(CUDA.device())
    for family in (:Wilson, :Staggered)
        stag = family === :Staggered
        x = Initialize_pseudofermion_fields(U[1], stag ? "staggered" : "Wilson")
        gauss_distribution_fermion!(x; seed=23)
        y, z = similar(x), similar(x)
        opts = stag ? (; mass=0.6) : (; kappa=0.08)
        D = BridgeDiracOperator(U, ctx; fermion=family, device_transfer=true, opts...)
        ref = BridgeDiracOperator(U, ctx; fermion=family, opts...)
        to_bridge_native(x, ctx; device_transfer=true) do n
            @assert LatticeDiracOperators._bridge_device_transfer!(n, x, true)
        end
        for (op, f) in (("D", mul!), ("solve", solve_DinvX!))
            measure(() -> f(z, ref, x), "$family-$op-host")
            measure(() -> f(y, D, x), "$family-$op-direct")
            err = MPI.Allreduce(maximum(abs, bridge_buffer(to_bridge(y)) -
                bridge_buffer(to_bridge(z))), max, comm)
            rank == 0 && println("maxerr,$family-$op,$err")
            @assert err < 1e-10
        end
        stag && compare_force(U, x, D, ref)
        close(D)
        close(ref)
    end
    close(ctx)
end

run_device(ARGS[1], length(ARGS) > 1 ? parse(Int, ARGS[2]) : 12)
