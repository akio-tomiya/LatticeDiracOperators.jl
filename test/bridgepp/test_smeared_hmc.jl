using Test
include("../../examples/bridgepp/staggered_hmc.jl")
import Gaugefields: md_action_workspace, md_force!, md_potential
import LatticeMatrices: gather_and_bcast_matrix

MPI.Initialized() || MPI.Init()
const comm = MPI.COMM_WORLD
LatticeDiracOperators.LatticeMatrices.select_device_by_mpi_rank!(comm)

function link_error(U, V)
    delta = bridge_buffer(to_bridge(U)) - bridge_buffer(to_bridge(V))
    return MPI.Allreduce(maximum(abs, delta), max, comm)
end

function compare_trajectory(ctx, system)
    (; U, noise, pf, gauge, mass) = system
    spec = StoutSmearing(rho=0.08, iterations=2)
    D = BridgeDiracOperator(U, ctx; fermion=:Staggered, mass, device_transfer=true)
    action = FermiAction(D, Dict{String,Any}("Nf"=>2, "force_backend"=>:JACC))
    phi = similar(noise)
    provider = PseudofermionMDAction(action, phi, spec)
    refresh_pseudofermion!(provider, U, noise; seed=23, sweep=1)
    reference = SmearedFermiAction(pf.action, phi, spec)
    w = md_action_workspace(provider, U)
    wr = md_action_workspace(reference, U)
    potential = md_potential(provider, U, w)
    @test potential ≈ md_potential(reference, U, wr) rtol=1e-10
    f, other = gauge_momenta(U), gauge_momenta(U)
    md_force!(f, provider, U, w)
    for alternative in (reference, SmearedFermiAction(action, phi, spec))
        md_force!(other, alternative, U, md_action_workspace(alternative, U))
        for mu in 1:4
            @test gather_and_bcast_matrix(f[mu].a) ≈ gather_and_bcast_matrix(other[mu].a) rtol=1e-9
        end
    end
    initial, V = map(similar, U), map(similar, U)
    copy_configuration!(initial, U)
    copy_configuration!(V, U)
    p = gaussian_momenta(U; seed=UInt64(42))
    q = gaussian_momenta(V; seed=UInt64(42))
    function evolve(U, p, a, length)
        driver = bridge_md_driver(U, gauge, a; steps=4, trajectory_length=length)
        return md_trajectory!(U, p, driver)
    end
    h = evolve(U, p, provider, 0.1)
    hr = evolve(V, q, reference, 0.1)
    @test h.delta_hamiltonian ≈ hr.delta_hamiltonian atol=1e-7 rtol=0
    difference = link_error(U, V)
    @test difference < 1e-8
    evolve(U, p, provider, -0.1)
    reversal = link_error(U, initial)
    @test reversal < 1e-8
    @test provider.max_residual <= 1e-12
    MPI.Comm_rank(comm) == 0 && @show h hr difference reversal provider.max_residual
    close(D)
end

@testset "Smeared Bridge++ RHMC and Julia reference" begin
    system = staggered_system(4; Nf=2, mass=0.6)
    ctx = BridgeContext(only(ARGS), system.U)
    compare_trajectory(ctx, system)
    @test ctx.handles == 0
    close(ctx)
end
