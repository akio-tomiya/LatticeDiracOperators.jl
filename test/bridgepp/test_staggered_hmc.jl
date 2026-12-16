using Test, LinearAlgebra
include("../../examples/bridgepp/staggered_hmc.jl")
import Gaugefields: md_action_workspace, md_force!, md_potential
import LatticeDiracOperators.LatticeMatrices: gather_and_bcast_matrix

MPI.Initialized() || MPI.Init()
const comm = MPI.COMM_WORLD
LatticeDiracOperators.LatticeMatrices.select_device_by_mpi_rank!(comm)

function link_error(U, V)
    difference = bridge_buffer(to_bridge(U)) - bridge_buffer(to_bridge(V))
    return MPI.Allreduce(maximum(abs, difference), max, comm)
end

function compare_staggered(ctx, system, Nf)
    (; U, noise, pf, gauge, mass) = system
    links = to_bridge_native(U, ctx)
    s = BridgeSolver(links; fermion=:Staggered, mass, solver=:CG)
    action = BridgePseudofermionMDAction(pf, links, s)
    refresh_pseudofermion!(action, U, noise; seed=UInt64(23), sweep=1)
    @test action.solves == (Nf in (1, 2) ? 1 : 0)

    # Form the reference source independently in Julia from the same Gaussian.
    expected = similar(noise)
    if Nf in (1, 2)
        sample_pseudofermions!(expected, U, pf.action, noise)
    else
        mul!(expected, pf.action.diracoperator', noise)
        Nf == 4 && clear_fermion!(expected, false)
    end
    @test bridge_buffer(to_bridge(pf.pseudofermion)) ≈ bridge_buffer(to_bridge(expected)) rtol=1e-12
    w = md_action_workspace(action, U)
    wr = md_action_workspace(pf, U)
    potential = md_potential(action, U, w)
    @test potential ≈ md_potential(pf, U, wr) rtol=1e-10
    if Nf == 4
        # The physical even-site projection is independent of solver preconditioning.
        configs = bridge_solvers(ctx; fermion=:Staggered)
        preconditioner = any(c -> c.preconditioner === :EvenOdd, configs) ? :EvenOdd : :none
        BridgeSolver(links; fermion=:Staggered, mass, solver=:BiCGStab, preconditioner) do alt
            other = BridgePseudofermionMDAction(pf, links, alt)
            @test md_potential(other, U, md_action_workspace(other, U)) ≈ potential rtol=1e-10
        end
    end
    f, fr = gauge_momenta(U), gauge_momenta(U)
    md_force!(f, action, U, w)
    md_force!(fr, pf, U, wr)
    force_error = maximum(eachindex(f)) do mu
        a = gather_and_bcast_matrix(f[mu].a)
        b = gather_and_bcast_matrix(fr[mu].a)
        maximum(abs, a - b)
    end
    @test force_error < 1e-9

    # Use the common constructors and a standard spinor for the trajectory.
    # RHMC has its own multishift CG regardless of the ordinary D solver.
    D = Dirac_operator(U, noise, Dict{String,Any}(
        "Dirac_operator"=>"staggered", "mass"=>mass, "backend"=>:BridgePP, "context"=>ctx,
        "device_transfer"=>true, "solver"=>Nf in (1, 2) ? :BiCGStab : :CG))
    backend = Nf in (1, 2) ? :JACC : :BridgePP
    direct = FermiAction(D, Dict{String,Any}("Nf"=>Nf, "force_backend"=>backend))
    phi = to_bridge(expected)
    gauss_sampling_in_action!(noise, U, direct; seed=UInt64(23), sweep=1)
    sample_pseudofermions!(phi, U, direct, noise)
    @test bridge_buffer(phi) ≈ bridge_buffer(to_bridge(expected)) rtol=1e-12
    @test evaluate_FermiAction(direct, U, phi) ≈ potential rtol=1e-10
    action = PseudofermionMDAction(direct, phi)
    refresh_pseudofermion!(action, U, noise; seed=UInt64(23), sweep=1)
    @test bridge_buffer(phi) ≈ bridge_buffer(to_bridge(expected)) rtol=1e-12

    if backend === :JACC
        fj = gauge_momenta(U)
        md_force!(fj, action, U, md_action_workspace(action, U))
        jacc_error = maximum(eachindex(f)) do mu
            maximum(abs, gather_and_bcast_matrix(f[mu].a) - gather_and_bcast_matrix(fj[mu].a))
        end
        @test jacc_error < 1e-10
        MPI.Comm_rank(comm) == 0 && @show Nf jacc_error
    end

    initial, reference = map(similar, U), map(similar, U)
    copy_configuration!(initial, U)
    copy_configuration!(reference, U)
    driver = bridge_md_driver(U, gauge, action; steps=4, trajectory_length=0.1)
    plain = bridge_md_driver(reference, gauge, pf; steps=4, trajectory_length=0.1)
    p = gaussian_momenta(U; seed=UInt64(42))
    q = gaussian_momenta(reference; seed=UInt64(42))
    h = md_trajectory!(U, p, driver)
    hr = md_trajectory!(reference, q, plain)
    @test h.initial_hamiltonian ≈ hr.initial_hamiltonian atol=1e-7 rtol=0
    @test h.delta_hamiltonian ≈ hr.delta_hamiltonian atol=1e-7 rtol=0
    difference = link_error(U, reference)
    @test difference < 1e-8
    reverse = bridge_md_driver(U, gauge, action; steps=4, trajectory_length=-0.1)
    md_trajectory!(U, p, reverse; diagnostics=false)
    reversal = link_error(U, initial)
    @test reversal < 1e-8
    @test action.max_residual <= 1e-12
    MPI.Comm_rank(comm) == 0 && @show Nf force_error h hr difference reversal action.max_residual
    @test reset_trajectory_state!(action) === action
    @test action.solves == 0 && iszero(action.max_residual)
    set_parameters!(D; mass=0.8)
    @test_throws ArgumentError md_potential(action, U, md_action_workspace(action, U))
    close(D)
    close(s)
    for options in ((; fermion=:Wilson, kappa=0.1), (; fermion=:Staggered, mass=0.4),
                    (; fermion=:Staggered, mass, boundary=(1,1,1,1)))
        BridgeSolver(links; options...) do wrong
            @test_throws ArgumentError BridgePseudofermionMDAction(pf, links, wrong)
        end
    end
    close(links)
end

@testset "Bridge++ staggered HMC" begin
    system = staggered_system(4)
    ctx = BridgeContext(only(ARGS), system.U)
    compare_staggered(ctx, system, 4)
    compare_staggered(ctx, staggered_system(4; Nf=8), 8)
    for Nf in (1, 2)
        compare_staggered(ctx, staggered_system(4; Nf), Nf)
    end
    close(ctx)
end
