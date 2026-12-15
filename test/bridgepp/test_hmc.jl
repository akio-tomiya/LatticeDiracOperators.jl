using Test
import Gaugefields: md_action_workspace, md_potential
include("../../examples/bridgepp/wilson_hmc.jl")

function max_link_difference(U, V)
    diff = bridge_buffer(to_bridge(U)) .- bridge_buffer(to_bridge(V))
    return MPI.Allreduce(maximum(abs, diff), max, MPI.COMM_WORLD)
end

function check_wilson_md(lib)
    (; U, noise, pf, gauge, kappa) = wilson_system(4)
    initial, reference = map(similar, U), map(similar, U)
    copy_configuration!(initial, U)
    copy_configuration!(reference, U)
    ctx = BridgeContext(lib, U)
    links = to_bridge_native(U, ctx)
    solver = BridgeSolver(links; kappa, tolerance=1e-12)
    action = BridgePseudofermionMDAction(pf, links, solver)
    refresh_pseudofermion!(action, U, noise; seed=UInt64(23))

    BridgeSolver(links; kappa, fermion=:Clover, csw=1.2) do wrong
        @test_throws ArgumentError BridgePseudofermionMDAction(pf, links, wrong)
    end
    BridgeSolver(links; kappa=0.09) do wrong
        @test_throws ArgumentError BridgePseudofermionMDAction(pf, links, wrong)
    end
    BridgeSolver(links; kappa, boundary=(1, 1, 1, 1)) do wrong
        @test_throws ArgumentError BridgePseudofermionMDAction(pf, links, wrong)
    end
    for (key, value) in (("Donly", true), ("factor", 2.0))
        params = Dict{String,Any}("Dirac_operator" => "Wilson", "κ" => kappa, key => value)
        D = Dirac_operator(U, noise, params)
        other = PseudofermionMDAction(FermiAction(D, Dict("Nf" => 2)), similar(noise))
        @test_throws ArgumentError BridgePseudofermionMDAction(other, links, solver)
    end
    if any(c -> c.solver == :BiCGStab_real, bridge_solvers(ctx))
        BridgeSolver(links; kappa, maxiter=1, tolerance=1e-14) do short
            bad = BridgePseudofermionMDAction(pf, links, short)
            w = md_action_workspace(bad, U)
            @test_throws ErrorException md_potential(bad, U, w)
        end
    end

    actions = MDActionSet(; gauge, fermion=action)
    plain = MDActionSet(; gauge, fermion=pf)
    driver = md_driver(U, actions; steps=4, trajectory_length=0.1)
    reference_driver = md_driver(reference, plain; steps=4, trajectory_length=0.1)
    p = gaussian_momenta(U; seed=UInt64(42))
    q = gaussian_momenta(reference; seed=UInt64(42))
    h = md_trajectory!(U, p, driver)
    hr = md_trajectory!(reference, q, reference_driver)
    @test isapprox(h.initial_hamiltonian, hr.initial_hamiltonian; atol=1e-7, rtol=0)
    @test isapprox(h.delta_hamiltonian, hr.delta_hamiltonian; atol=1e-7, rtol=0)
    link_error = max_link_difference(U, reference)
    @test link_error < 1e-8
    @test action.solves == 10

    back = md_driver(U, actions; steps=4, trajectory_length=-0.1)
    md_trajectory!(U, p, back; diagnostics=false)
    reversal = max_link_difference(U, initial)
    @test reversal < 1e-8
    @test action.max_residual <= 1e-12
    MPI.Comm_rank(MPI.COMM_WORLD) == 0 && @show h hr link_error reversal action.max_residual
    @test reset_trajectory_state!(action) === action
    @test action.solves == 0 && iszero(action.max_residual)

    close(solver)
    @test_throws ArgumentError BridgePseudofermionMDAction(pf, links, solver)
    close(links)
    close(ctx)
end

MPI.Initialized() || MPI.Init()
@testset "Bridge++ Wilson MD" begin
    check_wilson_md(only(ARGS))
end
