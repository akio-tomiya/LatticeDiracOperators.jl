using Test
import Gaugefields: md_action_workspace, md_potential
include("../../examples/bridgepp/wilson_hmc.jl")

function max_link_difference(U, V)
    diff = bridge_buffer(to_bridge(U)) .- bridge_buffer(to_bridge(V))
    return MPI.Allreduce(maximum(abs, diff), max, MPI.COMM_WORLD)
end

function check_wilson_md(ctx, system, clover)
    (; U, noise, pf, gauge, kappa) = system
    opts = clover ? (; fermion=:Clover, csw=1.2, solver=:CG) : (; fermion=:Wilson, solver=:BiCGStab)
    initial, reference = map(similar, U), map(similar, U)
    copy_configuration!(initial, U)
    copy_configuration!(reference, U)
    links = to_bridge_native(U, ctx)
    solver = BridgeSolver(links; kappa, tolerance=1e-12, opts...)
    action = BridgePseudofermionMDAction(pf, links, solver)
    @test_throws ArgumentError BridgePseudofermionMDAction(pf, links, solver; force_backend=:JACC)
    if !clover
        BridgeSolver(links; kappa, solver=:CG, tolerance=1e-12) do cg
            @test_throws ArgumentError BridgePseudofermionMDAction(pf, links, cg; force_backend=:unknown)
            reference_force = initialize_TA_Gaugefields(U)
            actual_force = initialize_TA_Gaugefields(U)
            for (backend, output) in ((:BridgePP, reference_force), (:JACC, actual_force))
                provider = BridgePseudofermionMDAction(pf, links, cg; force_backend=backend)
                refresh_pseudofermion!(provider, U, noise; seed=UInt64(23))
                work = md_action_workspace(provider, U)
                Gaugefields.md_force!(output, provider, U, work)
                @test provider.solves == 1
                @test provider.max_residual <= 1e-12
            end
            for mu in 1:4
                @test Array(actual_force[mu].a.A) ≈ Array(reference_force[mu].a.A) rtol=1e-11
            end
        end
    end
    refresh_pseudofermion!(action, U, noise; seed=UInt64(23))

    phi = copy(bridge_buffer(to_bridge(pf.pseudofermion)))
    refresh_pseudofermion!(pf, U, noise; seed=UInt64(23))
    @test phi ≈ bridge_buffer(to_bridge(pf.pseudofermion)) rtol=1e-12
    substitute_fermion!(pf.pseudofermion, bridge_fermion(phi; PEs=ctx.PEs, comm=ctx.comm))
    BridgeSolver(links; kappa, fermion=:Clover, csw=0.9) do wrong
        @test_throws ArgumentError BridgePseudofermionMDAction(pf, links, wrong)
    end
    BridgeSolver(links; kappa=0.09, opts...) do wrong
        @test_throws ArgumentError BridgePseudofermionMDAction(pf, links, wrong)
    end
    BridgeSolver(links; kappa, boundary=(1, 1, 1, 1), opts...) do wrong
        @test_throws ArgumentError BridgePseudofermionMDAction(pf, links, wrong)
    end
    for (key, value) in (("Donly", true), ("factor", 2.0))
        params = Dict{String,Any}("Dirac_operator" => "Wilson", "κ" => kappa, key => value)
        D = Dirac_operator(U, noise, params)
        other = PseudofermionMDAction(FermiAction(D, Dict("Nf" => 2)), similar(noise))
        @test_throws ArgumentError BridgePseudofermionMDAction(other, links, solver)
    end
    if any(c -> c.solver == :BiCGStab_real, bridge_solvers(ctx))
        BridgeSolver(links; kappa, maxiter=1, tolerance=1e-14, opts...) do short
            bad = BridgePseudofermionMDAction(pf, links, short)
            w = md_action_workspace(bad, U)
            @test_throws ErrorException md_potential(bad, U, w)
        end
    end

    D = Dirac_operator(U, noise, Dict{String,Any}(
        "Dirac_operator" => clover ? "WilsonClover" : "Wilson",
        "κ" => kappa, "cSW" => 1.2, "solver" => opts.solver,
        "backend" => :BridgePP, "context" => ctx))
    @test_throws ArgumentError FermiAction(D, Dict("Nf"=>1))
    direct = FermiAction(D, Dict("Nf"=>2))
    @test evaluate_FermiAction(direct, U, pf.pseudofermion) ≈
        md_potential(action, U, md_action_workspace(action, U)) rtol=1e-12
    action = PseudofermionMDAction(direct, similar(noise))
    refresh_pseudofermion!(action, U, noise; seed=UInt64(23))
    @test bridge_buffer(to_bridge(action.pf.pseudofermion)) ≈ phi rtol=1e-12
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
    @test action.solves == (clover ? 5 : 10)

    back = md_driver(U, actions; steps=4, trajectory_length=-0.1)
    md_trajectory!(U, p, back; diagnostics=false)
    reversal = max_link_difference(U, initial)
    @test reversal < 1e-8
    @test action.max_residual <= 1e-12
    MPI.Comm_rank(MPI.COMM_WORLD) == 0 && @show h hr link_error reversal action.max_residual
    @test reset_trajectory_state!(action) === action
    @test action.solves == 0 && iszero(action.max_residual)

    close(D)
    close(solver)
    @test_throws ArgumentError BridgePseudofermionMDAction(pf, links, solver)
    close(links)
end

MPI.Initialized() || MPI.Init()
@testset "Bridge++ Wilson and Wilson-Clover MD" begin
    system = wilson_system(4)
    ctx = BridgeContext(only(ARGS), system.U)
    check_wilson_md(ctx, system, false)
    check_wilson_md(ctx, wilson_system(4; csw=1.2), true)
    close(ctx)
end
