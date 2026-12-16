using Test, LinearAlgebra
include("../../examples/bridgepp/staggered_hmc.jl")
import Gaugefields: md_action_workspace, md_force!, md_potential
import LatticeDiracOperators.Rhmc: RHMC

MPI.Initialized() || MPI.Init()
const comm = MPI.COMM_WORLD

function compare_operators(D, expected, x)
    b, y = similar(x), similar(x)
    mul!(b, expected, x)
    mul!(y, D, x)
    @test bridge_buffer(to_bridge(y)) ≈ bridge_buffer(to_bridge(b)) rtol=1e-12
    @test solve_DinvX!(y, D, b).converged
    @test bridge_buffer(to_bridge(y)) ≈ bridge_buffer(to_bridge(x)) rtol=1e-9
end

function test_parameters(ctx, g, U)
    for fermion in (:Wilson, :Clover, :Staggered)
        stag = fermion === :Staggered
        x = Initialize_pseudofermion_fields(U[1], stag ? "staggered" : "Wilson")
        gauss_distribution_fermion!(x; seed=23)
        before = stag ? (; mass=0.6) : (; kappa=0.08, csw=fermion === :Clover ? 1.2 : 0.0)
        after = stag ? (; mass=0.7) : (; kappa=0.09, csw=fermion === :Clover ? 1.1 : 0.0)
        options = bridge_solvers(ctx; fermion)
        for config in options
            config.solver in (:BiCGStab, :FBiCGStab) || continue
            BridgeDiracOperator(g; fermion, config..., before...) do D
                adj = D'
                @test set_parameters!(D; after...) === D
                @test set_solver_parameters!(D; maxiter=1200, tolerance=1e-11) === D
                @test D.solver.maxiter == 1200 && D.solver.tolerance == 1e-11
                @test_throws ArgumentError set_parameters!(D; boundary=(1,1,0,1))
                @test_throws ArgumentError set_solver_parameters!(D; maxiter=0)
                @test_throws ArgumentError set_parameters!(D; mass=0.1, kappa=0.1)
                if MPI.Comm_size(comm) > 1
                    @test_throws ArgumentError set_solver_parameters!(D; maxiter=50 + MPI.Comm_rank(comm))
                end
                @test isopen(adj)
                BridgeDiracOperator(g; fermion, after...) do ref
                    compare_operators(D, ref, x)
                end
                set_parameters!(D; boundary=(1,1,1,1))
                @test D.solver.boundary == (1,1,1,1)
                @test_throws ArgumentError mul!(similar(x), D, x)
                set_parameters!(D; boundary=(1,1,1,-1))
            end
        end
    end
end

function test_rational(ctx, g, U)
    b = Initialize_pseudofermion_fields(U[1], "staggered")
    gauss_distribution_fermion!(b; seed=23)
    y, z = similar(b), similar(b)
    r = RHMC(1//8; n=15)
    BridgeDiracOperator(g; fermion=:Staggered, mass=0.6, solver=:CG) do D
        @test apply_rational!(y, D, b, r).converged
        handle = bridge_handle(D.solver)
        set_parameters!(D; mass=0.7)
        @test bridge_handle(D.solver) == handle
        apply_rational!(y, D, b, r)
        apply_rational!(z, D, y, r; inverse=true)
        @test bridge_buffer(to_bridge(z)) ≈ bridge_buffer(to_bridge(b)) rtol=1e-8
        BridgeDiracOperator(g; fermion=:Staggered, mass=0.7, solver=:CG) do ref
            apply_rational!(z, ref, b, r)
            @test bridge_buffer(to_bridge(y)) ≈ bridge_buffer(to_bridge(z)) rtol=1e-12
        end
        bad = deepcopy(r)
        if iszero(MPI.Comm_rank(comm))
            bad.coeffs.β[1] = -1.0
        end
        @test_throws ArgumentError apply_rational!(z, D, b, bad)
        clear_fermion!(z)
        @test apply_rational!(y, D, z, r).residual == 0
        @test iszero(bridge_buffer(to_bridge(y)))
        params = Dict{String,Any}("Dirac_operator"=>"staggered", "mass"=>0.7)
        pf = PseudofermionMDAction(FermiAction(Dirac_operator(U,b,params), Dict("Nf"=>2)), similar(b))
        action = BridgePseudofermionMDAction(pf, g, D.solver)
        w = md_action_workspace(action, U)
        @test_throws ArgumentError set_rational_parameters!(action; lambda_low=0)
        @test set_rational_parameters!(action; action_order=12, md_order=8,
                                       lambda_low=0.05, lambda_high=24.0) === action
        @test_throws ArgumentError md_potential(action, U, w)
        refresh_pseudofermion!(action, U, b; seed=UInt64(23), sweep=1)
        @test isfinite(md_potential(action, U, w))
        @test md_force!(gauge_momenta(U), action, U, w) === nothing
        @test action.solves == 3
        set_parameters!(D; mass=0.5)
        @test_throws ArgumentError md_potential(action, U, w)
        @test_throws ArgumentError refresh_pseudofermion!(action, U, b)
        set_parameters!(pf.action.diracoperator; mass=0.5)
        @test_throws ArgumentError md_potential(action, U, w)
        refresh_pseudofermion!(action, U, b; seed=UInt64(23), sweep=2)
        @test isfinite(md_potential(action, U, w))
        @test md_force!(gauge_momenta(U), action, U, w) === nothing
    end
end

@testset "Bridge++ parameter updates and rational functions" begin
    grid = (1, 1, 1, MPI.Comm_size(comm))
    U = gauge_configuration((8,4,4,8); process_grid=grid, start=:hot, seed=31)
    ctx = BridgeContext(only(ARGS), U)
    to_bridge_native(U, ctx) do g
        test_parameters(ctx, g, U)
        test_rational(ctx, g, U)
    end
    close(ctx)
end
