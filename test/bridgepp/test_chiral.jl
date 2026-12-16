using Test, LinearAlgebra
include("../../examples/bridgepp/hmc_common.jl")
import Gaugefields: md_action_workspace, md_force!, md_potential, update_gaugefields!
MPI.Initialized() || MPI.Init()
const comm = MPI.COMM_WORLD
const LDO = LatticeDiracOperators
LDO.LatticeMatrices.select_device_by_mpi_rank!(comm)

function wall_test(ctx,U,gauge,family)
    x = Initialize_pseudofermion_fields(U[1],string(family); L5=4)
    gauss_distribution_fermion!(x; seed=3)
    y,z = similar(x),similar(x)
    p = Dict{String,Any}("Dirac_operator"=>string(family),"mass"=>0.5,"M"=>-1.0,"L5"=>4)
    if family === :GeneralizedDomainwall
        p["bs"] = [1.3,1.5,1.6,1.4]
        p["cs"] = p["bs"] .- 1
    end
    ref = Dirac_operator(U,x,p)
    D = Dirac_operator(U,x,merge(p,Dict("backend"=>:BridgePP,"context"=>ctx,
                        "device_transfer"=>true,"tolerance"=>1e-12)))
    try
        b = to_bridge(x)
        flat = LDO.convert_to_normalvector(b)
        @test substitute_fermion!(similar(b),flat).f == b.f
        @test bridge_buffer(to_bridge(from_bridge(b))) == b.f
        to_bridge_native(x,ctx;device_transfer=true) do n
            if get(ENV,"LDO_REQUIRE_DIRECT","false") == "true"
                @test LDO._bridge_device_transfer!(n,x,true)
            end
            @test to_bridge(n).f ≈ b.f
            @test norm(n) ≈ norm(b)
            m = similar(n)
            try
                mul!(m,D.D5DW,n)
                mul!(z,ref.D5DW,x)
                @test to_bridge(m).f ≈ to_bridge(z).f rtol=1e-12
            finally
                close(m)
            end
        end
        for (A,B) in ((D.D5DW,ref.D5DW),(D.D5DW',ref.D5DW'))
            mul!(y,A,x)
            mul!(z,B,x)
            @test to_bridge(y).f ≈ to_bridge(z).f rtol=1e-12
        end
        for A in (D,D',D'*D)
            mul!(y,A,x)
            @test solve_DinvX!(z,A,y).converged
            @test to_bridge(z).f ≈ b.f rtol=2e-10
        end
        s4 = Initialize_pseudofermion_fields(U[1],"Wilson")
        gauss_distribution_fermion!(s4;seed=8)
        y4 = similar(s4)
        @test solve_domainwall_physical_propagator!(y,y4,z,D,s4).converged
        import_domainwall_physical_source!(y,ref,s4)
        @test to_bridge(y).f ≈ to_bridge(z).f rtol=1e-12
        if family === :GeneralizedDomainwall
            @test_throws ArgumentError set_parameters!(D; L5=6)
            @test_throws ArgumentError set_parameters!(D; as=fill(1.1,4))
            @test_throws ArgumentError set_parameters!(D; bs=ones(3))
            bs = [1.6,1.4,1.3,1.5]
            cs = bs .- 1
            mul!(z,D.D5DW,x)
            @test set_parameters!(D; bs,cs) === D
            mul!(y,D.D5DW,x)
            @test !isapprox(to_bridge(y).f,to_bridge(z).f)
            set_parameters!(D; M=-0.9,mass=0.45)
            BridgeDiracOperator(U,ctx; fermion=family,L5=4,M=-0.9,mass=0.45,
                                bs,cs,tolerance=1e-12) do fresh
                for (A,B) in ((D.D5DW,fresh.D5DW),(D.D5DW_PV,fresh.D5DW_PV),(D,fresh))
                    mul!(y,A,x)
                    mul!(z,B,x)
                    @test to_bridge(y).f ≈ to_bridge(z).f rtol=1e-10
                end
            end
        end
        set_parameters!(D; mass=0.55)
        @test D.D5DW_PV.solver.mass == 1.0
        action = FermiAction(D,Dict("Nf"=>2))
        mom = gaussian_momenta(U; seed=UInt64(42))
        driver = md_driver(U,gauge; steps=1)
        h = 1e-5
        up,um = map(similar,U),map(similar,U)
        copy_configuration!(up,U)
        copy_configuration!(um,U)
        update_gaugefields!(up,mom,h,driver)
        update_gaugefields!(um,mom,-h,driver)
        for spec in (nothing,StoutSmearing(rho=0.08,iterations=2))
            pf = PseudofermionMDAction(action,similar(x),spec)
            w = md_action_workspace(pf,U)
            refresh_pseudofermion!(pf,U,x;seed=21,workspace=w)
            @test md_potential(pf,U,w) ≈ norm(to_bridge(x))^2 rtol=1e-10
            force = gauge_momenta(U)
            md_force!(force,pf,U,w)
            analytic = -real(mom*force)
            fd = (md_potential(pf,up,w)-md_potential(pf,um,w))/(2h)
            println(family," ",typeof(spec)," gradient ",analytic," finite difference ",fd)
            @test analytic ≈ fd atol=1e-5 rtol=1e-5
        end
    finally
        close(D)
    end
end
@testset "Bridge++ wall fields, ratios and HMC" begin
    U,gauge = hot_plaquette_system(4,5.5)
    ctx = BridgeContext(only(ARGS),U)
    for f in (:Domainwall,:MobiusDomainwall,:GeneralizedDomainwall)
        @testset "$f" begin
            wall_test(ctx,U,gauge,f)
        end
    end
    @test ctx.handles == 0
    close(ctx)
end
