using Test, LinearAlgebra
include("../../examples/bridgepp/hmc_common.jl")
MPI.Initialized() || MPI.Init()
const comm = MPI.COMM_WORLD
LatticeDiracOperators.LatticeMatrices.select_device_by_mpi_rank!(comm)

@testset "Bridge++ overlap and Wilson sign function" begin
    grid = (1,1,1,MPI.Comm_size(comm))
    U = gauge_configuration((4,4,4,4); process_grid=grid, start=:cold)
    ctx = BridgeContext(only(ARGS),U)
    x = Initialize_pseudofermion_fields(U[1],"Overlap")
    y,z,w = similar(x), similar(x), similar(x)
    gauss_distribution_fermion!(x;seed=42)
    D = BridgeDiracOperator(U,ctx; fermion=:Overlap,mass=0.5,M=-1.,
        lower_bound=0.1,upper_bound=3.,number_of_poles=12,sign_tolerance=1e-12,
        tolerance=1e-9,device_transfer=true)
    try
        @test_throws ArgumentError FermiAction(D,Dict())
        native_julia = Dirac_operator(U,x,Dict{String,Any}(
            "Dirac_operator"=>"Overlap","mass"=>0.5,"M"=>-1.0,
            "lower_bound"=>0.1,"upper_bound"=>3.0,"number_of_poles"=>12,
            "sign_tolerance"=>1e-12))
        apply_sign!(y,D,x)
        apply_sign!(w,native_julia,x)
        # Bridge++ Chiral gamma5 is the negative of JuliaQCD gamma5.
        @test to_bridge(w).f ≈ -to_bridge(y).f rtol=1e-10
        apply_sign!(z,D,y)
        @test to_bridge(z).f ≈ to_bridge(x).f rtol=1e-9
        mul!(y,D,x)
        mul!(w,native_julia,x)
        @test to_bridge(w).f ≈ to_bridge(y).f rtol=1e-10
        mul!(z,D',y)
        mul!(w,D'*D,x)
        @test to_bridge(w).f ≈ to_bridge(z).f rtol=1e-10
        @test real(dot(to_bridge(x),to_bridge(z))) ≈ norm(to_bridge(y))^2 rtol=1e-10
        @test solve_DinvX!(w,D,y).converged
        @test to_bridge(w).f ≈ to_bridge(x).f rtol=1e-8
        set_rational_parameters!(D; number_of_poles=14)
        set_parameters!(D;mass=0.6)
        mul!(z,D,x)
        @test norm(to_bridge(z)) != norm(to_bridge(y))
        @test_throws ArgumentError set_parameters!(D;mass=0.)
        modes = bridge_lowmodes(D;nev=10,work=30,tolerance=1e-8,threshold=0.36)
        @test !isempty(modes.values)
        @test all(v -> abs(v) < 0.36, modes.values)
        set_lowmodes!(D,modes)
        mul!(w,D,x)
        @test to_bridge(w).f ≈ to_bridge(z).f rtol=1e-7
        set_gauge!(D,U)
        @test_throws ArgumentError set_lowmodes!(D,modes)
        for method in (:CGNR, :CG)
            params = Dict{String,Any}("backend"=>:BridgePP,"context"=>ctx,
                "Dirac_operator"=>"Overlap","mass"=>0.5,"M"=>-1.0,"lower_bound"=>0.1,
                "upper_bound"=>3.0,"number_of_poles"=>12,"sign_tolerance"=>1e-12,
                "tolerance"=>1e-9,"solver"=>method)
            op = Dirac_operator(U,x,params)
            try
                apply_sign!(z,op,x)
                mul!(w,method === :CG ? op'*op : op,x)
                @test solve_DinvX!(z,method === :CG ? op'*op : op,w).converged
                @test to_bridge(z).f ≈ to_bridge(x).f rtol=1e-8
            finally
                close(op)
            end
        end
    finally
        close(D)
        close(ctx)
    end
end
