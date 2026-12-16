using Test, LinearAlgebra
include("../../examples/bridgepp/hmc_common.jl")
MPI.Initialized() || MPI.Init()
const comm = MPI.COMM_WORLD
LatticeDiracOperators.LatticeMatrices.select_device_by_mpi_rank!(comm)

function check_inverse!(D,x)
    y,z = similar(x),similar(x)
    for A in (D,D',D'*D)
        mul!(y,A,x)
        @test solve_DinvX!(z,A,y).converged
        @test z.f ≈ x.f rtol=1e-7
    end
end

@testset "Wall solver options" begin
    grid = (1,1,1,MPI.Comm_size(comm))
    U = gauge_configuration((8,4,4,4); process_grid=grid, start=:hot, seed=42)
    ctx = BridgeContext(only(ARGS),U)
    x = DomainwallFermion_5D_Bridge(3,8,4,4,4,4; PEs=grid, comm)
    gauss_distribution_fermion!(x;seed=5)
    for system in (:D,:DdagD), config in bridge_solvers(ctx;fermion=:MobiusDomainwall,system)
        @show config
        flush(stdout)
        BridgeDiracOperator(U,ctx;fermion=:MobiusDomainwall,mass=0.5,M=-1.0,L5=4,
                            tolerance=1e-9,config...) do D
            check_inverse!(D,x)
            set_parameters!(D; b=1.8,c=1.0,M=-0.9)
            set_solver_parameters!(D;tolerance=1e-10)
            copyD = D(U)
            try
                check_inverse!(copyD,x)
            finally
                close(copyD)
            end
        end
    end
    @test ctx.handles == 0
    close(ctx)
end
