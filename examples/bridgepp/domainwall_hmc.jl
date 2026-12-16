# julia --project=/path/to/env examples/bridgepp/domainwall_hmc.jl /path/to/libbridge_ldo.so
include("hmc_common.jl")
MPI.Initialized() || MPI.Init()
const comm = MPI.COMM_WORLD
LatticeDiracOperators.LatticeMatrices.select_device_by_mpi_rank!(comm)

function wall_trajectory(lib; L=4, L5=4, mass=0.5, steps=50)
    U, gauge = hot_plaquette_system(L, 5.5)
    saved = map(similar,U)
    copy_configuration!(saved,U)
    noise = Initialize_pseudofermion_fields(U[1], "MobiusDomainwall"; L5)
    ctx = BridgeContext(lib,U)
    BridgeDiracOperator(U,ctx; fermion=:MobiusDomainwall, mass, M=-1.0,
                        L5, b=2., c=1., device_transfer=true) do D
        action = FermiAction(D,Dict("Nf"=>2))
        spec = StoutSmearing(rho=0.08,iterations=2)
        pf = PseudofermionMDAction(action,similar(noise),spec)
        driver = bridge_md_driver(U,gauge,pf; steps)
        p = gaussian_momenta(U; seed=UInt64(42))
        refresh_pseudofermion!(pf,U,noise; seed=23,sweep=1)
        h = md_trajectory!(U,p,driver)
        root = MPI.Comm_rank(comm) == 0
        draw = MPI.bcast(root ? rand(MersenneTwister(10)) : 0.,0,comm)
        accepted = draw < min(1.,exp(-h.delta_hamiltonian))
        accepted || copy_configuration!(U,saved)
        plaquette = measure_plaquette(U)
        root && @show h.delta_hamiltonian accepted plaquette pf.max_residual
    end
    close(ctx)
    return U
end

if abspath(PROGRAM_FILE) == @__FILE__
    wall_trajectory(only(ARGS))
end
