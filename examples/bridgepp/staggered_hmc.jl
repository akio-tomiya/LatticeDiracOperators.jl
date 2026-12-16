# Usage: julia staggered_hmc.jl /path/to/libbridge_ldo.so [L] [trajectories] [Nf]
include("hmc_common.jl")

function staggered_system(L; mass=0.7, beta=5.5, Nf=4)
    Nf in (1, 2, 4, 8) || throw(ArgumentError("choose one, two, four or eight staggered flavors"))
    U, gauge = hot_plaquette_system(L, beta)
    noise = Initialize_pseudofermion_fields(U[1], "staggered")
    D = Dirac_operator(U, noise, Dict{String,Any}(
        "Dirac_operator" => "staggered", "mass" => mass,
        "eps_CG" => 1e-24, "MaxCGstep" => 2000, "verbose_level" => 0,
    ))
    pf = PseudofermionMDAction(FermiAction(D, Dict("Nf" => Nf)), similar(noise))
    return (; U, noise, pf, gauge, mass)
end

function staggered_chain(lib, L=12, trajectories=1, Nf=4)
    system = staggered_system(L; Nf)
    bridge_chain(lib, system, trajectories; fermion=:Staggered, mass=system.mass, solver=:CG)
end

if abspath(PROGRAM_FILE) == @__FILE__
    MPI.Initialized() || MPI.Init()
    staggered_chain(ARGS[1], parse.(Int, ARGS[2:end])...)
end
