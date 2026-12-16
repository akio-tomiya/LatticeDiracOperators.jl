# Two-flavor Wilson HMC. Run with a wrapper path and optionally L and trajectories.
include("hmc_common.jl")

function wilson_system(L; kappa=0.08, beta=5.5, csw=nothing)
    U, gauge = hot_plaquette_system(L, beta)
    noise = Initialize_pseudofermion_fields(U[1], "Wilson")
    parameters = Dict{String,Any}(
        "Dirac_operator" => "Wilson", "κ" => kappa, "method_CG" => "cg",
        "eps_CG" => 1e-24, "MaxCGstep" => 2000, "verbose_level" => 0,
    )
    if !isnothing(csw)
        parameters["Dirac_operator"] = "WilsonClover"
        parameters["cSW"] = csw
    end
    D = Dirac_operator(U, noise, parameters)
    pf = PseudofermionMDAction(FermiAction(D, Dict("Nf" => 2)), similar(noise))
    return (; U, noise, pf, gauge, kappa)
end

function wilson_chain(lib, L=12, trajectories=1; csw=nothing, method=:BiCGStab)
    system = wilson_system(L; csw)
    family = isnothing(csw) ? :Wilson : :Clover
    bridge_chain(lib, system, trajectories; kappa=system.kappa, fermion=family,
                 csw=something(csw, 0.0), solver=method)
end

if abspath(PROGRAM_FILE) == @__FILE__
    MPI.Initialized() || MPI.Init()
    wilson_chain(ARGS[1], parse.(Int, ARGS[2:end])...)
end
