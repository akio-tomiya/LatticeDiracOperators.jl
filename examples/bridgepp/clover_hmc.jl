# Two-flavor Wilson-Clover HMC with a direct Bridge++ CG solve of D†D.
include("wilson_hmc.jl")

MPI.Initialized() || MPI.Init()
wilson_chain(ARGS[1], parse.(Int, ARGS[2:end])...; csw=1.2, method=:CG)
