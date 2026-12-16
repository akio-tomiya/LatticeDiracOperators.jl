# julia smeared_rhmc.jl /path/to/libbridge_ldo.so [L]
include("common_interface.jl")
MPI.Initialized() || MPI.Init()
common_interface(ARGS[1], parse.(Int, ARGS[2:end])...;
    device_transfer=true, force_backend=:JACC,
    smearing=StoutSmearing(rho=0.08, iterations=2))
