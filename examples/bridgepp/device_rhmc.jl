# julia device_rhmc.jl /path/to/libbridge_ldo.so [L]
# Configure the JACC CUDA backend and use the OpenACC wrapper for direct transfers.
include("common_interface.jl")
MPI.Initialized() || MPI.Init()
common_interface(ARGS[1], parse.(Int, ARGS[2:end])...; device_transfer=true, force_backend=:JACC)
