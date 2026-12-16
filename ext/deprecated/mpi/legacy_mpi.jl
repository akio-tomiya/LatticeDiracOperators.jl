# Compatibility loader for the hand-written MPI fermion fields.  These files
# are intentionally loaded only after users load MPI.jl.  Supported code uses
# the LatticeMatrices-backed fields and LatticeDiracOperatorsMPIExt instead.
# Requires.jl supplies the MPI module binding while evaluating this loader.

include("Wilson/WilsonFermion_4D_wing_mpi.jl")
include("Wilson/WilsonFermion_4D_nowing_mpi.jl")
include("Staggered/StaggeredFermion_4D_nowing_mpi.jl")
include("Domainwall/DomainwallFermion_5d_wing_mpi.jl")
include("Domainwall/DomainwallFermion_5d_mpi.jl")

_spinor_layout(x::WilsonFermion_4D_mpi) = (x.PEs, MPI.COMM_WORLD)
_spinor_layout(x::WilsonFermion_4D_nowing_mpi) = (x.PEs, x.comm)
substitute_fermion!(b::WilsonFermion_4D_Bridge, x::WilsonFermion_4D_mpi) = _legacy_spinor!(b, x, true)
substitute_fermion!(x::WilsonFermion_4D_mpi, b::WilsonFermion_4D_Bridge) = _legacy_spinor!(b, x, false)

# The halo-free MPI implementation already stores the spin index second.
function substitute_fermion!(b::WilsonFermion_4D_Bridge, x::WilsonFermion_4D_nowing_mpi)
    _check_spinor(b, x)
    GC.@preserve b copyto!(b.f, x.f)
    return b
end
function substitute_fermion!(x::WilsonFermion_4D_nowing_mpi, b::WilsonFermion_4D_Bridge)
    _check_spinor(b, x)
    GC.@preserve b copyto!(x.f, b.f)
    return x
end
