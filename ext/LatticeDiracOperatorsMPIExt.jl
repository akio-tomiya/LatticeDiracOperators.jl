module LatticeDiracOperatorsMPIExt

using LatticeDiracOperators
using MPI

import LatticeDiracOperators.Communication:
    barrier,
    broadcast!,
    comm_rank,
    comm_size,
    prepare_communicator

default_communicator() = MPI.COMM_WORLD

@inline function prepare_communicator(comm::MPI.Comm)
    MPI.Finalized() && throw(ArgumentError(
        "MPI has already been finalized; restart Julia before constructing " *
        "an MPI fermion field"))
    MPI.Initialized() || MPI.Init()
    return comm
end

@inline comm_size(comm::MPI.Comm) = MPI.Comm_size(comm)
@inline comm_rank(comm::MPI.Comm) = MPI.Comm_rank(comm)
@inline barrier(comm::MPI.Comm) = MPI.Barrier(comm)
@inline broadcast!(value, root::Integer, comm::MPI.Comm) =
    MPI.Bcast!(value, root, comm)

# Bridge++ uses x-fastest coordinates. MPI Cartesian ranks vary fastest in t.
function LatticeDiracOperators.Dirac_operators._exchange_spinor!(out, input, f, coords, pack)
    cart_rank = MPI.Cart_rank(f.cart, collect(coords))
    bridge_rank = LinearIndices(f.dims)[(f.coords .+ 1)...] - 1
    dest, source = pack ? (bridge_rank, cart_rank) : (cart_rank, bridge_rank)
    MPI.Sendrecv!(input, out, f.cart; dest, source, sendtag=0, recvtag=0)
    return nothing
end
end
