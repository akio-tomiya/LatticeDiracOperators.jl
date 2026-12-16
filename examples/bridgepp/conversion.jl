# Standard Bridge++ buffers need no native library.
import JACC
JACC.@init_backend
using Gaugefields, LatticeDiracOperators

U = gauge_configuration((4, 4, 4, 8); start=:hot, seed=31)
source = Initialize_pseudofermion_fields(U[1], "Wilson")
gauss_distribution_fermion!(source; seed=23)

links = to_bridge(U)
spinor = to_bridge(source)
raw = bridge_buffer(spinor)  # (color, spin, x, y, z, t)
@assert bridge_buffer(bridge_fermion(raw)) === raw

# Copy back into the original JuliaQCD storage types.
V = map(similar, U)
destination = similar(source)
copy_configuration!(V, links)
substitute_fermion!(destination, spinor)
@assert bridge_buffer(to_bridge(V)) == bridge_buffer(links)
@assert bridge_buffer(to_bridge(destination)) == raw
