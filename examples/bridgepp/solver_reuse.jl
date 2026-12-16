import JACC
JACC.@init_backend
using Gaugefields, LatticeDiracOperators, MPI, LinearAlgebra

MPI.Initialized() || MPI.Init()
lib = only(ARGS)
grid = (1, 1, 1, MPI.Comm_size(MPI.COMM_WORLD))
dims = (4, 4, 4, 8)
U = gauge_configuration(dims; process_grid=grid, start=:hot, seed=31)
V = gauge_configuration(dims; process_grid=grid, start=:hot, seed=37)
rhs = Initialize_pseudofermion_fields(U[1], "Wilson")
gauss_distribution_fermion!(rhs; seed=23)
B = to_bridge(U)
b = to_bridge(rhs)
ctx = BridgeContext(lib, U)
G = to_bridge_native(B, ctx)
s = BridgeSolver(G; kappa=0.08)
x = similar(b)
clear_fermion!(x)
r1 = solve!(x, s, b)
@assert r1.converged
# Update the existing solver with a different gauge configuration.
copy_configuration!(B, V)
copy_bridge!(G, B)
set_gauge!(s, G)
# Keep both spinors in the native layout during the second solve.
f = to_bridge_native(b, ctx)
clear_fermion!(x)
y = to_bridge_native(x, ctx)
r2 = solve!(y, s, f)
@assert r2.converged
copy_bridge!(x, y)
solution = similar(rhs)
substitute_fermion!(solution, x)
D = Dirac_operator(V, rhs, Dict("Dirac_operator"=>"Wilson", "κ"=>0.08))
check = similar(rhs)
mul!(check, D, solution)
d = bridge_buffer(to_bridge(check)) .- bridge_buffer(b)
globalnorm(a) = sqrt(MPI.Allreduce(sum(abs2, a), +, MPI.COMM_WORLD))
res = globalnorm(d) / globalnorm(bridge_buffer(b))
@assert res <= 1e-12
close(y)
close(f)
close(s)
close(G)
close(ctx)
if MPI.Comm_rank(MPI.COMM_WORLD) == 0
    @show r1 r2 res
end
