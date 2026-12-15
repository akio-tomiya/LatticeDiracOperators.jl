# One Bridge++ solver for D, its adjoint, D†D and multiple Wilson sources.
import JACC
JACC.@init_backend
using Gaugefields, LatticeDiracOperators, LinearAlgebra, MPI

MPI.Initialized() || MPI.Init()
comm = MPI.COMM_WORLD
grid = (1, 1, 1, MPI.Comm_size(comm))
U = gauge_configuration((4, 4, 4, 8); process_grid=grid, start=:hot, seed=31)
b = Initialize_pseudofermion_fields(U[1], "Wilson")
c = similar(b)
gauss_distribution_fermion!(b; seed=23)
gauss_distribution_fermion!(c; seed=34)

ctx = BridgeContext(only(ARGS), U)
D = BridgeDiracOperator(U, ctx; kappa=0.12, solver=:BiCGStab, tolerance=1e-12)
x, y = similar(b), similar(b)
direct = solve_DinvX!(x, D, b)
adjoint_result = solve_DinvX!(y, D', b)

# Compare the composite operator with two successive applications.
tmp, check = similar(b), similar(b)
mul!(tmp, D, b)
mul!(check, D', tmp)
normal = solve_DinvX!(x, D' * D, check)
norm2(v) = MPI.Allreduce(sum(abs2, v), +, comm)
error_x = sqrt(norm2(bridge_buffer(to_bridge(x)) - bridge_buffer(to_bridge(b))) /
               norm2(bridge_buffer(to_bridge(b))))
@assert error_x < 1e-10

sources = [b, c]
solutions = map(similar, sources)
results = solve_DinvX!(solutions, D, sources)
close(D)
close(ctx)

if MPI.Comm_rank(comm) == 0
    @show direct adjoint_result normal error_x results
end
