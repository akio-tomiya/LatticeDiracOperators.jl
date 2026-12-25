# Run in the chosen JACC environment, e.g. julia --project=... benchmark/overlap_jacc.jl 16 7
import JACC
JACC.@init_backend
using Gaugefields, LatticeDiracOperators, LinearAlgebra, Statistics
import LatticeMatrices

const DO = LatticeDiracOperators.Dirac_operators
# mixed_precision uses the same product as optimized.
const variants = (:standard, :optimized)
record(args...) = (println(join(args, ",")); flush(stdout))

# Pass "projected" as the third argument to add three exact zero-momentum
# eigenmodes on a periodic cold lattice at M = -1.
function project!(ops, rhs, x, dims)
    modes = [similar(x) for _ in 1:3]
    for (u, (color, spin)) in zip(modes, ((1,1), (2,1), (1,3)))
        a = zeros(ComplexF64, 3, dims..., 4)
        a[color,:,:,:,:,spin] .= inv(sqrt(prod(dims)))
        substitute_fermion!(u, vec(a))
        axpby!(-dot(u,x), u, 1, rhs)
    end
    for D in ops
        set_lowmodes!(D, [1/3, 1/3, -1/3], modes)
    end
end

function measure(L, reps, projected)
    dims = (L, L, L, 2L)
    U = gauge_configuration(dims; halo=1, process_grid=(1,1,1,1),
                            start=projected ? :cold : :hot, seed=31, verbose=0)
    phases = projected ? (1,1,1,1) : (1,1,1,-1)
    x = Initialize_pseudofermion_fields(U[1], "Overlap"; boundarycondition=phases)
    gauss_distribution_fermion!(x; seed=23)
    params = Dict{String,Any}("Dirac_operator"=>"Overlap", "M"=>-1.0, "mass"=>0.5,
        "number_of_poles"=>16, "lower_bound"=>0.1, "upper_bound"=>3.0,
        "sign_tolerance"=>1e-12, "verbose_level"=>0)
    ops = [Dirac_operator(U,x,merge(params,Dict("overlap_solver"=>name))) for name in variants]
    reference, y, r = similar(x), similar(x), similar(x)
    record("config", JACC.backend, Threads.nthreads(), L, VERSION, pkgversion(JACC),
           pkgversion(LatticeMatrices), pkgversion(LatticeDiracOperators))
    rhs = similar(x)
    substitute_fermion!(rhs,x)
    projected && project!(ops,rhs,x,dims)
    record("modes",length(first(ops).modes))
    x2 = real(dot(rhs,rhs))
    for (k,D) in pairs(ops)
        @assert D.overlap_solver == variants[k]
        mul!(y,D,x)
        k == 1 && substitute_fermion!(reference,y)
        axpby!(-1,reference,1,y)
        difference = sqrt(real(dot(y,y))/real(dot(reference,reference)))
        A = DO.DdagD_Wilson_operator(D.kernel)
        # Re-evaluate every pole with the public Wilson normal product.
        worst = 0.0
        for (z,s) in zip(D.work.solutions,D.rational.shifts)
            mul!(r,A,z)
            axpby!(s,z,1,r)
            axpby!(-1,rhs,1,r)
            worst = max(worst, sqrt(real(dot(r,r))/x2))
        end
        record("accuracy",variants[k],difference,worst)
        @assert difference < 1e-10 && worst <= 1.01 * D.sign_tolerance
        mul!(y,D,x)
    end
    JACC.synchronize()
    GC.gc()
    times = zeros(reps,length(ops))
    for trial in 1:reps, k in (isodd(trial) ? eachindex(ops) : reverse(eachindex(ops)))
        JACC.synchronize()
        times[trial,k] = @elapsed begin
            mul!(y,ops[k],x)
            JACC.synchronize()
        end
        record("sample",variants[k],trial,times[trial,k])
    end
    for k in eachindex(ops)
        t = times[:,k]
        record("seconds",variants[k],median(t),minimum(t),maximum(t),median(times[:,1])/median(t))
    end
end
measure(length(ARGS)>0 ? parse(Int,ARGS[1]) : 16, length(ARGS)>1 ? parse(Int,ARGS[2]) : 7,
        get(ARGS,3,"hot") == "projected")
