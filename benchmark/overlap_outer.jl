# In a configured JACC environment run benchmark/overlap_outer.jl 16 3
import JACC
JACC.@init_backend
using Gaugefields, LatticeDiracOperators, LinearAlgebra, Statistics
import LatticeMatrices

const options = ("jacc_blocked", "jacc_outer", "jacc_mixed")
record(args...) = (println(join(args, ",")); flush(stdout))

function measure(L, reps, mass)
    dims = (L, L, L, 2L)
    U = gauge_configuration(dims; halo=1, process_grid=(1,1,1,1), start=:hot, seed=31, verbose=0)
    b = Initialize_pseudofermion_fields(U[1], "Overlap")
    gauss_distribution_fermion!(b; seed=23)
    b2 = real(dot(b,b))
    target = 1e-9
    params = Dict{String,Any}("Dirac_operator"=>"Overlap", "M"=>-1.0, "mass"=>mass,
        "number_of_poles"=>16, "lower_bound"=>0.1, "upper_bound"=>3.0,
        "sign_tolerance"=>1e-12, "eps_CG"=>target^2*b2, "MaxCGstep"=>1000,
        "verbose_level"=>0)
    ops = [Dirac_operator(U,b,merge(params,Dict(opt=>true))) for opt in options]
    reference, x, r = similar(b), similar(b), similar(b)
    record("config",JACC.backend,Threads.nthreads(),L,reps,mass,VERSION,pkgversion(JACC),
           pkgversion(LatticeMatrices),pkgversion(LatticeDiracOperators))
    times = zeros(reps,3)
    for trial in 0:reps, j in eachindex(ops)
        # Warm up each solver once. Rotate first/middle/last over measured runs.
        k = mod1(j + max(0, trial-1), 3)
        D = ops[k]
        @assert D.jacc_blocked && D.jacc_outer == (k >= 2) && D.jacc_mixed == (k == 3)
        A = D' * D
        clear_fermion!(x; sethalo=true)
        JACC.synchronize()
        seconds = @elapsed begin
            solve_DinvX!(x,A,b)
            JACC.synchronize()
        end
        trial > 0 && (times[trial,k] = seconds)
        trial == 0 && k == 1 && substitute_fermion!(reference,x)
        # Re-evaluate every solution with the same full-precision operator.
        mul!(r,ops[1]'*ops[1],x)
        axpby!(-1,b,1,r)
        residual = sqrt(real(dot(r,r))/b2)
        axpby!(-1,reference,1,x)
        diff = sqrt(real(dot(x,x))/real(dot(reference,reference)))
        record("sample",options[k],trial,seconds,residual,diff)
        @assert residual <= target && isfinite(diff)
    end
    for k in eachindex(ops)
        t = times[:,k]
        record("seconds",options[k],median(t),minimum(t),maximum(t),median(times[:,1])/median(t))
    end
end

measure(parse(Int,get(ARGS,1,"16")), parse(Int,get(ARGS,2,"3")), parse(Float64,get(ARGS,3,"1.0")))
