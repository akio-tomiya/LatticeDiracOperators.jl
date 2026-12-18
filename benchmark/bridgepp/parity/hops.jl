# One rank, one host thread. Build libhops.so with the adjacent Makefile.
import JACC
JACC.@init_backend
using MPI, LinearAlgebra, LatticeMatrices, Gaugefields, LatticeDiracOperators
if JACC.backend == "cuda"
    import CUDA
    sync_backend() = CUDA.device_synchronize()
else
    sync_backend() = JACC.synchronize()
end
MPI.Initialized() || MPI.Init()
const lib = abspath(ARGS[1])
const handle = Gaugefields.bridge_handle
buffer(x) = bridge_buffer(to_bridge(x))
function sample(f)
    sync_backend()
    t = time_ns()
    f()
    sync_backend()
    return (time_ns()-t)*1e-6
end
function run(L)
    @assert Threads.nthreads() == MPI.Comm_size(MPI.COMM_WORLD) == 1
    layout = JACC.backend == "cuda" ? EvenOddLayout(SplitComplexLayout{32}()) : EvenOddLayout()
    link_options = "--matched" in ARGS ? (; layout) : (;)
    U = gauge_configuration((L,L,L,L); halo=1, start=:hot, seed=31, verbose=0, link_options...)
    x = Initialize_pseudofermion_fields(U[1],"Wilson"; layout)
    gauss_distribution_fermion!(x; seed=23)
    y = similar(x)
    D = Dirac_operator(U,x,Dict("Dirac_operator"=>"Wilson","κ"=>0.08))
    ctx = BridgeContext(lib,U)
    B = BridgeDiracOperator(U,ctx; fermion=:Wilson,kappa=0.08)
    xn = to_bridge_native(x,ctx)
    yn = to_bridge_native(x,ctx)
    p = ccall((:bench_hops_create,lib),Ptr{Cvoid},(Ptr{Cvoid},Ptr{Cvoid}),handle(B.solver),handle(xn))
    try
        xe,xo = evenodd_view(x,true),evenodd_view(x,false)
        ye,yo = evenodd_view(y,true),evenodd_view(y,false)
        even() = wilson_hop!(ye,D,xo)
        odd() = wilson_hop!(yo,D,xe)
        both() = (even(); odd())
        split() = (both(); axpby!(1.0,xe,-1.0,ye); axpby!(1.0,xo,-1.0,yo))
        native(mode) = ccall((:bench_hops_apply,lib),Cvoid,(Ptr{Cvoid},Cint),p,mode)
        # Compare cores with ready input halos. No output halo or packing is timed.
        full() = mul!(y.f,D.D,x.f)
        full()
        ref = buffer(y)
        both()
        @assert norm(buffer(x)-buffer(y)-ref)/norm(ref) < 1e-12
        split()
        @assert norm(buffer(y)-ref)/norm(ref) < 1e-12
        for mode in (2,3)
            native(mode)
            ccall((:bench_hops_merge,lib),Cvoid,(Ptr{Cvoid},Ptr{Cvoid}),p,handle(yn))
            result = buffer(yn)
            mode == 2 && (result .+= buffer(x))
            err = norm(result-ref)/norm(ref)
            println("check,$L,$mode,$err")
            @assert err < 1e-12
        end
        mul!(yn,B,xn)
        @assert norm(buffer(yn)-ref)/norm(ref) < 1e-12
        jobs = (even,odd,both,split,full)
        other = (() -> native(0),() -> native(1),() -> native(2),() -> native(3),() -> mul!(yn,B,xn))
        times = [Float64[] for i in 1:5, j in 1:2]
        for i in -2:15, k in 1:5
            m = mod1(k+i,5)
            for j in (isodd(i) ? (1,2) : (2,1))
                dt = sample(j==1 ? jobs[m] : other[m])
                i>0 && push!(times[m,j],dt)
            end
        end
        for (m,name) in enumerate(("even","odd","both","split_D","full_D")), j in 1:2
            kind = j==1 ? "LDO" : "Bridge++"
            v = times[m,j]
            println("hop,$L,$name,$kind,",sort(v)[8],",",join(v,","))
        end
    finally
        ccall((:bench_hops_destroy,lib),Cvoid,(Ptr{Cvoid},),p)
        close(yn)
        close(xn)
        close(B)
        close(ctx)
    end
end
run(parse(Int,ARGS[2]))
