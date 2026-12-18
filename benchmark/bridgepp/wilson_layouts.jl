# julia --project=... wilson_layouts.jl /path/to/libbridge_ldo.so 12 [native eo split32 ... | --matched eo]
import JACC
JACC.@init_backend
using MPI, LinearAlgebra, Gaugefields, LatticeDiracOperators, LatticeMatrices
if JACC.backend == "cuda"
    import CUDA
    sync_backend() = CUDA.device_synchronize()
else
    sync_backend() = JACC.synchronize()
end
MPI.Initialized() || MPI.Init()
const comm = MPI.COMM_WORLD
const root = MPI.Comm_rank(comm) == 0
const layouts = (
    native=nothing, eo=EvenOddLayout(), split32=SplitComplexLayout{32}(),
    eosplit32=EvenOddLayout(SplitComplexLayout{32}()), blocked32=BlockedLayout{32}(),
    sitefirst=SiteFirstLayout(), standard=StandardLayout(),
)
const tol = 1e-12
buffer(x) = bridge_buffer(to_bridge(x))
normsq(a) = MPI.Allreduce(sum(abs2, a), +, comm)
relative(a, b) = sqrt(normsq(a-b) / normsq(b))

function timed(f)
    sync_backend()
    MPI.Barrier(comm)
    start = time_ns()
    f()
    sync_backend()
    return MPI.Allreduce((time_ns()-start)*1e-6, max, comm)
end

function compare(label, operation, H, B, x, y, xn, yn)
    cg = operation == "CG"
    apply! = cg ? solve_DinvX! : mul!
    samples = (Float64[], Float64[])
    for i in -1:(cg ? 5 : 11)
        for k in (isodd(i) ? (1,2) : (2,1))
            cg && k == 1 && clear_fermion!(y)
            ms = k == 1 ? timed(() -> apply!(y,H,x)) : timed(() -> apply!(yn,B,xn))
            i > 0 && push!(samples[k],ms)
        end
    end
    err = relative(buffer(y),buffer(yn))
    @assert err < 1e-10
    root && println("error,$label,$operation,$err")
    if cg
        r = similar(x)
        mul!(r,H,y)
        a = relative(buffer(r),buffer(x))
        copy_bridge!(y,yn)
        mul!(r,H,y)
        b = relative(buffer(r),buffer(x))
        root && println("residual,$label,$a,$b")
        @assert max(a,b) <= 1.05tol
    end
    for (name,v) in zip(("LDO","Bridge++"),samples)
        median = sort(v)[length(v)÷2+1]
        root && println("ms,$label,$operation,$name,$median,",join(v,","))
    end
    flush(stdout)
end

function benchmark(lib, L, names)
    grid = (1,1,1,MPI.Comm_size(comm))
    link_options = if first(names) == "--matched"
        length(names) == 2 || error("--matched requires exactly one spinor layout")
        names = names[2:end]
        (; layout=layouts[Symbol(only(names))])
    else
        (;)
    end
    U = gauge_configuration((L,L,L,L); process_grid=grid, halo=1, start=:hot, seed=31,
                            verbose=0, link_options...)
    root && @show lattice_layout(U[1].U)
    rhs = Initialize_pseudofermion_fields(U[1],"Wilson")
    gauss_distribution_fermion!(rhs; seed=23)
    κ = 0.08
    opts = Dict{String,Any}("Dirac_operator"=>"Wilson","κ"=>κ,"method_CG"=>"cg",
        "eps_CG"=>tol^2*normsq(buffer(rhs)),"verbose_level"=>0)
    ctx = BridgeContext(lib,U)
    D = BridgeDiracOperator(U,ctx; fermion=:Wilson,solver=:CG,kappa=κ,tolerance=tol)
    xn = to_bridge_native(rhs,ctx)
    yn = to_bridge_native(rhs,ctx)
    try
        for name in names
            x = similar(rhs; layout=layouts[Symbol(name)])
            reorder!(x,rhs)
            @assert buffer(x) == buffer(rhs)
            y = similar(x)
            H = DdagD_operator(U,x,opts)
            GC.gc()
            for op in ("DdagD","CG")
                compare("$L,$name",op,H,D'*D,x,y,xn,yn)
            end
        end
    finally
        close(yn)
        close(xn)
        close(D)
        close(ctx)
    end
end

root && @show VERSION JACC.backend Threads.nthreads() MPI.Comm_size(comm) pkgversion(Gaugefields) pkgversion(LatticeMatrices) pkgversion(LatticeDiracOperators)
benchmark(ARGS[1],parse(Int,ARGS[2]),length(ARGS)>2 ? ARGS[3:end] : keys(layouts))
