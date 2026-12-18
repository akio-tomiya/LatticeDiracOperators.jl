module WilsonCGActionTests
using Test, LinearAlgebra, Gaugefields, LatticeMatrices, LatticeDiracOperators, JACC
JACC.@init_backend
include("test_communicator.jl")
const DO=LatticeDiracOperators.Dirac_operators
const snapshots=Dict{String,Vector{Float64}}()
pack(x)=Float64.(vcat(vec(real.(x)),vec(imag.(x))))
core(x)=gather_and_bcast_matrix(x.f)
@testset "Wilson CG action and deferred-halo solves" begin
    grid=(1,1,1,ldo_test_comm_size())
    dims=(2,2,2,max(4, 2 * grid[4]))
    U=gauge_configuration(dims;colors=3,halo=1,start=:hot,seed=UInt64(10109),process_grid=grid,comm=LDO_TEST_COMM,verbose=0)
    for bc in ((1,1,1,-1),(1,1,1,0)), kind in ("Wilson","WilsonClover")
        x=Initialize_pseudofermion_fields(U[1],"Wilson";boundarycondition=bc)
        vals=reshape(ComplexF64[sin(i)+im*cos(2i) for i in 1:12prod(dims)],3,4,dims...)
        substitute!(x.f,LatticeMatrix(vals,4,grid;nw=1,phases=bc,comm0=LDO_TEST_COMM))
        set_wing_fermion!(x)
        p=Dict{String,Any}("Dirac_operator"=>kind,"κ"=>0.08,"cSW"=>1.0,"boundarycondition"=>collect(bc),"method_CG"=>"cg","eps_CG"=>1e-24,"MaxCGstep"=>2000,"verbose_level"=>0)
        D=Dirac_operator(U,x,p); action=FermiAction(D,Dict{String,Any}())
        flags=copy(action._temporary_fermionfields._data._flagusing)
        cgvalue=evaluate_FermiAction(action,U,x)
        @test action._temporary_fermionfields._data._flagusing==flags
        @test evaluate_FermiAction(action,U,x) ≈ cgvalue rtol=1e-13
        y=similar(x); clear_fermion!(y)
        normal=DdagD_operator(U,x,p)
        solve_DinvX!(y,normal,x)
        @test cgvalue ≈ real(dot(x,y)) rtol=1e-12
        z=similar(x);mul!(z,normal,y)
        @test norm(core(z)-vals)/norm(vals)<1e-10
        if kind == "Wilson"
            # Start from a nonzero guess. All the CG scratch slots must be
            # reusable and the final halo must match a fresh exchange.
            substitute_fermion!(y, x)
            solve_DinvX!(y, normal, x)
            @test !halo_is_dirty(y.f)
            snapshot = Array(y.f.A)
            set_wing_fermion!(y)
            @test snapshot == Array(y.f.A)
            mul!(z, normal, y)
            @test norm(core(z)-vals)/norm(vals) < 1e-10
            @test !any(normal.dirac._temporary_fermion_forCG._data._flagusing)
            if ldo_test_comm_size() > 1
                # A projected face is only valid for one of D and D†. Even
                # when p starts clean, a later full halo read must refresh it.
                work = DO._cg_workspace(normal, y)
                src, tmp, q = similar(y), similar(y), similar(y)
                substitute_fermion!(src, y)
                set_wing_fermion!(src)
                DO._cg_product!(work, q, normal, src, tmp)
                @test halo_is_dirty(src.f)
                @test halo_is_dirty(tmp.f)
                @test halo_is_dirty(q.f)
                ensure_halo!(src.f)
                ensure_halo!(q.f)
                @test Array(src.f.A) == Array(y.f.A)
                @test Array(q.f.A) ≈ Array(z.f.A) rtol=1e-13
            end
        end
        for op in (D,D')
            err=try solve_DinvX!(y,op,x);nothing catch e;e end
            @test err isa ErrorException
            @test occursin("cg is not supported",sprint(showerror,err))
        end
        @test isfinite(cgvalue)
        tag="$kind-$bc"
        snapshots["action-$tag"]=[cgvalue]
        for method in ("bicg","bicgstab")
            solver=Dirac_operator(U,x,merge(p,Dict("method_CG"=>method)))
            @test evaluate_FermiAction(FermiAction(solver,Dict{String,Any}()),U,x) ≈ cgvalue rtol=2e-11
            clear_fermion!(y)
            solve_DinvX!(y,solver,x)
            @test !LatticeMatrices.halo_is_dirty(y.f)
            before=Array(y.f.A);set_wing_fermion!(y)
            @test Array(y.f.A)==before
            mul!(z,solver,y)
            @test norm(core(z)-vals)/norm(vals)<1e-10
            snapshots["solution-$method-$tag"]=pack(core(y))
        end
        bad=Dirac_operator(U,x,merge(p,Dict("MaxCGstep"=>0)))
        failed=FermiAction(bad,Dict{String,Any}());before=copy(failed._temporary_fermionfields._data._flagusing)
        @test_throws ErrorException evaluate_FermiAction(failed,U,x)
        @test failed._temporary_fermionfields._data._flagusing==before
        @testset "Initial potential $tag" begin
            # MaxCGstep=0 makes an unintended inversion observable.
            provider = PseudofermionMDAction(failed, similar(x))
            work = md_action_workspace(provider, U)
            noise = similar(x)
            draw(; kwargs...) = refresh_pseudofermion!(provider, U, noise; seed=23, kwargs...)
            draw()
            expected = real(dot(noise, noise))
            clear_fermion!(noise)
            @test md_potential(provider, U, work) ≈ expected rtol=1e-12
            @test evaluate_FermiAction(action, U, provider.pseudofermion) ≈ expected rtol=1e-11
            @test_throws ErrorException md_potential(provider, U, work)
            draw(; reuse_noise=false)
            @test_throws ErrorException md_potential(provider, U, work)
            draw()
            reset_trajectory_state!(provider)
            @test_throws ErrorException md_potential(provider, U, work)
            draw()
            ldo_test_comm_rank() == 0 && mark_halo_dirty!(U[1].U)
            set_wing_U!(U)
            @test_throws ErrorException md_potential(provider, U, work)
            draw()
            provider.pseudofermion[1,1,1,1,1,1] = 1
            set_wing_fermion!(provider.pseudofermion)
            @test_throws ErrorException md_potential(provider, U, work)
            draw()
            set_parameters!(bad; kappa=0.09)
            @test_throws ErrorException md_potential(provider, U, work)
        end
    end
end
end
