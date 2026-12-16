import JACC
JACC.@init_backend
using Gaugefields, LatticeDiracOperators, LinearAlgebra, MPI, Test
import Gaugefields: md_action_workspace, md_force!, md_potential
import LatticeMatrices: gather_and_bcast_matrix
const LDO = LatticeDiracOperators
MPI.Initialized() || MPI.Init()
const comm = MPI.COMM_WORLD
const require_direct = get(ENV, "LDO_REQUIRE_DIRECT", "false") == "true"
LDO.LatticeMatrices.select_device_by_mpi_rank!(comm)

function compare_transfer(ctx, U, name)
    stag = name == "staggered"
    x = Initialize_pseudofermion_fields(U[1], stag ? name : "Wilson")
    gauss_distribution_fermion!(x; seed=23)
    y, z = similar(x), similar(x)
    p = Dict{String,Any}("backend"=>:BridgePP, "context"=>ctx, "Dirac_operator"=>name,
                         "κ"=>0.08, "mass"=>0.6, "cSW"=>1.2)
    if MPI.Comm_size(comm) > 1
        @test_throws ArgumentError Dirac_operator(U, x,
            merge(p, Dict("device_transfer"=>MPI.Comm_rank(comm) == 0)))
    end
    ref = Dirac_operator(U, x, p)
    D = Dirac_operator(U, x, merge(p, Dict("device_transfer"=>true)))
    @test D.device_transfer && !ref.device_transfer
    if stag && MPI.Comm_size(comm) > 1
        backend = MPI.Comm_rank(comm) == 0 ? :BridgePP : :JACC
        @test_throws ArgumentError FermiAction(D, Dict{String,Any}("Nf"=>2,"force_backend"=>backend))
    end
    to_bridge_native(x, ctx; device_transfer=true) do native
        if require_direct
            @test LDO._bridge_device_view(x.f.A, native) !== nothing
            @test LDO._bridge_device_transfer!(native, x, true)
        end
        @test bridge_buffer(to_bridge(native)) == bridge_buffer(to_bridge(x))
        clear_fermion!(y)
        copy_bridge!(y, native)
        @test bridge_buffer(to_bridge(y)) == bridge_buffer(to_bridge(x))
    end
    for (A, B) in ((D, ref), (D', ref'), (D'*D, ref'*ref))
        mul!(y, A, x)
        mul!(z, B, x)
        @test bridge_buffer(to_bridge(y)) ≈ bridge_buffer(to_bridge(z)) rtol=1e-12
        r = solve_DinvX!(y, A, y)
        @test r.converged && r.residual <= 1e-12
        @test bridge_buffer(to_bridge(y)) ≈ bridge_buffer(to_bridge(x)) rtol=1e-10
    end
    candidate = D(U)
    @test candidate.device_transfer
    mul!(z, candidate, x)
    close(candidate)
    @test_throws ArgumentError FermiAction(D, Dict{String,Any}("Nf"=>2,"force_backend"=>:other))
    if stag
        check_rational(D, ref, U, x, y, z)
    else
        @test_throws ArgumentError FermiAction(D, Dict{String,Any}("Nf"=>2,"force_backend"=>:JACC))
    end
    close(D)
    close(ref)
end

function check_rational(D, ref, U, x, y, z)
    a = FermiAction(D, Dict{String,Any}("Nf"=>2, "force_backend"=>:JACC))
    r = a.rational.action
    apply_rational!(y, D, x, r)
    apply_rational!(z, ref, x, r)
    @test bridge_buffer(to_bridge(y)) ≈ bridge_buffer(to_bridge(z)) rtol=1e-12
    ctx = D.solver.context
    to_bridge_native(x, ctx; device_transfer=true) do b
        to_bridge_native(x, ctx; device_transfer=true) do out
            apply_rational!(out, D, b, r)
            @test bridge_buffer(to_bridge(out)) ≈ bridge_buffer(to_bridge(z)) rtol=1e-12
        end
    end
    phi = similar(x)
    pf = PseudofermionMDAction(a, phi)
    old = PseudofermionMDAction(FermiAction(ref, Dict("Nf"=>2)), similar(x))
    w, w0 = md_action_workspace(pf, U), md_action_workspace(old, U)
    f, f0 = gauge_momenta(U), gauge_momenta(U)
    for provider in (pf, old)
        set_rational_parameters!(provider; action_order=12, md_order=8)
        refresh_pseudofermion!(provider, U, x; seed=37)
    end
    @test md_potential(pf, U, w) ≈ md_potential(old, U, w0) rtol=1e-11
    md_force!(f, pf, U, w)
    md_force!(f0, old, U, w0)
    for mu in 1:4
        @test gather_and_bcast_matrix(f[mu].a) ≈ gather_and_bcast_matrix(f0[mu].a) rtol=1e-10
    end
    # Zero RHS must not reuse the last set of shifts.
    clear_fermion!(phi)
    md_force!(f, pf, U, w)
    @test all(mu -> iszero(gather_and_bcast_matrix(f[mu].a)), 1:4)
    set_parameters!(D; mass=0.7)
    @test_throws ArgumentError md_force!(f, pf, U, w)
    refresh_pseudofermion!(pf, U, x; seed=40)
    md_force!(f, pf, U, w)
    @test pf.max_residual <= 1e-12
end

@testset "Bridge++ spinor transfers and staggered JACC force" begin
    grid = (1, 1, 1, MPI.Comm_size(comm))
    U = gauge_configuration((8,4,4,8); process_grid=grid, halo=1, start=:hot, seed=31)
    ctx = BridgeContext(only(ARGS), U)
    for name in ("Wilson", "WilsonClover", "staggered")
        @testset "$name" begin
            compare_transfer(ctx, U, name)
        end
        @test ctx.handles == 0
    end
    close(ctx)
end
