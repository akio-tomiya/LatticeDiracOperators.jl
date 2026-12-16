using Test, LinearAlgebra
include("../../examples/bridgepp/hmc_common.jl")
import Gaugefields: md_action_workspace, md_force!, md_potential, update_gaugefields!
import LatticeMatrices: gather_and_bcast_matrix

MPI.Initialized() || MPI.Init()
const comm = MPI.COMM_WORLD
const root = MPI.Comm_rank(comm) == 0
const LDO = LatticeDiracOperators
LDO.LatticeMatrices.select_device_by_mpi_rank!(comm)

# The acceptance approximation has a different order. Differentiate the
# actual MD rational function at fixed phi, independently of the MD force.
function md_value(pf, U, w)
    isnothing(pf.rational) && return md_potential(pf, U, w)
    V = smear(U, pf.smearing)
    D = pf.action.diracoperator
    set_gauge!(D, V)
    phi = pf.pseudofermion
    y = similar(phi)
    apply_rational!(y, D, phi, pf.rational.md; inverse=true)
    local_value = real(dot(bridge_buffer(to_bridge(phi)), bridge_buffer(to_bridge(y))))
    return MPI.Allreduce(local_value, +, comm)
end

function check_derivative(D, U, spec, x, nf, p, up, um, h)
    action = FermiAction(D, Dict("Nf"=>nf))
    phi = similar(x)
    pf = PseudofermionMDAction(action, phi, spec)
    @test pf.smearing === spec
    w = md_action_workspace(pf, U)
    refresh_pseudofermion!(pf, U, x; seed=23, workspace=w)
    V = smear(U, spec)
    ref = PseudofermionMDAction(action, similar(x))
    refresh_pseudofermion!(ref, V, x; seed=23)
    @test bridge_buffer(to_bridge(phi)) ≈ bridge_buffer(to_bridge(ref.pseudofermion)) rtol=1e-11
    energy = md_potential(pf, U, w)
    @test energy ≈ md_potential(ref, V, md_action_workspace(ref, V)) rtol=1e-11
    f = gauge_momenta(U)
    md_force!(f, pf, U, w)
    analytic = -real(p * f)
    fd = (md_value(pf, up, w) - md_value(pf, um, w)) / (2h)
    root && println("gradient,", nameof(typeof(spec)), ",", D.solver.fermion,
                    ",", nf, ",", energy, ",", analytic, ",", fd)
    flush(stdout)
    @test analytic ≈ fd atol=5e-6 rtol=5e-6
    @test pf.max_residual <= 1e-12
    if !isnothing(pf.rational)
        other = FermiAction(D, Dict{String,Any}("Nf"=>nf, "force_backend"=>:JACC))
        j = PseudofermionMDAction(other, phi, spec)
        g = gauge_momenta(U)
        md_force!(g, j, U, md_action_workspace(j, U))
        err = maximum(eachindex(f)) do mu
            maximum(abs, gather_and_bcast_matrix(f[mu].a) - gather_and_bcast_matrix(g[mu].a))
        end
        root && println("pullback_error,", nameof(typeof(spec)), ",", nf, ",", err)
        @test err < 1e-10
    end
end

function check_smearing(ctx, U, gauge)
    p = gaussian_momenta(U; seed=UInt64(42))
    driver = md_driver(U, gauge; steps=1)
    x = Initialize_pseudofermion_fields(U[1], "staggered")
    y = Initialize_pseudofermion_fields(U[1], "Wilson")
    D = BridgeDiracOperator(U, ctx; fermion=:Staggered, mass=0.6, device_transfer=true)
    W = BridgeDiracOperator(U, ctx; fermion=:Wilson, kappa=0.08, device_transfer=true)
    C = BridgeDiracOperator(U, ctx; fermion=:Clover, kappa=0.08, csw=1.2,
                            solver=:CG, device_transfer=true)
    action = FermiAction(D, Dict("Nf"=>2))
    if get(ENV, "LDO_REQUIRE_DIRECT", "false") == "true"
        clear_fermion!(x)
        to_bridge_native(x, ctx; device_transfer=true) do native
            @test LDO._bridge_device_transfer!(native, x, true)
        end
    end
    for s in (APESmearing(), HYPSmearing())
        @test_throws ArgumentError PseudofermionMDAction(action, x, s)
    end
    if MPI.Comm_size(comm) > 1
        s = StoutSmearing(iterations=root ? 1 : 2)
        @test_throws ArgumentError PseudofermionMDAction(action, x, s)
    end
    for s in (NHYPSmearing(), StoutSmearing(rho=0.08, iterations=2), HEXSmearing(),
              APESmearing(projection=:polar), HYPSmearing(projection=:polar))
        h = s isa HYPSmearing ? 1e-6 : 1e-5
        up, um = map(similar, U), map(similar, U)
        copy_configuration!(up, U)
        copy_configuration!(um, U)
        update_gaugefields!(up, p, h, driver)
        update_gaugefields!(um, p, -h, driver)
        @testset "$(nameof(typeof(s)))" begin
            check_derivative(D, U, s, x, 2, p, up, um, h)
            check_derivative(W, U, s, y, 2, p, up, um, h)
            check_derivative(C, U, s, y, 2, p, up, um, h)
            if s isa StoutSmearing
                for nf in (1, 4, 8)
                    check_derivative(D, U, s, x, nf, p, up, um, h)
                end
            end
        end
    end
    close(C)
    close(W)
    close(D)
end

@testset "Bridge++ smeared link derivatives" begin
    U, gauge = hot_plaquette_system(4, 5.5)
    ctx = BridgeContext(only(ARGS), U)
    check_smearing(ctx, U, gauge)
    @test ctx.handles == 0
    close(ctx)
end
