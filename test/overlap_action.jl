module OverlapActionTests
using JACC, Gaugefields, LatticeMatrices, LatticeDiracOperators, LinearAlgebra, Test
JACC.@init_backend
include("test_communicator.jl")

# Perturb the last time slice on the last rank. Both stencils then cross
# the antiperiodic boundary. Only the independent test oracle uses host links.
function check_derivative(provider, U, mu, T)
    a, phi = provider.action, provider.pseudofermion
    force = calc_UdSfdU(a, U, phi)
    @test all(u -> !halo_is_dirty(u.U), force)
    owner = ldo_test_comm_rank() == ldo_test_comm_size()-1
    slice = (:, :, 2, 2, 2, 3)
    site(u) = Array(u.U.A)[slice...]
    prediction = ldo_test_allreduce_sum(owner ? -2real(tr(site(force[mu])*T)) : 0.0)
    function action_at(t)
        V = map(similar, U)
        copy_configuration!(V, U)
        if owner
            data = Array(V[mu].U.A)
            data[slice...] .= exp(t*T) * site(U[mu])
            copyto!(V[mu].U.A, data)
        end
        mark_halo_dirty!(V[mu].U)
        set_wing_U!(V)
        return evaluate_FermiAction(a, V, phi)
    end
    h = 1e-4
    fd = (action_at(h) - action_at(-h))/(2h)
    @test isapprox(prediction, fd; rtol=2e-6, atol=1e-8)
end

function check_actions(; option=nothing)
    grid = (1,1,1,ldo_test_comm_size())
    U = gauge_configuration((2,2,2,2*grid[4]); halo=1, process_grid=grid,
        comm=LDO_TEST_COMM, start=:hot, seed=31, verbose=0)
    noise = Initialize_pseudofermion_fields(U[1], "Overlap")
    pars = Dict{String,Any}("Dirac_operator"=>"Overlap", "M"=>-1., "mass"=>0.9,
        "number_of_poles"=>5, "lower_bound"=>0.1, "upper_bound"=>3.,
        "sign_tolerance"=>1e-13, "eps_CG"=>1e-21, "verbose_level"=>0)
    isnothing(option) || (pars[option] = true)
    D = Dirac_operator(U, noise, pars)
    @test D.jacc_blocked == !isnothing(option)
    @test D.jacc_mixed == (option == "jacc_mixed")
    @test_throws ArgumentError FermiAction(D, Dict("Nf"=>1))
    @test_throws ArgumentError TopologyFixingAction(D; mu=0)
    @test_throws ArgumentError TopologyFixingAction(D; tolerance=Inf)
    @test_throws ArgumentError TopologyFixingAction(D; maxiter=0)
    sea = PseudofermionMDAction(FermiAction(D, Dict("Nf"=>2)), similar(noise))
    fix = PseudofermionMDAction(TopologyFixingAction(D; mu=0.1), similar(noise))
    @test fix.action.delta ≈ 2D.kernel.κ*0.1
    for (i, provider) in enumerate((sea,fix))
        reset_trajectory_state!(provider)
        refresh_pseudofermion!(provider, U, noise; seed=23+i)
        phi, a = provider.pseudofermion, provider.action
        @test evaluate_FermiAction(a,U,phi) ≈ real(dot(noise,noise)) rtol=1e-10
        @test !halo_is_dirty(phi.f)
        check_derivative(provider, U, 4, ComplexF64[0 1 0; -1 0 0; 0 0 0]/sqrt(2))
        @test !any(a._temporary_fermionfields._data._flagusing)
    end
    # A failed solve must release all borrowed fields.
    bad = TopologyFixingAction(D.kernel; maxiter=1)
    @test_throws ErrorException evaluate_FermiAction(bad, U, noise)
    @test !any(bad._temporary_fermionfields._data._flagusing)

    gauge = GaugeAction(U)
    loops = make_loops_fromname("plaquette",Dim=4)
    append!(loops, loops')
    push!(gauge, 0.5, loops)
    actions = MDActionSet(; gauge, sea, fix)
    P = gaussian_momenta(U; seed=UInt64(52))
    links() = [Array(u.U.A)[:,:,2:3,2:3,2:3,2:3] for u in U]
    momenta() = [Array(p.a.A) for p in P]
    u0, p0 = links(), momenta()
    driver(t) = md_driver(U, actions; steps=1, trajectory_length=t)
    diag = md_trajectory!(U, P, driver(0.002))
    @test abs(diag.delta_hamiltonian) < 1e-4
    @test maximum(maximum(abs,u-v) for (u,v) in zip(links(),u0)) > 1e-6
    md_trajectory!(U, P, driver(-0.002); diagnostics=false)
    @test maximum(maximum(abs,u-v) for (u,v) in zip(links(),u0)) < 1e-9
    @test maximum(maximum(abs,u-v) for (u,v) in zip(momenta(),p0)) < 1e-9
end

@testset "Fixed topology and overlap MD on $(JACC.backend)" begin
    check_actions()
    if ldo_test_comm_size() == 1 && pkgversion(JACC) >= v"1.5.1"
        check_actions(; option="jacc_blocked")
        check_actions(; option="jacc_mixed")
    end
end
end
