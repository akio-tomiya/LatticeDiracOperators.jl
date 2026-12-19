module PackedOverlapActionTests
using JACC, Gaugefields, LatticeMatrices, LatticeDiracOperators, LinearAlgebra, Test
JACC.@init_backend

function forces(layout)
    U = gauge_configuration((2,2,2,2); start=:hot, seed=31, verbose=0)
    noise = Initialize_pseudofermion_fields(U[1], "Overlap"; layout)
    D = Dirac_operator(U, noise, Dict{String,Any}("Dirac_operator"=>"Overlap",
        "mass"=>1.2, "number_of_poles"=>4, "lower_bound"=>0.1, "upper_bound"=>3.,
        "sign_tolerance"=>1e-13, "eps_CG"=>1e-20, "verbose_level"=>0))
    actions = (FermiAction(D, Dict()), TopologyFixingAction(D))
    return map(actions) do a
        phi = similar(noise)
        gauss_sampling_in_action!(noise, U, a; seed=12)
        sample_pseudofermions!(phi, U, a, noise)
        force = calc_UdSfdU(a, U, phi)
        p, ref = initialize_TA_Gaugefields(U), initialize_TA_Gaugefields(U)
        clear_U!(p)
        clear_U!(ref)
        calc_p_UdSfdU!(p, a, U, phi, 0.5)
        for mu in 1:4
            Traceless_antihermitian_add!(ref[mu], 0.5, force[mu])
            @test Array(p[mu].a.A) ≈ Array(ref[mu].a.A) rtol=1e-10
        end
        # Changing the number of poles between trajectories must resize caches.
        set_rational_parameters!(D; number_of_poles=3)
        clear_fermion!(phi; sethalo=true)
        @test iszero(evaluate_FermiAction(a, U, phi))
        f0 = calc_UdSfdU(a, U, phi)
        @test all(u -> iszero(Array(u.U.A)), f0)
        [Array(u.U.A) for u in force]
    end
end

@testset "Packed overlap and topology force" begin
    native = forces(nothing)
    packed = forces(EvenOddLayout(BlockedLayout{4}()))
    for i in 1:2, mu in 1:4
        @test packed[i][mu] ≈ native[i][mu] rtol=1e-10
    end
end
end
