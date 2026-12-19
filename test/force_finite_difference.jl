module ForceFiniteDifferenceTests

using Test, LinearAlgebra, Random, Gaugefields, LatticeDiracOperators
import JACC
JACC.@init_backend

function check_force(U, kind, bc)
    params = Dict{String,Any}(
        "Dirac_operator" => kind, "boundarycondition" => bc,
        "eps_CG" => 1e-22, "MaxCGstep" => 10000, "verbose_level" => 1,
    )
    if kind == "Wilson"
        params["κ"] = 0.12
        phi = Initialize_pseudofermion_fields(U[1], kind)
    else
        params["L5"] = 4
        params["M"] = -1.0
        params["mass"] = 0.1
        phi = Initialize_pseudofermion_fields(U[1], kind; L5=4)
    end
    action = FermiAction(Dirac_operator(U, phi, params), Dict())
    eta = similar(phi)
    Random.seed!(9)
    gauss_sampling_in_action!(eta, U, action)
    sample_pseudofermions!(phi, U, action, eta)

    force = [similar(u) for u in U]
    calc_UdSfdU!(force, action, U, phi)
    projected = initialize_TA_Gaugefields(U)
    clear_U!(projected)
    for mu in eachindex(U)
        Traceless_antihermitian_add!(projected[mu], 1.0, force[mu])
    end
    if length(U) == 2
        momentum = initialize_TA_Gaugefields(U)
        clear_U!(momentum)
        LatticeDiracOperators.Dirac_operators.calc_p_UdSfdU!(momentum, action, U, phi)
        for mu in eachindex(U)
            @test momentum[mu].a ≈ projected[mu].a rtol=1e-9
        end
    end

    P = initialize_TA_Gaugefields(U)
    Random.seed!(21)
    gauss_distribution!(P)
    predicted = real(sum(P[mu] * projected[mu] for mu in eachindex(U)))
    V = similar(U)
    E = similar(U[1])
    tmp = [similar(E), similar(E)]
    function shifted_action(step)
        for mu in eachindex(U)
            exptU!(E, step, P[mu], tmp)
            mul!(V[mu], E, U[mu])
        end
        set_wing_U!(V)
        return evaluate_FermiAction(action, V, phi)
    end
    h = 1e-4
    fd = (shifted_action(h) - shifted_action(-h)) / (2h)
    @test fd ≈ predicted rtol=1e-5 atol=1e-6
end

@testset "Legacy 2D boundary phases and color contractions" begin
    U = Initialize_Gaugefields(8, 1, 4, 4; condition="hot", randomnumber="Reproducible")
    for kind in ("Wilson", "Domainwall"), bc in ([1, -1], [1, 1])
        @testset "$kind bc=$bc" begin
            check_force(U, kind, bc)
        end
    end
end

@testset "4D domain-wall force with more colors than spins" begin
    U = gauge_configuration((2, 2, 2, 4); colors=8, start=:hot, seed=103)
    check_force(U, "Domainwall", [1, 1, 1, -1])
end

end
