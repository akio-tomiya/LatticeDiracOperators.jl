module OperatorParameterTests
import JACC
JACC.@init_backend
using Test, Gaugefields, LatticeDiracOperators, LinearAlgebra
import LatticeMatrices
include(joinpath(@__DIR__, "test_communicator.jl"))

function compare_parameter_product(A, ref, x)
    y, expected = similar(x), similar(x)
    mul!(y, A, x)
    mul!(expected, ref, x)
    core = ntuple(i -> y.f.nw+1:y.f.nw+y.f.PN[i], length(y.f.PN))
    values(v) = Array(view(v.f.A, :, :, core...))
    @test values(y) ≈ values(expected) rtol=1e-11
end

function check_parameter_update(U, family)
    wilson = family in ("Wilson", "WilsonClover")
    x = Initialize_pseudofermion_fields(U[1], wilson ? "Wilson" : "staggered")
    gauss_distribution_fermion!(x; seed=47)
    p = Dict{String,Any}("Dirac_operator"=>family, "mass"=>0.3, "κ"=>0.08, "verbose_level"=>0)
    A = DdagD_operator(U, x, p)
    D = A.dirac
    adj = D'
    original = D(U)
    work = D._temporary_fermi
    if wilson
        p["κ"] = 0.11
        if family == "WilsonClover"
            p["cSW"] = 1.24
            @test set_parameters!(D; κ=p["κ"], cSW=p["cSW"]) === D
        else
            @test_throws ArgumentError set_parameters!(D; kappa=0.7, csw=1)
            @test D.κ == 0.08
            @test set_parameters!(D; kappa=p["κ"]) === D
        end
        @test all(==(0.11), D.hopp) && all(==(0.11), D.hopm)
        @test original.κ == 0.08 && all(==(0.08), original.hopp)
    else
        p["mass"] = 0.5
        @test_throws ArgumentError set_parameters!(D; mass=NaN)
        @test D.mass == 0.3
        if family == "HISQ"
            p["naik_epsilon"] = -0.06
            set_parameters!(D; mass=p["mass"], naik_epsilon=p["naik_epsilon"])
        else
            set_parameters!(D; mass=p["mass"])
        end
        @test original.mass == 0.3
    end
    @test D._temporary_fermi === work
    @test_throws ArgumentError set_parameters!(D; boundary=(1,1,1,2))
    @test set_solver_parameters!(D; maxiter=300, tolerance=1e-9) === D
    @test_throws ArgumentError set_solver_parameters!(D; maxiter=0, eps_CG=0.4)
    @test D.MaxCGstep == 300 && D.eps_CG ≈ 1e-18
    ref = DdagD_operator(U, x, p)
    compare_parameter_product(D, ref.dirac, x)
    compare_parameter_product(adj, ref.dirac', x)
    compare_parameter_product(A, ref, x)
    if family != "HISQ"
        bc = (1,1,1,1)
        set_parameters!(D; boundary=bc)
        periodic = similar(x; boundarycondition=bc)
        gauss_distribution_fermion!(periodic; seed=47)
        p["boundarycondition"] = bc
        compare_parameter_product(A, DdagD_operator(U, periodic, p), periodic)
        @test D._temporary_fermi !== work
        @test original._temporary_fermi === work
    end
end

function check_wall_update(U, family)
    x = Initialize_pseudofermion_fields(U[1], family; L5=2)
    gauss_distribution_fermion!(x; seed=47)
    p = Dict{String,Any}("Dirac_operator"=>family, "mass"=>0.2, "L5"=>2,
                         "verbose_level"=>0, "evenodd"=>family=="GeneralizedDomainwall")
    D = Dirac_operator(U, x, p)
    p["mass"], p["M"] = 0.37, -1.1
    if family == "GeneralizedDomainwall"
        p["bs"] = [1.3,1.4]
        @test_throws DimensionMismatch set_parameters!(D; mass=0.9, bs=[0.2])
        @test D.mass == 0.2
        set_parameters!(D; mass=p["mass"], M=p["M"], bs=p["bs"])
    elseif family == "MobiusDomainwall"
        p["b"] = 1.7
        set_parameters!(D; mass=p["mass"], M=p["M"], b=p["b"])
    else
        set_parameters!(D; mass=p["mass"], M=p["M"])
    end
    set_solver_parameters!(D; MaxCGstep=400, eps_CG=1e-16)
    @test D.mass == D.D5DW.mass == p["mass"]
    @test D.D5DW_PV.mass == 1
    @test D.eps_CG == D.D5DW.eps_CG == D.D5DW_PV.eps_CG == 1e-16
    @test D.MaxCGstep == D.D5DW.MaxCGstep == D.D5DW_PV.MaxCGstep == 400
    ref = Dirac_operator(U, x, p)
    compare_parameter_product(D.D5DW, ref.D5DW, x)
    compare_parameter_product(D.D5DW_PV, ref.D5DW_PV, x)
    if family == "GeneralizedDomainwall"
        for key in (:lower, :upper, :lower_adjoint, :upper_adjoint)
            @test Array(getproperty(D.D5DW.eo_cache, key)) ≈ Array(getproperty(ref.D5DW.eo_cache, key))
        end
    end
end

@testset "Julia Dirac operator parameter updates" begin
    n = ldo_test_comm_size()
    LatticeMatrices.select_device_by_mpi_rank!(LDO_TEST_COMM)
    grid = (n,1,1,1)
    U = gauge_configuration((4*n,4,4,4); process_grid=grid, start=:hot, seed=31, verbose=0)
    for family in ("staggered", "Wilson", "WilsonClover")
        @testset "$family" begin
            check_parameter_update(U, family)
        end
    end
    for family in ("Domainwall", "MobiusDomainwall", "GeneralizedDomainwall")
        @testset "$family" begin
            check_wall_update(U, family)
        end
    end
    @testset "HISQ" begin
        links = gauge_configuration((4*n,4,4,4); process_grid=grid, start=:hot,
                                    halo=3, seed=31, verbose=0)
        check_parameter_update(links, "HISQ")
    end
end

end
