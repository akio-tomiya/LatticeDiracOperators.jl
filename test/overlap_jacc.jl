module ResidentShiftTests
import JACC
JACC.@init_backend
using Gaugefields, LatticeDiracOperators, LatticeMatrices, LinearAlgebra, Test
include("test_communicator.jl")
const DO = LatticeDiracOperators.Dirac_operators
const flat = convert_to_normalvector

function compare_poles(name)
    U = gauge_configuration((2, 2, 2, 2); halo = 1, process_grid = (1, 1, 1, 1),
                            comm = LDO_TEST_COMM, start = :hot, seed = 31, verbose = 0)
    x = Initialize_pseudofermion_fields(U[1], "Overlap")
    gauss_distribution_fermion!(x; seed = 72)
    p = Dict{String, Any}("Dirac_operator" => "Overlap", "mass" => 0.3, "M" => -1.,
        "lower_bound" => 0.1, "upper_bound" => 3.0, "sign_tolerance" => 1e-12,
        "number_of_poles" => 20, "verbose_level" => 0)
    old = Dirac_operator(U, x, p)
    D = name == :optimized ? Dirac_operator(U, x, merge(p, Dict("overlap_solver" => name))) :
                             DO._overlap_operator(U, x, p, name)
    @test old.overlap_solver == :standard
    @test D.overlap_solver == name
    @test D(U).overlap_solver == name
    b = flat(x)
    r, t = similar(x), similar(x)
    A = DO.DdagD_Wilson_operator(D.kernel)
    for n in (20, 1, 4, 5, 13)
        for d in (old, D)
            set_rational_parameters!(d; number_of_poles = n)
        end
        apply_sign!(t, old, x)
        apply_sign!(r, D, x)
        @test norm(flat(r)-flat(t)) <= 2e-11*norm(b)
        @test all(v -> !LatticeMatrices.halo_is_dirty(v.f), D.work.solutions)
        for (solution, shift) in zip(D.work.solutions, D.rational.shifts)
            mul!(t, A, solution)
            @test norm(flat(t)+shift*flat(solution)-b) <= 1.01e-12*norm(b)
        end
    end
    workspace = D.work
    set_rational_parameters!(D; upper_bound = 3.1)
    set_rational_parameters!(old; upper_bound = 3.1)
    mul!(t, old, x)
    mul!(r, D, x)
    @test D.work !== workspace
    @test flat(t) ≈ flat(r) rtol = 1e-11
    mul!(r, D', r)
    mul!(t, old', t)
    @test flat(t) ≈ flat(r) rtol = 1e-11
    @test flat(x) == b
    apply_sign!(r, D, zero(x))
    @test iszero(norm(flat(r)))
    set_rational_parameters!(D; sign_maxiter = 1)
    @test_throws ErrorException apply_sign!(r, D, x)
    set_rational_parameters!(D; sign_maxiter = 2000)
    apply_sign!(r, D, x)
    apply_sign!(t, old, x)
    @test flat(t) ≈ flat(r) rtol = 1e-11
end

# On a periodic cold lattice, constant spinors at zero momentum are
# exact eigenmodes of gamma5 W. Use both signs and a degenerate pair.
function check_projection()
    dims = (2, 2, 2, 4)
    U = gauge_configuration(dims; halo = 1, process_grid = (1, 1, 1, 1),
        comm = LDO_TEST_COMM, start = :cold, verbose = 0)
    x = Initialize_pseudofermion_fields(U[1], "Overlap"; boundarycondition = (1, 1, 1, 1))
    gauss_distribution_fermion!(x; seed = 47)
    params = Dict{String, Any}("Dirac_operator" => "Overlap", "M" => -1., "mass" => 0.5,
        "lower_bound" => 0.1, "upper_bound" => 3., "number_of_poles" => 5,
        "sign_tolerance" => 1e-12, "verbose_level" => 0)
    ref = Dirac_operator(U, x, params)
    modes = [similar(x) for _ in 1:3]
    values = [1/3, 1/3, -1/3]
    for (mode, (color, spin)) in zip(modes, ((1, 1), (2, 1), (1, 3)))
        a = zeros(ComplexF64, 3, dims..., 4)
        a[color, :, :, :, :, spin] .= inv(sqrt(prod(dims)))
        substitute_fermion!(mode, vec(a))
    end
    set_lowmodes!(ref, values, modes)
    y, z = similar(x), similar(x)
    for option in ("optimized", "mixed_precision")
        D = Dirac_operator(U, x, merge(params, Dict("overlap_solver"=>option)))
        mul!(y, D, x)
        previous = D.work
        set_lowmodes!(D, values, modes)
        apply_sign!(z, ref, x)
        substitute_fermion!(y, x)
        apply_sign!(y, D, y)
        @test D.work !== previous
        @test flat(y) ≈ flat(z) rtol = 1e-11
        @test !halo_is_dirty(y.f)
        for (u, lambda) in zip(modes, values)
            @test dot(u, y) ≈ sign(lambda)*dot(u, x) atol = 1e-11
        end
        mul!(z, ref', x)
        mul!(y, D', x)
        @test flat(y) ≈ flat(z) rtol = 1e-11
        @test isempty(D(U).modes)
        set_lowmodes!(D, nothing)
        V = gauge_configuration(dims; halo = 1, process_grid = (1, 1, 1, 1),
            comm = LDO_TEST_COMM, start = :hot, seed = 29, verbose = 0)
        copy_configuration!(U, V)
        mul!(y, D, x)
        mul!(z, ref(U), x)
        @test flat(y) ≈ flat(z) rtol = 1e-11
        # Restore the cold links for the other option.
        cold = gauge_configuration(dims; halo = 1, process_grid = (1, 1, 1, 1),
            comm = LDO_TEST_COMM, start = :cold, verbose = 0)
        copy_configuration!(U, cold)
    end
end

function check_selection()
    grid = (1, 1, 1, ldo_test_comm_size())
    U = gauge_configuration((2, 2, 2, 2grid[4]); halo=1, process_grid=grid,
        comm=LDO_TEST_COMM, start=:hot, seed=31, verbose=0)
    params = Dict{String,Any}("Dirac_operator"=>"Overlap", "M"=>-1., "mass"=>0.5,
        "lower_bound"=>0.1, "upper_bound"=>3., "number_of_poles"=>4, "verbose_level"=>0)
    x = Initialize_pseudofermion_fields(U[1], "Overlap")
    @test Dirac_operator(U,x,params).overlap_solver == :standard
    for value in (true, "unknown", :fused_multi_shift_cg, :device_projection,
                  "blocked_multi_shift_cg", :fused_outer_cg, "mixed_precision_cg")
        @test_throws ArgumentError Dirac_operator(U,x,merge(params,Dict("overlap_solver"=>value)))
    end
    for key in ("jacc_shifted", "jacc_projected", "jacc_blocked", "jacc_outer", "jacc_mixed")
        @test_throws ArgumentError Dirac_operator(U,x,merge(params,Dict(key=>true)))
    end
    for name in (:standard, :optimized, :mixed_precision), value in (name, String(name))
        p = merge(params,Dict("overlap_solver"=>value))
        if name == :standard || pkgversion(JACC) >= v"1.5.1"
            D = Dirac_operator(U,x,p)
            @test D.overlap_solver == D(U).overlap_solver == name
            @test DO._uses_blocked_shifts(D) == (name != :standard)
            @test DO._uses_outer_cg(D) == (name == :mixed_precision)
        else
            @test_throws ArgumentError Dirac_operator(U,x,p)
        end
    end
    if ldo_test_comm_size() == 1
        for b in (Initialize_pseudofermion_fields(U[1],"Overlap"; boundarycondition=(1,1,1,0)),
                  Initialize_pseudofermion_fields(U[1],"Overlap"; layout=EvenOddLayout()))
            @test Dirac_operator(U,b,params).overlap_solver == :standard
            for name in (:optimized, :mixed_precision)
                @test_throws ArgumentError Dirac_operator(U,b,merge(params,Dict("overlap_solver"=>name)))
            end
        end
    end
end

@testset "Overlap solver selection on $(JACC.backend)" begin
    check_selection()
end
if ldo_test_comm_size() == 1 && pkgversion(JACC) >= v"1.5.1"
    @testset "Resident overlap shifts on $(JACC.backend)" begin
        for name in (:fused_multi_shift_cg, :device_projection, :optimized)
            compare_poles(name)
        end
    end
    @testset "Projected JACC overlap on $(JACC.backend)" begin
        check_projection()
    end
end
end
