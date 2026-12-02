module SSWilsonTests
using Test, LinearAlgebra, Random, Gaugefields, LatticeMatrices, LatticeDiracOperators, JACC
JACC.@init_backend
include("test_communicator.jl")
const DO = LatticeDiracOperators.Dirac_operators
const snapshots = Dict{String,Vector{ComplexF64}}()

@testset "Wilson Sakurai-Sugiura contour solves" begin
    dims = (2, 2, 2, 4)
    phases = [1, 1, 1, -1]
    legacy = Initialize_Gaugefields(3, 0, dims...;
        condition="hot", randomnumber="Reproducible")
    U = gauge_configuration(dims; colors=3, halo=1, start=:cold, verbose=0,
        process_grid=(1, 1, 1, ldo_test_comm_size()), comm=LDO_TEST_COMM)
    mktempdir() do dir
        path = joinpath(dir, "links.jld2")
        save_configuration(path, legacy)
        load_configuration!(U, path)
    end
    params = Dict{String,Any}("Dirac_operator" => "Wilson", "κ" => 0.12,
        "r" => 1.0, "boundarycondition" => phases, "verbose_level" => 0)
    x = Initialize_pseudofermion_fields(U[1], "Wilson"; nowing=true, boundarycondition=phases)
    D = Dirac_operator(U, x, params)
    xl = Initialize_pseudofermion_fields(legacy[1], "Wilson"; nowing=true)
    Dl = Dirac_operator(legacy, xl, params)
    dense = Matrix(construct_sparsematrix(Dl))
    @test Matrix(construct_sparsematrix(D)) ≈ dense atol=1e-14 rtol=0
    snapshots["matrix"] = vec(dense)
    exact = eigvals(dense)
    origin = 0.5 + 0im
    distances = sort(abs.(exact .- origin))
    radius = sqrt(distances[12] * distances[13])
    inside = sort(filter(z -> abs(z-origin) < radius, exact); by=imag)
    @test length(inside) == 12
    emptyfield = zero(x)
    @test iszero(convert_to_normalvector(emptyfield))
    @test !LatticeMatrices.halo_is_dirty(emptyfield.f)
    values = ComplexF64[sin(i)+im*cos(2i) for i in 1:length(x)]
    DO._ss_load_vector!(x, values)
    @test convert_to_normalvector(x) == values
    @test !LatticeMatrices.halo_is_dirty(x.f)

    # Both field representations must recover the same complete contour spectrum.
    # The stricter solve also checks that epsCG retains its squared-residual meaning.
    for (name, operator, field) in (("v1", D, x), ("legacy", Dl, xl))
        for (seed, options) in ((1, (;)), (2, (;)), (3, (;)),
            (1, (; L0=8, Nq=64, M=8, epsCG=1e-22, δ=1e-10)))
            rng = Xoshiro(seed)
            function load!(y, values)
                DO._ss_load_vector!(y, values)
                set_wing_fermion!(y)
                return y
            end
            z2!(y) = load!(y, ComplexF64.(rand(rng, (-1.0, 1.0), length(y))))
            gaussian!(y) = load!(y, randn(rng, ComplexF64, length(y)))
            found, residuals, vectors, count = eigensystem(operator, field,
                radius, origin, z2!, gaussian!; options...)
            @test count == length(inside)
            @test sort(found; by=imag) ≈ inside atol=1e-8 rtol=0
            @test all(isfinite, residuals)
            key = "$name/seed=$seed/strict=$(!isempty(options))"
            snapshots["$key/values"] = sort(found; by=imag)
            for (i, index) in enumerate(sortperm(found; by=imag))
                v = convert_to_normalvector(vectors[index])
                actual = norm(dense*v-found[index]*v)/norm(v)
                @test actual < 1e-8
                @test actual ≈ real(residuals[index]) atol=1e-12 rtol=1e-4
                v ./= norm(v)
                v .*= conj(v[argmax(abs.(v))]) / abs(v[argmax(abs.(v))])
                snapshots["$key/vector=$i"] = v
            end
        end
    end
end
end
