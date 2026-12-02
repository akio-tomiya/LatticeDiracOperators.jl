import JACC
JACC.@init_backend
using Test, LinearAlgebra, SparseArrays, Gaugefields, LatticeDiracOperators

module SparseMatrixFailureFixture
import LatticeDiracOperators.Dirac_operators as DO
import LinearAlgebra
struct FailingOperator{D} <: DO.Operator
    parent::D
end
Base.size(D::FailingOperator) = size(D.parent)
DO.get_temporaryvectors_forCG(D::FailingOperator) = DO.get_temporaryvectors_forCG(D.parent)
DO.get_boundarycondition(D::FailingOperator) = DO.get_boundarycondition(D.parent)
LinearAlgebra.mul!(out::DO.AbstractFermionfields, D::FailingOperator,
    input::DO.AbstractFermionfields) = error("injected matrix application failure")
end

# Build an independent reference through the historical scalar field API.
function scalar_matrix_reference(D, field)
    input, output = similar(field), similar(field)
    result = zeros(ComplexF64, size(D))
    for j in axes(result, 2)
        clear_fermion!(input)
        input[j] = 1
        set_wing_fermion!(input, LatticeDiracOperators.Dirac_operators.get_boundarycondition(D))
        mul!(output, D, input)
        for i in axes(result, 1)
            result[i, j] = output[i]
        end
    end
    return result
end

function test_sparsematrix(; process_grid=(1, 1, 1, 1))
    DO = LatticeDiracOperators.Dirac_operators
    snapshots = Dict{String,Matrix{ComplexF64}}()
    lattice = (2, 2, 2, 4)
    # Each rank creates the same reproducible legacy fixture locally.
    legacy = Initialize_Gaugefields(3, 0, lattice...;
        condition="hot", randomnumber="Reproducible")
    mktempdir() do dir
        path = joinpath(dir, "links.jld2")
        save_configuration(path, legacy)
        @testset "Sparse matrices from v1 fields" begin
            for T in (ComplexF64, ComplexF32), phases in ([1, 1, 1, -1], [1, 1, 1, 1])
                U = gauge_configuration(lattice; colors=3, start=:cold,
                    eltype=T, process_grid, verbose=0)
                load_configuration!(U, path)
                for formulation in ("Wilson", "staggered")
                    @testset "$T $phases $formulation" begin
                        params = Dict{String,Any}("Dirac_operator" => formulation,
                            "κ" => 0.12, "mass" => 0.2, "r" => 1.0,
                            "boundarycondition" => phases, "verbose_level" => 0)
                        field = Initialize_pseudofermion_fields(U[1], formulation;
                            nowing=true, boundarycondition=phases)
                        oldfield = Initialize_pseudofermion_fields(legacy[1], formulation;
                            nowing=true, boundarycondition=phases)
                        D = Dirac_operator(U, field, params)
                        Dold = Dirac_operator(legacy, oldfield, params)
                        reference = scalar_matrix_reference(Dold, oldfield)
                        matrix = construct_sparsematrix(D)
                        tol = T == ComplexF64 ? 2e-13 : 2e-6
                        @test matrix isa SparseMatrixCSC{ComplexF64,Int}
                        @test size(matrix) == (length(field), length(field))
                        @test maximum(abs, matrix - reference) < tol
                        @test construct_sparsematrix(Dold) ≈ reference atol=2e-13 rtol=0
                        @test all(!iszero, nonzeros(matrix))
                        # Distinct complex values check ordering, bulk transfer, and
                        # the action across process and antiperiodic boundaries.
                        values = T[sin(i) + im*cos(2i) for i in 1:length(field)]
                        @test substitute_fermion!(field, values) === field
                        @test convert_to_normalvector(field) == values
                        @test eltype(convert_to_normalvector(field)) == T
                        @test_throws DimensionMismatch substitute_fermion!(field, values[1:end-1])
                        output = similar(field)
                        mul!(output, D, field)
                        @test maximum(abs, matrix * values - convert_to_normalvector(output)) < 10tol
                        @test sort(abs.(eigvals(Matrix(matrix)))) ≈
                            sort(abs.(eigvals(reference))) atol=20tol rtol=0
                        pool = DO.get_temporaryvectors_forCG(D)
                        _, held = DO.get_temp(pool)
                        before = copy(pool._data._flagusing)
                        @test_throws ErrorException construct_sparsematrix(
                            SparseMatrixFailureFixture.FailingOperator(D))
                        @test pool._data._flagusing == before
                        @test construct_sparsematrix(D) ≈ matrix atol=tol rtol=0
                        @test pool._data._flagusing == before
                        DO.unused!(pool, held)
                        snapshots["$T/$phases/$formulation"] = Matrix(matrix)
                    end
                end
            end
        end
    end
    return snapshots
end
