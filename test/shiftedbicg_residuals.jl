module ShiftedBiCGResidualTests
using LatticeDiracOperators, LinearAlgebra, Test
const DO = LatticeDiracOperators.Dirac_operators

@testset "Shifted BiCG true residuals for ordinary vectors" begin
    n = 12
    A = Matrix(Tridiagonal(fill(-0.3+0.1im,n-1),
        [0.4+0.01i+0.07im*i for i in 1:n],fill(0.2-0.05im,n-1)))
    b = ComplexF64[sin(i)+im*cos(2i) for i in 1:n]
    shifts = [0.1+0.2im,-0.35+0.3im,10.0+0im]
    solutions = DO.shiftedbicg_2003(shifts,A,b;eps=1e-24,verboselevel=0)
    @test length(solutions) == length(shifts)
    for (shift,x) in zip(shifts,solutions)
        shifted = A + shift*I
        @test x ≈ shifted\b rtol=1e-10 atol=1e-11
        @test norm(shifted*x-b)/norm(b) < 1e-10
    end
end

@testset "Shifted BiCG seed and breakdown handling" begin
    A = ComplexF64[0 0; 0 2]
    b = ComplexF64[1, 0]
    shifts = [1+im, 2-im]
    solutions = DO.shiftedbicg_2003(shifts, A, b; eps=1e-24, verboselevel=0)
    for (shift, x) in zip(shifts, solutions)
        @test norm((A+shift*I)*x-b)^2 < 1e-24
    end
    @test isempty(DO.shiftedbicg_2003(ComplexF64[], A, b; verboselevel=0))
    @test all(iszero, DO.shiftedbicg_2003(shifts, A, zero(b); verboselevel=0))
    @test_throws ArgumentError DO.shiftedbicg_2003(shifts, A, b; eps=0)
    @test_throws ArgumentError DO.shiftedbicg_2003([NaN], A, b)
    @test_throws ArgumentError DO.shiftedbicg_2003(shifts, A, b; seed_shift=Inf)
    @test_throws ArgumentError DO.shiftedbicg_2003(shifts, A, b; maxsteps=-1)
    @test_throws ErrorException DO.shiftedbicg_2003(shifts, A, b; maxsteps=0)
    # An inconsistent singular system must fail explicitly, without returning NaNs.
    err = try
        DO.shiftedbicg_2003([0im], A, b; verboselevel=0)
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    @test occursin("breakdown", sprint(showerror, err))
    @test occursin("true residual", sprint(showerror, err))
end
end
