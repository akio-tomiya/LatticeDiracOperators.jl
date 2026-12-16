using Test

@testset "Bridge++ Wilson solve against the Julia operator" begin
    include("../../examples/bridgepp/wilson_solver.jl")
    @test result.converged && result.residual <= tol
    @test residual <= tol
    @test error_x < 1e-10
end
