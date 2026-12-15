# Run with the standalone Gaugefields wrapper, in a fresh process.
using Gaugefields, LatticeDiracOperators, Test

@testset "Gauge-only wrapper" begin
    U = gauge_configuration((4, 4, 4, 8); backend=BridgeBackend())
    b = Initialize_pseudofermion_fields(U[1], "Wilson")
    ctx = BridgeContext(only(ARGS), U)
    to_bridge_native(U, ctx) do g
        @test_throws "libbridge_ldo.so" to_bridge_native(b, ctx)
        @test_throws "libbridge_ldo.so" BridgeSolver(g; kappa=0.08)
        @test_throws "libbridge_ldo.so" bridge_solvers(ctx)
        @test bridge_buffer(to_bridge(g)) == bridge_buffer(U)
    end
    close(ctx)
end
