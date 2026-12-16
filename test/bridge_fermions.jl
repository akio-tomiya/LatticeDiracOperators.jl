module BridgeSpinorTests
using Test, LinearAlgebra
import JACC
JACC.@init_backend
using Gaugefields, LatticeDiracOperators
import LatticeMatrices
if get(ENV, "LDO_TEST_MPI", "false") == "true"
    using MPI
    MPI.Initialized() || MPI.Init()
end
const C = LatticeDiracOperators.Communication
const D = LatticeDiracOperators.Dirac_operators

@testset "Bridge++ Wilson and staggered spinors" begin
    comm = C.prepare_communicator(C.default_communicator())
    n = C.comm_size(comm)
    grid = n == 4 ? (2, 2, 1, 1) : (1, 1, 1, n)
    dims = (4, 4, 4, 8)
    pn = dims .÷ grid
    wall = DomainwallFermion_5D_Bridge(3, dims..., 4; PEs=grid, comm)
    wall[2,1,1,1,1,3,4] = 2 + 3im
    @test bridge_buffer(wall)[2,3,1,1,1,1,4] == 2 + 3im
    @test bridge_buffer(to_bridge(from_bridge(wall))) == wall.f
    @test norm(wall)^2 ≈ 13n
    @test_throws DimensionMismatch bridge_fermion(zeros(ComplexF64,3,4,2,2,2,2,1); comm)
    coords = Tuple(CartesianIndices(grid)[C.comm_rank(comm) + 1]) .- 1
    ranges = ntuple(d -> (coords[d]*pn[d]+1):((coords[d]+1)*pn[d]), 4)
    k = 1:(12 * prod(dims))
    reference = reshape(ComplexF64.(k, .-k), 3, 4, dims...)
    expected = vec(permutedims(reference, (1, 3, 4, 5, 6, 2)))
    raw = reference[:, :, ranges...]
    b = bridge_fermion(raw; PEs=grid, comm)
    @test bridge_buffer(b) === raw
    @test size(b) == (3, pn..., 4)
    @test b[2, 2, 1, 1, 2, 3] == raw[2, 3, 2, 1, 1, 2]
    @test b[:, 1, 1, 1, 1, :] == raw[:, :, 1, 1, 1, 1]
    @test b[4] == raw[1, 1, 2, 1, 1, 1]
    @test_throws BoundsError b[0]
    @test_throws DimensionMismatch bridge_fermion(raw[:, 1:3, :, :, :, :])
    dup = similar(b)
    substitute_fermion!(dup, b)
    @test bridge_buffer(dup) == raw
    clear_fermion!(dup)
    setvalue_fermion!(dup, 2im, 2, 4, 4, 4, 8, 3)
    @test sum(abs, bridge_buffer(dup)) == (all(coords .== grid .- 1) ? 2 : 0)
    @test !iszero(raw)
    substitute_fermion!(dup, expected)
    @test bridge_buffer(dup) == raw
    @test convert_to_normalvector(dup) == expected
    U = gauge_configuration(dims; backend=BridgeBackend(), process_grid=grid, comm)
    z = Initialize_pseudofermion_fields(U[1], "Wilson")
    @test z isa WilsonFermion_4D_Bridge
    @test z.PN == pn && z.coords == coords && iszero(bridge_buffer(z))
    staggered = Initialize_pseudofermion_fields(U[1], "staggered")
    @test staggered isa StaggeredFermion_4D_Bridge
    @test size(bridge_buffer(staggered)) == (3, 1, pn...)
    one = copy(raw[:, 1:1, :, :, :, :])
    st = bridge_fermion(one; PEs=grid, comm)
    @test bridge_buffer(st) === one
    @test st[2, 2, 1, 1, 2, 1] == one[2, 1, 2, 1, 1, 2]
    @test bridge_buffer(to_bridge(from_bridge(st))) == one
    for singleprecision in (false, true)
        sx = StaggeredFermion_4D_MPILattice(3, dims...; PEs=grid, comm, singleprecision)
        sy = from_bridge(st, sx)
        @test typeof(sy) == typeof(sx)
        @test bridge_buffer(to_bridge(sy)) == one
        x = WilsonFermion_4D_MPILattice(3, dims...; PEs=grid, comm, singleprecision)
        y = from_bridge(b, x)
        @test typeof(y) == typeof(x)
        @test !LatticeMatrices.halo_is_dirty(y.f)
        @test convert_to_normalvector(y) == expected
        @test bridge_buffer(to_bridge(y)) == raw
        substitute_fermion!(x, expected)
        substitute_fermion!(dup, x)
        @test bridge_buffer(dup) == raw
    end
    @test convert_to_normalvector(from_bridge(b)) == expected
    for field in (b, st)
        a, z = similar(field), similar(field)
        fill!(bridge_buffer(a), NaN)
        gauss_distribution_fermion!(a; seed=123, sweep=7)
        ref = from_bridge(field)
        gauss_distribution_fermion!(ref; seed=123, sweep=7)
        @test bridge_buffer(a) == bridge_buffer(to_bridge(ref))
        v = convert_to_normalvector(ref)
        @test convert_to_normalvector(a) == v
        substitute_fermion!(z, v)
        @test norm(z) ≈ norm(v)
        axpy!(2im, a, z)
        @test dot(a, z) ≈ (1+2im) * dot(v, v)
        axpby!(1, a, -1, z)
        add_fermion!(z, 2im, a)
        add_fermion!(z, 1, a, 1, a)
        @test convert_to_normalvector(z) ≈ 2v
        gauss_distribution_fermion!(z, () -> 0.5)
        @test all(isfinite, bridge_buffer(z))
    end
    if n == 1
        for x in (D.WilsonFermion_4D_nowing(3, dims...), WilsonFermion_4D_wing(3, dims...))
            y = from_bridge(b, x)
            @test y[3, 1, 2, 3, 4, 2] == raw[3, 2, 1, 2, 3, 4]
            @test bridge_buffer(to_bridge(y)) == raw
        end
        for accelerator in ("none", "JACC")
            x = D.WilsonFermion_4D_accelerator(3, dims..., (2, 2, 2, 2); accelerator)
            @test bridge_buffer(to_bridge(from_bridge(b, x))) == raw
        end
    else
        for T in (D.WilsonFermion_4D_mpi, D.WilsonFermion_4D_nowing_mpi)
            x = T(3, dims..., grid)
            @test bridge_buffer(to_bridge(from_bridge(b, x))) == raw
        end
    end
end
end
