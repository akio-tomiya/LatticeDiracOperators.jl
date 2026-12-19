module ShiftedCGTests
using Test, LinearAlgebra, LatticeDiracOperators, Gaugefields, LatticeMatrices, JACC
JACC.@init_backend
include("test_communicator.jl")
const DO = LatticeDiracOperators.Dirac_operators
const snapshots = Dict{String,Vector{Float64}}()

@testset "Shifted CG contracts and true residuals" begin
    b = ComplexF64[1, 2im, -3, 4-im]
    A = Diagonal([0.0, 0.2, 1.0, 5.0])
    shifts = [2.0, 0.001, 0.3, 0.001]
    xs = [fill(ComplexF64(NaN), length(b)) for _ in shifts]
    DO.shiftedcg(xs, shifts, A, b; eps=1e-22)
    for (x, shift) in zip(xs, shifts)
        @test norm((A + shift*I)*x - b)^2 <= 1e-22
        @test x ≈ (A + shift*I) \ b rtol=1e-12
    end
    # The five-argument API still returns the unshifted inverse in x.
    x = similar(b)
    B = A + I
    DO.shiftedcg(xs, shifts, x, B, b; eps=1e-22)
    @test x ≈ B \ b rtol=1e-12
    for (solution, shift) in zip(xs, shifts)
        @test norm((B + shift*I)*solution - b)^2 <= 1e-22
    end
    complex_shifts = ComplexF64[0.1+0.2im, -0.1im]
    complex_xs = [similar(b) for _ in complex_shifts]
    DO.shiftedcg(complex_xs, complex_shifts, x, B, b; eps=1e-22)
    @test x ≈ B \ b rtol=1e-12
    for (solution, shift) in zip(complex_xs, complex_shifts)
        @test norm((B + shift*I)*solution - b)^2 <= 1e-22
    end
    # A singular unshifted system cannot provide the promised x.
    @test_throws ErrorException DO.shiftedcg(xs, shifts, x, A, b; maxsteps=20)
    DO.shiftedcg(xs, shifts, x, A, b; seed_shift=minimum(shifts), eps=1e-22)
    @test x ≈ (A + minimum(shifts)*I) \ b rtol=1e-12
    DO.shiftedcg(xs, shifts, x, A, zero(b); seed_shift=minimum(shifts))
    @test iszero(norm(x)) && all(v -> iszero(norm(v)), xs)
    @test_throws ArgumentError DO.shiftedcg(xs, Float64[], A, b)
    @test_throws ArgumentError DO.shiftedcg(xs, [NaN], A, b)
    @test_throws ArgumentError DO.shiftedcg(xs, shifts, A, b; eps=0)
    @test_throws ErrorException DO.shiftedcg(xs, shifts, A, b; eps=1e-30, maxsteps=1)
end

@testset "Shift retirement and shared seed storage" begin
    A = Diagonal([0.5, 1.0, 4.0, 7.0])
    b = ComplexF64[1, 2im, -3, 4-im]
    # The seed need not be first or smallest. The largest shift reaches
    # tolerance on its first step, while the seed needs all four steps.
    shifts = [1e10, 1.0, 0.125, 1.0]
    xs = [similar(b) for _ in shifts]
    p = similar(b)
    directions = [similar(b), p, similar(b), p]
    workspace = (similar(b), p, similar(b), directions)
    for rhs in (b, zero(b), reverse(b))
        DO.shiftedcg(xs, shifts, xs[2], A, rhs; seed_shift=1.0, eps=1e-16, workspace)
        @test xs[2] == xs[4]
        for (x, shift) in zip(xs, shifts)
            @test norm((A + shift*I)*x - rhs)^2 <= 1e-16
        end
        # No next direction is needed after the first update.
        @test directions[1] == rhs
    end
    DO.shiftedcg([xs[1]], [1.0], xs[1], A, b; seed_shift=1.0, eps=1e-22)
    @test xs[1] ≈ (A + I) \ b
end

@testset "JACC shifted Wilson updates and real reductions" begin
    grid = (1, 1, 1, ldo_test_comm_size())
    dims = (4, 3, 2, 4grid[4])
    for layout in (StandardLayout(), EvenOddLayout(BlockedLayout{4}()))
        U = gauge_configuration(dims; colors=3, halo=1, start=:hot, seed=31,
            process_grid=grid, comm=LDO_TEST_COMM, verbose=0, layout)
        b = Initialize_pseudofermion_fields(U[1], "Wilson")
        gauss_distribution_fermion!(b; seed=23)
        A = DdagD_operator(U,b,Dict{String,Any}("Dirac_operator"=>"Wilson", "κ"=>0.13,
                                              "verbose_level"=>0))
        x, p, q, r = similar(b), similar(b), similar(b), similar(b)
        # A large shift retires early, leaving nonadjacent active directions.
        shifts = [0.75, 1e12, 0.125, 3.5, 1.5]
        xs = [similar(b) for _ in shifts]
        ps = [similar(b) for _ in shifts]
        work = DO._shiftedcg_workspace(A,b,shifts,0.125,x,r,p,q,xs,ps)
        @test DO._shiftedcg_workspace(A,b,complex.(shifts),0.125,x,r,p,q,xs,ps) === nothing
        if isdefined(JACC, :reducer)
            @test !isnothing(work)
            substitute_fermion!(p,b)
            mul!(q,A,p)
            before = convert_to_normalvector(q)
            flags = copy(A.dirac._temporary_fermi._data._flagusing)
            mark_halo_dirty!(p.f)
            DO._shiftedcg_product!(work,q,A,p)
            @test A.dirac._temporary_fermi._data._flagusing == flags
            @test convert_to_normalvector(q) ≈ before rtol=1e-12
            v = convert_to_normalvector(b)
            # Neither inner product may include padded faces or packed ghosts.
            d = DO._shiftedcg_dot!(work,p,q,0.125)
            @test d ≈ real(dot(v,before + 0.125v)) rtol=1e-12
            @test halo_is_dirty(q.f)
            substitute_fermion!(r,b)
            clear_fermion!(x; sethalo=true)
            rr = DO._cg_update!(work,x,r,p,q,0.2)
            expected = v - 0.2*(before + 0.125v)
            @test rr ≈ sum(abs2,expected) rtol=1e-12
            DO._shiftedcg_pair!(work,x,p,r,-0.3,0.4,0.9)
            @test halo_is_dirty(x.f) && halo_is_dirty(p.f)
            @test convert_to_normalvector(x) ≈ -0.1v rtol=1e-12
            @test convert_to_normalvector(p) ≈ 0.4v + 0.9expected rtol=1e-12
            for j in (1,2)
                substitute_fermion!(xs[j],x)
                substitute_fermion!(ps[j],b)
            end
            DO._shiftedcg_shared!(work,r,xs[1],ps[1],0.4,-0.5,0.1,
                                  xs[2],ps[2],-0.2,0.7,0.3)
            @test all(z -> halo_is_dirty(z.f), (xs[1],xs[2],ps[1],ps[2]))
            @test convert_to_normalvector(xs[1]) ≈ 0.3v rtol=1e-12
            @test convert_to_normalvector(xs[2]) ≈ -0.3v rtol=1e-12
            @test convert_to_normalvector(ps[1]) ≈ -0.5v + 0.1expected rtol=1e-12
            @test convert_to_normalvector(ps[2]) ≈ 0.7v + 0.3expected rtol=1e-12
            @test convert_to_normalvector(r) ≈ expected rtol=1e-12
        end
        for seed in (0.0, 0.125)
            target = 1e-20 * real(dot(b,b))
            DO.shiftedcg(xs, shifts, x, A, b; seed_shift=seed, eps=target,
                         workspace=(r,p,q,ps))
            for (solution, shift) in zip((x,xs...), (seed,shifts...))
                @test !halo_is_dirty(solution.f)
                mul!(r,A,solution)
                axpby!(shift,solution,1,r)
                axpby!(-1,b,1,r)
                @test real(dot(r,r)) <= target
            end
        end
    end
end

@testset "Massless Wilson shifted solves" begin
    shifts = LatticeDiracOperators.Rhmc.RHMC(-1//4; n=15).coeffs.β
    grid = (1, 1, 1, ldo_test_comm_size())
    for dims in ((4,4,4,4), (4,4,4,8))
        U = gauge_configuration(dims; colors=3, halo=1, start=:cold,
            process_grid=grid, comm=LDO_TEST_COMM, verbose=0)
        b = Initialize_pseudofermion_fields(U[1], "Wilson"; boundarycondition=[1,1,1,1])
        values = ComplexF64[1 + sin(i) + im*cos(2i) for i in 1:length(b)]
        substitute_fermion!(b, values)
        parameters = Dict{String,Any}("Dirac_operator"=>"Wilson", "κ"=>1/8,
            "boundarycondition"=>[1,1,1,1], "verbose_level"=>0)
        A = DdagD_operator(U, b, parameters)
        xs = [similar(b) for _ in shifts]
        target = 1e-20 * real(dot(b,b))
        DO.shiftedcg(xs, shifts, A, b; eps=target, maxsteps=3000)
        @test all(x -> !LatticeMatrices.halo_is_dirty(x.f), xs)
        r = similar(b)
        for (j, shift) in enumerate(shifts)
            mul!(r, A, xs[j])
            axpby!(shift, xs[j], 1, r)
            axpby!(-1, b, 1, r)
            residual = real(dot(r,r))
            @test residual <= target
            v = convert_to_normalvector(xs[j])
            snapshots["$(dims[end])-shift-$j"] = vcat(real.(v), imag.(v))
        end
        # An exactly constant spinor is a zero mode with known shifted solutions.
        substitute_fermion!(b, ones(ComplexF64, length(b)))
        DO.shiftedcg(xs, shifts, A, b; eps=1e-20 * real(dot(b,b)))
        for (solution, shift) in zip(xs, shifts)
            @test convert_to_normalvector(solution) ≈ fill(1/shift, length(b)) rtol=1e-11
        end
    end
end
end
