module FermionLayoutTests
import JACC
JACC.@init_backend
using Gaugefields, LatticeDiracOperators, LatticeMatrices, LinearAlgebra, Test
include("test_communicator.jl")

function apply(U, x, family)
    params = Dict{String,Any}("Dirac_operator"=>family, "κ"=>0.08, "mass"=>0.1,
        "L5"=>2, "M"=>-1.0, "b"=>1.0, "c"=>1.0, "verbose_level"=>0)
    D = Dirac_operator(U,x,params)
    op = x isa DomainwallFermion_5D_MPILattice ? D.D5DW : D
    y = similar(x)
    mul!(y,op,x)
    return Array(y.f.A)
end

@testset "Fermion storage on $(JACC.backend)" begin
    grid = (1,1,1,ldo_test_comm_size())
    dims = (4,2,2,2 * grid[4])
    U = gauge_configuration(dims; halo=1, process_grid=grid, comm=LDO_TEST_COMM,
        start=:hot, seed=31, verbose=0)
    w = Initialize_pseudofermion_fields(U[1],"Wilson")
    @test w.f isa LatticeMatrices.LatticeMatrix_standard
    @test typeof(w) === typeof(similar(w))
    @testset "Inherit gauge layout unless overridden" begin
        links(layout) = gauge_configuration(dims; halo=1, process_grid=grid,
            comm=LDO_TEST_COMM, start=:hot, seed=31, verbose=0, layout)
        standard = Initialize_pseudofermion_fields(links(StandardLayout())[1], "Wilson")
        @test standard.f isa LatticeMatrices.LatticeMatrix_general
        @test lattice_layout(standard) === StandardLayout()
        layout = EvenOddLayout(BlockedLayout{4}())
        V = links(layout)
        for family in ("Wilson", "Overlap", "staggered", "Domainwall",
                       "MobiusDomainwall", "GeneralizedDomainwall")
            x = Initialize_pseudofermion_fields(V[1], family; L5=2)
            expected = x isa DomainwallFermion_5D_MPILattice ?
                EvenOddLayout(BlockedLayout{4}(); parity_ndims=4) : layout
            @test lattice_layout(x) === expected
            @test typeof(similar(x)) === typeof(x)
            native = Initialize_pseudofermion_fields(V[1], family; L5=2, layout=nothing)
            @test native.f isa LatticeMatrices.LatticeMatrix_standard
            other = Initialize_pseudofermion_fields(V[1], family; L5=2, layout=SiteFirstLayout())
            @test lattice_layout(other) === SiteFirstLayout()
        end
        x = Initialize_pseudofermion_fields(V[1], "Wilson")
        gauss_distribution_fermion!(x; seed=23)
        ref = reorder!(similar(w), x)
        @test apply(V,x,"Wilson") ≈ apply(U,ref,"Wilson")
    end
    gauss_distribution_fermion!(w; seed=23)
    @test_throws ArgumentError similar(w; layout=BlockedLayout{7}())
    for layout in (StandardLayout(), SiteFirstLayout(), BlockedLayout{8}(),
                   SplitComplexLayout{8}(), EvenOddLayout())
        x = similar(w; layout)
        @test lattice_layout(x) === layout
        @test typeof(similar(x)) === typeof(x)
        @test layout_storage(x) === layout_storage(x.f)
        @test reorder!(x,w) === x
        @test Array(x.f.A) == Array(w.f.A)
        @test !halo_is_dirty(x.f)
        y = similar(x; layout=nothing)
        @test typeof(y) === typeof(w)
        substitute_fermion!(y,x)
        @test Array(y.f.A) == Array(w.f.A)
    end

    eo4 = EvenOddLayout(BlockedLayout{4}(); parity_ndims=4)
    split = EvenOddLayout(SplitComplexLayout{8}())
    for (family,layout) in (("Wilson",split), ("staggered",SiteFirstLayout()),
            ("Domainwall",eo4), ("MobiusDomainwall",eo4), ("GeneralizedDomainwall",eo4))
        @testset "$family" begin
            native = Initialize_pseudofermion_fields(U[1],family; L5=2)
            x = Initialize_pseudofermion_fields(U[1],family; L5=2,layout)
            @test lattice_layout(x) === layout
            @test typeof(similar(x)) === typeof(x)
            @test x.f.phases == native.f.phases
            gauss_distribution_fermion!(native; seed=10)
            gauss_distribution_fermion!(x; seed=10)
            @test Array(x.f.A) == Array(native.f.A)
            @test apply(U,x,family) ≈ apply(U,native,family)
            @test bridge_buffer(to_bridge(x)) == bridge_buffer(to_bridge(native))
            clear_fermion!(x)
            substitute_fermion!(x,to_bridge(native))
            @test Array(x.f.A) ≈ Array(native.f.A)
        end
    end

    x = Initialize_pseudofermion_fields(U[1],"Overlap"; layout=split)
    substitute_fermion!(x,convert_to_normalvector(w))
    @test dot(x,w) ≈ dot(w,w)
    @test convert_to_normalvector(x) == convert_to_normalvector(w)
    # The Wilson force contracts spinor pairs into a link with its own layout.
    packed_product, reference = similar(U[1]), similar(U[1])
    mul!(packed_product,x,x)
    mul!(reference,w,w)
    @test gather_and_bcast_matrix(packed_product.U) ≈ gather_and_bcast_matrix(reference.U)
    params = Dict{String,Any}("Dirac_operator"=>"Wilson", "κ"=>0.08, "method_CG"=>"cg",
        "eps_CG"=>1e-22, "verbose_level"=>0)
    H = DdagD_operator(U,x,params)
    y = similar(x)
    D = H.dirac
    expected = similar(x)
    mul!(expected,D,x)
    clear_fermion!(y)
    xe, xo = evenodd_view(x,true), evenodd_view(x,false)
    ye, yo = evenodd_view(y,true), evenodd_view(y,false)
    @test_throws ArgumentError wilson_hop!(ye,D,xe)
    wilson_hop!(ye,D,xo)
    @test iszero(dot(yo,yo))
    wilson_hop!(yo,D,xe)
    @test halo_is_dirty(y.f)
    axpby!(1.0,xe,-1.0,ye)
    axpby!(1.0,xo,-1.0,yo)
    set_wing_fermion!(y)
    @test Array(y.f.A) ≈ Array(expected.f.A)
    substitute_fermion!(y,x)
    solve_DinvX!(y,H,x)
    @test !halo_is_dirty(y.f)
    z = similar(x)
    mul!(z,H,y)
    @test Array(z.f.A) ≈ Array(x.f.A) rtol=1e-11
    @test_throws DimensionMismatch reorder!(x,Initialize_pseudofermion_fields(U[1],"staggered"))

    g = GeneralFermion(3,4,dims,grid; comm0=LDO_TEST_COMM,layout=split)
    @test lattice_layout(g) === split
    @test typeof(similar(g)) === typeof(g)
    reorder!(g,w)
    a = similar(g; layout=nothing)
    reorder!(a,g)
    @test Array(a.field.A) == Array(w.f.A)
end
end
