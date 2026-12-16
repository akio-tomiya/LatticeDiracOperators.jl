export BridgeWallOperator, apply_sign!, bridge_lowmodes, set_lowmodes!

"""Pauli-Villars ratio D5(m) inv(D5(1)). Its two raw factors are borrowed."""
struct BridgeWallOperator{T} <: Dirac_operator{4}
    D5DW::T
    D5DW_PV::T
end
struct BridgeWallAdjoint{T} <: Dirac_operators.Adjoint_Dirac_operator
    parent::T
end
struct BridgeWallNormal{T} <: DdagD_operator
    dirac::T
    owns_dirac::Bool
end
const _WallOp = Union{BridgeWallOperator,BridgeWallAdjoint,BridgeWallNormal}
_wall_parent(D::BridgeWallOperator) = D
_wall_parent(A::BridgeWallAdjoint) = A.parent
_wall_parent(A::BridgeWallNormal) = A.dirac
Base.adjoint(D::BridgeWallOperator) = BridgeWallAdjoint(D)
Base.adjoint(A::BridgeWallAdjoint) = A.parent
Base.adjoint(A::BridgeWallNormal) = A
DdagD_operator(D::BridgeWallOperator) = BridgeWallNormal(D,false)
function Base.:*(A::BridgeWallAdjoint, D::BridgeWallOperator)
    A.parent === D || throw(ArgumentError("expected the same wall operator"))
    return DdagD_operator(D)
end
Base.close(D::BridgeWallOperator) = (close(D.D5DW_PV); close(D.D5DW))
Base.close(A::BridgeWallNormal) = A.owns_dirac ? close(A.dirac) : nothing
Base.isopen(A::_WallOp) = isopen(_wall_parent(A).D5DW) && isopen(_wall_parent(A).D5DW_PV)
Base.size(A::_WallOp) = size(_wall_parent(A).D5DW)
Dirac_operators.get_boundarycondition(A::_WallOp) = Dirac_operators.get_boundarycondition(_wall_parent(A).D5DW)
_check_bridge_spinor(D::BridgeWallOperator,x) = _check_bridge_spinor(D.D5DW,x)

function _wall_operator(links, device; mass, kwargs...)
    function raw(m)
        s = BridgeSolver(links; mass=m, kwargs...)
        ctx = s.context
        try
            x = bridge_fermion(zeros(ComplexF64,3,4,ctx.PN...,s.chiral.layers); ctx.PEs,ctx.comm)
            return _bridge_operator(s,x,similar(x),similar(x),device)
        catch
            close(s)
            rethrow()
        end
    end
    d = raw(mass)
    try
        return BridgeWallOperator(d,raw(1.0))
    catch
        close(d)
        rethrow()
    end
end

function (D::BridgeWallOperator)(links::BridgeNativeGaugefield)
    d = D.D5DW(links)
    try
        return BridgeWallOperator(d, D.D5DW_PV(links))
    catch
        close(d)
        rethrow()
    end
end
function (D::BridgeWallOperator)(U)
    return to_bridge_native(U, D.D5DW.solver.context) do links
        D(links)
    end
end
function set_gauge!(D::BridgeWallOperator, links::BridgeNativeGaugefield)
    set_gauge!(D.D5DW,links)
    set_gauge!(D.D5DW_PV,links)
    return D
end
function set_gauge!(D::BridgeWallOperator, U)
    return to_bridge_native(U, D.D5DW.solver.context) do links
        set_gauge!(D,links)
    end
end
function set_parameters!(D::BridgeWallOperator; mass=D.D5DW.solver.mass, kwargs...)
    set_parameters!(D.D5DW; mass, kwargs...)
    isempty(kwargs) || set_parameters!(D.D5DW_PV; mass=1., kwargs...)
    return D
end
function set_solver_parameters!(D::BridgeWallOperator; kwargs...)
    set_solver_parameters!(D.D5DW; kwargs...)
    set_solver_parameters!(D.D5DW_PV; kwargs...)
    return D
end

# Both factors use upstream solves. DdagD CG also supports a single inverse
# via D^-1=(DdagD)^-1 Ddag or D^-dag=D (DdagD)^-1.
_wall_scratch(d,native) = native ? _native_buffers(d)[3] : d.work
function _wall_inverse!(out,d,b,dag)
    s = d.solver
    if s.method !== :CG
        return dag ? _bridge_adjoint_solve!(out,s,b) : _bridge_checked_solve!(out,d,b)
    end
    tmp = _wall_scratch(d,out isa BridgeNativeFermion)
    if dag
        result = _bridge_checked_solve!(tmp,d,b)
        _bridge_apply!(out,d,tmp)
    else
        _bridge_apply!(tmp,d',b)
        result = _bridge_checked_solve!(out,d,tmp)
    end
    return result
end

function _wall_step!(out, D, b, dag, inverse)
    d,p = D.D5DW, D.D5DW_PV
    left,right = inverse ? (p,d) : (d,p)
    tmp = _wall_scratch(left,out isa BridgeNativeFermion)
    if dag
        _bridge_apply!(tmp,left',b)
        return _wall_inverse!(out,right,tmp,true)
    end
    result = _wall_inverse!(tmp,right,b,false)
    _bridge_apply!(out,left,tmp)
    return result
end

function _wall_run!(y,A,x,inverse)
    D = _wall_parent(A)
    d,p = D.D5DW,D.D5DW_PV
    p.solver.mass == 1 && p.solver.chiral == d.solver.chiral && p.solver.boundary == d.solver.boundary ||
        throw(ArgumentError("inconsistent wall factors, update the ratio through set_parameters!"))
    native = x isa BridgeNativeFermion && y isa BridgeNativeFermion
    if native
        _solver_buffers(d.solver,y,x)
        out,b = y,x
    else
        out,b = _bridge_prepare!(d,y,x)
    end
    if A isa BridgeWallNormal
        tmp = out isa BridgeNativeFermion ? _native_buffers(p)[2] : p.solution
        r1 = _wall_step!(tmp,D,b,inverse,inverse)
        r2 = _wall_step!(out,D,tmp,!inverse,inverse)
        r = (converged=true, residual=max(r1.residual,r2.residual), nconv=r1.nconv+r2.nconv)
    else
        r = _wall_step!(out,D,b,A isa BridgeWallAdjoint,inverse)
    end
    native || _bridge_finish!(d,y,out)
    return inverse ? r : y
end

for Op in (BridgeWallOperator, BridgeWallAdjoint, BridgeWallNormal)
    @eval begin
        mul!(y::_JuliaSpinor{NC}, A::$Op, x::_JuliaSpinor{NC}) where {NC} = _wall_run!(y,A,x,false)
        solve_DinvX!(y::_JuliaSpinor{NC}, A::$Op, x::_JuliaSpinor{NC}) where {NC} = _wall_run!(y,A,x,true)
        mul!(y::BridgeNativeFermion, A::$Op, x::BridgeNativeFermion) = _wall_run!(y,A,x,false)
        solve_DinvX!(y::BridgeNativeFermion, A::$Op, x::BridgeNativeFermion) = _wall_run!(y,A,x,true)
    end
end
function solve_DinvX!(ys::AbstractVector, A::_WallOp, xs::AbstractVector)
    return _bridge_batch(solve_DinvX!,ys,A,xs,_wall_parent(A).D5DW.solver)
end

function import_domainwall_physical_source!(source5::_WallLattice,D::BridgeWallOperator,
                                             source4::WilsonFermion_4D_MPILattice)
    d = D.D5DW
    _check_bridge_spinor(d,source5)
    LatticeMatrices.domainwall_import_physical_source!(source5.f,source4.f)
    iszero(d.solver.chiral.c) && isempty(d.solver.chiral.cs) && return source5
    substitute_fermion!(d.source,source5)
    buf = bridge_buffer(d.source)
    rc = ccall(BridgePP.symbol(d.solver.context,:bridge_wall_source),Cint,
               (Ptr{Cvoid},Ptr{ComplexF64},Csize_t),bridge_handle(d.solver),buf,sizeof(buf))
    BridgePP.check_status(rc,:bridge_wall_source)
    return substitute_fermion!(source5,d.source)
end

function solve_domainwall_physical_propagator!(y5::_WallLattice,y4::WilsonFermion_4D_MPILattice,
                                              x5::_WallLattice,D::BridgeWallOperator,
                                              x4::WilsonFermion_4D_MPILattice)
    y5.f.A === x5.f.A && throw(ArgumentError("source and solution must not alias"))
    import_domainwall_physical_source!(x5,D,x4)
    d = D.D5DW
    dst, src = _bridge_prepare!(d, y5, x5)
    result = _wall_inverse!(dst, d, src, false)
    _bridge_finish!(d, y5, dst)
    LatticeMatrices.domainwall_export_physical_solution!(y4.f,y5.f)
    set_wing_fermion!(y4,collect(D.D5DW.solver.boundary))
    return result
end
solve_domainwall_physical_propagator!(y5::_WallLattice,y4::WilsonFermion_4D_MPILattice,
    D::BridgeWallOperator,x4::WilsonFermion_4D_MPILattice) =
    solve_domainwall_physical_propagator!(y5,y4,similar(y5),D,x4)

function _overlap(D)
    s = D.solver
    s.fermion === :Overlap || throw(ArgumentError("expected an overlap operator"))
    bridge_handle(s)
    return s
end

"""Apply the Bridge++ sign function of the normalized Hermitian Wilson kernel."""
function apply_sign!(out, D::BridgeDiracOperator, x)
    s = _overlap(D)
    native = out isa BridgeNativeFermion && x isa BridgeNativeFermion && out !== x
    y, b = native ? (out, x) : _bridge_prepare!(D, out, x)
    dst, src = _solver_buffers(s, y, b)
    op = dst isa Ptr ? :bridge_overlap_sign_native : :bridge_overlap_sign
    GC.@preserve y b BridgeFermionAPI.apply_operator!(s.context, bridge_handle(s), dst, src, op)
    return native ? out : _bridge_finish!(D, out, y)
end

function set_rational_parameters!(D::BridgeDiracOperator; kwargs...)
    _overlap(D)
    return set_parameters!(D; kwargs...)
end

struct BridgeLowModes{S}
    solver::S
    generation::Int
    values::Vector{Float64}
    count::Int
end

"""Compute low modes with Bridge++ IR Lanczos. Keep eigenvectors in native storage.
Choose nev large enough to converge at least one mode above threshold."""
function bridge_lowmodes(D::BridgeDiracOperator; nev=20, work=2nev, maxiter=1000,
                         tolerance=1e-10, threshold=_overlap(D).chiral.lower, seed=17)
    s = _overlap(D)
    gauss_distribution_fermion!(D.source; seed)
    values = zeros(Float64, 0 < nev < 16384 ? nev : 0)
    n = Ref{Cint}(0)
    setfield!(s,:generation,s.generation+1)
    rc = ccall(BridgePP.symbol(s.context,:bridge_overlap_modes),Cint,
        (Ptr{Cvoid},Cint,Cint,Cint,Cdouble,Cdouble,Ptr{ComplexF64},Ptr{Cdouble},Ref{Cint}),
        bridge_handle(s),BridgeFermionAPI.count_arg(nev),BridgeFermionAPI.count_arg(work),
        BridgeFermionAPI.count_arg(maxiter),tolerance,threshold,bridge_buffer(D.source),values,n)
    BridgePP.check_status(rc,:bridge_overlap_modes)
    return BridgeLowModes(s,s.generation,resize!(values,n[]),Int(n[]))
end
function set_lowmodes!(D::BridgeDiracOperator, modes::Union{BridgeLowModes,Nothing})
    s = _overlap(D)
    isnothing(modes) || (modes.solver === s && modes.generation == s.generation) ||
        throw(ArgumentError("modes belong to a different operator or an earlier configuration"))
    rc = ccall(BridgePP.symbol(s.context,:bridge_overlap_select),Cint,(Ptr{Cvoid},Cint),
               bridge_handle(s),isnothing(modes) ? 0 : modes.count)
    BridgePP.check_status(rc,:bridge_overlap_select)
    return D
end
