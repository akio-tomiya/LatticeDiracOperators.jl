# Reuse a JACC reduction workspace across the two global sums per iteration.
struct _WilsonCG{R}
    reduction::R
end

function _cg_workspace(A::DdagD_Wilson_operator{4,T,F,<:Wilson_Dirac_operator_improved},
                       x::WilsonFermion_4D_MPILattice{3}) where {T,F}
    D = A.dirac
    if !(D.D isa WilsonDiracOperator4D && isone(D.factor) &&
         eltype(layout_storage(x.f)) === ComplexF64 && x.f.nw == 1 && x.f.NC2 == 4 &&
         length(layout_storage(x.f)) <= typemax(Int32) && isdefined(JACC, :reducer))
        return nothing
    end
    return _WilsonCG(JACC.reducer(Float64, _cg_count(x.f), +))
end

# LM 1.3.0 passes the time-split stencil through an unspecialized Function
# argument. Bind the kernel type before the JACC loop, keeping the same
# projected exchange. Only private CG scratch can hold these partial halos.
function _cg_time_step!(out, D, src, sign, kernel::K) where {K}
    LatticeMatrices._wilson_projected_time!(src, sign)
    U = D.U
    LatticeMatrices.parallel_for_mutating!(out, JACC.launch_spec(sync=false), prod(src.PN), kernel,
        out.A, U[1].A, U[2].A, U[3].A, U[4].A, D.κ, src.A, Val(3), Val(1), src.indexer)
    return nothing
end

function _cg_product!(::_WilsonCG, q, A, p, tmp)
    D = A.dirac.D
    x = p.f
    if x.dims[4] > 1 && all(isone, x.dims[1:3]) &&
       isdefined(LatticeMatrices, :_wilson_projected_time!) &&
       isdefined(LatticeMatrices, :_wilson_compact_faces) && LatticeMatrices._wilson_compact_faces(x)
        foreach(LatticeMatrices.ensure_halo!, D.U)
        _mark_halo_dirty!(x)
        _cg_time_step!(tmp.f, D, x, -1, LatticeMatrices.kernel_WilsonDiracOperator4D!)
        _cg_time_step!(q.f, D, tmp.f, 1, LatticeMatrices.kernel_adjoint_WilsonDiracOperator4D!)
    else
        LatticeMatrices.wilson_normal_scratch!(q.f, D, x, tmp.f)
    end
    return nothing
end
_cg_finish!(::_WilsonCG, x) = LatticeMatrices.ensure_halo!(x.f)

# Threads can vectorize an entire contiguous x row. Keep per-component
# parallelism for devices, and skip the padding in both cases.
_cg_count(f) = JACC.backend == "threads" ? prod(f.PN[2:4]) : 12prod(f.PN)
function _cg_dims(f)
    if lattice_layout(f) isa StandardLayout
        return JACC.backend == "threads" ? f.PN : Val(Int32.(f.PN))
    end
    # The packed core precedes all ghosts. CG uses only real coefficients
    # and real inner products, so even split real/imaginary lanes can be
    # processed in physical pairs when all operands share the permutation.
    return JACC.backend == "threads" ? (12 * f.PN[1],) : Val(nothing)
end

@inline _cg_row(i, (width,)::Tuple{Int}) = (i-1)*width+1:i*width
@inline _cg_component(i, ::Val{nothing}) = i

@inline function _cg_row(i, dims::NTuple{4,Int})
    nx, ny, nz, _ = dims
    zt, y = divrem(i-1, ny)
    t, z = divrem(zt, nz)
    offset = 12 * (1 + (nx+2) * (y+1 + (ny+2) * (z+1 + (nz+2) * (t+1))))
    return offset+1:offset+12nx
end

# Consecutive iterations visit adjacent spin-colour components. Skip all
# padded cells, including edges and corners, in both inner products.
@inline function _cg_component(i, ::Val{dims}) where dims
    nx, ny, nz, nt = dims
    j = Int32(i) - Int32(1)
    row = Int32(12) * nx
    yzt = j ÷ row
    zt = yzt ÷ ny
    t = zt ÷ nz
    rowpad = Int32(12) * (nx + Int32(2))
    plane = rowpad * (ny + Int32(2))
    volume = plane * (nz + Int32(2))
    return Int32(i) + Int32(12) * (Int32(1) + Int32(2) * yzt) +
        rowpad * (Int32(1) + Int32(2) * zt) +
        plane * (Int32(1) + Int32(2) * t) + volume
end

@inline _cg_real_dot(i, dims::Val, p, q) =
    _cg_real_dot_at(_cg_component(i, dims), p, q)

@inline function _cg_real_dot(i, dims::Tuple, p, q)
    total = 0.0
    @simd for j in _cg_row(i, dims)
        total += _cg_real_dot_at(j, p, q)
    end
    return total
end

@inline function _cg_real_dot_at(j, p, q)
    @inbounds a, b = p[j], q[j]
    return muladd(real(a), real(b), imag(a) * imag(b))
end

@inline _cg_update_norm!(i, dims::Val, x, r, p, q, α) =
    _cg_update_norm_at!(_cg_component(i, dims), x, r, p, q, α)

@inline function _cg_update_norm!(i, dims::Tuple, x, r, p, q, α)
    total = 0.0
    @simd for j in _cg_row(i, dims)
        total += _cg_update_norm_at!(j, x, r, p, q, α)
    end
    return total
end

@inline function _cg_update_norm_at!(j, x, r, p, q, α)
    @inbounds begin
        x[j] = muladd(α, p[j], x[j])
        v = muladd(-α, q[j], r[j])
        r[j] = v
    end
    return abs2(v)
end

@inline _cg_direction_kernel!(i, dims::Val, p, r, β) =
    _cg_direction_kernel_at!(_cg_component(i, dims), p, r, β)

@inline function _cg_direction_kernel!(i, dims::Tuple, p, r, β)
    @simd for j in _cg_row(i, dims)
        _cg_direction_kernel_at!(j, p, r, β)
    end
    return nothing
end

@inline function _cg_direction_kernel_at!(j, p, r, β)
    @inbounds p[j] = muladd(β, p[j], r[j])
    return nothing
end

function _cg_sum(work, field, kernel, args...)
    work.reduction(kernel, _cg_dims(field), args...)
    value = LatticeMatrices._allreduce_sum(JACC.get_result(work.reduction), field.comm)
    isfinite(value) || error("Non-finite Wilson CG reduction")
    return value
end

# D†D is Hermitian, so both CG coefficients are real.
_cg_dot(work::_WilsonCG, p, q) = _cg_sum(work, p.f, _cg_real_dot, layout_storage(p), layout_storage(q))

function _cg_update!(work::_WilsonCG, x, res, p, q, α)
    _mark_halo_dirty!(x.f)
    _mark_halo_dirty!(res.f)
    return _cg_sum(work, res.f, _cg_update_norm!, layout_storage(x), layout_storage(res),
                   layout_storage(p), layout_storage(q), α)
end

function _cg_direction!(::_WilsonCG, p, res, β)
    _mark_halo_dirty!(p.f)
    JACC.parallel_for(JACC.launch_spec(sync=false), _cg_count(p.f), _cg_direction_kernel!,
                      _cg_dims(p.f), layout_storage(p), layout_storage(res), β)
end

function _cg_initial!(::_WilsonCG, res, p, tmp, q, A, x, b)
    _check_operator_field_boundaries(A, x, b)
    for field in (x, b)
        field.f.PN == p.f.PN && field.f.nw == p.f.nw &&
            field.f.NC1 == p.f.NC1 && field.f.NC2 == p.f.NC2 &&
            lattice_layout(field) === lattice_layout(p) ||
            throw(ArgumentError("Wilson CG requires matching spinor layouts and local geometry"))
    end
    D = A.dirac.D
    mul!(tmp.f, D, x.f)
    mul!(q.f, D', tmp.f)
    _mark_halo_dirty!(p.f)
    _mark_halo_dirty!(res.f)
    JACC.parallel_for(JACC.launch_spec(sync=false), _cg_count(p.f), _cg_initial_kernel!,
                      _cg_dims(p.f), layout_storage(p), layout_storage(res),
                      layout_storage(b), layout_storage(q))
end

@inline _cg_initial_kernel!(i, dims::Val, p, r, b, q) =
    _cg_initial_kernel_at!(_cg_component(i, dims), p, r, b, q)

@inline function _cg_initial_kernel!(i, dims::Tuple, p, r, b, q)
    @simd for j in _cg_row(i, dims)
        _cg_initial_kernel_at!(j, p, r, b, q)
    end
    return nothing
end

@inline function _cg_initial_kernel_at!(j, p, r, b, q)
    @inbounds p[j] = r[j] = b[j] - q[j]
    return nothing
end
