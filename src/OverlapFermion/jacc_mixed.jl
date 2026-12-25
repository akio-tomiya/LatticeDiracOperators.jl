# Single precision is confined to the compact Wilson stencil and the shifted
# vectors used to approximate a correction. The public products never use it.
struct _JACCCorrection{B,V}
    block::B
    weights::V
    predicted::Base.RefValue{Int}
end

function _jacc_correction(x, D, full_block)
    # A full-precision CG iteration can reuse the regular block. Its pole
    # solutions are needed only until the weighted sum has been formed.
    block = _uses_mixed_precision(D) ? _jb_workspace(x, length(D.rational.shifts), Float32) : full_block
    return _JACCCorrection(block, JACC.to_device(copy(D.rational.weights)), Ref(0))
end

# Accumulate the rational sum in Float64, rounding once for the Wilson hop.
@inline function _jm_combine!(i, out, rhs, x, c, weights)
    @inbounds begin
        z = c * rhs[i]
        for k in axes(x, 2)
            z = muladd(weights[k], x[i,k], z)
        end
        out[i] = z
    end
    return nothing
end

@inline function _jm_gamma5!(i, dim, volume, tmp, y)
    off = 12 * _jb_site(i, dim)
    @inbounds for a in 1:12
        z = tmp[i+(a-1)*volume]
        y[off+a] = a <= 6 ? -z : z
    end
    return nothing
end

# H = γ5 D = a γ5 + b sign(γ5 W). Both applications of H use only core
# sites, so their temporary spinors need no halo exchange.
@inline function _jm_finish!(i, dim, y, x, a, b)
    off = 12 * _jb_site(i, dim)
    @inbounds for k in 1:12
        j = off+k
        y[j] = muladd(k <= 6 ? -a : a, x[j], b*y[j])
    end
    return nothing
end

function _jm_hermitian!(y, D, x, w, mp)
    bl, pr, ws = mp.block, w.projection, w.shifted
    c = D.rational
    rhs = isempty(D.modes) ? x : w.rhs
    dim, v = Val(Int32.(x.f.PN)), prod(x.f.PN)
    rhs === x || substitute_fermion!(rhs, x)
    b2 = _jp_input!(pr, ws, D, rhs)
    # Float64 uses the original sign tolerance. Only a mixed correction
    # relaxes it. The outer true residual always uses the checked product.
    T = real(eltype(bl.p))
    if T === Float32
        JACC.parallel_for(JACC.launch_spec(sync=false), 1, _jp_tol!, pr.threshold, b2, (2e-6)^2)
    end
    κ = D.kernel.D.κ
    status = _jb_iterate!(bl, ws, rhs, dim, v, κ, c.shifts, pr.threshold,
                          D.sign_maxiter, b2, mp.predicted)
    if status === :zero
        clear_fermion!(y; sethalo=true)
    elseif status === :converged
        JACC.parallel_for(JACC.launch_spec(sync=false), 12v, _jm_combine!, bl.p,
                          bl.b, bl.x, c.constant, mp.weights)
        _jb_exchange!(bl, x.f, bl.p)
        JACC.parallel_for(JACC.launch_spec(sync=false), v, _jb_forward!, dim, bl.links,
                          bl.p, bl.tmp, T(κ), map(_jb_received, bl.faces))
        JACC.parallel_for(JACC.launch_spec(sync=false), v, _jm_gamma5!, dim, v,
                          bl.tmp, layout_storage(y))
    else
        return false
    end
    _jp_output!(pr, D, y)
    JACC.parallel_for(JACC.launch_spec(sync=false), v, _jm_finish!, dim, layout_storage(y),
                      layout_storage(x), -D.M + D.mass/2, -D.M - D.mass/2)
    _mark_halo_dirty!(y.f)
    return true
end

function _jm_normal!(q, D, p, w)
    return _jm_hermitian!(w.result, D, p, w, w.correction) &&
           _jm_hermitian!(q, D, w.result, w, w.correction)
end
