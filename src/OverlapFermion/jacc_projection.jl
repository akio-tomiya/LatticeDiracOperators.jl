# Reuse the same reductions and amplitude buffers on every sign application.
struct _JACCProjection{R, C, V}
    dot::R
    amplitudes::C
    threshold::V
    predicted::Base.RefValue{Int}
end

function _jacc_projection(x, n)
    lattice_layout(x.f) isa StandardLayout ||
        throw(ArgumentError("device projection requires the standard complex layout"))
    dot = _js_reducer(ComplexF64, _cg_count(x.f))
    return _JACCProjection(dot, JACC.zeros(ComplexF64, max(1, n)), JACC.zeros(Float64, 1), Ref(0))
end

@inline function _jp_inner(i, dims, u, v)
    z = zero(ComplexF64)
    @inbounds for j in _cg_slots(i, dims)
        z += conj(u[j])*v[j]
    end
    return z
end

@inline function _jp_norm(i, dims, v)
    z = 0.0
    @inbounds for j in _cg_slots(i, dims)
        z += abs2(v[j])
    end
    return z
end

@inline function _jp_apply!(i, dims, v, u, amp, k, sgn, overlap)
    @inbounds begin
        a = sgn*amp[k]-overlap[1]
        for j in _cg_slots(i, dims)
            v[j] += a*u[j]
        end
    end
    return nothing
end

@inline function _jp_tol!(i, threshold, b2, eps2)
    @inbounds threshold[1] = eps2*b2[1]
    return nothing
end

function _jp_input!(pr, ws, D, rhs)
    dims, n = _cg_dims(rhs.f), _cg_count(rhs.f)
    v = layout_storage(rhs)
    # Evaluate all amplitudes against the unmodified input, including
    # when two eigenvalues are equal or arbitrarily close.
    for (k, u) in enumerate(D.modes)
        _js_reduce!(u.f, pr.dot, _jp_inner, dims, layout_storage(u), v)
        JACC.parallel_for(JACC.launch_spec(sync=false), 1, _js_save!, pr.amplitudes, k, _js_buffer(pr.dot))
    end
    for (k, u) in enumerate(D.modes)
        JACC.parallel_for(JACC.launch_spec(sync=false), n, _jp_sub!, dims, v, layout_storage(u), pr.amplitudes, k)
    end
    isempty(D.modes) || _mark_halo_dirty!(rhs.f)
    _js_reduce!(rhs.f, ws.rr, _jp_norm, dims, v)
    b2 = _js_buffer(ws.rr)
    JACC.parallel_for(JACC.launch_spec(sync=false), 1, _jp_tol!, pr.threshold, b2, D.sign_tolerance^2)
    return b2
end

@inline function _jp_sub!(i, dims, v, u, amp, k)
    @inbounds for j in _cg_slots(i, dims)
        v[j] -= amp[k]*u[j]
    end
    return nothing
end

function _jp_output!(pr, D, y)
    dims, n = _cg_dims(y.f), _cg_count(y.f)
    v = layout_storage(y)
    for (k, u) in enumerate(D.modes)
        w = layout_storage(u)
        _js_reduce!(u.f, pr.dot, _jp_inner, dims, w, v)
        JACC.parallel_for(JACC.launch_spec(sync=false), n, _jp_apply!, dims, v, w,
                          pr.amplitudes, k, sign(D.values[k]), _js_buffer(pr.dot))
    end
    isempty(D.modes) || _mark_halo_dirty!(y.f)
    return nothing
end
