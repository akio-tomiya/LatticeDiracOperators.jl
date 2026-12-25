# Wilson overlap. The same JACC callbacks run on threads and accelerators.
# The reductions, step lengths, shifted residual factors and stopping masks are
# ordered on the default stream. Multiple ranks share the reduced scalars.
struct _JACCShifts{R, V, M}
    pap::R
    rr::R
    status::V  # positive: active limit, -1: breakdown, -2: zero RHS, -(it+2): converged
    shifts::V
    # [residual², previous α, previous β, stopped, previous limit, active limit]
    state::V
    # Each pole stores two successive residual factors, its step length,
    # direction coefficient, current residual factor and update mask.
    coeff::M
    residuals::V
end

# JACC.get_result would synchronize each inner product with the host.
# Keep access to the one-element result buffer in a single adapter.
function _js_reducer(T, count)
    red = JACC.reducer(; type = T, range = count, op = +, sync=false)
    hasproperty(red, :workspace) && hasproperty(red.workspace, :ret) &&
        _js_buffer(red) isa JACC.array_type() ||
        throw(ArgumentError("JACC reduction buffer unavailable, disable overlap JACC options"))
    return red
end
@inline _js_buffer(red) = red.workspace.ret

@inline function _js_store!(i, dst, value)
    @inbounds dst[1] = value
    return nothing
end

# A local dot product must be summed over the field communicator before
# computing any coefficient, projection or stopping mask. Only a scalar
# crosses the host for MPI. The single-rank path remains asynchronous.
function _js_reduce!(f, red, kernel::K, args::Vararg{Any,N}) where {K,N}
    red(kernel, args...)
    if !all(isone, f.dims)
        buf = _js_buffer(red)
        total = LatticeMatrices._allreduce_sum(only(JACC.to_host(buf)), f.comm)
        JACC.parallel_for(JACC.launch_spec(sync=false), 1, _js_store!, buf, total)
    end
    return nothing
end

function _jacc_shifts(x, shifts)
    count = _cg_count(x.f)
    pap, rr = _js_reducer(Float64, count), _js_reducer(Float64, count)
    n = length(shifts)
    return _JACCShifts(pap, rr, JACC.zeros(Float64, 1), JACC.to_device(copy(shifts)), JACC.zeros(Float64, 6),
                       JACC.zeros(Float64, 6, n), JACC.zeros(Float64, n))
end

@inline _js_scalar(x::Number) = x
@inline _js_scalar(x) = @inbounds x[1]

@inline function _js_start!(i, s, c, source, flag)
    b2 = _js_scalar(source)
    @inbounds begin
        s[1] = b2                  # squared residual
        s[2] = 1.0                 # last alpha
        s[3] = 0.0                 # last beta
        s[4] = iszero(b2) ? 1.0 : 0.0
        flag[1] = iszero(b2) ? -2.0 : 0.0
        s[5] = size(c, 2)           # highest shift touched this step
        s[6] = size(c, 2)           # highest active shift
        for k in 1:size(c, 2)
            c[1, k] = c[2, k] = 1.0  # rho_{i-1}, rho_i
            c[6, k] = 1.0           # 1 active, 2 final update, 0 frozen
        end
    end
    return nothing
end

@inline function _js_initial!(i, dims, p, r, b)
    @inbounds for j in _cg_slots(i, dims)
        r[j] = p[j] = b[j]
    end
    return nothing
end

@inline function _js_seed!(i, dims, x, r, p, q, state, pap, firststep)
    total = 0.0
    @inbounds if iszero(state[4]) && pap[1] > 0.0
        alpha = state[1] / pap[1]
        for j in _cg_slots(i, dims)
            x[j] = firststep ? alpha*p[j] : muladd(alpha, p[j], x[j])
            v = muladd(-alpha, q[j], r[j])
            r[j] = v
            total += abs2(v)
        end
    end
    return total
end

# One work item advances the scalar multi-shift recurrence. Leave a pole
# in state 2 for its final solution update, then freeze it on the next step.
@inline function _js_coeff!(i, s, c, shifts, pap, rr, threshold, n, flag, it)
    tol2 = _js_scalar(threshold)
    @inbounds begin
        if !iszero(s[4])
            s[3] = 0.0
            s[6] = 0.0
            return nothing
        end
        if !(isfinite(pap[1]) && pap[1] > 0 && isfinite(rr[1]))
            s[4] = flag[1] = -1.0
            s[6] = 0.0
            return nothing
        end
        a = s[1]/pap[1]
        b = rr[1]/s[1]
        last, residual = 1, rr[1]
        for k in 2:n
            if c[6, k] != 1.0
                c[6, k] = 0.0
                continue
            end
            prev, cur = c[1, k], c[2, k]
            nxt = cur * prev * s[2] / (prev*s[2]*(1 + a*(shifts[k]-shifts[1])) +
                                       a*s[3]*(prev-cur))
            ratio = nxt / cur
            c[1, k] = cur
            c[2, k] = nxt
            c[3, k] = ratio * a
            c[4, k] = ratio^2 * b
            c[5, k] = nxt
            if !isfinite(nxt)
                s[4] = flag[1] = -1.0
                return nothing
            elseif rr[1]*abs2(nxt) <= tol2
                c[6, k] = 2.0
            else
                last = k
                residual = max(residual, rr[1]*abs2(nxt))
            end
        end
        s[1] = rr[1]
        s[2] = a
        s[3] = b
        s[5] = s[6]
        s[6] = last
        s[4] = residual <= tol2 ? 1.0 : 0.0
        flag[1] = iszero(s[4]) ? last : -(it+2)
    end
    return nothing
end

@inline function _js_direction!(i, dims, p, r, s)
    @inbounds if iszero(s[4])
        for j in _cg_slots(i, dims)
            p[j] = muladd(s[3], p[j], r[j])
        end
    end
    return nothing
end

# Initialize shifted directions from the common RHS in the first update.
# No pre-copy or zeroing of pole solutions or non-seed directions.
@inline function _js_one!(j, x, p, r, b, c, k, init)
    @inbounds if k <= size(c, 2) && !iszero(c[6, k])
        v = init ? b[j] : p[j]
        x[j] = init ? c[3, k]*v : muladd(c[3, k], v, x[j])
        if c[6, k] == 1.0
            p[j] = muladd(c[4, k], v, c[5, k]*r)
        end
    end
    return nothing
end

@inline function _js_group!(i, dims, s, c, k, r, rhs, init, x1, p1, x2, p2, x3, p3, x4, p4)
    @inbounds if !iszero(s[6]) && k <= s[5]
        for j in _cg_slots(i, dims)
            v = r[j]
            _js_one!(j, x1, p1, v, rhs, c, k, init)
            _js_one!(j, x2, p2, v, rhs, c, k+1, init)
            _js_one!(j, x3, p3, v, rhs, c, k+2, init)
            _js_one!(j, x4, p4, v, rhs, c, k+3, init)
        end
    end
    return nothing
end

@inline function _js_residual!(i, dims, q, x, b, shift)
    value = 0.0
    @inbounds for j in _cg_slots(i, dims)
        v = b[j] - (q[j] + shift*x[j])
        q[j] = v
        value += abs2(v)
    end
    return value
end

@inline function _js_save!(i, dst, k, src)
    @inbounds dst[k] = src[1]
    return nothing
end

# A prediction affects only synchronization. The recurrence freezes at
# convergence even if the host does not read the result until a later step.
@inline function _js_poll(it, target, maxsteps)
    it == maxsteps && return true
    return target == 0 ? it % 12 == 0 : it == 48 || (it >= target && (it-target) % 6 == 0)
end

function _js_loop!(ws, work, A, rhs, xs, cg, shifts, tol2, maxsteps, b2, correction = 0, prediction = nothing)
    r, p, q, ps = cg
    s, c = ws.state, ws.coeff
    dims, count = _cg_dims(p.f), _cg_count(p.f)
    R, P, Q, B = layout_storage(r), layout_storage(p), layout_storage(q), layout_storage(rhs)
    # LaunchSpec caches the grid of its first call. Do not reuse it across sizes.
    n = iszero(correction) ? length(xs) : 1
    seed = max(1, correction)
    X = layout_storage(xs[seed])
    # Correction starts at the current solution with q = b - (A+shift)x.
    JACC.parallel_for(JACC.launch_spec(sync=false), 1, _js_start!, s, c, b2, ws.status)
    JACC.parallel_for(JACC.launch_spec(sync=false), count, _js_initial!, dims, P, R, iszero(correction) ? B : Q)
    for f in (p, r, xs[seed])
        _mark_halo_dirty!(f.f)
    end
    high = n
    # Use the previous solve only to schedule a status read. Device-side
    # masks still enforce convergence at every iteration, even for outliers.
    target = isnothing(prediction) ? 0 : prediction[]
    for it in 1:maxsteps
        _shiftedcg_product!(work, q, A, p)
        _mark_halo_dirty!(q.f)
        _js_reduce!(p.f, ws.pap, _cg_shift_dot_kernel!, dims, P, Q, shifts[seed])
        _js_reduce!(rhs.f, ws.rr, _js_seed!, dims, X, R, P, Q, s, _js_buffer(ws.pap), it == 1 && iszero(correction))
        JACC.parallel_for(JACC.launch_spec(sync=false), 1, _js_coeff!, s, c, ws.shifts, _js_buffer(ws.pap),
                          _js_buffer(ws.rr), tol2, n, ws.status, it)
        _mark_halo_dirty!(p.f)
        JACC.parallel_for(JACC.launch_spec(sync=false), count, _js_direction!, dims, P, R, s)
        for k in 2:4:high
            j2, j3, j4 = min(k+1, n), min(k+2, n), min(k+3, n)
            JACC.parallel_for(JACC.launch_spec(sync=false), count, _js_group!, dims, s, c, k, R, B, it == 1,
                layout_storage(xs[k]), layout_storage(ps[k]), layout_storage(xs[j2]), layout_storage(ps[j2]),
                layout_storage(xs[j3]), layout_storage(ps[j3]), layout_storage(xs[j4]), layout_storage(ps[j4]))
        end
        if _js_poll(it, target, maxsteps)
            status = only(JACC.to_host(ws.status))
            status == -1 && error("JACC shifted CG breakdown")
            status == -2 && return :zero
            if status < -2
                isnothing(prediction) || (prediction[] = -Int(status)-2)
                return nothing
            end
            high = Int(status)
        end
    end
    return nothing
end

function _js_check!(ws, work, A, rhs, xs, q, shifts, k)
    x = xs[k]
    _mark_halo_dirty!(x.f)
    _shiftedcg_product!(work, q, A, x)
    _js_reduce!(rhs.f, ws.rr, _js_residual!, _cg_dims(q.f), layout_storage(q), layout_storage(x), layout_storage(rhs), shifts[k])
    JACC.parallel_for(JACC.launch_spec(sync=false), 1, _js_save!, ws.residuals, k, _js_buffer(ws.rr))
    _cg_finish!(work, x)
end

@inline function _js_checks!(i, flag, errors, threshold)
    @inbounds begin
        ok = true
        for j in eachindex(errors)
            ok &= errors[j] <= _js_scalar(threshold)
        end
        flag[1] = ok ? 0.0 : 1.0
    end
    return nothing
end

function _jacc_poles!(ws, A, rhs, xs, cg, shifts, b2, tol2, maxsteps, prediction = nothing, block = nothing)
    r, p, q, ps = cg
    # These fields all belong to the private overlap workspace.
    work = _WilsonCG(ws.pap)
    status = if isnothing(block)
        _js_loop!(ws, work, A, rhs, xs, cg, shifts, tol2, maxsteps, b2, 0, prediction)
    else
        _jb_loop!(block, ws, A, rhs, xs, shifts, tol2, maxsteps, b2, prediction)
    end
    if status === :zero
        for x in xs
            clear_fermion!(x;sethalo = true)
        end
        return nothing
    end
    for k in eachindex(shifts)
        _js_check!(ws, work, A, rhs, xs, q, shifts, k)
    end
    if !isnothing(prediction)
        JACC.parallel_for(JACC.launch_spec(sync=false), 1, _js_checks!, ws.status, ws.residuals, tol2)
        iszero(only(JACC.to_host(ws.status))) && return nothing
        # Materialize individual residuals only on the exceptional repair path.
        tol2 isa Number || (tol2 = only(JACC.to_host(tol2)))
    end
    checks = JACC.to_host(ws.residuals)
    for k in eachindex(checks)
        checks[k] <= tol2 && continue
        _js_check!(ws, work, A, rhs, xs, q, shifts, k)
        _js_loop!(ws, work, A, rhs, xs, cg, shifts, tol2, maxsteps, checks[k], k)
        _js_check!(ws, work, A, rhs, xs, q, shifts, k)
        err = JACC.to_host(ws.residuals)[k]
        err <= tol2 || error("JACC shifted CG pole $k failed true residual check: $err > $tol2")
    end
    return nothing
end
