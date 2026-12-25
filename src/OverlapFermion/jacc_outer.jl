# The outer CG reductions must survive calls to the inner multi-shift solver.
# Only the core spinor entries participate, including for a nonzero initial guess.
@inline function _ocg_restart!(i, dims, p, r, b, q)
    total = 0.0
    @inbounds for j in _cg_slots(i, dims)
        v = b[j] - q[j]
        p[j] = r[j] = v
        total += abs2(v)
    end
    return total
end

# s holds the squared residual, current target and beta. A nonzero flag
# freezes the iterate until the host polls, even on the extra step of a pair.
@inline function _ocg_reset!(i, s, flag, r2, target)
    @inbounds begin
        s[1], s[2], s[3] = r2, target, 0.0
        flag[1] = 0.0
    end
    return nothing
end

@inline function _ocg_step!(i, dims, s, x, p, q, r, pap, flag)
    total = 0.0
    @inbounds if iszero(flag[1]) && isfinite(pap[1]) && pap[1] > 0
        alpha = s[1]/pap[1]
        for j in _cg_slots(i, dims)
            x[j] = muladd(alpha, p[j], x[j])
            v = muladd(-alpha, q[j], r[j])
            r[j] = v
            total += abs2(v)
        end
    end
    return total
end

@inline function _ocg_beta!(i, s, pap, rr, flag, it)
    @inbounds if iszero(flag[1])
        if !(pap[1] > 0 && isfinite(pap[1]) && isfinite(rr[1]))
            flag[1] = -1
        elseif rr[1] <= s[2]
            flag[1] = it
        else
            s[3] = rr[1]/s[1]
            s[1] = rr[1]
        end
    end
    return nothing
end

@inline function _ocg_direction!(i, dims, s, r, p, flag)
    @inbounds if iszero(flag[1])
        for j in _cg_slots(i, dims)
            p[j] = muladd(s[3], p[j], r[j])
        end
    end
    return nothing
end

# Use the full products (including the pole checks) for the true residual.
function _ocg_normal!(q, D, p)
    mul!(q, D, p)
    mul!(q, D', q)
end

function _overlap_outer!(x, D, b, r, p, q, eps2, maxsteps; zero_start=false)
    _check_operator_field_boundaries(D, b, x)
    w = _overlap_work!(D, b)
    dims, n = _cg_dims(b.f), _cg_count(b.f)
    pap, rr = _js_reducer(Float64, n), _js_reducer(Float64, n)
    s, flag = JACC.zeros(Float64, 3), JACC.zeros(Float64, 1)
    X, B = layout_storage(x), layout_storage(b)
    P, Q, R = layout_storage(p), layout_storage(q), layout_storage(r)
    if zero_start
        clear_fermion!(x; sethalo=true)
    end
    if zero_start || iszero(real(dot(x,x)))
        clear_fermion!(q; sethalo=true)
    else
        _ocg_normal!(q, D, x)
    end
    _js_reduce!(b.f, rr, _ocg_restart!, dims, P, R, B, Q)
    r2 = only(JACC.to_host(_js_buffer(rr)))
    isfinite(r2) || error("non-finite initial overlap residual")
    r2 <= eps2 && return 0
    # A gauge field can change in place between solves. Pack it once, then
    # use compact pole sums until a full true residual is requested.
    _jb_pack_links!(w.correction.block, D.kernel.D, b.f, Val(Int32.(b.f.PN)))
    compact = true
    cycles = 0
    it = 0
    while it < maxsteps
        # A correction reduces the norm by 1e-4 or aims just below the final
        # absolute tolerance. Never accept a recursive residual on its own.
        mixed = compact && _uses_mixed_precision(D)
        target = mixed ? max(1e-8*r2, 0.64eps2) : eps2
        JACC.parallel_for(JACC.launch_spec(sync=false), 1, _ocg_reset!, s, flag, r2, target)
        failed = false
        while it < maxsteps
            _mark_halo_dirty!(p.f)
            if compact
                if !_jm_normal!(q, D, p, w)
                    failed = true
                    break
                end
            else
                _ocg_normal!(q, D, p)
            end
            it += 1
            _js_reduce!(b.f, pap, _cg_real_dot, dims, P, Q)
            _js_reduce!(b.f, rr, _ocg_step!, dims, s, X, P, Q, R, _js_buffer(pap), flag)
            JACC.parallel_for(JACC.launch_spec(sync=false), 1, _ocg_beta!, s,
                              _js_buffer(pap), _js_buffer(rr), flag, it)
            JACC.parallel_for(JACC.launch_spec(sync=false), n, _ocg_direction!, dims, s, R, P, flag)
            if iseven(it) || it == maxsteps || (mixed && it == maxsteps÷2)
                status = only(JACC.to_host(flag))
                failed = status < 0
                (failed || status > 0 || (mixed && it >= maxsteps÷2)) && break
            end
        end
        _mark_halo_dirty!(x.f)
        _ocg_normal!(q, D, x)
        _js_reduce!(b.f, rr, _ocg_restart!, dims, P, R, B, Q)
        previous, r2 = r2, only(JACC.to_host(_js_buffer(rr)))
        isfinite(r2) || error("non-finite true overlap residual")
        if r2 <= eps2
            set_wing_fermion!(x)
            return it
        end
        failed && !compact && error("outer overlap CG breakdown")
        cycles += 1
        # Discard the search direction on every residual replacement.
        if !mixed || failed || r2 > previous/16 || cycles >= 6 || it >= maxsteps÷2
            compact = false
        end
    end
    error("outer overlap CG failed after $it steps (squared residual $r2 > $eps2)")
end

function cg(x::WilsonFermion_4D_MPILattice, A::_OverlapNormal, b::WilsonFermion_4D_MPILattice;
            eps=1e-10, maxsteps=1000, verbose=Verbose_print(2))
    D = A.dirac
    _uses_outer_cg(D) || return invoke(cg, Tuple{Any,Any,Any}, x, A, b; eps, maxsteps, verbose)
    _with_wilson_temporary_fields(D._temporary_fermion_forCG, x === b ? 4 : 3) do fields
        r, p, q = fields
        rhs = b
        if x === b
            rhs = fields[4]
            substitute_fermion!(rhs, b)
        end
        _overlap_outer!(x, D, rhs, r, p, q, eps, maxsteps; zero_start=x === b)
    end
    return nothing
end
