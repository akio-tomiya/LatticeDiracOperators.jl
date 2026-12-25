# Standard storage at the API. The Krylov basis and links have
# site as their first index inside the solver. Every kernel is JACC portable.
# The final residual of a block is the input to the next block. Slot 24
# initially holds the RHS and is overwritten only after consuming slot 23.
const _JB_LENGTH = 24
struct _JACCBlock{V, M, C, I, R, S, F}
    p::V
    q::V
    b::V
    tmp::V
    links::M
    hist::M
    x::M
    dirs::M
    coeff::C
    last::I  # final active iteration within this block, per pole
    dot::R
    norm::R
    partial::S
    faces::F
end

function _jb_workspace(x, n, ::Type{T}=Float64) where {T<:Union{Float32,Float64}}
    f = x.f
    lattice_layout(f) isa StandardLayout && f.nw == 1 &&
        all(z -> z == 1 || z == -1, f.phases) ||
        throw(ArgumentError("blocked overlap requires standard layout, halo one, ±1 phases"))
    vol = prod(f.PN)
    nc = 12vol
    arr(d...) = JACC.array(Complex{T}, d...)
    dot = _js_reducer(Float64, vol)
    return _JACCBlock(arr(nc), arr(nc), arr(nc), arr(nc), arr(vol, 36),
        arr(nc, _JB_LENGTH), arr(nc, n), arr(nc, n-1), JACC.zeros(T, 3, _JB_LENGTH, n),
        JACC.zeros(Int32, n), dot, _js_reducer(Float64, 12vol), JACC.array(Float64, vol),
        ntuple(d -> _jb_face(f, d, T), 4))
end

# Each split axis owns two incoming spinor faces and the backward link
# from its lower neighbor. Only the received arrays enter the stencil.
function _jb_face(f, d, ::Type{T}) where T
    isone(f.dims[d]) && return nothing
    n = prod(f.PN) ÷ f.PN[d]
    buffers(allocate) = (send_minus=allocate(), recv_minus=allocate(),
                         send_plus=allocate(), recv_plus=allocate())
    device = buffers(() -> JACC.array(Complex{T}, 12n))
    host = buffers(() -> Vector{Complex{T}}(undef, 12n))
    return (; device, host, back=JACC.array(Complex{T}, n, 9))
end

@inline _jb_face_site(i, stride, n) = i + ((i-1) ÷ stride)*(n-1)*stride

@inline function _jb_pack_face!(i, p, sm, sp, stride, n, v, count)
    site = _jb_face_site(i, stride, n)
    @inbounds for k in 0:11
        sm[i+k*count] = p[site+k*v]
        sp[i+k*count] = p[site+(n-1)*stride+k*v]
    end
    return nothing
end

@inline function _jb_back_link!(i, dim, U, back, stride, n, halo_stride, phase)
    off = 9*(_jb_site(_jb_face_site(i, stride, n), dim) - halo_stride)
    @inbounds for k in 1:9
        back[i,k] = phase*U[off+k]
    end
    return nothing
end

# Reuse LatticeMatrices' communication policy (direct MPI or host staging).
# The two Wilson hops require separate exchanges, including in mixed precision.
function _jb_exchange!(bl, f, p)
    stride = 1
    v = prod(f.PN)
    for d in 1:4
        face = bl.faces[d]
        n = f.PN[d]
        if !isnothing(face)
            dev = face.device
            count = v ÷ n
            JACC.parallel_for(JACC.launch_spec(sync=false), count, _jb_pack_face!, p,
                              dev.send_minus, dev.send_plus, stride, n, v, count)
            tags = (; send_minus=d, recv_minus=d+4, send_plus=d+4, recv_plus=d)
            req = LatticeMatrices._post_packed_halo_exchange!(f, d, dev, face.host, tags)
            LatticeMatrices._finish_packed_halo_exchange!(f, d, req, dev, face.host)
        end
        stride *= n
    end
    return nothing
end

_jb_received(::Nothing) = nothing
_jb_received(face) = (face.device.recv_minus, face.device.recv_plus, face.back)

# Convert core site i to the offset of that site in a field with one halo.
@inline function _jb_site(i, ::Val{dims}) where dims
    nx, ny, nz, nt = dims
    t0, x = divrem(Int32(i)-Int32(1), nx)
    t1, y = divrem(t0, ny)
    t, z = divrem(t1, nz)
    return x+1+(nx+2)*(y+1+(ny+2)*(z+1+(nz+2)*(t+1)))
end

@inline function _jb_link!(i, dim, U, L, mu, stride, n, phase)
    off = 9*_jb_site(i, dim)
    f = ((i-1)÷stride)%n == n-1 ? phase : 1.0
    @inbounds for k in 1:9
        L[i, k+9*(mu-1)] = f*U[off+k]
    end
    return nothing
end

@inline function _jb_input!(i, dim, v, rhs, b, p, h)
    off = 12*_jb_site(i, dim)
    @inbounds for k in 1:12
        j = i+(k-1)*v
        b[j] = p[j] = h[j, _JB_LENGTH] = rhs[off+k]
    end
    return nothing
end

@inline function _jb_unpack!(i, dim, v, x, k, y)
    off = 12*_jb_site(i, dim)
    @inbounds for a in 1:12
        y[off+a] = x[i+(a-1)*v, k]
    end
    return nothing
end

# Start the pair accumulator in the precision of the packed links.
@inline _jb_pair_dot(a::ComplexF64, b, c, h1, h2, h3) =
    LatticeMatrices._wilson_pair_dot(a, b, c, h1, h2, h3)
@inline function _jb_pair_dot(a::ComplexF32, b, c, h1, h2, h3)
    z = LatticeMatrices._wilson_spin_pair(zero(a), zero(a))
    z = LatticeMatrices._wilson_pair_muladd(a, h1, z)
    z = LatticeMatrices._wilson_pair_muladd(b, h2, z)
    return LatticeMatrices._wilson_pair_muladd(c, h3, z)
end

# Reuse LatticeMatrices' projection, two-spin matrix-vector product and
# reconstruction. A backwards hop reads the adjoint at the previous site.
@inline function _jb_half(L, p, link, source, v, pm, mu, adj, spin_stride=v)
    addr = LatticeMatrices._SiteAddress(link-1, v)
    s = LatticeMatrices._WilsonSpinorSite(p, LatticeMatrices._SiteAddress(source-1, spin_stride))
    p1 = LatticeMatrices._wilson_spin_pair(LatticeMatrices._wilson_half_project3(s, 1, (), pm, mu)...)
    p2 = LatticeMatrices._wilson_spin_pair(LatticeMatrices._wilson_half_project3(s, 2, (), pm, mu)...)
    p3 = LatticeMatrices._wilson_spin_pair(LatticeMatrices._wilson_half_project3(s, 3, (), pm, mu)...)
    a = _jb_pair_dot(LatticeMatrices._wilson_link_row3(L, addr, 1, adj)..., p1, p2, p3)
    b = _jb_pair_dot(LatticeMatrices._wilson_link_row3(L, addr, 2, adj)..., p1, p2, p3)
    c = _jb_pair_dot(LatticeMatrices._wilson_link_row3(L, addr, 3, adj)..., p1, p2, p3)
    return (LatticeMatrices._wilson_unpack_pair(a)..., LatticeMatrices._wilson_unpack_pair(b)...,
            LatticeMatrices._wilson_unpack_pair(c)...)
end

@inline function _jb_axis(acc, L, p, i, v, stride, n, ::Val{mu}, ::Val{pm}, face) where {mu, pm}
    coord = ((Int32(i)-Int32(1))÷Int32(stride))%Int32(n)
    ip = i+stride-ifelse(coord == n-1, n*stride, 0)
    im = i-stride+ifelse(coord == 0, n*stride, 0)
    off = 9v*(mu-1)
    # Remove this direction's coordinate to index a packed face.
    j = (i-1)%stride + ((i-1)÷(stride*n))*stride + 1
    f = if !isnothing(face) && coord == n-1
        _jb_half(L, face[2], off+i, j, v, Val(pm), Val(mu), Val(false), v÷n)
    else
        _jb_half(L, p, off+i, ip, v, Val(pm), Val(mu), Val(false))
    end
    z = LatticeMatrices._wilson_reconstruct_add3(acc, f, Val(pm), Val(mu))
    b = if !isnothing(face) && coord == 0
        _jb_half(face[3], face[1], j, j, v÷n, Val(-pm), Val(mu), Val(true))
    else
        _jb_half(L, p, off+im, im, v, Val(-pm), Val(mu), Val(true))
    end
    return LatticeMatrices._wilson_reconstruct_add3(z, b, Val(-pm), Val(mu))
end

@inline function _jb_hop(i, ::Val{dims}, L, p, pm, faces) where dims
    nx, ny, nz, nt = dims
    v = nx*ny*nz*nt
    z = ntuple(_ -> zero(eltype(p)), Val(12))
    z = _jb_axis(z, L, p, i, v, 1, nx, Val(1), pm, faces[1])
    z = _jb_axis(z, L, p, i, v, nx, ny, Val(2), pm, faces[2])
    z = _jb_axis(z, L, p, i, v, nx*ny, nz, Val(3), pm, faces[3])
    return _jb_axis(z, L, p, i, v, nx*ny*nz, nt, Val(4), pm, faces[4])
end

@inline function _jb_forward!(i, dim, L, p, tmp, κ, faces)
    h = _jb_hop(i, dim, L, p, Val(-1), faces)
    v = size(L, 1)
    src = LatticeMatrices._WilsonSpinorSite(p, LatticeMatrices._SiteAddress(i-1, v))
    dst = LatticeMatrices._WilsonSpinorSite(tmp, LatticeMatrices._SiteAddress(i-1, v))
    LatticeMatrices._write_wilson_result3!(dst, src, (), h, -κ, Val(true))
    return nothing
end

# Write q only once. Consume each shifted component in the real dot product
# while it is still in a register. h is ordered by colour, then spin.
@inline function _jb_adjoint_dot!(i, dim, L, tmp, q, p, κ, shift, partial, faces)
    h = _jb_hop(i, dim, L, tmp, Val(1), faces)
    v = size(L, 1)
    z = 0.0
    Base.Cartesian.@nexprs 12 k -> begin
        @inbounds begin
            j = i+((k-1)÷4+3*((k-1)%4))*v
            u = p[j]
            w = muladd(shift, u, muladd(-κ, h[k], tmp[j]))
            q[j] = w
            z += real(conj(u)*w)
        end
    end
    @inbounds partial[i] = z
    return nothing
end

@inline _jb_partial(i, values) = @inbounds values[i]

@inline function _jb_seed!(i, x, h, p, q, s, pap, firststep, t, prev)
    @inbounds if iszero(s[4]) && pap[1]>0
        a = real(eltype(p))(s[1]/pap[1])
        x[i, 1] = firststep ? a*p[i] : muladd(a, p[i], x[i, 1])
        r = muladd(-a, q[i], h[i, prev])
        h[i, t] = r
        return Float64(abs2(r))
    end
    return 0.0
end

@inline function _jb_coeff!(i, s, c, shifts, pap, rr, tol2, n, flag, it, t, hist, last)
    _js_coeff!(i, s, c, shifts, pap, rr, tol2, n, flag, it)
    @inbounds for k in 2:n
        if t == 1
            last[k] = 0
        end
        if !iszero(s[6]) && !iszero(c[6, k])
            hist[1, t, k] = c[3, k]
            hist[2, t, k] = c[4, k]
            hist[3, t, k] = c[5, k]
            last[k] = t
        end
    end
    return nothing
end

@inline function _jb_direction!(i, p, h, t, s)
    @inbounds if iszero(s[4])
        p[i] = muladd(real(eltype(p))(s[3]), p[i], h[i, t])
    end
    return nothing
end

# The shifted solutions do not enter the seed recurrence. Keep x and p
# local for the whole block, sharing residual loads between adjacent poles.
@inline function _jb_replay!(i, k, x, d, b, h, c, last, firstblock)
    @inbounds begin
        m = last[k]
        l = k<size(x, 2) ? last[k+1] : Int32(0)
        m+l == 0 && return nothing
        z = zero(eltype(x))
        a = firstblock || m == 0 ? z : x[i, k]
        p = m == 0 ? z : firstblock ? b[i] : d[i, k-1]
        y = firstblock || l == 0 ? z : x[i, k+1]
        q = l == 0 ? z : firstblock ? b[i] : d[i, k]
        for t in 1:max(m, l)
            r = h[i, t]
            if t <= m
                a = muladd(c[1, t, k], p, a)
                p = muladd(c[2, t, k], p, c[3, t, k]*r)
            end
            if t <= l
                y = muladd(c[1, t, k+1], q, y)
                q = muladd(c[2, t, k+1], q, c[3, t, k+1]*r)
            end
        end
        if m>0
            x[i, k] = a
            d[i, k-1] = p
        end
        if l>0
            x[i, k+1] = y
            d[i, k] = q
        end
    end
    return nothing
end

function _jb_pack_links!(bl, D, f, dim)
    stride = halo_stride = 1
    v = prod(f.PN)
    for mu in 1:4
        link = D.U[mu]
        n = f.PN[mu]
        phase = real(f.phases[mu])
        right = f.coords[mu] == f.dims[mu]-1 ? phase : 1.0
        JACC.parallel_for(JACC.launch_spec(sync=false), v, _jb_link!, dim, link.A, bl.links,
                          mu, stride, n, right)
        face = bl.faces[mu]
        if !isnothing(face)
            LatticeMatrices.ensure_halo!(link)
            left = f.coords[mu] == 0 ? phase : 1.0
            JACC.parallel_for(JACC.launch_spec(sync=false), v÷n, _jb_back_link!, dim,
                              link.A, face.back, stride, n, halo_stride, left)
        end
        stride *= n
        halo_stride *= n+2
    end
end

function _jb_loop!(bl, ws, A, rhs, xs, shifts, tol2, maxsteps, b2, prediction)
    f = rhs.f
    D = A.dirac.D
    dim = Val(Int32.(f.PN))
    v = prod(f.PN)
    _jb_pack_links!(bl, D, f, dim)
    status = _jb_iterate!(bl, ws, rhs, dim, v, D.κ, shifts, tol2, maxsteps, b2, prediction)
    status === :zero && return status
    status === :breakdown && error("blocked shifted CG breakdown")
    # Even after an iteration limit the full solve checks and repairs each pole.
    for k in eachindex(xs)
        JACC.parallel_for(JACC.launch_spec(sync=false), v, _jb_unpack!, dim, v, bl.x, k, layout_storage(xs[k]))
    end
    return nothing
end

# The outer solver consumes compact solutions directly during iteration.
# The full product unpacks them and verifies the individual pole residuals.
function _jb_iterate!(bl, ws, rhs, dim, v, kappa, shifts, tol2, maxsteps, b2, prediction)
    n = length(shifts)
    s, c = ws.state, ws.coeff
    pap = _js_buffer(bl.dot)
    T = real(eltype(bl.p))
    κ, seed = T(kappa), T(first(shifts))
    JACC.parallel_for(JACC.launch_spec(sync=false), 1, _js_start!, s, c, b2, ws.status)
    JACC.parallel_for(JACC.launch_spec(sync=false), v, _jb_input!, dim, v, layout_storage(rhs), bl.b, bl.p, bl.hist)
    target = prediction[]
    faces = map(_jb_received, bl.faces)
    for it in 1:maxsteps
        t = mod1(it, _JB_LENGTH)
        prev = t == 1 ? _JB_LENGTH : t-1
        _jb_exchange!(bl, rhs.f, bl.p)
        JACC.parallel_for(JACC.launch_spec(sync=false), v, _jb_forward!, dim, bl.links, bl.p, bl.tmp, κ, faces)
        _jb_exchange!(bl, rhs.f, bl.tmp)
        JACC.parallel_for(JACC.launch_spec(sync=false), v, _jb_adjoint_dot!, dim, bl.links,
                          bl.tmp, bl.q, bl.p, κ, seed, bl.partial, faces)
        _js_reduce!(rhs.f, bl.dot, _jb_partial, bl.partial)
        _js_reduce!(rhs.f, bl.norm, _jb_seed!, bl.x, bl.hist, bl.p, bl.q, s, pap, it == 1, t, prev)
        JACC.parallel_for(JACC.launch_spec(sync=false), 1, _jb_coeff!, s, c, ws.shifts, pap, _js_buffer(bl.norm),
                          tol2, n, ws.status, it, t, bl.coeff, bl.last)
        JACC.parallel_for(JACC.launch_spec(sync=false), 12v, _jb_direction!, bl.p, bl.hist, t, s)
        done = false
        if _js_poll(it, target, maxsteps)
            status = only(JACC.to_host(ws.status))
            status == -1 && return :breakdown
            status == -2 && return :zero
            if status < -2
                prediction[] = -Int(status)-2
                done = true
            end
        end
        if t == _JB_LENGTH || done || it == maxsteps
            for k in 2:2:n
                JACC.parallel_for(JACC.launch_spec(sync=false), 12v, _jb_replay!, k, bl.x, bl.dirs, bl.b,
                                  bl.hist, bl.coeff, bl.last, it <= _JB_LENGTH)
            end
        end
        done && return :converged
    end
    return :limit
end
