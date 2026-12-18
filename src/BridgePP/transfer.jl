const _LatticeSpinor = Union{_WallLattice,WilsonFermion_4D_MPILattice,StaggeredFermion_4D_MPILattice}

_bridge_device_view(array, native) = nothing

# Both flags affect which C collectives will be called later. Check them
# before any rank allocates native scratch or chooses a force implementation.
function _bridge_collective_choice(ctx, choice, label)
    prod(ctx.PEs) == 1 && return
    root = Ref(Int(choice))
    Communication.broadcast!(root, 0, ctx.comm)
    mismatch = Int(root[] != choice)
    iszero(Gaugefields.Communication.allreduce_sum(mismatch, ctx.comm)) ||
        throw(ArgumentError("inconsistent $label across Bridge++ ranks"))
end

# The OpenACC lexical layout groups adjacent sites into blocks, storing the
# real and imaginary components separately. The wrapper reports the width.
@inline function _bridge_device_site!(site, data, width, field, indexer, nw, upload)
    x, y, z, t = LatticeMatrices.delinearize(indexer, site, nw)
    ns = size(field, 2)
    lane = mod(site-1, width) + 1
    block = div(site-1, width)
    @inbounds for s in 1:ns, c in 1:3
        k = lane + width * (2 * (c-1 + 3*(s-1)) + 6*ns*block)
        if upload
            v = field[c,s,x,y,z,t]
            data[k] = real(v)
            data[k+width] = imag(v)
        else
            field[c,s,x,y,z,t] = complex(data[k], data[k+width])
        end
    end
    return nothing
end

function _bridge_device_transfer!(native, field, upload)
    ctx, f = native.context, field.f
    bridge_handle(native)
    valid = field isa _WallLattice ?
            (size(native) == (3, ctx.PN...,4,field.L5) && f.PN == (ctx.PN...,field.L5) &&
             f.dims == (ctx.PEs...,1) && (prod(ctx.PEs)==1 || f.comm == ctx.comm)) :
            length(size(native)) == 6 && field.NC == 3 && field.NG == last(size(native)) && f.PN == ctx.PN &&
            f.dims == ctx.PEs && (prod(ctx.PEs) == 1 || f.comm == ctx.comm)
    # All ranks must agree before entering a collective host fallback. In a
    # multidimensional grid some ranks may already be in lexical order.
    view = valid && f.coords[1:4] == ctx.coords ? _bridge_device_view(layout_storage(f), native) : nothing
    ranks = prod(ctx.PEs)
    missing = valid ? Int(isnothing(view)) : ranks + 1
    if ranks > 1
        missing = Gaugefields.Communication.allreduce_sum(missing, ctx.comm)
    end
    missing <= ranks || throw(DimensionMismatch("incompatible Bridge++ spinor geometry"))
    iszero(missing) || return false
    data, width = view
    GC.@preserve native field begin
        if field isa _WallLattice
            JACC.parallel_for(prod(f.PN), _wall_device_site!, data, width, f.A, f.indexer,
                              f.nw, upload, prod(ctx.PN), field.L5)
        else
            JACC.parallel_for(prod(f.PN), _bridge_device_site!, data, width, f.A, f.indexer, f.nw, upload)
        end
        JACC.synchronize()
    end
    if !upload
        Dirac_operators._mark_halo_dirty!(f)
        set_wing_fermion!(field)
    end
    return true
end

function copy_bridge!(dst::BridgeNativeFermion, src::_LatticeSpinor; device_transfer=true)
    device_transfer && _bridge_device_transfer!(dst, src, true) && return dst
    return copy_bridge!(dst, to_bridge(src))
end

function copy_bridge!(dst::_LatticeSpinor, src::BridgeNativeFermion; device_transfer=true)
    device_transfer && _bridge_device_transfer!(src, dst, false) && return dst
    substitute_fermion!(dst, to_bridge(src))
    return dst
end

function _native_spinor(ctx, spins)
    family = spins == 1 ? :Staggered : :Wilson
    return BridgeNativeFermion{family,typeof(ctx)}(ctx, BridgeFermionAPI.allocate_fermion(ctx, spins))
end

function to_bridge_native(x::_LatticeSpinor, ctx::BridgeContext; device_transfer=false)
    _bridge_collective_choice(ctx, device_transfer, "device_transfer")
    device_transfer || return to_bridge_native(to_bridge(x), ctx)
    native = x isa _WallLattice ? _native_wall(ctx,x.L5) : _native_spinor(ctx, x.NG)
    try
        return copy_bridge!(native, x)
    catch
        close(native)
        rethrow()
    end
end

function to_bridge_native(f::Function, x::_LatticeSpinor, ctx::BridgeContext; device_transfer=false)
    native = to_bridge_native(x, ctx; device_transfer)
    try
        return f(native)
    finally
        close(native)
    end
end

function _stage_native!(D, native, field, upload)
    if field isa BridgeNativeFermion
        upload ? substitute_fermion!(native, field) : substitute_fermion!(field, native)
    elseif D.device_transfer && field isa _LatticeSpinor &&
           _bridge_device_transfer!(native, field, upload)
        return nothing
    elseif upload
        substitute_fermion!(D.source, field)
        copy_bridge!(native, D.source)
    else
        copy_bridge!(D.solution, native)
        substitute_fermion!(field, D.solution)
    end
    return nothing
end

@inline function _wall_device_site!(site, data, width, field, indexer, nw, upload, volume, L5)
    pos = LatticeMatrices.delinearize(indexer,site,nw)
    l, v = divrem(site-1,volume)
    block, lane = divrem(v,width)
    scale = inv(sqrt(2.0))
    @inbounds for s in 1:2, c in 1:3
        i = lane + 1 + width*(2*(c-1+3*(s-1)) + 24*(l + L5*block))
        j = i + 12*width
        if upload
            a, b = field[c,s,pos...], field[c,s+2,pos...]
            u, v2 = (a-b)*scale, (a+b)*scale
            data[i], data[i+width] = real(u), imag(u)
            data[j], data[j+width] = real(v2), imag(v2)
        else
            u, v2 = complex(data[i],data[i+width]), complex(data[j],data[j+width])
            field[c,s,pos...], field[c,s+2,pos...] = (u+v2)*scale, (v2-u)*scale
        end
    end
    return nothing
end
