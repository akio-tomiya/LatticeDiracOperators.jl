# All ranks must make the same sequence of halo exchanges, including for
# repeated smearing. Native specifications only contain immutable parameters.
function _check_bridge_smearing(ctx, smearing)
    if prod(ctx.PEs) > 1
        key = isnothing(smearing) ? 0 : Int(hash(repr(smearing)) >> 1)
        _bridge_collective_choice(ctx, key, "link smearing")
    end
    isnothing(smearing) && return
    smearing isa NativeLinkSmearing ||
        throw(ArgumentError("expected a native Gaugefields link smearing"))
    has_smearing_pullback(smearing) ||
        throw(ArgumentError("MD requires a differentiable smearing; use projection=:polar for APE or HYP"))
end

_bridge_smearing_workspace(::Nothing, U) = nothing
function _bridge_smearing_workspace(spec::NativeLinkSmearing, U)
    return (; spec, links=map(similar, U), cache=LinkSmearingCache(U, spec), thin=map(similar, U))
end

function _bridge_md_links!(a, U, w)
    s = w.smear
    a.smearing === (isnothing(s) ? nothing : s.spec) ||
        throw(ArgumentError("MD workspace was created for a different link smearing"))
    isnothing(s) && return U
    return link_smear!(s.links, U, s.cache)
end

_bridge_pullback!(::Nothing, gradient, U) = gradient
function _bridge_pullback!(s, gradient, U)
    set_wing_U!(gradient)
    return link_smear_pullback!(s.thin, gradient, U, s.cache)
end

# Bridge++ stores B = force_udiv in standard Field_G order. Gaugefields
# needs its adjoint for the link pullback. The staging buffer is overwritten
# on the next upload, so transpose and conjugate the color indices in place.
function _adjoint_bridge_links!(data)
    matrices = reshape(data, 3, 3, :)
    @inbounds for k in axes(matrices, 3), i in 1:3
        matrices[i,i,k] = conj(matrices[i,i,k])
        for j in 1:i-1
            a, b = matrices[i,j,k], matrices[j,i,k]
            matrices[i,j,k], matrices[j,i,k] = conj(b), conj(a)
        end
    end
    return data
end
