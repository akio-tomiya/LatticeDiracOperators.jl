export apply_rational!, set_rational_parameters!

function _bridge_rational!(out, s, b, coeffs; force=false, unprojected=false)
    s.fermion === :Staggered ||
        throw(ArgumentError("Bridge++ rational functions require fermion=:Staggered"))
    if b isa BridgeNativeFermion
        if force
            b isa BridgeNativeFermion{:Staggered} || throw(DimensionMismatch("expected staggered input"))
            dst, src = C_NULL, _solver_field(s, b)
        else
            dst, src = _solver_buffers(s, out, b)
        end
    else
        src = BridgePP.checked_buffer(s.context, b)
        dst = BridgePP.checked_buffer(s.context, out)
    end
    return GC.@preserve out b BridgeFermionAPI.rational!(
        s.context, bridge_handle(s), dst, src, coeffs, force; unprojected)
end

"""
    apply_rational!(y, D, b, approximation; inverse=false)

Apply a `LatticeDiracOperators.Rhmc.RHMC` approximation to D†D using one
Bridge++ multishift CG solve. With `inverse=true` use the opposite exponent.
Uses the full staggered operator independently of the solver for D. Returns the maximum
true relative residual and the raw upstream count. Bridge++ 2.1.3 exits the
process on iteration exhaustion on all backends.
"""
function apply_rational!(y::_JuliaSpinor, D::BridgeDiracOperator, b::_JuliaSpinor,
                         r::Rhmc.RHMC; inverse=false)
    dst, src = _bridge_prepare!(D, y, b)
    result = _bridge_rational!(dst, D.solver, src,
                               inverse ? r.coeffs_inverse : r.coeffs)
    _bridge_finish!(D, y, dst)
    return result
end

function apply_rational!(y::BridgeNativeFermion, D::BridgeDiracOperator,
                         b::BridgeNativeFermion, r::Rhmc.RHMC; inverse=false)
    return _bridge_rational!(y, D.solver, b, inverse ? r.coeffs_inverse : r.coeffs)
end

struct _BridgeRHMC
    action::Rhmc.RHMC
    md::Rhmc.RHMC
    low::Float64
    high::Float64
    precision::Int
end
