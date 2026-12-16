export apply_rational!, set_rational_parameters!

function _bridge_rational!(out, s, b, coeffs; force=false)
    s.fermion === :Staggered && s.method === :CG ||
        throw(ArgumentError("Bridge++ rational functions require fermion=:Staggered and solver=:CG"))
    src = BridgePP.checked_buffer(s.context, b)
    dst = BridgePP.checked_buffer(s.context, out)
    return GC.@preserve out b BridgeFermionAPI.rational!(
        s.context, bridge_handle(s), dst, src, coeffs, force)
end

"""
    apply_rational!(y, D, b, approximation; inverse=false)

Apply a `LatticeDiracOperators.Rhmc.RHMC` approximation to D†D using one
Bridge++ multishift CG solve. With `inverse=true` use the opposite exponent.
Requires a full staggered operator with `solver=:CG`. Returns the maximum
true relative residual and the raw upstream count. Bridge++ 2.1.3 exits the
process on iteration exhaustion on all backends.
"""
function apply_rational!(y::_JuliaSpinor, D::BridgeDiracOperator, b::_JuliaSpinor,
                         r::Rhmc.RHMC; inverse=false)
    _bridge_prepare!(D, y, b)
    result = _bridge_rational!(D.solution, D.solver, D.source,
                               inverse ? r.coeffs_inverse : r.coeffs)
    substitute_fermion!(y, D.solution)
    return result
end

struct _BridgeRHMC
    action::Rhmc.RHMC
    md::Rhmc.RHMC
    low::Float64
    high::Float64
    precision::Int
end
