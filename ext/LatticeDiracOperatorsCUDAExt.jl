module LatticeDiracOperatorsCUDAExt

import CUDA
import LatticeDiracOperators as LDO

# This view never owns the OpenACC allocation. The caller keeps the native
# handle alive and completes all JACC work before leaving the transfer.
function LDO._bridge_device_view(array::CUDA.CuArray, native)
    CUDA.context(array) == CUDA.context() || return nothing
    v = LDO.BridgeFermionAPI.device_view(native.context, LDO.bridge_handle(native))
    v.ptr == C_NULL && return nothing
    CUDA.deviceid(CUDA.device(array)) == v.device || return nothing
    v.width > 0 && v.components == 6 * prod(size(native)[6:end]) &&
        v.volume == cld(prod(native.context.PN), v.width) * v.width ||
        throw(DimensionMismatch("incompatible OpenACC spinor layout"))
    ptr = CUDA.CuPtr{Float64}(UInt(v.ptr))
    return (unsafe_wrap(CUDA.CuArray, ptr, (v.volume * v.components,); own=false), v.width)
end

end
