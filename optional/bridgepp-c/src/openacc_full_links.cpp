// nHYP produces U(3) links. The SU(3) cross product used by the stock
// OpenACC Wilson and Clover objects would discard the determinant phase.
// Instantiate the upstream kernels with their full-matrix branch instead.
// The link step selects these definitions in place of the four compressed
// objects. The upstream sources and archive stay untouched.
#include "bridge_defs.h"
#include "lib_alt_Accel/inline/define_params.h"
#include "lib_alt_Accel/inline/define_index.h"

#undef SU3_3RD_ROW_RECONST
using real_t = BRIDGE_SCALAR;
namespace BridgeACC {
#include "mult_Wilson_openacc-inc.h"
#include "mult_Wilson_eo_openacc-inc.h"
#include "mult_Wilson_dir_openacc-inc.h"
#include "mult_Wilson_eo_dir_openacc-inc.h"
#include "mult_Clover_openacc-inc.h"
#include "mult_CloverTerm_openacc-inc.h"
}
