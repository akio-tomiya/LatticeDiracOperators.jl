#include "bridge_fermion_c.h"
#include "bridge_internal.hpp"
#include "Field/field_F.h"
#include "lib/Solver/shiftsolver_CG.h"
#ifdef USE_ALT_QXS
// The QXS archive does not instantiate the upstream multishift template.
#include "lib/Solver/ashiftsolver_CG-tmpl.h"
#endif
#undef Nc
#include "Force/Fermion/force_F_Clover_Nf2.h"
#include "Force/Fermion/force_F_Staggered.h"

#ifdef USE_ALT_QXS
#include "lib_alt_QXS/Fopr/afopr_Wilson.h"
#include "lib_alt_QXS/Fopr/afopr_Staggered.h"
#include "lib_alt_QXS/Fopr/afopr_Staggered_eo.h"
#include "lib_alt_QXS/Field/aindex_eo.h"
#include "lib_alt_QXS/Field/aindex_eo-inc.h"
#include "lib_alt_QXS/Fopr/afopr_Wilson_eo.h"
#include "lib_alt_QXS/Fopr/afopr_Clover.h"
#include "lib_alt_QXS/Fopr/afopr_Clover_eo.h"
// The gauge boundary helpers use the selected double-precision SIMD headers.
#define VLEN VLEND
#define VLENX VLENXD
#define VLENY VLENYD
using real_t = double;
#include "lib_alt_QXS/inline/vsimd_double-inc.h"
#include "lib_alt_QXS/inline/vsimd_common_double-inc.h"
#include "lib_alt_QXS/Field/afield_Gauge-inc.h"
#undef VLEN
#undef VLENX
#undef VLENY
#elif defined(USE_ALT_ACCEL)
#include <openacc.h>
#include "lib_alt_Accel/Fopr/afopr_Wilson.h"
#include "lib_alt_Accel/Fopr/afopr_Staggered.h"
#include "lib_alt_Accel/Fopr/afopr_Staggered_eo.h"
#include "lib_alt_Accel/Field/aindex_eo.h"
#include "lib_alt_Accel/Field/aindex_eo-inc.h"
#include "lib_alt_Accel/Fopr/afopr_Wilson_eo.h"
#include "lib_alt_Accel/Fopr/afopr_Clover.h"
#include "lib_alt_Accel/Fopr/afopr_Clover_eo.h"
#endif

#ifdef BRIDGE_PACKED_FIELDS
#include "lib_alt/Solver/asolver_BiCGStab_Cmplx.h"
#include "lib_alt/Solver/asolver_CGNR.h"
#include "lib_alt/Solver/asolver_FBiCGStab.h"
#include "lib_alt/Solver/aprecond_Mixedprec.h"
using SingleField = AField<float, NativeField::IMPL>;
using Mixed = APrecond_Mixedprec<NativeField, SingleField>;
struct Wilson : AFopr_Wilson<NativeField> {
    using AFopr_Wilson<NativeField>::AFopr_Wilson;
    void set_native(Field_G& host, const NativeField& packed) {
        m_conf = &host;
#ifdef USE_ALT_QXS
#pragma omp parallel
        {
            // Match set_config_impl without changing the caller's links.
            m_U.copy(packed);
            QXS_Gauge::set_boundary(m_U, m_boundary);
        }
#else
        m_U.copy(packed);
#endif
    }
};
using LinearSolver = ASolver<NativeField>;
using Staggered = AFopr_Staggered<NativeField>;
using StaggeredEO = AFopr_Staggered_eo<NativeField>;
#ifdef USE_ALT_ACCEL
// Use only public D and gamma5 operations. In Bridge++ 2.1.3 the fused
// OpenACC Chiral Clover H kernel is missing the lower-component signs.
template<class F>
class PackedClover : public AFopr_Clover<F> {
    using Base = AFopr_Clover<F>;
    F tmp;
public:
    explicit PackedClover(const Parameters& p) : Base(p) {
        tmp.reset(this->field_nin(), this->field_nvol(), this->field_nex());
    }
    using Base::mult;
    using Base::mult_dag;
    void mult(F& out, const F& in) override {
        if (this->get_mode() != "DdagD") return Base::mult(out, in);
        this->D(tmp, in);
        this->mult_gm5(out, tmp);
        this->D(tmp, out);
        this->mult_gm5(out, tmp);
    }
    void mult_dag(F& out, const F& in) override {
        if (this->get_mode() != "D") return Base::mult_dag(out, in);
        this->mult_gm5(out, in);
        this->D(tmp, out);
        this->mult_gm5(out, tmp);
    }
};
#else
template<class F> using PackedClover = AFopr_Clover<F>;
#endif
using Clover = PackedClover<NativeField>;
using WilsonEO = AFopr_Wilson_eo<NativeField>;
using CloverEO = AFopr_Clover_eo<NativeField>;
using EvenOddOperator = AFopr<NativeField>;
#else
#include "Fopr/fopr_Wilson.h"
#include "Fopr/fopr_Wilson_eo.h"
#include "Fopr/fopr_Clover.h"
#include "Fopr/fopr_Clover_eo.h"
using Clover = Fopr_Clover;
using WilsonEO = Fopr_Wilson_eo;
using CloverEO = Fopr_Clover_eo;
using EvenOddOperator = Fopr_eo;
#include "Solver/solver_BiCGStab_Cmplx.h"
#include "Fopr/fopr_Staggered.h"
#include "Fopr/fopr_Staggered_eo.h"
using Staggered = Fopr_Staggered;
using StaggeredEO = Fopr_Staggered_eo;
#include "Solver/solver_CGNR.h"
#include "Solver/solver_CGNE.h"
#include "Solver/solver_GMRES_m_Cmplx.h"
#include "Solver/solver_BiCGStab_L_Cmplx.h"
#include "Solver/solver_BiCGStab_DS_L_Cmplx.h"
#include "Solver/solver_BiCGStab_IDS_L_Cmplx.h"
using Wilson = Fopr_Wilson;
using LinearSolver = Solver;
#endif

#include "chiral.hpp"
using namespace bridge_internal;

int bridge_fermion_abi_version(void) { return BRIDGE_FERMION_ABI_VERSION; }

#ifdef BRIDGE_PACKED_FIELDS
static void pack_field(NativeIndex& index, NativeField& packed, Field& host) {
    if (host.nex() > 1) return transfer_wall(index, packed, host, true);
    if (host.nin() == 6) convert(index, packed, host);
    else convert_spinor(index, packed, host);
}
static void unpack_field(NativeIndex& index, Field& host, NativeField& packed) {
    if (host.nex() > 1) return transfer_wall(index, packed, host, false);
    if (host.nin() == 6) reverse(index, host, packed);
    else reverse_spinor(index, host, packed);
}
#endif

struct BridgeFermion {
    Field host;
#ifdef BRIDGE_PACKED_FIELDS
    NativeField packed;
    NativeIndex index;
    NativeField& native() { return packed; }
    const NativeField& native() const { return packed; }
#else
    NativeField& native() { return host; }
    const NativeField& native() const { return host; }
#endif

    explicit BridgeFermion(int nin, int layers = 1) : host(nin, CommonParameters::Nvol(), layers) {
#ifdef BRIDGE_PACKED_FIELDS
        packed.reset(host.nin()*host.nex(), host.nvol(), 1);
#endif
    }

    void write(const double *data) {
        std::copy_n(data, host.ntot(), host.ptr(0));
#ifdef BRIDGE_PACKED_FIELDS
        pack_field(index, packed, host);
#endif
    }

    void read(double *data) {
#ifdef BRIDGE_PACKED_FIELDS
        unpack_field(index, host, packed);
#endif
        std::copy_n(host.ptr(0), host.ntot(), data);
    }
};

static int create_field(BridgeFermion **out, const double *data, size_t bytes, int nin) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(out && data && bytes == nin * sizeof(double) * CommonParameters::Nvol())) return BRIDGE_INVALID_ARGUMENT;
    std::unique_ptr<BridgeFermion> field(new BridgeFermion(nin));
    field->write(data);
    *out = field.release();
    retain_handle();
    return BRIDGE_OK;
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

static bool valid_layers(int n) {
    return n >= 2 && n <= INT_MAX / 24 / CommonParameters::Nvol();
}

int bridge_wall_allocate(BridgeFermion **out, int layers) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    const int shape[] = {layers};
    if (!all_ranks(out && valid_layers(layers)) || !same_on_all_ranks(shape, MPI_INT))
        return BRIDGE_INVALID_ARGUMENT;
    std::unique_ptr<BridgeFermion> field(new BridgeFermion(24, layers));
    field->native().set(0.0);
    *out = field.release();
    retain_handle();
    return BRIDGE_OK;
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_fermion_allocate(BridgeFermion **out, int spins) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(out && (spins == 1 || spins == 4))) return BRIDGE_INVALID_ARGUMENT;
    std::unique_ptr<BridgeFermion> field(new BridgeFermion(6 * spins));
    field->native().set(0.0);
    *out = field.release();
    retain_handle();
    return BRIDGE_OK;
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_fermion_create(BridgeFermion **out, const double *data, size_t bytes) {
    return create_field(out, data, bytes, 24);
}
int bridge_staggered_create(BridgeFermion **out, const double *data, size_t bytes) {
    return create_field(out, data, bytes, 6);
}

int bridge_fermion_write(BridgeFermion *f, const double *data, size_t bytes) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(f && data && bytes == sizeof(double) * f->host.ntot())) return BRIDGE_INVALID_ARGUMENT;
    f->write(data);
    return BRIDGE_OK;
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_fermion_read(BridgeFermion *f, double *data, size_t bytes) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(f && data && bytes == sizeof(double) * f->host.ntot())) return BRIDGE_INVALID_ARGUMENT;
    f->read(data);
    return BRIDGE_OK;
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

// Scalar access is rank-local even for packed fields. Bulk transfers remain collective.
int bridge_fermion_element(BridgeFermion *f, size_t i, double *pair, int write) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!f || !pair || i >= f->host.ntot()/2 || (write != 0 && write != 1))
        return BRIDGE_INVALID_ARGUMENT;
#ifdef BRIDGE_PACKED_FIELDS
    unpack_field(f->index, f->host, f->packed);
#endif
    if (write) {
        std::copy_n(pair, 2, f->host.ptr(0) + 2*i);
#ifdef BRIDGE_PACKED_FIELDS
        pack_field(f->index, f->packed, f->host);
#endif
    } else {
        std::copy_n(f->host.ptr(0) + 2*i, 2, pair);
    }
    return BRIDGE_OK;
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_fermion_dot(const BridgeFermion *x, const BridgeFermion *y, double *pair) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(x && y && pair && x->host.ntot() == y->host.ntot()))
        return BRIDGE_INVALID_ARGUMENT;
    const auto z = dotc(x->native(), y->native());
    pair[0] = real(z);
    pair[1] = imag(z);
    return BRIDGE_OK;
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_fermion_axpby(BridgeFermion *y, const BridgeFermion *x,
                         double ar, double ai, double br, double bi) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(x && y && x->host.ntot() == y->host.ntot()))
        return BRIDGE_INVALID_ARGUMENT;
    const dcomplex a(ar, ai), b(br, bi);
    const dcomplex factor = x == y ? a+b : b;
#ifdef USE_ALT_QXS
    // Bridge++ 2.1.3 QXS complex scal overwrites the real part before using
    // it for the imaginary part. Keep an independent operand for complex axpy.
    std::unique_ptr<NativeField> original;
    if (imag(factor) != 0.0) {
        original.reset(new NativeField);
        original->reset(y->native().nin(), y->host.nvol(), 1);
    }
#endif
#ifndef USE_ALT_ACCEL
#pragma omp parallel
#endif
    {
        if (factor == 0.0 && x != y && a == 1.0) {
            copy(y->native(), x->native());
        } else {
            if (factor == 0.0) y->native().set(0.0);
            else if (imag(factor) != 0.0) {
#ifdef USE_ALT_QXS
                copy(*original, y->native());
#pragma omp barrier
                y->native().set(0.0);
#pragma omp barrier
                axpy(y->native(), factor, *original);
#else
                scal(y->native(), factor);
#endif
            } else if (factor != 1.0) scal(y->native(), real(factor));
#pragma omp barrier
            if (x != y && a != 0.0) axpy(y->native(), a, x->native());
        }
    }
    return BRIDGE_OK;
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_fermion_device_view(BridgeFermion *f, double **data, int *device,
                                int *width, int *volume, int *components) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!f || !data || !device || !width || !volume || !components)
        return BRIDGE_INVALID_ARGUMENT;
    *data = nullptr;
    *device = -1;
    *width = *volume = *components = 0;
#ifdef USE_ALT_ACCEL
    auto& field = f->native();
    // Check the lexical block layout before exposing it to a foreign kernel.
    const int lane = f->index.idx(1, field.nin(), 0, 0);
    if (lane <= 0 || field.nvol_pad() % lane || f->index.idx(0, field.nin(), 0, 0) ||
        (field.nvol() > lane && f->index.idx(0, field.nin(), lane, 0) != field.nin()*lane))
        return BRIDGE_OK;
    acc_wait_all();
    *data = static_cast<double *>(acc_deviceptr(field.ptr(0)));
    if (!*data) return BRIDGE_INVALID_STATE;
    *device = acc_get_device_num(acc_device_nvidia);
    *width = lane;
    *volume = field.nvol_pad();
    *components = field.nin();
#endif
    return BRIDGE_OK;
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_fermion_destroy(BridgeFermion *f) {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!f) return BRIDGE_INVALID_ARGUMENT;
    delete f;
    release_handle();
    return BRIDGE_OK;
}

namespace {
struct GaugeInput {
    const double *const *columns;
    const double *field_g;
    size_t bytes;
    const BridgeGauge *native;

    bool valid() const {
        if (native) return true;
        if (columns) return columns[0] && columns[1] && columns[2] && columns[3];
        return field_g && valid_gauge_size(bytes);
    }
};

Parameters wilson_parameters(double kappa, const int *bc) {
    Parameters p;
    p.set_double("hopping_parameter", kappa);
#ifdef USE_ALT_ACCEL
    p.set_int("require_communication", 0);
#endif
    p.set_int_vector("boundary_condition", std::vector<int>(bc, bc + 4));
#ifdef USE_ALT_QXS
    p.set_string("gamma_matrix_type", "Dirac");
#else
    p.set_string("gamma_matrix_type", "Chiral");
#endif
    p.set_string("verbose_level", "Crucial");
    return p;
}
bool uses_basis(int method) {
    return method >= BRIDGE_GMRES && method <= BRIDGE_BICGSTAB_IDS_L;
}

#ifdef BRIDGE_PACKED_FIELDS
// Upstream CG can leave its count unset on iteration exhaustion.
template<class F, class Base>
struct CountedCG : Base {
    using Base::Base;
    void solve(F& x, const F& b, int& n, typename F::real_t& diff) override {
#pragma omp master
        { this->m_nconv = this->m_Niter; }
#pragma omp barrier
        Base::solve(x, b, n, diff);
    }
};

template<class F>
ASolver<F> *packed_solver(AFopr<F> *op, int method, int iterations, double tol) {
    using Real = typename F::real_t;
    const Real stop = Real(tol * tol);
    if (method == BRIDGE_CG) {
        auto *cg = new CountedCG<F, ASolver_CG<F>>(op);
        cg->set_parameters(iterations, stop);
        return cg;
    }
    if (method == BRIDGE_CGNR) {
        auto *cg = new CountedCG<F, ASolver_CGNR<F>>(op);
        cg->ASolver_CG<F>::set_parameters(iterations, stop);
        return cg;
    }
    if (method == BRIDGE_BICGSTAB_REAL) {
        auto *real = new ASolver_BiCGStab<F>(op);
        real->set_parameters(iterations, stop);
        return real;
    }
    auto *complex_solver = new ASolver_BiCGStab_Cmplx<F>(op);
    complex_solver->set_parameters(iterations, stop);
    return complex_solver;
}
#else
// Use Bridge++ directly, including on builds without factory registration.
Solver *cpu_solver(Fopr *op, int method) {
    switch (method) {
    case BRIDGE_BICGSTAB:       return new Solver_BiCGStab_Cmplx(op);
    case BRIDGE_CG:             return new Solver_CG(op);
    case BRIDGE_CGNR:           return new Solver_CGNR(op);
    case BRIDGE_CGNE:           return new Solver_CGNE(op);
    case BRIDGE_GMRES:          return new Solver_GMRES_m_Cmplx(op);
    case BRIDGE_BICGSTAB_L:     return new Solver_BiCGStab_L_Cmplx(op);
    case BRIDGE_BICGSTAB_DS_L:  return new Solver_BiCGStab_DS_L_Cmplx(op);
    case BRIDGE_BICGSTAB_IDS_L: return new Solver_BiCGStab_IDS_L_Cmplx(op);
    default: throw std::invalid_argument("unknown Bridge++ CPU solver");
    }
}
#endif
} // namespace

int bridge_fermion_supported(int fermion, int method, int precond, int inner) {
    if (!active()) return 0;
    if (fermion != BRIDGE_WILSON && fermion != BRIDGE_WILSON_CLOVER &&
        fermion != BRIDGE_STAGGERED && !domainwall(fermion) && fermion != BRIDGE_OVERLAP) return 0;
    if (fermion == BRIDGE_OVERLAP && precond != BRIDGE_NONE) return 0;
#ifndef USE_FACTORY
#ifndef BRIDGE_PACKED_FIELDS
    if (domainwall(fermion) && precond == BRIDGE_EVEN_ODD) return 0;
#endif
#endif
    if ((domainwall(fermion) || fermion == BRIDGE_OVERLAP) &&
        method != BRIDGE_BICGSTAB && method != BRIDGE_CGNR && method != BRIDGE_CG) return 0;
    if (method == BRIDGE_CG) return precond == BRIDGE_NONE && inner == 0;
    if (precond == BRIDGE_EVEN_ODD) {
        // Periodic neighbours must have opposite parity. Bridge++ halves local x.
        for (int d = 0; d < 4; ++d)
            if (CommonParameters::Lsize(d) % 2) return 0;
#ifdef USE_ALT_QXS
        if (CommonParameters::Nsize(0) % (2 * VLENXD)) return 0;
#else
        if (CommonParameters::Nsize(0) % 2) return 0;
#endif
        precond = BRIDGE_NONE;
    }
    if (fermion == BRIDGE_STAGGERED)
        return precond == BRIDGE_NONE && inner == 0 &&
               (method == BRIDGE_BICGSTAB || method == BRIDGE_CGNR);
#ifdef BRIDGE_PACKED_FIELDS
    if (method == BRIDGE_FBICGSTAB && precond == BRIDGE_MIXED_PRECISION) {
#ifdef USE_ALT_QXS
        if (CommonParameters::Nsize(0) % VLENXS || CommonParameters::Nsize(1) % VLENYS)
            return 0;
#endif
        return inner == BRIDGE_BICGSTAB || inner == BRIDGE_CGNR;
    }
    return precond == BRIDGE_NONE && inner == 0 &&
           (method == BRIDGE_BICGSTAB || method == BRIDGE_BICGSTAB_REAL || method == BRIDGE_CGNR);
#else
    return precond == BRIDGE_NONE && inner == 0 && method >= 0 &&
           method <= BRIDGE_BICGSTAB_IDS_L;
#endif
}

int bridge_solver_supported(int method, int precond, int inner) {
    return bridge_fermion_supported(BRIDGE_WILSON, method, precond, inner);
}

// Reuse half-volume fields for the Schur complement and reconstruction.
struct EvenOdd {
    std::unique_ptr<EvenOddOperator> op;
    NativeField be, bo, xe;
#ifdef BRIDGE_PACKED_FIELDS
    AIndex_eo<double, NativeField::IMPL> index;
    NativeField xo, work;
#endif

    EvenOdd(int fermion, const Parameters& params) {
        if (fermion == BRIDGE_STAGGERED) op.reset(new StaggeredEO(params));
        else if (fermion == BRIDGE_WILSON_CLOVER) op.reset(new CloverEO(params));
        else if (domainwall(fermion)) {
#if !defined(BRIDGE_PACKED_FIELDS) && defined(USE_FACTORY)
            static const bool registered = Selector_Fopr_Wilson_eo::register_factory();
            (void)registered;
#endif
            op.reset(new DomainwallEO(params));
        }
        else op.reset(new WilsonEO(params));
        const int nin = op->field_nin(), nex = op->field_nex();
        op->set_mode("D");
        const int n = CommonParameters::Nvol() / 2;
        be.reset(nin, n, nex);
        bo.reset(nin, n, nex);
        xe.reset(nin, n, nex);
#ifdef BRIDGE_PACKED_FIELDS
        xo.reset(nin, n, nex);
        work.reset(nin, n, nex);
#endif
    }

    void solve(LinearSolver& solver, NativeField& dst, const NativeField& rhs,
               int& iterations, double& diff) {
#ifdef BRIDGE_PACKED_FIELDS
        // A^-1 (b_e - D_eo B^-1 b_o), with A = D_ee and B = D_oo.
        index.split(be, bo, rhs);
#pragma omp barrier
        op->mult(work, bo, "Doo_inv");
#pragma omp barrier
        op->mult(xo, work, "Deo");
#pragma omp barrier
        axpy(be, -1.0, xo);
#pragma omp barrier
        op->mult(work, be, "Dee_inv");
        const NativeField& source = work;
#else
        op->preProp(be, bo, rhs);
        const NativeField& source = be;
#endif
#pragma omp barrier
        if (source.norm2() == 0) {
            xe.set(0.0);
            iterations = 0;
        } else {
            solver.solve(xe, source, iterations, diff);
        }
#pragma omp barrier
#ifdef BRIDGE_PACKED_FIELDS
        op->normalize_fprop(xe);
        op->mult(work, xe, "Doe");
#pragma omp barrier
        aypx(-1.0, work, bo);
#pragma omp barrier
        op->mult(xo, work, "Doo_inv");
#pragma omp barrier
        index.merge(dst, xe, xo);
#else
        op->postProp(dst, xe, bo);
#endif
    }
};

#ifdef BRIDGE_PACKED_FIELDS
using ShiftCG = AShiftsolver_CG<NativeField, AFopr<NativeField>>;
#else
using ShiftCG = Shiftsolver_CG;
#endif

struct ShiftWorkspace {
    std::vector<NativeField> solutions;
    std::unique_ptr<ShiftCG> cg;

    ShiftWorkspace(AFopr<NativeField> *op, int n, int iterations, double tol)
        : solutions(n) {
        Parameters p;
        p.set_string("verbose_level", "Crucial");
        p.set_int("number_of_shifts", n);
        p.set_int("maximum_number_of_iteration", iterations);
        p.set_double("convergence_criterion_squared", tol * tol);
        for (auto& v : solutions) v.reset(6, CommonParameters::Nvol(), 1);
        cg.reset(new ShiftCG(op, p));
    }
};

struct BridgeSolver {
    const int family, max_iterations;
    const BridgeSolverOptions options;
    const std::vector<int> boundary;
    double tolerance;
    Field_G gauge;
    Field b, x;
    const bool normal;
    Parameters force_params;
    std::unique_ptr<Force> force;
    std::unique_ptr<Field_G> force_output;
    std::unique_ptr<Wilson> kernel;
    std::unique_ptr<AFopr<NativeField>> op;
    std::unique_ptr<AFopr_Sign<NativeField>> sign;
    std::unique_ptr<LinearSolver> wall_adjoint;
    std::vector<double> eigenvalues, bs, cs;
    std::vector<NativeField> eigenvectors;
    std::unique_ptr<EvenOdd> eo;
#ifdef BRIDGE_PACKED_FIELDS
    NativeIndex index;
    NativeField packed_b, packed_x;
    std::unique_ptr<AFopr<SingleField>> inner_op;
    std::unique_ptr<ASolver<SingleField>> inner_solver;
    std::unique_ptr<Mixed> preconditioner;
#endif
    std::unique_ptr<LinearSolver> solver, factor_solver;
    std::unique_ptr<NativeField> check;

    // Separate lifetimes avoid repeated allocations between MD and acceptance.
    std::unique_ptr<ShiftWorkspace> rational, rational_force;
    int retained_shifts = 0;
    int available_modes = 0, selected_modes = 0;
    void select_modes(int n) {
        static_cast<Overlap *>(op.get())->set_lowmodes(n,&eigenvalues,&eigenvectors);
        if (sign) sign->set_lowmodes(n,&eigenvalues,&eigenvectors);
        selected_modes = n;
    }

    BridgeSolver(double kappa, const int *bc, int iterations, double tol,
                 const BridgeSolverOptions& opts, int fermion, double csw, const BridgeChiralOptions *ch)
        : family(fermion), max_iterations(iterations), options(opts), boundary(bc, bc + 4),
          tolerance(tol), gauge(CommonParameters::Nvol(), 4),
          b(fermion == BRIDGE_STAGGERED ? 6 : 24, CommonParameters::Nvol(), ch ? ch->layers : 1),
          x(b.nin(), b.nvol(), b.nex()), normal(opts.method == BRIDGE_CG) {
        auto params = wilson_parameters(ch ? 1/(8-2*ch->height) : kappa, bc);
        const bool clover = fermion == BRIDGE_WILSON_CLOVER;
        if (ch) {
            params.set_double("quark_mass", kappa);
            params.set_string("kernel_type", "Wilson");
            params.set_double("domain_wall_height", ch->height);
            if (domainwall(fermion)) {
                params.set_int("extent_of_5th_dimension", ch->layers);
                params.set_double("coefficient_b", ch->b);
                params.set_double("coefficient_c", ch->c);
                params.set_double("parameter_alpha", 1);
#ifdef BRIDGE_PACKED_FIELDS
                params.set_string("gamma_matrix_type", "Dirac");
                params.set_string("code_implementation", "5d");
                op.reset(new Domainwall(params));
#else
                kernel.reset(new Wilson(params));
                op.reset(new Domainwall(kernel.get(), params));
#endif
            } else {
                params.set_int("number_of_poles", ch->poles);
                params.set_double("lower_bound", ch->lower);
                params.set_double("upper_bound", ch->upper);
                params.set_int("maximum_number_of_iteration", ch->sign_maxiter);
                params.set_double("convergence_criterion_squared", ch->sign_tolerance * ch->sign_tolerance);
                kernel.reset(new Wilson(params));
                op.reset(new Overlap(kernel.get(), params));
            }
        } else if (fermion == BRIDGE_STAGGERED) {
            params.set_double("quark_mass", kappa);
            op.reset(new Staggered(params));
        } else if (clover) {
            params.set_double("clover_coefficient", csw);
            op.reset(new Clover(params));
        } else {
            op.reset(new Wilson(params));
        }
        force_params = params;
        force_params.set_string("gamma_matrix_type", "Chiral");
        op->set_mode("D");
        if (opts.preconditioner == BRIDGE_EVEN_ODD) eo.reset(new EvenOdd(fermion, params));
        if (fermion == BRIDGE_GENERALIZED_WALL) {
            bs.assign(ch->bs, ch->bs + ch->layers);
            cs.assign(ch->cs, ch->cs + ch->layers);
            static_cast<Domainwall *>(op.get())->set_coefficients(bs,cs);
            if (eo) static_cast<DomainwallEO *>(eo->op.get())->set_coefficients(bs,cs);
        }
        // Verify convergence against the original full system.
        check.reset(new NativeField);
        check->reset(op->field_nin(), b.nvol(), op->field_nex());
#ifdef BRIDGE_PACKED_FIELDS
        packed_b.reset(op->field_nin(), b.nvol(), 1);
        packed_x.reset(op->field_nin(), x.nvol(), 1);
        if (opts.preconditioner == BRIDGE_MIXED_PRECISION) {
            if (clover) inner_op.reset(new PackedClover<SingleField>(params));
            else inner_op.reset(new AFopr_Wilson<SingleField>(params));
            inner_op->set_mode("D");
            inner_solver.reset(packed_solver<SingleField>(inner_op.get(), opts.inner_method,
                                 opts.inner_max_iterations, opts.inner_tolerance));
            preconditioner.reset(new Mixed(inner_solver.get()));
        }
#endif
        solver = make_solver(false);
    }

    // Allow for propagation of each factor's error through the other factor.
    // Keep the usual stopping rule for standalone D and adjoint solves.
    std::unique_ptr<LinearSolver> make_solver(bool factor, bool full = false) {
        AFopr<NativeField> *system = eo && !full ? eo->op.get() : op.get();
        const auto& opts = options;
        const int iterations = max_iterations;
        double tol = tolerance;
        if (factor || eo || opts.method == BRIDGE_CGNR || opts.method == BRIDGE_CGNE)
            tol = std::max(CommonParameters::epsilon_criterion(), 0.1 * tol);
        std::unique_ptr<LinearSolver> result;
#ifdef BRIDGE_PACKED_FIELDS
        if (preconditioner) {
            auto *outer = new ASolver_FBiCGStab<NativeField>(system, preconditioner.get());
            result.reset(outer);
            outer->set_parameters(iterations, tol * tol, LinearSolver::ZERO);
        } else {
            result.reset(packed_solver<NativeField>(system, opts.method, iterations, tol));
        }
#else
        result.reset(cpu_solver(system, opts.method));
        Parameters p;
        p.set_string("verbose_level", "Crucial");
        p.set_int("maximum_number_of_iteration", iterations);
        p.set_int("maximum_number_of_restart", 1);
        p.set_double("convergence_criterion_squared", tol * tol);
        p.set_bool("use_initial_guess", false);
        p.set_double("Omega_tolerance", 0.7);
        p.set_int("number_of_orthonormal_vectors", opts.krylov_dim);
        p.set_double("tolerance_for_DynamicSelection_of_L", 0.1);
        result->set_parameters(p);
#endif
        return result;
    }

    void copy_columns(const double *const u[4]) {
        for (int mu = 0; mu < 4; ++mu)
            for (int site = 0; site < gauge.nvol(); ++site)
                for (int row = 0; row < 3; ++row)
                    for (int col = 0; col < 3; ++col) {
                        int i = 2 * (row + 3 * col + 9 * site);
                        gauge.set_ri(3 * row + col, site, mu, u[mu][i], u[mu][i+1]);
                    }
    }

    void set_gauge(GaugeInput input) {
        if (available_modes) {
            select_modes(0);
            available_modes = 0;
            eigenvectors.clear();
            eigenvalues.clear();
        }
        retained_shifts = 0;
        if (input.native) {
            std::copy_n(gauge_host(*input.native).ptr(0), gauge.ntot(), gauge.ptr(0));
        } else if (input.field_g)
            std::copy_n(input.field_g, gauge.ntot(), gauge.ptr(0));
        else
            copy_columns(input.columns);
#ifdef BRIDGE_PACKED_FIELDS
        if (inner_op) inner_op->set_config(&gauge);
        // Clover builds its local field strength from the unmodified links.
        Wilson *wilson = dynamic_cast<Wilson *>(op.get());
        if (input.native && wilson) wilson->set_native(gauge, gauge_native(*input.native));
        else
#endif
        op->set_config(&gauge);
        if (eo) eo->op->set_config(&gauge);
    }

#ifdef USE_ALT_QXS
    // The public spinors use Chiral components. QXS Wilson takes Dirac
    // components with an additional gamma_4 (see AFopr_Wilson::convert).
    // Their combined transform is its own inverse and permits in-place use.
    void rotate_spin(NativeField& dst, const NativeField& src) const {
        const double scale = 1.0 / std::sqrt(2.0);
#pragma omp parallel for
        for (int site = 0; site < src.nvol(); ++site)
            for (int c = 0; c < 3; ++c)
                for (int s = 0; s < 2; ++s)
                    for (int ri = 0; ri < 2; ++ri) {
                        int i = ri ? index.idx_SPi(c, s, site, 0) : index.idx_SPr(c, s, site, 0);
                        int j = ri ? index.idx_SPi(c, s+2, site, 0) : index.idx_SPr(c, s+2, site, 0);
                        double a = src.cmp(i), b = src.cmp(j);
                        dst.set(i, (a - b) * scale);
                        dst.set(j, -(a + b) * scale);
                    }
    }
#endif

    void prepare_force() {
        if (!force) {
            if (domainwall(family)) {
                auto *wall = new Force_F_Domainwall(force_params);
                force.reset(wall);
                if (!bs.empty())
                    wall->set_parameters(force_params.get_double("quark_mass"),
                        force_params.get_double("domain_wall_height"), b.nex(), boundary, bs, cs, 1.);
            }
            else if (b.nin() == 6)
                force.reset(new Force_F_Staggered(force_params));
            else if (dynamic_cast<Clover *>(op.get()))
                force.reset(new Force_F_Clover_Nf2(force_params));
            else
                force.reset(new Force_F_Wilson_Nf2(force_params));
            force_output.reset(new Field_G(b.nvol(), 4));
        }
#pragma omp parallel
        {
            force->set_config(&gauge);
        }
    }

    // force_udiv returns the matrix before multiplication by the link and
    // projection. Preserve it for the chain rule through link smearing.
    void evaluate_force(const Field& term, bool unprojected) {
#pragma omp parallel
        {
            if (unprojected) force->force_udiv(*force_output, term);
            else force->force_core(*force_output, term);
        }
    }

    void compute_force(double *out, const double *solution, bool unprojected) {
        prepare_force();
        std::copy_n(solution, x.ntot(), x.ptr(0));
        evaluate_force(x, unprojected);
        std::copy_n(force_output->ptr(0), force_output->ntot(), out);
    }

    int run_rational(double *out, const double *source, bool gradient, int n, double c,
                     const double *weights, const double *shifts, double& diff, int& count,
                     NativeField *native_out = nullptr, const NativeField *native_in = nullptr,
                     bool unprojected = false) {
        retained_shifts = 0;
        if (!native_in) {
            std::copy_n(source, b.ntot(), b.ptr(0));
#ifdef BRIDGE_PACKED_FIELDS
            pack_field(index, packed_b, b);
#endif
        }
#ifdef BRIDGE_PACKED_FIELDS
        const NativeField& rhs = native_in ? *native_in : packed_b;
        NativeField& result = native_out ? *native_out : packed_x;
#else
        const NativeField& rhs = native_in ? *native_in : b;
        NativeField& result = native_out ? *native_out : x;
#endif
        const double norm2 = rhs.norm2();
        if (!std::isfinite(norm2)) return BRIDGE_INVALID_ARGUMENT;
        auto& work = gradient ? rational_force : rational;
        if (!work || work->solutions.size() != size_t(n))
            work.reset(new ShiftWorkspace(op.get(), n, max_iterations, tolerance));
        auto& solutions = work->solutions;
        if (norm2 == 0) {
            if (native_in && gradient) {
                for (auto& v : solutions) v.set(0.0);
                retained_shifts = n;
            } else if (native_out) result.set(0.0);
            else std::fill_n(out, gradient ? gauge.ntot() : b.ntot(), 0.0);
            diff = 0;
            count = 0;
            return BRIDGE_OK;
        }
        const std::vector<double> sigma(shifts, shifts + n);
        op->set_mode("DdagD");
#ifndef USE_ALT_ACCEL
#pragma omp parallel
#endif
        {
            work->cg->solve(solutions, sigma, rhs, count, diff);
            if (!gradient) {
                copy(result, rhs);
                scal(result, c);
                for (int i = 0; i < n; ++i) axpy(result, weights[i], solutions[i]);
            }
        }
        op->set_mode("D");
        if (!(diff >= 0 && diff <= tolerance)) return BRIDGE_NOT_CONVERGED;
        if (native_in) {
            if (gradient) retained_shifts = n;
            return BRIDGE_OK;
        }
        if (!gradient) {
#ifdef BRIDGE_PACKED_FIELDS
            unpack_field(index, x, result);
#endif
            std::copy_n(x.ptr(0), x.ntot(), out);
            return BRIDGE_OK;
        }
        // The force is quadratic in each solution. Sum the individual
        // Bridge++ forces, keeping the host conversion buffer local.
        prepare_force();
        std::fill_n(out, gauge.ntot(), 0.0);
        for (int i = 0; i < n; ++i) {
#ifdef BRIDGE_PACKED_FIELDS
            unpack_field(index, x, solutions[i]);
            Field& term = x;
#else
            Field& term = solutions[i];
#endif
            evaluate_force(term, unprojected);
            const double *f = force_output->ptr(0);
            for (int j = 0; j < gauge.ntot(); ++j) out[j] += weights[i] * f[j];
        }
        return BRIDGE_OK;
    }

    enum class Apply { Sign, D, Adjoint, Normal, EvenAdjoint, Factor, AdjointFactor };

    int run_native(NativeField& dst, const NativeField& src, double *residual, int *count,
                   Apply mode = Apply::D) {
        const double norm_sq = residual ? src.norm2() : 0;
        if (residual && norm_sq == 0) {
            dst.set(0.0);
            *residual = 0;
            *count = 0;
            return BRIDGE_OK;
        }
#ifdef USE_ALT_QXS
        if (b.nin() == 24 && b.nex() == 1) rotate_spin(packed_b, src);
        const NativeField& rhs = b.nin() == 24 && b.nex() == 1 ? packed_b : src;
#else
        const NativeField& rhs = src;
#endif
        const bool factor = mode == Apply::Factor || mode == Apply::AdjointFactor;
        if (factor && !factor_solver) factor_solver = make_solver(true);
        // For Mobius the adjoint cannot be obtained by gamma5 conjugation.
        const bool direct_dag = residual && domainwall(family) &&
                                (mode == Apply::Adjoint || mode == Apply::AdjointFactor);
        if (direct_dag) {
            op->set_mode("Ddag");
            if (!wall_adjoint) wall_adjoint = make_solver(true, true);
        }
        if (mode == Apply::Sign && !sign) {
            sign.reset(new AFopr_Sign<NativeField>(kernel.get(), force_params));
            select_modes(selected_modes);
        }
        auto& current = direct_dag ? wall_adjoint : factor ? factor_solver : solver;
        const bool product = residual ? normal : mode == Apply::Normal;
        if (product) op->set_mode("DdagD");
#ifndef USE_ALT_ACCEL
#pragma omp parallel
#endif
        {
            if (residual) {
                // ASolver accepts a negative input count for recoverable exhaustion.
                // Standard Bridge++ 2.1.3 Solver classes exit on nonconvergence.
                int iterations = -1;
                double diff = 0;
                // Gamma5 (epsilon for Staggered) is supplied by the full
                // Bridge++ operator in its native basis, also for EO solves.
                const bool adjoint = !direct_dag && (mode == Apply::Adjoint || mode == Apply::AdjointFactor);
                if (adjoint) op->mult_gm5(*check, rhs);
#pragma omp barrier
                const NativeField& source = adjoint ? *check : rhs;
                if (eo && !direct_dag) eo->solve(*current, dst, source, iterations, diff);
                else current->solve(dst, source, iterations, diff);
#pragma omp barrier
                if (adjoint) {
                    op->mult_gm5(*check, dst);
#pragma omp barrier
                    copy(dst, *check);
#pragma omp barrier
                    op->mult_dag(*check, dst);
                } else {
                    op->mult(*check, dst);
                }
#pragma omp barrier
                axpy(*check, -1.0, rhs);
                diff = std::sqrt(check->norm2() / norm_sq);
#pragma omp master
                {
                    *count = iterations;
                    *residual = diff;
                }
            } else if (mode == Apply::Sign) {
                sign->mult(dst, rhs);
            } else if (mode == Apply::Adjoint || mode == Apply::EvenAdjoint) {
                op->mult_dag(dst, rhs);
                if (mode == Apply::EvenAdjoint) {
                    // Action_F_Staggered_lex keeps (1 + epsilon) D^dag eta / 2.
#pragma omp barrier
                    op->mult_gm5(*check, dst);
#pragma omp barrier
                    axpy(dst, 1.0, *check);
                    scal(dst, 0.5);
                }
            } else {
                op->mult(dst, rhs);
            }
        }
        if (product || direct_dag) op->set_mode("D");
#ifdef USE_ALT_QXS
        if (b.nin() == 24 && b.nex() == 1) rotate_spin(dst, dst);
#endif
        if (residual && !(*residual <= tolerance)) return BRIDGE_NOT_CONVERGED;
        return BRIDGE_OK;
    }

    int run(double *out, const double *source, double *residual, int *count, Apply mode = Apply::D) {
        const size_t size = b.ntot();
        std::copy_n(source, size, b.ptr(0));
#ifdef BRIDGE_PACKED_FIELDS
        pack_field(index, packed_b, b);
        int status = run_native(packed_x, packed_b, residual, count, mode);
        unpack_field(index, x, packed_x);
#else
        int status = run_native(x, b, residual, count, mode);
#endif
        std::copy_n(x.ptr(0), size, out);
        return status;
    }
};

static int create_solver(BridgeSolver **out, GaugeInput gauge, double kappa,
                         const int *bc, int iterations, double tol,
                         const BridgeSolverOptions& opts = {},
                         int fermion = BRIDGE_WILSON, double csw = 0,
                         BridgeSolver *previous = nullptr, const BridgeChiralOptions *ch = nullptr) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    bool valid = out && gauge.valid() && bc && std::isfinite(kappa)
              && iterations > 0 && iterations <= (INT_MAX - 1) / 2
              && tol >= CommonParameters::epsilon_criterion() && tol < 1;
    for (int d = 0; valid && d < 4; ++d) valid = bc[d] == 1 || bc[d] == -1;
    valid = valid && std::isfinite(csw) && (fermion == BRIDGE_WILSON_CLOVER || csw == 0)
          && bridge_fermion_supported(fermion, opts.method, opts.preconditioner, opts.inner_method);
#ifdef USE_ALT_ACCEL
    // The OpenACC constructors call exit for zero quark mass.
    if (fermion == BRIDGE_STAGGERED) valid = valid && kappa != 0;
#endif
    if (fermion == BRIDGE_STAGGERED && opts.preconditioner == BRIDGE_EVEN_ODD)
        valid = valid && kappa != 0;
    if (domainwall(fermion) || fermion == BRIDGE_OVERLAP) {
        valid = valid && ch && ch->height > 0 && ch->height < 4;
        if (domainwall(fermion)) {
            valid = valid && valid_layers(ch->layers) && std::isfinite(ch->b) && std::isfinite(ch->c)
                 && ch->b > 0 && (fermion != BRIDGE_GENERALIZED_WALL || (ch->bs && ch->cs))
                 && (fermion == BRIDGE_MOBIUS || (ch->b == 1 && ch->c == 0));
        } else {
            valid = valid && ch->layers == 1 && std::abs(kappa) >= CommonParameters::epsilon_criterion()
                 && ch->poles > 0 && ch->poles <= 256 && ch->sign_maxiter > 0 && ch->lower > 0
                 && ch->lower < ch->upper && std::isfinite(ch->upper)
                 && ch->sign_tolerance >= CommonParameters::epsilon_criterion() && ch->sign_tolerance < 1;
        }
    } else if (ch) valid = false;
    if (opts.preconditioner == BRIDGE_MIXED_PRECISION)
        valid = valid && opts.inner_max_iterations > 0 && opts.inner_max_iterations <= (INT_MAX-1)/2
                      && opts.inner_tolerance >= 1e-7 && opts.inner_tolerance < 1;
    else
        valid = valid && opts.inner_max_iterations == 0 && opts.inner_tolerance == 0;
    if (uses_basis(opts.method))
        valid = valid && opts.krylov_dim > 0 && opts.krylov_dim < 46340
                      && iterations <= (INT_MAX-1) / (2 * opts.krylov_dim);
    else
        valid = valid && opts.krylov_dim == 0;
    if (!all_ranks(valid)) return BRIDGE_INVALID_ARGUMENT;
    // All C int settings are exactly representable in double.
    // A mismatched stopping rule can leave peers in different MPI collectives.
    const double config[] = {kappa, tol, double(iterations), double(bc[0]), double(bc[1]),
        double(bc[2]), double(bc[3]), double(opts.method), double(opts.preconditioner),
        double(opts.inner_method), double(opts.inner_max_iterations), opts.inner_tolerance,
        double(opts.krylov_dim), double(fermion), csw};
    if (!same_on_all_ranks(config, MPI_DOUBLE)) return BRIDGE_INVALID_ARGUMENT;
    if (ch) {
        const double extra[] = {double(previous != nullptr), double(ch->layers), double(ch->poles), double(ch->sign_maxiter),
            ch->height, ch->b, ch->c, ch->lower, ch->upper, ch->sign_tolerance};
        if (!same_on_all_ranks(extra, MPI_DOUBLE)) return BRIDGE_INVALID_ARGUMENT;
        if (fermion == BRIDGE_GENERALIZED_WALL) {
            std::vector<double> rows(2*ch->layers);
            std::copy_n(ch->bs, ch->layers, rows.begin());
            std::copy_n(ch->cs, ch->layers, rows.begin()+ch->layers);
            MPI_Bcast(rows.data(), int(rows.size()), MPI_DOUBLE, 0, MPI_COMM_WORLD);
            for (int i = 0; i < ch->layers; ++i)
                valid = valid && std::isfinite(ch->bs[i]) && ch->bs[i] > 0 &&
                    std::isfinite(ch->cs[i]) && rows[i] == ch->bs[i] && rows[i+ch->layers] == ch->cs[i];
            if (!all_ranks(valid)) return BRIDGE_INVALID_ARGUMENT;
        }
    }
    if (previous && fermion == BRIDGE_STAGGERED && !previous->eo &&
        previous->max_iterations == iterations && previous->tolerance == tol &&
        std::equal(bc, bc + 4, previous->boundary.begin())) {
        auto *op = static_cast<Staggered *>(previous->op.get());
        op->set_parameters(kappa, previous->boundary);
        previous->force_params.set_double("quark_mass", kappa);
        previous->force.reset();
        previous->retained_shifts = 0;
        return BRIDGE_OK;
    }
    std::unique_ptr<BridgeSolver> s(new BridgeSolver(kappa, bc, iterations, tol, opts, fermion, csw, ch));
    s->set_gauge(gauge);
    *out = s.release();
    if (previous) delete previous;
    else retain_handle();
    return BRIDGE_OK;
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_chiral_solver(BridgeSolver **out, const BridgeGauge *g, int family, double mass,
                         const int *bc, int iterations, double tol,
                         const BridgeSolverOptions *opts, const BridgeChiralOptions *ch) {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(out && opts && ch && (g || (*out && (*out)->family == family))))
        return BRIDGE_INVALID_ARGUMENT;
    BridgeSolver *prev = g ? nullptr : *out;
    GaugeInput input{nullptr, prev ? prev->gauge.ptr(0) : nullptr,
                     prev ? sizeof(double)*prev->gauge.ntot() : 0, g};
    return create_solver(out, input, mass, bc, iterations, tol, *opts, family, 0, prev, ch);
}

int bridge_overlap_sign(BridgeSolver *s, double *out, const double *source) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(s && s->family == BRIDGE_OVERLAP && out && source)) return BRIDGE_INVALID_ARGUMENT;
    return s->run(out, source, nullptr, nullptr, BridgeSolver::Apply::Sign);
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_solver_set_parameters(BridgeSolver **handle, double parameter, double csw,
                                 const int *bc, int iterations, double tol) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(handle && *handle)) return BRIDGE_INVALID_ARGUMENT;
    auto *s = *handle;
    GaugeInput input{nullptr, s->gauge.ptr(0), size_t(s->gauge.ntot()) * sizeof(double), nullptr};
    return create_solver(handle, input, parameter, bc, iterations, tol, s->options, s->family, csw, s);
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

static int set_solver_gauge(BridgeSolver *s, GaugeInput u) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(s && u.valid())) return BRIDGE_INVALID_ARGUMENT;
    s->set_gauge(u);
    return BRIDGE_OK;
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_solver_create(BridgeSolver **out, const double *const gauge[4],
                         double kappa, const int *bc, int iterations, double tol) {
    return create_solver(out, {gauge, nullptr, 0, nullptr}, kappa, bc, iterations, tol);
}

int bridge_solver_set_gauge(BridgeSolver *s, const double *const gauge[4]) {
    return set_solver_gauge(s, {gauge, nullptr, 0, nullptr});
}

int bridge_solver_create_field_g(BridgeSolver **out, const double *gauge,
                                 size_t bytes, double kappa, const int *bc,
                                 int iterations, double tol) {
    return create_solver(out, {nullptr, gauge, bytes, nullptr}, kappa, bc, iterations, tol);
}

int bridge_solver_set_gauge_field_g(BridgeSolver *s, const double *gauge, size_t bytes) {
    return set_solver_gauge(s, {nullptr, gauge, bytes, nullptr});
}

int bridge_apply(BridgeSolver *s, double *out, const double *b) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(s && out && b)) return BRIDGE_INVALID_ARGUMENT;
    return s->run(out, b, nullptr, nullptr);
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_apply_adjoint(BridgeSolver *s, double *out, const double *b) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(s && out && b)) return BRIDGE_INVALID_ARGUMENT;
    return s->run(out, b, nullptr, nullptr, BridgeSolver::Apply::Adjoint);
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_apply_normal(BridgeSolver *s, double *out, const double *b) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(s && out && b)) return BRIDGE_INVALID_ARGUMENT;
    return s->run(out, b, nullptr, nullptr, BridgeSolver::Apply::Normal);
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

static bool even_lattice() {
    for (int d = 0; d < 4; ++d)
        if (CommonParameters::Lsize(d) % 2) return false;
    return true;
}

static bool valid_rational(BridgeSolver *s, int mode, int n, double c,
                           const double *a, const double *b, double *res, int *count) {
    if (!all_ranks(s && s->family == BRIDGE_STAGGERED && res && count && a && b &&
                   n > 0 && n <= INT_MAX / 2 && std::isfinite(c) && even_lattice()))
        return false;
    const double config[] = {double(n), double(mode), c, s->tolerance, double(s->max_iterations)};
    if (!same_on_all_ranks(config, MPI_DOUBLE)) return false;
    std::vector<double> root(2 * n);
    std::copy_n(a, n, root.begin());
    std::copy_n(b, n, root.begin() + n);
    MPI_Bcast(root.data(), 2 * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    bool valid = true;
    for (int i = 0; i < n; ++i)
        valid = valid && std::isfinite(a[i]) && std::isfinite(b[i]) && b[i] > 0 &&
                (!i || b[i] > b[i-1]) && a[i] == root[i] && b[i] == root[n+i];
    return all_ranks(valid);
}

int bridge_staggered_rational(BridgeSolver *s, double *out, size_t bytes, const double *source,
                              int force, int n, double c, const double *a, const double *b,
                              double *res, int *count) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(s && out && source && (force == 0 || force == 1) &&
                   (force ? valid_gauge_size(bytes) : bytes == s->b.ntot() * sizeof(double))) ||
        !valid_rational(s, force, n, c, a, b, res, count)) return BRIDGE_INVALID_ARGUMENT;
    return s->run_rational(out, source, force, n, c, a, b, *res, *count);
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_staggered_rational_udiv(BridgeSolver *s, double *out, size_t bytes,
                                    const double *source, int n, const double *a,
                                    const double *b, double *res, int *count) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(out && source && valid_gauge_size(bytes)) ||
        !valid_rational(s, 4, n, 0.0, a, b, res, count)) return BRIDGE_INVALID_ARGUMENT;
    return s->run_rational(out, source, true, n, 0.0, a, b, *res, *count,
                           nullptr, nullptr, true);
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_staggered_rational_native(BridgeSolver *s, BridgeFermion *out,
                                     const BridgeFermion *source, int retain, int n,
                                     double c, const double *a, const double *b,
                                     double *res, int *count) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(source && source->host.nin() == 6 &&
                   ((retain == 0 && out && out != source && out->host.nin() == 6) ||
                    (retain == 1 && !out))) ||
        !valid_rational(s, 2 + retain, n, c, a, b, res, count)) return BRIDGE_INVALID_ARGUMENT;
    return s->run_rational(nullptr, nullptr, retain, n, c, a, b, *res, *count,
                           out ? &out->native() : nullptr, &source->native());
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_staggered_shift_copy(BridgeSolver *s, BridgeFermion *out, int i) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!s || !out || out->host.nin() != 6 || i < 0 || i >= s->retained_shifts)
        return BRIDGE_INVALID_ARGUMENT;
    copy(out->native(), s->rational_force->solutions[i]);
    return BRIDGE_OK;
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_staggered_even_adjoint(BridgeSolver *s, double *out, const double *b) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(s && out && b && s->b.nin() == 6 && even_lattice()))
        return BRIDGE_INVALID_ARGUMENT;
    return s->run(out, b, nullptr, nullptr, BridgeSolver::Apply::EvenAdjoint);
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

static int fermion_force(BridgeSolver *s, double *out, size_t bytes,
                         const double *x, bool unprojected) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(s && s->family <= BRIDGE_STAGGERED && out && x && valid_gauge_size(bytes) &&
                   (s->b.nin() == 24 || even_lattice())))
        return BRIDGE_INVALID_ARGUMENT;
    s->compute_force(out, x, unprojected);
    return BRIDGE_OK;
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_fermion_force(BridgeSolver *s, double *out, size_t bytes, const double *x) {
    return fermion_force(s, out, bytes, x, false);
}

int bridge_fermion_force_udiv(BridgeSolver *s, double *out, size_t bytes, const double *x) {
    return fermion_force(s, out, bytes, x, true);
}

int bridge_solve_adjoint(BridgeSolver *s, double *out, const double *b,
                         double *res, int *n) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(s && !s->normal && out && b && res && n)) return BRIDGE_INVALID_ARGUMENT;
    if (s->b.nin() == 6 && !even_lattice()) return BRIDGE_INVALID_ARGUMENT;
    return s->run(out, b, res, n, BridgeSolver::Apply::Adjoint);
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_solve(BridgeSolver *s, double *out, const double *b, double *res, int *n) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(s && out && b && res && n)) return BRIDGE_INVALID_ARGUMENT;
    return s->run(out, b, res, n);
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_solver_create_native(BridgeSolver **out, const BridgeGauge *g,
                                double kappa, const int *bc, int iterations, double tol) {
    return create_solver(out, {nullptr, nullptr, 0, g}, kappa, bc, iterations, tol);
}

int bridge_solver_create_native_ex(BridgeSolver **out, const BridgeGauge *g,
                                   double kappa, const int *bc, int iterations, double tol,
                                   const BridgeSolverOptions *opts) {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(opts != nullptr)) return BRIDGE_INVALID_ARGUMENT;
    return create_solver(out, {nullptr, nullptr, 0, g}, kappa, bc, iterations, tol, *opts);
}

int bridge_solver_create_fermion(BridgeSolver **out, const BridgeGauge *g,
                                  int fermion, double csw, double kappa, const int *bc,
                                  int iterations, double tol, const BridgeSolverOptions *opts) {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(opts != nullptr)) return BRIDGE_INVALID_ARGUMENT;
    return create_solver(out, {nullptr, nullptr, 0, g}, kappa, bc, iterations, tol,
                         *opts, fermion, csw);
}

int bridge_solver_set_gauge_native(BridgeSolver *s, const BridgeGauge *g) {
    return set_solver_gauge(s, {nullptr, nullptr, 0, g});
}

static bool valid_spinors(BridgeSolver *s, BridgeFermion *x, const BridgeFermion *b) {
    return x && b && x != b && x->host.ntot() == s->b.ntot() && b->host.ntot() == s->b.ntot();
}

int bridge_overlap_sign_native(BridgeSolver *s, BridgeFermion *x, const BridgeFermion *b) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(s && s->family == BRIDGE_OVERLAP && valid_spinors(s, x, b)))
        return BRIDGE_INVALID_ARGUMENT;
    return s->run_native(x->native(), b->native(), nullptr, nullptr, BridgeSolver::Apply::Sign);
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_apply_native(BridgeSolver *s, BridgeFermion *x, const BridgeFermion *b) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(s && valid_spinors(s, x, b))) return BRIDGE_INVALID_ARGUMENT;
    return s->run_native(x->native(), b->native(), nullptr, nullptr);
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_solve_native(BridgeSolver *s, BridgeFermion *x, const BridgeFermion *b,
                        double *res, int *n) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(s && valid_spinors(s, x, b) && res && n)) return BRIDGE_INVALID_ARGUMENT;
    return s->run_native(x->native(), b->native(), res, n);
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_apply_adjoint_native(BridgeSolver *s, BridgeFermion *x, const BridgeFermion *b) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(s && valid_spinors(s, x, b))) return BRIDGE_INVALID_ARGUMENT;
    return s->run_native(x->native(), b->native(), nullptr, nullptr, BridgeSolver::Apply::Adjoint);
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_apply_normal_native(BridgeSolver *s, BridgeFermion *x, const BridgeFermion *b) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(s && valid_spinors(s, x, b))) return BRIDGE_INVALID_ARGUMENT;
    return s->run_native(x->native(), b->native(), nullptr, nullptr, BridgeSolver::Apply::Normal);
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_solve_adjoint_native(BridgeSolver *s, BridgeFermion *x, const BridgeFermion *b,
                                double *res, int *n) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(s && !s->normal && valid_spinors(s, x, b) && res && n))
        return BRIDGE_INVALID_ARGUMENT;
    if (s->b.nin() == 6 && !even_lattice()) return BRIDGE_INVALID_ARGUMENT;
    return s->run_native(x->native(), b->native(), res, n, BridgeSolver::Apply::Adjoint);
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_solve_factor(BridgeSolver *s, double *x, const double *b,
                        double *res, int *n, int adjoint) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(s && !s->normal && x && b && res && n)) return BRIDGE_INVALID_ARGUMENT;
    if (s->b.nin() == 6 && !even_lattice()) return BRIDGE_INVALID_ARGUMENT;
    return s->run(x, b, res, n, adjoint ? BridgeSolver::Apply::AdjointFactor : BridgeSolver::Apply::Factor);
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_solve_factor_native(BridgeSolver *s, BridgeFermion *x, const BridgeFermion *b,
                               double *res, int *n, int adjoint) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(s && !s->normal && valid_spinors(s, x, b) && res && n))
        return BRIDGE_INVALID_ARGUMENT;
    if (s->b.nin() == 6 && !even_lattice()) return BRIDGE_INVALID_ARGUMENT;
    return s->run_native(x->native(), b->native(), res, n,
                          adjoint ? BridgeSolver::Apply::AdjointFactor : BridgeSolver::Apply::Factor);
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_solver_destroy(BridgeSolver *s) {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!s) return BRIDGE_INVALID_ARGUMENT;
    delete s;
    release_handle();
    return BRIDGE_OK;
}

// For A = D(m) D(1)^-1 the action is ||D(m)^-dag D(1)^dag phi||^2.
// x = D(m)^-1 D(m)^-dag D(1)^dag phi. Bridge++ differentiates H=gamma5 R5 D,
// so the two Pauli-Villars terms take gamma5 R5 phi as their left field.
int bridge_wall_force_udiv(BridgeSolver *s, BridgeSolver *pv, double *out, size_t bytes,
                           const double *solution, const double *phi) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(s && pv && s != pv && domainwall(s->family) && pv->family == s->family &&
                   pv->force_params.get_double("quark_mass") == 1. &&
                   pv->b.nex() == s->b.nex() && out && solution && phi && valid_gauge_size(bytes)))
        return BRIDGE_INVALID_ARGUMENT;
    s->prepare_force();
    pv->prepare_force();
    auto& force = static_cast<Force_F_Domainwall&>(*pv->force);
    auto& z = pv->x;
    auto& x = s->x;
    std::copy_n(solution,x.ntot(),x.ptr(0));
    std::copy_n(phi,z.ntot(),pv->b.ptr(0));
    // Use the same Chiral host basis as the upstream force.
    Fopr_Wilson w(pv->force_params);
    Field_F slice, transformed;
    for (int l = 0; l < z.nex(); ++l) {
        copy(slice, 0, pv->b, l);
        w.mult_gm5(transformed, slice);
        copy(z, z.nex()-1-l, transformed, 0);
    }
    s->evaluate_force(x, true);
#pragma omp parallel
    {
        force.force_udiv1_Hdag(*pv->force_output,x,z);
        axpy(*s->force_output, -1., *pv->force_output);
        force.force_udiv1_H(*pv->force_output,z,x);
        axpy(*s->force_output, -1., *pv->force_output);
    }
    std::copy_n(s->force_output->ptr(0),s->gauge.ntot(),out);
    return BRIDGE_OK;
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

// Apply Grid's Dminus source convention with the same Wilson kernel.
int bridge_wall_source(BridgeSolver *s, double *data, size_t bytes) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(s && domainwall(s->family) && data && bytes == sizeof(double)*s->b.ntot()))
        return BRIDGE_INVALID_ARGUMENT;
    double c = s->force_params.get_double("coefficient_c");
    if (c == 0 && s->cs.empty()) return BRIDGE_OK;
    Fopr_Wilson w(s->force_params);
    w.set_config(&s->gauge);
    w.set_mode("D");
    Field_F in, tmp;
    const double height = s->force_params.get_double("domain_wall_height");
    for (int l : {0, s->b.nex()-1}) {
        const double scale = -(s->cs.empty() ? c : s->cs[l]) * (4-height);
        double *p = data + l*in.ntot();
        std::copy_n(p,in.ntot(),in.ptr(0));
#pragma omp parallel
        {
            w.mult(tmp,in);
            axpy(in,scale,tmp);
        }
        std::copy_n(in.ptr(0),in.ntot(),p);
    }
    return BRIDGE_OK;
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

#include "Eigen/aeigensolver_IRLanczos.h"

int bridge_overlap_modes(BridgeSolver *s, int wanted, int work, int iterations, double tol,
                         double threshold, const double *seed, double *values, int *count) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(s && s->family == BRIDGE_OVERLAP && wanted > 0 && work > 0 &&
                   wanted < 16384 && work < 16384 && iterations > 0 && threshold > 0 &&
                   std::isfinite(threshold) && tol >= CommonParameters::epsilon_criterion() &&
                   tol < 1 && seed && values && count)) return BRIDGE_INVALID_ARGUMENT;
    const double config[] = {double(wanted),double(work),double(iterations),tol,threshold};
    if (!same_on_all_ranks(config,MPI_DOUBLE)) return BRIDGE_INVALID_ARGUMENT;
    Parameters p;
    p.set_string("eigensolver_mode","abs_ascending");
    p.set_int("number_of_wanted_eigenvectors",wanted);
    p.set_int("number_of_working_eigenvectors",work);
    p.set_int("maximum_number_of_iteration",iterations);
    p.set_double("convergence_criterion_squared",tol*tol);
    p.set_double("threshold_value",threshold);
    p.set_string("verbose_level","Crucial");
    s->select_modes(0);
    s->available_modes = 0;
    s->eigenvalues.resize(wanted+work);
    s->eigenvectors = std::vector<NativeField>(wanted+work);
    for (auto& v : s->eigenvectors) v.reset(24,s->b.nvol(),1);
    std::copy_n(seed,s->b.ntot(),s->b.ptr(0));
#ifdef BRIDGE_PACKED_FIELDS
    pack_field(s->index,s->packed_b,s->b);
#ifdef USE_ALT_QXS
    s->rotate_spin(s->packed_b,s->packed_b);
#endif
    auto& src = s->packed_b;
#else
    auto& src = s->b;
#endif
    if (!(src.norm2() > 0)) return BRIDGE_INVALID_ARGUMENT;
    s->kernel->set_mode("H");
    AEigensolver_IRLanczos<NativeField,AFopr<NativeField>> lanczos(s->kernel.get(),p);
    int n = 0, nconv = 0;
    lanczos.solve(s->eigenvalues,s->eigenvectors,n,nconv,src);
    s->kernel->set_mode("D");
    if (n < 0 || n > wanted) return BRIDGE_INTERNAL_ERROR;
    for (int i = 0; i < n; ++i) {
        if (s->eigenvalues[i] == 0 || !std::isfinite(s->eigenvalues[i])) return BRIDGE_INVALID_ARGUMENT;
        values[i] = s->eigenvalues[i];
    }
    *count = s->available_modes = n;
    return BRIDGE_OK;
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_overlap_select(BridgeSolver *s, int n) try {
    if (!active()) return BRIDGE_INVALID_STATE;
    if (!all_ranks(s && s->family == BRIDGE_OVERLAP && n >= 0 && n <= s->available_modes))
        return BRIDGE_INVALID_ARGUMENT;
    const int config[] = {n};
    if (!same_on_all_ranks(config,MPI_INT)) return BRIDGE_INVALID_ARGUMENT;
    s->select_modes(n);
    return BRIDGE_OK;
} catch (...) { return BRIDGE_INTERNAL_ERROR; }
