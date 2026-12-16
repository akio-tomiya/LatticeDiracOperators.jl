#ifndef BRIDGE_FERMION_C_H
#define BRIDGE_FERMION_C_H

#include "bridge_c.h"
#if BRIDGE_ABI_VERSION != 2
#error "This wrapper requires Gaugefields C ABI 2"
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define BRIDGE_FERMION_ABI_VERSION 1
int bridge_fermion_abi_version(void);
enum { BRIDGE_NOT_CONVERGED = 3 };
typedef struct BridgeSolver BridgeSolver;
typedef struct BridgeFermion BridgeFermion;

/* Four-spinor Field_F buffers use 24 doubles per local site, Chiral basis. */
/* Allocate a zeroed native field with one or four spins. */
int bridge_fermion_allocate(BridgeFermion **out, int spins);
int bridge_fermion_create(BridgeFermion **out, const double *data, size_t bytes);
/* One-component Staggered fields use six doubles per site. */
int bridge_staggered_create(BridgeFermion **out, const double *data, size_t bytes);
int bridge_fermion_write(BridgeFermion *field, const double *data, size_t bytes);
int bridge_fermion_read(BridgeFermion *field, double *data, size_t bytes);
/* Local zero-based complex index in standard storage order. pair = {real, imag}. */
int bridge_fermion_element(BridgeFermion *f, size_t i, double pair[2], int write);
/* Global x^dag y and y <- a x + b y. */
int bridge_fermion_dot(const BridgeFermion *x, const BridgeFermion *y, double pair[2]);
int bridge_fermion_axpby(BridgeFermion *y, const BridgeFermion *x,
                         double ar, double ai, double br, double bi);
/* Borrow a local OpenACC double buffer until field destruction. The index
   is lane + width*(component + components*block), with padded volume sites.
   A null pointer on success requests host conversion. Synchronize external
   work before returning control to Bridge++ or releasing the field. */
int bridge_fermion_device_view(BridgeFermion *f, double **data, int *device,
                                int *width, int *volume, int *components);
int bridge_fermion_destroy(BridgeFermion *field);

/* Each gauge[mu] holds 18 doubles per local site, with x varying fastest.
   Re U(row,col) at offset 2*(row + 3*col + 9*site), Im at offset +1.
   The solver copies the links. Boundary signs are +1 or -1. */
int bridge_solver_create(BridgeSolver **out, const double *const gauge[4],
                         double kappa, const int boundary[4],
                         int max_iterations, double relative_tolerance);
int bridge_solver_set_gauge(BridgeSolver *solver, const double *const gauge[4]);

/* One contiguous host buffer in standard Bridge++ Field_G order.
   Re U(row,col) at 2*(col + 3*row + 9*(site + local_volume*mu)), Im at +1.
   gauge_bytes must equal 72*local_volume*sizeof(double). No halos.
   These calls copy the buffer without transposing it. */
int bridge_solver_create_field_g(BridgeSolver **out, const double *gauge,
                                 size_t gauge_bytes, double kappa,
                                 const int boundary[4], int max_iterations,
                                 double relative_tolerance);
int bridge_solver_set_gauge_field_g(BridgeSolver *solver, const double *gauge,
                                    size_t gauge_bytes);

/* Wilson and Clover use 24 doubles per site in the Chiral basis with the real part at
   2*(color + 3*spin + 12*site). Staggered uses 6 doubles per site with the real part at
   2*(color + 3*site). Im at offset +1. Input and output may alias. All buffers are on the host. */
int bridge_apply(BridgeSolver *solver, double *out, const double *source);
/* Apply the adjoint or normal operator using the same Field_F layout. */
int bridge_apply_adjoint(BridgeSolver *solver, double *out, const double *source);
int bridge_apply_normal(BridgeSolver *solver, double *out, const double *source);
/* Four-flavor staggered source P_even D^dag eta. Requires even global extents. */
int bridge_staggered_even_adjoint(BridgeSolver *solver, double *out, const double *eta);
/* Fermion force from x = (D^dag D)^-1 phi. Staggered requires even global extents
   and uses an even source for Nf=4 or a full source for Nf=8.
   The output uses the standard Field_G order. */
int bridge_fermion_force(BridgeSolver *solver, double *out, size_t bytes, const double *x);
/* Unprojected Bridge++ force_udiv matrix B in standard Field_G order.
   bridge_fermion_force returns -2 TA(V B) for the current links V.
   Use B^dagger for the Julia link pullback before projecting at the thin links. */
int bridge_fermion_force_udiv(BridgeSolver *solver, double *out, size_t bytes, const double *x);
/* Both bridge_solve and bridge_solve_native call Bridge++ directly.
   WARNING: standard CPU solvers in Bridge++ 2.1.3 call exit(EXIT_FAILURE)
   on iteration exhaustion, terminating the caller without returning a status.
   A returning solve reports ||A x - b||/||b|| for the requested system A and a method-specific count.
   Use the solution only on BRIDGE_OK. */
int bridge_solve_adjoint(BridgeSolver *solver, double *solution, const double *source,
                         double *relative_residual, int *nconv);
int bridge_solve(BridgeSolver *solver, double *solution, const double *source,
                 double *relative_residual, int *nconv);

/* CG solves D^dag D x = b. Other methods solve D x = b. BiCGStab uses complex inner products
   unless explicitly marked REAL. Zero initialization selects BiCGStab. */
enum BridgeMethod {
    BRIDGE_BICGSTAB = 0, BRIDGE_CGNR = 1, BRIDGE_CGNE = 2,
    BRIDGE_GMRES = 3, BRIDGE_BICGSTAB_L = 4, BRIDGE_BICGSTAB_DS_L = 5,
    BRIDGE_BICGSTAB_IDS_L = 6, BRIDGE_BICGSTAB_REAL = 7, BRIDGE_FBICGSTAB = 8, BRIDGE_CG = 9
};
enum BridgePreconditioner {
    BRIDGE_NONE = 0, BRIDGE_MIXED_PRECISION = 1, BRIDGE_EVEN_ODD = 2
};
enum BridgeFermionKind { BRIDGE_WILSON = 0, BRIDGE_WILSON_CLOVER = 1, BRIDGE_STAGGERED = 2,
                         BRIDGE_DOMAINWALL = 3, BRIDGE_MOBIUS = 4, BRIDGE_OVERLAP = 5, BRIDGE_GENERALIZED_WALL = 6 };
typedef struct BridgeSolverOptions {
    int method, preconditioner;
    int inner_method, inner_max_iterations;
    double inner_tolerance;
    int krylov_dim; /* GMRES(m) or BiCGStab(L) only. */
} BridgeSolverOptions;

/* Use positive height and the Bridge++ coefficients. Standard wall fields
   have 24 * local_volume * layers doubles with the layer outermost.
   Overlap uses one layer. Bounds refer to the normalized Wilson kernel. */
typedef struct BridgeChiralOptions {
    int layers, poles, sign_maxiter;
    double height, b, c, lower, upper, sign_tolerance;
    /* Two arrays of length layers for BRIDGE_GENERALIZED_WALL only. */
    const double *bs, *cs;
} BridgeChiralOptions;
int bridge_wall_allocate(BridgeFermion **out, int layers);
/* Pass a null gauge to replace an existing solver on its current links. */
int bridge_chiral_solver(BridgeSolver **out, const BridgeGauge *gauge, int family,
                         double mass, const int boundary[4], int maxiter, double tolerance,
                         const BridgeSolverOptions *opts, const BridgeChiralOptions *chiral);
int bridge_wall_force_udiv(BridgeSolver *s, BridgeSolver *pv, double *out, size_t bytes,
                           const double *solution, const double *phi);
int bridge_wall_source(BridgeSolver *s, double *data, size_t bytes);
/* Store eigenvectors on s until its next gauge or parameter update.
   values must hold wanted doubles. The threshold must exclude at least one
   converged Ritz value for the upstream eigensolver to terminate normally. */
int bridge_overlap_modes(BridgeSolver *s, int wanted, int work, int iterations, double tol,
                         double threshold, const double *seed, double *values, int *count);
int bridge_overlap_select(BridgeSolver *s, int n);
int bridge_overlap_sign_native(BridgeSolver *s, BridgeFermion *out, const BridgeFermion *source);
int bridge_overlap_sign(BridgeSolver *s, double *out, const double *source);

/* Local query after initialization. Returns 1 for available combinations. */
int bridge_solver_supported(int method, int preconditioner, int inner_method);
int bridge_solver_create_native_ex(BridgeSolver **out, const BridgeGauge *gauge,
                                   double kappa, const int boundary[4],
                                   int max_iterations, double relative_tolerance,
                                   const BridgeSolverOptions *options);

/* For Staggered supply the mass in place of kappa. Only Clover uses csw. Even-odd solves
   return full fields and a residual for the original unpreconditioned D. */
int bridge_fermion_supported(int fermion, int method, int preconditioner, int inner_method);
int bridge_solver_create_fermion(BridgeSolver **out, const BridgeGauge *gauge,
                                  int fermion, double csw, double kappa,
                                  const int boundary[4], int max_iterations,
                                  double relative_tolerance, const BridgeSolverOptions *options);

/* The solver copies native gauge data. Native spinors must be distinct. */
int bridge_solver_create_native(BridgeSolver **out, const BridgeGauge *gauge,
                                double kappa, const int boundary[4],
                                int max_iterations, double relative_tolerance);
int bridge_solver_set_gauge_native(BridgeSolver *solver, const BridgeGauge *gauge);
/* One factor of a composed normal solve, with a tighter stopping criterion.
   Set adjoint to 1 for the first solve and 0 for the second. */
int bridge_solve_factor(BridgeSolver *s, double *x, const double *b,
                        double *res, int *n, int adjoint);
int bridge_solve_factor_native(BridgeSolver *s, BridgeFermion *x, const BridgeFermion *b,
                               double *res, int *n, int adjoint);
int bridge_apply_adjoint_native(BridgeSolver *s, BridgeFermion *x, const BridgeFermion *b);
int bridge_apply_normal_native(BridgeSolver *s, BridgeFermion *x, const BridgeFermion *b);
int bridge_solve_adjoint_native(BridgeSolver *s, BridgeFermion *x, const BridgeFermion *b,
                                double *res, int *n);
int bridge_apply_native(BridgeSolver *solver, BridgeFermion *out, const BridgeFermion *source);
int bridge_solve_native(BridgeSolver *solver, BridgeFermion *out, const BridgeFermion *source,
                        double *relative_residual, int *nconv);

/* Collective. Preserve the gauge and algorithms. A successful call may
   replace *solver. On invalid settings the original remains usable. */
int bridge_solver_set_parameters(BridgeSolver **solver, double kappa_or_mass,
                                 double csw, const int boundary[4],
                                 int max_iterations, double relative_tolerance);

/* Full staggered D^dag D, independent multishift CG. Evaluate c + sum a[i]/(A+b[i])
   on source, or return the weighted fermion force in standard Field_G order
   when force=1. Shifts b must be positive and ascending. All ranks supply
   identical coefficients. The residual is the maximum true relative residual.
   WARNING: Bridge++ 2.1.3 multishift CG exits on exhaustion on all backends. */
int bridge_staggered_rational(BridgeSolver *solver, double *out, size_t out_bytes,
                              const double *source, int force, int n, double c,
                              const double *a, const double *b,
                              double *relative_residual, int *nconv);

/* Sum the unprojected force_udiv matrices with residues a after one
   multishift solve. The constant term has zero derivative. Same shifts,
   residual, iteration limits and output size as the force=1 call above. */
int bridge_staggered_rational_udiv(BridgeSolver *solver, double *out, size_t out_bytes,
                                   const double *source, int n, const double *a,
                                   const double *b, double *relative_residual, int *nconv);

/* Same shifts and convergence contract. With retain=0 write a native
   combination. With retain=1 pass out=NULL and copy individual solutions
   before the next rational solve, gauge update or parameter change. */
int bridge_staggered_rational_native(BridgeSolver *s, BridgeFermion *out,
                                     const BridgeFermion *source, int retain, int n,
                                     double c, const double *a, const double *b,
                                     double *res, int *count);
int bridge_staggered_shift_copy(BridgeSolver *s, BridgeFermion *out, int zero_based_index);

int bridge_solver_destroy(BridgeSolver *solver);

#ifdef __cplusplus
}
#endif
#endif
