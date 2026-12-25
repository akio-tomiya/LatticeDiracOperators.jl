# Overlap fermions

The Julia implementation uses double-precision four-dimensional Wilson
spinors and the LatticeMatrices Wilson kernel. It computes Zolotarev
coefficients in Julia and uses shifted CG for the inverse square root.
It does not call Bridge++ or the AlgRemez executable.

## Apply and invert the operator

The following bounds are for this cold example. Check them for each
ensemble before using the approximation.

```julia
import JACC
JACC.@init_backend
using Gaugefields, LatticeDiracOperators, LinearAlgebra

U = gauge_configuration((4,4,4,4); start=:cold)
b = Initialize_pseudofermion_fields(U[1], "Overlap")
gauss_distribution_fermion!(b; seed=42)
p = Dict{String,Any}(
    "Dirac_operator"=>"Overlap", "M"=>-1.0, "mass"=>0.5,
    "lower_bound"=>0.1, "upper_bound"=>3.0, "number_of_poles"=>16,
    "sign_tolerance"=>1e-12, "sign_maxiter"=>2000,
    "eps_CG"=>1e-16, "MaxCGstep"=>1000, "verbose_level"=>0)
D = Dirac_operator(U,b,p)
y, z, x = similar(b), similar(b), zero(b)
apply_sign!(y,D,b)
mul!(y,D,b)
mul!(z,D',y)
mul!(z,D'*D,b)
solve_DinvX!(x,D,y)
mul!(z,D,x)
axpby!(-1,y,1,z)
@show sqrt(real(dot(z,z)) / real(dot(y,y)))
```

For `rho = -M`, the normalized Wilson kernel `W = D.kernel` uses
`κ = 1/(8+2M)` and `factor = 1`. The operator is

```math
H = \gamma_5 W,\qquad
D(m) = (\rho + m/2) I + (\rho - m/2) \gamma_5\,\mathrm{sign}(H).
```

The lower and upper bounds apply to **absolute eigenvalues of H** outside
the projected subspace. Both must be positive. The implementation squares
these bounds internally for the rational approximation to the inverse
square root of `W' * W`. A small CG residual cannot detect an eigenvalue
outside the specified interval or an insufficient number of poles.

* `M` defaults to -1 and must lie between -4 and 0. The default `mass` is
  zero. A massless solve can be singular.
* `sign_tolerance` is the relative residual norm for each shifted system.
  Its default is 1e-12. The default number of poles is 16.
  The smallest shift serves as the CG seed. Other poles stop updating once
  their estimated residuals meet the target. The solver refreshes their
  halos before checking each true residual and corrects the solution if needed.
  With compatible SU(3) Wilson fields, the CPU and GPU share JACC kernels
  for the shifted solution and direction updates. The seed CG reuses one
  reduction workspace for the real inner product and the residual norm.
  Both reductions exclude halo storage and sum across the field communicator.
  Two active shifts share one residual load per component. An odd remaining
  shift uses the single-shift kernel. During the shared recurrence the Wilson
  normal product can use private scratch with incomplete halos. The final
  true residuals are evaluated with the public operator.
* `eps_CG` is the squared absolute residual target for the outer solver.
  The direct solve uses `"bicg"` or `"bicgstab"`. Use `D' * D` for CG.
  Always check the true residual when solving with an approximate operator.
* `set_parameters!(D; mass=0.2)`, `set_solver_parameters!(D; tolerance=1e-9)`
  and `set_rational_parameters!(D; number_of_poles=18)` update the mass,
  outer solver and inner approximation independently.
* The operator caches shifted solutions and search directions on the
  field's device. Allocate a separate operator for each concurrent solve.
  Reconstruct with `D = D(U)` after updating links. This drops the old
  projection. The gauge links are borrowed, so in-place changes cannot
  automatically invalidate eigenvectors.

## Optional JACC optimizations

Set `overlap_solver` when constructing the operator. The default is
`standard`. For repeated products, start with `blocked_multi_shift_cg`.

```julia
fast = Dirac_operator(U, b, merge(p, Dict("overlap_solver" => "blocked_multi_shift_cg")))
@show fast.overlap_solver
mul!(y, fast, b)
```

Names can be strings or symbols. Each row includes the preceding optimizations.

| Solver | Additional work performed on the field's device |
| --- | --- |
| `fused_multi_shift_cg` | Keep shifted CG coefficients and masks on the device, share a residual read across four poles and poll status every 12 iterations. |
| `device_projection` | Compute projection amplitudes and the stopping threshold on the device. Use the previous iteration count to schedule status reads, even without low modes. |
| `blocked_multi_shift_cg` | Repack links on each solve, use contiguous site storage, fuse the adjoint Wilson product with the shift and inner product, and replay pairs of shifted updates in blocks of 24 iterations. |
| `fused_outer_cg` | Keep the outer CG coefficients on the device and reduce the residual norm while updating the solution and residual. |
| `mixed_precision_cg` | Apply iterative refinement using single-precision Wilson products and shifted vectors in the correction solves. |

Public products stop updating converged solutions and check the true
residual of each pole. Blocking stores 24 residual spinors in addition
to compact links and work vectors. Try `device_projection` if memory is tight.

The optimized solver requires JACC ≥ 1.5.1 and double-precision
SU(3) spinors with a one-site halo. Projection and blocking require standard
spinor storage. Blocking also requires boundary phases of ±1 and standard
double-precision gauge fields with a matching one-site halo. Unsupported
selections raise `ArgumentError` when constructing the operator.

All choices work with MPI. Each rank keeps its local fields and uses
the field communicator for global inner products, including projections
and convergence tests. The blocked stencil exchanges spinor faces before
each Wilson hop in every split direction. Boundary phases apply only at
the global edges. The correction solves exchange faces in the precision
of their work vectors.

Run `benchmark/overlap_jacc.jl 16 7` with Julia in the selected JACC
environment to compare seven applications on a hot 16³ × 32 lattice.
Append `projected` to use a periodic cold lattice with three exact modes.
The benchmark reports relative output differences, the largest true
relative residual over all poles and synchronized timings after warmup.

### Outer CG and mixed precision

Use `fused_outer_cg` or `mixed_precision_cg` for the normal equations and the solves
inside the two-flavor overlap action. Both include `blocked_multi_shift_cg`.
The direct solve `solve_DinvX!(x, D, b)` keeps its BiCG or BiCGStab method.

```julia
Dfast = Dirac_operator(U, b, merge(p, Dict("overlap_solver" => "mixed_precision_cg")))
@show Dfast.overlap_solver
x = zero(b)
A = Dfast' * Dfast
solve_DinvX!(x, A, b)
mul!(z, A, x)
axpby!(-1, b, 1, z)
@show sqrt(real(dot(z,z))) sqrt(Dfast.eps_CG)
sea = FermiAction(Dfast, Dict("Nf" => 2))
```

The outer CG uses the supplied initial guess. During iteration, it sums
the compact pole solutions directly and skips per-pole residual repairs.
Before accepting a solution it recomputes the true residual with the
public products, including all pole checks, and enforces the absolute
tolerance `sqrt(eps_CG)`. It restarts from that residual if necessary.
The iteration limit applies across all corrections. The action starts
each solve from zero.

With `fused_outer_cg`, the compact products use the original sign tolerance.
With `mixed_precision_cg`, the correction solves use the same poles and an inner
relative target of 2e-6. The outer vectors, low-mode projection, true
residual checks, action and force evaluation retain double precision.
If a correction fails or stalls, the solver restarts with full-precision
products. The additional compact single-precision workspace includes
another 24 residual spinors. Its links are refreshed at every solve.

Run `benchmark/overlap_outer.jl 16 3` in the same environment to time
the normal solves with `blocked_multi_shift_cg`, `fused_outer_cg` and `mixed_precision_cg`.
The benchmark checks each solution against the same full-precision
operator and reports the difference from the blocked reference solution.

## Project low modes

For small lattices `overlap_lowmodes` runs the Sakurai–Sugiura solver,
orthonormalizes the resulting subspace and checks the eigenpair residuals.
It uses global host vectors during the contour solve. Its memory cost can
be substantial on large lattices. An independent Hermitian eigensolver can
also supply orthonormal field vectors and real eigenvalues of `γ5D(D.kernel)`.

```julia
U2 = gauge_configuration((2,2,2,2); start=:hot, seed=31, verbose=0)
b2 = Initialize_pseudofermion_fields(U2[1], "Overlap")
gauss_distribution_fermion!(b2; seed=42)
D2 = Dirac_operator(U2,b2,p)
modes = overlap_lowmodes(D2; threshold=0.4, seed=77, tolerance=1e-7)
@show modes.values modes.residuals
set_lowmodes!(D2, modes.values, modes.vectors; tolerance=1e-7)
apply_sign!(similar(b2),D2,b2)
set_lowmodes!(D2, nothing)
```

Converged residuals alone do not establish that every mode below the
threshold was found. Check the count and spectrum independently before
raising `lower_bound`. Restore a safe interval before disabling projection.
The sign of an exact zero mode is undefined here. The projection rejects it.

JuliaQCD uses `γ5 = diag(-1,-1,1,1)`. Bridge++ in the Chiral basis uses
the opposite sign. Negate the Bridge++ sign-function result or kernel
eigenvalues when comparing with Julia. The two signs cancel in the full
overlap operator. The optional Bridge++ backend remains available with
`"backend"=>:BridgePP` and an explicit context.


## Two-flavor overlap MD and topology fixing

For four-dimensional SU(3) fields with `ComplexF64` storage and halo width
one, `FermiAction(D, Dict("Nf"=>2))` uses the same rational approximation
as the operator. The heatbath draws `phi = D' * noise`. The potential is
`real(dot(phi, (D' * D) \ phi))`. The action solves from a zero initial
guess and checks the true outer residual against `eps_CG`.

The optional topology factor uses the same Wilson kernel. For
`delta = 2 * D.kernel.κ * mu`, it contributes the weight

```math
\frac{\det H^2}{\det(H^2+\delta^2 I)},\qquad
S_{\rm fix}=\phi^\dagger\phi + \delta^2\phi^\dagger (W^\dagger W)^{-1}\phi.
```

Its own heatbath draws `phi = H * ((H - im*delta*I) \ noise)` with one
shifted Wilson solve. The constant term is included in the potential.
The link force only differentiates the second term. You can also use
`TopologyFixingAction(D.kernel; mu=0.1)` independently of the sea action.

Starting from the unprojected `D`, `U` and spinor `b` above, give each
factor a separate pseudofermion field and a distinct random stream.

```julia
sea = PseudofermionMDAction(FermiAction(D, Dict("Nf"=>2)), similar(b))
fix = PseudofermionMDAction(TopologyFixingAction(D; mu=0.1), similar(b))
noise = similar(b)
refresh_pseudofermion!(sea, U, noise; seed=24, sweep=1)
refresh_pseudofermion!(fix, U, noise; seed=23, sweep=1)
gauge = GaugeAction(U)
loops = make_loops_fromname("plaquette", Dim=4)
append!(loops, loops')
push!(gauge, 0.5, loops)
actions = MDActionSet(; gauge, sea, fix)
driver = md_driver(U, actions; steps=2, trajectory_length=0.005)
```

For HMC, save the starting links, draw fresh momenta and pseudofermions
for every trajectory, integrate with `md_trajectory!` and apply the
Metropolis decision, restoring the saved links on rejection. Use new RNG
streams for each trajectory. The values above demonstrate the interface.
Tune the gauge coupling, mass, solver tolerances and integrator for the
ensemble. Keep the kernel, rational coefficients, interval, masses and
pseudofermions fixed across each trajectory. When smearing, use the same
smeared links for both factors. Each operator owns reusable solve storage
and must be used by one solve at a time.

### Analytic force

Write `D = a I + b W R(A)`, with `A = W' * W`. For
`x = (D' * D) \ phi` and `y = D*x`, the variation is
`-2 real(y' * dD * x)`. The direct term differentiates the leading Wilson
matrix. For every rational pole, let
`t = (A + s I) \ x` and `z = (A + s I) \ (W' * y)`. Differentiating the
resolvent contributes

```math
2 b w_s\,\mathrm{Re}\left[(Wz)^\dagger (dW)t + (Wt)^\dagger (dW)z\right].
```

Both shifted systems share CG scratch storage. The second solve retains
one extra spinor per pole. The direct and pole terms use the same JACC
Wilson link derivative on CPU and GPU.

### Limits of fixed topology

The determinant ratio suppresses zero crossings. Finite integration steps
can still jump across zero. Start in the desired sector, monitor the
Wilson kernel gap and measure the index independently. Check the rational
approximation error over the visited spectrum. A small CG residual alone
does not bound that error. The MD force differentiates the finite rational
function. Explicit low-mode projection would require derivatives of the
spectral projectors, so the action rejects projected operators. Use a
separate operator for projected measurements.
