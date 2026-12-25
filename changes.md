# Changes

## v1.3.2

- Select the overlap algorithm with `"overlap_solver" => "blocked_multi_shift_cg"`
  or another name below. The default is `standard`. Each optimized algorithm
  includes the preceding optimizations and uses the same rational approximation.
  - `fused_multi_shift_cg` keeps the CG scalars and convergence masks
    on the field's device and shares residual reads across four shifts.
  - `device_projection` also keeps low-mode amplitudes and the
    residual threshold on the device. The previous solve determines when
    to poll for convergence without changing the stopping criterion.
  - `blocked_multi_shift_cg` also packs sites contiguously, fuses the
    adjoint Wilson product with the shift and inner product, and updates
    pairs of shifted solutions from up to 24 stored residuals at a time.
    This option uses additional memory.
  - `fused_outer_cg` keeps outer CG coefficients on the device and
    combines vector updates with the residual norm reduction. During CG,
    it sums the packed pole solutions directly without per-pole repairs.
  - `mixed_precision_cg` uses single-precision Wilson products and shifted
    vectors in correction solves. It recomputes the true residual with the
    original operator and switches to full precision if progress stalls.
- Both outer CG options apply to `solve_DinvX!(x, D' * D, b)` and the
  two-flavor overlap action. Direct BiCG and BiCGStab solves are unchanged.
  The final check uses the existing squared absolute threshold `eps_CG`.
- Check the true residual of every pole in public products and in the
  final verification of each outer solve. Correct individual solutions
  when needed, refresh workspaces when shifts change and repack the
  correction links for each outer solve.
- These options require JACC 1.5.1 or later and SU(3) fields
  with a one-site halo and double precision. Projection and blocking use
  standard spinor storage. Blocking also requires standard links with a
  one-site halo and boundary phases of ±1. An unsupported selection
  raises `ArgumentError`.
- Run all five optimized algorithms on MPI process grids. Exchange spinors
  across each split direction, apply boundary phases at global boundaries
  and sum inner products over the field communicator.
- Add CPU and GPU regression tests for shifted systems, exact low modes,
  outer solves, forces, reversibility and MPI comparisons with a serial reference. See
  [the overlap guide](docs/src/overlap.md#optional-jacc-optimizations) and
  the benchmarks for [products](benchmark/overlap_jacc.jl) and
  [normal equations](benchmark/overlap_outer.jl).

## v1.3.1

- Fix the sign of the legacy 2D domain-wall force and momentum update.
  Use the operator's boundary phases for legacy 2D domain-wall and Wilson
  forces, including periodic time boundaries.
- Correct the general-color row-vector product in 2D and use the 2D spin
  projectors in the Wilson momentum update.
- Compute the 4D LatticeMatrices domain-wall force directly in a color
  matrix. This prevents out-of-bounds writes when the number of colors
  exceeds the four spin components.
- Add finite-difference tests for eight colors and compare the legacy 2D
  momentum update with the projected force for both time boundary conditions.

## v1.3.0

### Overlap fermions in Julia

- Construct the [overlap Dirac operator](docs/src/overlap.md) with
  `"Dirac_operator" => "Overlap"`. The Julia implementation uses
  four-dimensional `ComplexF64` Wilson spinors. It supports `D`, `D'`,
  `D' * D`, linear solves and `apply_sign!`. No Bridge++ installation is
  needed. The optional Bridge++ backend remains available.
- Specify `lower_bound` and `upper_bound` for the absolute eigenvalues of
  `H = γ₅ W`, where the normalized Wilson kernel uses `κ = 1/(8 + 2M)`.
  The default Zolotarev approximation uses 16 poles. Use
  `set_rational_parameters!` to adjust the interval, pole count and
  inner solver settings. Check the approximation over the actual spectrum
  separately from the solver residuals.
- For measurements, [project low modes](docs/src/overlap.md#project-low-modes)
  with `set_lowmodes!`. Supply eigenpairs from `overlap_lowmodes` or an
  independent eigensolver. Rebuilding the operator with `D(U)` clears the
  projection. Recompute the eigenpairs after changing the links.

### Dynamical overlap and topology fixing

- Use `FermiAction(D, Dict("Nf"=>2))` for two degenerate flavors. The
  analytic link force differentiates the same rational approximation used
  for the action. Keep its parameters fixed during each trajectory.
  Molecular dynamics rejects explicit low-mode projection.
- Add `TopologyFixingAction(D; mu=0.1)` to suppress zero crossings of the
  Wilson kernel with the determinant ratio `det(H²) / det(H² + δ² I)`,
  where `δ = 2κ mu`. Start in the desired sector and monitor the index
  and spectral gap. Finite MD steps can still cross a sector boundary.
- Both actions support Gaussian heatbath refresh, potential evaluation,
  link forces and momentum updates on SU(3) fields with halo width one.
  Give each action a separate pseudofermion field and random stream.
  See the [combined MD example](docs/src/overlap.md#two-flavor-overlap-md-and-topology-fixing).

### Solver and backend changes

- Multi-shift CG uses the smallest pole as the seed for the overlap
  approximation, skips converged shifts and checks the true residual of
  each solution. The five-argument `shiftedcg` still returns the
  unshifted solution by default.
- Share the JACC implementation between CPU and GPU. The double-precision
  SU(3) Wilson path reuses reduction storage, avoids unnecessary halo
  updates in the inner normal product and reads the residual once for
  two active shifts. Standard and packed spinor layouts are supported.
- The Julia and package compatibility bounds are unchanged. The new
  operator and actions use the existing Gaugefields and LatticeMatrices
  interfaces.

## v1.2.0

- Require Gaugefields 1.2.0 and LatticeMatrices 1.3.1 or later in their
  respective v1 series. LatticeMatrices 1.3.1 includes fixes for GPU memory
  use in the Wilson–clover force and for packed layouts in smearing and
  automatic differentiation. Native gauge links keep the original spinor type.
- Inherit the [gauge-link layout](docs/src/highlevelapi.md#fermion-storage-layouts)
  by default for Wilson, Overlap, staggered and domain-wall fields. Override
  it with `layout`, including `layout=nothing` for native storage.
  GeneralFermion also accepts `layout`. Preserve the layout in solver temporaries and
  support conversion with `reorder!`, dense vectors and Bridge++ spinors.
- Update the SU(3) generalized domain-wall even-odd adjoint to use the
  Wilson hopping calculation shared with LatticeMatrices 1.3.1. It applies
  the fifth-dimensional coefficients after hopping within each slice.
  Allocate the diagonal inverse matrices on the same device as the spinor,
  including for packed GPU layouts.
- Apply one Wilson hopping block with `wilson_hop!` and `evenodd_view`.
  See the [one-parity timings](benchmark/bridgepp/parity/README.md).
- Use projected MPI halo exchange where supported for Wilson D†D. Reuse
  reduction storage and fuse updates in double-precision SU(3) Wilson CG.
  Packed fields process the contiguous interior in physical order.
  Specialize the JACC Wilson kernels for time-only MPI partitions to avoid
  per-site allocations during CG.
- Fuse the double-precision SU(3) Wilson link force with JACC on CPU and GPU.
  Unsmeared MD projects local derivatives directly. Public force calls retain
  complete halos.
- Project the unsmeared Bridge++ Wilson force locally when MPI rank orders
  match. With a Julia Wilson action and Bridge++ CG, the three-argument
  `BridgePseudofermionMDAction` also accepts [`force_backend=:JACC`](docs/src/wilson.md)
  to compute the force from the solution spinor.
- Save one initial CG solve per [MD trajectory](docs/src/actions_forces.md#gaugefields-md-driver)
  for unsmeared two-flavor Wilson and Wilson-Clover with LatticeMatrices
  fields, including the Bridge++ provider. Pass `reuse_noise=false` to
  `refresh_pseudofermion!` to recompute the initial action.
- Add a [paired Wilson benchmark](benchmark/bridgepp/wilson_layouts.md)
  for LDO and native Bridge++ fields with residual checks. These timings
  were collected with Gaugefields 1.1.18 and LatticeMatrices 1.3.0 before
  the dependency update.

## v1.1.10

- Add Bridge++ Shamir, Möbius and generalized domain-wall solves, physical
  propagators and two-flavor HMC with optional link smearing. Support
  [layer coefficient updates](optional/bridgepp-c/bridge.md#update-generalized-domain-wall-coefficients)
  at fixed L5.
- Add Bridge++ overlap solves, sign evaluation and low-mode projection.
- Require Gaugefields.jl v1.1.18 or later in the v1 series. Add an optional
  combined gauge and fermion wrapper for unmodified Bridge++ builds.
- Add standard Wilson and staggered spinors and conversions between Julia
  and native CPU, QXS and NVIDIA OpenACC fields.
- Call Bridge++ solvers for Wilson, Wilson-Clover and staggered fields with even-odd
  preconditioning and full-system residual checks. Standard CPU solvers in
  Bridge++ 2.1.3 terminate the process on iteration exhaustion.
- Add `BridgeDiracOperator` for D, D†, D†D, direct CG on D†D and multiple sources.
- Support `"backend" => :BridgePP` in `Dirac_operator` and `DdagD_operator`,
  independent link updates with `D(U)` and the standard `FermiAction` and
  `PseudofermionMDAction` constructors.
- Add seeded Gaussian noise, global inner products and vector operations
  on standard and native spinors, plus native adjoint and normal solves.
- Add `BridgePseudofermionMDAction` for two-flavor Wilson and Wilson-Clover
  HMC and four- or eight-flavor one-link staggered HMC with Bridge++ forces.
- Add one- and two-flavor staggered RHMC using Bridge++ multishift CG,
  configurable rational coefficients and per-shift Bridge++ forces. Multishift
  CG in Bridge++ 2.1.3 terminates the process on exhaustion on all backends.
- Add optional direct CUDA/OpenACC spinor transfers and a JACC force
  for one- and two-flavor staggered RHMC. Rebuild the combined wrapper
  to use the new C entry points.
- Support stout, HEX, nHYP and polar APE/HYP in Bridge++ HMC and RHMC
  via Gaugefields link pullbacks. Expose unprojected Bridge++ derivatives
  and implement `calc_UdSfdU!` for Bridge++ actions.
- Preserve the U(3) phase of nHYP links in OpenACC Wilson and Clover
  kernels. GPU wrapper builds need the [matching kernel headers](optional/bridgepp-c/README.md#openacc-wilson-and-clover-links).
- Add `set_parameters!` and `set_solver_parameters!` to standard Julia
  operators and Bridge++ wrappers. Add `apply_rational!` and
  `set_rational_parameters!` for the Bridge++ staggered path.
- Add a [Bridge++ guide](optional/bridgepp-c/bridge.md),
  [examples](examples/bridgepp/), [integration tests](test/bridgepp/)
  and [benchmarks](benchmark/bridgepp/). Native tests remain opt-in.

## v1.1.9

- Seed shifted BiCG with a requested shifted system, avoiding unstable unshifted seed recurrences in Wilson Sakurai–Sugiura contour solves.
- Check every shifted solution against its true residual and correct recurrence drift with independent residual solves; report breakdowns explicitly instead of propagating NaNs.
- Add zero initialization and bulk Sakurai–Sugiura eigenvector loading for v1 Wilson fields, with deferred halo exchange through JACC and existing MPI communication.
- Add contour-spectrum regressions for legacy and v1 Wilson fields with three random seeds, default and stricter solver tolerances, and independently recomputed eigenpair residuals.
- Construct sparse Dirac matrices from v1 Wilson and staggered fields using bulk vector transfers, preserving the historical global field ordering.
- Add global vector import and export for staggered LatticeMatrix-backed fields through JACC and the existing MPI communication paths.
- Return borrowed temporary fields even when sparse-matrix construction fails.
- Add comparisons with legacy matrices, matrix-vector products, and spectra for both precisions and periodic/antiperiodic boundaries.

## v1.1.8

- Honor custom RHMC spectral bounds for tabulated powers and orders. Use the
  built-in tables only on `[0.0004, 64]` and generate other intervals with
  AlgRemez. Reject invalid bounds, orders, and precision values before generation.
- Include AlgRemez's executable diagnostics, interval, order, and precision in
  generation errors, including successful process exits without `approx.dat`.
  Preserve the JLL library environment and isolated temporary directories;
  display successful iteration logs only when `verbose=true`.
- Seed RHMC shifted CG with the smallest pole, so positive shifts regularize
  zero modes of the normal operator. Add a four-argument `shiftedcg` form for
  shifted solutions only. Preserve the five-argument form's unshifted output
  by default and expose `seed_shift` for callers that use it as scratch space.
- Check actual residuals of every shifted and seed solution before returning;
  correct recurrence drift with per-system CG for real shifts when necessary.
  Preserve complex shifts in the five-argument API with true-residual checks. Handle zero
  sources and initialize outputs independently of their previous contents.
- Add custom-range, AlgRemez-failure, and massless periodic Wilson regressions,
  with existing RHMC action and force checks across JACC and MPI backends.
- Include the Dirac operator `factor` in Wilson and Wilson-clover forces and
  momentum updates. For a fixed pseudofermion source and `D = factor * D0`,
  the force now scales as `factor^(-2)`, consistently with the action; previously
  it scaled as `factor^(-3)`. This affects the factored legacy faster-Wilson and
  LatticeMatrices implementations, including the clover pullback.
- Honor `eps_CG` in the legacy staggered constructor. Retain `eps` as a fallback
  and give `eps_CG` precedence when both are supplied, matching the
  LatticeMatrices constructor.
- Add finite-difference action/force and momentum-projection regressions with
  `factor = 1, 2, 0.5, -1`. Verify Wilson/Clover agreement on CPU, GPU, MPI,
  and MPI+GPU through JACC and the existing communication paths.
- Verify existing Wilson temporary-field cleanup, clover boundary-condition,
  and CG/deferred-halo regressions.

## v1.1.7

Version 1.1.7 fixes legacy JACC Wilson inner products, adds v1 Wilson component writes, dense-vector loading/conversion and seeded Z2 noise for CPU, GPU, MPI and MPI+GPU, and restores the missing legacy domain-wall setter; see the [Wilson source guide](docs/src/wilson.md#point-sources-vectors-and-z2-noise).

- Fix deprecated JACC Wilson inner products with the reduction keyword API
  supported by JACC 0.6 and 1.x, including 1.4.
- Add global component writes, dense-vector loading/conversion, and seeded
  Z2 noise for v1 Wilson fields through JACC and existing MPI communication.
  Wilson vectors retain `(color, x, y, z, t, spin)` ordering.
- Add `setvalue_fermion!` for legacy domain-wall fields by forwarding to the
  selected Wilson slice. Document component-write and halo-update contracts.

## v1.1.6

Version 1.1.6 supports CG-based Wilson/Clover action evaluation, reduces BiCGStab halo exchanges and inner products, and removes an unused, incomplete LOBPCG prototype.

- Evaluate Wilson/Clover actions with `method_CG="cg"` by solving the positive
  normal system and computing `real(phi' * (D' * D)^(-1) * phi)`, consistent
  with the force path. Direct solves with D or D' still require a supported
  non-Hermitian solver; fix the adjoint error message to report its parent method.
- Adopt the BiCGStab improvements from [PR #109](https://github.com/akio-tomiya/LatticeDiracOperators.jl/pull/109): defer
  Wilson/Clover vector-update halos until stencil use or solver return,
  write unit-factor stencil results directly, and reuse three inner products.
- Add action equivalence, true-residual, returned-halo, repeated-call, and
  failure-cleanup regressions on JACC and MPI fields.
- Remove the incomplete, unreferenced `src/LOBPCG/lobpcg.jl` prototype.
  It was neither loaded nor exported, and its
  iteration did not update eigenpairs. No public eigensolver is removed;
  the supported Sakurai-Sugiura `eigensystem` interface is unchanged.

## v1.1.5

Version 1.1.5 adds generalized domain-wall sources and gradients, corrects RHMC coefficients and AlgRemez startup on macOS, enables GeneralFermion eigensystems through JACC and MPI, and fixes Wilson/Clover boundaries, gamma5, and temporary-field cleanup.

### RHMC coefficients and AlgRemez startup

- Correct the swapped positive/negative one-eighth-power RHMC tables at
  order 10 and the negative one-eighth-power inverse-table selection at
  orders 10 and 15. This restores the intended rational approximation for
  the Nf=1 staggered molecular-dynamics force.
- Generate positive and negative half-power coefficients at order 15 with
  AlgRemez instead of referencing undefined tables.
- Fix AlgRemez startup on macOS by preserving the JLL executable environment.
  The previous wrapper retained only the executable path, dropping the
  library search environment needed to locate `libmpfr.6.dylib`.
- Run each coefficient generation in a private temporary directory so
  concurrent calls and MPI ranks cannot overwrite each other's `approx.dat`
  or `error.dat`, and existing files in the caller's directory are preserved.

### GeneralFermion vectors and Sakurai-Sugiura eigensystems

- Add global-vector conversion, bulk loading, linear component access, and
  `axpy!` for GeneralFermion. Field operations use JACC and the existing MPI
  communicator, supporting CPU, GPU, MPI, and MPI+GPU without adding a
  CUDA-specific library dependency. Global vector reads are collective;
  all ranks must supply identical global vectors or component writes.
  See the [GeneralFermion guide](docs/src/generalfermion.md#global-vectors-and-eigensystems)
  for the communication and halo-update contract.
- Support GeneralFermion in Sakurai-Sugiura eigenvector reconstruction.
  Dense moment matrices and the SVD remain on the host and are replicated
  on each MPI rank.
- Add a positive `residual_tolerance` keyword (default `1e-8`) for eigenpair
  acceptance. Honor the requested relative SVD cutoff `δ`, exclude rejected
  singular values, and center and scale contour moments to improve numerical
  conditioning. The tolerance controls acceptance, not eigenvector accuracy.
- Correct the shifted BiCG residual bound to use elementwise reciprocals,
  preventing premature convergence when different shifts converge unevenly.
  Defer internal GeneralFermion halo exchanges until operator application
  or solution return while preserving public vector-update behavior.
- Check GeneralFermion DdagD boundary phases directly, avoiding an invalid
  assumption about a wrapped `dirac` member and restoring the non-RHMC
  staggered solve path.
- Add regressions for coefficient tables and generation, concurrent calls,
  staggered sampling/actions against dense references, force finite
  differences, distributed vector operations, shifted-solve residuals,
  and eigensystems.

### WilsonClover migration

- Consolidate WilsonClover construction and forces on LatticeMatrices. The
  deprecated `hasclover=true` spelling routes MPILattice fields to the same
  implementation. Legacy gauge/fermion combinations fail before allocation
  with instructions for rebuilding the entire configuration; no hidden link
  copies are created. Historical Clover action objects are also rejected.
- Document explicit initialization and portable configuration migration in
  the [Clover migration guide](docs/src/wilson.md#clover-initialization-and-migration).
  Reject unsupported `r != 1` and the Wilson unit-diagonal even/odd solver
  rather than silently applying an incompatible Clover operator.
- Add SU(2)/SU(3) migration, solver, repeated-update and force regressions for
  cSW = -1, 0, +1 and antiperiodic/zero boundaries.

### Wilson/Clover boundary conditions

- Accept `0` alongside `+1` and `-1` in Wilson/Clover MPILattice boundary
  conditions with the corresponding LatticeMatrices zero-phase support.
  A zero phase suppresses hopping across that global boundary in both
  directions while retaining the original gauge links and Clover term.
  Extend independent stencil and solver regressions to temporal walls and
  intersecting spatial/temporal walls; field/operator mismatches still fail
  before output mutation or scratch acquisition.

- Forward Wilson field initialization keywords to the MPILattice constructor,
  preserving explicitly requested periodic or antiperiodic boundary conditions.
  Wilson and WilsonClover operators inherit the field phases when no boundary
  condition is specified and reject inconsistent parameters, input fields, or
  output fields before multiplication or solving. Invalid boundary signs are
  rejected without borrowing solver workspaces. Correct the `nowing` assertion
  message. Regression tests compare forward, adjoint, normal operators, and
  solves with an independent position-space stencil across boundary choices.

### Temporary-field cleanup

- Fix temporary-field ownership gaps identified while reviewing PR #80 and
  PR #81, without importing the historical Clover implementation from PR #80.
  BiCG and BiCGStab now release partially acquired scratch fields when setup,
  operator application, or finalization throws. Wilson/Clover action evaluation
  and force accumulation release their borrowed fermion and gauge fields on
  errors and solver nonconvergence, including failed batch acquisitions.
  Failed calls can be retried with the same pools; fields already borrowed by
  callers remain reserved. Regression tests cover failure injection, bounded
  pool reuse, and successful solves and force evaluations.

### Legacy Wilson gamma5 fixes

- Incorporates [PR #77](https://github.com/akio-tomiya/LatticeDiracOperators.jl/pull/77)
  to correct the color index in the legacy 2D Wilson `mul_γ5x!` and `apply_γ5!` helpers.
  Both gamma5 operations now apply the expected spin-dependent sign to every
  color component without an undefined-index error. Regression tests cover all
  stored components, including halos, and are included in the package and
  isolated core test runners.
- Incorporates [PR #79](https://github.com/akio-tomiya/LatticeDiracOperators.jl/pull/79)
  to correct the color index in the legacy 4D wing Wilson `apply_γ5!` helper.
  The in-place gamma5 operation now applies the expected spin-dependent sign to
  every color component without an undefined-index error. Regression tests cover all
  stored components, including halos, and are included in the package and
  isolated core test runners.

### Generalized domain-wall sources and gradients

- Incorporates [PR #105](https://github.com/akio-tomiya/LatticeDiracOperators.jl/pull/105)
  for generalized domain-wall physical sources and residual-mass coefficient
  gradients on CPU, GPU, and MPI, including multi-GPU calculations.
- Extended physical-source import and propagator helpers from Shamir to
  scalar Mobius and slice-dependent generalized coefficients, including
  nonuniform fifth-direction scaling.
- Added `domainwall_residual_mass_gradient` to compute derivatives with
  respect to real, nonuniform `bs` and `cs` for even `L5`. Adjoint solves
  include the coefficient dependence of the physical source, enabling
  gradient-based coefficient tuning for a residual-mass ratio over selected
  time slices.
- Added coefficient-aware `Renew` methods for generalized domain-wall
  operators and actions. Updates copy coefficient vectors, reuse gauge
  links and workspaces, and rebuild physical and Pauli-Villars EO caches.
- Fixed generic CG temporary-buffer cleanup on successful convergence,
  nonconvergence, and exceptions.
- Added regression coverage for coefficient renewal, physical sources,
  finite-difference gradients, Grid reference correlators, and CG cleanup
  to the standard, core, and MPI test runners.

## v1.1.4

Version 1.1.4 adds even/odd preconditioning for generalized domain-wall fermions.

### Generalized domain-wall even/odd preconditioning

- Added opt-in four-dimensional even/odd (EO) preconditioning for
  LatticeMatrices-backed `GeneralizedDomainwall` operators through
  `"evenodd" => true`, including nonuniform fifth-direction coefficients
  `as`, `bs`, and `cs`.
- Implemented the normalized even Schur operator and its adjoint, diagonal
  block inverses, and full-solution reconstruction for forward and adjoint
  solves with CG, BiCG, and BiCGStab. Public operator multiplication retains
  the full domain-wall operator. CG is also supported for non-EO solves.
- Used the same Schur determinant ratio for pseudofermion refresh, action
  evaluation, analytic gauge forces, and momentum updates. The omitted
  diagonal determinant factors are independent of the gauge field.
- Reduced intermediate halo synchronization in EO hopping and Krylov vector
  operations while keeping public matvec and successful solve outputs
  synchronized. MPI parity handling supports odd local extents when the
  global physical extents are even.
- Retained full field storage and the existing default without EO. EO
  requires even global extents in all four physical directions, a fully
  local fifth direction, and a fifth-direction boundary phase of one.

### Regression tests and validation

- Consolidated CPU, GPU, and MPI numerical checks in `test/domainwall_eo.jl`,
  covering block inverses, Schur operators, solver reconstruction,
  pseudofermion actions, force finite differences, and halo correctness.
  MPI tests compare distributed results with an undistributed reference.
- Added 44 independent dense-reference assertions for single-process runs,
  covering the Schur operator and its adjoint, full forward/adjoint
  solutions, the action, and gauge independence of the omitted determinant
  factors for colors 1 and 3, fifth extents 1 and 2, nonuniform coefficients,
  and a complex boundary phase.
- Added `test/eo/run_cuda.jl` to require a functional CUDA backend, disable
  scalar indexing, verify GPU storage, and report the selected device after
  MPI rank-to-device assignment.
- Passed 570/570 assertions with the integrated CPU runner and passed the
  common runner on both CPU MPI ranks. Verified that the CUDA entry point
  rejects the Threads backend.
- Earlier H100 NVL validation of the same production implementation passed
  534/534 single-GPU assertions and 44/44 separate dense-reference
  assertions. Two MPI ranks sharing one H100 passed 489/489 and 465/465
  assertions with host-staged communication. These results predate the
  consolidated CUDA entry point; distinct-GPU and device-direct MPI
  communication were not exercised.
- These focused checks do not cover the full package suite, long HMC
  trajectories, or production performance. See
  [the EO test documentation](test/eo/README.md) for configurations,
  commands, numerical errors, and validation dates.

## v1.1.3

Version 1.1.3 adds analytic staggered/HISQ actions and native APE, stout/EXP, HYP, HEX, and nHYP-smeared fermion HMC.

### Native-smeared fermion HMC

- Added `SmearedFermiAction` for evaluating a fermion action on Gaugefields'
  native smeared links and analytically pulling its force back to the thin
  links.
- Supported stout/EXP, HEX, nHYP, and polar-projected APE/HYP, including
  repeated complete smearing steps. Bridge++-compatible MaxReTr APE/HYP
  remains available for forward calculations but is rejected by the HMC
  wrapper with an error directing users to `projection=:polar`.
- Added `NHYPSmearedFermiAction` and the corresponding
  `refresh_nhyp_pseudofermions!` convenience API. The generic
  `refresh_smeared_pseudofermions!` API handles all differentiable native
  smearings and reuses the workspace owned by `md_driver`.

### Analytic staggered and HISQ actions

- Added `StaggeredFermiAction(U, fermion; mass, Nf, discretization=...)` for
  LatticeMatrices-backed fields. `discretization=:staggered` selects the
  one-link operator and `:hisq` selects cached full HISQ.
- Added dedicated analytic one-link and HISQ forces. The HISQ force pulls
  back through both Fat7 levels, U(3) reunitarization, and the Naik term;
  neither action requires Enzyme.
- Supported `Nf=1`, `2`, `4`, and `8`, using RHMC for the rooted `Nf=1` and
  `Nf=2` cases.
- Added complete nHYP-staggered and `4^4` HISQ HMC examples, plus comparison
  and finite-difference regression tests.

### Compatibility and validation

- Raised the minimum compatible versions to Gaugefields 1.1.5 and
  LatticeMatrices 1.2.5, where the native smearing and pullback APIs are
  available.
- Declared the standard-library `Logging` dependency used by the MD-action
  regression as a test extra so `Pkg.test` works in an isolated environment.
- Passed 53 focused CPU checks for analytic staggered/HISQ actions, nHYP and
  generic native-smearing MD providers, and the complete HISQ HMC example
  against the registered Gaugefields 1.1.5 and LatticeMatrices 1.2.5.
- Passed the complete isolated CPU package suite (448/448 checks) with the
  same registered dependency versions.

## v1.1.2

Version 1.1.2 adds a public trajectory-state reset hook for portable HMC restart.

- Added `reset_trajectory_state!(::PseudofermionMDAction)` as the public hook
  for clearing action-owned chronological solver guesses at trajectory
  boundaries. Restarting applications no longer need to inspect LDO action
  fields or Gaugefields temporary pools.
- Clear pseudofermion refresh destinations before sampling. This removes the
  dependence of standard and Möbius domain-wall refreshes on previous or
  uninitialized field contents and enables bitwise trajectory restart.
- Fixed leaked temporary-pool tokens in Wilson and domain-wall action
  constructors, eliminating repeated `All blocks are used` warnings and
  unintended growth of `PreallocatedArray` pools.
- Made pretabulated RHMC coefficient construction quiet by default. Pass
  `verbose=true` to `RHMC` to print the complete coefficient tables.

## v1.1.1

Version 1.1.1 enables HISQ for SU(N).

- Allow the LatticeMatrices HISQ wrapper to use its generic-color U(N)
  projection for SU(N), while retaining color-dimension consistency checks.
- Accept Wilsonloop.jl v1 in addition to v0.1.5.
- Keep the default full-package test focused on current CPU API regressions.
  The exploratory multi-trajectory legacy HMC suites now live in
  `test/runtests_legacy.jl` and run only in scheduled or manually dispatched
  CI jobs; Enzyme-dependent tests remain covered by the dedicated Enzyme job.

## v1.1.0

Version 1.1.0 makes MPI.jl optional. Serial CPU and single-GPU calculations no longer install or load MPI.

- Made MPI.jl a weak dependency. Serial CPU and single-GPU applications can
  load and use LDO without installing MPI.jl.
- Added an MPI package extension. Loading MPI.jl activates
  `MPI.COMM_WORLD`; constructing the first MPI-backed fermion field lazily
  initializes MPI unless the application already initialized it explicitly.
- Kept one-rank serial execution selectable with `SerialCommunicator()` even
  after `using MPI`.
- Moved the hand-written legacy MPI fermion fields to
  `ext/deprecated/mpi/`. They are compatibility-only, load after `using MPI`,
  and are scheduled for removal in a future breaking release.
- Split CI coverage into MPI-free core tests and explicit MPI integration
  tests, including the MPI initialization lifecycle.
- Raised the minimum compatible versions to Gaugefields 1.1 and
  LatticeMatrices 1.2 so MPI remains optional throughout the dependency
  graph.

## v1.0.2

Version 1.0.2 adds stout-smearing support to the pseudofermion MD driver.

- Made `PseudofermionMDAction` automatically honor stout smearing configured
  by `FermiAction(...; covneuralnet=smearing)` for pseudofermion refresh,
  action evaluation, and force evaluation. The force is pulled back to the
  thin links with the same chain rule as the legacy README HMC example.
- Added paired README HMC examples for conventional explicit integration and
  the Gaugefields MD driver, both with and without stout smearing.

## v1.0.1

Version 1.0.1 adds Gaugefields MD-driver integration and corrected Z4 noise.

- Added `PseudofermionMDAction` and `refresh_pseudofermion!` so LDO fermion
  actions can be used directly by Gaugefields' deterministic MD driver,
  `MDActionSet`, and Sexton–Weingarten integrator.
- Corrected Z4 noise from eighth-circle phases to the exact roots
  `{1, im, -1, -im}`.
- Fixed the invalid two-dimensional Z4 field indexing.
- Added seeded, backend-independent Z4 generation for the standard Wilson,
  staggered, and domain-wall LatticeMatrices fields.
- Added explicit global-site RNG stream keywords to standard Gaussian
  pseudofermion refresh, giving reproducible fields across MPI decompositions
  and CPU/GPU backends.
- Raised the Gaugefields requirement to v1.0.5, where the public MD-provider
  interface is available.
