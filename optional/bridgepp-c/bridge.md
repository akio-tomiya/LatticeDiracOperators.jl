# Bridge++ fermions in LatticeDiracOperators.jl

LatticeDiracOperators.jl 1.1.10 uses Gaugefields.jl 1.1.18 or later in the
v1 series. Gaugefields owns the runtime and gauge fields. LatticeDiracOperators
adds Wilson, Wilson-Clover, staggered, domain-wall, Möbius and overlap
operators. Two-flavor HMC includes the Wilson and wall families. One-link
staggered supports one, two, four or eight flavors.

| Task | Julia entry point | Native library |
| --- | --- | --- |
| Convert or inspect a standard spinor | [`to_bridge` and `bridge_buffer`](#standard-spinors) | None |
| Select Bridge++ in an existing Julia driver | [`Dirac_operator`, `FermiAction`, `PseudofermionMDAction`](#common-julia-interface) | `libbridge_ldo.so` |
| Apply or invert D, D† or D†D on Julia fields | [`BridgeDiracOperator`](#solve-on-julia-fields) | `libbridge_ldo.so` |
| Solve wall systems or run two-flavor HMC | [Domain-wall and Möbius](#domain-wall-and-möbius-operators) | `libbridge_ldo.so` |
| Change the fifth-coordinate coefficients | [Generalized domain-wall updates](#update-generalized-domain-wall-coefficients) | `libbridge_ldo.so` |
| Solve overlap systems and project low modes | [Overlap and the sign function](#overlap-and-the-sign-function) | `libbridge_ldo.so` |
| Convert spinors on the GPU and compute staggered RHMC forces | [Direct GPU transfers](#direct-gpu-transfers) | OpenACC `libbridge_ldo.so` |
| Reuse native allocations and inspect convergence | [`BridgeSolver`](#reuse-native-fields) | `libbridge_ldo.so` |
| Solve D†D directly with CG | [`solver=:CG`](#staggered-fields-and-direct-cg) | `libbridge_ldo.so` |
| Use smeared links in HMC or RHMC | [`PseudofermionMDAction(action, phi, smearing)`](#link-smearing) | `libbridge_ldo.so` |
| Compute inversions and fermion forces in molecular dynamics | [`BridgePseudofermionMDAction`](#hmc) | `libbridge_ldo.so` |

Package installation and the default tests require no Bridge++ build.
Native operations use four-dimensional SU(3) gauge fields. The combined library
contains the Gaugefields runtime and exposes gauge ABI 2 and fermion ABI 1.
Use this one library for the entire process. The standalone Gaugefields
library `libbridge_c.so` only provides gauge storage and runtime operations.

> [!WARNING]
> **A failed solve can terminate Julia.** On the standard CPU backend,
> Bridge++ 2.1.3 calls `exit(EXIT_FAILURE)` if a solver exhausts its
> iterations without converging. The Julia or C process exits immediately.
> An MPI launcher may then terminate the entire job. This applies to HMC
> as well. Julia cannot catch this exit or return a convergence flag.
> Multishift CG used by RHMC has this behavior on **all** backends,
> including QXS and OpenACC.
> Test `maxiter` and `tolerance` on representative inputs in a separate
> process before starting a long run. Save checkpoints between trajectories.

## Standard spinors

Run this example with Gaugefields, LatticeDiracOperators and JACC. It
copies a Julia spinor into standard Bridge++ `Field_F` order and back.

```julia
import JACC
JACC.@init_backend
using Gaugefields, LatticeDiracOperators

U = gauge_configuration((4, 4, 4, 8); start=:hot, seed=31)
source = Initialize_pseudofermion_fields(U[1], "Wilson")
gauss_distribution_fermion!(source; seed=23)

b = to_bridge(source)
raw = bridge_buffer(b)
@assert b[2, 1, 1, 1, 1, 3] == raw[2, 3, 1, 1, 1, 1]
destination = similar(source)
substitute_fermion!(destination, b)
@assert bridge_buffer(to_bridge(destination)) == raw
```

`WilsonFermion_4D_Bridge` stores the local interior in a contiguous
`ComplexF64` host array. The logical indices are `b[color,x,y,z,t,spin]`.
The array order is `(color,spin,x,y,z,t)`. Color varies fastest and x
is the fastest site coordinate. Standard conversion preserves the spin
components. The QXS wrapper handles the basis rotation during operator
application.

| Operation | Effect |
| --- | --- |
| `WilsonFermion_4D_Bridge(3, nx, ny, nz, nt; PEs, comm)` | Allocate zeroed storage from global lattice extents. |
| `StaggeredFermion_4D_Bridge(3, nx, ny, nz, nt; PEs, comm)` | Allocate one complex number per color and site. |
| `bridge_fermion(raw; owner, PEs, comm)` | Wrap an existing local array without copying. Keep the owner alive and its address fixed. |
| `bridge_buffer(b)` | Return the shared array. Writes change `b`. |
| `substitute_fermion!(b, source)` | Refill a standard buffer from a Julia field. |
| `substitute_fermion!(destination, b)` | Copy values back and refresh destination halos. |
| `from_bridge(b, source)` | Allocate and fill a new field using `source` as the storage prototype. |

`Initialize_pseudofermion_fields(B[1], "Wilson")` also selects this layout
when `B` uses `BridgeBackend()`. A prototype preserves precision, halo,
process grid and boundary phases where available. Without a prototype,
`from_bridge(b)` selects LatticeMatrices with default Wilson boundary phases.
Conversions support LatticeMatrices/JACC and legacy Wilson fields. Use the
same grid and communicator on every rank. Local indexing uses local extents.

Use `Initialize_pseudofermion_fields(B[1], "staggered")` for a one-component
field. The standard array has shape `(color,1,x,y,z,t)`. The second dimension
selects the spinor type when wrapping an array with `bridge_fermion`.
Staggered conversion supports `StaggeredFermion_4D_MPILattice` with JACC and
the same process grid. Both spinor families use host `ComplexF64` buffers.

For both families, `gauss_distribution_fermion!(b; seed=23, sweep=1)`
uses the same global site counters and JACC noise generator as the Julia
field, then copies the local interior into standard order. The keyword
form allocates a temporary LatticeMatrices field. `dot` and `norm` reduce
over the communicator. Use `axpy!`, `axpby!` and `add_fermion!` on fields
of the same layout. `convert_to_normalvector(b)` returns the global vector
in Julia logical order. It gathers the field in MPI runs.

## Build the combined library

Build once before starting MPI ranks. The [build reference](README.md)
covers Make, C clients, compiler prerequisites and diagnostics. With a
compatible existing Bridge++ build, only the wrapper needs compilation.
Supply the directory containing `libbridge.a`, `make.inc` and `include/bridge/`.
The archive must be compiled with `-fPIC`, MPI, OpenMP, SU(3) and standard
C++ complex numbers. Keep the same compiler and MPI environment active.
For OpenACC, also provide the [matching kernel headers](README.md#openacc-wilson-and-clover-links)
and GNU ar. The default source build supplies the headers. For a separately
installed archive set `ENV["BRIDGE_ACCEL_SRC"]` to the absolute path of
`src/lib_alt_Accel/BridgeOpenACC/src` in the corresponding source tree
before calling the wrapper builder.

```julia
using Gaugefields, LatticeDiracOperators

bridge = "/absolute/path/to/BridgePP/build"
root = joinpath(homedir(), "bridge-libs")
lib = LatticeDiracOperators.build_bridge_wrapper(bridge; backend=:cpu, build_root=root)
println(lib)
println(basename(lib))   # libbridge_ldo.so
@assert isfile(lib)
```

To build from source, replace the `bridge = ...` line with the call below.
Gaugefields configures and compiles an unmodified copy of Bridge++ in a
fresh directory. Keep the returned path for future wrapper builds.

```julia
bridge = Gaugefields.build_bridge(
    "/absolute/path/to/BridgePP";
    backend=:cpu,
    cxx="mpic++",
    cxxflags="-O3 -march=native -fopenmp -fPIC",
    jobs=16,
)
```

The source build accepts an MPI C++ driver name or path. Omit `cxx` and
`cxxflags` for the backend defaults. Custom flags replace the defaults,
including the GPU architecture options. The build adds `-fPIC` if absent.
The wrapper reuses the compiler settings from `make.inc`. Use
`-march=native` only if the execution nodes support the build host's
instruction set.

Pass the same backend to both calls. With an explicit `build_root`, the
wrapper path is `<build_root>/<backend>/libbridge_ldo.so`. Each helper
otherwise creates a separate temporary directory that survives Julia exit
but may be removed by system cleanup. Use a fresh root for a new archive.
Choose paths without whitespace.

## Common Julia interface

The [complete example](../../examples/bridgepp/common_interface.jl) solves
a staggered system, updates the mass and runs a two-flavor RHMC proposal.
Start a fresh process after building the combined library.

```sh
julia examples/bridgepp/common_interface.jl /path/to/libbridge_ldo.so 12
```

The only additional entries needed for this operator are `"backend"` and
`"context"`. Supply the path explicitly. A Julia spinor, a standard Bridge++
spinor or a native spinor can serve as the prototype.

```julia
import JACC
JACC.@init_backend
using Gaugefields, LatticeDiracOperators, LinearAlgebra

U = gauge_configuration((8, 4, 4, 8); start=:hot, seed=31)
x = Initialize_pseudofermion_fields(U[1], "staggered")
gauss_distribution_fermion!(x; seed=23)
ctx = BridgeContext(only(ARGS), U)
p = Dict{String,Any}("Dirac_operator" => "staggered", "mass" => 0.7,
                     "backend" => :BridgePP, "context" => ctx)
D = Dirac_operator(U, x, p)
b, y = similar(x), similar(x)
mul!(b, D, x)
result = solve_DinvX!(y, D, b)
set_parameters!(D; mass=0.6)

action = FermiAction(D, Dict("Nf" => 2))
phi = similar(x)
pf = PseudofermionMDAction(action, phi)
refresh_pseudofermion!(pf, U, x; seed=23, sweep=1)
@show result.residual evaluate_FermiAction(action, U, phi)
close(D)
close(ctx)
```

| Dictionary key | Meaning |
| --- | --- |
| `"Dirac_operator"` | `"Wilson"`, `"WilsonClover"`, `"staggered"`, `"Domainwall"`, `"MobiusDomainwall"`, `"GeneralizedDomainwall"` or `"Overlap"` |
| `"κ"` or `"kappa"` | Wilson hopping parameter. Clover also uses `"cSW"` (default 1.5612). |
| `"mass"` | Staggered, wall or overlap mass |
| Wall and overlap parameters | Use the same names as the Julia keyword arguments below. |
| `"boundarycondition"` | Four signs, taken from the LatticeMatrices prototype when available. Otherwise the default is (1,1,1,−1). |
| `"device_transfer"` | Set to `true` for direct CUDA/OpenACC spinor transfers. Defaults to `false`. |
| `"solver"` or `"method_CG"` | Bridge++ method name, for example `:BiCGStab` or `"bicgstab"` |
| `"maxiter"` or `"MaxCGstep"` | Iteration limit, default 1000 |
| `"tolerance"` | Relative residual, default 1e-12. Supply this explicitly if the dictionary contains the Julia stopping criterion `"eps_CG"`. |
| `"preconditioner"` | `:none`, `:EvenOdd` or `:MixedPrecision` where supported. Inner options and `"krylov_dim"` use the names from `BridgeSolver`. |

`D(V)` returns an independent operator with the current parameters and the
links from V. Close both operators. `set_gauge!(D, V)` reuses the existing
operator in place. `DdagD_operator(U, x, p)` defaults to BiCGStab for wall ratios and direct CG otherwise. It owns
its operator, so call `close` on the result. `D' * D` and `DdagD_operator(D)`
borrow D. Close D after its last use.

The action and the MD provider borrow D. Each action evaluation refreshes
D's gauge copy from the supplied links. Pass `pf` directly to
`MDActionSet(; gauge, fermion=pf)`. Use `set_parameters!(D; mass=...)`
once between trajectories and refresh `pf` before the next trajectory.
The lower-level calls `gauss_sampling_in_action!`, `sample_pseudofermions!`
and `evaluate_FermiAction` also accept a Bridge++ action. For the projected
MD force use `Gaugefields.md_force!` with the provider. The lower-level
`calc_UdSfdU!(out, action, U, phi)` computes the unprojected link product
for the supplied U. See [link smearing](#link-smearing) for the chain rule
and [HMC](#hmc) for the supported flavor counts,
rational approximations and the alternative adapter for existing Julia actions.

## Solve on Julia fields

Run this complete example in a new Julia process after the CPU build.
Replace `lib` with the printed path when using another output directory.
The Julia Wilson operator constructs the right-hand side from a known
solution. The Bridge++ operator solves the system. The final comparison
checks the recovered spinor independently of the reported residual.

```julia
import JACC
JACC.@init_backend
using Gaugefields, LatticeDiracOperators, LinearAlgebra

lib = joinpath(homedir(), "bridge-libs", "cpu", "libbridge_ldo.so")
U = gauge_configuration((4, 4, 4, 8); start=:hot, seed=31)
xtrue = Initialize_pseudofermion_fields(U[1], "Wilson")
gauss_distribution_fermion!(xtrue; seed=23)
κ = 0.12
reference = Dirac_operator(U, xtrue, Dict("Dirac_operator" => "Wilson", "κ" => κ))
rhs = similar(xtrue)
mul!(rhs, reference, xtrue)

ctx = BridgeContext(lib, U)
D = BridgeDiracOperator(U, ctx; kappa=κ, solver=:BiCGStab, tolerance=1e-12)
x = similar(rhs)
result = solve_DinvX!(x, D, rhs)
close(D)
close(ctx)

expected = bridge_buffer(to_bridge(xtrue))
error_x = norm(bridge_buffer(to_bridge(x)) - expected) / norm(expected)
@show result.residual result.nconv error_x
@assert result.converged && result.residual <= 1e-12 && error_x < 1e-10
```

For a distributed check use the [Wilson example](../../examples/bridgepp/wilson_solver.jl),
which reduces the squared norms over all ranks.

### Clover, adjoints and multiple sources

Use the following block with the same `U`, `rhs`, `xtrue` and `lib` **in place of**
the Wilson context and solve above. Here `rhs` is an arbitrary source.
The Wilson reference solution does not apply to the Clover operator.

```julia
ctx = BridgeContext(lib, U)
@show bridge_solvers(ctx; fermion=:Clover)
D = BridgeDiracOperator(U, ctx; fermion=:Clover, kappa=0.08, csw=1.2,
                        solver=:BiCGStab, preconditioner=:EvenOdd)
x = similar(rhs)
direct = solve_DinvX!(x, D, rhs)
adjoint_result = solve_DinvX!(x, D', rhs)
normal = solve_DinvX!(x, D' * D, rhs)
sources = [rhs, xtrue]
solutions = map(similar, sources)
results = solve_DinvX!(solutions, D, sources)
close(D)
close(ctx)
```

- `mul!(y, D, x)`, `mul!(y, D', x)` and `mul!(y, D' * D, x)` call Bridge++
  for D, D† and D†D. `DdagD_operator(D)` and `D' * D` share the same operator.
  The OpenACC Clover adapter composes Bridge++ D and γ₅ to preserve the
  Chiral spin signs in the adjoint and normal products.
- An adjoint solve uses one solve of D with the Bridge++ γ₅ transformation
  on both sides. Staggered uses the site parity sign ε and requires even
  global extents for this transformation.
- With a solver for D, a normal solve inverts D† and then D once each.
  For this composition the wrapper requests one tenth of the target
  tolerance per factor, bounded below by the Bridge++ precision limit.
  It caches the factor solver and shares the operator and preconditioner.
  It sums the two solver counts and checks the residual of the full
  product. A failed check
  raises an error without retrying.
- Batch solves run sequentially in input order. Supply equal-length
  vectors on every rank and keep outputs separate from later inputs.
- D owns a copy of the links and three reusable standard buffers. After
  changing the gauge configuration, call `set_gauge!(D, U)`. Adjoint and
  normal views borrow D and see the update. Close D before the context.
- If Bridge++ returns and the residual check fails, `solve_DinvX!` raises
  an error. It updates Julia spinors only after success. Residuals are
  checked in double precision before rounding into lower-precision fields.

### Staggered fields and direct CG

This example solves two different systems with the same source. The
first solves D x = b with even-odd reconstruction. The second solves
D†D y = b in a single call to the Bridge++ CG solver.

```julia
import JACC
JACC.@init_backend
using Gaugefields, LatticeDiracOperators, LinearAlgebra

lib = joinpath(homedir(), "bridge-libs", "cpu", "libbridge_ldo.so")
U = gauge_configuration((8, 4, 4, 8); start=:hot, seed=31)
b = Initialize_pseudofermion_fields(U[1], "staggered")
gauss_distribution_fermion!(b; seed=23)
x, y = similar(b), similar(b)
ctx = BridgeContext(lib, U)
@show bridge_solvers(ctx; fermion=:Staggered, system=:DdagD)
D = BridgeDiracOperator(U, ctx; fermion=:Staggered, mass=0.7,
                        solver=:BiCGStab, preconditioner=:EvenOdd)
direct = solve_DinvX!(x, D, b)
close(D)
D = BridgeDiracOperator(U, ctx; fermion=:Staggered, mass=0.7, solver=:CG)
normal = solve_DinvX!(y, D' * D, b)
close(D)
close(ctx)
@show direct.residual normal.residual
```

For Wilson-Clover, use a Wilson spinor for `b` and construct
`D = BridgeDiracOperator(U, ctx; fermion=:Clover, kappa=0.08, csw=1.2, solver=:CG)`.
The same `solve_DinvX!(y, D' * D, b)` call applies. With `:CG`, solving
against D or D† alone raises an error. Multiplication still follows the
operator passed to `mul!`.

### Update parameters and apply rational functions

Rebuild the combined wrapper to expose the new C functions. With `U`, `lib`
and the staggered source `b` from the preceding example, run

```julia
import LatticeDiracOperators.Rhmc: RHMC
ctx = BridgeContext(lib, U)
D = BridgeDiracOperator(U, ctx; fermion=:Staggered, mass=0.7, solver=:CG)
set_solver_parameters!(D; maxiter=2000, tolerance=1e-12)
r = RHMC(1//8; n=15, lambda_low=0.0004, lambda_high=64)
y = similar(b)
for m in (0.7, 0.5, 0.3)
    set_parameters!(D; mass=m)
    result = apply_rational!(y, D, b, r)
    @show m result.residual
end
close(D)
close(ctx)
```

`apply_rational!` evaluates R(D†D)b on a full staggered field. Set
`inverse=true` for the opposite exponent. Each call uses one upstream
multishift CG solve. The result reports the maximum true relative residual
over all shifts and the raw Bridge++ count. In 2.1.3 this count starts at
zero for the first iteration. A zero right-hand side returns a zero field.

Both setters accept a `BridgeSolver` or a `BridgeDiracOperator`. Use
`set_parameters!(D; kappa=0.11)` for Wilson and
`set_parameters!(D; kappa=0.11, csw=1.24)` for Clover. Pass four signs
with `boundary=(1,1,1,-1)`. Update every rank with identical values.
A mass-only update without even-odd preconditioning reuses the staggered
operator and shift workspaces. Other changes rebuild dependent native
objects using the current gauge copy and preserve the method and
preconditioner. Reacquire borrowed C handles after a change.
When adapting a separate Julia action with `BridgePseudofermionMDAction`,
change physical parameters between trajectories on both operators. For example,
with a staggered action `fermion` and matching fields, change the mass
between trajectories with

```julia
set_parameters!(fermion.pf.action.diracoperator; mass=0.5)
set_parameters!(fermion.solver; mass=0.5)
refresh_pseudofermion!(fermion, U, noise; seed=UInt64(23), sweep=2)
```

A change to the physical parameters or the rational approximation
invalidates the previous sample. Changing only the stopping tolerance
does not require another refresh.

## Domain-wall and Möbius operators

Use a four-dimensional SU(3) gauge field and keep all fifth-coordinate
layers on each MPI rank. Rebuild the combined wrapper and restart Julia
before using the new C entry points. The wrapper uses unmodified Bridge++
2.1.3, including its CPU, QXS General and NVIDIA OpenACC operators.

```julia
import JACC
JACC.@init_backend
using Gaugefields, LatticeDiracOperators, LinearAlgebra

U = gauge_configuration((8,4,4,4); start=:hot, seed=31)
x = Initialize_pseudofermion_fields(U[1], "MobiusDomainwall"; L5=4)
gauss_distribution_fermion!(x; seed=42)
rhs, y = similar(x), similar(x)
ctx = BridgeContext(only(ARGS), U)
BridgeDiracOperator(U, ctx; fermion=:MobiusDomainwall, mass=0.5,
                    M=-1.0, L5=4, b=2.0, c=1.0, device_transfer=true) do D
    mul!(rhs, D, x)
    result = solve_DinvX!(y, D, rhs)
    @show result
    mul!(rhs, D.D5DW, x)
    set_parameters!(D; mass=0.4)
    set_solver_parameters!(D; tolerance=1e-11)
    action = FermiAction(D, Dict("Nf"=>2))
    spec = StoutSmearing(rho=0.08, iterations=2)
    pf = PseudofermionMDAction(action, similar(x), spec)
    refresh_pseudofermion!(pf, U, x; seed=23, sweep=1)
end
close(ctx)
```

Use the following Julia conventions for the three families. Pass a positive
height of `-M` to the C interface. Choose `L5 ≥ 2`.

| Julia family | Julia parameters | Bridge++ coefficients |
| --- | --- | --- |
| `:Domainwall` | Shamir, `M=-1` by default | 1, 0 |
| `:MobiusDomainwall` | `b=2, c=1` by default | `(b+c)/2`, `(b-c)/2` |
| `:GeneralizedDomainwall` | `bs`, `cs` each contain L5 real entries | `bs[s]`, `cs[s]` directly |

### Update generalized domain-wall coefficients

At fixed L5, update the outer operator so the physical and Pauli–Villars
factors receive the same kernel parameters. The regulator mass stays at
one. Omitted parameters keep their values. For example, with the same
`U` and open `ctx` as above:

```julia
BridgeDiracOperator(U, ctx; fermion=:GeneralizedDomainwall,
                    mass=0.5, M=-1.0, L5=4) do D
    bs = [1.3, 1.5, 1.6, 1.4]
    set_parameters!(D; bs, cs=bs .- 1)
    set_parameters!(D; mass=0.45, M=-0.9)
    set_solver_parameters!(D; tolerance=1e-12, maxiter=2000)
    # Apply D or solve with the updated parameters here.
end
```

Supply L5 finite entries in each vector, with positive `bs`. The relation
`cs=bs .- 1` is an example. The wrapper requires `as=ones(L5)` and
`-4 < M < 0`. Pass new coefficient values to `set_parameters!` after
editing a vector. Changing L5 requires new fields and a new operator.

Use identical values on all MPI ranks. Change physical parameters between
trajectories and refresh pseudofermions before the next trajectory. When
changing `boundary`, match the boundary signs of the external fields and
recreate any MD workspaces that use the old signs.

### Raw factors and physical propagators

`BridgeDiracOperator` returns a `BridgeWallOperator` representing
`A = D5(m) inv(D5(1))`, consistent with the Julia action. Its borrowed
factors `D.D5DW` and `D.D5DW_PV` represent the physical and Pauli–Villars
five-dimensional matrices. Closing the outer operator releases both.
The lower-level `BridgeSolver` operates on a single raw factor. Query
`bridge_solvers(ctx; fermion=:MobiusDomainwall)` for the local grid.
BiCGStab and CGNR support even-odd solves of D. Adjoint solves use the
full five-dimensional operator in D† mode. With `solver=:CG` the solver
inverts the raw normal matrix. The ratio combines factor operations in
the appropriate order. Its reported residual is the largest checked
factor residual and its iteration count sums the factor solves.

Use `solve_domainwall_physical_propagator!(y5, y4, x5, D, x4)` with
LatticeMatrices-backed wall and Wilson fields for a physical quark
propagator. The wrapper embeds the four-dimensional source, applies
the Wilson Dminus factor at the boundaries, solves the physical raw
operator, then exports its boundary projection to `y4`.

### Wall storage and molecular dynamics

`to_bridge(x)` creates a `DomainwallFermion_5D_Bridge`. Its halo-free
`ComplexF64` buffer has local shape `(3,4,nx,ny,nz,nt,L5)`. Logical
indices are `(color,x,y,z,t,spin,layer)`. Use `from_bridge(b, x)` to
create a copy matching x, or `substitute_fermion!(x,b)` to reuse x.
`to_bridge_native(x,ctx; device_transfer=true)` creates an owned handle.
Close that handle before closing the context. The standard CPU operator
uses 24 real components and L5 external indices. QXS and OpenACC 5din
use 24 × L5 real components per site in the Dirac basis. Matching CUDA
and OpenACC layouts use direct JACC conversion. Gauge uploads, physical
source preparation and the wall force still use host buffers.

For two flavors the heat bath sets ϕ = A†η. The potential is the squared
norm of `y = inv(D5(m)†) D5(1)† ϕ`. Compute `x = inv(D5(m)) y` for
the force. The C interface uses the unprojected Bridge++ domain-wall
force and subtracts both Pauli–Villars derivatives. The latter use
γ₅R₅ϕ because Bridge++ differentiates H = γ₅R₅D. Gaugefields applies
one link pullback and the final traceless anti-Hermitian projection.
The [full trajectory example](../../examples/bridgepp/domainwall_hmc.jl)
uses two stout steps, 50 outer Sexton–Weingarten steps, eight gauge
substeps and a Metropolis test.

## Overlap and the sign function

Overlap reuses four-dimensional Wilson spinors. The kernel is the
Hermitian Wilson operator with hopping parameter `1/(8+2M)`. Specify
bounds on the absolute eigenvalues of this normalized kernel. The example
uses a cold lattice. Check the interval for each ensemble, including all
unprojected modes. The outer solve and the inner Zolotarev multishift CG
have separate stopping settings.

```julia
import JACC
JACC.@init_backend
using Gaugefields, LatticeDiracOperators, LinearAlgebra

U = gauge_configuration((4,4,4,4); start=:cold)
ctx = BridgeContext(only(ARGS), U)
x = Initialize_pseudofermion_fields(U[1], "Overlap")
gauss_distribution_fermion!(x; seed=42)
y, z = similar(x), similar(x)
BridgeDiracOperator(U, ctx; fermion=:Overlap, mass=0.5, M=-1.,
                    number_of_poles=12, lower_bound=0.1, upper_bound=3.,
                    sign_tolerance=1e-12, sign_maxiter=2000,
                    tolerance=1e-9, device_transfer=true) do D
    apply_sign!(y, D, x)
    mul!(y, D, x)
    @show solve_DinvX!(z, D, y)
    set_rational_parameters!(D; number_of_poles=14)
    modes = bridge_lowmodes(D; nev=10, work=30, threshold=0.36, tolerance=1e-8)
    @show modes.values
    set_lowmodes!(D, modes)
    mul!(y, D, x)
    set_lowmodes!(D, nothing)
end
close(ctx)
```

`bridge_lowmodes` runs the Bridge++ implicitly restarted Lanczos solver.
It returns a token for the eigenvectors held in native memory and a
copy of the selected eigenvalues. `nev` sets the number of wanted Ritz
vectors. The threshold selects modes by magnitude, so the result count
can differ from `nev`. Choose enough vectors to converge at least one
mode above the threshold. Register the token with the original operator
before applying the corrected sign. Recomputing modes or replacing the
links, parameters or solver invalidates earlier tokens.

Bridge++ 2.1.3 can terminate the process when IR Lanczos or multishift
CG fails to converge. Its overlap constructor rejects zero mass, which
the wrapper checks before construction. Overlap supports inversion and
sign evaluation. No overlap HMC force is exposed. The wrapper uses
the upstream operators and Krylov iterations. It bypasses the missing
return values in the two argument-free sign and overlap flop counters.

## Reuse native fields

The lower-level interface accepts a pair of standard spinors or two
distinct native spinors in the same context. Run this block with `lib`,
`U` and `rhs` from the Wilson example in a fresh process.

```julia
ctx = BridgeContext(lib, U)
g = to_bridge_native(U, ctx)
solver = BridgeSolver(g; kappa=0.12, solver=:BiCGStab, tolerance=1e-12)
b = to_bridge(rhs)
x = similar(b)
clear_fermion!(x)
bn = to_bridge_native(b, ctx)
xn = to_bridge_native(x, ctx)
result = solve!(xn, solver, bn)
copy_bridge!(x, xn)
close(xn)
close(bn)
close(solver)
close(g)
close(ctx)

result.converged || error("Wilson solve did not converge")
solution = similar(rhs)
substitute_fermion!(solution, x)
```

`to_bridge_native` creates an independent C++ field. Refill a native
spinor with `copy_bridge!(bn, b)`. Read it into an existing standard
buffer with `copy_bridge!(b, bn)` or allocate one with `to_bridge(bn)`.
`bridge_handle` returns a borrowed opaque handle valid while its owner is
open. The do-block forms of `to_bridge_native`, `BridgeSolver` and
`BridgeDiracOperator` close their handles on exit.

The solver owns its own copy of the links. To replace the gauge configuration
while a solver is open, call `copy_bridge!(g, to_bridge(Unew))` followed by
`set_gauge!(solver, g)`. See the [reuse example](../../examples/bridgepp/solver_reuse.jl).

For multiple sources, `solve!(solutions, solver, sources)` returns one
result per source in input order. Check each result before using its
solution. Both `mul!` and `solve_DinvX!` accept native spinors for D, D†
and D†D, including direct CG on D†D. Supply distinct input and output
handles from the same context. A composed native normal solve reuses temporary
spinors owned by D. A failed solve can modify native output.

`similar(bn)` allocates another owned native field. Close it when done.
`clear_fermion!`, `substitute_fermion!` between native fields, `dot`, `norm`,
`axpy!`, `axpby!` and `add_fermion!` use Bridge++ vector operations.
`size` and `length` describe the local field. Linear and six-index scalar
access is rank-local. Packed builds unpack the local field for each scalar
access and repack on writes. Prefer bulk transfers for loops. Gaussian
noise generation for native fields and the default conversions use standard
staging buffers. See [direct GPU transfers](#direct-gpu-transfers) to
avoid staging spinors inside repeated operator applications.

At the lower level, `solve!(xn, solver, bn)` solves D†D for `:CG` and D
for all other methods. `mul!(xn, solver, bn)` always applies D.

## Solver selection and convergence

Query `bridge_solvers(ctx; fermion, system=:D)` collectively for
any supported family. Each returned named
tuple supplies the solver and preconditioner options. For example, pass
a Clover configuration as
`BridgeSolver(g; fermion=:Clover, kappa=0.08, csw=1.2, config...)`.

All families support `:BiCGStab` and `:CGNR` for D. Staggered
even-odd reconstruction requires nonzero mass. Query `system=:DdagD`
for unpreconditioned `:CG` on the full normal system on all three backends. Overlap uses full systems only.

| Backend | Additional solvers for Wilson and Wilson-Clover on D |
| --- | --- |
| Standard CPU | `:CGNE`, `:GMRES`, `:BiCGStab_L`, `:BiCGStab_DS_L`, `:BiCGStab_IDS_L` |
| QXS and NVIDIA OpenACC | `:BiCGStab_real`, mixed-precision `:FBiCGStab` |

The default `:BiCGStab` uses complex inner products. `krylov_dim` is the
GMRES restart length (default 16) or L for BiCGStab(L) (default 2).
`preconditioner=:EvenOdd` solves a Schur complement system and reconstructs
the full field. For mixed precision use `solver=:FBiCGStab` with
`preconditioner=:MixedPrecision`. The Float64 outer solve uses a Float32
inner solver. Set `inner_solver` to `:BiCGStab` or `:CGNR`. The inner
iteration limit defaults to 100 and the inner tolerance to `1e-4`.
Even-odd and mixed precision are separate choices. Keep the native links,
solver and spinors open across repeated solves to avoid unnecessary copies.
Bridge++ manages the inner precision. Julia supplies double-precision
buffers and only needs to transfer changed inputs and requested outputs.

`solve!` reports `converged`, `residual` and `nconv`. Check convergence
before using the output. The relative residual is ‖Ax − b‖ / ‖b‖ for the
requested system A, including after even-odd reconstruction. A zero source
returns a zero solution and zero residual. The default boundary signs
are `(1, 1, 1, -1)`. Match the phases of LatticeMatrices spinors.

### What happens at the iteration limit

Bridge++ performs all Krylov iterations. The standard CPU backend uses
`Solver` with `maximum_number_of_iteration = maxiter` (default 1000)
and `maximum_number_of_restart = 1` (one pass). For GMRES and BiCGStab(L)
the limit counts outer cycles. The method-specific `nconv` returned by
Bridge++ can exceed `maxiter`.

For even-odd reconstruction, CGNR or CGNE, the wrapper requests one tenth
of the target tolerance from the underlying solver, bounded below by the
Bridge++ precision threshold. It checks the reconstructed solution against
the original tolerance.

- **Standard CPU** — Bridge++ 2.1.3 prints `not converged` and exits on
  iteration exhaustion. Neither `solve!` nor `solve_DinvX!` returns.
- **Multishift CG on all backends** — Bridge++ 2.1.3 exits on exhaustion.
  This applies to `apply_rational!` and rooted RHMC.
- **Other QXS and OpenACC solves** — the wrapper requests return on exhaustion from
  Bridge++ `ASolver`. If the full residual exceeds the tolerance or is
  nonfinite, `solve!` reports `converged=false`. Discard the solution.
  For example, packed BiCGStab can break down on the identity operator.

The wrapper checks the full residual whenever the solver returns. It
does not run a fallback solver or retry a failed inversion.

## MPI and GPU execution

Build once before launching ranks. Configure MPI.jl, the compiler and the
launcher to use the same MPI implementation. All ranks use `MPI.COMM_WORLD`
and call collective operations from the main thread in matching order with
identical solver options. Close all handles before closing the context.
Use one initialization cycle per process. MPI.jl retains finalization
responsibility when it initializes MPI.

The HMC examples set the MPI.jl defaults below before loading MPI and JACC,
preserving existing settings. Julia uses SIGSEGV for thread synchronization.
If UCX initializes earlier, export these settings before starting the launcher.

```sh
export UCX_ERROR_SIGNALS=SIGILL,SIGBUS,SIGFPE
export UCX_MEMTYPE_CACHE=no
```

All ranks must select the same action and flavor count.

| Backend | Requirements |
| --- | --- |
| `:cpu` | MPI C++ compiler and OpenMP |
| `:qxs` | Local x divisible by 4 and y by 2. Mixed precision requires both divisible by 4. |
| `:gpu` | NVIDIA HPC SDK and OpenACC. Use one host thread per rank. GPUs are selected by node-local rank. |
| `Symbol("qxs-acle")` | Fujitsu SVE toolchain. This target awaits hardware validation. |

Even-odd solves require even global extents and even local x. QXS requires
local x divisible by 8 for even-odd solves. JACC selects the Julia backend
independently. The wrapper library selects the Bridge++ backend.

From the repository root, prepare the example environment with this
checkout and the registered Gaugefields package. The commands below assume
the wrapper uses the system MPI. Select the matching library directory.
Each example starts a separate Julia process.

```sh
export JULIA_PROJECT="$PWD/benchmark/bridgepp"
julia -e 'using Pkg; Pkg.develop(path=pwd()); Pkg.instantiate()'
julia -e 'using MPIPreferences; MPIPreferences.use_system_binary()'
export OMP_NUM_THREADS=1
lib="$HOME/bridge-libs/cpu/libbridge_ldo.so"
mpirun -n 2 julia examples/bridgepp/wilson_solver.jl "$lib"
mpirun -n 2 julia examples/bridgepp/wilson_operator.jl "$lib"
```

## Direct GPU transfers

Rebuild the [combined wrapper](README.md) with `BACKEND=gpu` and restart
Julia. Use a Julia environment with CUDA.jl, MPI.jl and the JACC CUDA
backend. Select the device by node-local MPI rank before allocating any
fields. The [device RHMC example](../../examples/bridgepp/device_rhmc.jl)
runs a full trajectory with 50 outer steps and 8 gauge subdivisions.

```sh
mpirun -n 2 julia examples/bridgepp/device_rhmc.jl /path/to/libbridge_ldo.so 12
```

To enable the two options separately in a Julia driver, use

```julia
using MPI
import JACC
JACC.@init_backend
using CUDA, Gaugefields, LatticeDiracOperators, LinearAlgebra
MPI.Initialized() || MPI.Init()
comm = MPI.COMM_WORLD
LatticeDiracOperators.LatticeMatrices.select_device_by_mpi_rank!(comm)
U = gauge_configuration((12,12,12,12); process_grid=(1,1,1,MPI.Comm_size(comm)),
                        halo=1, start=:hot, seed=31)
ctx = BridgeContext(only(ARGS), U)
x = Initialize_pseudofermion_fields(U[1], "staggered")
gauss_distribution_fermion!(x; seed=23)
p = Dict{String,Any}("Dirac_operator"=>"staggered", "mass"=>0.6,
                     "backend"=>:BridgePP, "context"=>ctx, "device_transfer"=>true)
D = Dirac_operator(U, x, p)
mul!(similar(x), D, x)
action = FermiAction(D, Dict{String,Any}("Nf"=>2, "force_backend"=>:JACC))
pf = PseudofermionMDAction(action, similar(x))
refresh_pseudofermion!(pf, U, x; seed=23, sweep=1)
work = Gaugefields.md_action_workspace(pf, U)
force = gauge_momenta(U)
Gaugefields.md_force!(force, pf, U, work)
close(D)
close(ctx)
```

### Spinor transfers

Set `device_transfer=true` on `BridgeDiracOperator` or use the dictionary
entry above. This applies to Wilson, Wilson-Clover and staggered spinors,
including D, D†, D†D, solves and staggered rational functions. D lazily
allocates native work buffers and releases them on `close(D)`. `D(V)`
inherits the option and has independent buffers.

For an explicit conversion use
`n = to_bridge_native(x, ctx; device_transfer=true)` and close n after use.
`copy_bridge!(n, x)` and `copy_bridge!(x, n)` between native fields and
LatticeMatrices spinors try the direct path by default. Pass
`device_transfer=false` to these copies to request host staging.

A CUDA.jl extension borrows the OpenACC buffer for one JACC conversion.
It handles the spin-first blocked layout, separate real and imaginary
components and the padded local volume. The conversion visits interior
sites and refreshes Julia halos on output. The two runtimes synchronize
before ownership of the data passes back to the other runtime.

The direct path requires matching devices, local geometry and rank
coordinates. If any rank needs a host conversion, all ranks use the
standard path with the existing MPI redistribution. This also supports
CPU, QXS and Julia backends without CUDA. The gauge upload still uses
the host, and upstream MPI boundary exchange may use host buffers.

### Staggered RHMC force

The action option `"force_backend"=>:JACC` selects a one-link staggered
force for one or two flavors. Use LatticeMatrices gauge links with halo
width at least one. All ranks must select the same options. The default
`:BridgePP` keeps the upstream host force. The transfer flag controls how
spinors move independently of this choice.

Bridge++ solves all shifts in one multishift CG call. For each pole it
copies the retained solution X into a reusable native field and evaluates
D X with the same Bridge++ operator. JACC converts both fields and
`LatticeMatrices.staggered_link_pullback!` accumulates the corresponding
weighted link derivative. The MD adapter projects the sum once. This path
skips the rational linear combination during force evaluation. Refresh
and potential evaluation still use the action approximation. Rebuild
the MD workspace if the boundary phases change.

## Link smearing

Rebuild the [combined library](README.md) and start a new Julia process.
Use four-dimensional LatticeMatrices gauge links with a nonzero halo.
For a stand-alone solve, form the links once with `V = smear(U, spec)`
and pass V to `BridgeDiracOperator` or `set_gauge!(D, V)`.

For HMC, pass the smearing as the third argument to
`PseudofermionMDAction`. The MD driver must receive the original U.
This example uses the context, links and noise field from the
[common interface](#common-julia-interface) before closing the context.

```julia
spec = StoutSmearing(rho=0.08, iterations=2)
D = BridgeDiracOperator(U, ctx; fermion=:Staggered, mass=0.6,
                         device_transfer=true)
action = FermiAction(D, Dict{String,Any}("Nf"=>2, "force_backend"=>:JACC))
pf = PseudofermionMDAction(action, similar(x), spec)
work = Gaugefields.md_action_workspace(pf, U)
refresh_pseudofermion!(pf, U, x; seed=23, sweep=1, workspace=work)
value = Gaugefields.md_potential(pf, U, work)
force = gauge_momenta(U)
Gaugefields.md_force!(force, pf, U, work)
close(D)
```

The optional `workspace` argument reuses the smearing cache for refresh.
For a driver with `MDActionSet(; gauge, fermion=pf)`, use
`driver.action_workspace.terms.fermion`. Keep the same smearing parameters
on every rank. Changing the specification requires a new provider and
workspace and a fresh pseudofermion. Each evaluation recomputes V from the
current U. The borrowed operator retains its last uploaded links. Call
`set_gauge!(D, U)` to use the thin links again outside the trajectory.

| Specification | Link map |
| --- | --- |
| `StoutSmearing(rho=0.08, iterations=2)` | Two stout steps |
| `HEXSmearing()` | HEX |
| `NHYPSmearing()` | Normalized HYP |
| `APESmearing(projection=:polar)` | APE with polar projection |
| `HYPSmearing(projection=:polar)` | HYP with polar projection |

nHYP preserves a U(3) phase. The GPU wrapper instantiates the full-row
Bridge++ Wilson and Clover kernels so this phase survives. Rebuild older
libraries before using nHYP, even for stand-alone solves.

The default APE and HYP projection (`:max_retr`) supports forward
smearing only. For the polar projection the derivative assumes the
determinant phase remains away from its branch cut.

The provider replaces all links in the fermion operator, including the
clover term. It leaves the gauge action and the integration variables
unchanged. For Wilson, Wilson-Clover and all supported staggered flavor
counts the default force path takes B from Bridge++ `force_udiv` on V.
The Julia link cotangent is B†. `calc_UdSfdU!(out, action, V, phi)`
returns V B for the lower-level Julia action interface.

For one or two staggered flavors, `"force_backend"=>:JACC` computes the
cotangent on the Julia backend using the native multishift solutions.
Both paths sum the weighted derivatives before one call to
`link_smear_pullback!`. With the resulting thin-link cotangent G, the
integrator receives −TA(U G†), where TA is the traceless anti-Hermitian
projection. Gaugefields and LatticeMatrices run the forward and reverse
steps on the configured JACC backend with MPI halo exchange. Uploading
the smeared gauge field to Bridge++ still passes through host memory.

Run the [full example](../../examples/bridgepp/smeared_rhmc.jl) from the
repository root. It uses the same preliminary thin-link solve as the common
example, followed by a two-step stout RHMC proposal and a Metropolis test.

```sh
julia examples/bridgepp/smeared_rhmc.jl "$lib" 12
mpirun -n 2 julia examples/bridgepp/smeared_rhmc.jl "$lib" 12
```

## HMC

### Wilson and Wilson-Clover

The [HMC example](../../examples/bridgepp/wilson_hmc.jl) starts from a hot
SU(3) lattice with the plaquette action at β = 5.5, κ = 0.08 and
antiperiodic temporal fermion boundaries. It uses a trajectory of length
1 with 50 outer fermion steps and 8 inner gauge subdivisions per step.
The integrator is Sexton–Weingarten in PQP order.

```sh
mpirun -n 2 julia examples/bridgepp/wilson_hmc.jl "$lib" 12 3
mpirun -n 2 julia examples/bridgepp/clover_hmc.jl "$lib" 12 3
```

The last arguments select a 12⁴ lattice and three trajectories.
The [Clover example](../../examples/bridgepp/clover_hmc.jl) sets cSW = 1.2
and uses direct CG on D†D. The Wilson example uses BiCGStab on D.
`BridgePseudofermionMDAction(pf, links, solver)` borrows a native gauge and
solver. Keep both open. For this example use an unsmeared two-flavor Wilson or
Wilson-Clover action, unit normalization, r = 1 and matching hopping
parameters, Clover coefficient and boundary signs.

### One-link staggered fermions

Run the [staggered example](../../examples/bridgepp/staggered_hmc.jl) with
the lattice extent, trajectory count and flavor count after the library path.
It uses mass 0.7, β = 5.5, antiperiodic temporal fermion boundaries and
the same Sexton–Weingarten settings as the Wilson example.

```sh
mpirun -n 2 julia examples/bridgepp/staggered_hmc.jl "$lib" 12 3 1
mpirun -n 2 julia examples/bridgepp/staggered_hmc.jl "$lib" 12 3 2
mpirun -n 2 julia examples/bridgepp/staggered_hmc.jl "$lib" 12 3 4
mpirun -n 2 julia examples/bridgepp/staggered_hmc.jl "$lib" 12 3 8
```

All four global extents must be even. For four flavors, Bridge++ forms
ϕ = (1 + ε) D†η / 2, where ε is +1 on even sites and −1 on odd sites.
For eight flavors it uses ϕ = D†η on all sites. The choice of sites sets
the flavor count independently of solver preconditioning. Both examples
use direct CG on the full D†D system. HISQ remains outside
the Bridge++ interface.

For one or two flavors RHMC uses a separate multishift CG on the full
lattice, independent of the selected solver for D.
With A = D†D, the default coefficient tables from LDO give

| Stage | Expression | Exponent p of R(A) ≈ Aᵖ | Poles |
| --- | --- | --- | --- |
| Refresh | ϕ = R(A)η | Nf/16 | 15 |
| Acceptance | ‖R(A)ϕ‖² | −Nf/16 | 15 |
| MD force | derivative of ϕ†R(A)ϕ | −Nf/8 | 10 |

The wrapper passes shifts to `Shiftsolver_CG` or `AShiftsolver_CG` directly.
It combines the native solutions using Bridge++ vector operations. For the
default force, it converts each solution to standard storage and sums the weighted
`Force_F_Staggered` outputs on the host. No Bridge++ coefficient files are
required. QXS uses the upstream shift solver template header.

The default interval [0.0004, 64] must cover the spectrum of A. A small
solver residual alone cannot bound the rational approximation error.
For light masses check the spectral bounds. Before refreshing a rooted
action, optionally call
`set_rational_parameters!(fermion; action_order=16, md_order=12, lambda_low=1e-5, lambda_high=64, precision=60)`.
The orders count poles. Custom intervals use AlgRemez. Omitted settings
are retained. Refresh before the next potential or force evaluation.

With a LatticeMatrices gauge configuration `U` and an open `ctx`, prepare
the action as follows. Use the same mass and boundary signs in both operators.

```julia
noise = Initialize_pseudofermion_fields(U[1], "staggered")
mass = 0.7
D = Dirac_operator(U, noise, Dict("Dirac_operator" => "staggered", "mass" => mass))
pf = PseudofermionMDAction(FermiAction(D, Dict("Nf" => 2)), similar(noise))
links = to_bridge_native(U, ctx)
solver = BridgeSolver(links; fermion=:Staggered, mass, solver=:CG, tolerance=1e-12)
```

### Trajectory and force

The following excerpt shows how to connect the action to the integrator.
Here `pf` is the Julia `PseudofermionMDAction`, `gauge` is the gauge action,
and `noise` and `p` hold a matching spinor and the refreshed momenta.
The full example also handles Metropolis acceptance and restores the
saved links on rejection.

```julia
fermion = BridgePseudofermionMDAction(pf, links, solver)
actions = MDActionSet(; gauge, fermion)
integrator = SextonWeingarten(; slow=:fermion, fast=:gauge, n_fast=8, ordering=PQP())
driver = md_driver(U, actions; steps=50, trajectory_length=1.0, integrator)
refresh_pseudofermion!(fermion, U, noise; seed=UInt64(23), sweep=1)
h = md_trajectory!(U, p, driver)
@show h.delta_hamiltonian fermion.solves fermion.max_residual
```

Julia draws the noise η, computes the gauge action, integrates the trajectory
and performs the Metropolis step. Close `solver`, `links` and `ctx` in that
order after the last trajectory. Bridge++ forms ϕ from the noise as described
above, using D†η for Wilson and Wilson-Clover. Each potential or
force evaluation uploads the current links. For unrooted HMC with direct CG, Bridge++ solves
D†D x = ϕ and Julia evaluates Re(ϕ†x). With a solver for D, the potential is
‖y‖² for D†y = ϕ, and the force also requires D x = y.

By default Bridge++ evaluates the force from x with `Force_F_Wilson_Nf2`,
`Force_F_Clover_Nf2` or `Force_F_Staggered`. This step runs on the host even when QXS or OpenACC
performs the inversions. For staggered RHMC, [the JACC force](#staggered-rhmc-force) is also available.
The Julia interface scales the default projected force by
one half to match the Gaugefields momentum convention. A failed residual
check stops the trajectory.
The [iteration limit warning](#what-happens-at-the-iteration-limit) also applies
to every inversion during a trajectory.
`solves` and `max_residual` track successful inversions since refresh or reset.

The [integration tests](../../test/bridgepp/) compare solutions, Hamiltonian
changes, updated links and reversibility against Julia. The
[benchmarks](../../benchmark/bridgepp/) include a standalone C++ program
that runs a complete trajectory in Bridge++.
