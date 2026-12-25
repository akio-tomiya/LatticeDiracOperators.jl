# One Wilson hopping block and the full operator

On 24⁴ with matched even-odd links and spinors, LDO needed **19.92 ms**
for the even output, **40.01 ms** for both hopping blocks, and **37.43 ms**
for the conventional full D on one CPU core. The single block used 53% of
the time of the full D. Computing both blocks separately and including
the diagonal cost 48.40 ms.

Bridge++ 2.1.3 also exposes the two blocks individually. The standard CPU
build used Imp::Fopr_Wilson for full D and Imp::Fopr_Wilson_eo for
`mult(..., "Deo")` and `mult(..., "Doe")`. The OpenACC build used
AFopr_Wilson and AFopr_Wilson_eo. The ordinary full D and D†D paths use
the full lattice. No preconditioner or iterative solve runs in this test.

## Results

Medians in milliseconds, 2026-12-17. **Both** is a timed pair of calls.
**Split D** includes both blocks and the two diagonal updates, all in
checkerboard storage. **Full D** uses the ordinary full-lattice kernel.
The GPU was heavily shared and the latencies fluctuated by orders of
magnitude. Use the GPU rows only as a record of that run.

| Device | Size | LDO links | Implementation | Even ← odd | Odd ← even | Both | Split D | Full D |
|---|---|---|---|---:|---:|---:|---:|---:|
| CPU | 12⁴ | native | LDO | 1.498 | 1.491 | 2.768 | 3.402 | 2.480 |
| CPU | 12⁴ | native | Bridge++ | 3.014 | 2.980 | 5.605 | 5.908 | 3.829 |
| CPU | 24⁴ | native | LDO | 27.278 | 27.725 | 54.851 | 64.200 | 37.894 |
| CPU | 24⁴ | native | Bridge++ | 63.244 | 63.400 | 125.703 | 133.952 | 58.409 |
| CPU | 24⁴ | matched | LDO | 19.921 | 19.955 | 40.008 | 48.398 | 37.427 |
| CPU | 24⁴ | matched | Bridge++ | 59.081 | 58.911 | 118.199 | 125.062 | 57.221 |
| GPU | 12⁴ | native | LDO | 6.622 | 7.832 | 7.749 | 14.136 | 6.874 |
| GPU | 12⁴ | native | Bridge++ | 2.898 | 5.670 | 9.219 | 23.292 | 5.459 |
| GPU | 24⁴ | native | LDO | 0.762 | 0.668 | 0.961 | 5.750 | 0.836 |
| GPU | 24⁴ | native | Bridge++ | 3.511 | 0.884 | 2.036 | 6.051 | 1.007 |
| GPU | 24⁴ | matched | LDO | 0.774 | 0.671 | 0.923 | 3.303 | 1.167 |
| GPU | 24⁴ | matched | Bridge++ | 1.166 | 1.086 | 3.509 | 3.521 | 1.083 |

[All 15 samples per case](https://github.com/akio-tomiya/LatticeDiracOperators.jl/blob/master/benchmark/bridgepp/parity/samples.csv) · [D†D and CG](wilson_layouts.md)

## Method

- Same geometry, seeds, κ, precision and hardware as the [solver benchmark](wilson_layouts.md).
  Native-link runs used Gaugefields 1.1.18 and CPU 4. Matched runs used
  Gaugefields 1.2.0 and CPU 13. GPU runs used host CPUs 12 and 14.
  Spinors used EvenOddLayout on CPU and EvenOddLayout with SplitComplexLayout
  of width 32 on CUDA. Matched links use the spinor layout. Each Bridge++
  measurement uses its own native storage independently of this choice.
- For D = I − κH, LDO writes positive κH with `wilson_hop!`. Bridge++
  writes the corresponding negative off-diagonal block. Subtracting
  the LDO results from x or adding the Bridge++ results to x reconstructs
  D x. Both reconstructed results and the standard Bridge++ result must
  agree with the full LatticeMatrices operator to relative error below
  1e-12. The largest measured Bridge++ reconstruction error was below 7e-17.
- Inputs are ready, with all conversion and halo preparation outside timing.
  LDO full D calls the underlying LatticeMatrices stencil to avoid an unused
  output halo refresh. The [benchmark wrapper](https://github.com/akio-tomiya/LatticeDiracOperators.jl/blob/master/benchmark/bridgepp/parity/hops.cpp) keeps the Bridge++
  halves in independent buffers and merges them only for validation.
  The [Julia driver](https://github.com/akio-tomiya/LatticeDiracOperators.jl/blob/master/benchmark/bridgepp/parity/hops.jl) rotates operation order and alternates the implementations.
  Three warm-ups precede 15 timed calls, synchronized on both sides.

## Reproduction

Use the same [Julia environment and Bridge++ build](wilson_layouts.md)
as the full-lattice benchmark. Keep `GF_WRAPPER`, `BUILD_ROOT` and
`BACKEND` set to the values used for that build. From the repository
root, build the separate hopping library and run the driver with one
host thread and the same MPI implementation.

```sh
cd benchmark/bridgepp/parity
make
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
lib="$BUILD_ROOT/$BACKEND/libhops.so"
mpirun --bind-to none -np 1 julia -t1,0 --project=.. hops.jl "$lib" 12
mpirun --bind-to none -np 1 julia -t1,0 --project=.. hops.jl "$lib" 24
# Requires Gaugefields 1.2.0 or later
mpirun --bind-to none -np 1 julia -t1,0 --project=.. hops.jl "$lib" 24 --matched
```
