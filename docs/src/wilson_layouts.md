# Wilson spinor layouts and Bridge++ 2.1.3

Measured on 2026-12-17 with LDO 1.2.0, LatticeMatrices 1.3.0,
Gaugefields 1.1.18, Julia 1.12.7, JACC 1.5.1 and Open MPI 5.0.8.
[Summary CSV](https://github.com/akio-tomiya/LatticeDiracOperators.jl/blob/master/benchmark/bridgepp/wilson_layouts.csv) · [All samples](https://github.com/akio-tomiya/LatticeDiracOperators.jl/blob/master/benchmark/bridgepp/wilson_layouts_samples.csv) ·
[Benchmark](https://github.com/akio-tomiya/LatticeDiracOperators.jl/blob/master/benchmark/bridgepp/wilson_layouts.jl) · [Single-parity hopping](wilson_parity.md)

## CPU

On 24⁴, plain even-odd spinor storage gave the shortest CG median of
the four configurations tested. It reduced the LDO time by 10.2% relative
to native storage and by 30.6% relative to the paired Bridge++ run.
Split-complex layouts took longer than Bridge++ on this CPU.

Times are medians in milliseconds. Each ratio is Bridge++ time divided by
LDO time. A ratio above one favors LDO. The Bridge++ column is measured
again for each pair with the same native Bridge++ storage.

| Lattice | LDO layout | LDO D†D | Bridge++ D†D | Ratio | LDO CG | Bridge++ CG | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| 12⁴ | `native` | 7.125 | 8.078 | 1.13× | 290.85 | 322.58 | 1.11× |
| 12⁴ | `eo` | 5.944 | 7.997 | 1.35× | 235.57 | 312.49 | 1.33× |
| 12⁴ | `split32` | 9.376 | 7.902 | 0.84× | 353.87 | 313.93 | 0.89× |
| 12⁴ | `eosplit32` | 10.171 | 8.052 | 0.79× | 378.97 | 322.20 | 0.85× |
| 12⁴ | `blocked32` | 7.603 | 8.010 | 1.05× | 287.93 | 318.05 | 1.10× |
| 12⁴ | `sitefirst` | 6.415 | 8.067 | 1.26× | 260.51 | 321.31 | 1.23× |
| 12⁴ | `standard` | 6.620 | 7.990 | 1.21× | 289.35 | 326.55 | 1.13× |
| 24⁴ | `native` | 105.841 | 135.025 | 1.28× | 4548.54 | 6071.50 | 1.33× |
| 24⁴ | `eo` | 100.801 | 136.358 | 1.35× | 4084.14 | 5886.74 | 1.44× |
| 24⁴ | `split32` | 160.464 | 131.150 | 0.82× | 6600.56 | 5919.19 | 0.90× |
| 24⁴ | `eosplit32` | 185.082 | 132.142 | 0.71× | 7244.75 | 5887.42 | 0.81× |

## Shared GPU

Other workloads kept the GPU near 100% utilization. Treat these as observed
latencies under contention. For example, the same 12⁴ Bridge++ D†D had
medians from 0.133 to 6.30 ms. These samples cannot establish the fastest
layout or an isolated GPU speedup.

| Lattice | LDO layout | LDO D†D | Bridge++ D†D | Ratio | LDO CG | Bridge++ CG | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| 12⁴ | `native` | 4.198 | 5.290 | 1.26× | 141.40 | 760.35 | 5.38× |
| 12⁴ | `eosplit32` | 0.222 | 0.133 | 0.60× | 114.03 | 260.72 | 2.29× |
| 12⁴ | `split32` | 1.066 | 1.932 | 1.81× | 130.93 | 648.27 | 4.95× |
| 12⁴ | `eo` | 0.228 | 0.134 | 0.59× | 138.00 | 370.66 | 2.69× |
| 12⁴ | `blocked32` | 3.147 | 6.301 | 2.00× | 133.56 | 463.02 | 3.47× |
| 24⁴ | `native` | 6.363 | 2.643 | 0.42× | 246.61 | 830.86 | 3.37× |
| 24⁴ | `eo` | 6.318 | 2.629 | 0.42× | 249.60 | 892.11 | 3.57× |
| 24⁴ | `eosplit32` | 6.084 | 3.737 | 0.61× | 240.46 | 885.72 | 3.68× |
| 24⁴ | `split32` | 5.894 | 9.915 | 1.68× | 244.96 | 728.47 | 2.97× |

## Additional 24⁴ runs with matching link layouts

Gaugefields 1.2.0 (b37d992) supplied matching spinor and link layouts.
These were separate runs with the same parameters and fresh Bridge++
measurements. The GPU remained shared. Reproduce by passing
`24 --matched eo` on CPU or `24 --matched eosplit32` on GPU.

| Device | LDO layout | LDO D†D | Bridge++ D†D | Ratio | LDO CG | Bridge++ CG | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| CPU | `eo` | 97.303 | 132.906 | 1.37× | 4197.03 | 5841.26 | 1.39× |
| GPU | `eosplit32` | 15.993 | 7.516 | 0.47× | 513.00 | 877.22 | 1.71× |

## What the timings include

- One MPI rank, one host thread, double precision, SU(3), κ = 0.08,
  halo width one, antiperiodic time, hot links (seed 31), Gaussian source
  (seed 23). The main tables keep links native and vary spinor storage.
- `native` omits the layout, `standard` specifies StandardLayout, `eo`
  uses EvenOddLayout, `sitefirst` uses SiteFirstLayout, and `blocked32`
  and `split32` use a block width of 32. `eosplit32` wraps split32 in
  EvenOddLayout. All rows compute **both parities**, without preconditioning.
- LDO calls `mul!` and `solve_DinvX!`. Bridge++ uses the same Julia entry
  points with BridgeNativeFermion fields through the combined C wrapper.
  The CPU build uses Imp::Fopr_Wilson and the OpenACC build uses AFopr_Wilson.
  Conversion, initialization, compilation and the external accuracy checks
  are outside the timer. Two warm-ups precede 11 products or five solves.
  Order alternates between implementations and GPU samples synchronize
  before and after each call.
- CG starts from zero and targets a relative residual of 1e-12. LDO stops
  on its recurrence residual. The [Bridge++ wrapper](https://github.com/akio-tomiya/LatticeDiracOperators.jl/blob/master/optional/bridgepp-c/src/bridge_fermion.cpp)
  includes an additional full residual check inside the solve. These are
  API timings. After timing, both solutions are tested with the same LDO
  D†D. The maximum relative residual was below 5.87e-13 and the largest
  relative difference between solutions was below 1.18e-14.
- Intel Xeon Gold 6526Y, CPU 4 for 12⁴ and CPU 13 for 24⁴. The standard
  Bridge++ library used GCC with `-O3 -march=native -fopenmp`. The GPU
  runs used NVIDIA RTX PRO 6000 Blackwell Max-Q device 3 with host CPUs
  12 and 14, JACC CUDA and Bridge++ OpenACC compiled for cc120.

## Reproduction

Build the [combined wrapper](https://github.com/akio-tomiya/LatticeDiracOperators.jl/tree/master/optional/bridgepp-c)
with Bridge++ 2.1.3. Use the same MPI implementation for the wrapper and
Julia. For a system MPI installation, set up the benchmark environment
from the repository root and point `lib` to the library for the chosen backend.

```sh
cd benchmark/bridgepp
julia --project=. -e 'using Pkg; Pkg.develop(path="../.."); Pkg.instantiate()'
julia --project=. -e 'using MPIPreferences; MPIPreferences.use_system_binary()'
lib="$BUILD_ROOT/$BACKEND/libbridge_ldo.so"
```

Run the CPU commands from `benchmark/bridgepp`.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_DYNAMIC=false
export OMP_PROC_BIND=close OMP_WAIT_POLICY=passive OMP_STACKSIZE=32M
export LD_PRELOAD=/lib/x86_64-linux-gnu/libgomp.so.1
mpirun --bind-to none -np 1 taskset -c 4 julia -t1,0 --project=. wilson_layouts.jl "$lib" 12
mpirun --bind-to none -np 1 taskset -c 13 julia -t1,0 --project=. wilson_layouts.jl "$lib" 24 native eo split32 eosplit32
```

For the GPU runs, configure JACC for CUDA and set `lib` to the OpenACC
library. Adjust the device and CPU affinity to match your system.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=3
mpirun --bind-to none -np 1 taskset -c 12,14 julia -t1,0 --project=. wilson_layouts.jl "$lib" 12 native eosplit32 split32 eo blocked32
mpirun --bind-to none -np 1 taskset -c 12,14 julia -t1,0 --project=. wilson_layouts.jl "$lib" 24 native eo eosplit32 split32
```
