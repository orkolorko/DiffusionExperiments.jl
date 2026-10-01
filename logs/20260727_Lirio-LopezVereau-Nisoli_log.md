# 2026-07-27 — Lirio / LopezVereau / Nisoli

## Profiling `assemble(FourierAnalytic, D)` (One-Model.ipynb)

Machine: local workstation (32 cores), Julia via juliaup, project
`Notebooks/Diffusion_Coefficient`. Dynamic `T(x) = 2x + 0.5x(1-x)`,
`ϵ = 1e-14`, `max_iter = 100`.

### Breakdown of `assemble_common` (ext/FFTWExt/Fourier.jl)

| k | npts | n=2k+1 | Dual | eval_on_dual | interval_fft | store |
|---|------|--------|------|--------------|--------------|-------|
| 64  | 1024 | 129 | 0.51 s* | 1.11 s | 0.019 s | 0.0003 s |
| 128 | 1024 | 257 | 0.006 s | 2.15 s | 0.036 s | 0.0009 s |
| 128 | 2048 | 257 | 0.014 s | 4.70 s | 0.074 s | 0.001 s |
| 256 | 2048 | 513 | 0.013 s | 9.08 s | 0.139 s | 0.005 s |
| 256 | 4096 | 513 | 0.025 s | 18.13 s | 0.334 s | 0.006 s |

(*includes compilation.)

**The FFT is not the bottleneck** — `interval_fft` is 1.8 % of runtime and
FFTW is genuinely being used. 98 % of the time is `eval_on_dual`, which scales
exactly as `n_basis × n_dual` at **~4.3 µs per (basis function, dual point)**
pair.

Microbenchmark of the inner operation:

- `exp(2π i m x)` on `Complex{Interval{Float64}}`: **3.15 µs**
- complex interval multiply: 0.051 µs (62× cheaper)
- complex interval divide: 0.036 µs

So the cost is one rigorous complex transcendental per (basis function, dual
point), i.e. `n × n_dual` of them.

**Extrapolation to the notebook's size** (`k = 1024`, `npts = 16384`,
n_dual = 32768): 2049 × 32768 × 4.3 µs ≈ **2.4 days**. That is why the cell
never returns.

### Fix prototype — `assemble_fast_prototype.jl`

Two observations:

1. `ϕ_m(x) = exp(2πi m x) = z^m` with `z = exp(2πi x)`. Compute one
   transcendental per dual point, then get all powers by binary exponentiation
   from a table `z^(2^p)` (table built by direct `exp`, not repeated squaring,
   to keep each factor at ~1 ulp).
2. The weight `1/|T'(x)|` is real, so the dual vector for frequency `-m` is the
   elementwise conjugate of the one for `+m`. Only `m = 0..k` is computed.

Results (rigour checked entrywise against the current assembler: the two
enclosures overlap at every entry, `overlap = true` in all cases):

| k | npts | current | prototype | speedup | maxrad ref | maxrad new |
|---|------|---------|-----------|---------|-----------|-----------|
| 16  | 128  | 1.62 s  | 0.15 s  | 10.8× | 5.2e-14 | 7.0e-14 |
| 64  | 1024 | 1.15 s  | 0.14 s  | 8.4×  | 8.9e-14 | 1.5e-13 |
| 128 | 2048 | 4.89 s  | 0.53 s  | 9.2×  | 1.4e-13 | 2.5e-13 |
| 256 | 4096 | 19.0 s  | 1.85 s  | 10.3× | 2.4e-13 | 4.5e-13 |

**Full notebook size (k = 1024, npts = 16384): 31.7 s**, max entry radius
1.4e-11 — versus ~2.4 days for the current code. Speedup ≈ 6.6e3×.

Caveat: the binary-exponentiation route widens entry radii by ~2× at small `k`,
growing to 1.4e-11 at `k = 1024` (the reference at that size was not run, so
that column is unmeasured there). At full size `interval_fft` becomes ~20 % of
the remaining runtime; the powering loop is the rest. IN deemed the radius
inflation acceptable (essentially machine epsilon).

### Patched into RigorousInvariantMeasures.jl (branch `add-coarse-fine-resolvent`)

Files touched (uncommitted):

- `src/Basis/Fourier/FourierCommon.jl` — new `dual_nodes(B, computed_dual)`
  interface returning `(x, labels, weights)` with **real** weights.
- `src/Basis/Fourier/FourierAnalytic.jl`, `FourierAdjoint.jl` — `dual_nodes`
  methods (weights `1/|T'(x)|` and `1` respectively).
- `ext/FFTWExt/Fourier.jl` — `assemble_common` rewritten as the frequency
  sweep; works for both `FourierAnalytic` and `FourierAdjoint`.
- `test/TestBasis/TestFourierAnalytic.jl` — regression test pinning the fast
  path to the naive per-basis-function loop on the nonlinear map.

Tests: existing Fourier suites (Analytic / Adjoint / Common, incl. the exact
`x ↦ 2x` matrix check) pass, plus the new one.

Measured through the patched package: **k=1024, npts=16384 → 31.9 s**
(vs ~2.4 days), max entry radius 1.4e-11. At smaller sizes 9–11× vs the naive
loop.

Gotcha worth remembering: `T` arrives as a runtime keyword value, so the sweep
must sit behind a function barrier (`_assemble_fourier(::Type{T}, …)`) or the
inner loops are dynamically dispatched — that alone was a 2× penalty (6.7× vs
10.4× speedup at k=256).

### BigFloat

The assembler is now generic: `_basis_numtype(B)` picks the working precision
off the basis grid, and `FourierAnalytic(16, 128, W{3,1}; T = BigFloat)` flows
`Interval{BigFloat}` through the dual, the powering table and the sweep. The
**only** blocker is `interval_fft` (`ext/FFTWExt/IntervalFFT.jl:29`), which is
declared on `Vector{Complex{Interval{Float64}}}` and calls FFTW — FFTW has no
BigFloat support. Its Higham error bound is precision-generic (`u = eps(T)`),
so enabling BigFloat = generalize that signature + supply a generic transform.
`GenericFFT.jl` is already in the local depot and would be the natural weakdep.
Not done.

### Chebyshev — same bottleneck, worse scaling

`assemble(::Chebyshev, ::Dynamic)` (`ext/FFTWExt/Chebyshev.jl`) has the same
loop shape but evaluates each basis function by Clenshaw over the full
coefficient vector, i.e. `O(n)` per node → `O(n²·nd)` overall:

| n | assemble | of which basis-fn evaluation |
|---|----------|------------------------------|
| 128 | 0.80 s  | 0.69 s |
| 256 | 6.08 s  | 5.91 s |
| 512 | 47.7 s  | 43.4 s |

Cubic (8× per doubling), 91 % in the evaluation sweep. The Fourier patch does
**not** cover it — Chebyshev's `Dual` returns a bare tuple, not a `Dual`
subtype, so it never reaches `assemble_common`/`dual_nodes`. Fixable by the
same idea via `T_m(x) = Re(z^m)`, `z = e^{i·acos(x)}` (or the three-term
recurrence). Not done.
