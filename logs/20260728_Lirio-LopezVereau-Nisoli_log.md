# 2026-07-28 — Lirio / LopezVereau / Nisoli

## Assembler patches landed in RigorousInvariantMeasures.jl

Commit `681539d` on branch `add-coarse-fine-resolvent`. Full suite: **825/825
pass** (was 816 before the new tests). Continues [20260727 log](20260727_Lirio-LopezVereau-Nisoli_log.md).

### Chebyshev assembler

Same treatment as Fourier, via ``T_m(\cos θ) = \cos(mθ)``: one `acos` per node,
then `z = e^{iθ}` and all degrees by binary exponentiation, `T_m(t) = Re(z^m)`.

| n | naive (Clenshaw per basis fn) | swept | speedup |
|---|-------------------------------|-------|---------|
| 64  | 2.10 s  | 0.55 s  | 3.8×  |
| 128 | 0.93 s  | 0.038 s | 24.6× |
| 256 | 7.12 s  | 0.151 s | 47.2× |
| 512 | 54.6 s  | 0.591 s | 92.4× |

Enclosures are **tighter** than the Clenshaw path, not just faster: max radius
1.92e-16 vs 4.18e-16 at n=512; midpoints agree to 5.3e-18.

**Failed first attempt, worth recording.** Running the three-term recurrence
``T_{m+1} = 2t T_m - T_{m-1}`` directly in interval arithmetic blows up: radii
obey ``r_{m+1} = 2|t| r_m + r_{m-1}``, growth rate ``|t|+\sqrt{t^2+1} > 1`` even
for ``|t| \le 1``. Measured max radius **1.1e29 at n=128, 4.4e77 at n=256**.
This is precisely Example 1 of Ledoux–Moroz (Fibonacci-width growth) — the
motivation for the ball-Clenshaw algorithm already in RIM as
`eval_Clenshaw_BackwardFirst` (their Algorithm 2, backward error analysis,
Lemma 3). Note the paper's analysis targets input intervals of radius `r > 0`;
here the nodes are thin (`evalChebyshev` evaluates at `mid(2x-1)`), so `r = 0`
and the exponential growth came purely from rounding.

Reference: V. Ledoux, G. Moroz, *Evaluation of Chebyshev Polynomials on
Intervals and Application to Root Finding*, MACIS 2019, LNCS 11989.
doi:10.1007/978-3-030-43120-4_4, arXiv:1912.05843. (IN downloaded the PDF to
`Notebooks/Diffusion_Coefficient/1912.05843v1.pdf`.)

### interval_fft now delegates to BallArithmetic

`interval_fft` became a package-owned generic function; the local Higham
derivation was replaced by BallArithmetic's `fft(::BallVector)` with the
Brisebarre–Muller–Picot (ARITH 2023) bound. Cost: BMP is ~6× wider than the
previous local bound on the normalized transform (2.2e-14 vs 3.6e-15 for
`ones(1024)`), bought against a published, test-validated analysis and
precision-genericity.

**Blocker for others:** registered BallArithmetic 0.2.0 still ships the *old*
FFTExt (`eps(eltype(v.c))` on a complex type → `MethodError`). Only the local
dev checkout has the BMP version, and both claim `version = "0.2.0"`. Needs a
BallArithmetic release + a RIM compat bump; RIM's env is currently `Pkg.dev`ed
at the local path.

### GenericFFTExt (BigFloat)

New extension, triggered by `using GenericFFT`. Works end to end:
`FourierAnalytic(k, n, W{3,1}; T=BigFloat)` assembles.

The transform runs at **twice** the working precision on purpose: GenericFFT's
`generic_fft_pow2!` builds twiddles with the Numerical-Recipes trigonometric
recurrence, whose drift is not covered by BMP's correctly-rounded-twiddle
assumption. At 256 bits the drift bound is ~1e-150 against a reported radius
~1e-72, so the bound holds with room to spare. Non-power-of-two lengths use
GenericFFT's Bluestein path and are *not* certified (BallArithmetic warns).

`interval_fft` on `ones(8)` at 256 bits: radius **1.79e-153**.

### BigFloat preimages — fixed (commit `18abe18`)

First measurement showed the assembled radius plateauing at 5.23e-15 regardless
of the Newton tolerance, and I wrongly wrote it up as "preimages are not
arbitrary precision". IN pointed out `preimages_and_derivatives` *can* run in
BigFloat. It can — there was a single Float64 leak:

`src/Preimages.jl:127` seeded the result array with
`fill(interval(-Inf, Inf)::typeof(br.X[1]), n)`. `interval(-Inf, Inf)` is an
`Interval{Float64}`, so the typeassert rejected any non-Float64 branch outright
(`TypeError`), and with a Float64 dynamic the whole pipeline stayed double
regardless of the grid type. Replaced by a type-matched `unbounded_like`.

Two things had masked it: `mod1_dynamic` hardcodes
`X = (interval(0,0), interval(1,1))` and `y_endpoints::Matrix{Interval{Float64}}`,
so it can only ever emit a Float64 dynamic — the BigFloat path has to be reached
by building the `PwMap` directly. (`mod1_dynamic` still has no `T` parameter;
left alone since `src/PwDynamic.jl` has IN's uncommitted work in it.)

End to end at 256 bits, `PwMap` built by hand for `2x + 0.5x(1-x)`:

| ϵ (Newton stop) | node radius | assembled max radius |
|-----------------|-------------|----------------------|
| 1e-14 | 4.86e-15 | 1.35e-14 |
| 1e-30 | 4.98e-31 | 8.13e-31 |
| 1e-50 | 1.44e-51 | **6.79e-52** |

Nodes come back as `Interval{BigFloat}`. The plateau is gone.

### Soundness fix caught during review

First Chebyshev version intersected each node with `[-1,1]` before `acos`.
Silently projecting a node that fell outside would return a *wrong* enclosure
(``T_m`` is defined outside `[-1,1]`), not merely a wider one. Now errors
instead. Verified it never triggers on `2x`, `4x`, `2x+0.5x(1-x)` at n=64..256.

## BallArithmetic patch: BallVector from intervals (uncommitted)

`ext/IntervalArithmeticExt.jl`. The ext defined `Ball`, `BallMatrix` for
intervals but never the `BallVector` counterparts — there was a literal
`#TODO: add` at the gap. The generic `BallVector(::AbstractVector)`
(`src/types/vector.jl:14`) routes through `rad`, which has no method for a
vector of intervals, so:

```
BallMatrix(::Matrix{Interval})  -> works
BallVector(::Vector{Interval})  -> MethodError: rad(::Vector{Interval{Float64}})
```

Patch:

- added `BallVector(::AbstractVector{Interval{T}})` and the
  `Complex{Interval{T}}` variant (radius inflated to a disk containing the
  rectangle, as the matrix version does);
- generalized `Ball`, `BallMatrix` and `interval(::Ball)` from `Float64` to any
  float type, and `Matrix` → `AbstractMatrix`, so BigFloat works — matching the
  in-flight generalization in `src/types/ball.jl`;
- replaced `setrounding` with the directed-rounding helpers
  (`add_up`/`mul_up`/`sqrt_up`/`sub_down`), which are type-generic and do not
  depend on `setrounding(Float64, …)` being honoured.

Verified: all four constructors, the complex disk radius
(`0.2795 = √(0.25² + 0.125²)`), the enclosure property, and BigFloat at 128
bits. Suite **4090 pass / 0 fail / 15 broken** (+6 new tests).

Flaky test found, unrelated: `test_eigenvalues/test_iterative_schur_refinement.jl:401`
("RefSyEv handles multiple eigenvalues") failed on one run and passed on the
next. `test/runtests.jl` sets no RNG seed and the file uses bare `randn`.
`src/eigenvalues/` contains no reference to IntervalArithmetic, so the ext patch
cannot reach it. Worth seeding.

**Not committed** — BallArithmetic is on `main` with substantial unrelated work
in progress (`gram_transform.jl` untracked, `ball.jl`, `CertifScripts.jl`,
`verified_lu.jl`, …), so committing would sweep that in.

## Consequence of `gram_transform.jl` for the Chebyshev weak norm

IN's untracked `src/pseudospectra/gram_transform.jl` certifies
``\|M\|_G = \|L M L^{-1}\|_2`` exactly via `verified_cholesky`, so a
Gram-weighted resolvent bound costs **no** condition-number penalty. That
supersedes the trade-off recorded above: the ``C_n \approx 0.75\sqrt{n}`` loss
from converting an ``L^2(μ)`` resolvent bound to ``L^2(dx)`` is avoidable, so
the weak norm can simply be ``L^2(dx)`` — matching the observables in the
notebook's estimate (``\|f\|_{L^2(m)}``, ``\|f\|_{W^{k,1}(m)}``, m = Lebesgue)
and the rest of the package. The dense Lebesgue Gram matrix is the object to
feed `gram_transform`.

## chebtransform normalization bug — found, fixed (commit `fac7f17`)

`chebtransform` divided by `n = length(w)-1` while `interval_fft` already
divides by its own length `2n`. Total normalization `2n²` where the DCT wants
`n`, so **every Chebyshev assembly was scaled by `1/(2(N-1))`**. Fix: replace
the `/n` with `*2`.

Two independent confirmations:

- Ground truth `3T₀ - 2T₁ + 5T₄` sampled at the Chebyshev points: old transform
  error 4.7 (ratio to expected exactly `1/(2(N-1))` at every size tested:
  1/16, 1/24, 1/32, 1/46); fixed transform recovers the coefficients to 3e-15.
- The integral covector is a left eigenvector of the assembled operator. Before
  the fix its eigenvalue was `1/(2(N-1))`; after, it is 1 up to discretization
  error — 7.2e-6 at n=13, 1.2e-7 at n=25, 2.0e-9 at n=41.

Suite 846/846.

**Why it survived:** the test meant to catch it was inert — `all_true = true`,
the entire comparison loop commented out, `@test all_true`. Replaced with the
ground-truth coefficient check plus an integral-preservation check.

**Provenance (checked, IN's hypothesis did not hold).** IN suggested this might
have been correct before the move to the BallArithmetic FFT. It was not: all
three eras normalize identically — FastTransforms `(P * vector_mid) / n`
(pre-`9b812fe`), FFTW `FFTW.fft(vec_mid) ./ length(v)` (`9b812fe`..pre-session),
and the BallArithmetic route. `chebtransform` carried `/n` in all 12 revisions
sampled back to `48f95c7`. The double normalization was there from the start;
neither FFT switch introduced it.

**Correction to an earlier claim.** I wrote that the blast radius was nil on the
grounds that `Chebyshev(` appears only in `test/` within this repo. That scope
was too narrow: IN reports **published results using Chebyshev**, in a paper
with Toby on linear response for intermittent maps, presumably against an older
codebase or a fork (cf. `Collaborators/Charles/InvariantMeasures.jl`, which
carries its own `NewChebyshev.jl`/`Chebyshev.jl`). Whether those results are
affected has **not** been investigated — IN's decision not to pursue it.

## Average-zero restriction in the Chebyshev basis — verified

The integral covector is exactly the first column of the Lebesgue Gram matrix
(max diff 5.6e-17): since `T₀ = 1`, `∫f dx = ⟨f,1⟩_{L²(dx)} = (G_L e₁)·c`.

Taking the **upper-triangular** Cholesky factor `G = UᵀU`:

- `U e₁ ∝ e₁` exactly (0.0) — `U` is upper triangular;
- `U⁻ᵀ v = U₁₁ e₁` (1.6e-16), so average-zero `{v·c = 0}` becomes `{y₁ = 0}`
  in `y = Uc` coordinates;
- `Ã = U Q U⁻¹` has first row `e₁ᵀ` (`|Ã₁₁-1|` = 2.2e-16, `‖Ã[1,2:end]‖` = 3.4e-9
  at n=41, i.e. at the discretization error);
- the restriction is therefore the plain submatrix `Ã[2:end, 2:end]` — the same
  form as `restrict_to_average_zero(B::Fourier, BM, f) = BM[2:end,2:end]`, which
  is the special case `G = I`, `U = I`.

No Householder is needed. (My first derivation used one; it is only required
with the *lower*-triangular factor, where `L e₁` is not aligned with `e₁`.)

Checks at n = 13/25/41: block reproduces the action on average-zero vectors to
5.2e-17 / 8.8e-16 / 8.9e-16; `ρ(B) = 0.57808` stable across all three, giving a
spectral gap `1 - ρ(B) = 0.42192`. `cond(G_L)` grows (16.3 / 31.6 / 52.0) but is
irrelevant because `gram_transform` is exact.

Pipeline: `G_L` → `verified_cholesky` → `Ã = U Q U⁻¹` → drop row/col 1 →
BallArithmetic ℓ² resolvent; the result *is* the `L²(dx)` bound, no condition
penalty.

**Not done / uncommitted:** Lebesgue `gram_matrix(B; measure = :lebesgue)` and
its verified inverse (in the working tree); `restrict_to_average_zero(B::Chebyshev, …)`;
the norm-parameterized `Chebyshev{S,W,T}` with `W{k,1}`/`L²` and the
Bernstein-ellipse norm.

## Unfinished items, worked (commits `6b9c83e`, `e7d923b`)

Suite 896/896.

### Lebesgue Gram matrix + verified inverse

`gram_matrix` / `inv_gram_matrix` take `measure = :arcsine` (default, diagonal)
or `:lebesgue` (dense, entries single correctly-rounded divisions). Inverse
verified column-wise with `krawczyk_linear_system`; entry radii ~1e-14, and
`cond(G_L) ~ 1.3n` so it converges comfortably.

`l2_measure_conversion_bounds` returns the two constants. The uniform direction
is free — `dx/dμ = π√(x(1-x)) ≤ π/2` gives `√(π/2) = 1.2533`. The reverse holds
only on the finite-dimensional span; computed sharply as
`‖G_μ^{1/2} G_L^{-1} G_μ^{1/2}‖₂` from the verified inverse:

| n | 4 | 8 | 16 | 24 | 40 |
|---|---|---|----|----|----|
| C_n | 1.5992 | 2.1739 | 3.0172 | 3.6734 | 4.7206 |
| 0.75√n | 1.5 | 2.1213 | 3.0 | 3.6742 | 4.7434 |

Bounding instead by `‖G_L^{-1}‖₂` (no inverse needed) costs exactly `√2`.

### Average-zero restriction

`gram_restrict_to_average_zero` implements the verified route. Matches the
reference computation: `ρ(block) = 0.57808` and `‖block‖₂ = 1.023634 / 1.04261 /
1.053711` at n = 13/25/41. Complements — does not replace — the existing
`restrict_to_average_zero`, which builds a certified Riesz projector via Schur.

Caveat in the docstring: the Cholesky is verified for the **midpoint** of `G`,
so the ≤1 ulp enclosure radius of the Gram entries is not propagated through the
factorization. Closing it needs an interval-aware Cholesky, or BallArithmetic's
`gram_transform`, which reports `gram_residual` directly.

### Norm-parameterized basis

`Chebyshev{S,WK,T}` with `strong`/`weak` fields, mirroring `FourierAnalytic`.
New `L2μ` NormKind names the arcsine measure, since for Chebyshev "L²" is
ambiguous in a way it is not for Fourier.

- `Chebyshev(n,k)` → `W{k,1}` / `L2` (Lebesgue)
- `Chebyshev(n,k,L2μ)` → arcsine, where Parseval holds
- `Chebyshev(n,k,C1)` → Nisoli–Taylor-Crush, untouched

Strong norm `W^{k,1}` throughout, so `dfly(W{k,1}, L1, D)` applies unchanged.

**Projection error.** IN's steer: it should follow from the `W^{k,1}` coefficient
decay. It does, and more cleanly than my first attempt — Thm 3.12 (decay) → Thm
3.13 (sup-norm bound on the *interpolant*, so aliasing is handled) → `L²`, since
`dx` and `dμ` are both probability measures so `‖·‖_{L²} ≤ ‖·‖_∞` with constant
1 and one bound serves both. No new constant. Measured decay tracks
`2/(πν n^ν)` (5.201e-5 / 6.482e-6 / 8.097e-7 at n = 17/33/65 against
4.319e-5 / 5.905e-6 / 7.727e-7).

My earlier Parseval route gave `n^{-(ν+1/2)}`, half a power sharper, but bounds
the *orthogonal* projection only; transferring to the interpolant costs an `ℓ¹`
aliasing estimate that returns the half power. Documented, not used.

**`aux_weak_bound` — IN caught an error.** I had 1 for all weak norms. Wrong for
`L2μ`: aux is `L¹(dx)` while weak is against `dμ`, so with `w = dx/dμ =
π√(x(1-x))`, `‖v‖_{L¹(dx)} ≤ ‖v‖_{L²(μ)}‖w‖_{L²(μ)}` and
`‖w‖²_{L²(μ)} = π∫₀¹√(x(1-x))dx = π²/8`, giving **π/(2√2) ≈ 1.1107**, sharp
(attained at `v = w/‖w‖`). Still 1 for `L2(dx)` and `C1`. Rechecking the rest
the same way also found `bound_weak_norm_from_linalg_norm` needlessly routed
through `√(π/2)` for `L2`; `‖v‖_{L²(dx)} ≤ ‖v‖_∞ ≤ ‖ĉ‖_{ℓ¹}` gives 1.

### Two more pre-existing bugs surfaced

- `weak_projection_error` / `aux_normalized_projection_error` multiplied by the
  `Irrational` `π` through FastRounding's `⊗₋`, which takes two `Float64`s —
  a `MethodError` for *any* Chebyshev basis. Fixed. Third independent sign that
  this path had never run.
- BallArithmetic: `BallMatrix{BigFloat} * BallMatrix{Float64}` falls back to
  generic matmul and returns `Matrix{Ball}` rather than a `BallMatrix`.
  (My earlier guess that *slicing* was at fault was wrong — slicing is fine.)
  Worked around by forcing `use_bigfloat = false` in `verified_cholesky`.

### Still open

- Bernstein-ellipse strong norm (`Eρ`), the analytic counterpart of `Aη`.
- Whether to keep `L2μ` at all, or collapse to a single `L2 = L²(dx)` now that
  `gram_transform` makes the Lebesgue resolvent bound free. Asked, not settled.

## Analytic norms: Bernstein ellipses and the analytic DFLY

Commits `02e6c91`, `dcffc2a`, `c15b883`, `dd86423`. Suite 1000/1000.

### Bernstein ellipse geometry and estimator

New `Eρ(ρ)` NormKind (ρ a field, as η is for `Aη`), the coefficient norm
`Σ|b̂_k|ρ^k`, matching the `Aη` convention.

Algorithm, following the annulus computation in `ExperimentsPseudospectra.jl`:

1. parametrize `∂E_ρ` as `z(θ) = a·cos2πθ + i·b·sin2πθ`, `a,b = (ρ±ρ⁻¹)/2`;
2. recover ρ from a point **without any complex square root** — `E_ρ` has foci
   ±1, so `s = |z−1| + |z+1| = ρ + ρ⁻¹` and `ρ = (s + √(s²−4))/2`, all real, and
   branch-free since the two Joukowski preimages `w`, `1/w` give the same `s`;
3. cover `θ ∈ [0,1]` with n intervals, enclose `f(z(θ_j))`, return `min_j inf`.

Validated on exact ground truth `T_m(E_ρ) = E_{ρ^m}`: returns `ρ^m` from below,
gap `0.0992 → 0.0246 → 0.00614 → 0.00153` at n = 256/1024/4096/16384 — clean
`O(1/n²)` arc-wrapping, no systematic error. Fourier counterpart
`annulus_expansion`/`strip_expansion` validated on `z ↦ z²`, which sends
`|z| = e^{2πη}` to `e^{4πη}`: certified `η′ = 2η`, approached from below.

Projection errors from Trefethen ATAP Thm 8.1 (`|a_k| ≤ 2Mρ^{-k}`) and Thm 8.2
(8.3) (`‖f − p_n‖_∞ ≤ 4Mρ^{-n}/(ρ−1)`, the **interpolation** form, which is
what this basis uses).

### The analytic DFLY

IN's framing: a degenerate DFLY with the first constant 0, as in the noise case.
Working it through, the deterministic case is *not* degenerate, and the
discussion converged on why.

The two ingredients: (i) coefficients of the image inherit the decay of the
larger domain; (ii) each coefficient is separately bounded by an L¹-type norm,
uniformly in k. Splitting at K:

```
‖Lf‖_strong ≤ A(K)‖f‖_strong + B(K)‖f‖_aux
A(K) = C·2q^{K+1}/(1−q)      B(K) = Σ_{|k|≤K} weight
```

`q = e^{−2π(η′−η)}` or `ρ/ρ′`. A → 0 geometrically, B grows geometrically.

**Why A ≠ 0 for a deterministic map.** IN proposed
`‖Lf‖_{A_η} ≤ Σe^{−2πkη}‖f‖_{L¹}`, i.e. `L : L¹ → A_η` bounded. That holds
exactly when L is a Fourier multiplier — the noise case,
`ĉ_k(Lf) = ρ̂_k ĉ_k(f)`, giving `A = 0`, `B = Σ|ρ̂_k|e^{2πη|k|}`, which is
structurally identical to the existing
`dfly(TotalVariation, L1, ::DiscretizedNoiseKernelUlam) = (0.0, …)`.

For a deterministic map it fails, and the doubling map settles it: `L e_m =
e_{m/2}` (verified against the assembled matrix to 1e-14), so `f = e_{2k}` lies
in `L¹ ∩ A_η` with `‖f‖_{L¹} = 1` and `‖Lf‖_{A_η} = e^{2πηk}` — ratios 3.51,
12.3, 152.4 at η = 0.1, k = 2,4,8. Unbounded, so no such C exists. On the same
family `‖Lf‖_{A_η}/‖f‖_{A_η} = e^{−2πηk} → 0`, so the strong-norm contraction is
real. Both halves are necessary; now a regression test.

Agreed conclusion: **the gain is information about a complex neighbourhood of
[0,1]; data on [0,1] alone cannot see it.** Hence `dfly(::Aη, L1, D)` cannot
work — it returns `(max_inverse_derivative, max_distortion)`, both real-variable
quantities, and never reads `norm.η`. Now emits a warning pointing at
`analytic_dfly`.

### Measure choice, settled

Sequence: `L2μ` added → removed at IN's instruction (`fdaf33e`) once
`gram_transform` made `L²(dx)` free → **reinstated** (`c15b883`) once the L¹
coefficient bound showed the *auxiliary* norm must also be against μ.

`|b̂_k| = |2∫f T_k dμ| ≤ 2‖f‖_{L¹(μ)}` uniformly in k; no such bound against
`L¹(dx)` (width-ε endpoint sliver: `L¹(dx) ~ ε` vs `L¹(μ) ~ √(2ε)/π`). Keeping
the whole triple against μ makes `aux_weak_bound` a plain Cauchy–Schwarz 1
instead of the `π/(2√2)` that mismatched measures cost, and restores the
Parseval constants `√(2n)`, `√2` without the `C_n` factor.

Final: `Chebyshev(n,k)` → `W{k,1}`/`L2`/`L1`; `Chebyshev(n,k,L2μ)` and
`Chebyshev(n,Eρ(ρ))` → `L2μ`/`L1μ`; `Chebyshev(n,k,C1)` untouched.

### Still open

- `‖L‖_{L¹(μ)}` is a required input to `analytic_dfly(::Eρ, …)`, not free as the
  Lebesgue contraction is. Default 1.0 is a placeholder, flagged in the docstring.
- `C = ‖L‖_{A_η → A_{η′}}` likewise supplied by the caller; could be computed
  from the branch derivatives on the enclosed neighbourhood.
- The multiplier/noise version `dfly(::Aη, L1, ::NoiseKernel) = (0.0, Σ|ρ̂_k|e^{2πη|k|})`,
  which *is* genuinely degenerate — offered, not implemented.

## Degenerate analytic DFLY — corrected (commits `1776e1e`, `dd86423`)

**IN's correction, twice.** I proposed computing `A` as the weighted-ℓ¹ operator
norm of the *assembled matrix*, restricted to the mean-zero subspace. Both parts
were wrong:

1. Reading `A` off the assembled matrix is **circular** — the DFLY is the a
   priori input that justifies the discretization, so it cannot be derived from
   the discretized operator. All constants must come from the complex
   neighbourhood.
2. The mean-zero restriction was invented. The degenerate LY is simply the
   **continuity constant of `L` on `A_η`**, valid for every `f`, and `A > 1` is
   fine — it already bounds the norm of the fixed point.

Reference (IN's, in `~/Shared/Tobeprocessed/_gauss_2602.19435.pdf`): *Certified
spectral approximation of transfer operators and the Gauss map*, arXiv:2602.19435.
The analytic case is the paper's **single-space compact template**, needing only
`‖L‖_{B→B} ≤ C` plus the truncation bound from the domain enlargement
(`C₂ := ‖L‖_{H²(D₁)→H²(D_{3/2})}`, their Prop. 4.4). Compactness, not a
contraction factor, drives the certification. The strong–weak DFLY scale is the
separate Appendix A setting.

Implemented: `A = G(δ)·C₂`, `B = 0`, where `G(δ) = Σ_k q^{|k|}` is the Hölder
factor from IN's split
`Σ e^{2πkη}|ĉ_k| = Σ e^{−2πkδ}·e^{2πkη′}|ĉ_k|`, convergent exactly because the
neighbourhood is enlarged. Constants from the complex side only:
`min_modulus_on_ellipse` / `min_modulus_on_circle` bound `|T'|` there (valid on
the closed neighbourhood by the minimum modulus principle, `T'` being zero-free
for an expanding map), and `analytic_transfer_bound` gives
`C₂ ≤ #branches / min|T'|`.

Sanity numbers (doubling map, all a priori): `C₂ = 1.0` exactly;
`η′ = 2η` from `strip_expansion`; `A = G(η)` decreasing in η.

Validation of `min_modulus_on_ellipse` against closed form: `min|4z|` on `∂E_ρ`
is attained on the minor axis, `= 2(ρ−1/ρ)` — recovered to 3 parts in 10⁴ at
n = 4096.

### Earlier in the thread, retained

The two-term `analytic_dfly(strong, gain, C, K)` remains for the strong–weak
setting, with the `A(K)/B(K)` split and `analytic_dfly_choose_K`. The doubling
map test (`dd86423`) pins why an `L¹` auxiliary cannot be dropped *there*:
`f = e_{2k} ∈ L¹ ∩ A_η` has `‖f‖_{L¹} = 1` and `‖Lf‖_{A_η} = e^{2πηk}`
unbounded, while `‖Lf‖_{A_η}/‖f‖_{A_η} = e^{−2πηk} → 0`.

Suite 1029/1029.

### Still open

- `‖L‖_{L¹(μ)}` for `analytic_dfly(::Eρ, …)` — still a supplied placeholder.
- `dfly(::Aη, L1, ::NoiseKernel) = (0.0, Σ|ρ̂_k|e^{2πη|k|})`, the genuinely
  `A = 0` multiplier case. Offered, not implemented.
- BallArithmetic `BallVector` patch still uncommitted on `main` there.
