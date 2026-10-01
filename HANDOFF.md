# Diffusion coefficients / analytic norms — state at 2026-08-03

Written before a six-month hiatus. Everything below runs; the open items are
listed at the end and are genuinely open, not stubs.

## Headline

Rigorous diffusion coefficient for the Lanford map `T(x) = 2x + 0.5x(1-x) mod 1`
with observable `f(x) = x²`:

    sigma^2 = 0.3601094861991606728988241868285767492416699977972288643589778...

certified to **1.4649e-173** (Chebyshev + Bernstein ellipse, rho = 5, n = 256,
800 bits) in **276 s on a single thread**.

Wormell (Numer. Math. 142 (2019) 421-463, Thm 2.5(b)) gives the same quantity to
123 digits, +-6e-124, from N = 2048 in **9 hours on 15 hyper-threaded cores**,
94% of it inverting K_2048 in high-precision interval arithmetic. Our value
agrees with her published digits to 7.169e-124, i.e. to within her own stated
uncertainty — that is as far as verification against her can go.

## Why it is fast

Two ideas, both Isaia's:

1. **The candidate is only a candidate.** The Poisson solution is computed in
   plain arithmetic and certified a posteriori by its residual. Iterating the
   Neumann series in ball arithmetic instead bakes one matmul of radius into it
   per step: ||r~|| went 4.472e-5 -> 1.542e-12 by simply not doing that, a 464x
   improvement in the final bound.

2. **The resolvent bound is a SCALAR, so it needs no precision.** With Q the
   BigFloat operator and Q0 its Float64 midpoint,

       ||(I-Q0)^{-1}|| <= M   (verified SVD, Float64)
       ||Q - Q0||      <= delta ~ 1e-16
       ==> ||(I-Q)^{-1}|| <= M/(1 - M delta)         (Banach)

   M*delta = 1.45e-15, so the lift is free (inflation 1.0000000000000016). The
   only O(n^3) step stays in double precision — it is 1.9% of the run.

Nothing is ever inverted at high precision. That is the whole difference.

## The four scripts

    Notebooks/Diffusion_Coefficient/

    Diffusion_Chebyshev.jl                 Chebyshev W^{3,1}, n=512   1.490e-7
    Diffusion_Chebyshev_Bernstein.jl       Chebyshev E_2.5, n=128     6.773e-11
    Diffusion_Chebyshev_Bernstein_BigFloat.jl   mixed precision       1.465e-173
    Diffusion_Fourier.jl                   Fourier W^{3,1}, N=256     see caveat
    Diffusion_Fourier_Noise.jl             Fourier A_eta + Gaussian   see caveat

The BigFloat script is parametrised by environment:

    RHO=5.0 NDEG=256 PREC=800 julia --project=. Diffusion_Chebyshev_Bernstein_BigFloat.jl

**NDEG must be a power of two.** The Chebyshev transform FFTs a mirrored
sequence of length 2n and the certified FFT error estimate holds only for
power-of-two lengths. This is now an assert in `chebtransform` (it used to be a
warning, and a run at n=200 produced a "certified" 1.9e-134 on an unjustified
enclosure). Non-power-of-two is also ~4x slower.

## The Fourier caveat — read this before quoting those two

`f(x) = x²` read on the CIRCLE jumps by 1 at 0, so `||f||_{W^{3,1}(R/Z)} = inf`
and the error formula's `C_N ||f||` and `P_N ||f||` terms are VACUOUS. Those two
scripts report `sigma^2(Pi_N f)`, not `sigma^2(f)`, with the observable
truncation printed separately. Convergence is `K^{-0.74}`:

    K:       32       64      128      256      512     1024
    sigma^2: 0.30427  0.32611  0.33786  0.34691  0.35231  0.35541

Richardson on the last three extrapolates to 0.3596 against the Chebyshev
0.3601095 — so the bases do agree, but reaching 1e-4 in Fourier needs
K ~ 1.9e5. Chebyshev represents x² exactly in three coefficients and does not
pay this at all. Exact vs FFT-sampled coefficients differ by <1e-4: aliasing was
never the issue.

The noise script is fine on the operator side (|h_hat_N| = 3.5e-229 at
sigma=0.02) and gives a genuine degenerate Lasota-Yorke from the smoothing
alone, `||L_sigma f||_{A_eta} <= B_sigma ||f||_{L^1}`, with no use of expansion.
Its sigma^2 = 0.268794 inherits the same observable caveat.

## The analytic certification (the part that took longest to get right)

For the analytic norms, **do not use a two-norm DFLY**. `L` is compact on
`E_rho`, so the single-space template applies (Gauss paper Section 2):

    eps_K >= ||(I - Pi_K)L||_{E_rho} = C_2 q^{K+1},   q = rho/rho' < 1
    alpha := eps_K R(1,L_K) < 1  ==>  R(1,L) <= R(1,L_K)/(1-alpha)

Both `rho'` and `C_2` come from `bernstein_geometry`, which is what
`dfly(::Erho, L1, D)` already computes internally. `R(1,L_K)` is measured in the
l2 Bernstein norm — a DIAGONAL reweighting `D = diag(rho^k)`, so the verified
SVD applies directly.

Measured: rho=2.5, K=32 gives eps_K = 0.0119, R(1,L_K) = 2.393, alpha = 0.028,
**R(1,L) <= 2.463**. In ordinary double precision.

Certify ONCE, at small K, at whatever radius is cheapest: it is a statement
about the abstract operator, so it holds at every basis size and precision. In
`E_cen` the resolvent is applied to the CONSTANT `pi_N(f) - pi(f)`, and a
constant has `||c||_{E_rho} = |c|` for every rho, so the radius of the
certificate need not match the radius of the computation.

The Appendix A (weak-to-strong, DFLY) route also applies but is far worse: its
hypothesis `|z| > a + b M delta` cannot be met by the degenerate pair `(A,0)`
(A = 89.8 is a CONTINUITY constant, not a contraction), so one must buy `a < 1`
by splitting the series at K = 71, paying `b = 1.06e50` in the NUMERATOR. It
returns R_s = 1.3e52 — fifty-two orders worse — and drags in the unproved
`D_mu = ||L||_{L^1(mu)}` placeholder.

Likewise `||h||_inf`: take it from the BV Lasota-Yorke, `B/(1-A) = 0.2218`, NOT
from `||h||_inf <= ||h||_{E_rho} <= A = 89.8`. The latter rests on
`||h||_s = ||Lh||_s <= A||h||_s`, vacuous when A is a continuity constant.

## RigorousInvariantMeasures.jl — what changed

Branch `add-coarse-fine-resolvent`. Suite green (1024 tests) at every commit.

    96779ca  Chebyshev L2 norms; sharp L2 operator norms via the verified SVD
    03306e1  Fix the analytic (Bernstein/strip) DFLY path and three rigor gaps
    c278149  Invert Cholesky factors by verified triangular solve, not Krawczyk
    14684c1  Pass the working precision to verified_cholesky
    73067a2  Reject non-power-of-two Chebyshev transform lengths
    (+ the single-space certification commit)

Bugs worth remembering, because three were silent:

* `norms_of_powers(::BallMatrix, L2, m)` computed its Hoelder term from
  MIDPOINTS ONLY and took a `min` with it — not a valid upper bound.
* `bound_weak_norm_abstract` returned `B+1`, which degenerates to exactly 1 for
  the analytic norms (B=0) — also not an upper bound. Now
  `(sum_k 1/min|T_k'|)^{1/2}` = 1.0732 against a measured ||Q||_{L2} = 1.0716.
* The Chebyshev covector norm used `G` where the DUAL norm needs `G^{-1}`.
* `is_refinement` had its arguments inverted for BOTH Fourier and Chebyshev, so
  every coarse-fine run logged an error and skipped the two-grid estimate.
* `verified_cholesky` defaults to `precision_bits = 256` regardless of
  `setprecision` — RIM never passed it through, capping every enclosure at
  ~1e-75. Symptom: raising 333 -> 800 bits changed nothing.
* Cholesky factors were inverted by general Krawczyk (51.12 s) instead of
  back-substitution (0.37 s) — 138x, identical enclosures.

## One-Model.ipynb

Corrected; backup at `One-Model.ipynb.bak`. In the Fourier basis the
coefficients of a PRODUCT are the CONVOLUTION, not the elementwise product;
`f_hat^2 = f^2 - 2mf + m^2` needs `-2m*f(x)`, not a constant added to the
constant term; and two cells used variables before they were defined.

## Open items

1. **The `E_cen` constant.** `E_cen` (Joao's centering error,
   `First draft/Asymptotic-Variance.tex`, eq. centering_total) needs
   `R_s(1,L)`. I supply the single-space `R(1,L)` in the `E_rho` norm and argue
   it applies because the resolvent acts on a constant. That step matches two
   formulations rather than deriving one from the other — **worth Isaia's eye.**

2. **`D_mu = ||L||_{L^1(mu)}`** in `analytic_dfly(::Erho, ...)` is still
   defaulted to 1 with its own warning. Unused by the certified path now, but
   anyone taking the Appendix A route will hit it.

3. **Prop `prop:expand` in `analytic_norms_note.tex`** still carries the
   hypothesis `F([-1,1]) = [-1,1]`, which the corrected global chart does not
   satisfy (each branch maps a SUB-ARC onto [-1,1]). The proof goes through
   verbatim — it only uses `F(E_rho) contains [-1,1]` — so the hypothesis can be
   weakened to "the branch is onto". Not changed: it is Isaia's theorem.

4. **`E_cen` currently dominates** the analytic bound only if one uses the
   Appendix A `R_s`; with the single-space `R(1,L) ~ 2.5` it is ~1e-204 and the
   total returns to the main term ~3.6e-176. Confirm on the next run.

5. **`verified_cholesky` is the remaining O(n^3) BigFloat cost** (17.84 s at
   n=129/333 bits, 44% of the n=256 run). The Gram matrix depends only on the
   basis, never on the map, so it could be computed once and cached to disk.

## Reproducing

    cd Notebooks/Diffusion_Coefficient
    julia --project=.                       # Manifest pins the local RIM/BallArithmetic
    RHO=5.0 NDEG=256 PREC=800 julia --project=. Diffusion_Chebyshev_Bernstein_BigFloat.jl

Needs `GenericFFT` (BigFloat FFT) and `GenericSchur` (BigFloat Schur, for
BallArithmetic's verified SVD in extended precision). Both are in the project.

Daily logs: `20260727_*`, `20260728_*`, `20260731_*`, `20260801_*_log.md`.
Proofs: `analytic_norms_note.tex` (9 pp).
