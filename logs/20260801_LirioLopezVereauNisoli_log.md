# 2026-08-01

## Chebyshev diffusion-coefficient script

New `Notebooks/Diffusion_Coefficient/Diffusion_Chebyshev.jl`, the Chebyshev
counterpart of `One-Model.ipynb`: Lanford map T(x)=2x+0.5x(1-x) mod 1,
observable f(x)=x^2, strong norm W^{3,1}, weak L2(dx), n=512 (N=513 coeffs).

Structural differences from the Fourier notebook, all forced by the fact that
the Chebyshev basis is not L2(dx)-orthonormal:

- work in the Cholesky coordinates y = Uc of the Lebesgue Gram matrix
  G = U*U. There <a,b>_{L2} = (Ua).(Ub), the mean-zero subspace is {y_1 = 0},
  and the restriction is the plain submatrix — `gram_restrict_to_average_zero`.
- products of functions from the exact T_i T_j = (T_{i+j} + T_{|i-j|})/2
  convolution (`cheb_product`), verified exact: x^2 -> [3/8,1/2,1/8],
  x^4 -> [35/128,7/16,7/32,1/16,1/128], and ∫x^2 = 1/3, ∫x^4 = 1/5 to the ulp.
- projection error from `weak_projection_error` (Nisoli–Taylor-Crush Thm 3.13)
  instead of the Fourier constant K = sqrt(2)/((2pi)^k sqrt(2k-1)).

Norms of powers: single-space route of the Gauss paper (arXiv:2602.19435) —
validated linear algebra on the restricted block, no coarse grid and no DFLY
transfer constants. Coarse-fine is the cheaper option (smaller matrices) but
pays the Lasota-Yorke constants, so it is strictly worse; not used.

Numbers so far (n=512): dfly(W{3,1},L1) = (0.2962962963, 0.1560737692),
||h||_inf <= 0.2217890405; assemble 5.8 s; ||Q||_{L2} = 1.071551717265005;
mean-zero restriction 4.9 s, Cholesky residual 5.18e-13;
1/gamma_N = 6.961600276878944.

## Bugs found in RigorousInvariantMeasures.jl

1. `is_refinement` had its arguments inverted for BOTH `Fourier` and
   `Chebyshev`: the bodies were written `(Bc, Bf)` against the documented
   `(fine, coarse)` contract (cf. Ulam, HatNP). Every coarse-fine run logged
   "The fine basis is not a refinement of the coarse basis" and skipped the
   two-grid estimate — the Fourier notebook included. The Fourier test
   enshrined the wrong order; updated. Chebyshev now checks actual point
   nesting (n_c | n_f).

2. `invariant_measure_strong_norm_bound` was missing for `Chebyshev{W{k,l}}`,
   so `distance_from_invariant` raised a MethodError. Added the standard
   B/(1-A). (`Chebyshev{Erho}` was already handled in AnalyticDFLY.jl.)

3. `norms_of_powers(::BallMatrix, L2, m)` computed its Hölder term
   sqrt(||A||_1 ||A||_inf) from `BM_power.c` — MIDPOINTS ONLY, radii discarded
   — and returned `min(PF, holder)`. That min can fall below the true norm, so
   it was not a valid upper bound. Also redundant: `upper_bound_L2_opnorm`
   already minimises over a rigorous Hölder bound. Replaced by
   `_l2_opnorm_ball`. Symptom: ||Q|_{U^0}|| reported as 9.32 at k=1 against
   ||Q||_{L2} = 1.0716, a factor 8.7 of looseness.

Also added `opnormbound(::Chebyshev, L2, ::AbstractVector)` and fixed the
covector method: a covector's operator norm is the DUAL norm
sqrt(w' G^{-1} w) = ||U^{-*}w||_2, not sqrt(w' G w). Check: the integral
covector has dual norm 1.0000000000001439 (exact 1, it is f -> ∫f dx with
||1||_{L2} = 1); the old method gave 1.1305217919912072.

## Corrections to One-Model.ipynb

Backup at `One-Model.ipynb.bak`. Four fixes:

1. Added `fourier_product`: in the Fourier basis the coefficients of a product
   of functions are the CONVOLUTION of the coefficient vectors, truncated to
   |k| <= N (which is Pi_N). At N=16 on f=x^2: convolution vs the true x^4
   coefficients differ by 0.0108 (genuine truncation, (Pi_N f)^2 != Pi_N(f^2)),
   elementwise differs by 0.1432. On the k=0 coefficient (= ∫f^2 dx = 0.2):
   convolution 0.19505, elementwise 0.10981.
2. `hat_fN_h_N` now uses the convolution instead of `hat_fN .* h_N`.
3. f-hat^2 built as `fourier_product(hat_fN, hat_fN)`. The old
   `fN_2[1] += m^2 - 2m` added a constant where -2m*f(x) is needed — the cross
   term is a multiple of f, not of the constant function. `f2N` now unused.
4. Cell order: `hat_fN_h_N0` was used two cells before being defined, and
   `hat_fN` was defined after the cell consuming it. Notebook now runs
   top-to-bottom. Outputs cleared on every changed cell.

Not changed, but noted: the notebook calls
`finepowernormbounds(B_fine, B_fine, D, norms2)` while `norms2` comes from the
coarse basis; the signature is (coarse, fine, ...), so the two-grid estimate is
inconsistent there (masked by the `min` against trivial/DFLY norms).

## Poisson candidate in Float64 (not ball arithmetic)

The Neumann series for the candidate ũ was being iterated in ball arithmetic,
accumulating one matmul's rounding radius per step. The candidate only needs to
be a Float64 vector — its accuracy is certified a posteriori by the residual —
so iterate on the midpoint matrix and evaluate r̃ = (I-Q)ũ - w ONCE rigorously.

|                    | ball candidate | Float64 candidate |
|--------------------|----------------|-------------------|
| ||r̃||_{L2}         | 4.472e-5       | 1.542e-12         |
| radius of ∫f̂ũ dx   | 5.70e-6        | 2.63e-14          |
| error bound        | 6.920e-5       | 1.490e-7          |

464x tighter; the bound is then dominated by the projection term C_N = 9.49e-8.

Final (W^{3,1}, n=512): sigma^2 = [0.360109, 0.36011] ± 1.490e-7.

## Bernstein-ellipse variant

New `Diffusion_Chebyshev_Bernstein.jl`: identical pipeline with the analytic
E_rho strong norm, rho = 2.5, n = 128. dfly(E_rho, L1, D) = (21.238, 0) in
0.51 s. A over the certified range: 169.4, 34.8, 25.2, 22.8, 21.2, 22.9, 27.1,
35.2 at rho = 1.2, 1.5, 1.8, 2.0, 2.5, 3.0, 3.5, 4.0 — minimal at 2.5.

|                     | W^{3,1}, n=512 | E_rho 2.5, n=128 |
|---------------------|----------------|------------------|
| ||h||_inf bound     | 0.2218         | 21.238           |
| 1/gamma_N           | 6.9616         | 5.5883           |
| projection error    | 1.581e-9       | 3.088e-51        |
| C_N                 | 9.493e-8       | 1.535e-48        |
| ||h - h_N||_{L2}    | 1.654e-8       | 4.545e-12        |
| ||r̃||_{L2}          | 1.542e-12      | 5.707e-13        |
| error bound         | 1.490e-7       | 6.773e-11        |

sigma^2 = [0.360109, 0.36011] from both, agreeing to every printed digit.
The analytic route is 2200x tighter on a 4x smaller basis: the ||h||_inf bound
is 96x worse but multiplies a residual of 5.7e-13, while the projection term it
kills was 9.5e-8. Error is now entirely residual-dominated.

## Three more RIM bugs (analytic path)

4. `dfly(::Erho, L1, D)` used a BRANCH-LOCAL chart, rescaling each branch's
   domain to [-1,1]. That makes F_k a bijection of [-1,1] with derivative
   f'(x)(X2-X1) — 1.0961 -> 1.0000 -> 0.9039 across branch 1 of Lanford, a
   near-isometry — which never expands the ellipse: certification failed for
   EVERY rho, with rho'/rho ≈ 0.92 flat in rho (so "try a smaller rho" was
   misleading advice). The rescaling normalizes away exactly the contraction
   the argument needs. Fixed to the GLOBAL chart `to_symmetric_interval`
   (already in the codebase for this purpose), under which each branch maps a
   sub-arc of [-1,1] onto [-1,1]. Lanford then expands for every rho >= 1.2,
   with q = rho/rho' minimal (0.8605) at rho = 3.

5. `bound_weak_norm_abstract` was `B + 1`, which DEGENERATES TO EXACTLY 1 for
   the analytic norms since B = 0 — and 1 is not an upper bound for ||L||_{L2}
   unless sup L1 <= 1. Replaced for Chebyshev by the honest
   (sum_k 1/min|T_k'|)^{1/2} of Prop prop:Lweak: 1.0732, against a measured
   ||Q||_{L2} = 1.0716.

6. `strong_norm(::Chebyshev)` returned the TYPE. The analytic norms carry a
   parameter, so dfly(Erho, L1, D) missed the instance method and hit the
   `@error "Not implemented"` stub, which returns `nothing` — surfacing much
   later as `MethodError: iterate(::Nothing)` inside distance_from_invariant.
   Now returns the instance, as FourierAnalytic already did. Parameterless
   W{k,l} is unaffected (DFLY.jl:9 forwards instances to the type method).
   Two tests asserting the type updated to `typeof(strong_norm(B))`.

## Open: note vs code on the expansion hypothesis

Prop `prop:expand` of analytic_norms_note.tex assumes F([-1,1]) = [-1,1], which
is what the OLD branch-local code implemented. Under the global chart F_k maps a
SUB-ARC onto [-1,1]. The proof goes through verbatim — it only uses
F(E_rho) contains [-1,1] to conclude F(E_rho) meets E_rho' — so the hypothesis
can be weakened to "the branch is onto". NOT changed in the .tex; flagged to
the user, awaiting decision.

## Mixed-precision Bernstein run, and comparison with Wormell (2019)

Wormell, Numer. Math. 142 (2019) 421-463, Thm 2.5(b) gives the SAME example
(Lanford map, observable x^2):

  sigma^2 = 0.360109486199160672898824186828576749241669997797228864358977865
            838174403103617477981402783211083646769039410848031999960664
            +- 6e-124   (123 validated digits, N = 2048)

How she does it, from the paper:
- she does NOT compute the resolvent norm. Algorithm 1 takes a bound
  b_S >= ||S||_BV as an INPUT from a priori theory; footnote 3 admits those
  bounds "typically scale exponentially with the distortion bound C_1", which
  is tolerable only because spectral convergence swamps them.
- she DOES inverts the matrix: Algorithm 1 inverts K_N in high-precision
  interval arithmetic, and at N = 2048 that inversion was 94% of a 9-hour run
  on 15 hyper-threaded cores. Algorithm 2 (ApproxFun adaptive QR, 0.1 s, 13
  digits) is explicitly NOT validated.
- she uses the rank-one correction K = id - L + u (x) S, invertible on the WHOLE
  space, so no mean-zero restriction is needed; Thm 2.1 then yields both the
  acim (rho = Su) and the Poisson sum, and (10) closes sigma^2 in one formula.

### Our mixed-precision variant (Isaia's design)

The resolvent bound is a SCALAR, so it needs no high precision. With Q the
BigFloat operator and Q0 its Float64 midpoint,

  ||(I-Q0)^{-1}|| <= M  (verified SVD, Float64)   and  ||Q - Q0|| <= delta
  ==> ||(I-Q)^{-1}|| <= M/(1 - M delta)           (Banach lemma)

so the only O(n^3) step stays in double precision. Measured at n=128, 333 bits:
M = 5.588347280858508 (3.29 s), delta = 1.97e-16, M*delta = 1.10e-15, lifted
bound 5.588347280858514 — inflation factor 1.000000000000001. Free.

Results at n = 128 (129 coefficients), 333 bits:

|                    | Float64    | mixed precision |
|--------------------|------------|-----------------|
| ||r~||_{L2}        | 5.707e-13  | 8.911e-77       |
| density residual   | —          | 1.551e-82       |
| truncated tail f h | 1.11e-18   | 7.424e-88       |
| error bound        | 6.773e-11  | 1.825e-46       |
| digits vs Wormell  | 6          | 74              |

sigma^2 = 0.3601094861991606728988241868285767492416699977972288643589778658381744
          0310360560222048946440295283122
difference from Wormell = -1.1876e-77, WITHIN our certified bound.

The regime FLIPPED: the bound is now dominated by C_N = 1.535e-48, i.e. by the
projection error P_N = 3.088e-51 at n = 128. Rounding no longer limits anything,
so further digits come from n, not from bits. The actual accuracy (1.2e-77) is
31 orders better than the certified bound, which is crude mainly through
||h||_inf <= A = 21.24.

### Verified triangular solve (RIM change)

Profiling the first mixed-precision run showed the mean-zero restriction taking
83.95 s out of ~100 s total — an O(n^3) BigFloat inversion, exactly what the
precision split was meant to avoid. Breakdown at n=129, 333 bits:

  gram 0.6 s | verified_cholesky 17.84 s | _verified_inverse 51.12 s | matmuls

But U is a CHOLESKY FACTOR, hence upper triangular, so back-substitution
suffices. Added `_verified_inverse_upper_triangular` and used it at both
Cholesky call sites (`gram_restrict_to_average_zero`, `_cheb_gram_factor`):

  _verified_inverse (Krawczyk, general): 51.12 s
  triangular back-substitution         :  0.37 s      138x

with IDENTICAL enclosures — max radius 1.3959819931627471e-75 both ways,
||U V - I|| = 3.63e-74 both ways. Restriction 83.95 s -> 18.88 s; whole run
~100 s -> ~29 s. Remaining bottleneck is `verified_cholesky` (17.84 s), which
is a BallArithmetic routine.

## The resolvent certificate is a certificate on L, not on Q_N

Isaia's point, worth stressing in any writeup: the resolvent bound we compute is
(or can be lifted to) a bound on the resolvent of the ABSTRACT operator L, not
merely of the discretization at the n we happened to use. So the chain is

    Q_n  ->  L  ->  Q_m

certify ||(I - Q_n)^{-1}|_{U^0}|| <= M_n once, at SMALL n, in Float64; transfer
to L through the discretization error eps_n = ||L - Q_n||,

    ||(I - L)^{-1}|| <= M_n / (1 - M_n eps_n),

then back down to ANY other discretization (larger m, more bits) by the same
Banach lemma with eps_m. The certificate is a property of the MAP, so it never
needs recomputing when n or the precision changes: the only O(n^3) verified
computation in the whole pipeline happens once, at whatever small n makes
M_n eps_n < 1. With rho = 5 that is undemanding — at n = 64, P_n = 5.4e-45
against M_n ~ 6, so M_n eps_n ~ 3e-44.

This is Prop 2.6 / Cor 2.3 of the Gauss paper, and RIM already has both halves:
`strong_resolvent_lift` (coarse -> abstract) and `coarse_fine_weak_resolvent`
(abstract -> fine).

CAVEAT: `strong_resolvent_lift` requires |z| > a, and in the degenerate analytic
case a = A = 89.8 while |z| = 1, so it returns Inf. That lemma is for the
genuine two-norm DFLY. For E_rho the SINGLE-SPACE template of the Gauss paper
section 2 applies instead: L is compact (nuclear) on E_rho, so
||L - Pi_n L Pi_n||_{E_rho} decays geometrically and Cor 2.3 applies directly
with no DFLY — the same observation as "the degenerate DFLY is the single-space
setting in disguise". NOT yet implemented; currently each run recomputes the
Float64 SVD at its own n (3.32 s, 2.2% of a 151 s run), which is cheap enough
that this is an elegance issue rather than a cost one — until n grows.

## verified_cholesky ignores setprecision  (RIM bug 8)

`BallArithmetic.verified_cholesky` has `precision_bits::Int = 256` hardcoded,
independent of the ambient `setprecision(BigFloat, ...)`. RIM never passed it
through, so the Gram factor's enclosure was capped at ~1e-75 (256 bits ~ 77
digits) no matter what precision was requested. Symptom: the 800-bit run
reproduced the 333-bit Poisson residual almost exactly, ||r~|| = 8.784e-77 vs
8.911e-77 — the residual simply refused to improve, and the error bound stalled
at 4.74e-74 instead of the predicted ~1.9e-134.

Fixed: `_cheb_gram_factor` and `gram_restrict_to_average_zero` now take
`precision_bits`, defaulting to `precision(BigFloat)` for BigFloat and 256
otherwise; the Cholesky cache key includes it. Verified at n=65:

  precision_bits = 256  max radius U = 6.045e-77
  precision_bits = 500  max radius U = 2.138e-150
  precision_bits = 800  max radius U = 2.699e-240

and in the n=200/800-bit run the Cholesky residual goes 8.60e-76 -> 1.52e-238.

## Timing, single thread (n = 200, rho = 5, 800 bits)

| stage                   | time    | share |
|-------------------------|---------|-------|
| assemble Q (BigFloat)   |  36.84 s| 24.4% |
| mean-zero restriction   |  53.70 s| 35.6% |
| resolvent SVD (Float64) |   3.32 s|  2.2% |
| invariant density       |   4.94 s|  3.3% |
| Neumann (1008 iters)    |   8.68 s|  5.8% |
| other                   |  43.45 s| 28.8% |
| TOTAL                   | 150.94 s|       |

threads: 1. The only O(n^3) step — the Float64 SVD that replaces Wormell's
matrix inversion — is 2.2% of the run. Her figure: 123 digits at N = 2048 in
9 h on 15 hyper-threaded cores of a research server, 94% of it inverting K_2048
in high-precision interval arithmetic, i.e. ~135 hyper-threaded core-hours
against ~2.5 core-minutes here.

## FINAL: certified bound 1.465e-173, 49 orders tighter than Wormell

n = 256, rho = 5, 800 bits, single thread. NOTE n must be a POWER OF TWO: the
Chebyshev transform FFTs a sequence of length 2n, and RIM warns "The rigorous
error estimate works for power of two sizes" otherwise — at n = 200 (length 400)
the assembler's certified FFT bound does NOT apply, so that run's enclosure was
not rigorous. It is also 4x slower: assembly 39.43 s at n=200 vs 10.85 s at
n=256, despite the larger basis.

| quantity            | value        |
|---------------------|--------------|
| P_N                 | 1.158e-179   |
| ||h - h_N||_{L2}    | 1.320e-203   |
| ||r~||_{L2}         | 3.175e-226   |
| E_cen               | 1.493e-201   |
| CERTIFIED BOUND     | 1.465e-173   |
| diff from Wormell   | 7.169e-124   |
| total (1 thread)    | 276.18 s     |

vs Wormell +-6e-124 from N=2048 in 9 h on 15 hyper-threaded cores. Our value
agrees with her published digits to 7.17e-124, i.e. within HER stated
uncertainty — we cannot verify further because that is all she published.

Timing: restriction 121.68 s (44.1%), other 103.83 s (37.6%), density 21.40 s,
Neumann 15.14 s, assembly 10.85 s (3.9%), resolvent SVD 3.28 s (1.2%).

## Two more corrections (Isaia)

1. NO R_s/R_w problem: in the E_rho setting L is compact and there is ONE
   functional space. I had reintroduced a distinction I had myself dismissed.

2. The weak->strong resolvent lift DOES apply — I was feeding it the wrong slot
   order. The degenerate analytic inequality is

       ||L f||_s <= 0 * ||f||_s + A * ||f||_{L^1}

   (the constant multiplies the AUXILIARY norm — that is what makes
   ||h||_s = ||L h||_s <= A ||h||_{L^1} = A non-circular). But
   `analytic_dfly_degenerate` returns (A, 0), because
   `invariant_measure_strong_norm_bound` reads first(). Fed to
   `strong_resolvent_lift` as (A, 0): a = 89.8 > |z| = 1, returns Inf. Fed as
   (0, A): R_s = 540.5775371749565, independent of n. Now used in E_cen.

### OPEN: slot-order convention clash in RIM

`analytic_dfly_degenerate` stores (A, 0) but MEANS (0, A) in the standard
||Lf||_s <= a||f||_s + b||f||_aux slots. Consumers reading the tuple at face
value — strong_resolvent_lift, norms_of_powers_dfly,
projection_defect_coefficients, distance_from_invariant — get the circular
inequality. strong_resolvent_lift fails loudly (Inf);
projection_defect_coefficients would silently return (2(||L||+A), 0), dropping
the only nonzero constant. Options: (1) store (0, A) and make
invariant_measure_strong_norm_bound read last() — mathematically honest, since
(A,0) currently asserts something false; or (2) keep (A,0) and give the analytic
bases their own methods. NOT changed — awaiting Isaia's decision.

## Density error: E_cen, from Joao's draft

`~/Dropbox/Lavoro/Students/Joao/Diffusion/First draft/Asymptotic-Variance.tex`,
eq. (centering_total). The density enters sigma^2 ONLY through the centering
(f_hat = f - pi(f) vs f_hat_N = f - pi_N(f), pi(f)-pi_N(f) = int f (h-h_N)):

  |sigma^2(f_hat) - sigma^2(f_hat_N)|
      <= (||h||_inf R_s(1,L) + 1/gamma_N) ||f||^2_{L2} ||h - h_N||_{L2}

That is why there was no such term in what I had transcribed: his Theorem
applied to f_hat_N presupposes exact centering. Now implemented.

Also fixed: the power iteration for h_N was capped at 400 steps, which at ~0.6
contraction per step reaches only ~1e-105 from a Float64 start (needs ~1100 at
800 bits). ||Q h_N - h_N|| was 4.71e-111; the missing E_cen meant nothing
flagged it, and the run reported a "bound" of 1.9e-134 for a value wrong at
1e-111. Caught only by comparing against Wormell — a good argument for keeping
that check in the script. Cap raised to 20000 with a convergence guard.

## Analytic resolvent lift: Gauss paper Prop A.7, in the E_rho -> L^2 framework

Isaia's corrections, after I got this wrong three times in a row:

1. There is NO slot-order bug. `analytic_dfly_degenerate` genuinely means
   (a, b) = (A, 0): its own derivation gives ||Lf||_{A_eta} <= G C_2 ||f||_{A_eta},
   a strong->strong CONTINUITY bound. My "swap to (0,A)" asserts
   ||Lf||_s <= A ||f||_{L^1}, i.e. that L smooths L^1 into the analytic class
   uniformly — FALSE for a deterministic map (an analytic f with ||f||_{L^1}=1
   concentrated on width eps has ||Lf||_{E_rho} >= ||Lf||_inf ~ 1/eps). It IS
   true with additive noise; that is exactly B_sigma in the noise script.
   Consequently `strong_resolvent_lift` returning Inf on the degenerate pair is
   CORRECT behaviour, and `projection_defect_coefficients` was correct too:
   c_s = 2(||L||_w + a) includes A, c_w = 2b = 0 rightly.

2. eps_K must be ||L - L_K|| in the WEAK norm (an s->w quantity), and c_s uses
   the L^2 -> L^2 bound of L — which is `bound_weak_norm_abstract`.

3. The lift is Prop A.7 of the Gauss paper (verbatim `strong_resolvent_lift`):

     |z| > a + b M_k delta_k  ==>  R_s(z,L) <= (b M_k E_{s->w} + 1)
                                              / (|z| - a - b M_k delta_k)

   The hypothesis IS satisfiable — just not with the degenerate pair. Use the
   NON-degenerate `analytic_dfly`, which splits the coefficient series at K:
   a(K) = C_2 2q^{K+1}/(1-q) can be pushed below 1 at the cost of
   b(K) = 2 D_mu sum_{k<=K} rho^k. Since b enters the NUMERATOR as b M E_{s->w},
   the smallest admissible K wins.

4. ||h||_inf from the BV (W^{3,1}) Lasota-Yorke, B_bv/(1-A_bv) = 0.2218, not
   from the analytic A = 89.83. 405x tighter AND it avoids the circular step
   ||h||_s = ||Lh||_s <= A||h||_s, which says nothing when A is a continuity
   constant.

Measured at rho = 5, n = 256, 800 bits:

  rho' = 5.328518415460194,  q = 0.9383471370752836,  C_2 = 2.8571428571428577
  analytic_dfly: K = 71, a = 0.9488184035566877, b = 1.0587911840678758e50
  b*M*delta = 7.631545545592402e-129   (must be < 1 - a = 0.05118)
  R_s(1,L) <= 1.287715082131402e52     <-- certificate on the ABSTRACT operator
  ||h||_inf <= 0.22178904050249107
  main term = 3.6168945437141054e-176   (was 1.465e-173 with ||h||_inf = 89.8)
  E_cen     = 7.540821405442391e-153
  CERTIFIED TOTAL = 7.540821405442391e-153      vs Wormell +-6e-124
  TOTAL wall clock 317.19 s, single thread

The bound is now E_cen-dominated, because R_s ~ 1.3e52 is lossy (b ~ rho^K sits
in the numerator). To push E_cen below the main term one needs
||h - h_N|| < 6.3e-228; it is currently 1.32e-203, and 800 bits allows ~1e-240,
so more power iterations would recover it.

OPEN / load-bearing: `analytic_dfly(::Erho, ...)`'s b carries
D_mu = ||L||_{L^1(mu)}, defaulted to 1 with an explicit warning in its own
docstring that this is a PLACEHOLDER. Now that b enters the certified R_s, that
default is an unproved input and must be established before the bound is
quotable.

## Power-of-two assert in the Chebyshev assembler

Added to `chebtransform`: the mirrored sequence has length 2(N-1) = 2n and the
certified FFT error estimate only holds for power-of-two lengths; previously
`interval_fft` merely warned once per column. Caught a pre-existing test running
k = 12, 24 (lengths 24, 48) in TestChebyshev's Gram-restriction testset — that
test had been silently non-rigorous. Changed to k = 16, 32.

## FINAL (2026-08-03): single-space certificate, E_cen no longer binds

Replaced the Appendix A weak-to-strong lift with the single-space route
(Gauss paper Section 2). Certified once at rho = 2.5, K = 32, double precision:

  eps_K = C_2 q^(K+1) = 0.01187,  R(1,L_K) = 2.39337 (l2 Bernstein),
  alpha = 0.02842,  R(1,L) <= 2.463375400905446

vs R_s = 1.3e52 from Appendix A — 52 orders better, and it drops the unproved
D_mu placeholder. The certificate is on L, so it is computed once and reused at
the production size; and since the resolvent acts on a CONSTANT in E_cen, and
||c||_{E_rho} = |c| for every rho, the certification radius need not match the
production radius (rho = 5).

Production run, rho = 5, n = 256, 800 bits, single thread:

  ||h||_inf  <= 0.22178904050249107     (BV Lasota-Yorke, not the analytic A)
  R(1,L)     <= 2.463375400905446
  main term   = 3.6168945437141054e-176
  E_cen       = 1.787801370763901e-203   <-- 27 orders BELOW the main term now
  TOTAL BOUND = 3.6168945437141054e-176
  wall clock  = 333.71 s

Was 7.541e-153 with the Appendix A R_s; E_cen no longer binds at all. vs
Wormell +-6e-124: 52 orders tighter, on one thread in 5.5 minutes against 9 h
on 15 hyper-threaded cores.

RIM commits pushed to origin/add-coarse-fine-resolvent:
  96779ca, 03306e1, c278149, 14684c1, 73067a2, d576909   (1024 tests green)

Handoff written to HANDOFF.md; note extended with a new Section 7 (9 pp).

## Fourier variants — merged 2026-10-13 from ~/Code/Diffusion-Experiments

The sections below were a second log file of the same name, in the non-repository
directory `~/Code/Diffusion-Experiments`, which made `wlog` report a conflict between
two sources on nighthawk. Their place in the day is not recorded, so they are appended
here rather than interleaved.
## Fourier variants (deterministic and with additive Gaussian noise)

Two new files, `Diffusion_Fourier.jl` and `Diffusion_Fourier_Noise.jl`, so the
same computation runs in all three settings. Fourier specifics: the basis IS
L2(dx)-orthonormal (Parseval, no Gram matrix), integral_covector = e_1 so the
mean-zero restriction is the plain submatrix, and products of functions are
CONVOLUTIONS of the coefficient vectors.

Gaussian noise is exactly diagonal in Fourier. On [0,1] with e^{2 pi i k x} the
wrapped Gaussian has rho_hat(k) = exp(-2 pi^2 sigma^2 k^2). (PlateauExperiment.jl
uses exp(-sigma^2 pi^2 k^2 / 2) because it works on [-1,1] with frequencies
pi*k — same object, different chart.) The noise gives a genuine degenerate
Lasota-Yorke with NO use of the map's expansion:

    ||L_sigma f||_{A_eta} <= B_sigma ||f||_{L^1},
    B_sigma = sum_k exp(-2 pi^2 sigma^2 k^2 + 2 pi eta |k|).

At sigma = 0.02, eta = 0.05, N = 256: |h_hat_N| = 3.5e-229, P_N = 6.4e-35,
||r~|| = 3.6e-12, sigma^2(Pi_N f) = 0.268794. Operator side is excellent.

### The observable, not the map, caps Fourier accuracy — and breaks the bound

f(x) = x^2 read on the CIRCLE jumps by 1 at 0, so f_hat_k = 1/(2 pi^2 k^2) +
i/(2 pi k) decays like 1/k and ||f||_{W^{3,1}(R/Z)} = INFINITY. The error
formula contains C_N ||f||_{W^{k,1}} and P_N ||f||_{W^{k,1}}, which I had
evaluated with ||f|| <= 1 — vacuous. The script printed +-2.2e-8 for a number
off by 1.3e-2. Both Fourier files now compute ||f - Pi_N f||_{L2} explicitly and
report sigma^2(Pi_N f), with the observable truncation stated as NOT covered.

Convergence sweep (deficit measured against the Chebyshev value 0.3601095):

|    K | sigma2(exact) | sigma2(fft) |  deficit | ratio |
|------|---------------|-------------|----------|-------|
|   32 |     0.3042656 |   0.3034614 | 5.584e-2 |     — |
|   64 |     0.3261054 |   0.3257562 | 3.400e-2 | 0.609 |
|  128 |     0.3378570 |   0.3375089 | 2.225e-2 | 0.654 |
|  256 |     0.3469089 |   0.3467287 | 1.320e-2 | 0.593 |
|  512 |     0.3523080 |   0.3522074 | 7.801e-3 | 0.591 |
| 1024 |     0.3554136 |   0.3553517 | 4.696e-3 | 0.602 |

- rate ~ K^{-0.74}, consistent with being driven by ||f - Pi_N f|| ~ K^{-1/2};
- Richardson on the last three points, WITHOUT assuming the Chebyshev value,
  extrapolates to 0.3596 vs Chebyshev 0.3601095 — agreement 5e-4 on a sequence
  still 4.7e-3 from its limit. Independent confirmation that both bases have
  the same limit and that 0.3601 is right;
- exact vs FFT-sampled coefficients differ by 8e-4 at K=32 and 6e-5 at K=1024,
  far below the truncation error, so the notebook's `fourier_coeffs` route is
  fine — aliasing was never the issue;
- reaching 1e-4 in Fourier would need K ~ 1.9e5 (3.7e5-square matrix).

Consequence for One-Model.ipynb: at its N = 1024 it computes ~0.3554, 1.3%
below the published [0.36, 0.36]. Not a bug in the notebook — a real limitation
of Fourier for a non-periodic observable — but the printed bound does not cover
that gap.

### Summary of the four scripts

| file                             | basis / norm             | sigma^2  | bound    | status          |
|----------------------------------|--------------------------|----------|----------|-----------------|
| Diffusion_Chebyshev.jl           | Chebyshev W^{3,1}, n=512 | 0.360110 | 1.49e-7  | certified       |
| Diffusion_Chebyshev_Bernstein.jl | Chebyshev E_2.5, n=128   | 0.360110 | 6.77e-11 | certified       |
| Diffusion_Fourier.jl             | Fourier W^{3,1}, N=256   | 0.346909 | —        | sigma^2(Pi_N f) |
| Diffusion_Fourier_Noise.jl       | Fourier A_0.05, N=256    | 0.268794 | —        | sigma^2(Pi_N f) |

RIM fixes committed as 03306e1 on add-coarse-fine-resolvent (1030/1030 tests).
