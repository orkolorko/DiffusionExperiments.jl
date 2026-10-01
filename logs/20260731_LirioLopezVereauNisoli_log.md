# 2026-07-31

## Chebyshev L² norm methods: `_to_interval` bug

`normbound`/`opnormbound` for `Chebyshev`+`L2` (appended to
`src/Basis/NewChebyshev.jl`) called `_to_interval`, which is defined only in
`ext/FFTWExt/Fourier.jl` and is therefore invisible from `src/`. Replaced by the
src-level `as_interval` (`src/PwDynamic.jl:103`), identical semantics.

Verification (`Chebyshev(16,3)`, n=17), all exact to the last ulp:

| quantity | computed | exact |
|---|---|---|
| `‖1‖_{L²}` | 1.0 | 1 |
| `‖x‖_{L²}` | 0.5773502691896258 | 0.5773502691896258 |
| `‖x²‖_{L²}` | 0.44721359549995804 | 0.4472135954999579 |
| `‖I‖_op` | 1.0000000000001175 | 1 |

Gram conditioning is benign: `cond(G_L) = 6.2, 11.3, 21.4, 41.8` for
`n = 5, 9, 17, 33` (linear in n); `verified_cholesky` radii ~1e-14.

## Sharp L² operator norms via the verified SVD

Diagnosing a 42% overestimate in the Chebyshev operator norm showed the gap was
entirely in BallArithmetic's `upper_bound_L2_opnorm` =
`min(Collatz, √(‖·‖₁‖·‖_∞))`, not in the Gram conjugation (ball midpoint was
correct to the last digit, radii 2.3e-13).

Switched `opnormbound(::Type{L2}, ::AbstractMatrix)` (`src/NormBounds.jl`, the
generic method used by Fourier and everything else) to prefer
`svd_bound_L2_opnorm`, keeping `min` with the cheap bound and a `try` fallback,
so the result can only improve. `_l2_opnorm_ball` is the single implementation;
the Chebyshev method reuses it after the Cholesky conjugation.

Random matrices — SVD bound sharp to ~1e-8 relative, 1–5 ms:

| n | reference | cheap bound | SVD bound |
|---|---|---|---|
| 17 | 15.5217 | 22.0621 (1.42×) | 15.521733 |
| 33 | 30.5737 | 42.5701 (1.39×) | 30.573712 |
| 65 | 48.1202 | 83.3303 (1.73×) | 48.120221 |

On the actual Lanford operator the effect is larger, because the cheap bound
grows like √n while the true norm is flat:

| basis | cheap | SVD | gain |
|---|---|---|---|
| Fourier k=32 (n=65) | 2.53591 | 1.065136 | 2.38× |
| Fourier k=64 (n=129) | 3.498686 | 1.068803 | 3.27× |
| Fourier k=128 (n=257) | 4.847395 | 1.070842 | 4.53× |

`normQ` enters `norms_of_powers` both as the trivial bound `normQ^k` and as the
error-propagation multiplier, so this feeds straight into γ_N.

Caveat: `svdbox` needs `GenericSchur` loaded for BigFloat (BallArithmetic's
`GenericSchurExt`). Verified BigFloat sharp (ratio 1.0) at n=12, 40 with it
loaded; without it the `try` falls back to the cheap bound, still a valid upper
bound. `GenericSchur` is *not* a dependency of RIM — notebooks wanting the sharp
extended-precision bound must load it themselves.

Full suite: 1030/1030 passing, 3m14s.

## Note

Added Remark 5.5 (`rem:noW`) to `analytic_norms_note.tex`: `(W₁,W₂)` and the
reverse constants `α₁,α₂` of GMNP Def. 2.7 are recorded so the definition is
verified item by item, but are never used — the ℓ¹/ℓ^∞ detour loses a factor
√n, and we bound the powers directly in L² (exact for Fourier by Parseval;
`‖M‖_{L²(dx)} = ‖Λ M Λ⁻¹‖₂` with `G_L = ΛᵀΛ` for Chebyshev, paying the Gram
penalty once instead of twice). Compiles clean, 8 pages.
