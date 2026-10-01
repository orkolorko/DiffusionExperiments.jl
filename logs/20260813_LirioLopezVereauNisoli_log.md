
## The scripts now run from released packages

`BallArithmetic` 0.3.0 and `RigorousInvariantMeasures` 0.3.0 are both in the
General registry, so `Manifest.toml` no longer pins

    path = "/home/isaia/Code/BallArithmetic.jl/"
    path = "/home/isaia/Code/RigorousInvariantMeasures.jl/"

Zero `path =` entries remain. The Manifest was regenerated from `Project.toml`
alone, with no Manifest present, so there was no way for resolution to fall
back to a local checkout — whatever it found, it found in the registry. Old
Manifest kept as `Manifest.toml.bak-20260813`.

Added `README.md` with run instructions.

### The norm step — why it used to get stuck

The blocker was never the scripts. `opnormbound(L2, A)` estimated the operator
norm with the Collatz/Hölder bound `sqrt(||A||_1 ||A||_inf)` alone, which
overestimates badly at these sizes: the interval enclosures inflated faster
than the certified contraction improved, so `||Q^n||` never got below 1 while
the bound was still meaningful.

RIM 0.3 takes the `min` of that cheap bound and `svd_bound_L2_opnorm` from
BallArithmetic's verified SVD. In `Diffusion_Fourier.jl`:

    ||Q^1  |_{U_N^0}||_{L2} = 1.071717e+00
    ||Q^2  |_{U_N^0}||_{L2} = 1.109257e+00
    ||Q^5  |_{U_N^0}||_{L2} = 1.109142e+00
    ||Q^10 |_{U_N^0}||_{L2} = 3.453876e-01   <- certified below 1
    ||Q^20 |_{U_N^0}||_{L2} = 1.042336e+06   <- inflation dominates
    ||Q^40 |_{U_N^0}||_{L2} = 8.547713e+21

The contraction is caught at n = 10, well before the explosion, then extended
geometrically to 400 terms (last = 1.18e-23). Neumann converged in 70
iterations, `||r~||_{L2(dx)} = 2.03e-11`, `1/gamma_N <= 6.87`.

`GenericSchur` is in `Project.toml` so the sharp bound is available in
extended precision — that is what the BigFloat variant needs.

### Verified run, all five scripts

Julia 1.12.5, 16 threads, all exit 0.

| file                                        | basis / norm               | sigma^2            | bound    | time |
|---------------------------------------------|----------------------------|--------------------|----------|------|
| Diffusion_Chebyshev.jl                       | Chebyshev W^{3,1}, n=513   | 0.360110           | 1.49e-7  | 66 s |
| Diffusion_Chebyshev_Bernstein.jl             | Chebyshev E_2.5, n=129     | 0.360110           | 6.77e-11 | 33 s |
| Diffusion_Chebyshev_Bernstein_BigFloat.jl    | as above, extended prec.   | 0.3601094861991607 | 1.91e-48 | 62 s |
| Diffusion_Fourier.jl                         | Fourier W^{3,1}, N=256     | 0.346909           | —        | 88 s |
| Diffusion_Fourier_Noise.jl                   | Fourier A_0.05, N=256      | 0.268794           | —        | 57 s |

The two Fourier entries still report `sigma^2(Pi_N f)`, with the observable
truncation not covered — unchanged from the 2026-08-01 analysis, and expected:
nothing in this release touches that, it is a property of `f(x) = x^2` on the
circle.

The BigFloat variant cross-checks the W^{3,1} and Bernstein routes against each
other and reports `agreement: WITHIN our error bound`. It also shows the
analytic norm is the weaker of the two here: `||h||_inf <= 0.2218` from the
degenerate W^{3,1} DFLY against 21.24 from the analytic norm.

### Release notes

- BallArithmetic 0.3.0 — breaking: `miyajima_vbd_njd` and its O(n^4) NJD path
  removed, replaced by O(n^3) `schur_newton_vbd`. Adds the verified SVD, the
  Miyajima 2010 Thm 1 GEV beta bound (the old one was not rigorous), and fixes
  `fft` on complex `BallVector`/`BallMatrix`.
- RigorousInvariantMeasures 0.3.0 — breaking: Fourier/Chebyshev assembly moved
  into `FFTWExt` (`using FFTW` now required for `assemble`); the rigorous FFT
  bound now comes from BallArithmetic's Brisebarre-Muller-Picot bound rather
  than an in-package estimate; Chebyshev transform lengths must be powers of
  two; requires BallArithmetic 0.3 and Julia 1.10.
