# =============================================================================
# Rigorous diffusion coefficient for the Lanford map, FOURIER basis.
#
# Script form of `One-Model.ipynb`, with the same corrections, so that the three
# bases can be compared on identical footing:
#
#   Diffusion_Chebyshev.jl            Chebyshev, W^{3,1}
#   Diffusion_Chebyshev_Bernstein.jl  Chebyshev, Bernstein ellipse E_rho
#   Diffusion_Fourier.jl              THIS FILE -- Fourier, W^{3,1}
#
# ---------------------------------------------------------------------------
# What to expect: the observable, not the map, limits the accuracy
# ---------------------------------------------------------------------------
# 
# `mod1_dynamic` makes T a map OF THE CIRCLE, and it is a smooth one: T(0) = 0
# and T(1^-) = 2 = 0 (mod 1), so T is C^inf and expanding on R/Z. Its invariant
# density h is therefore C^inf and periodic, and its Fourier coefficients decay
# faster than any power. That part is fine.
#
# The observable is what hurts. f(x) = x^2 is NOT periodic: as a function on the
# circle it jumps by 1 at x = 0. Its Fourier coefficients decay only like 1/k
#
#     hat f_k = 1/(2 pi^2 k^2) + i/(2 pi k),      hat f_0 = 1/3,
#
# so the i/(2 pi k) part dies at the rate 1/k and every quantity built from f --
# the Poisson right-hand side Pi_N(f_hat h), the residual, the pairing -- is
# limited by that, no matter how good the basis is for h. The Chebyshev runs do
# not pay this: on [0,1] with no periodicity imposed, x^2 is a POLYNOMIAL and is
# represented exactly by three coefficients.
#
# This is a property of the pair (basis, observable), not a defect of either
# script, and it is the reason the Fourier bound below is orders of magnitude
# worse than the Chebyshev ones at comparable cost.
#
# ---------------------------------------------------------------------------
# Fourier specifics
# ---------------------------------------------------------------------------
#
# * coefficients are stored in the FFT layout [0:N; -N:-1], length n = 2N+1;
# * the basis IS L^2(dx)-orthonormal, so Parseval gives <f,g> = dot(f,g) and
#   ||v||_{L2} = ||v||_2 -- no Gram matrix anywhere, unlike Chebyshev;
# * integral_covector = [1,0,...,0], so the mean-zero restriction is the plain
#   submatrix M[2:end,2:end];
# * the coefficients of a PRODUCT of functions are the CONVOLUTION of the
#   coefficient vectors (truncated to |k| <= N, which is exactly Pi_N), not
#   their elementwise product. The notebook originally used `hat_fN .* h_N`;
#   see `fourier_product` below.
#
# Requires `GenericSchur` so BallArithmetic's `GenericSchurExt` is active.
# =============================================================================

# --- run out of the box -------------------------------------------------
# Activate this directory's environment so the pinned Manifest is used no
# matter which project the caller had active. Without this the script runs
# against the global environment and the pinned versions are ignored.
using Pkg
Pkg.activate(@__DIR__)
Pkg.instantiate()
# ------------------------------------------------------------------------

using FFTW, GenericSchur, Symbolics
using RigorousInvariantMeasures
const RIM = RigorousInvariantMeasures
using BallArithmetic
using BallArithmetic: BallMatrix, BallVector, upper_bound_norm,
                      svd_bound_L2_opnorm_inverse
using IntervalArithmetic: interval, mid, sup, inf, radius
using LinearAlgebra
using Printf

say(args...) = (println(args...); flush(stdout))
section(s) = say("\n", "="^70, "\n", s, "\n", "="^70)

# =============================================================================
# Fourier helpers
# =============================================================================

# layout [0:N; -N:-1] of length n = 2N+1
freq(i, N) = i <= N + 1 ? i - 1 : i - (2N + 2)
pos(k, N) = k >= 0 ? k + 1 : k + 2N + 2

"""
    fourier_product(a, b)

Coefficients of the product of the two expansions, i.e. the convolution
`(fg)^_k = Σ_j f̂_j ĝ_{k-j}`, with frequencies outside `|k| ≤ N` dropped — that
truncation IS the projection `Π_N`.
"""
function fourier_product(a::AbstractVector, b::AbstractVector)
    n = length(a)
    @assert length(b) == n
    N = (n - 1) ÷ 2
    c = zeros(promote_type(eltype(a), eltype(b)), n)
    @inbounds for i = 1:n, j = 1:n
        k = freq(i, N) + freq(j, N)
        if -N <= k <= N
            c[pos(k, N)] += a[i] * b[j]
        end
    end
    return c
end

@doc raw"""
    monomial_coeffs(p, n)

EXACT Fourier coefficients of ``x \mapsto x^p`` on ``[0,1]``, from the
integration-by-parts recursion (``a = 2\pi i k``, ``k \neq 0``)

```math
c^{(p)}_k = -\frac1a + \frac{p}{a}\,c^{(p-1)}_k ,
\qquad c^{(p)}_0 = \frac1{p+1},
```

which starts from ``c^{(0)}_k = 0`` for `k ≠ 0`. For `p = 2` this gives
``c_k = 1/(2\pi^2k^2) + i/(2\pi k)`` and ``c_0 = 1/3``.

Using the exact formula rather than an FFT of samples avoids aliasing, which
matters here precisely because the coefficients decay so slowly.
"""
function monomial_coeffs(p::Integer, n::Integer)
    N = (n - 1) ÷ 2
    c = zeros(Complex{Float64}, n)
    for i = 1:n
        k = freq(i, N)
        if k == 0
            c[i] = 1 / (p + 1)
        else
            a = 2 * pi * im * k
            v = 0.0 + 0.0im            # c^{(0)}_k = 0
            for q = 1:p
                v = -1 / a + (q / a) * v
            end
            c[i] = v
        end
    end
    return c
end

# ∫₀¹ v dx is the k = 0 coefficient.
fourier_integral(c) = c[1]

@doc raw"""
    observable_tail_L2(p, N)

Rigorous upper bound on ``\|f - \Pi_N f\|_{L^2}`` for ``f(x) = x^p`` viewed as a
function on the CIRCLE, from the exact coefficients and
``\sum_{k>N}k^{-2}\le 1/N``, ``\sum_{k>N}k^{-4}\le 1/(3N^3)``.

For `p = 2`, ``|\hat f_k|^2 = 1/(4\pi^4k^4) + 1/(4\pi^2k^2)``, so the tail is
``\approx 1/(2\pi^2 N)`` — decaying only like ``1/\sqrt N``.
"""
function observable_tail_L2(p::Integer, N::Integer)
    @assert p == 2 "closed form implemented for x^2 only"
    t = 2 * (1 / (4 * pi^4 * 3 * N^3) + 1 / (4 * pi^2 * N))
    return sqrt(t)
end



# =============================================================================
# 1. The dynamic and the basis
# =============================================================================

section("1. Dynamic and basis")

D = mod1_dynamic(x -> 2 * x + 0.5 * x * (1 - x))

const NU = 3          # regularity ν of the strong norm W^{ν,1}
K_FREQ = 256          # highest frequency N
N_PTS = 4 * K_FREQ    # quadrature points for the assembler

B = FourierAnalytic(K_FREQ, N_PTS, W{NU,1})
n = length(B)         # = 2*K_FREQ + 1

say("T(x) = 2x + 0.5x(1-x) mod 1")
say("basis        : ", B)
say("frequencies  : |k| <= ", K_FREQ, "   (n = ", n, " coefficients)")
say("strong norm  : ", strong_norm(B), "   weak: ", weak_norm(B),
    "   aux: ", aux_norm(B))

# =============================================================================
# 2. Lasota–Yorke / DFLY coefficients
# =============================================================================

section("2. DFLY coefficients in W^{3,1}")

A, BB = dfly(W{NU,1}, L1, D)
norm_infty_h = BB / (1 - A)

@printf("A = %.10f\nB = %.10f\n||h||_inf <= B/(1-A) = %.10f\n", A, BB, norm_infty_h)

# =============================================================================
# 3. Assemble
# =============================================================================

section("3. Assembling the discretized transfer operator")

t = @elapsed Q = DiscretizedOperator(B, D)
say("assembled in ", round(t, digits = 2), " s   (", typeof(Q).name.name, ")")

t = @elapsed normQ = opnormbound(B, weak_norm(B), Q)
say("||Q||_{L2} = ", normQ, "   (", round(t, digits = 2), " s)")

# =============================================================================
# 4. Mean-zero restriction and the spectral gap
# =============================================================================

section("4. Mean-zero restriction, spectral gap")

# Fourier is orthonormal and integral_covector = e₁, so the restriction to the
# mean-zero subspace is literally the trailing submatrix, and ℓ² = L²(dx).
bQ = BallMatrix(Q.L)
bQ0 = bQ[2:end, 2:end]

t = @elapsed inv_gamma_N = svd_bound_L2_opnorm_inverse(bQ0 - 1 * I)
say("1/gamma_N = ||(I - Q_N)^{-1}||_{L2, U_N^0} <= ", inv_gamma_N,
    "   (", round(t, digits = 2), " s)")

# =============================================================================
# 5. Norms of the powers on the mean-zero subspace
# =============================================================================

section("5. Norms of powers on the mean-zero subspace")

M_DIRECT = 60
M_EXTEND = 400

t = @elapsed norms_raw = norms_of_powers(bQ0, L2, M_DIRECT)
say(M_DIRECT, " powers of the restricted block in ", round(t, digits = 2), " s")
for k in (1, 2, 5, 10, 20, 40, M_DIRECT)
    @printf("   ||Q^%d|_{U_N^0}||_{L2} = %.6e\n", k, norms_raw[k])
end
norms = refine_norms_of_powers(norms_raw, M_EXTEND)
say("extended to ", M_EXTEND, " terms; last = ", last(norms))

# =============================================================================
# 6. Invariant density
# =============================================================================

section("6. Invariant density")

t = @elapsed h_N = invariant_vector(B, Q)
say("invariant_vector: ", round(t, digits = 2), " s")

# As in the Chebyshev scripts: the bound is in the WEAK norm, here L²(dx).
t = @elapsed err_h = distance_from_invariant(B, D, Q, h_N, norms)
say("||h - h_N||_{L2(dx)} <= ", err_h, "   (", round(t, digits = 2), " s)")
say("mass check: ∫h_N dx = ", fourier_integral(h_N))
say("decay of ĥ: |ĥ_1| = ", abs(h_N[2]), "   |ĥ_N| = ", abs(h_N[K_FREQ+1]))

# =============================================================================
# 7. The observable
# =============================================================================

section("7. Observable f(x) = x^2")

fN = monomial_coeffs(2, n)
f2N = monomial_coeffs(4, n)
say("f̂_0 = ", fN[1], "   (exact 1/3 = ", 1 / 3, ")")
say("f̂_1 = ", fN[2], "   (exact ", 1 / (2 * pi^2) + im / (2 * pi), ")")
say("|f̂_N| = ", abs(fN[K_FREQ+1]),
    "   -- decays like 1/k: the periodic discontinuity of x^2 at 0")

m = dot(fN, h_N)                  # ∫ f h dx = Σ conj(f̂) ĥ  (Parseval)
say("m = ∫ f h_N dx = ", m)

hat_f = copy(fN)
hat_f[1] -= m
say("∫ f̂ h_N dx = ", dot(hat_f, h_N), "  (should be ~0)")

# f̂² = f² - 2m f + m², built from the EXACT coefficients of x^4 and x^2 rather
# than by convolving the truncated f̂ with itself — one less truncation, which
# matters when the coefficients decay like 1/k.
hat_f2 = f2N .- 2 * m .* fN
hat_f2[1] += m^2

# =============================================================================
# 8. Poisson equation
# =============================================================================

section("8. Discrete Poisson equation")

rhs = fourier_product(hat_f, h_N)     # Π_N(f̂ h_N): convolution, truncated
w = BallVector(rhs[2:end])            # drop the mean component

# Float64 candidate, certified a posteriori by the residual (see the Chebyshev
# scripts: iterating in ball arithmetic would bake ~one matmul of radius per
# step into ũ and hence into ‖r̃‖).
Qc = bQ0.c
uc = zeros(Complex{Float64}, n - 1)
vc = copy(w.c)
niter = 0
for i = 0:5000
    global uc, vc, niter
    uc = uc + vc
    vc = Qc * vc
    niter = i
    if norm(vc, 2) <= eps(Float64) * max(1.0, norm(uc, 2))
        break
    end
end
say("Neumann series converged in ", niter, " iterations; ",
    "final term norm = ", norm(vc, 2))

tilde_u = BallVector(uc, zeros(n - 1))
tilde_r = tilde_u - bQ0 * tilde_u - w
norm_tilde_r = upper_bound_norm(tilde_r, 2.0)
say("||r̃||_{L2(dx)} = ", norm_tilde_r)

# =============================================================================
# 9. The diffusion coefficient
# =============================================================================

section("9. Diffusion coefficient")

int_hat_f_u = dot(BallVector(hat_f[2:end]), tilde_u)
int_hat_f2_h = dot(hat_f2, h_N)

sigma2 = 2 * int_hat_f_u - int_hat_f2_h

say("∫ f̂ ũ dx   = ", int_hat_f_u)
say("∫ f̂² h dx  = ", int_hat_f2_h)
say("sigma^2 ≈  ", sigma2)

# =============================================================================
# 10. Error bound
# =============================================================================

section("10. Error bound")

P_N = RIM.weak_projection_error(B)
say("projection error P_N = ", P_N)

CN = 4 * P_N * (max(1, A) + BB + 1) * inv_gamma_N
say("C_N = ", CN)

error_diffusion = norm_infty_h * inv_gamma_N * (CN + norm_tilde_r + P_N)
say("error bound = ", error_diffusion)



# ---------------------------------------------------------------------------
# The observable truncation, which the formula above does NOT cover
# ---------------------------------------------------------------------------
#
# Everything above bounds the error of the DISCRETIZATION for a fixed
# observable. It contains the terms C_N/N^{k-1/2} ||f||_{W^{k,1}} and
# P_N ||f||_{W^{k,1}}, and we evaluated them with ||f||_{W^{k,1}} <= 1.
#
# That is FALSE here. f(x) = x^2 read on the circle jumps by 1 at x = 0, so its
# periodic extension is not even in W^{1,1}: ||f||_{W^{3,1}} = infinity and both
# terms are vacuous. The honest statement is that we have computed sigma^2 of
# the TRUNCATED observable Pi_N f, and that
#
#     ||f - Pi_N f||_{L2} = ( sum_{|k|>N} |f_hat_k|^2 )^{1/2} ~ 1/sqrt(2 pi^2 N)
#
# which is 1.4e-2 at N = 256 -- SIX ORDERS OF MAGNITUDE above the bound printed
# above, and decaying only like 1/sqrt(N).
#
# This is visible in the answer: the Chebyshev runs, in which x^2 is a
# polynomial represented exactly by three coefficients and no such truncation
# occurs, give sigma^2 = 0.360110; this file gives 0.346909, short by 1.32e-2 --
# the size of the observable tail.
#
# So: the number below is certified as sigma^2(Pi_N f), not as sigma^2(f).
# Certifying sigma^2(f) in a Fourier basis needs an extra argument bounding the
# sensitivity of sigma^2 to a perturbation of the observable; the practical fix
# is to use a Chebyshev basis, where a polynomial observable is exact.

obs_tail = observable_tail_L2(2, K_FREQ)
say("")
say("||f - Pi_N f||_{L2} = ", obs_tail,
    "   <-- NOT covered by the bound above")

section("Result")
say("sigma^2(Pi_N f) = ", sigma2, " ± ", error_diffusion)
say("observable truncation ||f - Pi_N f||_{L2} = ", obs_tail,
    "  (uncertified contribution to sigma^2(f))")
say("reference (Bahsoun-Galatolo-Nisoli-Niu): [0.36, 0.36]")
