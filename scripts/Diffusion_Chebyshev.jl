

# =============================================================================
# Rigorous diffusion coefficient for the Lanford map, in the Chebyshev basis.
#
# Companion to `One-Model.ipynb`, which does the same computation in the Fourier
# basis. The observable is f(x) = x², the map is T(x) = 2x + 0.5x(1-x) mod 1,
# and the target is
#
#     σ²(f) = 2∫f̂ũ dx - ∫f̂²h dx ,     f̂ = f - ∫f dμ ,
#
# with ũ the solution of the discrete Poisson equation (I - Q_N)ũ = Π_N(f̂ h_N)
# on the mean-zero subspace.
#
# Reference value (Bahsoun, Galatolo, Nisoli, Niu, *Rigorous approximation of
# diffusion coefficients for expanding maps*): σ² ∈ [0.36, 0.36].
#
# ---------------------------------------------------------------------------
# What differs from the Fourier notebook, and why
# ---------------------------------------------------------------------------
#
# 1. The Chebyshev basis is NOT L²(dx)-orthonormal, so Parseval is unavailable:
#    `dot(a, b)` is not ∫ab dx. Everywhere the notebook uses `dot`, we use
#    either the Lebesgue Gram matrix G (via the Cholesky coordinates below) or
#    an exact polynomial product followed by the integral covector.
#
# 0. The norms of the powers on the mean-zero subspace come from the
#    single-space route of the Gauss-map paper — validated linear algebra on the
#    restricted block, no basis constants and no coarse grid — rather than from
#    the DFLY coarse-fine strategy of the notebook. Coarse-fine is cheaper (the
#    matrices are smaller) but pays for it with the Lasota-Yorke constants of
#    the transfer step; at this size the fine matrix is affordable directly.
#
# 2. The mean-zero restriction is not `M[2:end, 2:end]`. With G = U*U (Cholesky)
#    the change of variables y = Uc turns the mean-zero subspace {∫f dx = 0}
#    into {y₁ = 0} and makes the L² inner product the plain dot product:
#
#        ⟨a, b⟩_{L²(dx)} = aᵀGb = (Ua)·(Ub) ,    ‖a‖_{L²(dx)} = ‖Ua‖₂ .
#
#    In these coordinates Ã = UQU⁻¹ has first row exactly e₁ᵀ, the restriction
#    IS the submatrix Ã[2:end, 2:end], and ℓ² bounds on it are exactly L²(dx)
#    bounds — no condition-number penalty. `gram_restrict_to_average_zero`
#    does this. So: we work in y-coordinates and the rest of the script reads
#    just like the Fourier one.
#
# 3. Products of functions. In the Chebyshev basis the coefficients of a
#    product are given exactly by T_iT_j = (T_{i+j} + T_{|i-j|})/2, implemented
#    below as `cheb_product`. NOTE: the Fourier notebook computes `f̂ h` as the
#    ELEMENTWISE product `hat_fN .* h_N` of the two coefficient vectors. That is
#    not the coefficient vector of the product function (in the Fourier basis it
#    would be the convolution), and the same applies to `fN_2[1] += m² - 2m`,
#    which adds a constant where -2m·f(x) is needed. Both are done exactly here.
#
# 4. Projection error. The `K = √2/((2π)^k √(2k-1))` of the notebook is the
#    Fourier tail constant. Its Chebyshev counterpart is Nisoli & Taylor-Crush
#    Thm. 3.13 (from Trefethen, ATAP Thm. 7.1),
#
#        ‖f - π_n f‖_∞ ≤ 2V / (π ν n(n-1)⋯(n+1-ν))   on the W^{ν,1} unit ball,
#
#    already implemented as `weak_projection_error(B)`. We use the basis API
#    rather than a hard-coded constant, so it stays correct if the basis or the
#    regularity ν changes.
#
# Requires `GenericSchur` so that BallArithmetic's `GenericSchurExt` is active
# (the verified SVD is what makes the L² operator norms sharp).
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
# Chebyshev helpers
# =============================================================================

"""
    cheb_product(a, b)

Coefficients of the product of the two Chebyshev expansions `a`, `b` on the
`T_k` basis, from `T_iT_j = (T_{i+j} + T_{|i-j|})/2`. Exact: the result has
length `length(a) + length(b) - 1`, the true degree of the product.
"""
function cheb_product(a::AbstractVector{S}, b::AbstractVector{T}) where {S,T}
    na, nb = length(a), length(b)
    c = zeros(promote_type(S, T), na + nb - 1)
    @inbounds for i = 0:na-1, j = 0:nb-1
        t = (a[i+1] * b[j+1]) / 2
        c[i+j+1] += t
        c[abs(i - j)+1] += t
    end
    return c
end

"""
    cheb_integral_covector(n, T = Float64)

The row vector `v` with `v ⋅ c = ∫₀¹ Σ c_k T_k(2x-1) dx`. Same formula as
`integral_covector(::Chebyshev)`, but for an arbitrary length, so it can be
applied to the (longer) coefficient vectors coming out of `cheb_product`.
`∫₀¹T_k(2x-1)dx = 0` for odd `k` and `1/(1-k²)` for even `k`.
"""
cheb_integral_covector(n::Integer, ::Type{T} = Float64) where {T} =
    [interval(T, 1); interval(T, 0);
     [interval(T, 0.5) * interval(T, (-1)^k + 1) / interval(T, 1 - k^2) for k = 2:n-1]]

cheb_integral(c) = sum(cheb_integral_covector(length(c)) .* c)

"""
    cheb_eval(c, x)

Evaluate `Σ c_k T_k(2x-1)` at `x ∈ [0,1]` by the Clenshaw recurrence.
"""
function cheb_eval(c::AbstractVector, x::Real)
    t = 2 * x - 1
    b1 = b2 = zero(float(eltype(c)) |> real)
    @inbounds for k = length(c):-1:2
        b1, b2 = 2 * t * b1 - b2 + c[k], b1
    end
    return t * b1 - b2 + c[1]
end

"""
Chebyshev coefficients of `x ↦ x^p` on `[0,1]`, exact in floating point for
small `p`. Obtained from `x = (1 + T₁(t))/2` and `cheb_product`.
"""
function cheb_monomial(p::Integer, n::Integer)
    c = [1.0]                       # the constant 1
    x = [0.5, 0.5]                  # x = (T₀ + T₁)/2
    for _ = 1:p
        c = cheb_product(c, x)
    end
    out = zeros(n)
    out[1:min(n, length(c))] .= c[1:min(n, length(c))]
    return out
end

# =============================================================================
# 1. The dynamic and the bases
# =============================================================================

section("1. Dynamic and bases")

D = mod1_dynamic(x -> 2 * x + 0.5 * x * (1 - x))

const NU = 3                     # regularity ν of the strong norm W^{ν,1}
n_fine = 512

B_fine = Chebyshev(n_fine, NU)
N = length(B_fine)               # = n_fine + 1, the number of coefficients

say("T(x) = 2x + 0.5x(1-x) mod 1")
say("basis        : ", B_fine, "   (N = ", N, " coefficients)")
say("strong norm  : ", strong_norm(B_fine), "   weak: ", weak_norm(B_fine),
    "   aux: ", aux_norm(B_fine))

# =============================================================================
# 2. Lasota–Yorke / DFLY coefficients
# =============================================================================

section("2. DFLY coefficients in W^{3,1}")

A, BB = dfly(W{NU,1}, L1, D)
norm_infty_h = BB / (1 - A)      # ‖h‖_∞ ≤ B/(1-A)

@printf("A = %.10f\nB = %.10f\n||h||_inf <= B/(1-A) = %.10f\n", A, BB, norm_infty_h)

# =============================================================================
# 3. Assemble the discretized transfer operators
# =============================================================================

section("3. Assembling the discretized transfer operator")

t = @elapsed Q_fine = DiscretizedOperator(B_fine, D)
say("assembled in ", round(t, digits = 2), " s   (", typeof(Q_fine).name.name, ")")

t = @elapsed normQ_fine = opnormbound(B_fine, weak_norm(B_fine), Q_fine)
say("||Q||_{L2} = ", normQ_fine, "   (", round(t, digits = 2), " s)")

# =============================================================================
# 4. Gram coordinates and the mean-zero restriction
# =============================================================================

section("4. Gram coordinates, mean-zero restriction, spectral gap")

# G = U*U, y = Uc.  In y-coordinates the L² inner product is the dot product
# and the mean-zero subspace is {y₁ = 0}.
t = @elapsed U, Uinv = RIM._cheb_gram_factor(N, Float64)
say("Cholesky factor of the Lebesgue Gram matrix: ", round(t, digits = 2), " s")

to_y(c) = BallMatrix(U) * BallVector([RIM.as_interval(Float64, x) for x in c])
from_y(y) = BallMatrix(Uinv) * y

bQN = BallMatrix(Q_fine.L)
t = @elapsed bQN0, chol = RIM.gram_restrict_to_average_zero(B_fine, bQN)
say("mean-zero restriction: ", round(t, digits = 2), " s, block ", size(bQN0),
    ", Cholesky residual ", chol.residual_norm)

# 1/γ_N : the L²(dx) resolvent bound on the mean-zero subspace at z = 1.
t = @elapsed inv_gamma_N = svd_bound_L2_opnorm_inverse(bQN0 - 1 * I)
say("1/gamma_N = ||(I - Q_N)^{-1}||_{L2, U_N^0} <= ", inv_gamma_N,
    "   (", round(t, digits = 2), " s)")

# =============================================================================
# 5. Norms of the powers on the mean-zero subspace
# =============================================================================
#
# Single-space route, as in Nisoli, *Certified spectral approximation of
# transfer operators and the Gauss map*, arXiv:2602.19435: measure the powers of
# the restricted block directly with validated linear algebra. In the Gram
# coordinates ℓ² IS L²(dx), so `norms_of_powers(::BallMatrix, L2, m)` returns
# ‖Q_N^k|_{U_N^0}‖_{L²(dx)} with no basis-dependent constants entering at all.
#
# The DFLY coarse–fine strategy used by the Fourier notebook is the cheaper
# alternative — the matrices are smaller — but it pays for that with the
# Lasota–Yorke constants of the transfer step, so its bounds are strictly
# worse. Here we can afford the fine matrix directly, so we do that. (If the
# coarse route is ever wanted: `powernormbounds(B_coarse, D; Q = Q_coarse)`,
# then `finepowernormbounds(B_coarse, B_fine, D, …)` — note the signature is
# (coarse, fine, …); the notebook passes `B_fine` in both slots while feeding it
# norms computed on the coarse basis, which makes the two-grid estimate
# inconsistent, then masks it with the `min` against the trivial/DFLY norms.)

section("5. Norms of powers on the mean-zero subspace")

M_DIRECT = 60          # powers computed by explicit matrix multiplication
M_EXTEND = 400         # then extended by submultiplicativity

t = @elapsed norms_raw = norms_of_powers(bQN0, L2, M_DIRECT)
say(M_DIRECT, " powers of the restricted block in ", round(t, digits = 2), " s")
for k in (1, 2, 5, 10, 20, 40, M_DIRECT)
    @printf("   ||Q^%d|_{U_N^0}||_{L2} = %.6e\n", k, norms_raw[k])
end
norms_fine = refine_norms_of_powers(norms_raw, M_EXTEND)
say("extended to ", M_EXTEND, " terms; last = ", last(norms_fine))

# =============================================================================
# 6. Invariant density
# =============================================================================

section("6. Invariant density")

t = @elapsed h_N = invariant_vector(B_fine, Q_fine)
say("invariant_vector: ", round(t, digits = 2), " s")

# `distance_from_invariant` works throughout in `weak_norm(B)` — the residual
# ε₁, the norm of w, the projection error K_h and the `norms` are all weak-norm
# quantities — so the bound it returns is in the weak norm. Here that is
# L²(dx), NOT L¹: the "L¹ error" phrasing usual in this package comes from the
# Ulam basis, whose weak norm happens to be L¹.
t = @elapsed err_h = distance_from_invariant(B_fine, D, Q_fine, h_N, norms_fine)
say("||h - h_N||_{L2(dx)} <= ", err_h, "   (", round(t, digits = 2), " s)")
say("mass check: ∫h_N dx = ", cheb_integral(h_N))

# =============================================================================
# 7. The observable
# =============================================================================

section("7. Observable f(x) = x^2")

fN = cheb_monomial(2, N)         # exact: [3/8, 1/2, 1/8, 0, ...]
say("Chebyshev coefficients of x^2: ", fN[1:3], " (rest 0: ",
    all(iszero, fN[4:end]), ")")

# ∫ f h_N dx, exactly: multiply the polynomials, then integrate.
m = cheb_integral(cheb_product(fN, h_N))
say("m = ∫ f h_N dx = ", m)

# f̂ = f - m
hat_f = copy(fN)
hat_f[1] -= mid(m)
say("∫ f̂ h_N dx = ", cheb_integral(cheb_product(hat_f, h_N)), "  (should be ~0)")

# =============================================================================
# 8. Poisson equation (I - Q_N) ũ = Π_N(f̂ h_N) on the mean-zero subspace
# =============================================================================

section("8. Discrete Poisson equation")

rhs_full = cheb_product(hat_f, h_N)          # exact product, degree 2N-2
rhs = rhs_full[1:N]                          # Π_N
say("truncated tail of f̂ h_N: ", maximum(abs.(mid.(rhs_full[N+1:end]))))

w_y = to_y(rhs)
w = BallVector(w_y.c[2:end], w_y.r[2:end])   # drop the mean component

# The candidate ũ is just that — a candidate. Its accuracy is certified a
# posteriori by the residual, so it need only be computed in Float64: running
# the Neumann series in ball arithmetic instead would accumulate one matmul's
# rounding radius per iteration into ũ (≈5.7e-6 after 69 steps here) and then
# feed that straight into ‖r̃‖, inflating the final bound by four orders of
# magnitude for nothing.
Qc = bQN0.c                       # midpoint matrix
uc = zeros(N - 1)
vc = copy(w.c)
niter = 0
for i = 0:2000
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

# ũ as an exact (zero-radius) ball vector, then ONE rigorous evaluation of
# r̃ = (I - Q_N)ũ - Π_N(f̂h). In y-coordinates ‖·‖_{L²(dx)} = ‖·‖₂.
tilde_u = BallVector(uc, zeros(N - 1))
tilde_r = tilde_u - bQN0 * tilde_u - w
norm_tilde_r = upper_bound_norm(tilde_r, 2.0)
say("||r̃||_{L2(dx)} = ", norm_tilde_r)

# =============================================================================
# 9. The diffusion coefficient
# =============================================================================

section("9. Diffusion coefficient")

# ⟨f̂, ũ⟩_{L²(dx)} = (U f̂)·(U ũ), and (U f̂)₁ multiplies ũ's zero mean component.
hat_f_y = to_y(hat_f)
hat_f_y0 = BallVector(hat_f_y.c[2:end], hat_f_y.r[2:end])
int_hat_f_u = sum(hat_f_y0 .* tilde_u)

# ∫ f̂² h dx, exactly.
hat_f2 = cheb_product(hat_f, hat_f)
int_hat_f2_h = cheb_integral(cheb_product(hat_f2, h_N))

# `int_hat_f_u` comes out of ball arithmetic and `int_hat_f2_h` out of interval
# arithmetic; convert the ball to an interval before combining them.
sigma2 = 2 * interval(int_hat_f_u) - int_hat_f2_h

say("∫ f̂ ũ dx   = ", int_hat_f_u)
say("∫ f̂² h dx  = ", int_hat_f2_h)
say("sigma^2 ≈  ", sigma2)

# =============================================================================
# 10. Rigorous error bound
# =============================================================================

section("10. Error bound")

# Chebyshev projection error on the W^{ν,1} unit ball (Nisoli & Taylor-Crush
# Thm. 3.13). This replaces the Fourier K/N^{k-1/2}.
P_N = RIM.weak_projection_error(B_fine)
say("projection error P_N = ", P_N)

# C := 4 P_N (‖L‖_{W^{ν,1}→W^{ν,1}} + 1) R_s(1, L), with the Lasota–Yorke
# bound ‖L‖ ≤ max(1, A) + B.
R_s = inv_gamma_N
CN = 4 * P_N * (max(1, A) + BB + 1) * R_s
say("C_N = ", CN)

# |σ²(f) - ⟨ũ,f⟩| ≤ ‖h‖_∞ ‖f‖_{L²} / γ_N · (C + ‖r̃‖ + P_N),  ‖f‖ ≤ 1.
error_diffusion = norm_infty_h * inv_gamma_N * (CN + norm_tilde_r + P_N)
say("error bound = ", error_diffusion)

section("Result")
say("sigma^2 = ", sigma2, " ± ", error_diffusion)
say("reference (Bahsoun-Galatolo-Nisoli-Niu): [0.36, 0.36]")
