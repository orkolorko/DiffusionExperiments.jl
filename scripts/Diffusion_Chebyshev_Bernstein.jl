# =============================================================================
# Rigorous diffusion coefficient for the Lanford map, Chebyshev basis with the
# ANALYTIC (Bernstein-ellipse) strong norm.
#
# Companion to `Diffusion_Chebyshev.jl`, which runs the identical computation
# with the Sobolev strong norm W^{3,1}. Everything downstream of the DFLY step
# is the same; only the strong norm, and hence the projection error and the
# density bound, change. See `analytic_norms_note.tex` for the proofs.
#
#     ||f||_{E_rho} = sum_k |b_k| rho^k
#
# on the Bernstein ellipse E_rho (foci +-1, semiaxes (rho +- 1/rho)/2). The
# Lasota-Yorke inequality is DEGENERATE:
#
#     ||Lf||_{E_rho} <= A ||f||_{E_rho} + 0 * ||f||_{L^1},
#
# because L maps E_rho into E_rho' with rho' > rho, so no auxiliary norm is
# needed. `dfly(Erho(rho), L1, D)` certifies rho' by mapping the ellipse
# boundary forward in interval arithmetic and returns (A, 0).
#
# ---------------------------------------------------------------------------
# Why this is worth doing
# ---------------------------------------------------------------------------
#
# The projection error collapses from algebraic to geometric. On the W^{nu,1}
# unit ball it is 2/(pi nu n(n-1)...(n+1-nu)) -- 1.6e-9 at n=512. On the E_rho
# unit ball it is 4 rho^{-n}/(rho-1) -- 3.1e-51 at n=128, rho=2.5. So the whole
# projection term leaves the error budget, and a FOUR TIMES SMALLER basis does
# strictly better.
#
# The price is the density bound. With W^{3,1} the DFLY gives
# ||h||_inf <= B/(1-A) = 0.2218. Here B = 0 and the degenerate bound is
# ||h||_{E_rho} <= A = 21.24 (a fixed point satisfies ||h||_s = ||Lh||_s <= A),
# and ||h||_inf <= ||h||_{E_rho} since |T_k| <= 1 on [-1,1]. That is ~96x
# worse, but it multiplies a residual that is ~1e-12, so the trade is strongly
# favourable. (Cor. `cor:bridge` of the note gives a sharper ||h||_inf through
# a BV Lasota-Yorke if it is ever needed.)
#
# ---------------------------------------------------------------------------
# The chart matters
# ---------------------------------------------------------------------------
#
# The Bernstein ellipse lives around the GLOBAL interval, so each branch must be
# read in the global chart t = 2x - 1, under which it maps a SUB-ARC of [-1,1]
# onto all of [-1,1]. Rescaling each branch's own domain to [-1,1] instead makes
# it a bijection of [-1,1] with derivative f'(x)(X2-X1) -- for this map
# 1.0961 -> 1.0000 -> 0.9039 across branch 1, a near-isometry -- which never
# expands the ellipse, and the certification fails for every rho. That was a bug
# in `dfly(::Erho, ...)`; with the global chart the Lanford map expands for
# every rho >= 1.2.
#
# Requires `GenericSchur` so that BallArithmetic's `GenericSchurExt` is active.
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

section("1. Dynamic and basis")

D = mod1_dynamic(x -> 2 * x + 0.5 * x * (1 - x))

# rho is chosen to minimise A over the certified range: A = 169.4, 34.8, 25.2,
# 22.8, 21.2, 22.9, 27.1, 35.2 at rho = 1.2, 1.5, 1.8, 2.0, 2.5, 3.0, 3.5, 4.0.
# The projection error is geometric in rho, so n can be far smaller than in the
# W^{3,1} run.
const RHO = 2.5
n_fine = 128

B_fine = Chebyshev(n_fine, Eρ(RHO))
N = length(B_fine)               # = n_fine + 1, the number of coefficients

say("T(x) = 2x + 0.5x(1-x) mod 1")
say("basis        : ", B_fine, "   (N = ", N, " coefficients)")
say("strong norm  : E_rho with rho = ", RHO,
    "   weak: ", weak_norm(B_fine), "   aux: ", aux_norm(B_fine))

# =============================================================================
# 2. Lasota–Yorke / DFLY coefficients
# =============================================================================

section("2. Degenerate DFLY on the Bernstein ellipse")

# `dfly(Erho(rho), L1, D)` covers the ellipse boundary with n parameter
# intervals, maps each arc forward through every branch in interval arithmetic,
# and takes the smallest Bernstein parameter of the image as rho'. It then
# returns (A, 0) with A = G * C2, G = 1 + 2q/(1-q), q = rho/rho'.
t = @elapsed (A, BB) = dfly(Eρ(RHO), L1, D; n = 512)
say("dfly(E_rho, L1, D) = (", A, ", ", BB, ")   in ", round(t, digits = 2), " s")

# A fixed point satisfies ||h||_s = ||L h||_s <= A ||h||_s + 0, so the strong
# norm of the invariant density is bounded by A itself -- not by B/(1-A), which
# is vacuous here since B = 0. This is what
# `invariant_measure_strong_norm_bound(::Chebyshev{Erho}, D)` returns.
norm_strong_h = RIM.invariant_measure_strong_norm_bound(
    B_fine, D; dfly_coefficients = (A, BB))
# |T_k(t)| <= 1 on [-1,1], so ||f||_inf <= sum|b_k| <= sum|b_k| rho^k.
norm_infty_h = norm_strong_h
say("||h||_{E_rho} <= A = ", norm_strong_h)
say("||h||_inf     <= ", norm_infty_h, "   (vs 0.2218 from the W^{3,1} DFLY)")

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

# Projection error on the E_rho unit ball: ATAP Thm. 8.2 (8.3),
# ||f - p_n||_inf <= 4 rho^{-n}/(rho - 1), geometric rather than algebraic.
P_N = RIM.weak_projection_error(B_fine)
say("projection error P_N = ", P_N)

# C := 4 P_N (‖L‖_{s→s} + 1) R_s(1, L), with ‖L‖_s ≤ max(1, A) + B; here
# B = 0, so this is max(1, A) + 1 = A + 1.
R_s = inv_gamma_N
CN = 4 * P_N * (max(1, A) + BB + 1) * R_s
say("C_N = ", CN)

# |σ²(f) - ⟨ũ,f⟩| ≤ ‖h‖_∞ ‖f‖_{L²} / γ_N · (C + ‖r̃‖ + P_N),  ‖f‖ ≤ 1.
error_diffusion = norm_infty_h * inv_gamma_N * (CN + norm_tilde_r + P_N)
say("error bound = ", error_diffusion)

section("Result")
say("sigma^2 = ", sigma2, " ± ", error_diffusion)
say("reference (Bahsoun-Galatolo-Nisoli-Niu): [0.36, 0.36]")
