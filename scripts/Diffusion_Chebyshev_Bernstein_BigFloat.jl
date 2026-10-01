# =============================================================================
# Diffusion coefficient for the Lanford map: Chebyshev + Bernstein ellipse,
# MIXED PRECISION.
#
# Reference: Wormell, "Spectral Galerkin methods for transfer operators in
# uniformly expanding dynamics", Numer. Math. 142 (2019) 421-463, Thm 2.5(b):
#
#   sigma^2 = 0.360109486199160672898824186828576749241669997... +- 6e-124
#
# ---------------------------------------------------------------------------
# The idea: the resolvent bound is a SCALAR, so it never needs high precision
# ---------------------------------------------------------------------------
#
# Wormell's Algorithm 1 inverts the solution-operator matrix K_N outright in
# high-precision interval arithmetic; at N = 2048 that inversion was 94% of a
# 9-hour run on 15 cores. She does not compute the resolvent norm at all --
# Algorithm 1 takes a bound b_S >= ||S||_BV as an INPUT, from a priori theory,
# and her footnote 3 notes those bounds "typically scale exponentially with the
# distortion bound", tolerable only because the spectral convergence swamps them.
#
# We compute the resolvent bound a posteriori instead, and that lets us split
# the precisions. Let Q be the BigFloat operator and Q0 its Float64 midpoint:
#
#     ||(I - Q0)^{-1}|| <= M                       (verified SVD, Float64)
#     ||Q - Q0||        <= delta ~ 1e-16
#     (I - Q) = (I - Q0) (I - (I-Q0)^{-1}(Q - Q0))
#     ==>  ||(I - Q)^{-1}|| <= M / (1 - M*delta)        provided M*delta < 1.
#
# With M ~ 5.6 and delta ~ 1e-16 the correction factor is 1 + 6e-16: the cheap
# Float64 SVD yields a rigorous bound for the BigFloat operator essentially for
# free. So the only O(n^3) step stays in double precision, and everything in
# BigFloat is matrix-VECTOR work: the Neumann series (~60 matvecs) and the
# pairings. No high-precision inversion anywhere.
#
# ---------------------------------------------------------------------------
# Why this is worth doing here
# ---------------------------------------------------------------------------
#
# The Float64 Bernstein run is already rounding-limited, not truncation-limited:
# the projection error is P_N = 3.1e-51 at n = 128 while the residual is
# ||r~|| = 5.7e-13. The truncation is THIRTY-EIGHT orders of magnitude below the
# rounding. Raising the precision therefore converts almost directly into
# accuracy at the SAME basis size -- the expensive part becomes assembling Q.
#
# Requires GenericFFT (BigFloat FFT, via RIM's GenericFFTExt) and GenericSchur
# (BigFloat Schur, via BallArithmetic's GenericSchurExt).
# =============================================================================

# --- run out of the box -------------------------------------------------
# Activate this directory's environment so the pinned Manifest is used no
# matter which project the caller had active. Without this the script runs
# against the global environment and the pinned versions are ignored.
using Pkg
Pkg.activate(@__DIR__)
Pkg.instantiate()
# ------------------------------------------------------------------------

using FFTW, GenericFFT, GenericSchur, Symbolics
using RigorousInvariantMeasures
const RIM = RigorousInvariantMeasures
using BallArithmetic
using BallArithmetic: BallMatrix, BallVector, upper_bound_norm,
                      upper_bound_L2_opnorm, svd_bound_L2_opnorm_inverse
using IntervalArithmetic: interval, mid, sup, inf, radius
using LinearAlgebra, Printf

const T0 = time()
const TIMES = Pair{String,Float64}[]
stage!(name, t) = (push!(TIMES, name => t); t)
say(args...) = (println(args...); flush(stdout))
section(s) = say("\n", "="^70, "\n", s, "\n", "="^70)

# Parameters, overridable from the environment so one file serves both the
# quick demonstration and the high-accuracy run:
#
#   default            : RHO=2.5  NDEG=128  PREC=333   -> bound ~1.8e-46, ~30 s
#   beats Wormell      : RHO=5.0  NDEG=200  PREC=800   -> bound <6e-124
#
# rho is limited by where T' vanishes: the certification fails for rho >= 6
# (rho' saturates near 6.2). Cost is minimised around rho = 5: the projection
# error is geometric in rho so larger rho cuts n, but A grows (21.2, 35.2, 89.8,
# 260.4 at rho = 2.5, 4.0, 5.0, 5.5) and enters the bound quadratically.
const PREC = parse(Int, get(ENV, "PREC", "333"))
setprecision(BigFloat, PREC)

const RHO = parse(Float64, get(ENV, "RHO", "2.5"))
const NDEG = parse(Int, get(ENV, "NDEG", "128"))
const ASM_EPS = BigFloat("1e-" * string(max(80, round(Int, PREC * 0.28))))

# =============================================================================
# Chebyshev helpers (precision-generic)
# =============================================================================

function cheb_product(a::AbstractVector{S}, b::AbstractVector{T}) where {S,T}
    na, nb = length(a), length(b)
    c = zeros(promote_type(S, T), na + nb - 1)
    @inbounds for i = 0:na-1, j = 0:nb-1
        t = (a[i+1] * b[j+1]) / 2
        c[i+j+1] += t
        c[abs(i-j)+1] += t
    end
    return c
end

cheb_integral_covector(n::Integer, ::Type{T}) where {T} =
    [interval(T, 1); interval(T, 0);
     [interval(T, 0.5) * interval(T, (-1)^k + 1) / interval(T, 1 - k^2) for k = 2:n-1]]

cheb_integral(c, ::Type{T} = BigFloat) where {T} =
    sum(cheb_integral_covector(length(c), T) .* c)

function cheb_monomial(p::Integer, n::Integer, ::Type{T}) where {T}
    c = T[one(T)]
    x = T[T(1) / 2, T(1) / 2]
    for _ = 1:p
        c = cheb_product(c, x)
    end
    out = zeros(T, n)
    out[1:min(n, length(c))] .= c[1:min(n, length(c))]
    return out
end

# =============================================================================
# 1. Dynamic, basis, DFLY
# =============================================================================

section("1. Dynamic, basis, degenerate DFLY")

D64 = mod1_dynamic(x -> 2 * x + 0.5 * x * (1 - x))
Dbig = mod1_dynamic(x -> 2 * x + 0.5 * x * (1 - x); T = BigFloat)

B = Chebyshev(NDEG, Eρ(RHO); T = BigFloat)
N = length(B)

say("precision    : ", PREC, " bits (~", round(Int, PREC * log10(2)), " digits)")
say("assembler eps: ", Float64(ASM_EPS))
say("basis        : ", B, "   (N = ", N, ")")
say("strong norm  : E_rho, rho = ", RHO)

# The DFLY constants are scalars: the Float64 enclosure is already rigorous and
# far tighter than we need, so there is no reason to recompute it in BigFloat.
A, BB = dfly(Eρ(RHO), L1, D64; n = 512)
say("dfly(E_rho, L1) = (", A, ", ", BB, ")   [a = continuity const, b = 0]")

# ||h||_inf: use the BV (here W^{3,1}) Lasota-Yorke, NOT the analytic constant.
#
#   ||h||_inf <= B_bv / (1 - A_bv)
#
# The analytic route ||h||_inf <= ||h||_{E_rho} <= A is both far cruder
# (89.8 vs 0.22) and rests on ||h||_s = ||L h||_s <= A ||h||_s, which is
# circular: A is the strong->strong CONTINUITY constant, so that inequality says
# nothing. The BV Lasota-Yorke is a genuine two-norm inequality with A_bv < 1,
# so B_bv/(1 - A_bv) is the standard non-circular bound.
A_bv, B_bv = dfly(W{3,1}, L1, D64)
norm_infty_h = B_bv / (1 - A_bv)
say("dfly(W{3,1}, L1)  = (", A_bv, ", ", B_bv, ")")
say("||h||_inf <= B_bv/(1-A_bv) = ", norm_infty_h,
    "   (vs ", A, " from the analytic norm)")

P_N = RIM.weak_projection_error(Chebyshev(NDEG, Eρ(RHO)))
say("projection error P_N = ", P_N)

# =============================================================================
# 2. Assemble in BigFloat  (the expensive step)
# =============================================================================

section("2. Assembling Q in BigFloat")

t = @elapsed QL = assemble(B, Dbig; ϵ = ASM_EPS, max_iter = 200, T = BigFloat)
stage!("assemble Q (BigFloat)", t); say("assembled in ", round(t, digits = 2), " s")
say("max radius of Q entries: ", Float64(maximum(radius.(QL))))

bQ = BallMatrix(QL)

t = @elapsed (bQ0, chol) = RIM.gram_restrict_to_average_zero(B, bQ; T = BigFloat)
stage!("mean-zero restriction", t); say("mean-zero restriction in ", round(t, digits = 2), " s; block ", size(bQ0))
say("Cholesky residual: ", Float64(chol.residual_norm))

# =============================================================================
# 3. Resolvent: Float64 SVD, lifted to BigFloat by perturbation
# =============================================================================

section("3. Resolvent bound (Float64 SVD + Banach lemma)")

# Float64 shadow of the restricted block.
Q0f = Float64.(bQ0.c)
t = @elapsed M = svd_bound_L2_opnorm_inverse(BallMatrix(Q0f) - 1 * I)
stage!("resolvent SVD (Float64)", t); say("M = ||(I - Q0)^{-1}|| <= ", M, "   (Float64 SVD, ", round(t, digits = 2), " s)")

# delta = ||Q - Q0||, computed in BigFloat balls but only an O(n^2) norm.
Ediff = bQ0 - BallMatrix(BigFloat.(Q0f))
delta = Float64(upper_bound_L2_opnorm(Ediff))
say("delta = ||Q - Q0|| <= ", delta)

Mdelta = M * delta
@assert Mdelta < 1 "perturbation too large: M*delta = $Mdelta"
inv_gamma_N = M / (1 - Mdelta)
say("M*delta = ", Mdelta)
say("1/gamma_N = ||(I - Q_N)^{-1}|| <= ", inv_gamma_N,
    "   (lifted; inflation factor ", inv_gamma_N / M, ")")

# --- from Q_N to the ABSTRACT operator L -------------------------------------
#
# SINGLE-SPACE certification (Gauss paper Section 2, Cor. 2.3). L is compact on
# E_rho, so no Lasota-Yorke is involved at all:
#
#   eps_K >= ||(I - Pi_K) L||_{E_rho}  =  C_2 q^{K+1},   q = rho/rho' < 1
#   alpha := eps_K R(1, L_K) < 1  ==>  R(1, L) <= R(1, L_K) / (1 - alpha).
#
# The compactness sits in the INCLUSION A(E_rho') -> A(E_rho), whose
# approximation numbers decay like q^K; factor L = iota . Ltilde with
# ||Ltilde||_{E_rho -> E_rho'} <= C_2 and the bound is immediate. Both rho' and
# C_2 come from `bernstein_geometry`, i.e. from the same forward interval
# evaluation `dfly(::Erho, L1, D)` already performs.
#
# R(1, L_K) is measured in the l2 Bernstein norm, a DIAGONAL reweighting
# D = diag(rho^k), so the verified SVD applies directly.
#
# This certificate is on L, hence a property of the MAP: computed once at a
# small K_CERT it is valid at every basis size and precision, and is NOT
# recomputed at the production size.
#
# It is also computed at its OWN radius RHO_CERT, independent of the production
# RHO. That is legitimate here because the resolvent is applied, in E_cen, to
# the CONSTANT pi_N(f) - pi(f), and a constant has ||c||_{E_rho} = |c| for every
# rho. So the cheapest certificate serves at any production radius, and there is
# no reason to fight the rho^K conditioning of D at large rho: rho = 2.5, K = 32
# closes with alpha = 0.028 and needs no extended precision at all.
#
# (The Appendix A route -- Prop A.7, weak-to-strong with a Lasota-Yorke -- also
# applies, but has to buy a < 1 by splitting the series at K = 71, paying
# b ~ rho^K = 1e50 in the NUMERATOR: it returns R_s = 1.3e52, fifty-two orders
# worse, and drags in the unproved D_mu = ||L||_{L^1(mu)} placeholder.)

const RHO_CERT = 2.5      # certification radius, independent of production RHO
const K_CERT = 32
say("certifying R(1,L) at rho = ", RHO_CERT, ", K = ", K_CERT,
    " (once; reused at every size and radius)")
rho_prime, C2 = RIM.bernstein_geometry(Eρ(RHO_CERT), D64; n = 512)
say("rho' = ", rho_prime, "   q = ", RHO_CERT / rho_prime, "   C_2 = ", C2)

B_cert = Chebyshev(K_CERT, Eρ(RHO_CERT); T = BigFloat)
Q_cert = RIM.assemble(B_cert, Dbig; ϵ = big"1e-60", max_iter = 200, T = BigFloat)
blk_cert, _ = RIM.gram_restrict_to_average_zero(B_cert, BallMatrix(Q_cert); T = BigFloat)
R_K = Float64(RIM.bernstein_l2_resolvent_bound(B_cert, blk_cert, 1.0; T = BigFloat))
eps_K = RIM.analytic_truncation_error(Eρ(RHO_CERT), rho_prime, C2, K_CERT)
R_abstract = RIM.single_space_resolvent_lift(R_K, eps_K)
say("eps_K = C_2 q^(K+1) = ", eps_K)
say("R(1, L_K) = ", R_K, "  (l2 Bernstein norm)")
say("alpha = eps_K R(1,L_K) = ", eps_K * R_K, "  (must be < 1)")
say("R(1, L) <= ", R_abstract, "   <-- certificate on the ABSTRACT operator")
isfinite(R_abstract) || error("single-space lift failed; raise K_CERT")

# =============================================================================
# 4. Invariant density in BigFloat
# =============================================================================

section("4. Invariant density")

# scale at which the density error would start to matter
error_floor_target = Float64(P_N)

ic = cheb_integral_covector(N, BigFloat)
icm = mid.(ic)

# Start from the Float64 eigenvector, refine by power iteration in BigFloat.
Qm = mid.(QL)
F = eigen(Float64.(Qm))
h = BigFloat.(real.(F.vectors[:, argmax(abs.(F.values))]))
h = h / dot(icm, h)
t = @elapsed for i = 1:20000
    global h
    hnew = Qm * h
    hnew = hnew / dot(icm, hnew)
    if norm(hnew - h, 2) <= eps(BigFloat) * 8 * norm(h, 2)
        h = hnew
        break
    end
    h = hnew
end
stage!("invariant density", t); say("power iteration refined in ", round(t, digits = 2), " s")
say("mass check: ∫h_N dx - 1 = ", Float64(dot(icm, h) - 1))

# a posteriori density error: ||h - h_N|| <= ||(I-Q)^{-1}|| * ||Q h_N - h_N||
bh = BallVector(h, zeros(BigFloat, N))
res_h = bQ * bh - bh
nres_h = Float64(upper_bound_norm(res_h, 2.0))
say("||Q h_N - h_N||_2 = ", nres_h)
err_h = inv_gamma_N * nres_h
say("||h - h_N||_{L2(dx)} <= ", err_h)
# The power iteration converges at |lambda_2| ~ 0.6 per step, so reaching
# working precision from a Float64 start takes ~1100 steps at 800 bits. A
# 400-iteration cap silently stopped at 1e-110 and, because the error formula
# below does NOT include the density error, reported a "bound" of 1e-134 for a
# value that was wrong at 1e-111 -- caught only by comparing against Wormell.
if err_h > 1e-3 * error_floor_target
    @warn "invariant density NOT converged to working precision; the error " *
          "bound below does not cover this" err_h target=error_floor_target
end

# =============================================================================
# 5. Observable and Poisson equation, all in BigFloat
# =============================================================================

section("5. Observable and Poisson equation")

fN = cheb_monomial(2, N, BigFloat)
m = cheb_integral(cheb_product(fN, h), BigFloat)
say("m = ∫ f h dx = ", Float64(mid(m)))

hat_f = copy(fN)
hat_f[1] -= mid(m)

rhs_full = cheb_product(hat_f, h)
rhs = rhs_full[1:N]
say("truncated tail of f̂ h: ", Float64(maximum(abs.(rhs_full[N+1:end]))))

# to y-coordinates (Gram) and drop the mean component
U, Uinv = RIM._cheb_gram_factor(N, BigFloat)
Um = mid.(U)
w_full = Um * rhs
wc = w_full[2:end]

# Float64-style candidate, but computed at working precision: still just a
# candidate, certified a posteriori by the residual.
Q0m = bQ0.c
uc = zeros(BigFloat, N - 1)
vc = copy(wc)
niter = 0
t = @elapsed for i = 0:4000
    global uc, vc, niter
    uc = uc + vc
    vc = Q0m * vc
    niter = i
    if norm(vc, 2) <= eps(BigFloat) * max(one(BigFloat), norm(uc, 2))
        break
    end
end
stage!("Neumann series", t); say("Neumann series: ", niter, " iterations in ", round(t, digits = 2),
    " s; final term ", Float64(norm(vc, 2)))

tilde_u = BallVector(uc, zeros(BigFloat, N - 1))
w = BallVector(wc, zeros(BigFloat, N - 1))
tilde_r = tilde_u - bQ0 * tilde_u - w
norm_tilde_r = Float64(upper_bound_norm(tilde_r, 2.0))
say("||r̃||_{L2(dx)} = ", norm_tilde_r)

# =============================================================================
# 6. The diffusion coefficient
# =============================================================================

section("6. Diffusion coefficient")

hat_f_y = Um * hat_f
int_hat_f_u = dot(hat_f_y[2:end], uc)

hat_f2 = cheb_product(hat_f, hat_f)
int_hat_f2_h = cheb_integral(cheb_product(hat_f2, h), BigFloat)

sigma2 = 2 * int_hat_f_u - mid(int_hat_f2_h)

CN = 4 * P_N * (max(1.0, A) + BB + 1) * inv_gamma_N
error_main = norm_infty_h * inv_gamma_N * (CN + norm_tilde_r + P_N)

# Centering error (Joao's draft, eq. (centering_total)). The invariant density
# enters sigma^2 ONLY through the centering: f_hat = f - pi(f) uses the true
# density, f_hat_N = f - pi_N(f) the computed one, and
# pi(f) - pi_N(f) = int f (h - h_N). Hence
#
#   |sigma^2(f_hat) - sigma^2(f_hat_N)|
#        <= (||h||_inf R_s(1,L) + 1/gamma_N) ||f||^2_{L2} ||h - h_N||_{L2}.
#
# R_s(1,L) is now available: the abstract resolvent bound R_abstract computed in
# section 3 by the single-space lift. In the E_rho setting there is ONE space,
# so no separate strong/weak resolvent distinction arises.
R_s = R_abstract

norm_f_L2sq = 0.2                     # ||x^2||^2_{L2(dx)} = int_0^1 x^4 dx = 1/5
E_cen = (norm_infty_h * R_s + inv_gamma_N) * norm_f_L2sq * err_h
say("centering error E_cen = ", E_cen, "   (from ||h - h_N|| = ", err_h, ")")

# E_cen is NOT certified (see the R_s note above). Report both so the certified
# part is not contaminated by the indicative part.
error_diffusion = error_main + E_cen
say("main term = ", error_main, ",  E_cen = ", E_cen)
say("main term   = ", error_main)

say("C_N         = ", CN)
say("error bound = ", error_diffusion)

section("Result")
setprecision(BigFloat, PREC) do
    say("sigma^2 = ", sigma2)
end
say("        ± ", error_diffusion)
say("")
W = big"0.360109486199160672898824186828576749241669997797228864358977865838174403103617477981402783211083646769039410848031999960664"
say("Wormell 2019 Thm 2.5(b):")
say("  ", W)
say("difference (ours - Wormell) = ", Float64(sigma2 - W))
say("agreement: ", Float64(abs(sigma2 - W)) <= error_diffusion ? "WITHIN our error bound" : "OUTSIDE our error bound")


section("Timing")
tot = time() - T0
for (k, v) in TIMES
    @printf("  %-26s %8.2f s   (%5.1f%%)\n", k, v, 100v / tot)
end
acct = sum(last, TIMES)
@printf("  %-26s %8.2f s   (%5.1f%%)\n", "other (dfly, norms, IO)", tot - acct, 100(tot - acct) / tot)
@printf("  %-26s %8.2f s\n", "TOTAL wall clock", tot)
say("  threads: ", Threads.nthreads(), ",  BLAS threads: ", LinearAlgebra.BLAS.get_num_threads())
say("")
say("Wormell 2019: 123 digits at N = 2048, 9 hours on 15 hyper-threaded cores,")
say("              94% of it inverting K_2048 in high-precision interval arithmetic.")
