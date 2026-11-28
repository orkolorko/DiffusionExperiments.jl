# Theorem 4.3 (sections/error.tex) for Lanford's map in the Legendre scheme, treated in
# case (i) of (H1): the analytic space with the L¹ norm as the auxiliary norm and the
# resolvent of the discretised operator bounded in L².
#
# Conventions.  t = 2x - 1; the weak space is L² = L²([-1,1], dx/2) = L²([0,1], dx), and a
# coefficient vector b, index k+1 for degree k, stands for Σ_k b_k e_k with
# e_k = (2k+1)^{1/2} P_k, orthonormal; ℓ(f) = b_0.  Π_N is the orthogonal (Legendre)
# projection, so (P0) holds, P_w = 1, R̄ = max{1, R_N} (lem:resolvent-V0), E_III = 0, and
# k_N = 0 for the polynomial observable φ = x² = (1/3)e_0 + (1/(2√3))e_1 + (1/(6√5))e_2.
#
# PENDING STATEMENTS.  The draft does not yet state case (i) for the analytic space.  Three
# inputs below rest on derivations that are not in it, and are to be checked against the
# lemmas once written:
#   (a) the Lasota–Yorke inequality ||Lf||_ρ ≤ A_M ||f||_ρ + B'_M ||f||_{L¹}
#       (RigorousInvariantMeasures.legendre_dfly_l1);
#   (b) the seminorm V(f) = ||f - ℓ(f)𝟙||_ρ, with ||f||_s = ||f||_{L¹} + V(f), for which
#       ||f||_ρ ≤ V(f) + ||f||_{L¹} and so V(Lf) ≤ A_M V(f) + (A_M + B'_M + 1)||f||_{L¹},
#       S₁ = (1 - ρ^{-2})^{-1/2}, S₂ = 1, and (P1) with K_N of lem:legendre-tail per unit of V;
#   (c) ||M_φ||_s ≤ ||M_φ||_ρ + 2, from ||φf||_{L¹} ≤ ||f||_{L¹} and
#       V(φf) ≤ ||M_φ||_ρ ||f||_ρ + ||f||_{L¹}, with ||M_φ||_ρ of the multiplication
#       subsection of appendix-single-space.tex.
# These are drafted, with δ_N of lem:legendre-deltaN, as lem:legendre-two-norms,
# cor:legendre-LY-L1, lem:legendre-multiplication and lem:legendre-deltaN in
# sections/appendix-legendre.tex of the draft, not yet reviewed.
# Everything else is the statement it cites, as written.

export legendre_discrete, legendre_case_i_constants, theorem_bound_legendre_case_i

_l2(v) = sqrt(sum(x^2 for x in v))

# coefficient of e_{k±1} in t e_k: t e_k = α_{k+1} e_{k+1} + α_k e_{k-1}, α_k = k/((2k-1)(2k+1))^{1/2}
_alpha(::Type{T}, k::Integer) where {T} = interval(T, k) / sqrt(interval(T, (2k - 1) * (2k + 1)))

# x·f and φ·f = x²·f on coefficient vectors; the degree grows by one per factor of x.
function _times_x(v::AbstractVector{Interval{T}}) where {T}
    n = length(v)
    w = [interval(T, 0) for _ = 1:n+1]
    for k = 0:n-1
        w[k+1] += v[k+1] / 2
        w[k+2] += _alpha(T, k + 1) * v[k+1] / 2
        k >= 1 && (w[k] += _alpha(T, k) * v[k+1] / 2)
    end
    return w
end
_times_phi(v) = _times_x(_times_x(v))

_phi_coefficients(::Type{T}) where {T} =
    [interval(T, 1) / 3, 1 / (2sqrt(interval(T, 3))), 1 / (6sqrt(interval(T, 5)))]

@doc raw"""
    legendre_discrete(A::BallMatrix) -> NamedTuple

The inputs of thm:main computed in ``U_N`` for ``φ = x^2``, from the Legendre Galerkin matrix
`A` of RigorousInvariantMeasures (``A_{j+1,k+1} = \langle Le_k, e_j\rangle``):

- ``h_N`` with ``ℓ(h_N) = 1``, the fixed point of the midpoint matrix (a float solve with one
  step of refinement, then enclosed as a thin vector), and ``ε_N = \|Q_Nh_N - h_N\|``;
- ``R_N`` on ``U_N^0 = \operatorname{span}\{e_k : k \ge 1\}``: the verified SVD bound of the
  Float64 midpoint ``M_0`` of ``I - A_0``, lifted to the enclosure by the Banach lemma with
  ``\|M - M_0\|_2 \le`` its Frobenius norm, as in `_fourier_discrete`; ``\bar R = \max\{1, R_N\}``;
- ``μ_N = \langle φ, h_N\rangle``, ``g_N = Π_N(φh_N) - μ_Nh_N``, the computed ``\tilde u`` with
  ``ℓ(\tilde u) = 0`` and ``\|\tilde r\|``, ``\tilde r = (I - Q_N)\tilde u - g_N``;
- ``\hat σ^2_N = 2\langle\tilde u, φ\rangle - \int φ^2h_N + μ_N^2`` (eq:sigma2-hat), the
  products ``φh_N`` and ``φ^2h_N`` formed exactly through the Legendre recurrence.

Every quantity returned is an interval enclosure at the precision of `A`.
"""
function legendre_discrete(A::BallMatrix{T}) where {T}
    n = size(A, 1)
    N = n - 1
    Ai = [interval(A[i, j]) for i = 1:n, j = 1:n]
    Am = A.c
    IA = I - Am[2:end, 2:end]
    F = lu(IA)
    _refined_solve(b) = (a = F \ b; a + F \ (b - IA * a))
    thin(v) = [interval(T, x) for x in v]

    hN = thin([one(T); _refined_solve(Am[2:end, 1])])
    εN = _l2(Ai * hN - hN)

    M = [(i == j ? interval(T, 1) : interval(T, 0)) - Ai[i+1, j+1] for i = 1:N, j = 1:N]
    Mf = Float64.(mid.(M))
    minv = BallArithmetic.svd_bound_L2_opnorm_inverse(BallMatrix(Mf))
    Δ = sqrt(sum(interval(T, mag(x - interval(T, y)))^2 for (x, y) in zip(M, Mf)))
    mi = interval(T, minv)
    sup(mi * Δ) < 1 || error("R_N not certified at N = $N")
    RN = mi / (1 - mi * Δ)
    Rbar = max(interval(T, 1), RN)

    φ = _phi_coefficients(T)
    μN = sum(φ[k] * hN[k] for k = 1:3)
    gN = _times_phi(hN)[1:n] - μN * hN
    ut = thin([zero(T); _refined_solve(mid.(gN[2:end]))])
    rnorm = _l2(ut - Ai * ut - gN)
    σ2 = 2 * sum(φ[k] * ut[k] for k = 1:3) - _times_phi(_times_phi(hN))[1] + μN^2

    return (N = N, σ2 = σ2, RN = RN, Rbar = Rbar, minv = minv, Δ = Δ, εN = εN, rnorm = rnorm,
            μN = μN, hN = hN, ut = ut, hNw = _l2(hN), μabs = abs(μN))
end

@doc raw"""
    legendre_case_i_constants(B::Legendre, C::EllipseCompatibility, N, Rbar; T = BigFloat)
        -> NamedTuple

The operator constants of thm:main in case (i) for the geometry of `B` and the certificate
`C`, at degree `N` and with the bound `Rbar` on ``\bar R`` (lem:resolvent-V0):

- ``M``, ``A = A_M``, ``B' = B'_M`` from `legendre_dfly_l1_smallest_M` (pending (a)), and
  ``B = A + B' + 1`` for the seminorm ``V`` (pending (b));
- ``K_N = ρ^{-(N+1)}(1 - ρ^{-2})^{-1/2}`` (lem:legendre-tail; per unit of ``V``, pending (b));
- ``M_w = W^{1/2}`` (the bound ``\|Lf\| \le W^{1/2}\|f\|`` of subsec:legendre);
- ``\|L\|_{s\to s} \le \max\{A, 1 + B\}`` (rem:LY);
- ``δ_N \le C_2R^{-(N+1)}(1 - R^{-2})^{-1/2} + W^{1/2}ρ^{-(N+1)}(1 - ρ^{-2})^{-1/2}``
  (lem:legendre-deltaN, in place of lem:deltaN; `legendre_galerkin_defect`), returned as `δN`; and, for comparison only,
  the bound of lem:deltaN, ``K_N(\|L\|_{s\to s} + P_wM_w)``, ``P_w = 1``, as `δN_deltaN`;
- ``D_N = (1 - A)(1 - \bar Rδ_N) - B\bar Rδ_N`` and
  ``R_s \le ((1 - A + B)\bar R((1 - A)E_{s\to w} + δ_N)/D_N + 1)/(1 - A)``,
  ``E_{s\to w} = (1 - ρ^{-2})^{-1/2}``, from `two_norm_resolvent_lift` of RigorousInvariantMeasures
  (prop:bridge, with the last step corrected for ``\|f\|_s = \|f\|_{L^1} + V(f)``), which needs
  ``D_N > 0`` and is returned as `nothing` otherwise;
- ``\|h\|_s \le 1 + B/(1 - A)`` (lem:h-bound, `two_norm_fixed_point_bound`);
- ``\|M_φ\|_ρ \le \tfrac38 + \tfrac12(ρ + \tfrac1{2ρ}) + \tfrac18(ρ^2 + \tfrac1{2ρ^2})`` (the
  multiplication subsection of appendix-single-space.tex, as used in examples.tex) and
  ``\|M_φ\|_s \le \|M_φ\|_ρ + 2`` (pending (c)).
"""
function legendre_case_i_constants(B::Legendre, C::EllipseCompatibility, N::Integer, Rbar;
                                   T = BigFloat)
    G = B.geometry
    M, c = legendre_dfly_l1_smallest_M(B, C; T)
    A, Bp = c.A_M, c.Bp_M
    BV = A + Bp + 1
    ρ = interval(T, G.ρ)
    KN = legendre_l2_tail(G.ρ, N; T)
    Mw = sqrt(interval(T, C.W))
    Ls = max(A, 1 + BV)
    δN_deltaN = KN * (Ls + Mw)                                                 # lem:deltaN
    δN = legendre_galerkin_defect(B, C, N; T)                                 # lem:legendre-deltaN
    Rb = Rbar isa Interval ? interval(T, inf(Rbar), sup(Rbar)) : interval(T, Rbar)
    Esw = 1 / sqrt(1 - ρ^-2)                     # E_{s->w} of lem:legendre-two-norms
    lift = two_norm_resolvent_lift(A, BV, Rb, δN; E_sw = Esw, T)                  # prop:bridge
    DN, Rs = lift.D, lift.R
    hs = two_norm_fixed_point_bound(A, BV; T)                                    # lem:h-bound
    Mφρ = interval(T, 3) / 8 + (ρ + 1 / (2ρ)) / 2 + (ρ^2 + 1 / (2ρ^2)) / 8
    Mφs = Mφρ + 2
    return (M = M, A = A, Bp = Bp, B = BV, KN = KN, Mw = Mw, Ls = Ls, δN = δN, δN_deltaN = δN_deltaN,
            DN = DN, Rs = Rs, hs = hs, Mφρ = Mφρ, Mφs = Mφs, τ_M = c.τ_M, C₂ = c.C₂)
end

@doc raw"""
    theorem_bound_legendre_case_i(A::BallMatrix, B::Legendre, C::EllipseCompatibility)
        -> NamedTuple

thm:main for ``φ = x^2``: [`legendre_discrete`](@ref)`(A)` and
[`legendre_case_i_constants`](@ref) at its ``\bar R``, combined by `_fourier_total` with
``\|φ\| = 5^{-1/2}``, ``\|φ\|_\infty = 1``, ``\|φh\|_s \le \|M_φ\|_s\|h\|_s`` and
``\|\hatφh\|_s \le (\|M_φ\|_s + \|φ\|_\infty)\|h\|_s`` (rem:inputs).  Throws if ``D_N \le 0``.
"""
function theorem_bound_legendre_case_i(A::BallMatrix{T}, B::Legendre, C::EllipseCompatibility) where {T}
    d = legendre_discrete(A)
    k = legendre_case_i_constants(B, C, d.N, d.Rbar; T)
    k.Rs === nothing && error("D_N = $(k.DN) is not positive at N = $(d.N)")
    t = _fourier_total(d, T, k.KN, k.δN, k.Rs, k.hs, k.Mφs;
                       φw = 1 / sqrt(interval(T, 5)), φinf = interval(T, 1))
    return merge(d, k, t)
end
