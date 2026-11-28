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

export legendre_discrete, legendre_case_i_constants, theorem_bound_legendre_case_i,
       lanford_cos_observable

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
function legendre_discrete(A::BallMatrix{T}; observable = nothing) where {T}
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

    if observable === nothing                  # φ = x², products exact by the recurrence
        φ = _phi_coefficients(T)
        μN = sum(φ[k] * hN[k] for k = 1:3)
        gN = _times_phi(hN)[1:n] - μN * hN
        ut = thin([zero(T); _refined_solve(mid.(gN[2:end]))])
        rnorm = _l2(ut - Ai * ut - gN)
        σ2 = 2 * sum(φ[k] * ut[k] for k = 1:3) - _times_phi(_times_phi(hN))[1] + μN^2
    else                                       # φ_N = Π_Nφ and v ↦ Π_N(φ_Nv) given
        b = observable.b
        length(b) == n || throw(ArgumentError("the observable has $(length(b) - 1) coefficients, need $N"))
        φhN = observable.prodΠ(hN)
        μN = sum(b[k] * hN[k] for k = 1:n)
        gN = φhN - μN * hN
        ut = thin([zero(T); _refined_solve(mid.(gN[2:end]))])
        rnorm = _l2(ut - Ai * ut - gN)
        σ2 = 2 * sum(b[k] * ut[k] for k = 1:n) - sum(φhN[k] * b[k] for k = 1:n) + μN^2
    end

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
                                   T = BigFloat, Mφρ = nothing)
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
    Mφρ = Mφρ === nothing ? interval(T, 3) / 8 + (ρ + 1 / (2ρ)) / 2 + (ρ^2 + 1 / (2ρ^2)) / 8 : Mφρ
    Mφs = Mφρ + 2
    return (M = M, A = A, Bp = Bp, B = BV, KN = KN, Mw = Mw, Ls = Ls, δN = δN, δN_deltaN = δN_deltaN,
            DN = DN, Rs = Rs, hs = hs, Mφρ = Mφρ, Mφs = Mφs, τ_M = c.τ_M, C₂ = c.C₂)
end

@doc raw"""
    theorem_bound_legendre_case_i(A::BallMatrix, B::Legendre, C::EllipseCompatibility;
                                  observable = :x2) -> NamedTuple

thm:main for ``φ = x^2`` (`observable = :x2`): [`legendre_discrete`](@ref)`(A)` and
[`legendre_case_i_constants`](@ref) at its ``\bar R``, combined by `_fourier_total` with
``\|φ\| = 5^{-1/2}``, ``\|φ\|_\infty = 1``, ``\|φh\|_s \le \|M_φ\|_s\|h\|_s`` and
``\|\hatφh\|_s \le (\|M_φ\|_s + \|φ\|_\infty)\|h\|_s`` (rem:inputs).  Throws if ``D_N \le 0``.

With `observable = :cos`, ``φ = \cos 2πx`` from [`lanford_cos_observable`](@ref): ``φ_N``, the
products, ``\|M_φ\|_ρ`` and ``k_N`` are its, and the ``k_N`` terms of thm:main are kept;
``E_{\mathrm{III}} = 0`` since ``Π^{\mathrm L}_N`` is orthogonal in ``L^2``, and
``\|h_N\|_\infty \le \sum_k(2k+1)^{1/2}|b_k(h_N)|`` since ``|P_k| \le 1``.
"""
function theorem_bound_legendre_case_i(A::BallMatrix{T}, B::Legendre, C::EllipseCompatibility;
                                       observable = :x2) where {T}
    if observable === :cos
        ob = lanford_cos_observable(size(A, 1) - 1, B.geometry.ρ; T)
        d = legendre_discrete(A; observable = ob)
        k = legendre_case_i_constants(B, C, d.N, d.Rbar; T, Mφρ = ob.Mφρ)
        k.Rs === nothing && error("D_N = $(k.DN) is not positive at N = $(d.N)")
        hNinf = sum(sqrt(interval(T, 2j + 1)) * abs(d.hN[j+1]) for j = 0:d.N)
        t = _fourier_total(d, T, k.KN, k.δN, k.Rs, k.hs, k.Mφs; φw = ob.φw, φinf = ob.φinf,
                           kN = ob.kN, hNinf = hNinf, φNw = ob.φNw)
        return merge(d, k, t, (kN = ob.kN, hNinf = hNinf))
    end
    observable === :x2 || throw(ArgumentError("observable must be :x2 or :cos"))
    d = legendre_discrete(A)
    k = legendre_case_i_constants(B, C, d.N, d.Rbar; T)
    k.Rs === nothing && error("D_N = $(k.DN) is not positive at N = $(d.N)")
    t = _fourier_total(d, T, k.KN, k.δN, k.Rs, k.hs, k.Mφs;
                       φw = 1 / sqrt(interval(T, 5)), φinf = interval(T, 1))
    return merge(d, k, t)
end

@doc raw"""
    lanford_cos_observable(N, ρ; T = BigFloat) -> NamedTuple

The observable ``φ(x) = \cos 2πx`` of Lanford's map in the Legendre scheme, in the variable
``t = 2x - 1``, where ``φ = -\cos πt``:

- its Chebyshev coefficients, ``\cos πt = J_0(π) + 2\sum_{m\ge1}(-1)^mJ_{2m}(π)T_{2m}(t)`` (the
  Jacobi–Anger expansion), up to degree ``N``, with Arb's balls for ``J_{2m}(π)``; and the tail
  ``\sum_{k>N}|c_k| \le 4(π/2)^{N+1}/(N+1)!``, from ``|J_n(x)| \le |x/2|^n/n!`` for real ``x``
  and ``n \ge 0`` (DLMF 10.14.4) and ``\sum_{k>N}y^k/k! \le 2y^{N+1}/(N+1)!`` when
  ``y \le (N + 2)/2``;
- `kN` ``\ge \|φ - Π^{\mathrm L}_Nφ\|``: ``Π^{\mathrm L}_Nφ`` is the best ``L^2`` approximation, so
  this is at most ``\sup|φ - \sum_{k\le N}c_kT_k| \le \sum_{k>N}|c_k|``;
- `b`, the orthonormal Legendre coefficients of ``φ_N = Π^{\mathrm L}_Nφ``: those of the
  Chebyshev truncation, by the exact change of basis of RigorousInvariantMeasures, widened by
  the tail, since each coefficient of the tail is at most its ``L^2`` norm;
- `prodΠ`, ``v \mapsto Π^{\mathrm L}_N(φ_Nv)`` on coefficient vectors: ``φ_N`` and ``v`` to
  Chebyshev, the product by ``T_iT_j = (T_{i+j} + T_{|i-j|})/2`` (`cheb_product`), and back
  to Legendre through the degree-``2N`` change of basis, keeping degrees ``\le N``;
- `Mφρ` ``\ge \|M_φ\|_ρ \le |c_0| + \sum_{k\ge1}|c_k|(ρ^k + \tfrac12ρ^{-k})`` (the
  multiplication subsection of app:legendre), the tail by the bound above at ``y = πρ/2``;
- ``\|φ\| = 2^{-1/2}`` in ``L^2([0,1])``, ``\|φ\|_\infty = 1``, and ``\|φ_N\| = \|b\|_2``.
"""
function lanford_cos_observable(N::Integer, ρ; T = BigFloat)
    setworkingprecision(ArbReal, bits = precision(BigFloat))
    πa = ArbReal(π)
    c = [interval(T, 0) for _ = 0:N]
    for m = 0:N÷2
        J = _arb_to_interval(ArbNumerics.besselj(ArbReal(2m), πa), T)
        c[2m+1] = m == 0 ? -J : -2 * interval(T, (-1)^m) * J
    end
    ρi = interval(T, ρ)
    function tail(y)                          # Σ_{k>N} 2y^k/k!, for y <= (N+2)/2
        sup(y) <= (N + 2) / 2 || error("the tail bound needs πρ/2 ≤ (N + 2)/2")
        return 4 * y^(N + 1) / interval(T, factorial(big(N + 1)))
    end
    t1 = tail(interval(T, π) / 2)
    tρ = tail(interval(T, π) * ρi / 2) + t1 / 2
    Mφρ = interval(T, mag(c[1])) + sum(interval(T, mag(c[k+1])) * (ρi^k + ρi^(-k) / 2) for k = 1:N) + tρ
    # changes of basis (RigorousInvariantMeasures): Chebyshev ↔ orthonormal Legendre
    s = RIM._orthonormal_scale(T, 2N)
    L = RIM._rational_interval.(T, RIM.legendre_to_chebyshev_rational(N))          # m, k ≤ N
    C2 = RIM._rational_interval.(T, RIM.chebyshev_to_legendre_rational(2N))[1:N+1, :]  # j ≤ N, m ≤ 2N
    sN = s[1:N+1]
    b = [sum(C2[j+1, m+1] * c[m+1] for m = 0:N) / sN[j+1] + interval(T, -sup(t1), sup(t1)) for j = 0:N]
    tocheb(v) = [sum(L[m+1, k+1] * sN[k+1] * v[k+1] for k = 0:N) for m = 0:N]
    cφ = tocheb(b)
    prodΠ(v) = (p = cheb_product(cφ, tocheb(v));
                [sum(C2[j+1, m+1] * p[m+1] for m = 0:2N) / sN[j+1] for j = 0:N])
    return (c = c, b = b, kN = t1, Mφρ = Mφρ, prodΠ = prodΠ, φw = 1 / sqrt(interval(T, 2)),
            φinf = interval(T, 1), φNw = _l2(b))
end
