# Theorem 4.3 (sections/error.tex) for the Fourier scheme of Appendix A, phi = cos 2 pi x:
# P_w = 1, Rbar = max{1, R_N}, E_III = 0, k_N = 0. The matrix Q of Q_N = Pi_N L Pi_N is
# an enclosure indexed by j = -N:N; it comes from FourierNoise.jl (Lanford's map with
# noise, exact entries), from AnalyticCircleMap.jl, or from PlateauExperiment.
#
#   case (ii), A_eta:   theorem_bound_fourier_noise(Q, xi, etas, Mw)
#   case (i),  W^{m,1}: theorem_bound_fourier_sobolev(Q, A, B, Mw, a)
#   case (i),  A_eta with L^1 aux: theorem_bound_fourier_strip(Q, etas, gain, Mw)
#
# All three share _fourier_discrete, which computes everything that lives in U_N.

export theorem_bound_fourier_noise, theorem_bound_fourier_sobolev, theorem_bound_fourier_strip,
       multiplication_bound_sobolev

const CI{T} = Complex{Interval{T}}

_absc(z::CI) = sqrt(real(z)^2 + imag(z)^2)
_norm2(v::AbstractVector{<:CI{T}}) where {T} = sqrt(sum(real(z)^2 + imag(z)^2 for z in v))

@doc raw"""
    _fourier_discrete(Q) -> NamedTuple

The inputs of Theorem 4.3 computed in ``U_N`` for ``φ = \cos 2πx``: ``h_N`` (fixed point
of the midpoint matrix, ``\hat h_0 = 1``) and ``ε_N``; ``R_N`` on
``U_N^0 = \operatorname{span}\{e_j : j \ne 0\}``, the verified SVD of the Float64 midpoint
lifted to the enclosure by the Banach lemma; ``μ_N``, ``g_N``, the computed solution
``\tilde u`` and its residual; ``\hat σ^2_N``.
"""
function _fourier_discrete(Q::AbstractMatrix{CI{T}}) where {T}
    n = size(Q, 1)
    N = (n - 1) ÷ 2
    z = N + 1                                     # index of j = 0
    keep = [i for i = 1:n if i != z]
    Qm = map(x -> complex(mid(real(x)), mid(imag(x))), Q)
    A = Qm[keep, keep]
    IA = I - A
    F = lu(IA)
    solve(b) = (a = F \ b; a + F \ (b - IA * a))
    pt(v) = [complex(interval(T, real(x)), interval(T, imag(x))) for x in v]
    full(a) = (v = zeros(Complex{T}, n); v[keep] = a; v)

    # invariant density h_N = e_0 + w
    hm = full(solve(Qm[keep, z]))
    hm[z] = 1
    hN = pt(hm)
    εN = _norm2(Q * hN - hN)

    # R_N on U_N^0
    M = I - Q[keep, keep]
    Mf = ComplexF64.(map(x -> complex(mid(real(x)), mid(imag(x))), M))
    minv = BallArithmetic.svd_bound_L2_opnorm_inverse(BallMatrix(Mf))
    Δ2 = interval(T, 0)
    for x in (M .- pt(Mf))
        Δ2 += interval(T, mag(real(x)))^2 + interval(T, mag(imag(x)))^2
    end
    Δ = sqrt(Δ2)
    mi = interval(T, minv)
    sup(mi * Δ) < 1 || error("R_N not certified at N = $N")
    RN = mi / (1 - mi * Δ)
    Rbar = max(interval(T, 1), RN)

    # observable phi = cos(2 pi x): coefficients 1/2 at j = +-1
    hc(j) = abs(j) <= N ? hN[j+z] : complex(interval(T, 0), interval(T, 0))
    μN = (hc(-1) + hc(1)) / 2
    φhN = [(hc(j - 1) + hc(j + 1)) / 2 for j = -N:N]
    gN = φhN .- μN .* hN
    um = full(solve(map(x -> complex(mid(real(x)), mid(imag(x))), gN[keep])))
    ut = pt(um)
    rnorm = _norm2(ut - Q * ut - gN)
    uc(j) = ut[j+z]
    σ2 = 2 * (uc(-1) + uc(1)) / 2 - (hc(0) / 2 + (hc(-2) + hc(2)) / 4) + μN^2

    return (N = N, σ2 = σ2, RN = RN, Rbar = Rbar, minv = minv, Δ = Δ, εN = εN, rnorm = rnorm,
            μN = μN, hN = hN, ut = ut, hNw = _norm2(hN), μabs = _absc(μN))
end

# The bound of Theorem 4.3 from the discrete part d and the operator constants:
# K_N, delta_N, R_s, ||h||_s, ||M_phi||_s; or, with the keywords, the bounds on ||phi h||_s
# and ||phi^ h||_s themselves, phi^ = phi - mu.  `φw` and `φinf` are ||phi|| and
# ||phi||_inf; the defaults are those of phi = cos 2 pi x in L^2 of the circle, and the
# Legendre scheme passes its own (LegendreCaseI.jl).  E_III = 0 and k_N = 0 throughout.
#
# With `kN` (a bound on ||phi - phi_N||, for an observable not in U_N), also `hNinf` >=
# ||h_N||_inf and `φNw` = ||phi_N||: the k_N terms of thm:main enter c_N, Delta_N (with
# P_w = 1) and E_2.  E_III = 0 still, which needs Pi_N orthogonal for <., .>.
function _fourier_total(d, ::Type{T}, KN, δN, Rs, hs, Mφ;
                        φhs = Mφ * hs, φhats = (Mφ + interval(T, 1)) * hs,
                        φw = sqrt(interval(T, 1) / 2), φinf = interval(T, 1),
                        kN = nothing, hNinf = nothing, φNw = nothing) where {T}
    dN = d.Rbar * (δN * hs + d.εN)
    if kN === nothing
        cN = φw * dN
        ΔN = KN * φhs + φinf * dN + cN * (d.hNw + dN) + d.μabs * dN
        EP = 2 * φw * d.Rbar * (δN * Rs * φhats + ΔN + d.rnorm)
        E2 = φinf * φw * dN
        Eμ = cN * (2d.μabs + cN)
        return (dN = dN, EP = EP, E2 = E2, Eμ = Eμ, total = EP + E2 + Eμ)
    end
    cN = φw * dN + d.hNw * kN
    ΔN = KN * φhs + (φinf * dN + hNinf * kN) + cN * (d.hNw + dN) + d.μabs * dN
    EP = 2 * φw * d.Rbar * (δN * Rs * φhats + ΔN + d.rnorm)
    E2 = φinf * φw * dN + hNinf * kN * (φw + φNw)
    Eμ = cN * (2d.μabs + cN)
    return (dN = dN, EP = EP, E2 = E2, Eμ = Eμ, total = EP + E2 + Eμ)
end

@doc raw"""
    theorem_bound_fourier_noise(Q, ξ, ηs, Mw) -> NamedTuple

Theorem 4.3 for ``φ = \cos 2πx`` with the Fourier scheme, case (ii):
``\|f\|_s = \|f\|_{L^1} + V(f)``, ``V(f) = \sum_{j\ne0}e^{2π|j|η}|\hat f_j|``,
``A = 0``, ``B = V(ρ_ξ)`` (``ξ`` the standard deviation on the circle of length 1),
``S_1 = S_2 = 1``, ``E_{s\to w} = 1``; ``\|h\|_s \le 1 + B`` (Lemma 2.8,
`two_norm_fixed_point_bound` of RigorousInvariantMeasures), ``\|L\|_{s\to s} \le 1 + B``
(rem:LY), ``δ_N \le K_N(1 + B + M_w)`` with ``K_N = e^{-2π(N+1)η}`` (lem:deltaN), and ``R_s``
from Proposition B.1 (`two_norm_resolvent_lift` with ``A = 0``, ``E_{s\to w} = 1``);
``\|M_φ\|_s \le 1 + e^{2πη}``. `ηs` is a list of strip widths; the bound is returned for each.

The norm used to be ``\|f\|_{L^2} + V(f)``, with ``\|h\|_s \le 2B + 1``,
``\|L\|_{s\to s} \le M_w + B`` and ``δ_N \le K_N(2M_w + B)``; the paper now states the two-norm
setting with the ``L^1`` norm (ass:spaces).
"""
function theorem_bound_fourier_noise(Q::AbstractMatrix{CI{T}}, ξ::Real, ηs, Mw::Real) where {T}
    d = _fourier_discrete(Q)
    N = d.N
    Mwi = interval(T, Mw)
    ξi = interval(T, rationalize(ξ))
    rows = []
    for η in ηs
        ηi = interval(T, rationalize(η))
        B = gaussian_V(ξi, ηi)
        KN = exp(-2 * interval(T, π) * (N + 1) * ηi)
        δN = KN * (1 + B + Mwi)                              # lem:deltaN, ||L||_{s->s} <= 1 + B
        lift = RIM.two_norm_resolvent_lift(interval(T, 0), B, d.Rbar, δN; E_sw = 1, T = T)
        lift.R === nothing && continue
        Rs = lift.R
        hs = RIM.two_norm_fixed_point_bound(interval(T, 0), B; T = T)
        Mφ = 1 + exp(2 * interval(T, π) * ηi)
        t = _fourier_total(d, T, KN, δN, Rs, hs, Mφ)
        push!(rows, (η = η, b = B, KN = KN, δN = δN, Rs = Rs, dN = t.dN, EP = t.EP, E2 = t.E2,
                     Eμ = t.Eμ, total = t.total))
    end
    return (N = N, σ2 = d.σ2, RN = d.RN, minv = d.minv, Δ = d.Δ, εN = d.εN, rnorm = d.rnorm,
            μN = d.μN, hN = d.hN, ut = d.ut, rows = rows)
end

@doc raw"""
    theorem_bound_fourier_sobolev(Q, A, B, Mw, a; C = nothing) -> NamedTuple

Theorem 4.3 for ``φ = \cos 2πx`` with the Fourier scheme, case (i), ``\mathcal B_s = W^{m,1}``,
``m = `` `length(a)`, with the weighted seminorm ``V(f) = \sum_{j=1}^m a_j\|f^{(j)}\|_{L^1}``,
``a_m = 1``, ``a_j \ge 0``, and ``\|f\|_s = \|f\|_{L^2} + V(f)`` (Section `subsec:doubling`).
`A`, `B` are the constants of ``V(Lf) \le AV(f) + B\|f\|_{L^1}`` in that seminorm, ``A < 1``,
as `doubling_constants` returns them with their weights; `Mw` bounds ``\|L\|_{L^2\to L^2}``.

Since ``\|f^{(r)}\|_{L^1} \le \|f^{(m)}\|_{L^1} \le V(f)`` for ``1 \le r \le m`` on the circle,
``S_1 = S_2 = 1`` and ``K_N = (2/(2m-1))^{1/2}(2π)^{-m}N^{-(m-1/2)}`` (Lemma `lem:KN-sobolev`)
holds per unit of ``V``.  Then ``\|h\|_s \le 2B/(1 - A) + 1`` (Lemma 2.8),
``\|L\|_{s\to s} \le \max\{A, M_w + B\}``, ``δ_N \le K_N(\|L\|_{s\to s} + M_w)`` (Lemma
`lem:deltaN`), ``R_s`` from Proposition B.1.  For ``\|M_φ\|_s``, the Leibniz rule with
``\|φ^{(r)}\|_\infty = (2π)^r`` gives ``V(φf) \le c_0\|f\|_{L^1} + \sum_{i=1}^m c_i\|f^{(i)}\|_{L^1}``,
``c_i = \sum_{j=\max(i,1)}^m a_j\binom ji(2π)^{j-i}``, and ``\|φf\|_{L^2} \le \|f\|_{L^2}``, so
``\|M_φ\|_s \le \max\{1 + c_0, C\}`` with ``C`` the smaller of ``\sum_{i\ge1}c_i`` (from
``\|f^{(i)}\|_{L^1} \le V(f)``) and ``\max_{i\ge1}c_i/a_i`` (from ``a_i\|f^{(i)}\|_{L^1} \le V(f)``,
when every ``a_i > 0``).  For ``a = (0, …, 0, 1)`` this is
``\max\{1 + (2π)^m, (1 + 2π)^m - (2π)^m\}``.  All of it in interval arithmetic of type `T`
from the exact `Float64` weights.

With `C` the coefficient matrix of the map (`doubling_coefficient_matrix(m)`, upper bounds
``c_{j,i}`` with ``\|(Lf)^{(j)}\|_{L^1} \le \sum_i c_{j,i}\|f^{(i)}\|_{L^1}``), the norms
of ``h`` are also bounded directly.  From ``h = Lh`` and ``\|h\|_{L^1} = 1``,
``(1 - c_{j,j})\|h^{(j)}\|_{L^1} \le \sum_{i<j}c_{j,i}\|h^{(i)}\|_{L^1}``, so
``\|h^{(j)}\|_{L^1} \le x_j`` with ``x_0 = 1``, ``x_j = \sum_{i<j}c_{j,i}x_i/(1 - c_{j,j})``;
``\|h\|_{L^2} \le \|h\|_\infty \le 1 + x_1``.  Then
``\|h\|_s \le 1 + x_1 + \sum_ja_jx_j`` and, by the Leibniz rule,
``\|φh\|_s \le 1 + x_1 + \sum_ja_j\sum_{i\le j}\binom ji(2π)^{j-i}x_i``, and
``\|\hatφh\|_s \le \|φh\|_s + \|h\|_s`` since ``|μ| \le \|φ\|_\infty = 1``; each is used
where it is smaller than the bound through ``(A, B)`` and ``\|M_φ\|_s``.  The matrix must be
the one of the map whose operator `Q` discretises; nothing here checks that.
"""
function theorem_bound_fourier_sobolev(Q::AbstractMatrix{CI{T}}, A::Real, B::Real, Mw::Real,
                                       a::AbstractVector{<:Real}; C = nothing) where {T}
    m = length(a)
    m >= 1 || throw(ArgumentError("need at least one weight"))
    a[end] == 1 || throw(ArgumentError("the top weight a_m must be 1, got $(a[end])"))
    all(>=(0), a) || throw(ArgumentError("the weights must be nonnegative, got $a"))
    d = _fourier_discrete(Q)
    N = d.N
    Ai, Bi, Mwi = interval(T, A), interval(T, B), interval(T, Mw)
    sup(Ai) < 1 || error("need A < 1")
    π_ = interval(T, π)
    KN = sqrt(interval(T, 2) / (2m - 1)) / (2π_)^m / interval(T, N)^(interval(T, 2m - 1) / 2)
    Ls = max(Ai, Mwi + Bi)
    δN = KN * (Ls + Mwi)
    DN = (1 - Ai) * (1 - d.Rbar * δN) - Bi * d.Rbar * δN
    sup(-DN) < 0 || error("D_N not positive at N = $N")
    Rs = ((1 - Ai + Bi) * d.Rbar * max(1 - Ai, δN) / DN + 1) / (1 - Ai)
    hs = 2Bi / (1 - Ai) + 1
    Mφ = multiplication_bound_sobolev(a, T)
    φhs = Mφ * hs
    φhats = (Mφ + 1) * hs
    if C !== nothing
        size(C, 1) >= m + 1 || throw(ArgumentError("C must have rows j = 0, …, $m"))
        x = Vector{Interval{T}}(undef, m + 1)
        x[1] = interval(T, 1)
        for j in 1:m
            cjj = interval(T, C[j+1, j+1])
            sup(cjj) < 1 || error("c_{$j,$j} = $(C[j+1, j+1]) is not below 1")
            x[j+1] = sum(interval(T, C[j+1, i+1]) * x[i+1] for i in 0:j-1) / (1 - cjj)
        end
        twoπ = 2 * interval(T, π)
        hL2 = 1 + x[2]
        hs = min(hs, hL2 + sum(interval(T, a[j]) * x[j+1] for j in 1:m))
        φhs = min(φhs, hL2 + sum(interval(T, a[j]) * binomial(big(j), big(i)) * twoπ^(j - i) * x[i+1]
                                 for j in 1:m for i in 0:j))
        φhats = min(φhats, φhs + hs)
    end
    t = _fourier_total(d, T, KN, δN, Rs, hs, Mφ; φhs = φhs, φhats = φhats)
    return (N = N, σ2 = d.σ2, RN = d.RN, minv = d.minv, Δ = d.Δ, εN = d.εN, rnorm = d.rnorm,
            μN = d.μN, hN = d.hN, ut = d.ut, KN = KN, δN = δN, DN = DN, Rs = Rs, hs = hs, Mφ = Mφ,
            φhs = φhs, φhats = φhats, dN = t.dN, EP = t.EP, E2 = t.E2, Eμ = t.Eμ, total = t.total)
end

@doc raw"""
    multiplication_bound_sobolev(a, T = BigFloat) -> Interval{T}

The bound ``\max\{1 + c_0, C\}`` on ``\|M_φ\|_s`` for ``φ = \cos 2πx`` in the weighted
seminorm of the weights `a` of [`theorem_bound_fourier_sobolev`](@ref), whose docstring has
the derivation.
"""
function multiplication_bound_sobolev(a::AbstractVector{<:Real}, ::Type{T} = BigFloat) where {T}
    m = length(a)
    twoπ = 2 * interval(T, π)
    w = [interval(T, a[j]) for j in 1:m]
    c(i) = sum(w[j] * binomial(big(j), big(i)) * twoπ^(j - i) for j in max(i, 1):m)
    cs = [c(i) for i in 1:m]
    C = sum(cs)
    if all(>(0), a)
        C = min(C, maximum(cs[i] / w[i] for i in 1:m))
    end
    return max(1 + c(0), C)
end

@doc raw"""
    theorem_bound_fourier_strip(Q, certs, Mw; Ms = 0:400) -> NamedTuple

Theorem 4.3 for ``φ = \cos 2πx`` with the Fourier scheme, case (i) of (H1), in the strip
space of `sections/appendix-strip.tex`: ``\mathcal B_s = \mathcal A_ρ``,
``V(f) = \sum_{j\ne0}e^{2π|j|ρ}|\hat f_j|``, ``\|f\|_s = \|f\|_{L^1} + V(f)``, ``S_1 = S_2 = 1``,
``E_{s\to w} = 1``, weak space ``L^2``.  `certs` is a list of `AnnulusCompatibility`
certificates of RigorousInvariantMeasures for the map that `Q` discretises, one per geometry
``(r, ρ, R)`` to try; `Mw` bounds ``\|L\|_{L^2\to L^2}``.  For each certificate and each
``M`` in `Ms`, all from RigorousInvariantMeasures:

* ``A = A_M``, ``B = A_M + B'_M`` from `annulus_dfly_l1` (cor:strip-LY-L1); the ``M`` with
  ``A \ge 1`` are skipped;
* ``K_N = e^{-2π(N+1)ρ}`` (Lemma `lem:KN-analytic`) and ``δ_N`` from
  `annulus_galerkin_defect` (lem:strip-deltaN) with `M_w = Mw`;
* ``D_N`` and ``R_s`` from `two_norm_resolvent_lift` with ``E_{s\to w} = 1`` (Proposition
  B.1), skipped when ``D_N > 0`` is not certified; ``\|h\|_s`` from
  `two_norm_fixed_point_bound` (Lemma 2.8);
* ``\|M_φ\|_s \le \|φ\|_\infty + \|φ\|_{\mathcal A_ρ} = 1 + e^{2πρ}``,
  ``\|φh\|_s \le \|M_φ\|_s\|h\|_s`` and ``\|\hatφh\|_s \le (\|M_φ\|_s + 1)\|h\|_s``.

The discrete part is computed once.  Returned are the discrete quantities and, in `best`,
the certificate and ``M`` with the smallest bound, with all the constants; `nfeasible`
counts the pairs with ``A < 1`` and ``D_N > 0``.  Everything is in interval arithmetic of
type `T`.
"""
function theorem_bound_fourier_strip(Q::AbstractMatrix{CI{T}}, certs, Mw::Real;
                                     Ms = 0:400) where {T}
    d = _fourier_discrete(Q)
    N = d.N
    twoπ = 2 * interval(T, π)
    best = nothing
    nfeasible = 0
    for C in certs
        ρ = interval(T, C.G.ρ)
        KN = exp(-twoπ * (N + 1) * ρ)
        δN = RIM.annulus_galerkin_defect(C, N; M_w = Mw, T = T)
        Mφ = 1 + exp(twoπ * ρ)
        for M in Ms
            c = RIM.annulus_dfly_l1(C, M; T = T)
            A = c.A_M
            sup(A) < 1 || continue
            B = A + c.Bp_M
            lift = RIM.two_norm_resolvent_lift(A, B, d.Rbar, δN; E_sw = 1, T = T)
            lift.R === nothing && continue
            nfeasible += 1
            hs = RIM.two_norm_fixed_point_bound(A, B; T = T)
            t = _fourier_total(d, T, KN, δN, lift.R, hs, Mφ)
            if best === nothing || sup(t.total) < sup(best.total)
                best = (cert = C, M = M, A = A, B = B, KN = KN, δN = δN, DN = lift.D, Rs = lift.R,
                        hs = hs, Mφ = Mφ, dN = t.dN, EP = t.EP, E2 = t.E2, Eμ = t.Eμ, total = t.total)
            end
        end
    end
    return (N = N, σ2 = d.σ2, RN = d.RN, minv = d.minv, Δ = d.Δ, εN = d.εN, rnorm = d.rnorm,
            μN = d.μN, hN = d.hN, ut = d.ut, best = best, nfeasible = nfeasible)
end
