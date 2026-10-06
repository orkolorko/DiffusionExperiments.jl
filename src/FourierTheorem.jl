# Theorem 4.3 (sections/error.tex) for the Fourier scheme of Appendix A, phi = cos 2 pi x:
# P_w = 1, Rbar = max{1, R_N}, E_III = 0, k_N = 0. The matrix Q of Q_N = Pi_N L Pi_N is
# an enclosure indexed by j = -N:N; it comes from FourierNoise.jl (Lanford's map with
# noise, exact entries), from AnalyticCircleMap.jl, or from PlateauExperiment.
#
#   case (ii), A_eta:   theorem_bound_fourier_noise(Q, xi, etas, Mw)
#   case (i),  W^{3,1}: theorem_bound_fourier_sobolev(Q, A, B, Mw)
#
# Both share _fourier_discrete, which computes everything that lives in U_N.

export theorem_bound_fourier_noise, theorem_bound_fourier_sobolev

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
# K_N, delta_N, R_s, ||h||_s, ||M_phi||_s.
function _fourier_total(d, ::Type{T}, KN, δN, Rs, hs, Mφ) where {T}
    φw = sqrt(interval(T, 1) / 2)
    φinf = interval(T, 1)
    φhs = Mφ * hs
    φhats = (Mφ + φinf) * hs
    dN = d.Rbar * (δN * hs + d.εN)
    cN = φw * dN
    ΔN = KN * φhs + φinf * dN + cN * (d.hNw + dN) + d.μabs * dN
    EP = 2 * φw * d.Rbar * (δN * Rs * φhats + ΔN + d.rnorm)
    E2 = φinf * φw * dN
    Eμ = cN * (2d.μabs + cN)
    return (dN = dN, EP = EP, E2 = E2, Eμ = Eμ, total = EP + E2 + Eμ)
end

@doc raw"""
    theorem_bound_fourier_noise(Q, ξ, ηs, Mw) -> NamedTuple

Theorem 4.3 for ``φ = \cos 2πx`` with the Fourier scheme, case (ii):
``\|f\|_s = \|f\|_{L^2} + V(f)``, ``V(f) = \sum_{j\ne0}e^{2π|j|η}|\hat f_j|``,
``A = 0``, ``B = V(ρ_ξ)`` (``ξ`` the standard deviation on the circle of length 1),
``S_1 = S_2 = 1``; ``\|h\|_s \le 2B + 1`` (Lemma 2.5), ``\|L\|_{s\to s} \le M_w + B``,
``δ_N \le K_N(2M_w + B)`` with ``K_N = e^{-2π(N+1)η}``, ``R_s`` from Proposition B.1,
``\|M_φ\|_s \le 1 + e^{2πη}``. `ηs` is a list of strip widths; the bound is returned for each.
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
        δN = KN * (2Mwi + B)
        DN = 1 - d.Rbar * δN - B * d.Rbar * δN               # Proposition B.1 with A = 0
        sup(-DN) < 0 || continue
        Rs = (1 + B) * d.Rbar * max(interval(T, 1), δN) / DN + 1
        hs = 2B + 1
        Mφ = 1 + exp(2 * interval(T, π) * ηi)
        t = _fourier_total(d, T, KN, δN, Rs, hs, Mφ)
        push!(rows, (η = η, b = B, KN = KN, δN = δN, Rs = Rs, dN = t.dN, EP = t.EP, E2 = t.E2,
                     Eμ = t.Eμ, total = t.total))
    end
    return (N = N, σ2 = d.σ2, RN = d.RN, minv = d.minv, Δ = d.Δ, εN = d.εN, rnorm = d.rnorm,
            μN = d.μN, hN = d.hN, ut = d.ut, rows = rows)
end

@doc raw"""
    theorem_bound_fourier_sobolev(Q, A, B, Mw; m = 3) -> NamedTuple

Theorem 4.3 for ``φ = \cos 2πx`` with the Fourier scheme, case (i), ``\mathcal B_s = W^{m,1}``
with ``V(f) = \|f^{(m)}\|_{L^1}`` and ``\|f\|_s = \|f\|_{L^2} + V(f)``, so ``S_1 = S_2 = 1``
(Section `subsec:doubling`). `A`, `B` are the constants of ``V(Lf) \le AV(f) + B\|f\|_{L^1}``,
``A < 1``; `Mw` bounds ``\|L\|_{L^2\to L^2}``. Then ``\|h\|_s \le 2B/(1 - A) + 1`` (Lemma 2.5),
``\|L\|_{s\to s} \le \max\{A, M_w + B\}``, ``K_N = (2/(2m-1))^{1/2}(2π)^{-m}N^{-(m-1/2)}``
(Lemma `lem:KN-sobolev`), ``δ_N \le K_N(\|L\|_{s\to s} + M_w)`` (Lemma `lem:deltaN`), ``R_s``
from Proposition B.1, and, by the Leibniz rule with ``\|f^{(r)}\|_{L^1} \le V(f)`` for
``1 \le r < m``, ``\|M_φ\|_s \le \max\{1 + (2π)^m, (1 + 2π)^m - (2π)^m\}`` (``1 + 8π^3`` for
``m = 3``).
"""
function theorem_bound_fourier_sobolev(Q::AbstractMatrix{CI{T}}, A::Real, B::Real, Mw::Real;
                                       m::Integer = 3) where {T}
    m >= 1 || throw(ArgumentError("need m >= 1"))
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
    Mφ = max(1 + (2π_)^m, (1 + 2π_)^m - (2π_)^m)
    t = _fourier_total(d, T, KN, δN, Rs, hs, Mφ)
    return (N = N, σ2 = d.σ2, RN = d.RN, minv = d.minv, Δ = d.Δ, εN = d.εN, rnorm = d.rnorm,
            μN = d.μN, hN = d.hN, ut = d.ut, KN = KN, δN = δN, DN = DN, Rs = Rs, hs = hs,
            dN = t.dN, EP = t.EP, E2 = t.E2, Eμ = t.Eμ, total = t.total)
end
