# Theorem 4.3 (sections/error.tex) for the Fourier scheme of Appendix A, case (ii)
# of (H1): L = N_xi L_T on the circle, N_xi convolution with the periodised
# Gaussian of standard deviation xi, strong space A_eta (weighted l^1 on Fourier
# coefficients, Definition A.2), weak space L^2. The resolvent R_s is
# Proposition B.1 with a = 0.
#
# The matrix of Q_N = Pi_N L Pi_N is computed EXACTLY, entry by entry, for
# T(x) = 2.5x - 0.5x^2 (Lanford's map): the Fourier coefficient of L_T e_k at j is
#
#     int_0^1 exp(i pi j x^2 + i pi (2k - 5j) x) dx,
#
# a Fresnel integral, enclosed through Arb's complex erf. FFT sampling would add
# an aliasing error which, since L_T e_k jumps at 0 on the circle, does not decay
# geometrically.

using ArbNumerics: ArbNumerics, ArbReal, ArbComplex, setworkingprecision

export lanford_noise_matrix, theorem_bound_fourier_noise

const CI{T} = Complex{Interval{T}}

function _arb_to_interval(x::ArbReal, ::Type{T}) where {T}
    m = BigFloat(ArbNumerics.midpoint(x))
    r = BigFloat(ArbNumerics.radius(x))
    return interval(T, m) + interval(T, -r, r)
end
_arb_to_interval(z::ArbComplex, ::Type{T}) where {T} =
    complex(_arb_to_interval(real(z), T), _arb_to_interval(imag(z), T))

# int_0^1 exp(i (a x^2 + b x)) dx for a != 0, with a = pi j, b = pi (2k - 5j):
# complete the square, then int_0^X exp(-beta^2 s^2) ds = sqrt(pi)/(2 beta) erf(beta X)
# with beta^2 = -i a.
function _fresnel(j::Integer, k::Integer)
    if j == 0
        return k == 0 ? ArbComplex(1) : ArbComplex(0)
    end
    a = ArbReal(π) * j
    b = ArbReal(π) * (2k - 5j)
    c = b / (2a)
    β = sqrt(ArbComplex(0, -1) * a)
    F = sqrt(ArbReal(π)) / (2β) * (ArbNumerics.erf(β * (1 + c)) - ArbNumerics.erf(β * c))
    return exp(ArbComplex(0, -1) * b^2 / (4a)) * F
end

@doc raw"""
    lanford_noise_matrix(N, ξ; T = BigFloat) -> Matrix{Complex{Interval{T}}}

Enclosure of the matrix of ``\Pi_N N_ξ L_T \Pi_N`` on ``e_j = e^{2πijx}``,
``|j| \le N``, index ``j + N + 1``; entry ``(j, k)`` is
``e^{-2π^2ξ^2j^2}\int_0^1 e_k\,\overline{e_j\circ T}``. Arb works at the current
`BigFloat` precision.
"""
function lanford_noise_matrix(N::Integer, ξ::Real; T = BigFloat)
    setworkingprecision(ArbReal, bits = precision(BigFloat))
    setworkingprecision(ArbComplex, bits = precision(BigFloat))
    n = 2N + 1
    Q = Matrix{CI{T}}(undef, n, n)
    ξr = rationalize(ξ)
    ξa = ArbReal(numerator(ξr)) / ArbReal(denominator(ξr))
    for j = -N:N
        g = exp(-2 * ArbReal(π)^2 * ξa^2 * j^2)
        for k = -N:N
            Q[j+N+1, k+N+1] = _arb_to_interval(g * _fresnel(j, k), T)
        end
    end
    return Q
end

_absc(z::CI) = sqrt(real(z)^2 + imag(z)^2)
_norm2(v::AbstractVector{<:CI{T}}) where {T} = sqrt(sum(real(z)^2 + imag(z)^2 for z in v))

# B = V(rho_xi) = sum_{j != 0} exp(2 pi eta |j| - 2 pi^2 xi^2 j^2): terms up to J,
# then a geometric tail once the ratio exp(2 pi eta - 2 pi^2 xi^2 (2j+1)) is below 1/2.
const _GV_CACHE = Dict{Any,Any}()
gaussian_V(ξ::Interval{T}, η::Interval{T}) where {T} =
    get!(() -> _gaussian_V(ξ, η), _GV_CACHE, (T, precision(T), sup(ξ), sup(η)))
function _gaussian_V(ξ::Interval{T}, η::Interval{T}) where {T}
    π_ = interval(T, π)
    term(j) = exp(2π_ * η * j - 2π_^2 * ξ^2 * j^2)
    J = 4
    while sup(exp(2π_ * η - 2π_^2 * ξ^2 * (2J + 1))) >= 0.5
        J += 1
    end
    s = 2 * sum(term(j) for j = 1:J)
    ratio = exp(2π_ * η - 2π_^2 * ξ^2 * (2J + 3))
    return s + 2 * term(J + 1) / (1 - ratio)
end

@doc raw"""
    theorem_bound_fourier_noise(Q, ξ, ηs, Mw) -> NamedTuple

Theorem 4.3 for ``φ = \cos 2πx`` with the Fourier scheme (``P_w = 1``,
``\bar R_N = \max\{1, R_N\}``, ``E_{\mathrm{III}} = 0``, ``k_N = 0``), case (ii):
``\|f\|_s = \|f\|_{L^2} + V(f)``, ``V(f) = \sum_{j\ne0}e^{2π|j|η}|\hat f_j|``,
``A = 0``, ``B = V(ρ_ξ)``, ``S_1 = S_2 = 1``; ``\|h\|_s \le 2B + 1`` (Lemma 2.5),
``\|L\|_{s\to s} \le M_w + B``, ``δ_N \le K_N(2M_w + B)`` with ``K_N = e^{-2π(N+1)η}``,
``R_s`` from Proposition B.1, ``\|M_φ\|_s \le 1 + e^{2πη}``. `ηs` is a list of strip
widths; the bound is returned for each.
"""
function theorem_bound_fourier_noise(Q::AbstractMatrix{CI{T}}, ξ::Real, ηs, Mw::Real) where {T}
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

    # R_N on U_N^0 = span{e_j : j != 0}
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

    φw = sqrt(interval(T, 1) / 2)
    φinf = interval(T, 1)
    hNw = _norm2(hN)
    μabs = _absc(μN)
    Mwi = interval(T, Mw)
    ξi = interval(T, rationalize(ξ))
    rows = []
    for η in ηs
        ηi = interval(T, rationalize(η))
        B = gaussian_V(ξi, ηi)
        KN = exp(-2 * interval(T, π) * (N + 1) * ηi)
        δN = KN * (2Mwi + B)
        DN = 1 - Rbar * δN - B * Rbar * δN               # Proposition B.1 with A = 0
        sup(-DN) < 0 || continue
        Rs = (1 + B) * Rbar * max(interval(T, 1), δN) / DN + 1
        hs = 2B + 1
        Mφ = 1 + exp(2 * interval(T, π) * ηi)
        φhs = Mφ * hs
        φhats = (Mφ + φinf) * hs
        dN = Rbar * (δN * hs + εN)
        cN = φw * dN
        ΔN = KN * φhs + φinf * dN + cN * (hNw + dN) + μabs * dN
        EP = 2 * φw * Rbar * (δN * Rs * φhats + ΔN + rnorm)
        E2 = φinf * φw * dN
        Eμ = cN * (2μabs + cN)
        push!(rows, (η = η, b = B, KN = KN, δN = δN, Rs = Rs, dN = dN, EP = EP, E2 = E2,
                     Eμ = Eμ, total = EP + E2 + Eμ))
    end
    return (N = N, σ2 = σ2, RN = RN, minv = minv, Δ = Δ, εN = εN, rnorm = rnorm, μN = μN,
            hN = hN, ut = ut, rows = rows)
end
