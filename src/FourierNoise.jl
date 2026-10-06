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

export lanford_noise_matrix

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
