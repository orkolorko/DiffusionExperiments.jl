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

export lanford_noise_matrix, gaussian_L2, galerkin_noise_matrix

# The ball of `x` as an interval of `T`. The midpoint and the radius are converted to
# BigFloat by rounding to nearest, which moves each by at most half an ulp of the result;
# the radius is widened by one ulp of each, so the interval contains the ball whatever
# Arb's precision is.
function _arb_to_interval(x::ArbReal, ::Type{T}) where {T}
    m = BigFloat(ArbNumerics.midpoint(x))
    r = BigFloat(ArbNumerics.radius(x))
    w = interval(BigFloat, r) + interval(BigFloat, eps(m)) + interval(BigFloat, eps(r))
    return interval(T, m) + interval(T, -sup(w), sup(w))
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

@doc raw"""
    gaussian_L2(ξ; T = BigFloat) -> Interval

``\|ρ_ξ\|_{L^2(\mathbb T)} = (\sum_j e^{-4π^2ξ^2j^2})^{1/2}`` for the periodised Gaussian of standard
deviation ``ξ`` on the circle of length 1, with ``ξ`` the interval of the nearest rational: terms up
to ``J``, then ``\sum_{j>J}e^{-aj^2} \le \int_J^\infty e^{-at^2}\,dt \le e^{-aJ^2}/(2aJ)`` on each side.
It bounds ``M_w = \|N_ξ L_T\|_{L^2\to L^2}`` for any ``T``, since ``L_T`` contracts ``L^1``.
"""
function gaussian_L2(ξ::Real; T = BigFloat)
    a = 4 * interval(T, π)^2 * interval(T, rationalize(ξ))^2
    J = ceil(Int, sqrt(200 / inf(a)))
    s = 1 + 2 * sum(exp(-a * j^2) for j = 1:J) + 2 * exp(-a * J^2) / (2a * J)
    return sqrt(s)
end

@doc raw"""
    galerkin_noise_matrix(P, ξ, N; T = Float64) -> Matrix{Complex{Interval{T}}}

The enclosure of the matrix of ``N_ξ L_T`` at frequency ``N``, indexed ``j, k = -N:N``, from a
`BallMatrix` `P` enclosing the Galerkin matrix of ``L_T`` at a frequency ``K \ge N`` in the layout
``[0:K; -K:-1]`` (as `PlateauExperiment.deterministic_discretized` returns it, aliasing included).
Row ``j`` is multiplied by ``\hatρ_j = e^{-2π^2ξ^2j^2}``, ``ξ`` the standard deviation on the
circle of length 1, entered as the interval of the nearest rational. The entries of `P` for
``|j|, |k| \le N`` are those of the Galerkin matrix at frequency ``N``, so one `P` serves every
``N \le K`` and every ``ξ``.
"""
function galerkin_noise_matrix(P::BallMatrix, ξ::Real, N::Integer; T = Float64)
    K = (size(P.c, 1) - 1) ÷ 2
    N <= K || throw(ArgumentError("N = $N exceeds the frequency K = $K of P"))
    pos(j) = j >= 0 ? j + 1 : j + 2K + 2
    ξi = interval(T, rationalize(ξ))
    π_ = interval(T, π)
    Q = Matrix{CI{T}}(undef, 2N + 1, 2N + 1)
    for j = -N:N
        d = exp(-2 * π_^2 * ξi^2 * j^2)
        for k = -N:N
            c = P.c[pos(j), pos(k)]
            rr = interval(T, -P.r[pos(j), pos(k)], P.r[pos(j), pos(k)])   # the disk lies in the box
            Q[j+N+1, k+N+1] = complex(d * (interval(T, real(c)) + rr), d * (interval(T, imag(c)) + rr))
        end
    end
    return Q
end
