# The Fourier--Galerkin matrix of the transfer operator of an analytic map T of the circle,
# Q_{jk} = int_0^1 e^{2 pi i k y} e^{-2 pi i j T(y)} dy, |j|, |k| <= K, enclosed.
#
# RigorousInvariantMeasures assembles it as discrete coefficients from N samples (FourierAdjoint,
# with T evaluated on interval sample points and the FFT rounding enclosed). The aliasing error
# of the discrete coefficients is added here: f_j = e^{-2 pi i j T} is analytic on the strip
# |Im y| <= s, where |Im T| <= psi(s), so |f_j| <= e^{2 pi |j| psi(s)} there and, by Cauchy's
# estimate on the lines Im y = -+s, |\hat f_j(n)| <= e^{2 pi |j| psi(s) - 2 pi |n| s}. For
# |l| <= K and q != 0, |l + qN| >= |q|N - K, hence
#
#   sum_{q != 0} |\hat f_j(l + qN)| <= 2 e^{2 pi |j| psi(s) - 2 pi (N - K) s} / (1 - e^{-2 pi N s}).
#
# Each row j takes the s in the given list that minimises this.

export strip_aliasing_bound, circle_map_matrix

@doc raw"""
    strip_aliasing_bound(j, K, N, ψs, s) -> Interval

``2e^{2π|j|ψ(s) - 2π(N - K)s}/(1 - e^{-2πNs})``, a bound on ``|\hat f_j(\ell) - \hat f_{j,N}(\ell)|``
for ``|\ell| \le K``, ``f_j = e^{-2πijT}``, given ``ψs \ge \sup_{|\operatorname{Im} y| \le s}|\operatorname{Im} T(y)|``.
"""
function strip_aliasing_bound(j::Integer, K::Integer, N::Integer, ψs::Interval{T}, s::Interval{T}) where {T}
    N > K || throw(ArgumentError("need N > K"))
    π2 = 2 * interval(T, π)
    return 2 * exp(π2 * abs(j) * ψs - π2 * (N - K) * s) / (1 - exp(-π2 * N * s))
end

@doc raw"""
    circle_map_matrix(Tmap, ψ, K; N = 8K, ss = 0.01:0.01:2.0, T = BigFloat) -> Matrix{Complex{Interval{T}}}

The enclosed Galerkin matrix of the transfer operator of `Tmap`, an analytic lift of a circle
map (``e^{2πi\,\mathrm{Tmap}}`` must be 1-periodic), indexed by ``j, k = -K:K``. `ψ(s)` must
return an interval upper bound on ``|\operatorname{Im}\mathrm{Tmap}|`` on the strip
``|\operatorname{Im} y| \le s``; the aliasing of row ``j`` is `strip_aliasing_bound` at the best
``s`` in `ss`.
"""
function circle_map_matrix(Tmap, ψ, K::Integer; N::Integer = 8K, ss = 0.01:0.01:2.0, T = BigFloat)
    B = FourierAdjoint(K, N)
    P = RIM.assemble(B, Tmap)                       # layout [0:K; -K:-1]
    pos(j) = j >= 0 ? j + 1 : j + 2K + 2
    svals = [interval(T, rationalize(s)) for s in ss]
    ψvals = [interval(T, ψ(s)) for s in svals]
    Q = Matrix{Complex{Interval{T}}}(undef, 2K + 1, 2K + 1)
    for j = -K:K
        A = minimum(sup, [strip_aliasing_bound(j, K, N, ψvals[i], svals[i]) for i in eachindex(svals)])
        e = interval(T, -A, A)
        for k = -K:K
            x = P[pos(j), pos(k)]
            Q[j+K+1, k+K+1] = complex(interval(T, inf(real(x)), sup(real(x))) + e,
                                      interval(T, inf(imag(x)), sup(imag(x))) + e)
        end
    end
    return Q
end
