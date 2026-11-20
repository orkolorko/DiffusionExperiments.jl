# Theorem 4.3 (sections/error.tex) for the Chebyshev scheme of Appendix C
# (sections/appendix-single-space.tex), case (iii) of (H1).
#
# Conventions, as in the paper. t = 2x - 1 on [-1,1], f = sum_k c_k T_k(t), the
# coefficient vector stores c_k at index k+1. ell(f) = (1/2) int f dt, the
# normalised Lebesgue mean. Two norms:
#
#   weak    ||f||_w^2   = (pi/2) c_0^2 + (pi/4) sum_{k>=1} c_k^2     (L^2, Chebyshev weight)
#   strong  ||f||_rho^2 = sum_k c_k^2 rho^(2k)                        (E_{rho,2})
#
# The discretisation is Pt_N f = Pi_N f + ell((I - Pi_N) f) 1, with Pi_N the
# truncation at degree N, and Q_N = Pt_N L Pt_N. RigorousInvariantMeasures
# assembles the INTERPOLATION matrix at the N+1 Chebyshev extrema; it differs from
# the truncation matrix by the aliased tail (Trefethen, ATAP, Thm 4.2), which is
# bounded below from the Bernstein geometry of the map.
#
# All scalar bounds are interval enclosures; `sup` is taken at the end.

export BernsteinGeometry, single_space_certificate, theorem_bound_chebyshev,
       cheb_product, ell_covector, chebyshev_operator, chebyshev_observable

# --- coefficients and norms ---------------------------------------------------

_iv(::Type{T}, x) where {T} = interval(T, x)
_pi(::Type{T}) where {T} = interval(T, π)

"`ell(T_k) = 1/(1-k^2)` for even `k`, `0` for odd `k`."
ellT(::Type{T}, k::Integer) where {T} =
    iseven(k) ? _iv(T, 1) / _iv(T, 1 - k^2) : _iv(T, 0)

ell_covector(::Type{T}, n::Integer) where {T} = [ellT(T, k) for k = 0:n-1]

ell_of(c::AbstractVector{Interval{T}}) where {T} =
    sum(ellT(T, k - 1) * c[k] for k in eachindex(c))

"Coefficients of the product of two Chebyshev series."
function cheb_product(a::AbstractVector{S}, b::AbstractVector{S}) where {S}
    c = [zero(a[1]) for _ = 1:(length(a)+length(b)-1)]
    @inbounds for i = 0:length(a)-1, j = 0:length(b)-1
        t = a[i+1] * b[j+1] / 2
        c[i+j+1] += t
        c[abs(i - j)+1] += t
    end
    return c
end

function norm_weak(c::AbstractVector{Interval{T}}) where {T}
    s = (_pi(T) / 2) * c[1]^2
    for k = 2:length(c)
        s += (_pi(T) / 4) * c[k]^2
    end
    return sqrt(s)
end

function norm_rho(c::AbstractVector{Interval{T}}, ρ::Interval{T}) where {T}
    s = _iv(T, 0)
    for k = 1:length(c)
        s += c[k]^2 * ρ^(2(k - 1))
    end
    return sqrt(s)
end

"`sum_k |c_k| r^k`, which bounds `sup_{E_r} |f|` since `|T_k| <= r^k` there."
sup_on_ellipse(c::AbstractVector{Interval{T}}, r::Interval{T}) where {T} =
    sum(abs(c[k]) * r^(k - 1) for k = 1:length(c))

# (sum_{k>K} ell_k^2 rho^{-2k})^{1/2}, the norm of ell on the tail in E_{rho,2}:
# |ell_k| <= 1/((K+1)^2-1) for k > K >= 1.
lam_tail(::Type{T}, K::Integer, ρ::Interval{T}) where {T} =
    ρ^(-(K + 1)) / (_iv(T, (K + 1)^2 - 1) * sqrt(1 - ρ^(-2)))

# (sum_{k>K} ell_k^2)^{1/2} <= (sum_{j>=K} j^{-4})^{1/2} <= (K^-4 + 1/(3K^3))^{1/2}
sig_tail(::Type{T}, K::Integer) where {T} =
    sqrt(_iv(T, 1) / _iv(T, K)^4 + _iv(T, 1) / (3 * _iv(T, K)^3))

# --- geometry -------------------------------------------------------------------

@doc raw"""
    BernsteinGeometry(r, D; T = BigFloat)

The triple of Assumption C.2: inverse branches map ``E_R`` into ``E_r`` and
``\sup_{E_R}|Lf| \le W \sup_{E_r}|f|``. `R` and `W` come from
`RigorousInvariantMeasures.bernstein_geometry`, which returns a certified lower
bound for `R` and an upper bound for `W`.
"""
struct BernsteinGeometry{T}
    r::Interval{T}
    R::Interval{T}
    W::Interval{T}
end

function BernsteinGeometry(r::Real, D; T = BigFloat, n = 512)
    R, W = RIM.bernstein_geometry(Eρ(r), D; n = n)
    return BernsteinGeometry{T}(_iv(T, r), _iv(T, R), _iv(T, W))
end

@doc raw"""
    chebyshev_operator(D, ρ, N; T = BigFloat) -> Matrix{Interval{T}}

The matrix of the interpolated transfer operator of the dynamic `D` at the ``N+1``
Chebyshev points, entry ``(k, j)`` the ``k``-th interpolation coefficient of
``LT_j``, enclosed in interval arithmetic at the current `BigFloat` precision by
`RigorousInvariantMeasures.assemble`; the preimages are computed to
``2^{-\lfloor 0.9p\rfloor}`` at precision ``p``. `N` must be a power of two, which
the certified FFT of the transform needs. The truncated operator of Appendix C
differs from it by the aliasing of Lemma C.4, which [`apply_QN`](@ref) and
[`meanzero_resolvent_bound`](@ref) add.
"""
function chebyshev_operator(D, ρ::Real, N::Integer; T = BigFloat)
    ϵ = BigFloat(2)^(-round(Int, 0.9 * precision(BigFloat)))
    return RIM.assemble(Chebyshev(N, Eρ(ρ); T = T), D; ϵ = ϵ, max_iter = 400, T = T)
end

@doc raw"""
    chebyshev_observable(kind, N, ρ) -> (c, τ)

Enclosures `c` of the Chebyshev coefficients, in ``t = 2x - 1``, of the observable up
to degree ``N``, and `τ` bounding ``\sum_{k>N}|c_k|ρ^k``, the input `τφ` of
[`theorem_bound_chebyshev`](@ref).

- `:x2`, ``φ(x) = x^2 = \tfrac38 + \tfrac12T_1 + \tfrac18T_2``, exactly, `τ = 0`.
- `:cos`, ``φ(x) = \cos 2πx = -\cos πt = -J_0(π) - 2\sum_{m\ge1}(-1)^mJ_{2m}(π)T_{2m}``
  (Jacobi–Anger), the Bessel values enclosed by Arb at the current precision; with
  ``|J_k(π)| \le (π/2)^k/k!``, ``τ = 2a^{N+1}/((N+1)!\,(1 - a/(N+2)))``,
  ``a = πρ/2``, valid for ``a < N + 2``.
"""
function chebyshev_observable(kind::Symbol, N::Integer, ρ::Interval{T}) where {T}
    kind == :x2 && return [_iv(T, 3) / 8, _iv(T, 1) / 2, _iv(T, 1) / 8], _iv(T, 0)
    kind == :cos || throw(ArgumentError("observable must be :x2 or :cos, got $kind"))
    setworkingprecision(ArbReal, bits = precision(BigFloat))
    c = [_iv(T, 0) for _ = 0:N]
    for k = 0:2:N
        J = _arb_to_interval(ArbNumerics.besselj(ArbReal(k), ArbReal(π)), T)
        c[k+1] = k == 0 ? -J : -2 * (-1)^(k ÷ 2) * J
    end
    a = _pi(T) * ρ / 2
    sup(a) < N + 2 || throw(ArgumentError("the tail bound needs pi rho/2 < N + 2"))
    τ = 2 * a^(N + 1) / _iv(T, factorial(big(N + 1))) / (1 - a / (N + 2))
    return c, τ
end

"``C_2 = 2W(1-(r/ρ)^2)^{-1/2} \\ge \\|L\\|_{E_{ρ,2} \\to E_{R,2}}``, Lemma C.3."
C2(G::BernsteinGeometry{T}, ρ::Interval{T}) where {T} = 2 * G.W / sqrt(1 - (G.r / ρ)^2)

# sum_{m>N} |c_m(Lv)| and sum_{m>N} |c_m(Lv)| rho^m for v of degree <= N, from
# |c_m(g)| <= 2 sup_{E_R}|g| R^{-m} and sup_{E_R}|Lv| <= W sup_{E_r}|v|.
tail_l1(G, S, N) = 2 * G.W * S * G.R^(-(N + 1)) / (1 - 1 / G.R)
tail_rho(G, S, N, ρ) = 2 * G.W * S * (ρ / G.R)^(N + 1) / (1 - ρ / G.R)

@doc raw"""
    apply_QN(QL, v, G, ρ) -> (y, err_weak, err_rho)

`y = QL*v` is the interpolation image of `v`; the truncation image
``Q_N v = \tilde\Pi_N L v`` differs from it by the aliased tail and by
``\ell((I-\Pi_N)Lv)\mathbb 1``, bounded in the two norms by `err_weak`, `err_rho`.
"""
function apply_QN(QL::AbstractMatrix{Interval{T}}, v::AbstractVector{Interval{T}},
                  G::BernsteinGeometry{T}, ρ::Interval{T}) where {T}
    N = length(v) - 1
    y = QL * v
    S = sup_on_ellipse(v, G.r)
    t1 = tail_l1(G, S, N)
    tl = t1 / _iv(T, (N + 1)^2 - 1)                 # |ell(tail)|
    err_weak = sqrt(_pi(T) / 2) * (t1 + tl)          # ||.||_w <= sqrt(pi/2) ||.||_{l^1}
    err_rho = tail_rho(G, S, N, ρ) + tl
    return y, err_weak, err_rho
end

# --- resolvent on mean-zero polynomials ------------------------------------------

@doc raw"""
    meanzero_resolvent_bound(QL, d, aliasF) -> R

Upper bound on ``\|(I - Q|_{U^0})^{-1}\|`` in the norm ``\|c\|^2 = \sum_k d_k^2c_k^2``,
``U^0 = \{\ell(c) = 0\}``, for the truncation operator whose interpolation matrix
`QL` encloses, `aliasF` bounding the Frobenius norm of the aliasing matrix
conjugated by ``D' = \operatorname{diag}(d_1,\dots,d_N)``.

In the basis ``e_k = T_k - \ell(T_k)T_0`` the norm is
``\|D'a\|^2 + (m\cdot D'a)^2``, ``m = d_0D'^{-1}\ell'``, so it is ``\|S D' a\|_2``
with ``S = I + βmm^*`` the symmetric square root of ``I + mm^*``, in closed form.
The bound is the verified SVD of the Float64 midpoint of
``S D'(I - A)D'^{-1}S^{-1}``, lifted to the exact matrix by the Banach lemma.
"""
function meanzero_resolvent_bound(QL::AbstractMatrix{Interval{T}},
                                  d::AbstractVector{Interval{T}}, aliasF::Interval{T}) where {T}
    n = size(QL, 1)
    p = n - 1
    ell = ell_covector(T, n)
    one_ = _iv(T, 1)
    X = Matrix{Interval{T}}(undef, p, p)
    Threads.@threads for k = 1:p
        for j = 1:p
            a = QL[j+1, k+1] - QL[j+1, 1] * ell[k+1]
            X[j, k] = (j == k ? one_ : zero(one_)) - a * d[j+1] / d[k+1]
        end
    end
    m = [d[1] * ell[k+1] / d[k+1] for k = 1:p]
    s = sum(x^2 for x in m)
    sq = sqrt(1 + s)
    β = (sq - 1) / s
    γ = (1 / sq - 1) / s
    mX = [sum(m[j] * X[j, k] for j = 1:p) for k = 1:p]
    Xm = [sum(X[j, k] * m[k] for k = 1:p) for j = 1:p]
    mXm = sum(m[j] * Xm[j] for j = 1:p)
    M = Matrix{Interval{T}}(undef, p, p)
    Threads.@threads for k = 1:p
        for j = 1:p
            M[j, k] = X[j, k] + β * m[j] * mX[k] + γ * Xm[j] * m[k] + β * γ * mXm * m[j] * m[k]
        end
    end
    Mf = Float64.(mid.(M))
    minv = BallArithmetic.svd_bound_L2_opnorm_inverse(BallMatrix(Mf))
    Δ2 = _iv(T, 0)
    for k = 1:p, j = 1:p
        Δ2 += _iv(T, mag(M[j, k] - _iv(T, Mf[j, k])))^2
    end
    Δ = sqrt(Δ2) + sq * aliasF                      # ||S|| = sqrt(1+s), ||S^-1|| = 1
    mi = _iv(T, minv)
    mi * Δ < 1 || return (R = _iv(T, Inf), minv = minv, Δ = Δ)
    return (R = mi / (1 - mi * Δ), minv = minv, Δ = Δ)
end

# Frobenius bounds of the conjugated aliasing matrix, column k from L e_k with
# sup_{E_r}|e_k| <= r^k + |ell_k|.
function alias_frobenius_weak(G::BernsteinGeometry{T}, N) where {T}
    s = _iv(T, 0)
    for k = 1:N
        s += tail_l1(G, G.r^k + abs(ellT(T, k)), N)^2
    end
    return sqrt(s)
end

function alias_frobenius_rho(G::BernsteinGeometry{T}, N, ρ::Interval{T}) where {T}
    s = _iv(T, 0)
    for k = 1:N
        s += (tail_rho(G, G.r^k + abs(ellT(T, k)), N, ρ) / ρ^k)^2
    end
    return sqrt(s)
end

# --- R_s: the single-space certificate (Appendix C) -------------------------------

@doc raw"""
    single_space_certificate(QK, G, ρ) -> NamedTuple

``R_s \ge \|(I - L)^{-1}|_{V_0\cap E_{ρ,2}}\|`` from the one-sided discretisation
``L_K = \tilde\Pi_KL``, `QK` the interpolation matrix at degree `K`:
``R(1, L_K) \le (1+λ_K)(R_K^U(1+η_K) + 1)``,
``ε_K = \|L - L_K\| \le (1+λ_K)C_2q^{K+1}``, ``q = ρ/R``, and
``R_s \le R(1,L_K)/(1 - ε_KR(1,L_K))`` (Proposition C.6).
"""
function single_space_certificate(QK::AbstractMatrix{Interval{T}}, G::BernsteinGeometry{T},
                                  ρ::Interval{T}) where {T}
    K = size(QK, 1) - 1
    c2 = C2(G, ρ)
    q = ρ / G.R
    d = [ρ^k for k = 0:K]
    res = meanzero_resolvent_bound(QK, d, alias_frobenius_rho(G, K, ρ))
    isfinite(sup(res.R)) || error("R_K^U not certified at K = $K: Float64 SVD gives " *
                                 "$(res.minv), perturbation Delta = $(sup(res.Δ))")
    λ = lam_tail(T, K, ρ)
    η = c2 * (G.r / ρ)^(K + 1) + 2 * G.W * λ
    RLK = (1 + λ) * (res.R * (1 + η) + 1)
    ε = (1 + λ) * c2 * q^(K + 1)
    α = ε * RLK
    Rs = sup(α) < 1 ? RLK / (1 - α) : _iv(T, Inf)
    return (K = K, C2 = c2, q = q, RKU = res.R, minv = res.minv, Δ = res.Δ, λ = λ, η = η,
            RLK = RLK, ε = ε, α = α, Rs = Rs)
end

# --- the evaluator of Theorem 4.3 --------------------------------------------------

# Solve (I - A) a = b on U^0 in BigFloat, A the midpoint matrix in the basis e_k,
# with one step of iterative refinement. Returns full coefficient vectors.
function _meanzero_solver(QLm::AbstractMatrix{T}) where {T}
    n = size(QLm, 1)
    ell = T[iseven(k) ? one(T) / (1 - k^2) : zero(T) for k = 0:n-1]
    A = QLm[2:end, 2:end] .- QLm[2:end, 1] * transpose(ell[2:end])
    IA = I - A
    F = lu(IA)
    function solve(b)
        a = F \ b
        a += F \ (b - IA * a)
        return [one(T) * 0 - sum(ell[2:end] .* a); a]
    end
    return solve, ell
end

@doc raw"""
    theorem_bound_chebyshev(QL, G, ρ, Rs, φ) -> NamedTuple

Every input of Theorem 4.3 for the Chebyshev scheme at degree ``N`` (`QL` is
``(N+1)\times(N+1)``), and the resulting enclosure of ``σ^2(φ)``. `φ` holds
enclosures of the Chebyshev coefficients of ``φ`` up to degree at most ``N``, and
`τφ` bounds ``\sum_{k>N}|c_k(φ)|ρ^k`` (zero for a polynomial). Then
``φ_N = \tilde\Pi_Nφ`` is enclosed by widening ``c_0`` by `τφ`,
``k_N \le 2(π/2)^{1/2}τφ`` and ``E_{\mathrm{III}} \le 2\|\tilde u\|k_N``.
`φinf` bounds ``\|φ\|_\infty``; by default ``\sum_k|c_k| + τφ``.
"""
function theorem_bound_chebyshev(QL::AbstractMatrix{Interval{T}}, G::BernsteinGeometry{T},
                                 ρ::Interval{T}, Rs::Interval{T},
                                 φ::AbstractVector{Interval{T}};
                                 τφ::Interval{T} = _iv(T, 0),
                                 φinf::Interval{T} = sum(abs, φ) + τφ) where {T}
    n = size(QL, 1)
    N = n - 1
    QLm = mid.(QL)
    solve, ellm = _meanzero_solver(QLm)
    pt(v) = [_iv(T, x) for x in v]

    # invariant density: h_N = T_0 + w, (I - Q)w = Q T_0 - T_0
    w = solve(QLm[2:end, 1])
    hN = pt(w)
    hN[1] = _iv(T, 1) - sum(ellT(T, k - 1) * hN[k] for k = 2:n)
    y, ew, er = apply_QN(QL, hN, G, ρ)
    εN = norm_weak(y - hN) + ew
    res_rho = norm_rho(y - hN, ρ) + er

    # constants of the scheme and of the operator
    sq2pi = sqrt(_pi(T) / 2)
    hpi = sqrt(_pi(T)) / 2
    c2 = C2(G, ρ)
    q = ρ / G.R
    Pw = 1 + sqrt(_iv(T, 2)) * sig_tail(T, N)           # ||Pt_N||_w and ||I - Pt_N||_w
    KN = hpi * ρ^(-(N + 1)) + sq2pi * lam_tail(T, N, ρ)
    δN = c2 * (hpi * G.R^(-(N + 1)) + sq2pi * lam_tail(T, N, G.R)) +
         Pw * sq2pi * G.W * 2 * ρ^(-(N + 1)) / sqrt(1 - ρ^(-2))
    dw = [k == 0 ? sq2pi : hpi for k = 0:N]
    RN = meanzero_resolvent_bound(QL, dw, alias_frobenius_weak(G, N))
    isfinite(sup(RN.R)) || error("R_N not certified at N = $N: Float64 SVD gives " *
                                "$(RN.minv), perturbation Delta = $(sup(RN.Δ))")
    Rbar = RN.R * Pw + Pw

    # density error, and ||h||_rho through the resolvent: (I-L)(h_N - h) = h_N - L h_N
    εNρ = (1 + lam_tail(T, N, ρ)) * c2 * q^(N + 1)
    hNρ = norm_rho(hN, ρ)
    dhρ = Rs * (εNρ * hNρ + res_rho)
    hρ = hNρ + dhρ
    dN = Rbar * (δN * hρ + εN)

    # observable: φ_N = Pt_N φ, enclosed by widening c_0 by |ell((I-Pi_N)φ)| <= τφ
    φf = [k <= length(φ) ? φ[k] : _iv(T, 0) for k = 1:n]
    φf[1] += interval(T, -sup(τφ), sup(τφ))
    kN = 2 * sq2pi * τφ                                  # ||φ - φ_N||_w
    Mφ = abs(φf[1]) + sum(abs(φf[k+1]) * (ρ^k + ρ^(-k) / 2) for k = 1:n-1) + 3 * τφ / 2
    φhN = cheb_product(φf, hN)
    hNρ_ = norm_rho(hN, ρ)
    φhρ = norm_rho(φhN, ρ) + 5 * τφ / 2 * hNρ_ + Mφ * dhρ
    μN = ell_of(φhN)
    φwN = norm_weak(φf)
    φw = φwN + kN
    hNw = norm_weak(hN)
    hNinf = sum(abs, hN)
    cN = φw * dN + hNw * kN
    μabs = abs(μN) + cN
    φhatρ = φhρ + μabs * hρ

    # discrete Poisson equation: g_N = Pt_N(φ_N h_N) - μ_N h_N
    gN = φhN[1:n] - μN * hN
    gN[1] += ell_of([k <= n ? _iv(T, 0) : φhN[k] for k = 1:length(φhN)])
    ut = pt(solve(mid.(gN[2:end])))
    y2, ew2, _ = apply_QN(QL, ut, G, ρ)
    rnorm = norm_weak(ut - y2 - gN) + ew2

    σ2 = 2 * ell_of(cheb_product(ut, φf)) - ell_of(cheb_product(cheb_product(φf, φf), hN)) + μN^2

    ΔN = KN * φhρ + Pw * (φinf * dN + hNinf * kN) + cN * (hNw + dN) + abs(μN) * dN
    EP = 2 * φw * Rbar * (δN * Rs * φhatρ + ΔN + rnorm)
    EIII = 2 * norm_weak(ut) * kN
    E2 = φinf * φw * dN + hNinf * kN * (φw + φwN)
    Eμ = cN * (2 * abs(μN) + cN)
    total = EP + EIII + E2 + Eμ
    return (N = N, σ2 = σ2, total = total, EP = EP, EIII = EIII, E2 = E2, Eμ = Eμ, kN = kN,
            RN = RN.R, RN_minv = RN.minv, RN_Δ = RN.Δ, Pw = Pw, Rbar = Rbar,
            δN = δN, KN = KN, εN = εN, res_rho = res_rho, hNρ = hNρ, hρ = hρ,
            dN = dN, μN = μN, rnorm = rnorm, φhatρ = φhatρ, ΔN = ΔN,
            hN = hN, ut = ut)
end
