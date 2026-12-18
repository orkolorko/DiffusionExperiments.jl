# The maps of subsec:doubling, subsec:noise and subsec:logistic of the paper, as the stages of
# examples 2, 4 and 5 call them: the perturbed doubling map, with its weak bound and the
# certificates of its strip geometry (its exact Galerkin matrix is doubling_bessel_matrix of
# RigorousInvariantMeasures), and the unimodal maps T_{alpha,beta} (moved from PlateauExperiment) with
# Gaussian noise. Lanford's map is in LegendreCaseI.jl, and with noise in FourierNoise.jl.

export doubling_map, doubling_weak_bound, doubling_lift, doubling_annulus_certificates,
       unimodal_noise_matrix, deterministic_matrix, unimodal_map, unimodal_aliasing_bound
# RigorousInvariantMeasures' exact Galerkin matrix of the perturbed doubling map, exported again for
# the drivers, which load this package only
using RigorousInvariantMeasures: doubling_bessel_matrix
export doubling_bessel_matrix

"""
    doubling_map(y)

``T(y) = 2y + \\tfrac1{10}\\sin 2πy``, the lift of the perturbed doubling map of Section
5.2, for `y` an interval (or a number, for the piecewise monotone form of `mod1_dynamic`).
"""
doubling_map(y) = 2 * y + interval(1) / 10 * Base.sinpi(2 * y)

@doc raw"""
    doubling_weak_bound(; T = BigFloat) -> Interval

``M_w = (2/(2 - π/5))^{1/2} \ge \|L\|_{L^2\to L^2}`` for the perturbed doubling map: by
Cauchy–Schwarz over the two inverse branches ``τ_j``,
``|Lf|^2 \le (\sum_jτ_j')(\sum_j|f\circ τ_j|^2τ_j')``, and
``\sum_jτ_j' \le 2/\min T' = 2/(2 - 0.2π)``.
"""
doubling_weak_bound(; T = BigFloat) = sqrt(interval(T, 2) / (2 - interval(T, π) / 5))

"""
    doubling_lift(x)

``T(x) = 2x + \\tfrac1{10}\\sin 2πx`` for `x` a `Complex{Interval}` or a `Taylor1` of them, the form
`certify_compatibility(::AnnulusGeometry, T; degree = 2)` of RigorousInvariantMeasures
evaluates; ``T`` is entire and ``T(x + 1) = T(x) + 2``.
"""
doubling_lift(x) = 2x + sin(2 * interval(π) * x) / 10

@doc raw"""
    doubling_annulus_certificates(ρs; δr = 1e-4, δR = 1e-9, n = 1024, cover = 64)
        -> Vector{AnnulusCompatibility}

For each strip half-width ``ρ`` in `ρs`, the certificate of RigorousInvariantMeasures that
the perturbed doubling map is compatible with the geometry ``(r, ρ, R)``,
``r = ρ - δr``, ``R = R_{\mathrm{image}}(r) - δR``: `certify_compatibility` is run once on
``(r, r + ε, r + 2ε)`` to read the certified lower bound ``R_{\mathrm{image}}(r)`` on
``|\operatorname{Im}T|`` on ``\partial S_r``, and again on ``(r, ρ, R)``, which is the
certificate.  The ``ρ`` for which ``R \le ρ`` or a check fails are left out.  ``r``, ``R``
are free choices; the bounds hold for the certificate whatever they are.
"""
function doubling_annulus_certificates(ρs; δr = 1e-4, δR = 1e-9, n::Integer = 1024,
                                       cover::Integer = 64)
    out = RIM.AnnulusCompatibility[]
    for ρ in ρs
        r = Float64(ρ) - δr
        r > 0 || continue
        Rim = try
            certify_compatibility(AnnulusGeometry(r, r + 1e-12, r + 2e-12), doubling_lift;
                                  degree = 2, n = n, cover = cover).R_image
        catch e
            e isa ArgumentError || rethrow()
            continue
        end
        R = Rim - δR
        R > ρ || continue
        push!(out, certify_compatibility(AnnulusGeometry(r, Float64(ρ), R), doubling_lift;
                                         degree = 2, n = n, cover = cover))
    end
    return out
end

@doc raw"""
    deterministic_matrix(α, β, K; oversample, route = :bernoulli, R = 12, sample_bits = nothing,
                         cache = nothing) -> BallMatrix

The enclosure of the Galerkin matrix ``P_{jk} = \int_0^1 e^{2πiky}e^{-2πijT(y)}\,dy``, ``|j|, |k| \le K``,
in the layout ``[0:K; -K:-1]``, of ``T_{α,β}(x) = β - (1 + β)|x|^α`` on ``[-1,1]`` reduced modulo 2, in
``y = (x + 1)/2``, from `oversample * K` samples; `β` is taken as the interval of the rational nearest
it (``183/200`` for ``0.915``).

With `route = :bernoulli`, which needs `α` an even positive integer, so that
``T(y) = (1 + β)(1 - (2y - 1)^α)/2`` is a polynomial, the matrix is
`RigorousInvariantMeasures.assemble_bernoulli` of order `R`: the trapezoidal sums corrected by the
Bernoulli polynomials carrying the jumps of the derivatives at ``0 \equiv 1``, plus the bound
``2\|f_j^{(R+1)}\|_{L^1}(2πN)^{-R-1}(\dots)`` on what is left (its docstring has the lemma). It needs
`oversample` well above ``\max|T'| = α(1 + β)``. With `route = :aliasing` the matrix is
`assemble(FourierAdjoint(K, N), T)` of RigorousInvariantMeasures at the interval of the rational
nearest `α`, with the ``N^{-2}`` bound of [`unimodal_aliasing_bound`](@ref) added to every row, and
`R` is not used (moved from `PlateauExperiment.deterministic_discretized`); this is the route of
the published examples 4 and 5, and the only one for `α` not an even integer, where ``T`` is not
smooth at ``y = 1/2``. Any other combination throws.

With `sample_bits = p` (route `:bernoulli` only) the samples, their transform and the correction
are computed in `BigFloat` interval arithmetic at ``p`` bits and each entry is rounded outward to
`Float64` (`assemble_bernoulli`'s keyword of the same name); ``β`` enters as the enclosure of the
rational at that precision.

With `cache` a path, the matrix is read from it when it was built with the same parameters by the
same route and the same package, and written to it otherwise; the second value returned says which.
"""
function deterministic_matrix(α::Real, β::Real, K::Integer; oversample::Integer,
                              route::Symbol = :bernoulli, R::Integer = 12,
                              sample_bits::Union{Nothing,Integer} = nothing,
                              cache::Union{Nothing,AbstractString} = nothing)
    route in (:bernoulli, :aliasing) ||
        throw(ArgumentError("route must be :bernoulli or :aliasing, got :$route"))
    smooth = route === :bernoulli
    smooth && !(isinteger(α) && α > 0 && iseven(Int(α))) &&
        throw(ArgumentError("route = :bernoulli needs α an even positive integer, got α = $α"))
    sample_bits === nothing || smooth ||
        throw(ArgumentError("sample_bits is a keyword of route = :bernoulli only"))
    key = smooth && sample_bits !== nothing ?
          (alpha = Float64(α), beta = Float64(β), K = K, oversample = oversample, R = R,
           sample_bits = Int(sample_bits), route = "assemble_bernoulli",
           rim = basename(pkgdir(RigorousInvariantMeasures))) :
          smooth ?
          (alpha = Float64(α), beta = Float64(β), K = K, oversample = oversample, R = R,
           route = "assemble_bernoulli", rim = basename(pkgdir(RigorousInvariantMeasures))) :
          (alpha = Float64(α), beta = Float64(β), K = K, oversample = oversample,
           route = "aliasing", rim = basename(pkgdir(RigorousInvariantMeasures)))
    if cache !== nothing && isfile(cache)
        c = Serialization.deserialize(cache)
        c isa NamedTuple && haskey(c, :key) && c.key == key && return c.P, "read from $cache"
    end
    a, b = interval(rationalize(α)), interval(rationalize(β))
    t = @elapsed P = smooth ?
                     _bernoulli_matrix(Int(α), rationalize(β), K, oversample * K, R, sample_bits) :
                     _aliasing_matrix(a, b, K, oversample * K)
    cache === nothing && return P, "assembled in $(round(t; digits = 1)) s"
    mkpath(dirname(abspath(cache)))
    Serialization.serialize(cache * ".part", (key = key, P = P))
    mv(cache * ".part", cache; force = true)
    return P, "assembled in $(round(t; digits = 1)) s and written to $cache"
end

@doc raw"""
    unimodal_map(y, α, β)

``T_{α,β}`` in ``y = (x + 1)/2``: ``T(y) = (β - (1 + β)|2y - 1|^α + 1)/2``, with ``T(0) = T(1) = 0``, for `y`
an interval and `α`, `β` intervals (the plateau map of `PlateauExperiment`, `T(x; α, β)`).
"""
unimodal_map(y, α, β) = (β - (1 + β) * abs(2y - 1)^α + 1) / 2

@doc raw"""
    unimodal_aliasing_bound(j, K, N, α, β) -> Interval

A bound on ``|\hat f_j(\ell) - \hat f_{j,N}(\ell)|`` for ``|\ell| \le K``, ``f_j = e^{2πijT}``, ``T`` =
[`unimodal_map`](@ref), ``\hat f_{j,N}`` the discrete coefficient from ``N`` samples; requires
``N \ge 4K`` and ``α > 1``. Moved from PlateauExperiment (`aliasing_bound`, `aliasing_constant`).

Since ``f_j(0) = f_j(1) = 1``, two integrations by parts give
``|\hat f_j(n)| \le (|f_j'(1) - f_j'(0)| + \|f_j''\|_{L^1})/(4π^2n^2)``, ``n \ne 0``, as in Galatolo, Lopez Vereau,
Marangio, Nisoli, SIAM J. Appl. Dyn. Syst. 25 (2026), doi:10.1137/25m1786441 (the version on ``[-1, 1]``);
with ``T'(y) = T_{-1,1}'(x)``, ``T''(y) = 2T_{-1,1}''(x)``, ``x = 2y - 1``, ``|T_{-1,1}'(\pm1)| = α(1 + β)``, ``\int_{-1}^1|T_{-1,1}''| = 2α(1 + β)`` and
``\int_{-1}^1T_{-1,1}'^2 = 2α^2(1 + β)^2/(2α - 1)``, this is at most ``C_j/n^2`` with
```math
C_j = \frac{2|j|α(1 + β)}{π} + \frac{j^2α^2(1 + β)^2}{2α - 1}.
```
By ``\hat f_{j,N}(\ell) = \sum_q\hat f_j(\ell + qN)`` and ``|\ell + qN| \ge N(|q| - r)``, ``r = K/N``,
the error is at most ``(2C_j/N^2)((1 - r)^{-2} + (1 - r)^{-1})``.
"""
function unimodal_aliasing_bound(j::Integer, K::Integer, N::Integer, α, β)
    N >= 4K || throw(ArgumentError("need N >= 4K"))
    inf(interval(α)) > 1 || throw(ArgumentError("need α > 1"))
    a, b = interval(α), interval(β)
    C = 2 * abs(j) * a * (1 + b) / interval(π) + j^2 * a^2 * (1 + b)^2 / (2a - 1)
    r = interval(K) / interval(N)
    return 2 * C / interval(N)^2 * (1 / (1 - r)^2 + 1 / (1 - r))
end

# The trapezoidal Galerkin matrix of RigorousInvariantMeasures with the aliasing bound of each row
# added as a square, converted to disks containing the rectangles (BallArithmetic's conversion,
# rounded upward; PlateauExperiment's convert_matrix rounded the disk radius to nearest).
function _aliasing_matrix(α::Interval, β::Interval, K::Integer, N::Integer)
    P = RigorousInvariantMeasures.assemble(FourierAdjoint(K, N), y -> unimodal_map(y, α, β))
    for r in axes(P, 1)
        j = r <= K + 1 ? r - 1 : r - 1 - (2K + 1)
        s = sup(unimodal_aliasing_bound(j, K, N, α, β))
        e = interval(-s, s)
        P[r, :] .= P[r, :] .+ complex(e, e)
    end
    return BallMatrix(P)
end

# T_{α,β} for α even, as a polynomial in y, and its Galerkin matrix by assemble_bernoulli; the
# rectangles of the enclosure become disks containing them (BallArithmetic's conversion).
# β enters as the enclosure of the rational in the float type of the argument: with sample_bits,
# at that BigFloat precision, so that the samples do not carry the radius of a Float64 β.
function _bernoulli_matrix(α::Int, β::Rational, K::Integer, N::Integer, R::Integer,
                           sample_bits::Union{Nothing,Integer})
    βf = interval(Float64, β)
    βb = setprecision(() -> interval(BigFloat, β), BigFloat, something(sample_bits, 256))
    _β(::Type{Float64}) = βf
    _β(::Type{BigFloat}) = βb
    _ftype(::Interval{F}) where {F} = F
    _ftype(t) = _ftype(t[0])                     # a Taylor1 jet: the type of its coefficients
    T(y) = (1 + _β(_ftype(y))) * (1 - (2y - 1)^α) / 2
    return BallMatrix(assemble_bernoulli(FourierAdjoint(K, N), T; R = R, sample_bits = sample_bits).P)
end

@doc raw"""
    unimodal_noise_matrix(α, β, ξ, N; oversample, route = :bernoulli, T = BigFloat) -> Matrix{Complex{Interval{T}}}

The enclosure of the matrix of ``N_ξL_T`` at frequency ``N``, indexed ``-N:N``, for
``T_{α,β}`` with additive Gaussian noise of standard deviation ``ξ`` on ``[-1,1]``
(subsec:noise). In ``y = (x + 1)/2`` the noise has standard deviation ``ξ/2``, so the rows of
[`deterministic_matrix`](@ref) at ``K = N``, by `route`, are multiplied by ``e^{-2π^2(ξ/2)^2j^2}`` by
[`galerkin_noise_matrix`](@ref).
"""
unimodal_noise_matrix(α::Real, β::Real, ξ::Real, N::Integer; oversample::Integer,
                      route::Symbol = :bernoulli, T = BigFloat) =
    galerkin_noise_matrix(first(deterministic_matrix(α, β, N; oversample = oversample, route = route)),
                          ξ / 2, N; T = T)
