# The maps of subsec:doubling, subsec:noise and subsec:logistic of the paper, as the stages of
# examples 2, 4 and 5 call them: the perturbed doubling map, with its weak bound and the
# certificates of its strip geometry (its exact Galerkin matrix is doubling_bessel_matrix of
# RigorousInvariantMeasures), and the unimodal maps T_{alpha,beta} of PlateauExperiment with
# Gaussian noise. Lanford's map is in LegendreCaseI.jl, and with noise in FourierNoise.jl.

export doubling_map, doubling_weak_bound, doubling_lift, doubling_annulus_certificates,
       unimodal_noise_matrix, deterministic_matrix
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
    deterministic_matrix(α, β, K; oversample, cache = nothing) -> BallMatrix

The enclosure of the Galerkin matrix of ``L_T`` for ``T_{α,β}(x) = β - (1 + β)|x|^α`` on
``[-1,1]`` reduced modulo 2, at frequency `K` from `oversample * K` samples, aliasing included:
`PlateauExperiment.deterministic_discretized` at the intervals of the rationals nearest `α`
and `β` (``183/200`` for ``0.915``). With `cache` a path, the matrix is read from it when it
was built with the same parameters and the same PlateauExperiment, and written to it
otherwise; the second value returned says which.
"""
function deterministic_matrix(α::Real, β::Real, K::Integer; oversample::Integer,
                              cache::Union{Nothing,AbstractString} = nothing)
    key = (alpha = Float64(α), beta = Float64(β), K = K, oversample = oversample,
           plateau = basename(pkgdir(PlateauExperiment)))
    if cache !== nothing && isfile(cache)
        c = Serialization.deserialize(cache)
        c isa NamedTuple && haskey(c, :key) && c.key == key && return c.P, "read from $cache"
    end
    t = @elapsed P = PlateauExperiment.deterministic_discretized(interval(rationalize(α)),
                                                                interval(rationalize(β)), K;
                                                                N = oversample * K)
    cache === nothing && return P, "assembled in $(round(t; digits = 1)) s"
    mkpath(dirname(abspath(cache)))
    Serialization.serialize(cache * ".part", (key = key, P = P))
    mv(cache * ".part", cache; force = true)
    return P, "assembled in $(round(t; digits = 1)) s and written to $cache"
end

@doc raw"""
    unimodal_noise_matrix(α, β, ξ, N; oversample, T = BigFloat) -> Matrix{Complex{Interval{T}}}

The enclosure of the matrix of ``N_ξL_T`` at frequency ``N``, indexed ``-N:N``, for
``T_{α,β}`` with additive Gaussian noise of standard deviation ``ξ`` on ``[-1,1]``
(subsec:noise). In ``y = (x + 1)/2`` the noise has standard deviation ``ξ/2``, so the rows of
[`deterministic_matrix`](@ref) at ``K = N`` are multiplied by ``e^{-2π^2(ξ/2)^2j^2}`` by
[`galerkin_noise_matrix`](@ref).
"""
unimodal_noise_matrix(α::Real, β::Real, ξ::Real, N::Integer; oversample::Integer, T = BigFloat) =
    galerkin_noise_matrix(first(deterministic_matrix(α, β, N; oversample = oversample)), ξ / 2, N;
                          T = T)
