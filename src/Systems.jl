# The maps of Sections 5.2, 5.4 and 5.5 of the paper, as the stages of examples 2, 4 and 5
# call them: the perturbed doubling map with the constants of its Sobolev scheme, and the
# unimodal maps T_{alpha,beta} of PlateauExperiment with Gaussian noise. Lanford's map,
# with and without noise, is in ChebyshevPoisson.jl and FourierNoise.jl.

export doubling_map, doubling_strip, doubling_constants, doubling_dfly_at, doubling_weak_bound,
       doubling_lift, doubling_annulus_certificates, doubling_bessel_matrix,
       doubling_coefficient_matrix, unimodal_noise_matrix,
       deterministic_matrix

"""
    doubling_map(y)

``T(y) = 2y + \\tfrac1{10}\\sin 2πy``, the lift of the perturbed doubling map of Section
5.2, for `y` an interval (or a number, for the piecewise monotone form of `mod1_dynamic`).
"""
doubling_map(y) = 2 * y + interval(1) / 10 * Base.sinpi(2 * y)

@doc raw"""
    doubling_strip(s::Interval) -> Interval

``ψ(s) = 2s + \tfrac1{10}\sinh 2πs``, an upper bound on ``|\operatorname{Im}T|`` on the strip
``|\operatorname{Im}y| \le s``, since ``\operatorname{Im}T(y + it) = 2t + \tfrac1{10}\cos(2πy)\sinh(2πt)``
(Section 5.2). It is the `ψ` of [`circle_map_matrix`](@ref).
"""
doubling_strip(s::Interval{T}) where {T} = 2 * s + sinh(2 * interval(T, π) * s) / 10

@doc raw"""
    doubling_constants(m; T = BigFloat) -> (A, B, Mw, a)

The constants of the perturbed doubling map in ``W^{m,1}``, Section 5.2: `A`, `B` of
``V(Lf) \le AV(f) + B\|f\|_{L^1}`` with ``V(f) = \sum_{j=1}^m a_j\|f^{(j)}\|_{L^1}``,
``a_m = 1``, from `dfly(W{m,1}, L1, D)` of RigorousInvariantMeasures, for `D` the map as a
piecewise monotone map of ``[0,1]`` with full branches; the weights `a` are the ones `dfly`
chose (`Float64`, a free choice) and `A`, `B` are certified for them.  And the interval
``M_w = (2/(2 - π/5))^{1/2} \ge \|L\|_{L^2\to L^2}``, from
``M_w^2 \le \sup_y\sum_jτ_j'(y) \le 2/(2 - 0.2π)`` by Cauchy–Schwarz over the two inverse
branches ``τ_j``.
"""
function doubling_constants(m::Integer; T = BigFloat)
    D = mod1_dynamic(doubling_map)
    c = dfly(W{m,1}, L1, D)
    A, B = c
    return A, B, doubling_weak_bound(; T = T), copy(strong_kind(c).a)
end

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
    doubling_bessel_matrix(K; T = BigFloat) -> Matrix{Complex{Interval{T}}}

The Galerkin matrix ``Q_{jk} = \int_0^1 e^{2πiky}e^{-2πijT(y)}\,dy``, ``|j|, |k| \le K``, index
``j + K + 1``, of the perturbed doubling map, exactly: with
``e^{-2πijT(y)} = e^{-4πijy}e^{-i(πj/5)\sin 2πy}`` and the Jacobi–Anger expansion
``e^{-iz\sin θ} = \sum_nJ_n(z)e^{-inθ}``, the integral keeps only ``n = k - 2j``, so
``Q_{jk} = J_{k-2j}(πj/5)``, a real number. Each entry is Arb's ball for the Bessel function at
the current `BigFloat` precision, and ``Q_{-j,-k} = Q_{jk}`` since ``J_{-n}(-x) = J_n(x)``.
There is no sampling and no aliasing.
"""
function doubling_bessel_matrix(K::Integer; T = BigFloat)
    setworkingprecision(ArbReal, bits = precision(BigFloat))
    n = 2K + 1
    Q = Matrix{CI{T}}(undef, n, n)
    zero_ = interval(T, 0)
    Threads.@threads for j = 0:K
        x = ArbReal(π) * j / 5
        for k = -K:K
            q = j == 0 ? (k == 0 ? interval(T, 1) : zero_) :
                _arb_to_interval(ArbNumerics.besselj(ArbReal(k - 2j), x), T)
            Q[j+K+1, k+K+1] = complex(q, zero_)
            Q[-j+K+1, -k+K+1] = complex(q, zero_)
        end
    end
    return Q
end

@doc raw"""
    doubling_coefficient_matrix(m) -> Matrix{Float64}

Upper bounds ``c_{j,i}``, ``0 \le i \le j \le m``, with
``\|(Lf)^{(j)}\|_{L^1} \le \sum_i c_{j,i}\|f^{(i)}\|_{L^1}`` for the perturbed doubling map:
`dfly_coefficient_matrix` of the Symbolics extension of RigorousInvariantMeasures, whose
docstring has the statement and the proof; `C[j+1, i+1]` is ``c_{j,i}``.
Needs `Symbolics` loaded.
"""
function doubling_coefficient_matrix(m::Integer)
    ext = Base.get_extension(RigorousInvariantMeasures, :SymbolicsExt)
    ext === nothing && throw(ArgumentError("doubling_coefficient_matrix needs Symbolics loaded"))
    return ext.dfly_coefficient_matrix(mod1_dynamic(doubling_map), Int(m))
end

@doc raw"""
    doubling_dfly_at(m, A_target; T = BigFloat) -> (A, B, a, ratio)

The certified pair of the perturbed doubling map in the seminorm whose weights `a` are
chosen for the target ``A^* = `` `A_target` (`dfly(W{m,1}, L1, D; A_target)`), and an upper
bound `ratio` on ``B/(1 - A)``, evaluated in interval arithmetic of type `T` from the
certified `A` and `B`; ``B/(1-A)`` bounds ``V(h)`` (Lemma `lem:h-bound`).
"""
function doubling_dfly_at(m::Integer, A_target::Real; T = BigFloat)
    c = dfly(W{m,1}, L1, mod1_dynamic(doubling_map); A_target = A_target)
    A, B = c
    ratio = sup(interval(T, B) / (1 - interval(T, A)))
    return A, B, copy(strong_kind(c).a), ratio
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
(Section 5.4). In ``y = (x + 1)/2`` the noise has standard deviation ``ξ/2``, so the rows of
[`deterministic_matrix`](@ref) at ``K = N`` are multiplied by ``e^{-2π^2(ξ/2)^2j^2}`` by
[`galerkin_noise_matrix`](@ref).
"""
unimodal_noise_matrix(α::Real, β::Real, ξ::Real, N::Integer; oversample::Integer, T = BigFloat) =
    galerkin_noise_matrix(first(deterministic_matrix(α, β, N; oversample = oversample)), ξ / 2, N;
                          T = T)
