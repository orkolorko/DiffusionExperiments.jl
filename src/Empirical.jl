# Section 6 of the paper, the empirical estimates, as the stages of examples 6 to 10 call them:
# the systems as floating-point orbits, with the mean mu_N and the certified sigma^2 read from
# the records of examples 1 to 4; batch means over segments of an orbit; normalised Birkhoff
# sums; the cycles of floating-point orbits; the correlations C(k) and the expected value of the
# batch means estimator; and the batch means of the random logistic map.
#
# Nothing here is certified, except the values read from the records: the orbits are
# floating-point orbits, and the correlations are computed in floating point from the midpoint
# of the discretised operator. The paper reports them as estimates.

export lanford_step, doubling_step, unimodal_step, mod2, chebcoeffs, ell_product,
       certified_sigma2, empirical_system, batch_orbit, batch_means_estimate,
       normalised_birkhoff_sums, histogram_counts, brent_cycle, correlation_operator,
       correlations, expected_batch_mean, logistic_orbit

# --- the maps as floating-point orbits ---------------------------------------------------

"Lanford's map ``T(x) = x(5 - x)/2 \\bmod 1`` on ``[0,1]``, one floating-point step."
lanford_step(x::Float64) = (y = x * (5.0 - x) * 0.5; y >= 1.0 ? y - 1.0 : y)
lanford_step(x::BigFloat) = (y = x * (5 - x) / 2; y >= 1 ? y - 1 : y)

"The perturbed doubling map ``T(y) = 2y + \\sin(2πy)/10 \\bmod 1``, one Float64 step."
doubling_step(y::Float64) = (z = 2y + Base.sinpi(2y) / 10; z - floor(z))

"``T_{3.5,1}(x) = 1 - 2|x|^{3.5}`` on ``[-1,1)``, one Float64 step, before the reduction [`mod2`](@ref)."
unimodal_step(x::Float64) = 1 - 2 * abs(x)^3.5

"The reduction of ``z`` modulo 2 to ``[-1,1)``."
mod2(z::Float64) = mod(z + 1, 2.0) - 1

# --- Chebyshev series on [-1,1], index k+1 holding the coefficient of T_k ------------------

"""
    chebcoeffs(f, n; T = Float64) -> Vector{T}

The Chebyshev coefficients of the interpolant of `f` on ``[-1,1]`` at the ``n+1`` extrema
``\\cos(πj/n)``, by the DCT-I written as a direct sum, in the floating-point type `T`.
"""
function chebcoeffs(f, n::Integer; T = Float64)
    v = [f(Base.cospi(T(j) / n)) for j = 0:n]
    w(j) = j == 0 || j == n ? T(1) / 2 : T(1)
    c = [2 / T(n) * sum(w(j) * v[j+1] * Base.cospi(T(j * k) / n) for j = 0:n) for k = 0:n]
    c[1] /= 2
    c[end] /= 2
    return c
end

_ellT(k) = iseven(k) ? 1 / (1 - k^2) : 0.0

"""
    ell_product(a, b) -> Float64

``\\ell(ab) = \\tfrac12\\int_{-1}^1 ab`` for Chebyshev series `a`, `b`, from
``T_mT_k = (T_{m+k} + T_{|m-k|})/2`` and ``\\ell(T_k) = 1/(1 - k^2)`` for even ``k``, 0 for odd.
"""
function ell_product(a, b)
    s = 0.0
    for (i, ai) in pairs(a), (j, bj) in pairs(b)
        m, k = i - 1, j - 1
        s += ai * bj * (_ellT(m + k) + _ellT(abs(m - k))) / 2
    end
    return s
end

# --- the certified values, from the records of examples 1 to 4 -----------------------------

"""
    certified_sigma2(rows) -> (mid, centre, rad, row)

Among `rows` of a record (as `read_record` returns them), the one whose enclosure
`[sigma2_lo, sigma2_hi]` is narrowest; its endpoints are read back exactly. `centre` is their
midpoint and `rad` the half-width, in BigFloat at the precision of the endpoints; `mid` is the
Float64 nearest to `centre`, the centre the statistics are referred to.
"""
function certified_sigma2(rows)
    enc = [(read_endpoint(d["sigma2_lo"], d["lo_bits"]), read_endpoint(d["sigma2_hi"], d["hi_bits"]))
           for d in rows]
    i = argmin([hi - lo for (lo, hi) in enc])
    lo, hi = enc[i]
    c = (lo + hi) / 2
    return (mid = Float64(c), centre = c, rad = (hi - lo) / 2, row = rows[i])
end

# phi = sgn cos 2 pi y: mu_N = sgn (Re h_{-1} + Re h_1)/2 from a functions file of examples 2-4
function _fourier_mean(file, sgn)
    _, rows = read_record(file)
    c(j) = parse(Float64, only(d["re_h"] for d in rows if d["j"] == string(j)))
    return sgn * (c(-1) + c(1)) / 2
end

"""
    empirical_system(name, dir; host = gethostname()) -> NamedTuple

One of the systems of Section 6, `name` one of `lanford_x2`, `lanford_cos`, `noise_xi0.1`,
`noise_xi0.02`, `doubling`, `unimodal_xi0.1`, with fields

- `step(x, rng)`, one floating-point iterate, the noise drawn from `rng`;
- `φ`, the observable; `x0(rng)`, a starting point distributed by Lebesgue measure;
- `μN`, the mean of `φ` against the computed density ``h_N`` of the example;
- `σ2cert`, `σ2rad`, `σ2centre`: the Float64 centre, the half-width and the BigFloat centre of
  the narrowest certified enclosure on record ([`certified_sigma2`](@ref));
- `files`, the records these were read from (`latest_record` of CertifiedRecords in `dir`).
"""
function empirical_system(name::AbstractString, dir::AbstractString; host = gethostname())
    rec(prefix) = latest_record(dir, prefix; host = host)
    pick(file, keep) = filter(keep, last(read_record(file)))
    if name in ("lanford_x2", "lanford_cos")
        obs = name == "lanford_x2" ? "x2" : "cos"
        r = rec("example1.lanford")
        c = certified_sigma2(pick(r, d -> d["obs"] == obs))
        fn = rec("example1.functions_$obs")
        # orthonormal Legendre coefficients of h_N in t = 2x - 1 (example 1), and those of
        # Π_Nφ: μ_N = ⟨φ, h_N⟩ = Σ_k b_k(φ) h_k
        hk = parse.(Float64, [d["h_k"] for d in last(read_record(fn))])
        bφ = obs == "x2" ? Float64.(mid.(_phi_coefficients(BigFloat))) :
                            Float64.(mid.(lanford_cos_observable(length(hk) - 1, 4.295).b))
        φ = obs == "x2" ? (x -> x * x) : (x -> Base.cospi(2x))
        return (step = (x, rng) -> lanford_step(x), φ = φ, x0 = rand,
                μN = sum(bφ[k] * hk[k] for k in eachindex(bφ)),
                σ2cert = c.mid, σ2rad = c.rad, σ2centre = c.centre, files = (r, fn))
    elseif startswith(name, "noise_xi")
        ξ = parse(Float64, name[9:end])
        r = rec("example3.lanford_noise")
        c = certified_sigma2(pick(r, d -> parse(Float64, d["xi"]) == ξ))
        fn = rec("example3.functions_xi$ξ")
        return (step = (x, rng) -> mod(lanford_step(x) + ξ * randn(rng), 1.0),
                φ = x -> Base.cospi(2x), x0 = rand, μN = _fourier_mean(fn, 1),
                σ2cert = c.mid, σ2rad = c.rad, σ2centre = c.centre, files = (r, fn))
    elseif name == "doubling"
        r = rec("example2.doubling")
        c = certified_sigma2(last(read_record(r)))
        fn = rec("example2.functions")
        return (step = (y, rng) -> doubling_step(y), φ = y -> Base.cospi(2y), x0 = rand,
                μN = _fourier_mean(fn, 1), σ2cert = c.mid, σ2rad = c.rad, σ2centre = c.centre, files = (r, fn))
    elseif name == "unimodal_xi0.1"
        ξ = 0.1
        r = rec("example4.unimodal")
        keep(d) = parse(Float64, d["alpha"]) == 3.5 && parse(Float64, d["beta"]) == 1 &&
                  parse(Float64, d["xi"]) == ξ
        c = certified_sigma2(pick(r, keep))
        fn = rec("example4.functions_a3.5_b1.0_xi0.1_os$(c.row["oversample"])")
        # in y = (x + 1)/2, phi = cos(pi x) = -cos(2 pi y)
        return (step = (x, rng) -> mod2(unimodal_step(x) + ξ * randn(rng)), φ = x -> Base.cospi(x),
                x0 = rng -> 2rand(rng) - 1, μN = _fourier_mean(fn, -1), σ2cert = c.mid, σ2rad = c.rad, σ2centre = c.centre,
                files = (r, fn))
    end
    error("unknown system $name")
end

# --- batch means ---------------------------------------------------------------------------

"""
    batch_orbit(sys, T, seed, Ms, L, burnin) -> (nseg, sd, sd2)

One orbit of `sys` ([`empirical_system`](@ref)) of length `L` after `burnin` iterates, started
at `sys.x0` from `Xoshiro(seed)`, which also draws the noise; in the floating-point type `T`,
where `T = BigFloat` (at the current precision) is Lanford's map only. For each `M` in `Ms`,
the number of segments of length `M` and the sums of ``d_s`` and ``d_s^2``, with ``d_s`` the
segment mean of ``φ`` minus `sys.μN`; ``φ`` is evaluated in Float64.
"""
function batch_orbit(sys, ::Type{T}, seed::Integer, Ms, L::Integer, burnin::Integer) where {T}
    rng = Xoshiro(seed)
    x = T === Float64 ? sys.x0(rng) : T(sys.x0(rng))
    advance = T === Float64 ? (x -> sys.step(x, rng)) : lanford_step
    for _ = 1:burnin
        x = advance(x)
    end
    nM = length(Ms)
    part = zeros(nM)
    cnt = zeros(Int, nM)
    sd = zeros(nM)
    sd2 = zeros(nM)
    nseg = zeros(Int, nM)
    for _ = 1:L
        v = sys.φ(Float64(x))
        @inbounds for i = 1:nM
            part[i] += v
            cnt[i] += 1
            if cnt[i] == Ms[i]
                d = part[i] / Ms[i] - sys.μN
                sd[i] += d
                sd2[i] += d * d
                nseg[i] += 1
                part[i] = 0.0
                cnt[i] = 0
            end
        end
        x = advance(x)
    end
    return nseg, sd, sd2
end

@doc raw"""
    batch_means_estimate(M, S, Σd, Σd2, σ2cert) -> NamedTuple

From ``S`` segments of length ``M`` with ``\sum_s d_s = Σd`` and ``\sum_s d_s^2 = Σd2``
(``d_s = \bar y_s - μ_N``): the estimator centred at ``μ_N``, ``M\,Σd2/S``; the classical one,
centred at the grand mean, ``M(Σd2 - Σd^2/S)/(S - 1)``; the predicted standard deviation
``σ^2_{\mathrm{cert}}(2/S)^{1/2}``; and ``Z`` of each against ``σ^2_{\mathrm{cert}}``.
"""
function batch_means_estimate(M, S, Σd, Σd2, σ2cert)
    est_mu = M * Σd2 / S
    est_grand = M * (Σd2 - Σd^2 / S) / (S - 1)
    sdp = σ2cert * sqrt(2 / S)
    return (est_mu = est_mu, est_grand = est_grand, sd = sdp, Z_mu = (est_mu - σ2cert) / sdp,
            Z_grand = (est_grand - σ2cert) / sdp)
end

# --- Birkhoff sums ---------------------------------------------------------------------------

"""
    normalised_birkhoff_sums(sys, ns, seed) -> Vector{Float64}

``(S_n - nμ_N)/\\sqrt n`` at each `n` of the increasing list `ns`, along one Float64 orbit of
`sys` started at `sys.x0` from `Xoshiro(seed)`, which also draws the noise.
"""
function normalised_birkhoff_sums(sys, ns, seed::Integer)
    rng = Xoshiro(seed)
    x = sys.x0(rng)
    z = Vector{Float64}(undef, length(ns))
    S = 0.0
    k = 1
    for n = 1:ns[end]
        S += sys.φ(x)
        x = sys.step(x, rng)
        if n == ns[k]
            z[k] = (S - n * sys.μN) / sqrt(n)
            k += 1
        end
    end
    return z
end

"""
    histogram_counts(z, lo, hi, nbins) -> Vector{Int}

The number of values of `z` in each of `nbins` equal bins of ``[lo, hi)``; values outside are
not counted.
"""
function histogram_counts(z, lo, hi, nbins::Integer)
    counts = zeros(Int, nbins)
    for x in z
        lo <= x < hi || continue
        counts[min(nbins, 1 + floor(Int, (x - lo) / (hi - lo) * nbins))] += 1
    end
    return counts
end

# --- the cycles of a floating-point orbit ----------------------------------------------------

"""
    brent_cycle(f, x0, maxsteps) -> (μ, λ)

Brent's cycle detection for the orbit of `x0` under `f`: the transient `μ` (iterates before the
cycle is entered) and the period `λ`, or `(-1, -1)` when the search takes more than `maxsteps`
evaluations of `f`. Exact for a map of a finite set, such as a floating-point map.
"""
function brent_cycle(f, x0, maxsteps::Integer)
    power = lam = 1
    tortoise = x0
    hare = f(x0)
    steps = 1
    while tortoise != hare
        if power == lam
            tortoise = hare
            power *= 2
            lam = 0
        end
        hare = f(hare)
        lam += 1
        steps += 1
        steps > maxsteps && return (-1, -1)
    end
    tortoise = hare = x0
    for _ = 1:lam
        hare = f(hare)
    end
    mu = 0
    while tortoise != hare
        tortoise = f(tortoise)
        hare = f(hare)
        mu += 1
    end
    return (mu, lam)
end

# --- the correlations ------------------------------------------------------------------------

"""
    correlation_operator(name, N; T = BigFloat) -> NamedTuple

The midpoint `Q` of the discretised operator of the system `name` ([`empirical_system`](@ref))
at `N`, its fixed point `h`, multiplication by ``φ`` and the functional ``v \\mapsto \\ell(φv)``,
in the floating-point type `T`: for Lanford's map the Legendre Galerkin matrix of example 1
(`galerkin_matrix_from_chebyshev` at the geometry ``(r, ρ, R) = (4.25, 4.295, 4.743)``), with
``v \\mapsto Π_N(φv)`` and ``\\ell(φv) = \\langle v, Π_Nφ\\rangle`` on orthonormal Legendre coefficients
(``φ = x^2`` exactly, ``\\cos 2πx`` through [`lanford_cos_observable`](@ref)); for the doubling map
the exact matrix of [`doubling_bessel_matrix`](@ref); for the others the Fourier matrices of
examples 3 and 4, with
``φ = \\cos 2πy`` (the sign of ``φ`` for the unimodal map does not enter the ``C(k)``, which are
quadratic in it). Also `t`, the seconds taken by the matrix. These are not enclosures.
"""
function correlation_operator(name::AbstractString, N::Integer; T = BigFloat)
    if name in ("lanford_x2", "lanford_cos")
        D = mod1_dynamic(x -> 2x + x * (1 - x) / 2; full_branch = true, T = T,
                         ϵ = T(2)^(-round(Int, 0.9precision(T))), max_iter = 400)
        G = EllipseGeometry(4.25, 4.295, 4.743)
        C = certify_compatibility(G, D)
        t = @elapsed A = galerkin_matrix_from_chebyshev(Legendre(N, G; T = T), D, C; Nprime = 2N)
        Q = Matrix{T}(A.c)
        h = [one(T); (I - Q[2:end, 2:end]) \ Q[2:end, 1]]          # ℓ(h) = h_0 = 1
        iv(v) = [interval(T, x) for x in v]
        if name == "lanford_x2"
            b = mid.(_phi_coefficients(T))
            mulφ = v -> mid.(_times_phi(iv(v))[1:N+1])
        else
            ob = lanford_cos_observable(N, G.ρ; T = T)
            b = mid.(ob.b)
            mulφ = v -> mid.(ob.prodΠ(iv(v)))
        end
        ellφ(v) = sum(b[k] * v[k] for k in eachindex(b))
        return (Q = Q, h = h, mulφ = mulφ, ellφ = ellφ, t = t)
    end
    t = @elapsed QI = if startswith(name, "noise_xi")
        lanford_noise_matrix(N, parse(Float64, name[9:end]); T = T)
    elseif name == "doubling"
        doubling_bessel_matrix(N; T = T)
    elseif name == "unimodal_xi0.1"
        unimodal_noise_matrix(3.5, 1, 0.1, N; oversample = 1024, T = T)
    else
        error("unknown system $name")
    end
    Q = map(z -> complex(mid(real(z)), mid(imag(z))), QI)          # index j + N + 1
    idx(j) = j + N + 1
    nz = [i for i = 1:2N+1 if i != idx(0)]
    h = zeros(Complex{T}, 2N + 1)
    h[idx(0)] = 1
    h[nz] = (I - Q[nz, nz]) \ Q[nz, idx(0)]
    # phi = cos 2 pi y: (phi v)_j = (v_{j-1} + v_{j+1})/2, ell(phi v) = (v_{-1} + v_1)/2
    vget(v, j) = abs(j) <= N ? v[idx(j)] : zero(eltype(v))
    mulφF(v) = [(vget(v, j - 1) + vget(v, j + 1)) / 2 for j = -N:N]
    ellφF(v) = real(vget(v, -1) + vget(v, 1)) / 2
    return (Q = Q, h = h, mulφ = mulφF, ellφ = ellφF, t = t)
end

@doc raw"""
    correlations(op; kmax = 100_000, tolexp = 30) -> (C, μ)

``C(k) = \ell(φ\,Q^k((φ - μ)h))`` for ``k = 0, 1, \dots``, with ``μ = \ell(φh)``, from
[`correlation_operator`](@ref); stopped after 20 consecutive ``|C(k)| < 10^{-\mathrm{tolexp}}|C(0)|``,
or at `kmax`.
"""
function correlations(op; kmax::Integer = 100_000, tolexp::Integer = 30)
    T = real(eltype(op.h))
    μ = op.ellφ(op.h)
    v = op.mulφ(op.h) .- μ .* op.h
    C = T[]
    small = 0
    for _ = 0:kmax
        c = op.ellφ(v)
        push!(C, real(c))
        small = abs(c) < T(10)^(-tolexp) * abs(C[1]) ? small + 1 : 0
        small >= 20 && break
        v = op.Q * v
    end
    return C, μ
end

@doc raw"""
    expected_batch_mean(C, σ2, M)

The expected value of the batch means estimator centred at ``μ``, for an orbit started from the
invariant density: ``E_M = σ^2 - 2\sum_{k\ge M}C(k) - \tfrac2M\sum_{k=1}^{M-1}kC(k)``, with
``C(-k) = C(k)`` and the ``C(k)`` beyond those given taken as zero.
"""
function expected_batch_mean(C, σ2, M::Integer)
    K = length(C) - 1
    Cat(k) = k <= K ? C[k+1] : zero(eltype(C))
    tail = 2 * sum(Cat(k) for k = M:K; init = zero(eltype(C)))
    lin = 2 * sum(k * Cat(k) for k = 1:min(M - 1, K); init = zero(eltype(C))) / M
    return σ2 - tail - lin
end

# --- the random logistic map -----------------------------------------------------------------

"""
    logistic_orbit(a, ε, noise, Ms, L, burnin, seed) -> (nseg, s1, s2)

One orbit of ``x \\mapsto ax(1 - x) + ω``, of length `L` after `burnin` iterates, started at
`rand` from `Xoshiro(seed)`, which also draws ``ω``: uniform on ``[-ε, ε]`` for
`noise = "uniform"`, Gaussian of standard deviation ``ε`` with the state reduced modulo 1 for
`"gaussian"`. For each `M` in `Ms`, the number of segments of length `M` and the sums of the
segment means of ``\\cos 2πx`` and of their squares. An orbit that leaves ``[0,1]`` is an error.
"""
function logistic_orbit(a, ε, noise::AbstractString, Ms, L::Integer, burnin::Integer, seed::Integer)
    rng = Xoshiro(seed)
    x = rand(rng)
    advance(x) = noise == "uniform" ? a * x * (1 - x) + ε * (2rand(rng) - 1) :
                                      mod(a * x * (1 - x) + ε * randn(rng), 1.0)
    for _ = 1:burnin
        x = advance(x)
    end
    nM = length(Ms)
    part = zeros(nM); cnt = zeros(Int, nM); s1 = zeros(nM); s2 = zeros(nM); nseg = zeros(Int, nM)
    for _ = 1:L
        0 <= x <= 1 || error("orbit left [0,1] at eps = $ε")
        v = Base.cospi(2x)
        @inbounds for i = 1:nM
            part[i] += v
            cnt[i] += 1
            if cnt[i] == Ms[i]
                y = part[i] / Ms[i]
                s1[i] += y; s2[i] += y * y; nseg[i] += 1
                part[i] = 0.0; cnt[i] = 0
            end
        end
        x = advance(x)
    end
    return nseg, s1, s2
end
