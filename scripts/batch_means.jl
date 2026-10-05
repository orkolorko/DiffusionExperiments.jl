# Batch means estimates of sigma^2 (Section "Empirical estimates" of the paper), compared with
# the certified values of the main theorem.
#
#   SYSTEM=lanford_x2 ARITH=Float64 LOGSM=10 MLIST=100,1000,10000,100000 SEED=20261005 \
#       julia --project=. -t 64 scripts/batch_means.jl
#
# SYSTEM  lanford_x2, lanford_cos (T(x) = x(5 - x)/2 mod 1), noise_xi0.1, noise_xi0.02
#         (T(x) + xi * N(0,1) mod 1, observable cos 2 pi x).
# ARITH   Float64, or a number of bits for a BigFloat orbit (deterministic systems only).
# LOGSM   log10 of the total number of iterates, split evenly over CHUNKS independent orbits
#         (default: one per thread), each started at rand() from Xoshiro(SEED * 1_000_003 + chunk) and run
#         for BURNIN iterates before recording.
#
# Each orbit is cut into segments of length M for every M in MLIST, in one pass. For each M the
# estimator is reported centred in two ways:
#   est_muN    (1/S) sum_s M (ybar_s - mu_N)^2, with mu_N the mean of phi against the computed
#              invariant density h_N, read from the *_functions_* TSV that lanford_theorem.jl
#              or noise_theorem.jl wrote in ~/ResearchData/Diffusion_Data;
#   est_grand  M sum_s (ybar_s - ybar)^2 / (S - 1), the classical batch means estimator.
# Z = (est - sigma2_cert) / (sigma2_cert sqrt(2/S)), with sigma2_cert the midpoint at the
# largest N of the matching *_theorem_* TSV.
#
# Writes batch_means_<SYSTEM>_<ARITH>_1e<LOGSM>_seed<SEED>.<host>.tsv in ~/ResearchData/Diffusion_Data
# (the first runs, of 2026-10-05, are named batch_means_<SYSTEM>_<ARITH>.<host>.tsv).

using Random, Printf

say(args...) = (println(args...); flush(stdout))

const SYSTEM = get(ENV, "SYSTEM", "lanford_x2")
const ARITH = get(ENV, "ARITH", "Float64")
const LOGSM = parse(Int, get(ENV, "LOGSM", "10"))
const MLIST = parse.(Int, split(get(ENV, "MLIST", "100,1000,10000,100000"), ","))
const SEED = parse(Int, get(ENV, "SEED", "20261005"))
const CHUNKS = parse(Int, get(ENV, "CHUNKS", string(Threads.nthreads())))
CHUNKS < 1_000_003 || error("CHUNKS too large for the seeding")
const BURNIN = parse(Int, get(ENV, "BURNIN", "10000"))
const HOST = gethostname()
const SRCHOST = get(ENV, "SRCHOST", HOST)       # host suffix of the input TSVs
const DATA = get(ENV, "DATADIR", joinpath(homedir(), "ResearchData", "Diffusion_Data"))

SYSTEM in ("lanford_x2", "lanford_cos", "noise_xi0.1", "noise_xi0.02") ||
    error("unknown SYSTEM $SYSTEM")
const NOISY = startswith(SYSTEM, "noise")
const XI = NOISY ? parse(Float64, SYSTEM[9:end]) : 0.0
const OBS = SYSTEM == "lanford_x2" ? :x2 : :cos
NOISY && ARITH != "Float64" && error("noisy systems are run in Float64 only")
all(m -> MLIST[end] % m == 0, MLIST) || error("every M must divide the largest")

# --- reading the TSVs --------------------------------------------------------------------

function readtsv(path)
    lines = readlines(path)
    header = split(lines[1], '\t')
    rows = [split(l, '\t') for l in lines[2:end] if !isempty(l)]
    return header, rows
end
column(header, rows, name) = [r[findfirst(==(name), header)] for r in rows]

# certified sigma^2: midpoint at the largest N of the theorem TSV
theorem_tsv = NOISY ? "noise_theorem_xi$(XI).$SRCHOST.tsv" :
                      "lanford_theorem_$(OBS).$SRCHOST.tsv"
h, r = readtsv(joinpath(DATA, theorem_tsv))
Ns = parse.(Int, column(h, r, "N"))
const SIGMA2_CERT = Float64(parse(BigFloat, column(h, r, "sigma2_mid")[argmax(Ns)]))
const SIGMA2_RAD = parse(BigFloat, column(h, r, "sigma2_rad")[argmax(Ns)])   # may underflow Float64

# mu_N from the coefficients of h_N
"Chebyshev coefficients of f on [-1,1] from its values at the n+1 extrema."
function chebcoeffs(f, n)
    v = [f(cospi(j / n)) for j = 0:n]
    w(j) = j == 0 || j == n ? 0.5 : 1.0     # DCT-I by direct sum; n is small
    c = [2 / n * sum(w(j) * v[j+1] * cospi(j * k / n) for j = 0:n) for k = 0:n]
    c[1] /= 2
    c[end] /= 2
    return c
end
"ell(T_k) = (1/2) int_{-1}^1 T_k = 1/(1 - k^2) for even k, 0 for odd k."
ellT(k) = iseven(k) ? 1 / (1 - k^2) : 0.0
"ell(a b) for Chebyshev series a, b (index k+1 holds the coefficient of T_k)."
function ell_product(a, b)
    s = 0.0
    for (i, ai) in pairs(a), (j, bj) in pairs(b)
        m, k = i - 1, j - 1
        s += ai * bj * (ellT(m + k) + ellT(abs(m - k))) / 2
    end
    return s
end

if NOISY
    h, r = readtsv(joinpath(DATA, "noise_functions_xi$(XI).$SRCHOST.tsv"))
    js = parse.(Int, column(h, r, "j"))
    reh = parse.(Float64, column(h, r, "re_h"))
    c(j) = reh[findfirst(==(j), js)]
    const ELL_H = c(0)                       # Fourier coefficients on T, e^{2 pi i j x}
    const MU_N = (c(-1) + c(1)) / 2          # phi = cos 2 pi x
else
    h, r = readtsv(joinpath(DATA, "lanford_functions_$(OBS).$SRCHOST.tsv"))
    hk = parse.(Float64, column(h, r, "h_k"))  # Chebyshev in t = 2x - 1
    # phi in the variable t: x^2 = 3/8 + T_1/2 + T_2/8; cos 2 pi x = -cos pi t
    φk = OBS == :x2 ? [3 / 8, 1 / 2, 1 / 8] : chebcoeffs(t -> -cospi(t), 64)
    const ELL_H = ell_product(hk, [1.0])
    const MU_N = ell_product(hk, φk)
end
say(@sprintf("%s on %s: ell(h_N) = %.17g, mu_N = %.17g, sigma2_cert = %.17g (radius %s)",
             SYSTEM, HOST, ELL_H, MU_N, SIGMA2_CERT, @sprintf("%.2e", SIGMA2_RAD)))

# --- the orbits ----------------------------------------------------------------------------

lanford(x::Float64) = (y = x * (5.0 - x) * 0.5; y >= 1.0 ? y - 1.0 : y)
lanford(x::BigFloat) = (y = x * (5 - x) / 2; y >= 1 ? y - 1 : y)
φ(x) = OBS == :x2 ? Float64(x * x) : cospi(2 * Float64(x))

"""
One orbit of length L after burn-in; for each M in MLIST, the number of segments and the sums
of d_s and d_s^2, d_s = (segment mean) - mu_N.
"""
function run_chunk(chunk, L, ::Type{T}) where {T}
    rng = Xoshiro(SEED * 1_000_003 + chunk)   # distinct seeds never share an orbit (CHUNKS < 1_000_003)
    x = T === Float64 ? rand(rng) : T(rand(rng))
    step = NOISY ? (x -> mod(lanford(x) + XI * randn(rng), 1.0)) : lanford
    for _ = 1:BURNIN
        x = step(x)
    end
    nM = length(MLIST)
    part = zeros(nM)
    cnt = zeros(Int, nM)
    sd = zeros(nM)
    sd2 = zeros(nM)
    nseg = zeros(Int, nM)
    for _ = 1:L
        v = φ(x)
        @inbounds for i = 1:nM
            part[i] += v
            cnt[i] += 1
            if cnt[i] == MLIST[i]
                d = part[i] / MLIST[i] - MU_N
                sd[i] += d
                sd2[i] += d * d
                nseg[i] += 1
                part[i] = 0.0
                cnt[i] = 0
            end
        end
        x = step(x)
    end
    return nseg, sd, sd2
end

const T_ARITH = ARITH == "Float64" ? Float64 : BigFloat
T_ARITH === BigFloat && setprecision(BigFloat, parse(Int, ARITH))
const L = (10^LOGSM ÷ CHUNKS) ÷ MLIST[end] * MLIST[end]
L > 0 || error("10^LOGSM too small for CHUNKS and the largest M")
say(@sprintf("%d orbits of %d iterates (%s), burn-in %d, threads %d, seed %d",
             CHUNKS, L, ARITH, BURNIN, Threads.nthreads(), SEED))

results = Vector{Any}(undef, CHUNKS)
t = @elapsed Threads.@threads :dynamic for c = 1:CHUNKS
    results[c] = run_chunk(c, L, T_ARITH)
end

mkpath(DATA)
out = joinpath(DATA, "batch_means_$(SYSTEM)_$(ARITH)_1e$(LOGSM)_seed$(SEED).$HOST.tsv")
cols = ["system", "arith", "seed", "chunks", "L", "burnin", "M", "S", "mu_N", "ell_h_N",
        "sigma2_cert", "est_muN", "est_grand", "sd_pred", "Z_muN", "Z_grand", "seconds"]
open(out, "w") do io
    println(io, join(cols, '\t'))
    for (i, M) in enumerate(MLIST)
        S = sum(res[1][i] for res in results)
        Σd = sum(res[2][i] for res in results)
        Σd2 = sum(res[3][i] for res in results)
        est_mu = M * Σd2 / S
        est_grand = M * (Σd2 - Σd^2 / S) / (S - 1)
        sdp = SIGMA2_CERT * sqrt(2 / S)
        Zmu = (est_mu - SIGMA2_CERT) / sdp
        Zg = (est_grand - SIGMA2_CERT) / sdp
        say(@sprintf("M = %7d  S = %11d  est_muN = %.6f  est_grand = %.6f  sd %.2e  Z_muN = %+.2f  Z_grand = %+.2f",
                     M, S, est_mu, est_grand, sdp, Zmu, Zg))
        println(io, join(Any[SYSTEM, ARITH, SEED, CHUNKS, L, BURNIN, M, S, MU_N, ELL_H,
                             SIGMA2_CERT, est_mu, est_grand, sdp, Zmu, Zg, round(t; digits = 1)], '\t'))
    end
end
say(@sprintf("%.1f s; wrote %s", t, out))
