# Non-rigorous scan of sigma^2 over the noise amplitude for the random logistic map of Sato, Doan,
# Lamb, Rasmussen: x_{n+1} = a x_n (1 - x_n) + omega_n, omega_n uniform on [-eps, eps], a = 3.83,
# observable cos(2 pi x). With NOISE=gaussian, omega_n is Gaussian of standard deviation eps and the
# state is reduced modulo 1, as in scripts/noise_sweep_theorem.jl. The batch means estimator centred by the grand mean (no certified mean
# exists here), M sum_s (ybar_s - ybar)^2 / (S - 1), with predicted standard deviation
# est * sqrt(2/(S - 1)).
#
#   EPSLIST=1e-5,2e-5,... A=3.83 LOGSM=10 MLIST=1000,10000,100000 SEED=20261005 \
#       julia -t 64 scripts/empirical_scan.jl
#
# CHUNKS independent orbits (default one per thread) from Xoshiro(SEED * 1_000_003 + chunk), started
# at rand() and run for BURNIN iterates. An orbit that leaves [0,1] stops the run with an error.
# Writes empirical_scan_logistic_a<A>_<NOISE>.<host>.tsv in ~/ResearchData/Diffusion_Data, one row per (eps, M).

using Random, Printf

say(args...) = (println(args...); flush(stdout))

const A = parse(Float64, get(ENV, "A", "3.83"))
const NOISE = get(ENV, "NOISE", "uniform")      # uniform on [-eps, eps], or gaussian of std eps mod 1
NOISE in ("uniform", "gaussian") || error("NOISE must be uniform or gaussian")
const EPSLIST = parse.(Float64, split(get(ENV, "EPSLIST",
    join(round.(10 .^ range(-5, -2; length = 31); sigdigits = 3), ",")), ","))
const LOGSM = parse(Int, get(ENV, "LOGSM", "10"))
const MLIST = parse.(Int, split(get(ENV, "MLIST", "1000,10000,100000"), ","))
const SEED = parse(Int, get(ENV, "SEED", "20261005"))
const CHUNKS = parse(Int, get(ENV, "CHUNKS", string(Threads.nthreads())))
const BURNIN = parse(Int, get(ENV, "BURNIN", "100000"))
const HOST = gethostname()
const DATA = get(ENV, "DATADIR", joinpath(homedir(), "ResearchData", "Diffusion_Data"))
all(m -> MLIST[end] % m == 0, MLIST) || error("every M must divide the largest")
const L = (10^LOGSM ÷ CHUNKS) ÷ MLIST[end] * MLIST[end]

function run_chunk(chunk, ε)
    rng = Xoshiro(SEED * 1_000_003 + chunk)
    x = rand(rng)
    step(x) = NOISE == "uniform" ? A * x * (1 - x) + ε * (2rand(rng) - 1) :
                                   mod(A * x * (1 - x) + ε * randn(rng), 1.0)
    for _ = 1:BURNIN
        x = step(x)
    end
    nM = length(MLIST)
    part = zeros(nM); cnt = zeros(Int, nM); s1 = zeros(nM); s2 = zeros(nM); nseg = zeros(Int, nM)
    for _ = 1:L
        0 <= x <= 1 || error("orbit left [0,1] at eps = $ε")
        v = cospi(2x)
        @inbounds for i = 1:nM
            part[i] += v
            cnt[i] += 1
            if cnt[i] == MLIST[i]
                y = part[i] / MLIST[i]
                s1[i] += y; s2[i] += y * y; nseg[i] += 1
                part[i] = 0.0; cnt[i] = 0
            end
        end
        x = step(x)
    end
    return nseg, s1, s2
end

mkpath(DATA)
out = joinpath(DATA, "empirical_scan_logistic_a$(A)_$(NOISE).$HOST.tsv")
open(io -> println(io, "eps\tM\tS\tmean\test_grand\tsd_pred\torbits\titerates\tseed"), out, "w")
say(@sprintf("a = %g, %d orbits of %d iterates, burn-in %d, seed %d", A, CHUNKS, L, BURNIN, SEED))
for ε in EPSLIST
    res = Vector{Any}(undef, CHUNKS)
    t = @elapsed Threads.@threads :dynamic for c = 1:CHUNKS
        res[c] = run_chunk(c, ε)
    end
    for (i, M) in enumerate(MLIST)
        S = sum(r[1][i] for r in res)
        s1 = sum(r[2][i] for r in res)
        s2 = sum(r[3][i] for r in res)
        ybar = s1 / S
        est = M * (s2 - S * ybar^2) / (S - 1)
        sd = est * sqrt(2 / (S - 1))
        say(@sprintf("eps = %.3g  M = %6d  mean %+.6f  sigma^2 ~ %.6f +- %.2g  (%.1f s)", ε, M, ybar, est, sd, t))
        open(io -> println(io, join(Any[ε, M, S, ybar, est, sd, CHUNKS, L, SEED], '\t')), out, "a")
    end
end
say("wrote ", out)
