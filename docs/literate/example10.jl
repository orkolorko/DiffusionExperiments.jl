# # Example 10: a batch means scan of the random logistic map
#
# The random logistic map of Sato, Doan, Lamb and Rasmussen, ``x_{n+1} = ax_n(1 - x_n) + \omega_n``,
# ``a = 3.83``, observable ``\cos 2\pi x``, over the noise amplitude ``\varepsilon``: with
# ``\omega_n`` uniform on ``[-\varepsilon, \varepsilon]``, and with ``\omega_n`` Gaussian of standard
# deviation ``\varepsilon`` and the state reduced modulo 1, the system of Example 5. No certified
# mean exists here, so the estimator is the one centred at the grand mean,
# ``M\sum_s(\bar y_s - \bar y)^2/(S - 1)``, with predicted standard deviation
# ``\hat\sigma^2(2/(S - 1))^{1/2}``. These are estimates.
#
#     julia --project=. -t 64 docs/literate/example10.jl
#
# `CHUNKS` independent orbits, orbit ``c`` started at `rand` from `Xoshiro(SEED * 1_000_003 + c)`
# and run for `BURNIN` iterates; an orbit that leaves ``[0,1]`` stops the run. The work is
# `logistic_orbit`, documented in the package.
#
# Three modes, chosen by what is on disk:
#
# - **from scratch**: no record of this commit and machine, every ``(\text{noise}, \varepsilon)`` is run;
# - **continue**: the record exists, and only those it lacks are run;
# - **re-certify**: `VERIFY=1 RECORD=<file>` runs every row of a record again with its own seed,
#   orbits and burn-in, and compares the estimates with the recorded ones, which they must equal.

using DiffusionExperiments
using CertifiedRecords
using Printf

const SCRIPT = splitext(basename(@__FILE__))[1]
const HOST = gethostname()
const COMMIT = try readchomp(`git -C $(pkgdir(DiffusionExperiments)) rev-parse --short HEAD`) catch; "unknown" end
const OUT = get(ENV, "OUT", joinpath(homedir(), "ResearchData", "Diffusion_Data"))
const T_START = time()

# ## Parameters
#
# ``a = 3.83``; 31 amplitudes from ``10^{-5}`` to ``10^{-2}``, equally spaced in the logarithm and
# rounded to three digits; ``10^{10}`` iterates in all, burn-in ``10^5``, ``M`` from ``10^3`` to
# ``10^5``; both kinds of noise.

const VERIFY = get(ENV, "VERIFY", "0") == "1"
const A = parse(Float64, get(ENV, "A", "3.83"))
const NOISES = split(get(ENV, "NOISE", "uniform,gaussian"), ",")
all(in(("uniform", "gaussian")), NOISES) || error("NOISE must be uniform or gaussian")
const EPSLIST = parse.(Float64, split(get(ENV, "EPSLIST",
    join(round.(10 .^ range(-5, -2; length = 31); sigdigits = 3), ",")), ","))
const LOGSM = parse(Int, get(ENV, "LOGSM", "10"))
const MLIST = parse.(Int, split(get(ENV, "MLIST", "1000,10000,100000"), ","))
const SEED = parse(Int, get(ENV, "SEED", "20261005"))
const CHUNKS = parse(Int, get(ENV, "CHUNKS", string(Threads.nthreads())))
const BURNIN = parse(Int, get(ENV, "BURNIN", "100000"))
all(m -> MLIST[end] % m == 0, MLIST) || error("every M must divide the largest")

@printf("# %s on %s, %d threads, commit %s\n", SCRIPT, HOST, Threads.nthreads(), COMMIT)

# ## Stage 1: the orbits at one amplitude, and the estimates
#
# One row per ``M``.

const COLS = ["a", "noise", "eps", "M", "S", "mean", "est_grand", "sd_pred", "chunks", "L",
              "burnin", "seed", "seconds"]

function scan(a, noise, ε, chunks, L, burnin, seed, Ms)
    res = Vector{Any}(undef, chunks)
    t = @elapsed Threads.@threads :dynamic for c = 1:chunks
        res[c] = logistic_orbit(a, ε, noise, Ms, L, burnin, seed * 1_000_003 + c)
    end
    rows = map(enumerate(Ms)) do (i, M)
        S = sum(r[1][i] for r in res)
        s1 = sum(r[2][i] for r in res)
        s2 = sum(r[3][i] for r in res)
        ybar = s1 / S
        est = M * (s2 - S * ybar^2) / (S - 1)
        sd = est * sqrt(2 / (S - 1))
        @printf("%-8s eps = %.3g  M = %6d  mean %+.6f  sigma^2 ~ %.6f +- %.2g  (%.1f s)\n", noise, ε,
                M, ybar, est, sd, t)
        (M = M, S = S, ybar = ybar, est = est, sd = sd)
    end
    flush(stdout)
    return rows, t
end

if VERIFY
    # ## Re-certify
    file = ENV["RECORD"]
    recrows = last(read_record(file))
    keys_ = unique((d["a"], d["noise"], d["eps"], d["chunks"], d["L"], d["burnin"], d["seed"]) for d in recrows)
    bad = let bad = 0
        for (a, noise, ε, chunks, L, burnin, seed) in keys_
            mine = filter(d -> (d["a"], d["noise"], d["eps"], d["seed"]) == (a, noise, ε, seed), recrows)
            rows, _ = scan(parse(Float64, a), noise, parse(Float64, ε), parse(Int, chunks), parse(Int, L),
                           parse(Int, burnin), parse(Int, seed), [parse(Int, d["M"]) for d in mine])
            for (d, r) in zip(mine, rows)
                ok = (string(r.S), string(r.ybar), string(r.est)) == (d["S"], d["mean"], d["est_grand"])
                ok || @printf("     M = %d: DIFFERS from the record\n", r.M)
                bad += !ok
            end
        end
        bad
    end
    @printf("# %d rows re-run, %d differ\n", length(recrows), bad)
    bad == 0 || error("$bad rows of $file do not reproduce")
else
    record = joinpath(OUT, "$SCRIPT.logistic_scan.$COMMIT.$HOST.tsv")
    created = open_record(record, run_header(DiffusionExperiments, SCRIPT; a = A, seed = SEED), COLS)
    done = recorded_keys(record, "a", "noise", "eps", "seed")
    @printf("# %s %s, %d rows already on record\n", created ? "started" : "continuing",
            basename(record), length(done))
    L = (10^LOGSM ÷ CHUNKS) ÷ MLIST[end] * MLIST[end]
    L > 0 || error("10^LOGSM too small for CHUNKS and the largest M")
    @printf("# a = %g, %d orbits of %d iterates, burn-in %d, seed %d\n", A, CHUNKS, L, BURNIN, SEED)
    for noise in NOISES, ε in EPSLIST
        (string(A), noise, string(ε), string(SEED)) ∈ done && continue
        rows, t = scan(A, noise, ε, CHUNKS, L, BURNIN, SEED, MLIST)
        for r in rows
            append_record(record, Any[A, noise, ε, r.M, r.S, r.ybar, r.est, r.sd, CHUNKS, L, BURNIN,
                                      SEED, round(t; digits = 1)])
        end
    end
    # the Manifest of the run beside its record, and the numbers the paper quotes from it
    created && save_environment(record)
    @printf("# summary %s\n", basename(write_summary(record, ["a", "noise", "eps", "M"], ["S" => "count", "mean" => "exact", "est_grand" => "exact", "sd_pred" => "exact"]; script = SCRIPT)))

    @printf("# wrote %s\n", record)
end
@printf("# wall time %.1f s\n", time() - T_START)
