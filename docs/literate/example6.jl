# # Example 6: batch means against the certified values
#
# Section 6 of the paper, Table "empirical": the batch means estimator of ``\sigma^2`` from
# floating-point orbits, compared with the certified enclosures of Examples 1 to 4. These are
# estimates, not enclosures; the certified values enter only as the reference.
#
#     julia --project=. -t 64 docs/literate/example6.jl
#
# Each run is one system in one arithmetic from one seed: `CHUNKS` independent orbits, orbit
# ``c`` started at `x0` from `Xoshiro(SEED * 1_000_003 + c)` and run for `BURNIN` iterates
# before recording, ``10^{\mathrm{LOGSM}}`` iterates in all. Each orbit is cut into segments of
# length ``M`` for every ``M`` of `MLIST` in one pass. For each ``M`` the estimator is centred in
# two ways:
#
# - at ``\mu_N``, the mean of ``\varphi`` against the computed density ``h_N`` of the example:
#   ``\frac1S\sum_s M(\bar y_s - \mu_N)^2``;
# - at the grand mean ``\bar y``: ``\frac{M}{S - 1}\sum_s(\bar y_s - \bar y)^2``.
#
# ``Z = (\hat\sigma^2 - \sigma^2_{\mathrm{cert}})/(\sigma^2_{\mathrm{cert}}\sqrt{2/S})``, with
# ``\sigma^2_{\mathrm{cert}}`` the centre of the narrowest certified enclosure on record. The work
# is in functions of the package, each documented where it lives:
#
# - `empirical_system`: the map, the observable, ``\mu_N`` and ``\sigma^2_{\mathrm{cert}}``, read
#   from the newest records of Examples 1 to 4 in the output directory;
# - `batch_orbit`: one orbit and its segment sums;
# - `batch_means_estimate`: the two estimators and their ``Z``.
#
# Three modes, chosen by what is on disk:
#
# - **from scratch**: no record of this commit and machine, every run is made;
# - **continue**: the record exists, and only the runs it lacks are made;
# - **re-certify**: `VERIFY=1 RECORD=<file>` makes every run of a record again, from its own
#   seeds, orbit lengths and certified values, and compares every estimate with the recorded one,
#   which it must equal: the orbits are deterministic given the seed.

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
# The runs of Table "empirical": Lanford's map with ``x^2`` and ``\cos 2\pi x`` in Float64 and
# 128-bit arithmetic, the noisy Lanford map for ``\xi = 1/10`` and ``1/50`` in Float64;
# ``10^{10}`` iterates in 64 orbits after ``10^4`` of burn-in, ``M`` from ``10^2`` to ``10^6``, so
# that each orbit has ``1.56\cdot10^8`` iterates, a multiple of the largest ``M``.
# A run is `system:arith`, `arith` being `Float64` or a number of bits (Lanford's map only).
# `SRCHOST` is the host of the records the certified values are read from.

const VERIFY = get(ENV, "VERIFY", "0") == "1"
const RUNS = [Tuple(split(r, ":")) for r in split(get(ENV, "RUNS",
    "lanford_x2:Float64,lanford_x2:128,lanford_cos:Float64,lanford_cos:128,noise_xi0.1:Float64,noise_xi0.02:Float64"), ",")]
const SEEDS = parse.(Int, split(get(ENV, "SEEDS", "20261005"), ","))
const LOGSM = parse(Int, get(ENV, "LOGSM", "10"))
const MLIST = parse.(Int, split(get(ENV, "MLIST", "100,1000,10000,100000,1000000"), ","))
const CHUNKS = parse(Int, get(ENV, "CHUNKS", string(Threads.nthreads())))
const BURNIN = parse(Int, get(ENV, "BURNIN", "10000"))
const SRCHOST = get(ENV, "SRCHOST", HOST)
all(m -> MLIST[end] % m == 0, MLIST) || error("every M must divide the largest")

@printf("# %s on %s, %d threads, commit %s\n", SCRIPT, HOST, Threads.nthreads(), COMMIT)

# ## Stage 1: the systems and their certified values
#
# Read once per system; the files they come from are written in every row.

const SYSTEMS = Dict(name => empirical_system(name, OUT; host = SRCHOST)
                     for name in unique(first.(RUNS)))
for (name, s) in sort(collect(SYSTEMS); by = first)
    @printf("#   %-14s mu_N = %.17g, sigma2_cert = %.17g (half-width %.2e), from %s and %s\n", name,
            s.μN, s.σ2cert, Float64(s.σ2rad), basename(s.files[1]), basename(s.files[2]))
end

# ## Stage 2: the orbits and the estimates
#
# One run is `chunks` orbits in parallel, each of `L` iterates, ``L`` a multiple of the largest
# ``M``; one row per ``M``.

const COLS = ["system", "arith", "logsm", "seed", "chunks", "L", "burnin", "M", "S", "mu_N",
              "sigma2_cert", "est_muN", "est_grand", "sd_pred", "Z_muN", "Z_grand", "seconds",
              "cert_record", "functions_file"]

function run(name, arith, seed, chunks, L, burnin, Ms)
    sys = SYSTEMS[name]
    T = arith == "Float64" ? Float64 : BigFloat
    T === Float64 || startswith(name, "lanford_") || error("only Lanford's map is run in BigFloat")
    res = Vector{Any}(undef, chunks)
    t = @elapsed setprecision(BigFloat, T === BigFloat ? parse(Int, arith) : precision(BigFloat)) do
        Threads.@threads :dynamic for c = 1:chunks
            res[c] = batch_orbit(sys, T, seed * 1_000_003 + c, Ms, L, burnin)
        end
    end
    rows = map(enumerate(Ms)) do (i, M)
        S = sum(r[1][i] for r in res)
        e = batch_means_estimate(M, S, sum(r[2][i] for r in res), sum(r[3][i] for r in res), sys.σ2cert)
        @printf("%-14s %-7s seed %-9d M = %7d  S = %11d  est_muN = %.6f  est_grand = %.6f  sd %.2e  Z_muN = %+.2f  Z_grand = %+.2f\n",
                name, arith, seed, M, S, e.est_mu, e.est_grand, e.sd, e.Z_mu, e.Z_grand)
        (M = M, S = S, e = e)
    end
    flush(stdout)
    return rows, t
end

if VERIFY
    # ## Re-certify
    #
    # Every run of `RECORD` is made again with its own seed, chunks, ``L``, burn-in and ``M``;
    # the system must read the same certified values, and every estimate must equal the
    # recorded one.
    file = ENV["RECORD"]
    recrows = last(read_record(file))
    keys_ = unique((d["system"], d["arith"], d["seed"], d["chunks"], d["L"], d["burnin"]) for d in recrows)
    bad = let bad = 0
        for (name, arith, seed, chunks, L, burnin) in keys_
            mine = filter(d -> (d["system"], d["arith"], d["seed"]) == (name, arith, seed), recrows)
            sys = SYSTEMS[name]
            string(sys.μN) == mine[1]["mu_N"] && string(sys.σ2cert) == mine[1]["sigma2_cert"] ||
                error("$name: the records in $OUT give mu_N = $(sys.μN), sigma2_cert = $(sys.σ2cert); the run had $(mine[1]["mu_N"]), $(mine[1]["sigma2_cert"]) from $(mine[1]["cert_record"])")
            Ms = [parse(Int, d["M"]) for d in mine]
            rows, _ = run(name, arith, parse(Int, seed), parse(Int, chunks), parse(Int, L),
                          parse(Int, burnin), Ms)
            for (d, r) in zip(mine, rows)
                ok = string(r.S) == d["S"] && string(r.e.est_mu) == d["est_muN"] &&
                     string(r.e.est_grand) == d["est_grand"]
                ok || @printf("     M = %d: DIFFERS from the record (est_muN %s against %s)\n", r.M,
                              string(r.e.est_mu), d["est_muN"])
                bad += !ok
            end
        end
        bad
    end
    @printf("# %d rows re-made, %d differ\n", length(recrows), bad)
    bad == 0 || error("$bad rows of $file do not reproduce")
else
    record = joinpath(OUT, "$SCRIPT.batch_means.$COMMIT.$HOST.tsv")
    created = open_record(record, run_header(DiffusionExperiments, SCRIPT; srchost = SRCHOST), COLS)
    done = recorded_keys(record, "system", "arith", "logsm", "seed")
    @printf("# %s %s, %d rows already on record\n", created ? "started" : "continuing",
            basename(record), length(done))
    L = (10^LOGSM ÷ CHUNKS) ÷ MLIST[end] * MLIST[end]
    L > 0 || error("10^LOGSM too small for CHUNKS and the largest M")
    for (name, arith) in RUNS, seed in SEEDS
        (name, arith, string(LOGSM), string(seed)) ∈ done && continue
        @printf("# %s %s: %d orbits of %d iterates, burn-in %d, seed %d\n", name, arith, CHUNKS, L,
                BURNIN, seed)
        rows, t = run(name, arith, seed, CHUNKS, L, BURNIN, MLIST)
        sys = SYSTEMS[name]
        for r in rows
            append_record(record, Any[name, arith, LOGSM, seed, CHUNKS, L, BURNIN, r.M, r.S, sys.μN,
                                      sys.σ2cert, r.e.est_mu, r.e.est_grand, r.e.sd, r.e.Z_mu,
                                      r.e.Z_grand, round(t; digits = 1), basename(sys.files[1]),
                                      basename(sys.files[2])])
        end
    end
    # the Manifest of the run beside its record, and the numbers the paper quotes from it
    created && save_environment(record)
    @printf("# summary %s\n", basename(write_summary(record, ["system", "arith", "logsm", "seed", "M"], ["S" => "count", "mu_N" => "exact", "sigma2_cert" => "exact", "est_muN" => "exact", "est_grand" => "exact", "sd_pred" => "exact", "Z_muN" => "exact", "Z_grand" => "exact"]; script = SCRIPT)))

    @printf("# wrote %s\n", record)
end
@printf("# wall time %.1f s\n", time() - T_START)
