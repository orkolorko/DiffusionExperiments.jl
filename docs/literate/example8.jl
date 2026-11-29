# # Example 8: the cycles of the floating-point orbits of Lanford's map
#
# sec:empirical of the paper: a Float64 orbit of Lanford's map ``T(x) = x(5 - x)/2 \bmod 1`` is an
# orbit of a map of a finite set into itself, so it is eventually periodic. From the starting
# points of the batch means runs of Example 6, after the same burn-in, Brent's algorithm gives
# the transient ``\mu`` (iterates before the cycle is entered) and the period ``\lambda``.
#
#     julia --project=. -t 64 docs/literate/example8.jl
#
# Two seedings of the starting points: `new`, `Xoshiro(SEED * 1_000_003 + c)` for orbit ``c``,
# as in Example 6; and `old`, `Xoshiro(SEED + c)`, as in the batch means runs before commit
# 4d8ae72 of this package. The work is `brent_cycle` with `lanford_step`, documented in the
# package; an orbit whose search exceeds `MAXSTEPS` evaluations is recorded as not found.
#
# Three modes, chosen by what is on disk:
#
# - **from scratch**: no record of this commit and machine, every orbit is run;
# - **continue**: the record exists, and only the orbits it lacks are run;
# - **re-certify**: `VERIFY=1 RECORD=<file>` runs every orbit of a record again from its own
#   seed and burn-in, and compares ``x_0``, ``\mu`` and ``\lambda`` with the recorded ones, which
#   they must equal.

using DiffusionExperiments
using CertifiedRecords
using Random: Xoshiro
using Printf

const SCRIPT = splitext(basename(@__FILE__))[1]
const HOST = gethostname()
const COMMIT = try readchomp(`git -C $(pkgdir(DiffusionExperiments)) rev-parse --short HEAD`) catch; "unknown" end
const OUT = get(ENV, "OUT", joinpath(homedir(), "ResearchData", "Diffusion_Data"))
const T_START = time()

# ## Parameters
#
# The values of sec:empirical: 64 orbits in each seeding from `SEED = 20261005`, burn-in ``10^4``,
# at most ``8\cdot10^9`` evaluations per orbit.

const VERIFY = get(ENV, "VERIFY", "0") == "1"
const SEED = parse(Int, get(ENV, "SEED", "20261005"))
const CHUNKS = parse(Int, get(ENV, "CHUNKS", "64"))
const SCHEMES = split(get(ENV, "SCHEME", "old,new"), ",")
const BURNIN = parse(Int, get(ENV, "BURNIN", "10000"))
const MAXSTEPS = parse(Int, get(ENV, "MAXSTEPS", "8000000000"))

@printf("# %s on %s, %d threads, commit %s\n", SCRIPT, HOST, Threads.nthreads(), COMMIT)

# ## Stage 1: one orbit
#
# The starting point is `rand` from the seed, followed by `burnin` iterates; then Brent's
# algorithm.

function cycle(seed, burnin, maxsteps)
    x = rand(Xoshiro(seed))
    for _ = 1:burnin
        x = lanford_step(x)
    end
    return (x, brent_cycle(lanford_step, x, maxsteps)...)
end

# ## Stage 2: every orbit, and the periods found

const COLS = ["scheme", "chunk", "rng_seed", "burnin", "maxsteps", "x0", "mu", "lambda"]

function summary(rows)
    for s in unique(r[1] for r in rows)
        rs = [r for r in rows if r[1] == s]
        found = [r for r in rs if r[end] > 0]
        @printf("%s: %d of %d orbits periodic within the step limit\n", s, length(found), length(rs))
        isempty(found) && continue
        mus = sort([r[end-1] for r in found])
        lams = sort([r[end] for r in found])
        @printf("   transient mu: min %d, median %d, max %d\n", mus[1], mus[(end+1)÷2], mus[end])
        @printf("   period lambda: min %d, median %d, max %d; distinct periods %s\n", lams[1],
                lams[(end+1)÷2], lams[end], join(["$p ($(count(==(p), lams)))" for p in unique(lams)], ", "))
    end
end

if VERIFY
    # ## Re-certify
    file = ENV["RECORD"]
    recrows = last(read_record(file))
    got = Vector{Any}(undef, length(recrows))
    Threads.@threads :dynamic for i in eachindex(recrows)
        d = recrows[i]
        got[i] = cycle(parse(Int, d["rng_seed"]), parse(Int, d["burnin"]), parse(Int, d["maxsteps"]))
    end
    bad = count(i -> string.(got[i]) != (recrows[i]["x0"], recrows[i]["mu"], recrows[i]["lambda"]),
                eachindex(recrows))
    summary([(d["scheme"], parse(Int, d["mu"]), parse(Int, d["lambda"])) for d in recrows])
    @printf("# %d orbits re-run, %d differ\n", length(recrows), bad)
    bad == 0 || error("$bad rows of $file do not reproduce")
else
    record = joinpath(OUT, "$SCRIPT.float_cycles.$COMMIT.$HOST.tsv")
    created = open_record(record, run_header(DiffusionExperiments, SCRIPT; seed = SEED), COLS)
    done = recorded_keys(record, "rng_seed", "burnin", "maxsteps")
    @printf("# %s %s, %d rows already on record\n", created ? "started" : "continuing",
            basename(record), length(done))
    jobs = [(s, c, s == "old" ? SEED + c : SEED * 1_000_003 + c) for s in SCHEMES for c = 1:CHUNKS]
    filter!(j -> (string(j[3]), string(BURNIN), string(MAXSTEPS)) ∉ done, jobs)
    res = Vector{Any}(undef, length(jobs))
    t = @elapsed Threads.@threads :dynamic for i in eachindex(jobs)
        s, c, seed = jobs[i]
        res[i] = (s, c, seed, BURNIN, MAXSTEPS, cycle(seed, BURNIN, MAXSTEPS)...)
    end
    for r in res
        append_record(record, collect(r))
    end
    summary([(d["scheme"], parse(Int, d["mu"]), parse(Int, d["lambda"])) for d in last(read_record(record))])
    @printf("# %.1f s; wrote %s\n", t, record)
    # the Manifest of the run beside its record, and the numbers the paper quotes from it
    created && save_environment(record)
    @printf("# summary %s\n", basename(write_summary(record, ["scheme", "chunk", "rng_seed"], ["x0" => "exact", "mu" => "count", "lambda" => "count"]; script = SCRIPT)))

end
@printf("# wall time %.1f s\n", time() - T_START)
