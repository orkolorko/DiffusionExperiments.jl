# Transient and period of Float64 orbits of Lanford's map T(x) = x(5 - x)/2 mod 1, computed
# exactly as in batch_means.jl, from the starting points that batch_means.jl uses.
#
#   SEED=20261005 CHUNKS=64 SCHEME=both MAXSTEPS=8000000000 julia -t 64 scripts/float_cycles.jl
#
# SCHEME old: Xoshiro(SEED + chunk), as in the runs named batch_means_<system>_Float64.<host>.tsv;
#        new: Xoshiro(SEED * 1_000_003 + chunk), as from commit 4d8ae72; both: the two.
# The orbit starts after BURNIN iterates, as in batch_means.jl. Brent's algorithm gives the
# period lambda and the transient mu (iterates before the cycle is entered); an orbit whose
# search exceeds MAXSTEPS map evaluations is reported as not found.
# Writes float_cycles_seed<SEED>.<host>.tsv in ~/ResearchData/Diffusion_Data.

using Random, Printf

say(args...) = (println(args...); flush(stdout))

const SEED = parse(Int, get(ENV, "SEED", "20261005"))
const CHUNKS = parse(Int, get(ENV, "CHUNKS", "64"))
const SCHEME = get(ENV, "SCHEME", "both")
const BURNIN = parse(Int, get(ENV, "BURNIN", "10000"))
const MAXSTEPS = parse(Int, get(ENV, "MAXSTEPS", "8000000000"))
const HOST = gethostname()
const DATA = get(ENV, "DATADIR", joinpath(homedir(), "ResearchData", "Diffusion_Data"))

lanford(x::Float64) = (y = x * (5.0 - x) * 0.5; y >= 1.0 ? y - 1.0 : y)

"Brent's cycle detection from x0: (mu, lambda), or (-1, -1) beyond MAXSTEPS evaluations."
function brent(x0)
    power = lam = 1
    tortoise = x0
    hare = lanford(x0)
    steps = 1
    while tortoise != hare
        if power == lam
            tortoise = hare
            power *= 2
            lam = 0
        end
        hare = lanford(hare)
        lam += 1
        steps += 1
        steps > MAXSTEPS && return (-1, -1)
    end
    tortoise = hare = x0
    for _ = 1:lam
        hare = lanford(hare)
    end
    mu = 0
    while tortoise != hare
        tortoise = lanford(tortoise)
        hare = lanford(hare)
        mu += 1
    end
    return (mu, lam)
end

function start(seed)
    rng = Xoshiro(seed)
    x = rand(rng)
    for _ = 1:BURNIN
        x = lanford(x)
    end
    return x
end

schemes = SCHEME == "both" ? ["old", "new"] : [SCHEME]
jobs = [(s, c) for s in schemes for c = 1:CHUNKS]
res = Vector{Any}(undef, length(jobs))
t = @elapsed Threads.@threads :dynamic for i in eachindex(jobs)
    s, c = jobs[i]
    seed = s == "old" ? SEED + c : SEED * 1_000_003 + c
    x0 = start(seed)
    res[i] = (s, c, seed, x0, brent(x0)...)
end

mkpath(DATA)
out = joinpath(DATA, "float_cycles_seed$(SEED).$HOST.tsv")
open(out, "w") do io
    println(io, "scheme\tchunk\trng_seed\tx0\tmu\tlambda")
    for r in res
        println(io, join(r, '\t'))
    end
end
for s in schemes
    rs = [r for r in res if r[1] == s]
    found = [r for r in rs if r[6] > 0]
    say(@sprintf("%s: %d of %d orbits periodic within %d evaluations", s, length(found), length(rs), MAXSTEPS))
    if !isempty(found)
        mus = sort([r[5] for r in found]); lams = sort([r[6] for r in found])
        say(@sprintf("   transient mu: min %d, median %d, max %d", mus[1], mus[(end+1)÷2], mus[end]))
        say(@sprintf("   period lambda: min %d, median %d, max %d; distinct periods %d", lams[1],
                     lams[(end+1)÷2], lams[end], length(unique(lams))))
    end
end
say(@sprintf("%.1f s; wrote %s", t, out))
