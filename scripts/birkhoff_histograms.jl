# Histograms of the normalised Birkhoff sums (S_n - n mu_N)/sqrt(n) over independent Float64
# orbits started at Lebesgue-distributed points, against the Gaussian of the certified variance.
#
#   SYSTEMS=lanford_x2,doubling,unimodal_xi0.1,noise_xi0.1 ORBITS=1000000 NLIST=10,100,1000,10000,100000 \
#       SEED=20261005 julia -t 64 scripts/birkhoff_histograms.jl
#
# Systems, mu_N and sigma^2_cert as in scripts/common.jl. Orbit i of a system starts at x0() drawn
# from Xoshiro(SEED * 1_000_003 + i), which also draws its noise. The values of (S_n - n mu_N)/sqrt(n)
# are binned into NBINS bins on [-5 sigma_cert, 5 sigma_cert]; values outside are counted apart.
# Writes birkhoff_histograms_<system>.<host>.tsv (n, bin edges, count) and
# birkhoff_moments_<system>.<host>.tsv (n, mean, variance, outside) in ~/ResearchData/Diffusion_Data.

include(joinpath(@__DIR__, "common.jl"))
using Printf

say(args...) = (println(args...); flush(stdout))

const SYSTEMS = split(get(ENV, "SYSTEMS", "lanford_x2,doubling,unimodal_xi0.1,noise_xi0.1"), ",")
const ORBITS = parse(Int, get(ENV, "ORBITS", "1000000"))
const NLIST = parse.(Int, split(get(ENV, "NLIST", "10,100,1000,10000,100000"), ","))
const SEED = parse(Int, get(ENV, "SEED", "20261005"))
const NBINS = parse(Int, get(ENV, "NBINS", "200"))
const HOST = gethostname()
const DATA = get(ENV, "DATADIR", joinpath(homedir(), "ResearchData", "Diffusion_Data"))
issorted(NLIST) || error("NLIST must be increasing")

for name in SYSTEMS
    sys = system(name)
    σ = sqrt(sys.σ2cert)
    lo, hi = -5σ, 5σ
    say(@sprintf("%s: mu_N = %.15g, sigma^2_cert = %.15g; %d orbits, n up to %d", name, sys.μN,
                 sys.σ2cert, ORBITS, NLIST[end]))
    nn = length(NLIST)
    Z = Matrix{Float64}(undef, ORBITS, nn)
    t = @elapsed Threads.@threads :dynamic for i = 1:ORBITS
        rng = Xoshiro(SEED * 1_000_003 + i)
        x = sys.x0(rng)
        S = 0.0
        k = 1
        for n = 1:NLIST[end]
            S += sys.φ(x)
            x = sys.step(x, rng)
            if n == NLIST[k]
                Z[i, k] = (S - n * sys.μN) / sqrt(n)
                k += 1
            end
        end
    end
    edges = range(lo, hi; length = NBINS + 1)
    open(joinpath(DATA, "birkhoff_histograms_$name.$HOST.tsv"), "w") do io
        println(io, "n\tleft\tright\tcount")
        for (k, n) in enumerate(NLIST)
            counts = zeros(Int, NBINS)
            for z in view(Z, :, k)
                lo <= z < hi || continue
                counts[min(NBINS, 1 + floor(Int, (z - lo) / (hi - lo) * NBINS))] += 1
            end
            for b = 1:NBINS
                println(io, n, '\t', edges[b], '\t', edges[b+1], '\t', counts[b])
            end
        end
    end
    open(joinpath(DATA, "birkhoff_moments_$name.$HOST.tsv"), "w") do io
        println(io, "n\tmean\tvariance\toutside\tsigma2_cert\torbits\tseed")
        for (k, n) in enumerate(NLIST)
            z = view(Z, :, k)
            m = sum(z) / ORBITS
            v = sum((z .- m) .^ 2) / (ORBITS - 1)
            out = count(x -> !(lo <= x < hi), z)
            say(@sprintf("   n = %6d: mean %+.4e, variance %.6f (cert %.6f), outside +-5 sigma: %d", n, m, v,
                         sys.σ2cert, out))
            println(io, join(Any[n, m, v, out, sys.σ2cert, ORBITS, SEED], '\t'))
        end
    end
    say(@sprintf("   %.1f s", t))
end
