# The enclosure of sigma^2 given by Theorem 4.3 (Fourier scheme, case (ii), strong space A_eta) for
# the map T_{alpha,beta} of PlateauExperiment with Gaussian noise, swept over the noise level: the
# Galerkin matrix of the deterministic operator, with its aliasing bound, is assembled ONCE at the
# largest frequency K, and every noise level and every N <= K only multiplies its rows.
#
#   ALPHA=2 BETA=0.915 K=512 NLIST=64,128,256,512 SIGMAS=0.1,0.05,0.02,0.01,0.005 OVERSAMPLE=1024 \
#       julia --project=. -t 32 scripts/noise_sweep_theorem.jl
#
# The logistic map x -> a x(1 - x) on [0,1] is T_{2, a/2 - 1} in 2x - 1, so ALPHA=2 BETA=0.915 is
# a = 3.83, the example of Sato, Doan, Lamb, Rasmussen, here with Gaussian instead of uniform noise
# and the state space reduced modulo 1. SIGMAS are standard deviations in the variable x of the
# logistic map, i.e. on the circle of length 1; the observable is cos(2 pi x). The evaluator runs in
# Float64 intervals, the precision of the matrix.
#
# Writes ~/ResearchData/Diffusion_Data/noise_sweep_a<ALPHA>_b<BETA>_K<K>_os<OVERSAMPLE>.<host>.tsv, one row
# per (sigma, N), at the strip width eta that minimises the bound. The Galerkin matrix is cached as
# galerkin_T_a<ALPHA>_b<BETA>_K<K>_os<OVERSAMPLE>.<host>.jls in the same directory.

using DiffusionExperiments
const DE = DiffusionExperiments
using PlateauExperiment
using IntervalArithmetic
using IntervalArithmetic: mid
using LinearAlgebra, Printf, Serialization

say(args...) = (println(args...); flush(stdout))
up(x) = Float64(IntervalArithmetic.sup(x))

const ALPHA = parse(Float64, get(ENV, "ALPHA", "2"))
const BETA = parse(Float64, get(ENV, "BETA", "0.915"))
const K = parse(Int, get(ENV, "K", "512"))
const NLIST = parse.(Int, split(get(ENV, "NLIST", "64,128,256,512"), ","))
const SIGMAS = parse.(Float64, split(get(ENV, "SIGMAS", "0.1,0.05,0.02,0.01,0.005"), ","))
const OVERSAMPLE = parse(Int, get(ENV, "OVERSAMPLE", "1024"))
const ETAS = collect(0.01:0.01:parse(Float64, get(ENV, "ETAMAX", "15.0")))
const HOST = gethostname()
const OUT = joinpath(homedir(), "ResearchData", "Diffusion_Data")
maximum(NLIST) <= K || error("every N must be <= K")

# The Galerkin matrix depends only on the map, K and the sampling: it is cached in OUT and reused
# when every parameter and the PlateauExperiment code it was built with match; otherwise rebuilt.
const CACHE = joinpath(OUT, "galerkin_T_a$(ALPHA)_b$(BETA)_K$(K)_os$(OVERSAMPLE).$HOST.jls")
const KEY = (alpha = ALPHA, beta = BETA, K = K, oversample = OVERSAMPLE,
             plateau = basename(pkgdir(PlateauExperiment)))
function galerkin_matrix()
    if isfile(CACHE)
        c = deserialize(CACHE)
        if c isa NamedTuple && haskey(c, :key) && c.key == KEY
            return c.P, "loaded from $CACHE"
        end
        say("cache $CACHE does not match $KEY; rebuilding")
    end
    t = @elapsed P = PlateauExperiment.deterministic_discretized(interval(rationalize(ALPHA)),
                                                                interval(rationalize(BETA)), K;
                                                                N = OVERSAMPLE * K)
    mkpath(OUT)
    tmp = CACHE * ".part"
    serialize(tmp, (key = KEY, P = P))
    mv(tmp, CACHE; force = true)
    return P, @sprintf("assembled in %.1f s and saved to %s", t, CACHE)
end
P, how = galerkin_matrix()
say(@sprintf("host %s; T_{%g,%g}, Galerkin matrix at K = %d from %d samples, %s", HOST, ALPHA, BETA,
             K, OVERSAMPLE * K, how))

mkpath(OUT)
tsv = joinpath(OUT, "noise_sweep_a$(ALPHA)_b$(BETA)_K$(K)_os$(OVERSAMPLE).$HOST.tsv")
cols = ["sigma", "N", "K", "oversample", "eta", "b", "M_w", "R_N", "R_s", "eps_N", "d_N", "r_tilde",
        "E_P", "E_2", "E_mu", "bound", "sigma2_mid", "sigma2_rad", "mu_N", "t_bound"]
open(io -> println(io, join(cols, '\t')), tsv, "w")

for σ in SIGMAS, N in NLIST
    Mw = up(DE.gaussian_L2(σ; T = Float64))
    tb = @elapsed begin
        Q = DE.galerkin_noise_matrix(P, σ, N; T = Float64)
        r = DE.theorem_bound_fourier_noise(Q, σ, ETAS, Mw)
    end
    if isempty(r.rows)
        say(@sprintf("sigma = %g, N = %d: no eta with D_N > 0 (R_N <= %.4g)", σ, N, up(r.RN)))
        continue
    end
    best = r.rows[argmin([up(x.total) for x in r.rows])]
    s2 = real(r.σ2)
    say(@sprintf("sigma = %-6g N = %4d: sigma^2 = %.12f +- %.3g  (eta %.2f, R_N %.4g, R_s %.3g, eps_N %.2g; %.1f s)",
                 σ, N, mid(s2), up(best.total), best.η, up(r.RN), up(best.Rs), up(r.εN), tb))
    row = Any[σ, N, K, OVERSAMPLE, best.η, up(best.b), Mw, up(r.RN), up(best.Rs), up(r.εN), up(best.dN),
              up(r.rnorm), up(best.EP), up(best.E2), up(best.Eμ), up(best.total), mid(s2),
              IntervalArithmetic.radius(s2), mid(real(r.μN)), tb]
    open(io -> println(io, join(string.(row), '\t')), tsv, "a")
end
say("wrote ", tsv)
