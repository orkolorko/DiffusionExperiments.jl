# The unimodal map T_{alpha,beta}(x) = beta - (1 + beta)|x|^alpha on [-1,1], reduced mod 2, with
# additive Gaussian noise of standard deviation xi, observable phi(x) = cos(pi x): the enclosure of
# sigma^2 given by Theorem 4.3, Fourier scheme, case (ii), strong space A_eta, resolvent from
# Proposition B.1 (Section "A unimodal map with additive Gaussian noise" of the paper).
#
#   ALPHA=3.5 BETA=1 XI=0.1 NLIST=32,64,128 OVERSAMPLE=1024 PREC=256 julia --project=. -t 16 scripts/unimodal_noise_theorem.jl
#
# In the variable y = (x + 1)/2 on [0,1] the noise has standard deviation xi/2, the Fourier
# multiplier of the kernel is exp(-pi^2 xi^2 j^2 / 2) (PlateauExperiment.NoiseInterval(xi, K)), and
# phi = -cos(2 pi y); sigma^2(-phi) = sigma^2(phi), so the evaluator's cos(2 pi y) gives the same
# enclosure, and mu_N changes sign. The matrix of L = N_xi L_T is NoiseInterval(xi, N) times
# PlateauExperiment.deterministic_discretized(alpha, beta, N), which encloses the Galerkin matrix
# including the aliasing error of its discrete coefficients. M_w <= ||rho_xi||_{L^2} =
# (sum_j exp(-pi^2 xi^2 j^2))^{1/2}, since L_T is a contraction of L^1.
#
# The logistic map x -> a x(1 - x) is T_{2, a/2 - 1} in y = 2x - 1, with noise of standard deviation
# xi/2 in x: ALPHA=2 BETA=0.915 is a = 3.83.
#
# Writes ~/ResearchData/Diffusion_Data/unimodal_noise_theorem_a<ALPHA>_b<BETA>_xi<XI>_os<OVERSAMPLE>.<host>.tsv,
# one row per N at the strip width eta that minimises the bound, and the coefficients of h_N and
# u~ at the largest N to unimodal_noise_functions_a<ALPHA>_b<BETA>_xi<XI>_os<OVERSAMPLE>.<host>.tsv.

using DiffusionExperiments
const DE = DiffusionExperiments
using PlateauExperiment
using IntervalArithmetic
using IntervalArithmetic: mid
using BallArithmetic: BallArithmetic
using LinearAlgebra, Printf

say(args...) = (println(args...); flush(stdout))
up(x) = BigFloat(IntervalArithmetic.sup(x))

const PREC = parse(Int, get(ENV, "PREC", "256"))
setprecision(BigFloat, PREC)
const ALPHA = parse(Float64, get(ENV, "ALPHA", "3.5"))
const BETA = parse(Float64, get(ENV, "BETA", "1"))
# the map is T_{alpha,beta} for the rationals nearest these decimals (183/200 for 0.915), as intervals
const ALPHA_I = interval(rationalize(ALPHA))
const BETA_I = interval(rationalize(BETA))
const XI = parse(Float64, get(ENV, "XI", "0.1"))
const NLIST = parse.(Int, split(get(ENV, "NLIST", "32,64,128"), ","))
const OVERSAMPLE = parse(Int, get(ENV, "OVERSAMPLE", "1024"))   # samples per frequency, N_FFT = OVERSAMPLE * N
const ETAS = collect(0.01:0.01:parse(Float64, get(ENV, "ETAMAX", "15.0")))
const HOST = gethostname()
const OUT = joinpath(homedir(), "ResearchData", "Diffusion_Data")
const T = BigFloat
const CI = Complex{Interval{T}}

# ||rho_xi||_{L^2}^2 = sum_j exp(-a j^2), a = pi^2 xi^2: terms up to J, then the tail
# sum_{j>J} exp(-a j^2) <= int_J^inf exp(-a t^2) dt <= exp(-a J^2)/(2 a J), twice for j < 0.
function rho_L2(ξ)
    a = interval(T, π)^2 * interval(T, rationalize(ξ))^2
    J = ceil(Int, sqrt(200 / IntervalArithmetic.inf(a)))
    s = 1 + 2 * sum(exp(-a * j^2) for j = 1:J)
    s += 2 * exp(-a * J^2) / (2a * J)
    return sqrt(s)
end
const MW = rho_L2(XI)

"The matrix of N_xi L_T at frequency N, enclosed, reindexed from [0:N; -N:-1] to -N:N."
function unimodal_noise_matrix(N)
    P = PlateauExperiment.deterministic_discretized(ALPHA_I, BETA_I, N; N = OVERSAMPLE * N)  # aliasing in
    D = PlateauExperiment.NoiseInterval(interval(rationalize(XI)), N)      # xi as the interval 1/10
    pos(j) = j >= 0 ? j + 1 : j + 2N + 2
    Q = Matrix{CI}(undef, 2N + 1, 2N + 1)
    for j = -N:N, k = -N:N
        c = P.c[pos(j), pos(k)]
        r = P.r[pos(j), pos(k)]
        rr = interval(T, -r, r)                          # the disk of radius r lies in the box
        re = interval(T, real(c)) + rr
        im_ = interval(T, imag(c)) + rr
        d = interval(T, IntervalArithmetic.inf(D[pos(j), pos(j)]), IntervalArithmetic.sup(D[pos(j), pos(j)]))
        Q[j+N+1, k+N+1] = complex(d * re, d * im_)
    end
    return Q
end

say(@sprintf("host %s, %d bits; T(x) = %g - (1 + %g)|x|^%g mod 2, xi = %g; M_w <= %.10g; %d samples per frequency",
             HOST, PREC, BETA, BETA, ALPHA, XI, Float64(up(MW)), OVERSAMPLE))

mkpath(OUT)
tag = "a$(ALPHA)_b$(BETA)_xi$(XI)_os$(OVERSAMPLE)"
tsv = joinpath(OUT, "unimodal_noise_theorem_$tag.$HOST.tsv")
cols = ["N", "prec", "alpha", "beta", "xi", "eta", "b", "M_w", "R_N", "K_N", "delta_N", "R_s", "eps_N",
        "d_N", "r_tilde", "E_P", "E_2", "E_mu", "bound", "sigma2_mid", "sigma2_rad", "t_matrix", "t_bound"]
open(io -> println(io, join(cols, '\t')), tsv, "w")

local last
for N in NLIST
    tm = @elapsed Q = unimodal_noise_matrix(N)
    tb = @elapsed r = DE.theorem_bound_fourier_noise(Q, XI / 2, ETAS, Float64(up(MW)))
    global last = r
    isempty(r.rows) && (say("N = $N: no eta with D_N > 0"); continue)
    best = r.rows[argmin([up(x.total) for x in r.rows])]
    σ = real(r.σ2)
    say(@sprintf("N = %3d: sigma^2 = %s", N, string(Float64(mid(σ)))))
    say(@sprintf("   eta = %.2f: bound %.4g = E_P %.3g + E_2 %.3g + E_mu %.3g; B = %.4g, K_N = %.3g, delta_N = %.3g, R_s <= %.5g",
                 best.η, up(best.total), up(best.EP), up(best.E2), up(best.Eμ), up(best.b), up(best.KN),
                 up(best.δN), up(best.Rs)))
    say(@sprintf("   R_N <= %.5g (SVD %.5g, Delta %.2g), eps_N %.3g, ||r~|| %.3g, d_N %.3g; matrix %.1f s, bound %.1f s",
                 up(r.RN), r.minv, up(r.Δ), up(r.εN), up(r.rnorm), up(best.dN), tm, tb))
    row = Any[N, PREC, ALPHA, BETA, XI, best.η, up(best.b), up(MW), up(r.RN), up(best.KN), up(best.δN),
              up(best.Rs), up(r.εN), up(best.dN), up(r.rnorm), up(best.EP), up(best.E2), up(best.Eμ),
              up(best.total), mid(σ), BigFloat(IntervalArithmetic.radius(σ)), tm, tb]
    open(io -> println(io, join(string.(row), '\t')), tsv, "a")
end

fn = joinpath(OUT, "unimodal_noise_functions_$tag.$HOST.tsv")
open(fn, "w") do io
    println(io, "j\tre_h\tim_h\tre_u\tim_u")
    N = (length(last.hN) - 1) ÷ 2
    for j = -N:N
        h = last.hN[j+N+1]
        u = last.ut[j+N+1]
        println(io, j, '\t', Float64(mid(real(h))), '\t', Float64(mid(imag(h))), '\t',
                Float64(mid(real(u))), '\t', Float64(mid(imag(u))))
    end
end
say("wrote ", tsv, " and ", fn)
