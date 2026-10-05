# Lanford's map with additive Gaussian noise on the circle, observable cos(2 pi x):
# the enclosure of sigma^2 given by Theorem 4.3, Fourier scheme, case (ii),
# strong space A_eta, resolvent from Proposition B.1.
#
#   XI=0.1 NLIST=4,8,16,24,32 PREC=512 julia --project=. scripts/noise_theorem.jl
#
# Writes ~/ResearchData/Diffusion_Data/noise_theorem.<host>.tsv (one row per N,
# at the strip width eta that minimises the bound) and the coefficients of h_N and
# u~ at the largest N to noise_functions.<host>.tsv.

using DiffusionExperiments
const DE = DiffusionExperiments
using RigorousInvariantMeasures
using IntervalArithmetic
using IntervalArithmetic: mid, radius
using GenericSchur, FFTW, Symbolics
using Printf

say(args...) = (println(args...); flush(stdout))
up(x) = BigFloat(sup(x))
# printed upper bounds: inflate by 1e-6 before rounding to 7 digits, so the text is >= the bound
fmt(x::Interval) = @sprintf("%.6e", BigFloat(sup(x)) * (1 + big"1e-6"))
fmt(x::BigFloat) = @sprintf("%.6e", x * (1 + big"1e-6"))
fmt(x) = string(x)

const PREC = parse(Int, get(ENV, "PREC", "512"))
setprecision(BigFloat, PREC)
const XI = parse(Float64, get(ENV, "XI", "0.1"))
const NLIST = parse.(Int, split(get(ENV, "NLIST", "4,8,16,24,32"), ","))
const ETAS = collect(0.01:0.01:parse(Float64, get(ENV, "ETAMAX", "15.0")))
const HOST = gethostname()
const OUT = joinpath(homedir(), "ResearchData", "Diffusion_Data")

D64 = mod1_dynamic(x -> 2 * x + 0.5 * x * (1 - x))
Mw = RigorousInvariantMeasures.bound_weak_norm_abstract(Chebyshev(8, Eρ(2.0)), D64)
say("host ", HOST, ", precision ", PREC, " bits; xi = ", XI, "; M_w <= ", Mw)

mkpath(OUT)
tsv = joinpath(OUT, "noise_theorem_xi$(XI).$HOST.tsv")
cols = ["N", "prec", "xi", "eta", "b", "M_w", "R_N", "K_N", "delta_N", "R_s", "eps_N", "d_N",
        "r_tilde", "E_P", "E_2", "E_mu", "bound", "sigma2_mid", "sigma2_rad", "t_matrix", "t_bound"]
open(io -> println(io, join(cols, '\t')), tsv, "w")

local last
for N in NLIST
    tm = @elapsed Q = DE.lanford_noise_matrix(N, XI)
    tb = @elapsed r = DE.theorem_bound_fourier_noise(Q, XI, ETAS, Mw)
    global last = r
    isempty(r.rows) && (say("N = $N: no eta with kappa < 1"); continue)
    best = r.rows[argmin([up(x.total) for x in r.rows])]
    σ = real(r.σ2)
    say(@sprintf("N = %3d: sigma^2 = %s  (imaginary part in [%.2g, %.2g])", N,
                 string(Float64(mid(σ))), Float64(inf(imag(r.σ2))), Float64(sup(imag(r.σ2)))))
    say(@sprintf("   eta = %.2f: bound %.4g = E_P %.3g + E_2 %.3g + E_mu %.3g; b = %.4g, K_N = %.3g, delta_N = %.3g, R_s <= %.5g",
                 best.η, up(best.total), up(best.EP), up(best.E2), up(best.Eμ), up(best.b), up(best.KN),
                 up(best.δN), up(best.Rs)))
    say(@sprintf("   R_N <= %.5g (SVD %.5g, Delta %.2g), eps_N %.3g, ||r~|| %.3g, d_N %.3g; matrix %.1f s, bound %.1f s",
                 up(r.RN), r.minv, up(r.Δ), up(r.εN), up(r.rnorm), up(best.dN), tm, tb))
    row = Any[N, PREC, XI, best.η, up(best.b), Mw, up(r.RN), up(best.KN), up(best.δN), up(best.Rs),
              up(r.εN), up(best.dN), up(r.rnorm), up(best.EP), up(best.E2), up(best.Eμ),
              up(best.total), string(mid(σ)), up(radius(σ)), tm, tb]
    open(io -> println(io, join(fmt.(row), '\t')), tsv, "a")
end

fn = joinpath(OUT, "noise_functions_xi$(XI).$HOST.tsv")
open(fn, "w") do io
    println(io, "j\tre_h\tim_h\tre_u\tim_u")
    Nl = (length(last.hN) - 1) ÷ 2
    for (i, j) in enumerate(-Nl:Nl)
        h, u = last.hN[i], last.ut[i]
        println(io, j, '\t', Float64(mid(real(h))), '\t', Float64(mid(imag(h))), '\t',
                Float64(mid(real(u))), '\t', Float64(mid(imag(u))))
    end
end
say("wrote ", tsv, " and ", fn)
