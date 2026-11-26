# The perturbed doubling map T(y) = 2y + sin(2 pi y)/10 on the circle, observable cos(2 pi y): the
# enclosure of sigma^2 given by Theorem 4.3, Fourier scheme, case (i), strong space W^{m,1}
# (Section "A perturbation of the doubling map" of the paper), resolvent from Proposition B.1.
#
#   SOBOLEV=3 NLIST=32,64,128 OVERSAMPLE=8 PREC=256 julia --project=. -t 16 scripts/doubling_theorem.jl
#
# The matrix is circle_map_matrix (src/AnalyticCircleMap.jl), with |Im T| <= 2s + sinh(2 pi s)/10
# on |Im y| <= s. A, B are dfly(W{m,1}, L1, D) of RigorousInvariantMeasures, D the same map as a
# PwMap (mod1_dynamic), since the Lasota-Yorke constants are computed branch by branch.
# M_w <= (2/(2 - pi/5))^{1/2} (Section "A perturbation of the doubling map").
#
# Writes ~/ResearchData/Diffusion_Data/doubling_theorem_m<m>_os<OVERSAMPLE>.<host>.tsv, one row per N,
# and the coefficients of h_N and u~ at the largest N to doubling_functions_m<m>_os<OVERSAMPLE>.<host>.tsv.

using DiffusionExperiments
const DE = DiffusionExperiments
using RigorousInvariantMeasures
using IntervalArithmetic
using IntervalArithmetic: mid
using FFTW, Symbolics          # FourierAdjoint assembly and the W{k,l} dfly are package extensions
using LinearAlgebra, Printf

say(args...) = (println(args...); flush(stdout))
up(x) = BigFloat(IntervalArithmetic.sup(x))

const PREC = parse(Int, get(ENV, "PREC", "256"))
setprecision(BigFloat, PREC)
const SOBOLEV = parse(Int, get(ENV, "SOBOLEV", "3"))
const NLIST = parse.(Int, split(get(ENV, "NLIST", "32,64,128"), ","))
const OVERSAMPLE = parse(Int, get(ENV, "OVERSAMPLE", "8"))
const HOST = gethostname()
const OUT = joinpath(homedir(), "ResearchData", "Diffusion_Data")
const T = BigFloat

Tmap(y) = 2 * y + interval(1) / 10 * Base.sinpi(2 * y)
ψ(s) = 2 * s + sinh(2 * interval(T, π) * s) / 10

D = mod1_dynamic(Tmap)
c = dfly(W{SOBOLEV,1}, L1, D)
A, B = c
a = copy(strong_kind(c).a)   # the weights of the seminorm V in which A, B hold
Mw = sqrt(interval(T, 2) / (2 - interval(T, π) / 5))
say(@sprintf("host %s, %d bits; T(y) = 2y + sin(2 pi y)/10, W^{%d,1}: A = %.10g, B = %.10g, M_w <= %.10g; %d samples per frequency",
             HOST, PREC, SOBOLEV, A, B, Float64(up(Mw)), OVERSAMPLE))

mkpath(OUT)
tag = "m$(SOBOLEV)_os$(OVERSAMPLE)"
tsv = joinpath(OUT, "doubling_theorem_$tag.$HOST.tsv")
cols = ["N", "prec", "m", "oversample", "A", "B", "M_w", "R_N", "K_N", "delta_N", "D_N", "R_s", "eps_N",
        "d_N", "r_tilde", "E_P", "E_2", "E_mu", "bound", "sigma2_mid", "sigma2_rad", "t_matrix", "t_bound"]
open(io -> println(io, join(cols, '\t')), tsv, "w")

local last
for N in NLIST
    tm = @elapsed Q = DE.circle_map_matrix(Tmap, ψ, N; N = OVERSAMPLE * N, T = T)
    tb = @elapsed r = DE.theorem_bound_fourier_sobolev(Q, A, B, Float64(up(Mw)), a)
    global last = r
    σ = real(r.σ2)
    say(@sprintf("N = %3d: sigma^2 = %s", N, string(Float64(mid(σ)))))
    say(@sprintf("   bound %.4g = E_P %.3g + E_2 %.3g + E_mu %.3g; K_N = %.3g, delta_N = %.3g, D_N = %.6g, R_s <= %.5g",
                 up(r.total), up(r.EP), up(r.E2), up(r.Eμ), up(r.KN), up(r.δN), Float64(mid(r.DN)), up(r.Rs)))
    say(@sprintf("   R_N <= %.5g (SVD %.5g, Delta %.2g), eps_N %.3g, ||r~|| %.3g, d_N %.3g; matrix %.1f s, bound %.1f s",
                 up(r.RN), r.minv, up(r.Δ), up(r.εN), up(r.rnorm), up(r.dN), tm, tb))
    row = Any[N, PREC, SOBOLEV, OVERSAMPLE, A, B, up(Mw), up(r.RN), up(r.KN), up(r.δN), mid(r.DN), up(r.Rs),
              up(r.εN), up(r.dN), up(r.rnorm), up(r.EP), up(r.E2), up(r.Eμ), up(r.total), mid(σ),
              BigFloat(IntervalArithmetic.radius(σ)), tm, tb]
    open(io -> println(io, join(string.(row), '\t')), tsv, "a")
end

fn = joinpath(OUT, "doubling_functions_$tag.$HOST.tsv")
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
