# Lanford's map T(x) = 2x + x(1-x)/2 mod 1, observable x^2: the enclosure of
# sigma^2 given by Theorem 4.3 of the paper, Chebyshev scheme, case (iii),
# strong space E_{rho,2}, weak space L^2 with the Chebyshev weight.
#
#   R0=3.5 RHO=3.7 KCERT=64 NLIST=16,32,64 PREC=512 julia --project=. -t 16 scripts/lanford_theorem.jl
#
# Writes ~/ResearchData/Diffusion_Data/lanford_theorem.<host>.tsv, one row per N,
# and the coefficient vectors of h_N and u~ at the largest N to
# lanford_functions.<host>.tsv.

using DiffusionExperiments
const DE = DiffusionExperiments
using RigorousInvariantMeasures
using IntervalArithmetic
using IntervalArithmetic: mid, radius
using GenericFFT, GenericSchur, FFTW, Symbolics
using Printf

say(args...) = (println(args...); flush(stdout))
up(x) = BigFloat(sup(x))
# printed upper bounds: inflate by 1e-6 before rounding to 7 digits, so the text is >= the bound
fmt(x::Interval) = @sprintf("%.6e", BigFloat(sup(x)) * (1 + big"1e-6"))
fmt(x::BigFloat) = @sprintf("%.6e", x * (1 + big"1e-6"))
fmt(x) = string(x)

const PREC = parse(Int, get(ENV, "PREC", "512"))
setprecision(BigFloat, PREC)
const R0 = parse(Float64, get(ENV, "R0", "3.5"))
const RHO = parse(Float64, get(ENV, "RHO", "3.7"))
const KCERT = parse(Int, get(ENV, "KCERT", "64"))
const NLIST = parse.(Int, split(get(ENV, "NLIST", "16,32,64"), ","))
const ASM_EPS = BigFloat(2)^(-round(Int, 0.9PREC))
const HOST = gethostname()
const OUT = joinpath(homedir(), "ResearchData", "Diffusion_Data")

T = BigFloat
f = x -> 2 * x + 0.5 * x * (1 - x)
D64 = mod1_dynamic(f)
Dbig = mod1_dynamic(f; T = BigFloat)
ρ = interval(T, RHO)

G = DE.BernsteinGeometry(R0, D64; T = T)
say("host ", HOST, ", precision ", PREC, " bits, threads ", Threads.nthreads())
say("geometry: r = ", R0, ", R = ", up(G.R), ", W = ", up(G.W), "; rho = ", RHO,
    ", q = rho/R = ", up(ρ / G.R), ", C2 = ", up(DE.C2(G, ρ)))
inf(G.r) < RHO < sup(G.R) || error("need r < rho < R")

assemble_at(K) = RigorousInvariantMeasures.assemble(Chebyshev(K, Eρ(RHO); T = T), Dbig;
                                                    ϵ = ASM_EPS, max_iter = 400, T = T)

t = @elapsed QK = assemble_at(KCERT)
cert = DE.single_space_certificate(QK, G, ρ)
say(@sprintf("certificate at K = %d (%.1f s): R_K^U <= %.6g (Float64 SVD %.6g, Delta %.3g), eta_K = %.3g, R(1,L_K) <= %.6g, eps_K = %.3g, alpha = %.3g, R_s <= %.6g",
             KCERT, t, up(cert.RKU), cert.minv, up(cert.Δ), up(cert.η), up(cert.RLK), up(cert.ε),
             up(cert.α), up(cert.Rs)))
isfinite(up(cert.Rs)) || error("certificate failed")

# The observable. x^2 = 3/8 + T_1/2 + T_2/8 exactly. cos(2 pi x) = -cos(pi t)
# = -J_0(pi) - 2 sum_{m>=1} (-1)^m J_{2m}(pi) T_{2m}(t) (Jacobi-Anger), with
# |J_k(pi)| <= (pi/2)^k/k!, so sum_{k>N} |c_k| rho^k <= 2 a^(N+1)/(N+1)!/(1 - a/(N+2)),
# a = pi rho/2. The Bessel values are Arb enclosures.
const OBS = get(ENV, "OBS", "x2")
using ArbNumerics: ArbNumerics, ArbReal
function observable(N)
    OBS == "x2" && return [interval(T, 3) / 8, interval(T, 1) / 2, interval(T, 1) / 8], interval(T, 0)
    OBS == "cos" || error("OBS must be x2 or cos")
    ArbNumerics.setworkingprecision(ArbReal, bits = precision(BigFloat))
    c = [interval(T, 0) for _ = 0:N]
    for k = 0:2:N
        J = DE._arb_to_interval(ArbNumerics.besselj(ArbReal(k), ArbReal(π)), T)
        c[k+1] = k == 0 ? -J : -2 * (-1)^(k ÷ 2) * J
    end
    a = interval(T, π) * ρ / 2
    τ = 2 * a^(N + 1) / interval(T, factorial(big(N + 1))) / (1 - a / (N + 2))
    return c, τ
end

W = big"0.3601094861991606728988241868285767492416699977972288643589778658381744031036174779814027832110836467690394108480319999606647"   # Wormell 2019, Thm 2.5(b), +- 6e-124

mkpath(OUT)
tsv = joinpath(OUT, "lanford_theorem_$(OBS).$HOST.tsv")
cols = ["N", "prec", "r", "R", "W", "rho", "K", "R_s", "R_N", "Rbar", "delta_N", "eps_N", "d_N",
        "h_rho", "r_tilde", "E_P", "E_III", "E_2", "E_mu", "bound", "sigma2_mid", "sigma2_rad",
        "diff_Wormell", "t_assemble", "t_bound"]
open(tsv, "w") do io
    println(io, join(cols, '\t'))
end

local last
for N in NLIST
    ta = @elapsed QL = N == KCERT ? QK : assemble_at(N)
    φ, τφ = observable(N)
    tb = @elapsed r = DE.theorem_bound_chebyshev(QL, G, ρ, cert.Rs, φ; τφ = τφ, φinf = interval(T, 1))
    global last = r
    σm = mid(r.σ2)
    say(@sprintf("N = %4d: sigma^2 = %s", N, string(Float64(σm))))
    say(@sprintf("   bound %.4g = E_P %.3g + E_III %.3g + E_2 %.3g + E_mu %.3g", up(r.total), up(r.EP), up(r.EIII), up(r.E2), up(r.Eμ)))
    say(@sprintf("   R_N <= %.5g (SVD %.5g, Delta %.2g), Rbar %.5g, delta_N %.3g, eps_N %.3g, d_N %.3g, ||h||_rho <= %.5g, ||r~|| %.3g",
                 up(r.RN), r.RN_minv, up(r.RN_Δ), up(r.Rbar), up(r.δN), up(r.εN), up(r.dN), up(r.hρ), up(r.rnorm)))
    say(@sprintf("   E_III %.3g, k_N %.3g; |sigma^2 - Wormell (x^2)| = %.3g; assemble %.1f s, bound %.1f s",
                 up(r.EIII), up(r.kN), Float64(abs(σm - W)), ta, tb))
    row = Any[N, PREC, R0, up(G.R), up(G.W), RHO, KCERT, up(cert.Rs), up(r.RN), up(r.Rbar), up(r.δN),
              up(r.εN), up(r.dN), up(r.hρ), up(r.rnorm), up(r.EP), up(r.EIII), up(r.E2), up(r.Eμ), up(r.total),
              string(σm), up(radius(r.σ2)), Float64(abs(σm - W)), ta, tb]
    open(tsv, "a") do io
        println(io, join(fmt.(row), '\t'))
    end
end

fn = joinpath(OUT, "lanford_functions_$(OBS).$HOST.tsv")
open(fn, "w") do io
    println(io, "k\th_k\tu_k")
    for k = 1:length(last.hN)
        println(io, k - 1, '\t', Float64(mid(last.hN[k])), '\t', Float64(mid(last.ut[k])))
    end
end
say("wrote ", tsv, " and ", fn)
