# The bias of the batch means estimator predicted from the correlations, against the
# measured estimates of scripts/batch_means.jl.
#
#   SYSTEM=lanford_x2 N=64 PREC=256 julia --project=. scripts/correlation_bias.jl
#
# SYSTEM as in batch_means.jl (scripts/common.jl). The correlations C(k) = int phi (phi o T^k) h - mu^2 are computed
# as C(k) = ell(phi Q^k((phi - mu) h)), with Q the midpoint of the discretised operator at
# degree N and h its fixed point: the Chebyshev interpolation matrix of RigorousInvariantMeasures
# for Lanford's map, the Fresnel matrix of src/FourierNoise.jl for the noisy map. These are
# floating-point values, not enclosures. With C(-k) = C(k), the expected value of the estimator
# centred at mu, started from the invariant density, is
#
#   E_M = sigma^2 - 2 sum_{k>=M} C(k) - (2/M) sum_{k=1}^{M-1} k C(k).
#
# The script prints sigma^2 recomputed as C(0) + 2 sum_{k>=1} C(k) beside the certified value,
# as a check of the C(k), and, for every batch_means_<SYSTEM>_*.<host>.tsv it finds, the
# measured estimate against E_M in units of the predicted standard deviation.
# Writes correlation_bias_<SYSTEM>.<host>.tsv.

using DiffusionExperiments
const DE = DiffusionExperiments
using RigorousInvariantMeasures
using IntervalArithmetic: mid, interval
using LinearAlgebra, Printf
include(joinpath(@__DIR__, "common.jl"))
using GenericFFT, GenericSchur, FFTW, Symbolics   # as in lanford_theorem.jl; assemble needs them for Chebyshev

say(args...) = (println(args...); flush(stdout))

const SYSTEM = get(ENV, "SYSTEM", "lanford_x2")
const N = parse(Int, get(ENV, "N", "64"))
const PREC = parse(Int, get(ENV, "PREC", "256"))
const KMAX = parse(Int, get(ENV, "KMAX", "100000"))
const MLIST = parse.(Int, split(get(ENV, "MLIST", "100,1000,10000,100000,1000000"), ","))
const HOST = gethostname()
const DATA = get(ENV, "DATADIR", joinpath(homedir(), "ResearchData", "Diffusion_Data"))
setprecision(BigFloat, PREC)
const T = BigFloat
const FOURIER = startswith(SYSTEM, "noise") || SYSTEM in ("doubling", "unimodal_xi0.1")
using PlateauExperiment


# --- the operator, its fixed point, phi, and the functional ell(phi .) ----------------------

if FOURIER
    # the midpoint of the matrix of the theorem script, index j + N + 1; phi = +-cos 2 pi y, and C(k)
    # is quadratic in phi, so the sign does not matter
    if startswith(SYSTEM, "noise")
        XI = parse(Float64, SYSTEM[9:end])
        t = @elapsed QI = DE.lanford_noise_matrix(N, XI; T = T)
        theorem_tsv = "noise_theorem_xi$(XI).$HOST.tsv"
    elseif SYSTEM == "doubling"
        t = @elapsed QI = DE.circle_map_matrix(y -> 2 * y + interval(1) / 10 * Base.sinpi(2 * y),
                                               s -> 2 * s + sinh(2 * interval(T, π) * s) / 10, N; T = T)
        theorem_tsv = "doubling_theorem_m7_os8.$HOST.tsv"
    else                                   # T_{3.5,1} with xi = 1/10 on [-1,1], i.e. 1/20 on the circle
        t = @elapsed QI = DE.galerkin_noise_matrix(
            PlateauExperiment.deterministic_discretized(interval(7 // 2), interval(1), N; N = 1024N),
            0.05, N; T = T)
        theorem_tsv = "unimodal_noise_theorem_a3.5_b1.0_xi0.1_os8192.$HOST.tsv"
    end
    Q = map(z -> complex(mid(real(z)), mid(imag(z))), QI)          # index j + N + 1
    idx(j) = j + N + 1
    n = 2N + 1
    nz = [i for i = 1:n if i != idx(0)]
    w = (I - Q[nz, nz]) \ Q[nz, idx(0)]
    h = zeros(Complex{T}, n)
    h[idx(0)] = 1
    h[nz] = w
    # phi = cos 2 pi x: (phi v)_j = (v_{j-1} + v_{j+1})/2, ell(phi v) = (v_{-1} + v_1)/2
    vget(v, j) = abs(j) <= N ? v[idx(j)] : zero(eltype(v))
    mulφ(v) = [(vget(v, j - 1) + vget(v, j + 1)) / 2 for j = -N:N]
    ellφ(v) = real(vget(v, -1) + vget(v, 1)) / 2
else
    obs = SYSTEM == "lanford_x2" ? :x2 : :cos
    f = x -> 2 * x + 0.5 * x * (1 - x)
    Dbig = mod1_dynamic(f; T = T)
    t = @elapsed QL = RigorousInvariantMeasures.assemble(Chebyshev(N, Eρ(3.75); T = T), Dbig;
                                                         ϵ = T(2)^(-round(Int, 0.9PREC)),
                                                         max_iter = 400, T = T)
    Q = mid.(QL)
    solve, ellv = DE._meanzero_solver(Q)
    h = solve(Q[2:end, 1])
    h[1] = one(T) - sum(ellv[2:end] .* h[2:end])
    # phi in t = 2x - 1: x^2 = 3/8 + T_1/2 + T_2/8; cos 2 pi x = -cos pi t by its Chebyshev
    # interpolant at degree N (direct DCT-I)
    function chebcoeffs_big(g, m)
        v = [g(Base.cospi(T(j) / m)) for j = 0:m]
        wt(j) = j == 0 || j == m ? T(1) / 2 : T(1)
        c = [2 / T(m) * sum(wt(j) * v[j+1] * Base.cospi(T(j * k) / m) for j = 0:m) for k = 0:m]
        c[1] /= 2
        c[end] /= 2
        return c
    end
    φc = obs == :x2 ? T[3 // 8, 1 // 2, 1 // 8] : chebcoeffs_big(x -> -Base.cospi(x), N)
    mulφ(v) = DE.cheb_product(φc, v)[1:N+1]
    ellφ(v) = sum(ellv[k] * v[k] for k = 1:N+1)       # applied to phi v, already multiplied
    theorem_tsv = "lanford_theorem_$(obs).$HOST.tsv"
end
ellphi(v) = FOURIER ? ellφ(v) : ellφ(mulφ(v))
say(@sprintf("%s: N = %d, %d bits, operator in %.1f s", SYSTEM, N, PREC, t))

h_, r_ = readtsv(joinpath(DATA, theorem_tsv))
Ns = parse.(Int, column(h_, r_, "N"))
σ2cert = parse(BigFloat, column(h_, r_, "sigma2_mid")[argmax(Ns)])

# --- the correlations ---------------------------------------------------------------------

μ = ellphi(h)
v = mulφ(h) .- μ .* h                     # (phi - mu) h
C = T[]
small = 0
for k = 0:KMAX
    c = ellphi(v)
    push!(C, real(c))
    global small = abs(c) < T(10)^(-30) * abs(C[1]) ? small + 1 : 0
    small >= 20 && break
    global v = Q * v
end
K = length(C) - 1
σ2rec = C[1] + 2 * sum(C[2:end])
say(@sprintf("mu = %.17g; C(0) = %.10g, C(1) = %.4g, C(10) = %.4g; %d terms", Float64(μ),
             Float64(C[1]), Float64(C[2]), Float64(get(C, 11, T(0))), K + 1))
say(@sprintf("sigma^2 from the C(k) = %.17g, certified %.17g, difference %.2e",
             Float64(σ2rec), Float64(σ2cert), Float64(σ2rec - σ2cert)))

Cat(k) = k <= K ? C[k+1] : zero(T)
function expected(M)
    tail = 2 * sum(Cat(k) for k = M:K; init = zero(T))
    lin = 2 * sum(k * Cat(k) for k = 1:min(M - 1, K); init = zero(T)) / M
    return σ2cert - tail - lin
end

# --- against the measured estimates --------------------------------------------------------

out = joinpath(DATA, "correlation_bias_$(SYSTEM).$HOST.tsv")
files = filter(f -> startswith(f, "batch_means_$(SYSTEM)_") && endswith(f, ".$HOST.tsv"),
               readdir(DATA))
open(out, "w") do io
    println(io, join(["file", "M", "S", "expected", "bias", "est_muN", "sd_pred", "Z_vs_cert",
                      "Z_vs_expected"], '\t'))
    for M in MLIST
        E = expected(M)
        say(@sprintf("M = %7d: expected estimator %.8f, bias %+.3e", M, Float64(E),
                     Float64(E - σ2cert)))
        println(io, join(Any["(prediction)", M, "", Float64(E), Float64(E - σ2cert), "", "", "", ""], '\t'))
        for fname in sort(files)
            hh, rr = readtsv(joinpath(DATA, fname))
            for row in rr
                parse(Int, row[findfirst(==("M"), hh)]) == M || continue
                S = parse(Int, row[findfirst(==("S"), hh)])
                est = parse(Float64, row[findfirst(==("est_muN"), hh)])
                sd = Float64(σ2cert) * sqrt(2 / S)
                Zc = (est - Float64(σ2cert)) / sd
                Ze = (est - Float64(E)) / sd
                say(@sprintf("    %-58s S = %10d  est %.6f  Z vs cert %+8.2f  Z vs expected %+8.2f",
                             fname, S, est, Zc, Ze))
                println(io, join(Any[fname, M, S, Float64(E), Float64(E - σ2cert), est, sd, Zc, Ze], '\t'))
            end
        end
    end
end
say("wrote ", out)
