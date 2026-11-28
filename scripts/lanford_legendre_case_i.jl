# Lanford's map T(x) = 2x + x(1-x)/2 mod 1, φ = x² (OBS=x2) or cos 2πx (OBS=cos): the bound of thm:main in the Legendre
# scheme, case (i) of (H1) with the L¹ norm as auxiliary norm (src/LegendreCaseI.jl, whose
# header lists the three inputs that rest on statements not yet in the draft).
#
#   R0=4.25 RHO=4.295 R1=4.743 N=512 NPRIME=1024 PREC=1280 \
#       julia --project=. -t 48 scripts/lanford_legendre_case_i.jl
#
# The Galerkin matrix is RigorousInvariantMeasures' galerkin_matrix_from_chebyshev in BigFloat
# at PREC bits, on the map built at that precision; the geometry (R0, RHO, R1) is a free choice,
# certified here by certify_compatibility.  Writes
# ~/ResearchData/Diffusion_Data/lanford_legendre_case_i.<commit>.<host>.{tsv,log}; the log
# records the script, both commits, the machine, the thread counts and the timings.

using DiffusionExperiments
using RigorousInvariantMeasures
using IntervalArithmetic
using IntervalArithmetic: sup, inf, mid
using BallArithmetic: BallMatrix
using LinearAlgebra
using FFTW, GenericFFT
using Printf
using CertifiedRecords: fmt_upper, Upper

const SCRIPT = splitext(basename(@__FILE__))[1]
const HOST = gethostname()
const OUT = joinpath(homedir(), "ResearchData", "Diffusion_Data")
const R0 = parse(Float64, get(ENV, "R0", "4.25"))
const RHO = parse(Float64, get(ENV, "RHO", "4.295"))
const R1 = parse(Float64, get(ENV, "R1", "4.743"))
const N = parse(Int, get(ENV, "N", "512"))
const NPRIME = parse(Int, get(ENV, "NPRIME", string(2N)))
const PREC = parse(Int, get(ENV, "PREC", "1280"))
const OBS = Symbol(get(ENV, "OBS", "x2"))     # :x2 for φ = x², :cos for φ = cos 2πx
OBS in (:x2, :cos) || error("OBS must be x2 or cos")
setprecision(BigFloat, PREC)

pkgdir_ = dirname(@__DIR__)
isempty(strip(read(`git -C $pkgdir_ status --porcelain -- scripts/$SCRIPT.jl src`, String))) ||
    error("scripts/$SCRIPT.jl or src/ is not committed as it stands; commit before running")
de_commit = strip(read(`git -C $pkgdir_ rev-parse HEAD`, String))
rim_commit = let m = read(joinpath(pkgdir_, "Manifest.toml"), String)
    match(r"repo-rev = \"([0-9a-f]+)\"", split(m, "[[deps.RigorousInvariantMeasures]]")[2]).captures[1]
end
mkpath(OUT)
logf = joinpath(OUT, "$SCRIPT.$(OBS === :x2 ? "" : "cos.")N$N.$(de_commit[1:7]).$HOST.log")     # N in the name: one record per N
tsv = joinpath(OUT, "$SCRIPT.$(OBS === :x2 ? "" : "cos.")N$N.$(de_commit[1:7]).$HOST.tsv")
isfile(logf) && error("$logf exists: a record is not overwritten; delete it or change the parameters")
log = open(logf, "w")
say(args...) = (println(args...); println(log, args...); flush(stdout); flush(log))
# bounds are written rounded outward: fmt_upper for upper bounds, Float64 rounded down for lower ones
up(x) = fmt_upper(x)
lo(x) = string(Float64(BigFloat(inf(x)), RoundDown))

t_start = time()
say("scripts/$SCRIPT.jl, DiffusionExperiments ", de_commit)
say("RigorousInvariantMeasures ", rim_commit)
say("host ", HOST, ", Julia threads ", Threads.nthreads(), ", BLAS threads ", BLAS.get_num_threads())
say("r = $R0, ρ = $RHO, R = $R1 (free choices), N = $N, N' = $NPRIME, $PREC bits, φ = $(OBS === :x2 ? "x²" : "cos 2πx")")
say("statements: cor:legendre-LY-L1, lem:legendre-two-norms, lem:legendre-multiplication, lem:legendre-deltaN, prop:bridge (app:legendre and app:bridge of the paper)")

f = x -> 2x + x * (1 - x) / 2
ϵ = BigFloat(2)^(-round(Int, 0.9PREC))
D = mod1_dynamic(f; full_branch = true, T = BigFloat, ϵ = ϵ, max_iter = 400)
G = EllipseGeometry(R0, RHO, R1)
t = @elapsed C = certify_compatibility(G, D)
say(@sprintf("compatibility (%.1f s): images of ∂E_r outside E_%s, W ≤ %s", t, repr(C.R_image), repr(C.W)))

B = Legendre(N, G; T = BigFloat)
t = @elapsed A = galerkin_matrix_from_chebyshev(B, D, C; Nprime = NPRIME)
say(@sprintf("Galerkin matrix (%.1f s): max entry radius %s", t, up(maximum(A.r))))

t = @elapsed res = theorem_bound_legendre_case_i(A, B, C; observable = OBS)
say(@sprintf("thm:main (%.1f s)", t))
for (name, v) in (("M", res.M), ("A_M", res.A), ("B'_M", res.Bp), ("B", res.B), ("K_N", res.KN),
                  ("M_w", res.Mw), ("||L||_s", res.Ls), ("δ_N (lem:legendre-deltaN)", res.δN),
                  ("δ_N (lem:deltaN, not used)", res.δN_deltaN),
                  ("R_N", res.RN), ("R̄", res.Rbar), ("D_N (lower)", res.DN), ("R_s", res.Rs),
                  ("||h||_s", res.hs), ("||M_φ||_ρ", res.Mφρ), ("||M_φ||_s", res.Mφs),
                  ("ε_N", res.εN), ("||r̃||", res.rnorm), ("d_N", res.dN), ("E_P", res.EP),
                  ("E_2", res.E2), ("E_μ", res.Eμ), ("total", res.total))
    say(rpad(name, 48), v isa Integer ? string(v) : name == "D_N (lower)" ? lo(v) : up(v))
end
OBS === :cos && (say(rpad("k_N", 48), up(res.kN)); say(rpad("||h_N||_∞", 48), up(res.hNinf)))
say("σ̂²_N = ", res.σ2)
σmid = mid(res.σ2)
rad = sup(res.total + (res.σ2 - σmid))   # outward: total + half-width of the enclosure of σ̂²
say(OBS === :x2 ? "σ²(x²) ∈ " : "σ²(cos 2πx) ∈ ", string(σmid), " ± ", fmt_upper(Upper(rad)))
open(tsv, "w") do io
    println(io, "N\tNprime\tprec\tr\trho\tR\tM\tRbar\tdeltaN\tDN\tR_s\th_s\teps_N\tr_norm\td_N\ttotal\tsigma2_mid\tradius")
    println(io, join((N, NPRIME, PREC, R0, RHO, R1, res.M, up(res.Rbar), up(res.δN), lo(res.DN), up(res.Rs),
                      up(res.hs), up(res.εN), up(res.rnorm), up(res.dN), up(res.total),
                      string(σmid), fmt_upper(Upper(rad))), '\t'))
end
# the coefficients of h_N and ũ on the orthonormal Legendre basis e_k = (2k+1)^{1/2}P_k(2x - 1),
# midpoints only, for the figure
open(joinpath(OUT, "$SCRIPT.$(OBS === :x2 ? "" : "cos.")functions.N$N.$(de_commit[1:7]).$HOST.tsv"), "w") do io
    println(io, "k\th_k\tu_k")
    for k = 0:N
        println(io, k, "\t", Float64(mid(res.hN[k+1])), "\t", Float64(mid(res.ut[k+1])))
    end
end
say(@sprintf("wall time %.1f s", time() - t_start))
close(log)
