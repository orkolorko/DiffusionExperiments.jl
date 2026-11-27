# Lanford's map T(x) = 2x + x(1-x)/2 mod 1 in the Legendre basis of L^2(dx): the certified
# Galerkin matrix A[j,k] = <L e_k, e_j> by both routes of RigorousInvariantMeasures
# (direct integration, `galerkin_matrix`; Chebyshev interpolation with aliasing and tail,
# `galerkin_matrix_from_chebyshev`), the L^2 resolvent bound at z = 1 on the mean-zero
# subspace, ||A||_2, the ellipse data (R, W) and the constants of the Legendre appendix.
#
#   R0=3.5 RHO=3.75 NLIST=16,32,64,128 julia --project=. -t 48 scripts/lanford_legendre.jl
#
# Writes ~/ResearchData/Diffusion_Data/lanford_legendre.<host>.tsv, one row per N, and
# lanford_legendre.<host>.log, whose first lines record the script, the commits of this
# package and of RigorousInvariantMeasures, the machine, the thread counts and the timings.
# Every number written is an upper bound (or, for sigma_min, a lower bound) from interval
# or ball arithmetic, printed with all the digits of the Float64 that holds it.
#
# checked: sigma_min -- read off RigorousInvariantMeasures.l2_resolvent_bound_average_zero,
# which calls BallArithmetic.svd_bound_L2_opnorm_inverse (svdbox); no SVD is computed here.

using RigorousInvariantMeasures
using IntervalArithmetic
using BallArithmetic: BallArithmetic, upper_bound_L2_opnorm
using LinearAlgebra
using FFTW          # loads RigorousInvariantMeasures' Chebyshev assemble, used by route 2
using Printf

const SCRIPT = splitext(basename(@__FILE__))[1]
const HOST = gethostname()
const OUT = joinpath(homedir(), "ResearchData", "Diffusion_Data")
const R0 = parse(Float64, get(ENV, "R0", "3.5"))
const RHO = parse(Float64, get(ENV, "RHO", "3.75"))
const NLIST = parse.(Int, split(get(ENV, "NLIST", "16,32,64,128"), ","))

pkgdir_ = dirname(@__DIR__)
de_commit = strip(read(`git -C $pkgdir_ rev-parse HEAD`, String))
de_dirty = !isempty(strip(read(`git -C $pkgdir_ status --porcelain --untracked-files=no`, String)))
# the RigorousInvariantMeasures revision actually resolved: `repo-rev` of its Manifest entry
rim_commit = let m = read(joinpath(pkgdir_, "Manifest.toml"), String)
    blk = split(m, "[[deps.RigorousInvariantMeasures]]")[2]
    match(r"repo-rev = \"([0-9a-f]+)\"", blk).captures[1]
end

mkpath(OUT)
logf = joinpath(OUT, "$SCRIPT.$HOST.log")
tsv = joinpath(OUT, "$SCRIPT.$HOST.tsv")
log = open(logf, "w")
say(args...) = (println(args...); println(log, args...); flush(stdout); flush(log))

t_start = time()
say("scripts/$SCRIPT.jl, DiffusionExperiments ", de_commit, de_dirty ? " (tracked files modified)" : "")
say("RigorousInvariantMeasures ", rim_commit)
say("host ", HOST, ", Julia threads ", Threads.nthreads(), ", BLAS threads ", BLAS.get_num_threads())
say("r = ", R0, ", rho = ", RHO, ", N = ", NLIST)

f = x -> 2x + x * (1 - x) / 2
D = mod1_dynamic(f; full_branch = true)

t = @elapsed E = bernstein_ellipse_data(D; r = R0, ρ = RHO)
say(@sprintf("ellipse data (%.2f s): R >= %s, W <= %s", t, repr(E.R), repr(E.W)))
Mw = l2_transfer_norm_bound(D)
say("M_w = ||L||_{L^2(dx)} <= ", repr(Mw), " (real line); W^{1/2} <= ",
    repr(sup(sqrt(interval(E.W)))))
M, c = legendre_dfly_smallest_M(E)
say("smallest M with A_M < 1: M = ", M, ", A_M <= ", repr(sup(c.A_M)), ", tau_M <= ",
    repr(sup(c.τ_M)), ", C_2 <= ", repr(sup(c.C₂)), ", C_M <= ", repr(sup(c.C_M)),
    ", B_M <= ", repr(sup(c.B_M)))

cols = ["N", "route1_maxrad", "route1_s", "Nprime", "route2_maxrad", "route2_s",
        "intersect", "sigma_min_lower", "resolvent_upper", "Rbar", "normA_upper"]
open(io -> println(io, join(cols, '\t')), tsv, "w")

# compile both routes once, on a small case, so the timings below are of the runs
let B = Legendre(4, D; r = R0, ρ = RHO)
    galerkin_matrix(B, D); galerkin_matrix_from_chebyshev(B, D; Nprime = 64)
end

for N in NLIST
    B = Legendre(N, D; r = R0, ρ = RHO)
    t1 = @elapsed A1 = galerkin_matrix(B, D)
    Np = max(64, nextpow(2, 2N))
    t2 = @elapsed A2 = galerkin_matrix_from_chebyshev(B, D; Nprime = Np)
    inter = all(abs.(A1.c - A2.c) .<= A1.r + A2.r)
    res = l2_resolvent_bound_average_zero(A1)
    σlo = inf(1 / interval(res.bound))
    nA = upper_bound_L2_opnorm(A1)   # BallArithmetic 0.3.0, as pinned here: no `svd` keyword
    row = (N, maximum(A1.r), round(t1, digits = 2), Np, maximum(A2.r), round(t2, digits = 2),
           inter, σlo, res.bound, res.Rbar, nA)
    open(io -> println(io, join(string.(row), '\t')), tsv, "a")
    say(@sprintf("N = %d: route 1 %.2f s, max radius %.3e; route 2 (N' = %d) %.2f s, max radius %.3e; intersect %s; sigma_min >= %s, R <= %s, ||A||_2 <= %s",
                 N, t1, maximum(A1.r), Np, t2, maximum(A2.r), inter, repr(σlo), repr(res.bound), repr(nA)))
end
say(@sprintf("wall time %.1f s", time() - t_start))
close(log)
