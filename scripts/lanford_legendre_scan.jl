# Lanford's map in the Legendre scheme: a scan of the free ellipse parameters (r, ρ, R)
# for the constants of the single-space bridge (prop:bridge-single, cor:legendre-LY).
#
#   NREF=128 julia --project=. -t 16 scripts/lanford_legendre_scan.jl
#
# This is a SEARCH, not a certificate: it picks (r, ρ, R), which are free choices, and the
# chosen point is then certified by the run that uses it.  For each r it certifies the
# compatibility of the map with a provisional geometry to read the image parameter R*(r)
# and W(r), takes R = R*(r) - 1e-3, and for ρ on a grid in (r, R) evaluates, in interval
# arithmetic from RigorousInvariantMeasures' formulas, the smallest M with A_M < 1, A_M,
# B_M and
#     R_s = (1 + B R̄ E_{s→w}) / (1 - A)        (prop:bridge-single with δ_N = 0),
# E_{s→w} = (1 - ρ^{-2})^{-1/2}, R̄ the certified resolvent bound read at N = NREF (it does
# not depend on r, ρ, R).  It also evaluates a proxy of the leading E_P term of thm:main at
# N = 512, φ = x²:
#     EP_proxy = 2 R̄ δ_512 R_s (1 + R_s τ_512 C₂) (‖M_φ‖_ρ + 1),
# which is that term with ‖h‖_ρ replaced by its Legendre lem:h-single bound at
# ‖h_N‖_ρ = 1 and a zero residual; δ_512 is the bound of the note after
# prop:bridge-single.  It is a proxy, used only to rank the choices.
#
# Writes ~/ResearchData/Diffusion_Data/lanford_legendre_scan.<commit>.<host>.tsv and .log.

using RigorousInvariantMeasures
const RIM = RigorousInvariantMeasures
using IntervalArithmetic
using LinearAlgebra
using FFTW
using Printf

const SCRIPT = splitext(basename(@__FILE__))[1]
const HOST = gethostname()
const OUT = joinpath(homedir(), "ResearchData", "Diffusion_Data")
const NREF = parse(Int, get(ENV, "NREF", "128"))
const NFIN = 512
setprecision(BigFloat, 256)

pkgdir_ = dirname(@__DIR__)
# the provenance below names a commit, so the script itself must be in it, unmodified
isempty(strip(read(`git -C $pkgdir_ status --porcelain -- scripts/$SCRIPT.jl`, String))) ||
    error("scripts/$SCRIPT.jl is not committed as it stands; commit it before running")
de_commit = strip(read(`git -C $pkgdir_ rev-parse HEAD`, String))
de_dirty = !isempty(strip(read(`git -C $pkgdir_ status --porcelain --untracked-files=no`, String)))
rim_commit = let m = read(joinpath(pkgdir_, "Manifest.toml"), String)
    match(r"repo-rev = \"([0-9a-f]+)\"", split(m, "[[deps.RigorousInvariantMeasures]]")[2]).captures[1]
end
mkpath(OUT)
logf = joinpath(OUT, "$SCRIPT.$(de_commit[1:7]).$HOST.log")
tsv = joinpath(OUT, "$SCRIPT.$(de_commit[1:7]).$HOST.tsv")
log = open(logf, "w")
say(args...) = (println(args...); println(log, args...); flush(stdout); flush(log))
t_start = time()
say("scripts/$SCRIPT.jl, DiffusionExperiments ", de_commit, de_dirty ? " (tracked files modified)" : "")
say("RigorousInvariantMeasures ", rim_commit)
say("host ", HOST, ", Julia threads ", Threads.nthreads(), ", BLAS threads ", BLAS.get_num_threads())

f = x -> 2x + x * (1 - x) / 2
D = mod1_dynamic(f; full_branch = true)

# R̄ and a Float64 fixed point at N = NREF, on a reference geometry (neither depends on it)
G0 = EllipseGeometry(3.5, 3.75, 4.0)
C0 = certify_compatibility(G0, D)
B0 = Legendre(NREF, G0)
A = galerkin_matrix_from_chebyshev(B0, D, C0; Nprime = nextpow(2, 2NREF))
Rbar = l2_resolvent_bound_average_zero(A).Rbar
say("R̄ at N = $NREF: ", repr(Rbar), " (certified upper bound)")
Mphi(ρ) = 3 / big(8) + (ρ + 1 / (2big(ρ))) / 2 + (big(ρ)^2 + 1 / (2big(ρ)^2)) / 8

cols = ["r", "Rstar", "R", "W", "rho", "M", "A_M", "B_M", "R_s", "delta_512", "tau_512", "EP_proxy"]
open(io -> println(io, join(cols, '\t')), tsv, "w")
say(join(cols, '\t'))
for r in 1.5:0.25:7.5
    Rstar, W = try
        Cp = certify_compatibility(EllipseGeometry(r, r + 1e-3, r + 2e-3), D)
        Cp.R_image, Cp.W
    catch e
        say("r = $r: ", sprint(showerror, e)); continue
    end
    R = Rstar - 1e-3
    R > r + 2e-3 || continue
    for ρ in range(r, R; length = 12)[2:end-1]
        M, c = try
            RIM._legendre_dfly_smallest_M(ρ, R, r, W; Mmax = 3000)
        catch
            continue
        end
        A_, B_ = interval(sup(c.A_M)), interval(sup(c.B_M))
        E = 1 / sqrt(1 - interval(ρ)^-2)
        Rs = sup((1 + B_ * interval(Rbar) * E) / (1 - A_))
        δ = 2W / sqrt(1 - (big(r) / ρ)^2) * big(R)^-(NFIN + 1) / sqrt(1 - big(R)^-2) +
            sqrt(big(W)) * big(ρ)^-(NFIN + 1) / sqrt(1 - big(ρ)^-2)          # estimate (BigFloat)
        τ = BigFloat(sup(legendre_tau_M(big(ρ), big(R), NFIN; T = BigFloat)))
        C₂ = 2W / sqrt(1 - (big(r) / ρ)^2)
        EP = 2 * Rbar * δ * Rs * (1 + Rs * τ * C₂) * (Mphi(ρ) + 1)
        row = (r, Rstar, R, W, round(ρ, digits = 5), M, sup(c.A_M), sup(c.B_M), Rs,
               δ, τ, EP)
        line = join([@sprintf("%.6g", x) for x in row], '\t')
        open(io -> println(io, line), tsv, "a")
        say(line)
    end
end
say(@sprintf("wall time %.1f s", time() - t_start))
close(log)
