# # Example 1, the geometry: a search over ``(r, \rho, R)``
#
# Lanford's map in the Legendre scheme, case (i) (src/LegendreCaseI.jl): a search over the
# free ellipse parameters ``(r, \rho, R)`` of `example1.jl` for the bound of thm:main at
# ``N = `` `NFIN`.
#
#     NREF=128 NFIN=512 julia --project=. -t 16 docs/literate/example1_scan.jl
#
# A SEARCH, not a certificate.  For each r it certifies the compatibility of the map with a
# provisional geometry to read R*(r), takes R = R*(r) - 1e-3, certifies (r, ρ, R) for ρ on a
# grid in (r, R), and evaluates legendre_case_i_constants at N = NFIN with R̄ certified at
# N = NREF (R̄ does not depend on r, ρ, R; at NFIN it is to be recomputed).  The thm:main
# total is then formed by _fourier_total from the discrete part at N = NREF with ε_N and
# ||r̃|| set to zero: a proxy, which ranks the choices and certifies nothing.
#
# Writes ~/ResearchData/Diffusion_Data/example1_scan.lanford.<commit>.<host>.tsv, a record of
# CertifiedRecords, and its log example1_scan.<commit>.<host>.log.

using DiffusionExperiments
using CertifiedRecords: open_record, run_header
const DE = DiffusionExperiments
using RigorousInvariantMeasures
using IntervalArithmetic
using IntervalArithmetic: sup, inf
using BallArithmetic: BallMatrix
using LinearAlgebra
using FFTW
using Printf

const SCRIPT = splitext(basename(@__FILE__))[1]
const HOST = gethostname()
const OUT = joinpath(homedir(), "ResearchData", "Diffusion_Data")
const NREF = parse(Int, get(ENV, "NREF", "128"))
const NFIN = parse(Int, get(ENV, "NFIN", "512"))
setprecision(BigFloat, 256)
const T = BigFloat

pkgdir_ = pkgdir(DiffusionExperiments)
isempty(strip(read(`git -C $pkgdir_ status --porcelain -- docs/literate/$SCRIPT.jl src`, String))) ||
    error("docs/literate/$SCRIPT.jl or src/ is not committed as it stands; commit before running")
de_commit = strip(read(`git -C $pkgdir_ rev-parse HEAD`, String))
rim_commit = let m = read(joinpath(pkgdir_, "Manifest.toml"), String)
    match(r"repo-rev = \"([0-9a-f]+)\"", split(m, "[[deps.RigorousInvariantMeasures]]")[2]).captures[1]
end
mkpath(OUT)
logf = joinpath(OUT, "$SCRIPT.$(de_commit[1:7]).$HOST.log")
tsv = joinpath(OUT, "$SCRIPT.lanford.$(de_commit[1:7]).$HOST.tsv")
isfile(tsv) && error("$tsv exists: a record is not overwritten")
log = open(logf, "w")
say(args...) = (println(args...); println(log, args...); flush(stdout); flush(log))
t_start = time()
say("docs/literate/$SCRIPT.jl, DiffusionExperiments ", de_commit)
say("RigorousInvariantMeasures ", rim_commit)
say("host ", HOST, ", Julia threads ", Threads.nthreads(), ", BLAS threads ", BLAS.get_num_threads())
say("NREF = $NREF, NFIN = $NFIN")

f = x -> 2x + x * (1 - x) / 2
D = mod1_dynamic(f; full_branch = true)

# the discrete part at NREF, on a reference geometry (it does not depend on the geometry)
G0 = EllipseGeometry(3.5, 3.75, 4.0)
C0 = certify_compatibility(G0, D)
A0 = galerkin_matrix_from_chebyshev(Legendre(NREF, G0), D, C0; Nprime = 2NREF)
d0 = legendre_discrete(A0)
big_iv(x) = interval(T, inf(x), sup(x))
dproxy = (Rbar = big_iv(d0.Rbar), εN = interval(T, 0), rnorm = interval(T, 0),
          hNw = big_iv(d0.hNw), μabs = big_iv(d0.μabs))
say("R̄ at N = $NREF: ", sup(d0.Rbar), "; ||h_N|| = ", sup(d0.hNw), ", |μ_N| = ", sup(d0.μabs))

cols = ["r", "Rstar", "R", "rho", "W", "M", "A", "B", "deltaN", "DN", "R_s", "h_s", "total_proxy"]
open_record(tsv, run_header(DiffusionExperiments, SCRIPT; NREF = NREF, NFIN = NFIN,
                             Rbar_ref = sup(d0.Rbar)) *
                  "# a SEARCH, not a certificate: total_proxy ranks the geometries\n", cols)
say(join(cols, '\t'))
for r in 1.5:0.25:5.75
    Rstar = try
        certify_compatibility(EllipseGeometry(r, r + 1e-3, r + 2e-3), D).R_image
    catch e
        say("r = $r: ", sprint(showerror, e)); continue
    end
    R = Rstar - 1e-3
    R > r + 2e-3 || continue
    for ρ in range(r, R; length = 12)[2:end-1]
        G = EllipseGeometry(r, ρ, R)
        C = certify_compatibility(G, D)
        B = Legendre(NFIN, G)
        k = try
            legendre_case_i_constants(B, C, NFIN, dproxy.Rbar; T)
        catch
            continue
        end
        tot = k.Rs === nothing ? nothing :
            DE._fourier_total(dproxy, T, k.KN, k.δN, k.Rs, k.hs, k.Mφs;
                              φw = 1 / sqrt(interval(T, 5)), φinf = interval(T, 1)).total
        fmt(x) = x === nothing ? "NaN" : @sprintf("%.4e", BigFloat(sup(x)))
        line = join([string(r), @sprintf("%.6f", Rstar), @sprintf("%.6f", R), @sprintf("%.5f", ρ),
                     @sprintf("%.6f", C.W), string(k.M), fmt(k.A), fmt(k.B), fmt(k.δN),
                     @sprintf("%.4e", BigFloat(inf(k.DN))), fmt(k.Rs), fmt(k.hs), fmt(tot)], '\t')
        open(io -> println(io, line), tsv, "a")   # the fields of `line`, already formatted
        say(line)
    end
end
say(@sprintf("wall time %.1f s", time() - t_start))
close(log)
