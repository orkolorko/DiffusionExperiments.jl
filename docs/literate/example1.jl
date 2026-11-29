# # Example 1: Lanford's map
#
# subsec:lanford of the paper: the map ``T(x) = 2x + \tfrac12x(1-x) \bmod 1`` with the
# observables ``x^2`` and ``\cos 2\pi x``, read on ``[-1,1]`` by ``t = 2x - 1``, in the
# Legendre scheme of Appendix `app:legendre`, case (i) of (H1): strong space ``E_{\rho,2}``
# with ``\|f\|_s = \|f\|_{L^1} + \|f - \ell(f)\|_\rho``, weak space ``L^2``, resolvent from
# Proposition `prop:bridge`.
#
#     julia --project=. -t 48 docs/literate/example1.jl
#
# The driver is the experiment read from above; the work is in functions of
# RigorousInvariantMeasures and of the package, each documented where it lives:
#
# - `certify_compatibility(EllipseGeometry(r, ρ, R), D)`: Assumption `ass:analytic` for the
#   geometry ``(r, \rho, R)``, a free choice (`example1_scan.jl` searches for it), and ``W``;
# - `galerkin_matrix_from_chebyshev`: the Legendre Galerkin matrix at ``N`` from the Chebyshev
#   interpolation at ``N' = 2N`` points, with its aliasing, in interval arithmetic;
# - `theorem_bound_legendre_case_i`: every input of thm:main at one ``N`` for one
#   observable (`legendre_case_i_constants`, `legendre_discrete`, `lanford_cos_observable`).
#
# Three modes, chosen by what is on disk:
#
# - **from scratch**: no record of this commit and machine, every ``N`` is run;
# - **continue**: the record exists, and only the ``(\varphi, N)`` it lacks are run;
# - **re-certify**: `VERIFY=1 RECORD=<file>` evaluates every row of a record again at its
#   own parameters and checks that the recorded enclosure contains the recomputed one.

using DiffusionExperiments
using CertifiedRecords
using RigorousInvariantMeasures
using IntervalArithmetic: interval, inf, sup, mid
using LinearAlgebra: BLAS
using FFTW   # the Chebyshev assembly of the Galerkin matrix (FFTWExt of RigorousInvariantMeasures)
using Printf

const SCRIPT = splitext(basename(@__FILE__))[1]
const HOST = gethostname()
const COMMIT = try readchomp(`git -C $(pkgdir(DiffusionExperiments)) rev-parse --short HEAD`) catch; "unknown" end
const OUT = get(ENV, "OUT", joinpath(homedir(), "ResearchData", "Diffusion_Data"))

# ## Parameters
#
# The values of subsec:lanford: ``(r, \rho, R) = (4.25, 4.295, 4.743)``, the point of the scan
# with the smallest bound at ``N = 512``; ``N`` from 64 to 512; ``N' = 2N``; 1280 bits.

const VERIFY = get(ENV, "VERIFY", "0") == "1"
## re-certifying, the parameters are the record's own, which every row carries
const ONRECORD = if VERIFY
    rows = last(read_record(ENV["RECORD"]))
    p = unique((d["r"], d["rho"], d["R"], d["prec"]) for d in rows)
    length(p) == 1 || error("rows of $(ENV["RECORD"]) disagree on r, rho, R or prec: $p")
    only(p)
end
const R0 = parse(Float64, VERIFY ? ONRECORD[1] : get(ENV, "R0", "4.25"))
const RHO = parse(Float64, VERIFY ? ONRECORD[2] : get(ENV, "RHO", "4.295"))
const R1 = parse(Float64, VERIFY ? ONRECORD[3] : get(ENV, "R1", "4.743"))
const PREC = parse(Int, VERIFY ? ONRECORD[4] : get(ENV, "PREC", "1280"))
const NLIST = parse.(Int, split(get(ENV, "NLIST", "64,128,256,512"), ","))
const OBS = Symbol.(split(get(ENV, "OBS", "x2,cos"), ","))
setprecision(BigFloat, PREC)
const T = BigFloat

## Wormell 2019, Theorem 2.5(b): sigma^2(x^2) to within 6e-124
const WORMELL = big"0.3601094861991606728988241868285767492416699977972288643589778658381744031036174779814027832110836467690394108480319999606647"

t_start = time()
@printf("# %s on %s, %d Julia threads, %d BLAS threads, %d bits, commit %s\n", SCRIPT, HOST,
        Threads.nthreads(), BLAS.get_num_threads(), PREC, COMMIT)

# ## Stage 1: the map and the geometry
#
# The map is built at the working precision; `certify_compatibility` proves Assumption
# `ass:analytic` for ``(r, \rho, R)``: each inverse branch maps ``E_R`` into ``E_r``, and
# ``\sup_{E_R}|Lf| \le W\sup_{E_r}|f|``.

const D = mod1_dynamic(x -> 2x + x * (1 - x) / 2; full_branch = true, T = BigFloat,
                       ϵ = BigFloat(2)^(-round(Int, 0.9PREC)), max_iter = 400)
const G = EllipseGeometry(R0, RHO, R1)
const C = certify_compatibility(G, D)
@printf("#   (r, rho, R) = (%s, %s, %s): images of the boundary of E_r outside E_%s, W <= %s\n",
        R0, RHO, R1, repr(C.R_image), repr(C.W))

# ## Stage 2: thm:main at each N
#
# One matrix per ``N``, one row per observable and ``N``: the inputs that depend on ``N``,
# and the enclosure ``[\hat\sigma^2_N - E, \hat\sigma^2_N + E]`` with its endpoints written
# in full.

const COLS = ["obs", "N", "Nprime", "prec", "r", "rho", "R", "W", "M", "A", "B", "Rbar",
              "delta_N", "D_N_lo", "R_s", "h_s", "M_phi_rho", "k_N", "eps_N", "r_tilde", "d_N",
              "E_P", "E_2", "E_mu", "bound", "sigma2_lo", "sigma2_hi", "lo_bits", "hi_bits",
              "t_matrix", "t_bound"]

matrix(N) = galerkin_matrix_from_chebyshev(Legendre(N, G; T = T), D, C; Nprime = 2N)

function certify_row(obs, N, A)
    tb = @elapsed r = theorem_bound_legendre_case_i(A, Legendre(N, G; T = T), C; observable = obs)
    enc = r.σ2 + interval(T, -sup(r.total), sup(r.total))
    return r, enc, tb
end

function report(obs, N, r, enc)
    @printf("%-4s N = %4d: sigma^2 in [%s, %s]\n", obs, N,
            string(Float64(inf(enc), RoundDown)), string(Float64(sup(enc), RoundUp)))
    @printf("     radius <= %s = E_P %s + E_2 %s + E_mu %s\n", fmt_upper(r.total),
            fmt_upper(r.EP), fmt_upper(r.E2), fmt_upper(r.Eμ))
    @printf("     M = %d, A <= %s, B <= %s, R_N <= %s, delta_N <= %s, R_s <= %s, ||h||_s <= %s\n",
            r.M, fmt_upper(r.A), fmt_upper(r.B), fmt_upper(r.RN), fmt_upper(r.δN),
            fmt_upper(r.Rs), fmt_upper(r.hs))
    @printf("     eps_N <= %s, ||r~|| <= %s, d_N <= %s, ||M_phi||_rho <= %s\n", fmt_upper(r.εN),
            fmt_upper(r.rnorm), fmt_upper(r.dN), fmt_upper(r.Mφρ))
    obs == :x2 && @printf("     |midpoint - Wormell| = %.3e\n", Float64(abs(mid(r.σ2) - WORMELL)))
    flush(stdout)
end

kN(r) = haskey(r, :kN) ? r.kN : interval(T, 0)

if VERIFY
    # ## Re-certify
    #
    # Every row of `RECORD` is evaluated again at its own ``N`` and observable; the
    # recomputed enclosure must lie inside the recorded one.
    file = ENV["RECORD"]
    rows = last(read_record(file))
    bad = let bad = 0
        for row in rows
            obs, N = Symbol(row["obs"]), parse(Int, row["N"])
            r, enc, _ = certify_row(obs, N, matrix(N))
            report(obs, N, r, enc)
            lo = read_endpoint(row["sigma2_lo"], row["lo_bits"])
            hi = read_endpoint(row["sigma2_hi"], row["hi_bits"])
            ok = lo <= inf(enc) && sup(enc) <= hi
            @printf("     recorded enclosure %s\n", ok ? "contains the recomputed one" : "DOES NOT contain it")
            bad += !ok
        end
        bad
    end
    @printf("# %d rows re-certified, %d differ\n", length(rows), bad)
    bad == 0 || error("$bad rows of $file do not re-certify")
else
    record = joinpath(OUT, "$SCRIPT.lanford.$COMMIT.$HOST.tsv")
    created = open_record(record, run_header(DiffusionExperiments, SCRIPT; r = R0, rho = RHO, R = R1,
                                             prec = PREC, W = repr(C.W)), COLS)
    done = recorded_keys(record, "obs", "N")
    @printf("# %s %s, %d rows already on record\n", created ? "started" : "continuing",
            basename(record), length(done))
    for N in NLIST
        todo = [o for o in OBS if (string(o), string(N)) ∉ done]
        isempty(todo) && continue
        tm = @elapsed A = matrix(N)
        for obs in todo
            r, enc, tb = certify_row(obs, N, A)
            report(obs, N, r, enc)
            append_record(record, Any[obs, N, 2N, PREC, R0, RHO, R1, Upper(C.W), r.M, r.A, r.B,
                                      r.Rbar, r.δN, string(Float64(inf(r.DN), RoundDown)), r.Rs,
                                      r.hs, r.Mφρ, kN(r), r.εN, r.rnorm, r.dN, r.EP, r.E2, r.Eμ,
                                      r.total, write_endpoint(inf(enc))[1],
                                      write_endpoint(sup(enc))[1], precision(inf(enc)),
                                      precision(sup(enc)), round(tm; digits = 1),
                                      round(tb; digits = 1)])
            # the orthonormal Legendre coefficients of h_N and u~ at the largest N, for the
            # figure; midpoints only
            if N == maximum(NLIST)
                open(joinpath(OUT, "$SCRIPT.functions_$obs.$COMMIT.$HOST.tsv"), "w") do io
                    println(io, "k\th_k\tu_k")
                    for k in eachindex(r.hN)
                        println(io, k - 1, '\t', Float64(mid(r.hN[k])), '\t', Float64(mid(r.ut[k])))
                    end
                end
            end
        end
    end
    # the Manifest of the run beside its record, and the numbers the paper quotes from it
    created && save_environment(record)
    @printf("# summary %s\n", basename(write_summary(record, ["obs", "N"], ["M" => "count", "W" => "upper", "A" => "upper", "B" => "upper", "Rbar" => "upper", "delta_N" => "upper", "D_N_lo" => "lower", "R_s" => "upper", "h_s" => "upper", "M_phi_rho" => "upper", "k_N" => "upper", "eps_N" => "upper", "r_tilde" => "upper", "d_N" => "upper", "bound" => "upper", "sigma2" => "enclosure"]; script = SCRIPT)))

    @printf("# wrote %s\n", record)
end
@printf("# wall time %.1f s\n", time() - t_start)
