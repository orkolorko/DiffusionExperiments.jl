# # Example 3: Lanford's map with additive Gaussian noise
#
# subsec:lanford-noise of the paper: Lanford's map with additive Gaussian noise of standard deviation
# ``\xi`` on the circle, observable ``\cos 2\pi x``, in the Fourier scheme, case (ii) of (H1):
# strong space ``\mathcal A_\eta``, resolvent from prop:bridge, at the strip width
# ``\eta`` that gives the smallest bound.
#
#     julia --project=. -t 16 docs/literate/example3.jl
#
# The work is in functions of the package, each documented where it lives:
#
# - `lanford_noise_matrix`: the matrix of ``N_\xi L_T`` with its entries enclosed exactly, as
#   Fresnel integrals evaluated by Arb;
# - `theorem_bound_fourier_noise`: every input of thm:main at one ``N``, for each ``\eta``
#   of a grid.
#
# Three modes, chosen by what is on disk:
#
# - **from scratch**: no record of this commit and machine, every ``(\xi, N)`` is run;
# - **continue**: the record exists, and only the ``(\xi, N)`` it lacks are run;
# - **re-certify**: `VERIFY=1 RECORD=<file>` evaluates every row of a record again at its
#   own ``\xi``, ``N`` and ``\eta`` and compares the enclosure with the recorded one.

using DiffusionExperiments
using CertifiedRecords
using RigorousInvariantMeasures: RigorousInvariantMeasures, mod1_dynamic, Chebyshev, Eρ
using IntervalArithmetic: interval, inf, sup, mid
using GenericSchur, FFTW, Symbolics
using Printf

const SCRIPT = splitext(basename(@__FILE__))[1]
const HOST = gethostname()
const COMMIT = try readchomp(`git -C $(pkgdir(DiffusionExperiments)) rev-parse --short HEAD`) catch; "unknown" end
const OUT = get(ENV, "OUT", joinpath(homedir(), "ResearchData", "Diffusion_Data"))
const T_START = time()

# ## Parameters
#
# The values of subsec:lanford-noise: ``\xi = 1/10`` and ``1/50``, ``N`` from 64 to 512, 1024 bits, and
# ``\eta`` on the grid ``0.01, 0.02, \dots, 15``.

const VERIFY = get(ENV, "VERIFY", "0") == "1"
## re-certifying, the precision is the record's own, which every row carries
const ONRECORD = if VERIFY
    rows = last(read_record(ENV["RECORD"]))
    p = unique(d["prec"] for d in rows)
    length(p) == 1 || error("rows of $(ENV["RECORD"]) disagree on prec: $p")
    only(p)
end
const PREC = parse(Int, VERIFY ? ONRECORD : get(ENV, "PREC", "1024"))
const XIS = parse.(Float64, split(get(ENV, "XI", "0.1,0.02"), ","))
const NLIST = parse.(Int, split(get(ENV, "NLIST", "64,128,256,512"), ","))
const ETAS = collect(0.01:0.01:parse(Float64, get(ENV, "ETAMAX", "15.0")))
setprecision(BigFloat, PREC)
const T = BigFloat

@printf("# %s on %s, %d threads, %d bits, commit %s\n", SCRIPT, HOST, Threads.nthreads(), PREC, COMMIT)

# ## Stage 1: the weak norm of the operator
#
# ``M_w \ge \|N_\xi L_T\|_{L^2\to L^2}``, computed by RigorousInvariantMeasures for Lanford's
# map; it does not depend on ``\xi``.

const D64 = mod1_dynamic(x -> 2 * x + 0.5 * x * (1 - x))
const MW = RigorousInvariantMeasures.bound_weak_norm_abstract(Chebyshev(8, Eρ(2.0)), D64)
@printf("#   M_w <= %s\n", string(MW))

# ## Stage 2: thm:main at each xi and N
#
# One row per ``(\xi, N)``, at the ``\eta`` of the grid with the smallest bound (the first
# found, when several give it): the inputs that depend on ``\eta``, and the enclosure
# ``[\hat\sigma^2_N - E, \hat\sigma^2_N + E]`` with its endpoints written in full.

const COLS = ["xi", "N", "prec", "eta", "b", "M_w", "R_N", "K_N", "delta_N", "R_s", "eps_N", "d_N",
              "r_tilde", "E_P", "E_2", "E_mu", "bound", "sigma2_lo", "sigma2_hi", "lo_bits",
              "hi_bits", "t_matrix", "t_bound"]

function certify_row(ξ, Q, etas)
    tb = @elapsed r = theorem_bound_fourier_noise(Q, ξ, etas, MW)
    isempty(r.rows) && return r, nothing, nothing, tb
    best = r.rows[argmin([sup(x.total) for x in r.rows])]
    enc = real(r.σ2) + interval(T, -sup(best.total), sup(best.total))
    return r, best, enc, tb
end

function report(ξ, N, r, best, enc)
    @printf("xi = %g N = %4d: sigma^2 in [%s, %s], midpoint %s; imaginary part in [%.2g, %.2g]\n",
            ξ, N, string(Float64(inf(enc), RoundDown)), string(Float64(sup(enc), RoundUp)),
            string(mid(real(r.σ2)))[1:min(end, 24)], Float64(inf(imag(r.σ2))), Float64(sup(imag(r.σ2))))
    @printf("     eta = %.2f: bound <= %s = E_P %s + E_2 %s + E_mu %s\n", best.η, fmt_upper(best.total),
            fmt_upper(best.EP), fmt_upper(best.E2), fmt_upper(best.Eμ))
    @printf("     b <= %s, K_N <= %s, delta_N <= %s, R_s <= %s, R_N <= %s, eps_N <= %s, ||r~|| <= %s, d_N <= %s\n",
            fmt_upper(best.b), fmt_upper(best.KN), fmt_upper(best.δN), fmt_upper(best.Rs),
            fmt_upper(r.RN), fmt_upper(r.εN), fmt_upper(r.rnorm), fmt_upper(best.dN))
    flush(stdout)
end

if VERIFY
    # ## Re-certify
    #
    # Every row of `RECORD` is evaluated again at its own ``\xi``, ``N`` and ``\eta``, a single
    # point of the grid; the recomputed enclosure must lie inside the recorded one.
    file = ENV["RECORD"]
    rows = last(read_record(file))
    bad = let bad = 0
        for row in rows
            ξ, N, η = parse(Float64, row["xi"]), parse(Int, row["N"]), parse(Float64, row["eta"])
            r, best, enc, _ = certify_row(ξ, lanford_noise_matrix(N, ξ), [η])
            ok = best !== nothing
            if ok
                report(ξ, N, r, best, enc)
                lo = read_endpoint(row["sigma2_lo"], row["lo_bits"])
                hi = read_endpoint(row["sigma2_hi"], row["hi_bits"])
                ok = lo <= inf(enc) && sup(enc) <= hi
                @printf("     recorded enclosure %s (lo: %.3e, hi: %.3e)\n", ok ? "contains the recomputed one" : "DOES NOT contain it", Float64(inf(enc) - lo), Float64(hi - sup(enc)))
            else
                @printf("xi = %g N = %4d: D_N is not positive at the recorded eta = %g\n", ξ, N, η)
            end
            bad += !ok
        end
        bad
    end
    @printf("# %d rows re-certified, %d differ\n", length(rows), bad)
    bad == 0 || error("$bad rows of $file do not re-certify")
else
    record = joinpath(OUT, "$SCRIPT.lanford_noise.$COMMIT.$HOST.tsv")
    created = open_record(record, run_header(DiffusionExperiments, SCRIPT; prec = PREC, M_w = MW,
                                             eta_grid = "0.01:0.01:$(ETAS[end])"), COLS)
    done = recorded_keys(record, "xi", "N")
    @printf("# %s %s, %d rows already on record\n", created ? "started" : "continuing",
            basename(record), length(done))
    for ξ in XIS, N in NLIST
        (string(ξ), string(N)) ∈ done && continue
        tm = @elapsed Q = lanford_noise_matrix(N, ξ)
        r, best, enc, tb = certify_row(ξ, Q, ETAS)
        if best === nothing
            @printf("xi = %g N = %4d: no eta of the grid gives D_N > 0\n", ξ, N)
            continue
        end
        report(ξ, N, r, best, enc)
        append_record(record, Any[ξ, N, PREC, best.η, best.b, MW, r.RN, best.KN, best.δN, best.Rs,
                                  r.εN, best.dN, r.rnorm, best.EP, best.E2, best.Eμ, best.total,
                                  write_endpoint(inf(enc))[1], write_endpoint(sup(enc))[1],
                                  precision(inf(enc)), precision(sup(enc)),
                                  round(tm; digits = 1), round(tb; digits = 1)])
        # the coefficients of h_N and u~ at the largest N, for the figure; midpoints only
        if N == maximum(NLIST)
            open(joinpath(OUT, "$SCRIPT.functions_xi$ξ.$COMMIT.$HOST.tsv"), "w") do io
                println(io, "j\tre_h\tim_h\tre_u\tim_u")
                for (i, j) in enumerate(-N:N)
                    h, u = r.hN[i], r.ut[i]
                    println(io, j, '\t', Float64(mid(real(h))), '\t', Float64(mid(imag(h))), '\t',
                            Float64(mid(real(u))), '\t', Float64(mid(imag(u))))
                end
            end
        end
    end
    # the Manifest of the run beside its record, and the numbers the paper quotes from it
    created && save_environment(record)
    @printf("# summary %s\n", basename(write_summary(record, ["xi", "N"], ["eta" => "exact", "b" => "upper", "R_N" => "upper", "delta_N" => "upper", "R_s" => "upper", "eps_N" => "upper", "d_N" => "upper", "bound" => "upper", "sigma2" => "enclosure"]; script = SCRIPT)))

    @printf("# wrote %s\n", record)
end
@printf("# wall time %.1f s\n", time() - T_START)
