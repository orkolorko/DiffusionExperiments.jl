# # Example 4: a unimodal map with additive Gaussian noise
#
# subsec:noise of the paper: ``T_{\alpha,\beta}(x) = \beta - (1 + \beta)|x|^\alpha`` on
# ``[-1,1]``, reduced modulo 2, with additive Gaussian noise of standard deviation ``\xi``,
# observable ``\varphi(x) = \cos\pi x``, in the Fourier scheme, case (ii) of (H1): strong space
# ``\mathcal A_\eta``, resolvent from prop:bridge, at the strip width ``\eta`` that gives
# the smallest bound.
#
#     julia --project=. -t 16 docs/literate/example4.jl
#
# In ``y = (x + 1)/2`` the noise has standard deviation ``\xi/2`` and ``\varphi = -\cos 2\pi y``;
# since ``\sigma^2(-\varphi) = \sigma^2(\varphi)``, the evaluator's ``\cos 2\pi y`` gives the same
# enclosure. The work is in functions of the package, each documented where it lives:
#
# - `gaussian_L2`: ``M_w \ge \|\rho_{\xi/2}\|_{L^2}``, which bounds ``\|N_\xi L_T\|_{L^2\to L^2}``;
# - `unimodal_noise_matrix`: the matrix of ``N_\xi L_T`` from the Galerkin matrix of
#   `deterministic_matrix` (`route = :aliasing`), aliasing included, from ``N'`` samples;
# - `theorem_bound_fourier_noise`: every input of thm:main at one ``N``, for each ``\eta``
#   of a grid.
#
# Three modes, chosen by what is on disk:
#
# - **from scratch**: no record of this commit and machine, every ``(N', N)`` is run;
# - **continue**: the record exists, and only the ``(N', N)`` it lacks are run;
# - **re-certify**: `VERIFY=1 RECORD=<file>` evaluates every row of a record again at its
#   own parameters and ``\eta`` and compares the enclosure with the recorded one.

using DiffusionExperiments
using CertifiedRecords
using IntervalArithmetic: interval, inf, sup, mid
using Printf

const SCRIPT = splitext(basename(@__FILE__))[1]
const HOST = gethostname()
const COMMIT = try readchomp(`git -C $(pkgdir(DiffusionExperiments)) rev-parse --short HEAD`) catch; "unknown" end
const OUT = get(ENV, "OUT", joinpath(homedir(), "ResearchData", "Diffusion_Data"))
const T_START = time()

# ## Parameters
#
# The values of subsec:noise: ``\alpha = 3.5``, ``\beta = 1``, ``\xi = 1/10``, ``N = 32, 64, 128``,
# ``N' = 1024N`` and ``8192N`` samples, 256 bits, ``\eta`` on the grid ``0.01, \dots, 15``. The map
# is ``T_{\alpha,\beta}`` for the rationals nearest the decimals given.

const VERIFY = get(ENV, "VERIFY", "0") == "1"
## re-certifying, the parameters are the record's own, which every row carries
const ONRECORD = if VERIFY
    rows = last(read_record(ENV["RECORD"]))
    p = unique((d["alpha"], d["beta"], d["xi"], d["prec"]) for d in rows)
    length(p) == 1 || error("rows of $(ENV["RECORD"]) disagree on alpha, beta, xi or prec: $p")
    only(p)
end
const ALPHA = parse(Float64, VERIFY ? ONRECORD[1] : get(ENV, "ALPHA", "3.5"))
const BETA = parse(Float64, VERIFY ? ONRECORD[2] : get(ENV, "BETA", "1"))
const XI = parse(Float64, VERIFY ? ONRECORD[3] : get(ENV, "XI", "0.1"))
const PREC = parse(Int, VERIFY ? ONRECORD[4] : get(ENV, "PREC", "256"))
const OVERSAMPLES = parse.(Int, split(get(ENV, "OVERSAMPLE", "1024,8192"), ","))
const NLIST = parse.(Int, split(get(ENV, "NLIST", "32,64,128"), ","))
const ETAS = collect(0.01:0.01:parse(Float64, get(ENV, "ETAMAX", "15.0")))
setprecision(BigFloat, PREC)
const T = BigFloat
const TAG = "a$(ALPHA)_b$(BETA)_xi$(XI)"

@printf("# %s on %s, %d threads, %d bits, commit %s\n", SCRIPT, HOST, Threads.nthreads(), PREC, COMMIT)
@printf("#   T(x) = %g - (1 + %g)|x|^%g mod 2, xi = %g\n", BETA, BETA, ALPHA, XI)

# ## Stage 1: the weak norm of the operator
#
# ``M_w = \|\rho_{\xi/2}\|_{L^2}``, the periodised Gaussian on the circle of length 1, bounds
# ``\|N_\xi L_T\|_{L^2\to L^2}`` since ``L_T`` contracts ``L^1``; it enters the evaluator as the
# upper endpoint of its enclosure.

const MW = sup(gaussian_L2(XI / 2; T = T))
@printf("#   M_w <= %s\n", fmt_upper(Upper(MW)))

# ## Stage 2: thm:main at each N' and N
#
# One row per ``(N', N)``, at the ``\eta`` of the grid with the smallest bound: the inputs
# that depend on ``\eta``, and the enclosure ``[\hat\sigma^2_N - E, \hat\sigma^2_N + E]`` with its
# endpoints written in full.

const COLS = ["alpha", "beta", "xi", "oversample", "N", "prec", "eta", "b", "M_w", "R_N", "K_N",
              "delta_N", "R_s", "eps_N", "d_N", "r_tilde", "E_P", "E_2", "E_mu", "bound",
              "sigma2_lo", "sigma2_hi", "lo_bits", "hi_bits", "t_matrix", "t_bound"]

matrix(os, N) = unimodal_noise_matrix(ALPHA, BETA, XI, N; oversample = os, route = :aliasing, T = T)

function certify_row(Q, etas)
    tb = @elapsed r = theorem_bound_fourier_noise(Q, XI / 2, etas, MW)
    isempty(r.rows) && return r, nothing, nothing, tb
    best = r.rows[argmin([sup(x.total) for x in r.rows])]
    enc = real(r.σ2) + interval(T, -sup(best.total), sup(best.total))
    return r, best, enc, tb
end

function report(os, N, r, best, enc)
    @printf("N' = %d N, N = %4d: sigma^2 in [%s, %s], midpoint %s\n", os, N,
            string(Float64(inf(enc), RoundDown)), string(Float64(sup(enc), RoundUp)),
            string(mid(real(r.σ2)))[1:min(end, 24)])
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
    # Every row of `RECORD` is evaluated again at its own ``N'``, ``N`` and ``\eta``; the
    # recomputed enclosure must lie inside the recorded one.
    file = ENV["RECORD"]
    rows = last(read_record(file))
    bad = let bad = 0
        for row in rows
            os, N, η = parse(Int, row["oversample"]), parse(Int, row["N"]), parse(Float64, row["eta"])
            r, best, enc, _ = certify_row(matrix(os, N), [η])
            ok = best !== nothing
            if ok
                report(os, N, r, best, enc)
                lo = read_endpoint(row["sigma2_lo"], row["lo_bits"])
                hi = read_endpoint(row["sigma2_hi"], row["hi_bits"])
                ok = lo <= inf(enc) && sup(enc) <= hi
                @printf("     recorded enclosure %s (lo: %.3e, hi: %.3e)\n", ok ? "contains the recomputed one" : "DOES NOT contain it", Float64(inf(enc) - lo), Float64(hi - sup(enc)))
            else
                @printf("N' = %d N, N = %4d: D_N is not positive at the recorded eta = %g\n", os, N, η)
            end
            bad += !ok
        end
        bad
    end
    @printf("# %d rows re-certified, %d differ\n", length(rows), bad)
    bad == 0 || error("$bad rows of $file do not re-certify")
else
    record = joinpath(OUT, "$SCRIPT.unimodal.$COMMIT.$HOST.tsv")
    created = open_record(record, run_header(DiffusionExperiments, SCRIPT; alpha = ALPHA, beta = BETA,
                                             xi = XI, prec = PREC, M_w = fmt_upper(Upper(MW)),
                                             eta_grid = "0.01:0.01:$(ETAS[end])"), COLS)
    done = recorded_keys(record, "oversample", "N")
    @printf("# %s %s, %d rows already on record\n", created ? "started" : "continuing",
            basename(record), length(done))
    for os in OVERSAMPLES, N in NLIST
        (string(os), string(N)) ∈ done && continue
        tm = @elapsed Q = matrix(os, N)
        r, best, enc, tb = certify_row(Q, ETAS)
        if best === nothing
            @printf("N' = %d N, N = %4d: no eta of the grid gives D_N > 0\n", os, N)
            continue
        end
        report(os, N, r, best, enc)
        append_record(record, Any[ALPHA, BETA, XI, os, N, PREC, best.η, best.b, Upper(MW), r.RN,
                                  best.KN, best.δN, best.Rs, r.εN, best.dN, r.rnorm, best.EP,
                                  best.E2, best.Eμ, best.total, write_endpoint(inf(enc))[1],
                                  write_endpoint(sup(enc))[1], precision(inf(enc)),
                                  precision(sup(enc)), round(tm; digits = 1), round(tb; digits = 1)])
        # the coefficients of h_N and u~ at the largest N, for the figure; midpoints only
        if N == maximum(NLIST)
            open(joinpath(OUT, "$SCRIPT.functions_$(TAG)_os$os.$COMMIT.$HOST.tsv"), "w") do io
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
    @printf("# summary %s\n", basename(write_summary(record, ["alpha", "beta", "xi", "oversample", "N"], ["eta" => "exact", "b" => "upper", "R_N" => "upper", "R_s" => "upper", "eps_N" => "upper", "bound" => "upper", "sigma2" => "enclosure"]; script = SCRIPT)))

    @printf("# wrote %s\n", record)
end
@printf("# wall time %.1f s\n", time() - T_START)
