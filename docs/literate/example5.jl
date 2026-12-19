# # Example 5: the logistic map with Gaussian noise, as a function of the noise
#
# subsec:logistic of the paper: the logistic map ``x \mapsto ax(1 - x)``, ``a = 3.83``, with additive
# Gaussian noise of standard deviation ``\sigma`` and the state reduced modulo 1, observable
# ``\cos 2\pi x``. In ``y = 2x - 1`` it is ``T_{2,\beta}`` of Example 4 with
# ``\beta = a/2 - 1 = 183/200``, with noise of standard deviation ``2\sigma``; the scheme is that
# of Example 4.
#
#     julia --project=. -t 32 docs/literate/example5.jl
#
# Since ``T_{2,\beta}`` does not depend on ``\sigma``, the Galerkin matrix of the deterministic
# operator, with its aliasing bound, is computed once at the largest frequency ``K``, and for
# each ``\sigma`` and each ``N \le K`` its rows are multiplied by the Fourier coefficients of
# the kernel. The evaluator runs in Float64 intervals, the precision of the matrix. The work
# is in functions of the package, each documented where it lives:
#
# - `deterministic_matrix`: the Galerkin matrix at ``K`` from ``N' = 1024K`` samples, cached in
#   the output directory;
# - `galerkin_noise_matrix`: its rows multiplied by ``\hat\rho_j`` at frequency ``N``;
# - `gaussian_L2`, `theorem_bound_fourier_noise`: as in Example 4.
#
# Three modes, chosen by what is on disk:
#
# - **from scratch**: no record of this commit and machine, every ``(\sigma, N)`` is run;
# - **continue**: the record exists, and only the ``(\sigma, N)`` it lacks are run;
# - **re-certify**: `VERIFY=1 RECORD=<file>` evaluates every row of a record again at its
#   own ``\sigma``, ``N`` and ``\eta`` and compares the enclosure with the recorded one.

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
# The values of subsec:logistic: ``\alpha = 2``, ``\beta = 0.915``, ``K = 512``, ``N' = 1024K``,
# ``N = 128, 256, 512``; the fourteen noise levels of tab:logistic, from ``0.2`` down to ``0.003``,
# 48 more, log-spaced from ``0.005`` to ``0.2`` and rounded to three digits, for the curve of
# fig:logistic-sigma, and the step ``0.00025`` from ``0.005`` to ``0.015`` for its zoom.

const VERIFY = get(ENV, "VERIFY", "0") == "1"
## re-certifying, the parameters are the record's own, which every row carries
const ONRECORD = if VERIFY
    rows = last(read_record(ENV["RECORD"]))
    p = unique((d["alpha"], d["beta"], d["K"], d["oversample"]) for d in rows)
    length(p) == 1 || error("rows of $(ENV["RECORD"]) disagree on alpha, beta, K or oversample: $p")
    only(p)
end
const ALPHA = parse(Float64, VERIFY ? ONRECORD[1] : get(ENV, "ALPHA", "2"))
const BETA = parse(Float64, VERIFY ? ONRECORD[2] : get(ENV, "BETA", "0.915"))
const K = parse(Int, VERIFY ? ONRECORD[3] : get(ENV, "K", "512"))
const OVERSAMPLE = parse(Int, VERIFY ? ONRECORD[4] : get(ENV, "OVERSAMPLE", "1024"))
## ROUTE = bernoulli: the matrix by assemble_bernoulli of order R, no aliasing bound; the default,
## aliasing, is the route of the published numbers, and of every record without a `route` column
const ROUTE_R = if VERIFY
    rows = last(read_record(ENV["RECORD"]))
    only(unique((get(d, "route", "aliasing"), get(d, "R", "NA")) for d in rows))
else
    (get(ENV, "ROUTE", "aliasing"), get(ENV, "R", "12"))
end
const ROUTE = Symbol(ROUTE_R[1])
const R_ORDER = ROUTE === :bernoulli ? parse(Int, ROUTE_R[2]) : 12   # R is not used by :aliasing
## SAMPLE_BITS = p: with ROUTE = bernoulli, the samples and their transform in BigFloat at p bits
const SAMPLE_BITS_S = VERIFY ?
    only(unique(get(d, "sample_bits", "NA") for d in last(read_record(ENV["RECORD"])))) :
    get(ENV, "SAMPLE_BITS", "NA")
const SAMPLE_BITS = SAMPLE_BITS_S == "NA" ? nothing : parse(Int, SAMPLE_BITS_S)
const NLIST = parse.(Int, split(get(ENV, "NLIST", "128,256,512"), ","))
const SIGMAS_TABLE = [0.2, 0.15, 0.1, 0.075, 0.05, 0.04, 0.03, 0.02, 0.015, 0.01, 0.0075, 0.005,
                      0.004, 0.003]
const SIGMAS_CURVE = round.(exp10.(range(log10(0.005), log10(0.2); length = 48)); sigdigits = 3)
const SIGMAS_ZOOM = round.(0.005:0.00025:0.015; digits = 5)
const SIGMAS = haskey(ENV, "SIGMAS") ? parse.(Float64, split(ENV["SIGMAS"], ",")) :
               sort(unique([SIGMAS_TABLE; SIGMAS_CURVE; SIGMAS_ZOOM]); rev = true)
## the eta grid ETAMIN:ETASTEP:ETAMAX, by default 0.01:0.01:15.0 as for the published numbers
const ETA_GRID = parse.(Float64, (get(ENV, "ETAMIN", "0.01"), get(ENV, "ETASTEP", "0.01"),
                                  get(ENV, "ETAMAX", "15.0")))
## TAG = name: the record is example5.logistic_noise_<name>.<commit>.<host>.tsv, for a second run
## at one commit with other settings (a run appends to a record of the same name)
const TAG = haskey(ENV, "TAG") ? "_" * ENV["TAG"] : ""
const ETAS = collect(range(ETA_GRID[1], ETA_GRID[3]; step = ETA_GRID[2]))
VERIFY || maximum(NLIST) <= K || error("every N must be <= K")

@printf("# %s on %s, %d threads, commit %s\n", SCRIPT, HOST, Threads.nthreads(), COMMIT)

# ## Stage 1: the Galerkin matrix of the deterministic operator
#
# At frequency ``K`` from ``N' = 1024K`` samples, aliasing included (`route = :aliasing`, the route
# of the published numbers), or with `ROUTE=bernoulli` by `assemble_bernoulli` of order `R`; read
# from the cache in
# the output directory when it was built with the same parameters and the same
# route and package, and assembled otherwise.

const CACHE = joinpath(OUT, "$SCRIPT.galerkin_T_a$(ALPHA)_b$(BETA)_K$(K)_os$(OVERSAMPLE)" *
                            (ROUTE === :bernoulli ? "_R$(R_ORDER)" : "") *
                            (SAMPLE_BITS === nothing ? "" : "_bits$(SAMPLE_BITS)") * ".$HOST.jls")
const P, HOW = deterministic_matrix(ALPHA, BETA, K; oversample = OVERSAMPLE, route = ROUTE,
                                  R = R_ORDER, sample_bits = SAMPLE_BITS, cache = CACHE)
@printf("#   T_{%g,%g}, Galerkin matrix at K = %d from %d samples, %s\n", ALPHA, BETA, K,
        OVERSAMPLE * K, HOW)

# ## Stage 2: thm:main at each sigma and N
#
# One row per ``(\sigma, N)``, at the ``\eta`` of the grid with the smallest bound, with the
# enclosure ``[\hat\sigma^2_N - E, \hat\sigma^2_N + E]``; the ``\sigma`` are standard deviations in
# the variable ``x`` of the logistic map, i.e. on the circle of length 1. Also the computed mean
# ``\mu_N`` of the observable, a midpoint.

const COLS = ["sigma", "N", "K", "oversample", "alpha", "beta", "eta", "b", "M_w", "R_N", "R_s",
              "eps_N", "d_N", "r_tilde", "E_P", "E_2", "E_mu", "bound", "sigma2_lo", "sigma2_hi",
              "lo_bits", "hi_bits", "mu_N", "t_bound", "route", "R", "sample_bits"]

function certify_row(σ, N, etas)
    Mw = sup(gaussian_L2(σ; T = Float64))
    tb = @elapsed begin
        Q = galerkin_noise_matrix(P, σ, N; T = Float64)
        r = theorem_bound_fourier_noise(Q, σ, etas, Mw)
    end
    isempty(r.rows) && return r, nothing, nothing, Mw, tb
    best = r.rows[argmin([sup(x.total) for x in r.rows])]
    enc = real(r.σ2) + interval(Float64, -sup(best.total), sup(best.total))
    return r, best, enc, Mw, tb
end

function report(σ, N, r, best, enc, tb)
    @printf("sigma = %-6g N = %4d: sigma^2 in [%s, %s], bound <= %s (eta %.4g, R_N <= %s, R_s <= %s, eps_N <= %s; %.1f s)\n",
            σ, N, string(inf(enc)), string(sup(enc)), fmt_upper(best.total), best.η, fmt_upper(r.RN),
            fmt_upper(best.Rs), fmt_upper(r.εN), tb)
    flush(stdout)
end

if VERIFY
    # ## Re-certify
    #
    # Every row of `RECORD` is evaluated again at its own ``\sigma``, ``N`` and ``\eta``; the
    # recomputed enclosure must lie inside the recorded one.
    file = ENV["RECORD"]
    rows = last(read_record(file))
    bad = let bad = 0
        for row in rows
            σ, N, η = parse(Float64, row["sigma"]), parse(Int, row["N"]), parse(Float64, row["eta"])
            r, best, enc, _, tb = certify_row(σ, N, [η])
            ok = best !== nothing
            if ok
                report(σ, N, r, best, enc, tb)
                lo = read_endpoint(row["sigma2_lo"], row["lo_bits"])
                hi = read_endpoint(row["sigma2_hi"], row["hi_bits"])
                ok = lo <= inf(enc) && sup(enc) <= hi
                @printf("     recorded enclosure %s (lo: %.3e, hi: %.3e)\n", ok ? "contains the recomputed one" : "DOES NOT contain it", Float64(inf(enc) - lo), Float64(hi - sup(enc)))
            else
                @printf("sigma = %g N = %4d: D_N is not positive at the recorded eta = %g\n", σ, N, η)
            end
            bad += !ok
        end
        bad
    end
    @printf("# %d rows re-certified, %d differ\n", length(rows), bad)
    bad == 0 || error("$bad rows of $file do not re-certify")
else
    record = joinpath(OUT, "$SCRIPT.logistic_noise$(TAG).$COMMIT.$HOST.tsv")
    created = open_record(record, run_header(DiffusionExperiments, SCRIPT; alpha = ALPHA, beta = BETA,
                                             K = K, oversample = OVERSAMPLE, route = String(ROUTE),
                                             R = ROUTE === :bernoulli ? R_ORDER : "NA",
                                             sample_bits = SAMPLE_BITS_S,
                                             eta_grid = "$(ETA_GRID[1]):$(ETA_GRID[2]):$(ETAS[end])"), COLS)
    done = recorded_keys(record, "sigma", "N")
    @printf("# %s %s, %d rows already on record\n", created ? "started" : "continuing",
            basename(record), length(done))
    for σ in SIGMAS, N in NLIST
        (string(σ), string(N)) ∈ done && continue
        r, best, enc, Mw, tb = certify_row(σ, N, ETAS)
        if best === nothing
            @printf("sigma = %-6g N = %4d: no eta of the grid gives D_N > 0 (R_N <= %s)\n", σ, N,
                    fmt_upper(r.RN))
            continue
        end
        report(σ, N, r, best, enc, tb)
        append_record(record, Any[σ, N, K, OVERSAMPLE, ALPHA, BETA, best.η, best.b, Mw, r.RN,
                                  best.Rs, r.εN, best.dN, r.rnorm, best.EP, best.E2, best.Eμ,
                                  best.total, write_endpoint(inf(enc))[1],
                                  write_endpoint(sup(enc))[1], precision(inf(enc)),
                                  precision(sup(enc)), mid(real(r.μN)), round(tb; digits = 1),
                                  String(ROUTE), ROUTE === :bernoulli ? R_ORDER : "NA", SAMPLE_BITS_S])
    end
    # the Manifest of the run beside its record, and the numbers the paper quotes from it
    created && save_environment(record)
    @printf("# summary %s\n", basename(write_summary(record, ["sigma", "N"], ["eta" => "exact", "b" => "upper", "R_N" => "upper", "R_s" => "upper", "bound" => "upper", "sigma2" => "enclosure"]; script = SCRIPT)))

    @printf("# wrote %s\n", record)
end
@printf("# wall time %.1f s\n", time() - T_START)
