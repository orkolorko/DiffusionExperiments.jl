# # Example 11: the zero of the Lyapunov exponent of the logistic map with Gaussian noise
#
# The system of Example 5: ``x \mapsto ax(1 - x)``, ``a = 3.83``, Gaussian noise of standard
# deviation ``\xi`` on the circle of length 1. The Lyapunov exponent
# ``\lambda(\xi) = \int \log|a(1 - 2x)| f_\xi\,dx`` is enclosed at a point ``\xi_c``, and its
# derivative in ``\xi`` on ``S = [\xi_c - w, \xi_c + w]``, by `noise_width_response` of
# CertifiedObservables (statement: notes/linear_response.md there); the interval Newton step
# `interval_newton_step` then gives, when its image lies inside ``S``, a unique zero of
# ``\lambda`` in ``S`` and an enclosure of it.
#
#     julia --project=. -t 32 docs/literate/example11.jl
#
# Stages, each a package function:
#
# - `deterministic_matrix`: the Galerkin matrix of the deterministic operator at ``K``, cached
#   in the output directory;
# - `galerkin_noise_matrix`: the matrix of ``\Pi_K N_\xi P \Pi_K`` at ``\xi`` (and, at ``\xi = 0``,
#   that of ``\Pi_K P \Pi_K``);
# - `noise_width_response`: ``\lambda(\xi_c)`` and ``\lambda'(S)``, certified, with the
#   midpoints ``\lambda_K``, ``\lambda'_K``;
# - `interval_newton_step`.
#
# The candidate ``\xi_c`` is found by Newton iterations on the midpoints ``\lambda_K``,
# ``\lambda'_K`` from `XI0` (an estimate, recorded as such, stage `candidate`); the
# certificate is then attempted at the last candidate with half-widths ``w`` from
# ``4|\lambda_K|/|\lambda'_K| + 4D_0/|\lambda'_K|`` upwards (stage `certify`). Every attempt is a
# row of the record. Re-running with the record present continues: candidates and widths on
# record are not recomputed. `VERIFY=1 RECORD=<file>` evaluates every `certify` row again at
# its own ``\xi_c``, ``w`` and ``K`` and checks that the new enclosures lie in the recorded ones.
# `XIS=x1,x2,...` instead encloses ``\lambda`` and ``\lambda'`` at each of those points (``w = 0``,
# stage `point`) into a record of its own, `lyapunov_scan`; points on record are not recomputed.

using DiffusionExperiments
using CertifiedObservables
using CertifiedRecords
using IntervalArithmetic: interval, inf, sup, mid, Interval
using Printf

const SCRIPT = splitext(basename(@__FILE__))[1]
const HOST = gethostname()
const COMMIT = try readchomp(`git -C $(pkgdir(DiffusionExperiments)) rev-parse --short HEAD`) catch; "unknown" end
const OUT = get(ENV, "OUT", joinpath(homedir(), "ResearchData", "Diffusion_Data"))
const T_START = time()

# ## Parameters
#
# ``\alpha = 2``, ``\beta = 183/200`` (``a = 2(1 + \beta) = 3.83``), ``K = 2048``,
# ``N' = 64K`` samples, the Galerkin matrix by `deterministic_matrix` with `route = :bernoulli` of
# order ``R = 12`` (no ``N'^{-2}`` aliasing bound); the first candidate ``\xi = 0.0009``, from a Monte
# Carlo estimate.

const VERIFY = get(ENV, "VERIFY", "0") == "1"
const ALPHA = parse(Float64, get(ENV, "ALPHA", "2"))
const BETA = parse(Float64, get(ENV, "BETA", "0.915"))
const K = parse(Int, get(ENV, "K", "2048"))
const OVERSAMPLE = parse(Int, get(ENV, "OVERSAMPLE", "64"))
const R_ORDER = parse(Int, get(ENV, "R", "12"))
const XI0 = parse(Float64, get(ENV, "XI0", "0.0009"))
const NEWTON_STEPS = parse(Int, get(ENV, "NEWTON_STEPS", "5"))
const WIDEN = parse.(Float64, split(get(ENV, "WIDEN", "1,2,4,8,16"), ","))
# SOBOLEV = s ≥ 2: the term ‖∂N P(f_ξ - f_K)‖ of the response bounded through the density in H^s
# (noise_width_response(...; s), notes/linear_response.md of CertifiedObservables); unset: n1 D
const XIS = (v = get(ENV, "XIS", ""); isempty(v) ? Float64[] : parse.(Float64, split(v, ",")))
const SOBOLEV = (v = get(ENV, "SOBOLEV", ""); isempty(v) ? nothing : parse(Int, v))
const STAG = SOBOLEV === nothing ? "" : ".H$(SOBOLEV)"
const LOGA = log(interval(Float64, 2 * (1 + rationalize(BETA))))      # log a, a = 2(1 + β)
# ξ enters as the interval of the rational nearest the decimal, as in galerkin_noise_matrix
xi_interval(ξ) = interval(Float64, rationalize(ξ))

@printf("# %s on %s, %d threads, commit %s\n", SCRIPT, HOST, Threads.nthreads(), COMMIT)
@printf("#   a = %s, K = %d, N' = %d, first candidate xi = %g\n", string(2 * (1 + rationalize(BETA))),
        K, OVERSAMPLE * K, XI0)

# ## Stage 1: the Galerkin matrix of the deterministic operator

const CACHE = joinpath(OUT, "$SCRIPT.galerkin_T_a$(ALPHA)_b$(BETA)_K$(K)_os$(OVERSAMPLE)_R$(R_ORDER).$HOST.jls")
const P, HOW = deterministic_matrix(ALPHA, BETA, K; oversample = OVERSAMPLE, route = :bernoulli,
                                  R = R_ORDER, cache = CACHE)
const P0 = galerkin_noise_matrix(P, 0.0, K; T = Float64)
@printf("#   Galerkin matrix at K = %d from %d samples, %s\n", K, OVERSAMPLE * K, HOW)
flush(stdout)

# ## Stage 2: the response at ξc on S

const COLS = ["stage", "xi_c", "w", "K", "lambda_K", "D0", "dlambda_K", "E", "Rbar", "beta",
              "eps", "eps_r", "Delta0", "Delta1", "lambda_lo", "lambda_hi", "dlambda_lo",
              "dlambda_hi", "N_lo", "N_hi", "unique", "s", "Ds", "M", "eps_s", "Rbar_s", "t"]

ep(x) = first(write_endpoint(x))

function attempt(ξ, w)
    ξc = xi_interval(ξ)
    t = @elapsed begin
        Q = galerkin_noise_matrix(P, ξ, K; T = Float64)
        res = noise_width_response(Q, P0, ξc, interval(Float64, w), LOGA; s = SOBOLEV)
    end
    nt = res.dλ === nothing ? (N = nothing, unique = false) :
         interval_newton_step(ξc, res.S, res.λ, res.dλ)
    return res, nt, t
end

function row(stage, ξ, w, res, nt, t)
    c = res.constants
    na = "NA"
    Any[stage, ξ, w, K, mid(res.λK), Upper(sup(res.D0)), mid(res.dλK),
        res.E === nothing ? na : Upper(sup(res.E)), Upper(sup(res.Rbar)), Upper(sup(res.β)),
        Upper(sup(res.ε)), Upper(sup(res.εr)), Upper(sup(c.Δ0)), Upper(sup(c.Δ1)),
        ep(inf(res.λ)), ep(sup(res.λ)),
        res.dλ === nothing ? na : ep(inf(res.dλ)), res.dλ === nothing ? na : ep(sup(res.dλ)),
        nt.N === nothing ? na : ep(inf(nt.N)), nt.N === nothing ? na : ep(sup(nt.N)),
        nt.unique,
        res.sobolev === nothing ? na : res.sobolev.s,
        res.sobolev === nothing ? na : Upper(sup(res.sobolev.Ds)),
        res.sobolev === nothing ? na : Upper(sup(res.sobolev.M)),
        res.sobolev === nothing ? na : Upper(sup(res.sobolev.εs)),
        res.sobolev === nothing ? na : Upper(sup(res.sobolev.Rbars)),
        round(t; digits = 1)]
end

function report(stage, ξ, w, res, nt, t)
    @printf("%-9s xi_c = %.12g w = %.3g: lambda in [%s, %s] (D0 <= %s), lambda' %s, R̄ <= %s, R̄β <= %s%s (%.1f s)\n",
            stage, ξ, w, string(inf(res.λ)), string(sup(res.λ)), fmt_upper(res.D0),
            res.dλ === nothing ? "not certified (R̄β ≥ 1)" :
                "on S in [$(inf(res.dλ)), $(sup(res.dλ))]",
            fmt_upper(res.Rbar), fmt_upper(res.Rbar * res.β),
            nt.N === nothing ? "" : ", Newton image [$(inf(nt.N)), $(sup(nt.N))]" *
                (nt.unique ? ", inside S: unique zero" : ", not inside S"), t)
    res.sobolev === nothing ||
        @printf("          H^%d: D_s <= %s, M <= %s, eps_s <= %s, R̄_s <= %s, eps'' <= %s\n", res.sobolev.s,
                fmt_upper(res.sobolev.Ds), fmt_upper(res.sobolev.M), fmt_upper(res.sobolev.εs),
                fmt_upper(res.sobolev.Rbars), fmt_upper(res.sobolev.εpp))
    flush(stdout)
end

if VERIFY
    # ## Re-certify
    file = ENV["RECORD"]
    rows = filter(d -> d["stage"] == "certify", last(read_record(file)))
    bad = Ref(0)           # a Ref: the loop below is at top level
    for d in rows
        parse(Int, d["K"]) == K || error("record at K = $(d["K"]), run at K = $K")
        ξ, w = parse(Float64, d["xi_c"]), parse(Float64, d["w"])
        res, nt, t = attempt(ξ, w)
        report("verify", ξ, w, res, nt, t)
        ok = parse(Float64, d["lambda_lo"]) <= inf(res.λ) && sup(res.λ) <= parse(Float64, d["lambda_hi"])
        if d["dlambda_lo"] != "NA"
            ok &= res.dλ !== nothing && parse(Float64, d["dlambda_lo"]) <= inf(res.dλ) &&
                  sup(res.dλ) <= parse(Float64, d["dlambda_hi"])
        end
        @printf("     recorded enclosures %s\n", ok ? "contain the recomputed ones" : "DO NOT contain them")
        bad[] += !ok
    end
    @printf("# %d rows re-certified, %d differ\n", length(rows), bad[])
    bad[] == 0 || error("$(bad[]) rows of $file do not re-certify")
elseif !isempty(XIS)
    # ## Scan: λ and λ' at the points XIS, w = 0
    record = joinpath(OUT, "$SCRIPT.lyapunov_scan$STAG.$COMMIT.$HOST.tsv")
    created = open_record(record, run_header(DiffusionExperiments, SCRIPT; alpha = ALPHA,
                                             beta = BETA, K = K, oversample = OVERSAMPLE,
                                             route = "bernoulli", R = R_ORDER,
                                             xis = join(XIS, ","), sobolev = something(SOBOLEV, "none")), COLS)
    done = last(read_record(record))
    @printf("# %s %s, %d rows already on record\n", created ? "started" : "continuing",
            basename(record), length(done))
    for ξ in XIS
        any(d -> d["stage"] == "point" && parse(Float64, d["xi_c"]) == ξ, done) && continue
        res, nt, t = attempt(ξ, 0.0)
        report("point", ξ, 0.0, res, nt, t)
        append_record(record, row("point", ξ, 0.0, res, nt, t))
    end
    created && save_environment(record)
    @printf("# wrote %s\n", record)
else
    record = joinpath(OUT, "$SCRIPT.lyapunov_zero$STAG.$COMMIT.$HOST.tsv")
    created = open_record(record, run_header(DiffusionExperiments, SCRIPT; alpha = ALPHA,
                                             beta = BETA, K = K, oversample = OVERSAMPLE,
                                             route = "bernoulli", R = R_ORDER,
                                             xi0 = XI0, sobolev = something(SOBOLEV, "none")), COLS)
    done = last(read_record(record))
    @printf("# %s %s, %d rows already on record\n", created ? "started" : "continuing",
            basename(record), length(done))

    # Candidate: Newton on the midpoints, w = 0. An estimate; its rows say `candidate`.
    function candidate(cands)
        ξ = isempty(cands) ? XI0 : begin
            d = cands[end]
            parse(Float64, d["xi_c"]) - parse(Float64, d["lambda_K"]) / parse(Float64, d["dlambda_K"])
        end
        for _ = length(cands)+1:NEWTON_STEPS
            res, nt, t = attempt(ξ, 0.0)
            report("candidate", ξ, 0.0, res, nt, t)
            append_record(record, row("candidate", ξ, 0.0, res, nt, t))
            ξ = ξ - mid(res.λK) / mid(res.dλK)
        end
        return round(ξ; sigdigits = 12)
    end
    ξc = candidate([d for d in done if d["stage"] == "candidate"])

    # Certificate at ξc for widening half-widths, until the Newton image lies inside S.
    # S = [ξc - w, ξc + w] must stay in (0, ∞), so a width w ≥ ξc ends the search with an error.
    function certify(ξc)
        res0, _, _ = attempt(ξc, 0.0)
        w0 = 4 * (abs(mid(res0.λK)) + sup(res0.D0)) / abs(mid(res0.dλK))
        for m in WIDEN
            w = round(m * w0; sigdigits = 3)
            w < ξc || error("certify: no admissible width left at xi_c = $ξc: the next, w = $w, " *
                            "is not below xi_c, and no smaller width certified a unique zero")
            any(d -> d["stage"] == "certify" && parse(Float64, d["xi_c"]) == ξc &&
                     parse(Float64, d["w"]) == w, done) && continue
            res, nt, t = attempt(ξc, w)
            report("certify", ξc, w, res, nt, t)
            append_record(record, row("certify", ξc, w, res, nt, t))
            nt.unique && break
        end
    end
    certify(ξc)
    created && save_environment(record)
    @printf("# wrote %s\n", record)
end
@printf("# wall time %.1f s\n", time() - T_START)
