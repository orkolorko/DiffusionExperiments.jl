# # Example 7: the bias of batch means, from the correlations
#
# Section 6 of the paper, the column ``E_M`` of Table "empirical": the expected value of the batch
# means estimator centred at ``\mu``, for an orbit started from the invariant density,
#
# ```math
# E_M = \sigma^2 - 2\sum_{k\ge M}C(k) - \frac2M\sum_{k=1}^{M-1}kC(k),
# ```
#
# with the correlations ``C(k) = \ell(\varphi\,Q_N^k((\varphi - \mu_N)h_N))`` computed in floating
# point from the midpoint ``Q_N`` of the discretised operator and its fixed point ``h_N``. These
# are not enclosures. As a check, ``C(0) + 2\sum_{k\ge1}C(k)`` is printed and recorded beside the
# certified ``\sigma^2``; then every batch means estimate of Example 6 for the system is compared
# with ``E_M`` in units of its predicted standard deviation.
#
#     julia --project=. docs/literate/example7.jl
#
# The work is in functions of the package, each documented where it lives:
#
# - `correlation_operator`: ``Q_N``, ``h_N``, multiplication by ``\varphi`` and ``\ell(\varphi\,\cdot)``;
# - `correlations`: the ``C(k)``; `expected_batch_mean`: ``E_M``;
# - `empirical_system`: the certified ``\sigma^2``, read from the newest records of Examples 1 to 4.
#
# Three modes, chosen by what is on disk:
#
# - **from scratch**: no record of this commit and machine, every system is computed;
# - **continue**: the record exists, and only the systems it lacks are computed;
# - **re-certify**: `VERIFY=1 RECORD=<file>` computes every system of a record again at its own
#   ``N`` and precision, and compares every ``E_M`` with the recorded one, which it must equal.

using DiffusionExperiments
using CertifiedRecords
using GenericFFT, GenericSchur, FFTW, Symbolics   # the Chebyshev assembly needs them
using Printf

const SCRIPT = splitext(basename(@__FILE__))[1]
const HOST = gethostname()
const COMMIT = try readchomp(`git -C $(pkgdir(DiffusionExperiments)) rev-parse --short HEAD`) catch; "unknown" end
const OUT = get(ENV, "OUT", joinpath(homedir(), "ResearchData", "Diffusion_Data"))
const T_START = time()

# ## Parameters
#
# The values of Section 6: ``N = 64`` for Lanford's map with and without noise ``\xi = 1/10``,
# ``N = 128`` for ``\xi = 1/50``, and ``N = 64`` for the perturbed doubling and the unimodal map;
# 256 bits; ``M`` from ``10^2`` to ``10^6``. A system is `name:N`.

const VERIFY = get(ENV, "VERIFY", "0") == "1"
const ONRECORD = if VERIFY
    rows = last(read_record(ENV["RECORD"]))
    p = unique(d["prec"] for d in rows)
    length(p) == 1 || error("rows of $(ENV["RECORD"]) disagree on prec: $p")
    only(p)
end
const PREC = parse(Int, VERIFY ? ONRECORD : get(ENV, "PREC", "256"))
const SYSTEMS = [(String(a), parse(Int, b)) for (a, b) in split.(split(get(ENV, "SYSTEMS",
    "lanford_x2:64,lanford_cos:64,noise_xi0.1:64,noise_xi0.02:128,doubling:64,unimodal_xi0.1:64"), ","), ":")]
const KMAX = parse(Int, get(ENV, "KMAX", "100000"))
const MLIST = parse.(Int, split(get(ENV, "MLIST", "100,1000,10000,100000,1000000"), ","))
const SRCHOST = get(ENV, "SRCHOST", HOST)
setprecision(BigFloat, PREC)
const T = BigFloat

@printf("# %s on %s, %d threads, %d bits, commit %s\n", SCRIPT, HOST, Threads.nthreads(), PREC, COMMIT)

# ## Stage 1: the correlations and the expected estimator
#
# For one system at one ``N``: the ``C(k)`` until 20 consecutive ones fall below
# ``10^{-30}|C(0)|``, the certified centre ``\sigma^2_{\mathrm{cert}}`` (in BigFloat), and ``E_M``
# for each ``M``.

const COLS = ["system", "N", "prec", "terms", "mu", "C0", "sigma2_from_C", "sigma2_cert", "M",
              "expected", "bias", "t_operator", "cert_record"]

function predict(name, N, Ms)
    sys = empirical_system(name, OUT; host = SRCHOST)
    op = correlation_operator(name, N; T = T)
    C, μ = correlations(op; kmax = KMAX)
    σ2cert = T(sys.σ2centre)
    σ2rec = C[1] + 2 * sum(C[2:end])
    @printf("%s: N = %d, operator in %.1f s; mu = %.17g; C(0) = %.10g, C(1) = %.4g, C(10) = %.4g; %d terms\n",
            name, N, op.t, Float64(μ), Float64(C[1]), Float64(C[2]), Float64(get(C, 11, T(0))), length(C))
    @printf("     sigma^2 from the C(k) = %.17g, certified %.17g, difference %.2e\n",
            Float64(σ2rec), Float64(σ2cert), Float64(σ2rec - σ2cert))
    rows = map(Ms) do M
        E = expected_batch_mean(C, σ2cert, M)
        @printf("     M = %7d: expected estimator %.8f, bias %+.3e\n", M, Float64(E), Float64(E - σ2cert))
        (M = M, E = Float64(E), bias = Float64(E - σ2cert))
    end
    flush(stdout)
    return (sys = sys, C = C, μ = μ, σ2rec = σ2rec, σ2cert = σ2cert, rows = rows, t = op.t)
end

# ## Stage 2: against the batch means of Example 6
#
# Every row of the newest record of Example 6 for the system, with ``Z`` against
# ``\sigma^2_{\mathrm{cert}}`` and ``Z_E`` against ``E_M``, both in units of
# ``\sigma^2_{\mathrm{cert}}(2/S)^{1/2}``.

const ZCOLS = ["system", "arith", "logsm", "seed", "M", "S", "est_muN", "expected", "sd_pred",
               "Z_vs_cert", "Z_vs_expected", "batch_record"]

function against_batch_means(name, p, zfile)
    batch = try latest_record(OUT, "example6.batch_means"; host = SRCHOST) catch; nothing end
    batch === nothing && return println("     no record of example6 in $OUT")
    σ2 = Float64(p.σ2cert)
    for d in last(read_record(batch))
        d["system"] == name || continue
        i = findfirst(r -> string(r.M) == d["M"], p.rows)
        i === nothing && continue
        S = parse(Int, d["S"])
        est = parse(Float64, d["est_muN"])
        sd = σ2 * sqrt(2 / S)
        Zc, Ze = (est - σ2) / sd, (est - p.rows[i].E) / sd
        @printf("     %-8s seed %-9s M = %7s  S = %10d  est %.6f  Z vs cert %+8.2f  Z vs expected %+8.2f\n",
                d["arith"], d["seed"], d["M"], S, est, Zc, Ze)
        append_record(zfile, Any[name, d["arith"], d["logsm"], d["seed"], d["M"], S, est, p.rows[i].E,
                                 sd, Zc, Ze, basename(batch)])
    end
end

if VERIFY
    # ## Re-certify
    #
    # Every system of `RECORD` is computed again at its own ``N``; every ``E_M`` must equal the
    # recorded one.
    file = ENV["RECORD"]
    recrows = last(read_record(file))
    bad = let bad = 0
        for (name, N) in unique((d["system"], d["N"]) for d in recrows)
            mine = filter(d -> (d["system"], d["N"]) == (name, N), recrows)
            p = predict(name, parse(Int, N), [parse(Int, d["M"]) for d in mine])
            for (d, r) in zip(mine, p.rows)
                ok = string(r.E) == d["expected"]
                ok || @printf("     M = %d: DIFFERS from the record (%s against %s)\n", r.M, string(r.E), d["expected"])
                bad += !ok
            end
        end
        bad
    end
    @printf("# %d rows re-computed, %d differ\n", length(recrows), bad)
    bad == 0 || error("$bad rows of $file do not reproduce")
else
    record = joinpath(OUT, "$SCRIPT.correlation_bias.$COMMIT.$HOST.tsv")
    zfile = joinpath(OUT, "$SCRIPT.batch_vs_expected.$COMMIT.$HOST.tsv")
    header = run_header(DiffusionExperiments, SCRIPT; prec = PREC, kmax = KMAX, srchost = SRCHOST)
    created = open_record(record, header, COLS)
    open_record(zfile, header, ZCOLS)
    done = recorded_keys(record, "system", "N")
    @printf("# %s %s, %d rows already on record\n", created ? "started" : "continuing",
            basename(record), length(done))
    for (name, N) in SYSTEMS
        (name, string(N)) ∈ done && continue
        p = predict(name, N, MLIST)
        for r in p.rows
            append_record(record, Any[name, N, PREC, length(p.C), Float64(p.μ), Float64(p.C[1]),
                                      Float64(p.σ2rec), Float64(p.σ2cert), r.M, r.E, r.bias,
                                      round(p.t; digits = 1), basename(p.sys.files[1])])
        end
        against_batch_means(name, p, zfile)
    end
    # the Manifest of the run beside its record, and the numbers the paper quotes from it
    created && save_environment(record)
    @printf("# summary %s\n", basename(write_summary(record, ["system", "N", "M"], ["mu" => "exact", "C0" => "exact", "sigma2_from_C" => "exact", "sigma2_cert" => "exact", "expected" => "exact", "bias" => "exact"]; script = SCRIPT)))
    @printf("# summary %s\n", basename(write_summary(zfile, ["system", "arith", "logsm", "seed", "M"], ["S" => "count", "est_muN" => "exact", "expected" => "exact", "sd_pred" => "exact", "Z_vs_cert" => "exact", "Z_vs_expected" => "exact"]; script = SCRIPT)))

    @printf("# wrote %s and %s\n", record, zfile)
end
@printf("# wall time %.1f s\n", time() - T_START)
