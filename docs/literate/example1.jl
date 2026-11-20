# # Example 1: Lanford's map
#
# Section 5.1 of the paper: the map ``T(x) = 2x + \tfrac12x(1-x) \bmod 1`` with the
# observables ``x^2`` and ``\cos 2\pi x``, in the Chebyshev scheme of Appendix C, case (iii)
# of (H1): strong space ``E_{\rho,2}``, weak space ``L^2`` with the Chebyshev weight.
#
#     julia --project=. -t 16 docs/literate/example1.jl
#
# The driver is the experiment read from above; the work is in functions of the package,
# each documented where it lives:
#
# - `BernsteinGeometry`: the triple ``(r, R, W)`` of Assumption C.2;
# - `chebyshev_operator`: the interpolated operator at the ``N+1`` Chebyshev points;
# - `single_space_certificate`: ``R_s`` from Proposition C.6 at one ``K``;
# - `chebyshev_observable`: the coefficients of ``\varphi`` and the bound on their tail;
# - `theorem_bound_chebyshev`: every input of Theorem 4.3 at one ``N``, and the enclosure.
#
# Three modes, chosen by what is on disk:
#
# - **from scratch**: no record of this commit and machine, every ``N`` is run;
# - **continue**: the record exists, and only the ``N`` it lacks are run;
# - **re-certify**: `VERIFY=1 RECORD=<file>` evaluates every row of a record again at its
#   own parameters and compares the enclosure with the recorded one.

using DiffusionExperiments
using RigorousInvariantMeasures: mod1_dynamic
using IntervalArithmetic: interval, inf, sup, mid
using GenericFFT, GenericSchur, FFTW, Symbolics
using Printf

const SCRIPT = splitext(basename(@__FILE__))[1]
const HOST = gethostname()
const COMMIT = try readchomp(`git -C $(pkgdir(DiffusionExperiments)) rev-parse --short HEAD`) catch; "unknown" end
const OUT = get(ENV, "OUT", joinpath(homedir(), "ResearchData", "Diffusion_Data"))

# ## Parameters
#
# The values of Section 5.1: ``r = 7/2``, ``\rho = 15/4``, the certificate at ``K = 128``,
# ``N`` from 64 to 512, 1280 bits.

const VERIFY = get(ENV, "VERIFY", "0") == "1"
## re-certifying, the parameters are the record's own, which every row carries
const ONRECORD = if VERIFY
    rows = last(read_record(ENV["RECORD"]))
    p = unique((d["r"], d["rho"], d["K"], d["prec"]) for d in rows)
    length(p) == 1 || error("rows of $(ENV["RECORD"]) disagree on r, rho, K or prec: $p")
    only(p)
end
const R0 = parse(Float64, VERIFY ? ONRECORD[1] : get(ENV, "R0", "3.5"))
const RHO = parse(Float64, VERIFY ? ONRECORD[2] : get(ENV, "RHO", "3.75"))
const KCERT = parse(Int, VERIFY ? ONRECORD[3] : get(ENV, "KCERT", "128"))
const NLIST = parse.(Int, split(get(ENV, "NLIST", "64,128,256,512"), ","))
const PREC = parse(Int, VERIFY ? ONRECORD[4] : get(ENV, "PREC", "1280"))
const OBS = Symbol.(split(get(ENV, "OBS", "x2,cos"), ","))
setprecision(BigFloat, PREC)
const T = BigFloat

lanford(x) = 2x + x * (1 - x) / 2
const D64 = mod1_dynamic(lanford)
const DBIG = mod1_dynamic(lanford; T = BigFloat)
const ρ = interval(T, RHO)

## Wormell 2019, Theorem 2.5(b): sigma^2(x^2) to within 6e-124
const WORMELL = big"0.3601094861991606728988241868285767492416699977972288643589778658381744031036174779814027832110836467690394108480319999606647"

@printf("# %s on %s, %d threads, %d bits, commit %s\n", SCRIPT, HOST, Threads.nthreads(), PREC, COMMIT)

# ## Stage 1: the geometry
#
# Assumption C.2 for the map read on ``[-1,1]``: the inverse branches map ``E_R`` into
# ``E_r``, and ``\sup_{E_R}|Lf| \le W\sup_{E_r}|f|``.

const G = BernsteinGeometry(R0, D64; T = T)
inf(G.r) < RHO < sup(G.R) || error("need r < rho < R")
@printf("#   r = %s, R >= %.6f, W <= %.6f; rho = %s, q = rho/R <= %.6f, C_2 <= %.6f\n",
        R0, inf(G.R), sup(G.W), RHO, sup(ρ / G.R), sup(DiffusionExperiments.C2(G, ρ)))

# ## Stage 2: the resolvent of the abstract operator
#
# Proposition C.6 at ``K``: a property of ``L`` on ``E_{\rho,2}``, computed once and used at
# every ``N``.

const QK, CERT, TCERT = let t = time()
    q = chebyshev_operator(DBIG, RHO, KCERT)
    q, single_space_certificate(q, G, ρ), time() - t
end
@printf("#   K = %d (%.1f s): R_K^U <= %s, eta_K <= %s, R(1,L_K) <= %s, eps_K <= %s, alpha <= %s\n",
        KCERT, TCERT, fmt_upper(CERT.RKU), fmt_upper(CERT.η), fmt_upper(CERT.RLK),
        fmt_upper(CERT.ε), fmt_upper(CERT.α))
@printf("#   R_s <= %s\n", fmt_upper(CERT.Rs))
sup(CERT.α) < 1 || error("the certificate does not close at K = $KCERT")

# ## Stage 3: Theorem 4.3 at each N
#
# One row per observable and ``N``: the inputs that depend on ``N``, and the enclosure
# ``[\hat\sigma^2_N - E, \hat\sigma^2_N + E]`` with its endpoints written in full.

const COLS = ["obs", "N", "prec", "r", "R", "W", "rho", "K", "R_s", "R_N", "Rbar", "delta_N",
              "eps_N", "d_N", "h_rho", "r_tilde", "E_P", "E_III", "E_2", "E_mu", "bound",
              "sigma2_lo", "sigma2_hi", "lo_bits", "hi_bits", "t_assemble", "t_bound"]

function certify_row(obs, N, QL)
    φ, τ = chebyshev_observable(obs, N, ρ)
    tb = @elapsed r = theorem_bound_chebyshev(QL, G, ρ, CERT.Rs, φ; τφ = τ,
                                              φinf = interval(T, 1))
    enc = r.σ2 + interval(T, -sup(r.total), sup(r.total))
    return r, enc, tb
end

function report(obs, N, r, enc)
    @printf("%-4s N = %4d: sigma^2 in [%s, %s]\n", obs, N,
            string(Float64(inf(enc), RoundDown)), string(Float64(sup(enc), RoundUp)))
    @printf("     radius <= %s = E_P %s + E_III %s + E_2 %s + E_mu %s\n", fmt_upper(r.total),
            fmt_upper(r.EP), fmt_upper(r.EIII), fmt_upper(r.E2), fmt_upper(r.Eμ))
    @printf("     R_N <= %s, delta_N <= %s, eps_N <= %s, d_N <= %s, ||h||_rho <= %s, ||r~|| <= %s\n",
            fmt_upper(r.RN), fmt_upper(r.δN), fmt_upper(r.εN), fmt_upper(r.dN),
            fmt_upper(r.hρ), fmt_upper(r.rnorm))
    obs == :x2 && @printf("     |midpoint - Wormell| = %.3e\n", Float64(abs(mid(r.σ2) - WORMELL)))
    flush(stdout)
end

if VERIFY
    # ## Re-certify
    #
    # Every row of `RECORD` is evaluated again at its own `N` and observable; the
    # recomputed enclosure must lie inside the recorded one.
    ## an endpoint is written as the shortest decimal that gives it back at its own
    ## precision, which the record carries, so it is read at that precision
    exact(t, bits) = setprecision(() -> parse(BigFloat, t), BigFloat, parse(Int, bits))
    file = ENV["RECORD"]
    rows = last(read_record(file))
    bad = let bad = 0
        for row in rows
            obs, N = Symbol(row["obs"]), parse(Int, row["N"])
            r, enc, _ = certify_row(obs, N, chebyshev_operator(DBIG, RHO, N))
            report(obs, N, r, enc)
            lo, hi = exact(row["sigma2_lo"], row["lo_bits"]), exact(row["sigma2_hi"], row["hi_bits"])
            ok = lo <= inf(enc) && sup(enc) <= hi
            @printf("     recorded enclosure %s (lo: %.3e, hi: %.3e)\n", ok ? "contains the recomputed one" : "DOES NOT contain it", Float64(inf(enc) - lo), Float64(hi - sup(enc)))
            bad += !ok
        end
        bad
    end
    @printf("# %d rows re-certified, %d differ\n", length(rows), bad)
    bad == 0 || error("$bad rows of $file do not re-certify")
else
    record = joinpath(OUT, "$SCRIPT.lanford.$COMMIT.$HOST.tsv")
    created = open_record(record, run_header(SCRIPT; r = R0, rho = RHO, K = KCERT, prec = PREC,
                                             R_s = fmt_upper(CERT.Rs)), COLS)
    done = created ? Set{Tuple{Symbol,Int}}() :
           Set((Symbol(d["obs"]), parse(Int, d["N"])) for d in last(read_record(record)))
    @printf("# %s %s, %d rows already on record\n", created ? "started" : "continuing",
            basename(record), length(done))
    for N in NLIST
        todo = [o for o in OBS if (o, N) ∉ done]
        isempty(todo) && continue
        ta = @elapsed QL = N == KCERT ? QK : chebyshev_operator(DBIG, RHO, N)
        for obs in todo
            r, enc, tb = certify_row(obs, N, QL)
            report(obs, N, r, enc)
            append_record(record, Any[obs, N, PREC, R0, G.R, G.W, RHO, KCERT, CERT.Rs, r.RN,
                                      r.Rbar, r.δN, r.εN, r.dN, r.hρ, r.rnorm, r.EP, r.EIII,
                                      r.E2, r.Eμ, r.total, string(inf(enc)), string(sup(enc)),
                                      precision(inf(enc)), precision(sup(enc)),
                                      round(ta; digits = 1), round(tb; digits = 1)])
            # the coefficients of h_N and u~ at the largest N, for the figure; midpoints only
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
    @printf("# wrote %s\n", record)
end
