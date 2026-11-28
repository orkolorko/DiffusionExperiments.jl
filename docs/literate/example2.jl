# # Example 2: a perturbation of the doubling map
#
# Section 5.2 of the paper, in the strip space of Appendix `app:schemes`: the circle map ``T(y) = 2y + \tfrac1{10}\sin 2\pi y`` with the observable
# ``\cos 2\pi y``, Fourier scheme, case (i) of (H1), ``\mathcal B_s = \mathcal A_\eta`` with
# ``\|f\|_s = \|f\|_{L^1} + V(f)``, weak space ``L^2``, resolvent from Proposition B.1.
#
#     julia --project=. -t 16 docs/literate/example2.jl
#
# The work is in functions of the package, each documented where it lives:
#
# - `doubling_bessel_matrix`: the Galerkin matrix, entry by entry, as Bessel functions
#   ``J_{k-2j}(\pi j/5)`` in Arb; no sampling, no aliasing;
# - `doubling_annulus_certificates`: for each ``\rho``, the `AnnulusCompatibility` of
#   RigorousInvariantMeasures for the geometry ``(r, \rho, R)``, ``r = \rho - 10^{-4}``, ``R`` just
#   below the certified ``\min_{\partial S_r}|\operatorname{Im}T|``;
# - `doubling_weak_bound`: ``M_w \ge \|L\|_{L^2\to L^2}``;
# - `theorem_bound_fourier_strip`: every input of Theorem 4.3 at one ``N``, for each
#   certificate and ``M``, from `annulus_dfly_l1`, `annulus_galerkin_defect`,
#   `two_norm_resolvent_lift` and `two_norm_fixed_point_bound` of RigorousInvariantMeasures,
#   and the pair with the smallest bound.
#
# Three modes, chosen by what is on disk:
#
# - **from scratch**: no record of this commit and machine, every ``N`` is run;
# - **continue**: the record exists, and only the ``N`` it lacks are run;
# - **re-certify**: `VERIFY=1 RECORD=<file>` evaluates every row of a record again at its
#   own ``N``, ``(r, \rho, R)``, ``M`` and precision, and checks that the recorded enclosure contains
#   the recomputed one.

using DiffusionExperiments
using CertifiedRecords
using IntervalArithmetic: interval, inf, sup, mid
using LinearAlgebra: BLAS
using RigorousInvariantMeasures: AnnulusGeometry, certify_compatibility
using Printf

const SCRIPT = splitext(basename(@__FILE__))[1]
const HOST = gethostname()
const COMMIT = try readchomp(`git -C $(pkgdir(DiffusionExperiments)) rev-parse --short HEAD`) catch; "unknown" end
const OUT = get(ENV, "OUT", joinpath(homedir(), "ResearchData", "Diffusion_Data"))

# ## Parameters
#
# ``N`` from 64 to 512; ``\rho`` on the grid ``0.01, 0.02, \dots, 0.27`` (for ``\rho \ge 0.28`` no
# ``R > \rho`` is certified); ``M`` from 0 to 400; 1280 bits.

const VERIFY = get(ENV, "VERIFY", "0") == "1"
const ONRECORD = VERIFY ? last(read_record(ENV["RECORD"])) : nothing
const PREC = if VERIFY
    p = unique(d["prec"] for d in ONRECORD)
    length(p) == 1 || error("rows of $(ENV["RECORD"]) disagree on prec: $p")
    parse(Int, only(p))
else
    parse(Int, get(ENV, "PREC", "1280"))
end
const NLIST = parse.(Int, split(get(ENV, "NLIST", "64,128,256,512"), ","))
const RHOS = 0.01:0.01:0.27
const MS = 0:400
setprecision(BigFloat, PREC)
const T = BigFloat

t_start = time()
@printf("# %s on %s, %d Julia threads, %d BLAS threads, %d bits, commit %s\n", SCRIPT, HOST,
        Threads.nthreads(), BLAS.get_num_threads(), PREC, COMMIT)

# ## Stage 1: the constants that do not depend on N

const MW = sup(doubling_weak_bound(; T = T))
@printf("#   M_w <= %s\n", fmt_upper(Upper(MW)))
const CERTS = VERIFY ? nothing : doubling_annulus_certificates(RHOS)
VERIFY || @printf("#   %d geometries certified, rho from %.2f to %.2f\n", length(CERTS),
                  first(CERTS).G.ρ, last(CERTS).G.ρ)

# ## Stage 2: Theorem 4.3 at each N
#
# One matrix per ``N``; the search over ``(\eta, M)`` keeps the pair with the smallest bound,
# which is recorded with its constants and the enclosure
# ``[\hat\sigma^2_N - E, \hat\sigma^2_N + E]`` in full.

const COLS = ["N", "prec", "r", "rho", "R", "M", "A", "B", "M_phi", "h_s", "M_w", "R_N", "K_N",
              "delta_N", "D_N_lo", "R_s", "eps_N", "d_N", "r_tilde", "E_P", "E_2", "E_mu", "bound",
              "sigma2_lo", "sigma2_hi", "lo_bits", "hi_bits", "n_feasible", "t_matrix", "t_bound"]

function certify(N, certs, Ms)
    tm = @elapsed Q = doubling_bessel_matrix(N; T = T)
    tb = @elapsed r = theorem_bound_fourier_strip(Q, certs, MW; Ms = Ms)
    r.best === nothing && error("no certificate and M give A < 1 and D_N > 0 at N = $N")
    b = r.best
    enc = real(r.σ2) + interval(T, -sup(b.total), sup(b.total))
    @printf("N = %4d: sigma^2 in [%s, %s], midpoint %s\n", N, string(Float64(inf(enc), RoundDown)),
            string(Float64(sup(enc), RoundUp)), string(mid(real(r.σ2)))[1:min(end, 24)])
    G = b.cert.G
    @printf("     (r, rho, R) = (%s, %s, %s), M = %d: bound <= %s = E_P %s + E_2 %s + E_mu %s\n",
            G.r, G.ρ, G.R, b.M, fmt_upper(b.total), fmt_upper(b.EP), fmt_upper(b.E2),
            fmt_upper(b.Eμ))
    @printf("     A <= %s, B <= %s, delta_N <= %s, R_s <= %s, ||h||_s <= %s, R_N <= %s, eps_N <= %s, ||r~|| <= %s\n",
            fmt_upper(b.A), fmt_upper(b.B), fmt_upper(b.δN), fmt_upper(b.Rs), fmt_upper(b.hs),
            fmt_upper(r.RN), fmt_upper(r.εN), fmt_upper(r.rnorm))
    @printf("     matrix %.1f s, bound %.1f s, %d feasible (geometry, M)\n", tm, tb, r.nfeasible)
    flush(stdout)
    return r, b, enc, tm, tb
end

if VERIFY
    # ## Re-certify
    bad = 0
    for row in ONRECORD
        N, M = parse(Int, row["N"]), parse(Int, row["M"])
        G = AnnulusGeometry(parse(Float64, row["r"]), parse(Float64, row["rho"]), parse(Float64, row["R"]))
        _, _, enc, _, _ = certify(N, [certify_compatibility(G, doubling_lift; degree = 2)], M:M)
        lo = read_endpoint(row["sigma2_lo"], row["lo_bits"])
        hi = read_endpoint(row["sigma2_hi"], row["hi_bits"])
        ok = lo <= inf(enc) && sup(enc) <= hi
        @printf("     recorded enclosure %s\n", ok ? "contains the recomputed one" : "DOES NOT contain it")
        global bad += !ok
    end
    @printf("# %d rows re-certified, %d differ\n", length(ONRECORD), bad)
    bad == 0 || error("$bad rows of $(ENV["RECORD"]) do not re-certify")
else
    record = joinpath(OUT, "$SCRIPT.doubling.$COMMIT.$HOST.tsv")
    created = open_record(record, run_header(DiffusionExperiments, SCRIPT; prec = PREC,
                                             M_w = fmt_upper(Upper(MW))), COLS)
    done = recorded_keys(record, "N")
    @printf("# %s %s, %d rows already on record\n", created ? "started" : "continuing",
            basename(record), length(done))
    for N in NLIST
        (string(N),) in done && continue
        r, b, enc, tm, tb = certify(N, CERTS, MS)
        append_record(record, Any[N, PREC, b.cert.G.r, b.cert.G.ρ, b.cert.G.R, b.M, b.A, b.B, b.Mφ, b.hs, Upper(MW), r.RN,
                                  b.KN, b.δN, string(Float64(inf(b.DN), RoundDown)), b.Rs, r.εN,
                                  b.dN, r.rnorm, b.EP, b.E2, b.Eμ, b.total,
                                  write_endpoint(inf(enc))[1], write_endpoint(sup(enc))[1],
                                  precision(inf(enc)), precision(sup(enc)), r.nfeasible,
                                  round(tm; digits = 1), round(tb; digits = 1)])
        # the Fourier coefficients of h_N and u~ at the largest N, for Section 6 and the
        # figures; midpoints only
        if N == maximum(NLIST)
            open(joinpath(OUT, "$SCRIPT.functions.$COMMIT.$HOST.tsv"), "w") do io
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
    @printf("# summary %s\n", basename(write_summary(record, ["N"], ["r" => "exact", "rho" => "exact", "R" => "exact", "M" => "count", "A" => "upper", "B" => "upper", "R_N" => "upper", "delta_N" => "upper", "R_s" => "upper", "h_s" => "upper", "eps_N" => "upper", "bound" => "upper", "sigma2" => "enclosure"]; script = SCRIPT)))

    @printf("# wrote %s\n", record)
end
@printf("# wall time %.1f s\n", time() - t_start)
