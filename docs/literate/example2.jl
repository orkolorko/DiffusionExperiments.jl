# # Example 2: a perturbation of the doubling map
#
# Section 5.2 of the paper: the circle map ``T(y) = 2y + \tfrac1{10}\sin 2\pi y`` with the
# observable ``\cos 2\pi y``, in the Fourier scheme, case (i) of (H1): strong space
# ``W^{m,1}(\mathbb T)`` for ``m = 3, 5, 7``, weak space ``L^2``, resolvent from
# Proposition B.1.
#
#     julia --project=. -t 16 docs/literate/example2.jl
#
# The work is in functions of the package, each documented where it lives:
#
# - `doubling_constants`: ``A``, ``B`` of the Lasota–Yorke inequality in ``W^{m,1}``, for the
#   seminorm ``V(f) = \sum_j a_j\|f^{(j)}\|_{L^1}`` whose weights ``a`` it also returns, and ``M_w``;
# - `circle_map_matrix`: the enclosed Galerkin matrix from ``8N`` samples, with the aliasing
#   of each row bounded on the strip where ``|\operatorname{Im}T| \le \psi(s)``
#   (`doubling_map`, `doubling_strip`);
# - `theorem_bound_fourier_sobolev`: every input of Theorem 4.3 at one ``N`` and one ``m``.
#
# Three modes, chosen by what is on disk:
#
# - **from scratch**: no record of this commit and machine, every ``(m, N)`` is run;
# - **continue**: the record exists, and only the ``(m, N)`` it lacks are run;
# - **re-certify**: `VERIFY=1 RECORD=<file>` evaluates every row of a record again at its
#   own parameters and compares the enclosure with the recorded one.

using DiffusionExperiments
using CertifiedRecords
using IntervalArithmetic: interval, inf, sup, mid
using FFTW, Symbolics          # the FourierAdjoint assembly and the W{k,l} dfly are package extensions
using Printf

const SCRIPT = splitext(basename(@__FILE__))[1]
const HOST = gethostname()
const COMMIT = try readchomp(`git -C $(pkgdir(DiffusionExperiments)) rev-parse --short HEAD`) catch; "unknown" end
const OUT = get(ENV, "OUT", joinpath(homedir(), "ResearchData", "Diffusion_Data"))

# ## Parameters
#
# The values of Section 5.2: ``m = 3, 5, 7``, ``N`` from 64 to 512, ``N' = 8N`` samples,
# 256 bits.

const VERIFY = get(ENV, "VERIFY", "0") == "1"
## re-certifying, the parameters are the record's own, which every row carries
const ONRECORD = if VERIFY
    rows = last(read_record(ENV["RECORD"]))
    p = unique((d["prec"], d["oversample"]) for d in rows)
    length(p) == 1 || error("rows of $(ENV["RECORD"]) disagree on prec or oversample: $p")
    only(p)
end
const PREC = parse(Int, VERIFY ? ONRECORD[1] : get(ENV, "PREC", "256"))
const OVERSAMPLE = parse(Int, VERIFY ? ONRECORD[2] : get(ENV, "OVERSAMPLE", "8"))
const MLIST = parse.(Int, split(get(ENV, "MLIST", "3,5,7"), ","))
const NLIST = parse.(Int, split(get(ENV, "NLIST", "64,128,256,512"), ","))
setprecision(BigFloat, PREC)
const T = BigFloat

@printf("# %s on %s, %d threads, %d bits, commit %s\n", SCRIPT, HOST, Threads.nthreads(), PREC, COMMIT)

# ## Stage 1: the constants of the map
#
# For each ``m``, ``V(Lf) \le AV(f) + B\|f\|_{L^1}`` in ``W^{m,1}`` with
# ``V(f) = \sum_{j=1}^m a_j\|f^{(j)}\|_{L^1}``, ``a_m = 1``, from the map as a piecewise monotone
# map of ``[0,1]``, and the bound on ``\|M_\varphi\|_s`` in that seminorm; and ``M_w \ge \|L\|_{L^2\to L^2}``, which does not
# depend on ``m``. ``M_w`` enters the evaluator as the upper endpoint of its enclosure.

const CONSTS = Dict(m => doubling_constants(m; T = T) for m in MLIST)
const MW = sup(CONSTS[first(MLIST)][3])
## the coefficient matrices c_{j,i}, from which the evaluator also bounds ||h||_s and
## ||phi h||_s directly
const CMAT = Dict(m => doubling_coefficient_matrix(m) for m in MLIST)
for m in MLIST
    A, B, _, a = CONSTS[m]
    @printf("#   m = %d: A <= %.10g, B <= %.10g, weights a = %s, ||M_phi||_s <= %s\n", m, A, B,
            join(string.(a), ", "), fmt_upper(multiplication_bound_sobolev(a, T)))
end
@printf("#   M_w <= %s; %d samples per frequency\n", fmt_upper(Upper(MW)), OVERSAMPLE)

# ## Stage 2: Theorem 4.3 at each N and m
#
# The matrix depends on ``N`` only, and ``m`` enters only the bound: one matrix per ``N``,
# one row per ``(m, N)``, with the enclosure ``[\hat\sigma^2_N - E, \hat\sigma^2_N + E]``
# written in full. ``D_N`` must be positive, and its lower endpoint is recorded.

const COLS = ["m", "N", "prec", "oversample", "A", "B", "weights", "M_phi", "h_s", "phi_h_s", "M_w", "R_N", "K_N", "delta_N", "D_N_lo",
              "R_s", "eps_N", "d_N", "r_tilde", "E_P", "E_2", "E_mu", "bound", "sigma2_lo",
              "sigma2_hi", "lo_bits", "hi_bits", "t_matrix", "t_bound"]

matrix(N) = circle_map_matrix(doubling_map, doubling_strip, N; N = OVERSAMPLE * N, T = T)

function certify_row(m, Q)
    A, B, _, a = CONSTS[m]
    tb = @elapsed r = theorem_bound_fourier_sobolev(Q, A, B, MW, a; C = CMAT[m])
    σ = real(r.σ2)
    enc = σ + interval(T, -sup(r.total), sup(r.total))
    return r, enc, tb
end

function report(m, N, r, enc)
    @printf("m = %d N = %4d: sigma^2 in [%s, %s], midpoint %s\n", m, N,
            string(Float64(inf(enc), RoundDown)), string(Float64(sup(enc), RoundUp)),
            string(mid(real(r.σ2)))[1:min(end, 24)])
    @printf("     bound <= %s = E_P %s + E_2 %s + E_mu %s\n", fmt_upper(r.total), fmt_upper(r.EP),
            fmt_upper(r.E2), fmt_upper(r.Eμ))
    @printf("     K_N <= %s, delta_N <= %s, D_N >= %.6g, R_s <= %s, R_N <= %s, eps_N <= %s, ||r~|| <= %s, d_N <= %s\n",
            fmt_upper(r.KN), fmt_upper(r.δN), Float64(inf(r.DN), RoundDown), fmt_upper(r.Rs),
            fmt_upper(r.RN), fmt_upper(r.εN), fmt_upper(r.rnorm), fmt_upper(r.dN))
    flush(stdout)
end

if VERIFY
    # ## Re-certify
    #
    # Every row of `RECORD` is evaluated again at its own ``m`` and ``N``; the recomputed
    # enclosure must lie inside the recorded one.
    file = ENV["RECORD"]
    rows = last(read_record(file))
    bad = let bad = 0
        for row in rows
            m, N = parse(Int, row["m"]), parse(Int, row["N"])
            m in MLIST || error("MLIST must contain the m = $m of the record")
            r, enc, _ = certify_row(m, matrix(N))
            report(m, N, r, enc)
            lo = read_endpoint(row["sigma2_lo"], row["lo_bits"])
            hi = read_endpoint(row["sigma2_hi"], row["hi_bits"])
            ok = lo <= inf(enc) && sup(enc) <= hi
            @printf("     recorded enclosure %s (lo: %.3e, hi: %.3e)\n", ok ? "contains the recomputed one" : "DOES NOT contain it", Float64(inf(enc) - lo), Float64(hi - sup(enc)))
            bad += !ok
        end
        bad
    end
    @printf("# %d rows re-certified, %d differ\n", length(rows), bad)
    bad == 0 || error("$bad rows of $file do not re-certify")
else
    record = joinpath(OUT, "$SCRIPT.doubling.$COMMIT.$HOST.tsv")
    created = open_record(record, run_header(DiffusionExperiments, SCRIPT; prec = PREC,
                                             oversample = OVERSAMPLE,
                                             M_w = fmt_upper(Upper(MW))), COLS)
    done = recorded_keys(record, "m", "N")
    @printf("# %s %s, %d rows already on record\n", created ? "started" : "continuing",
            basename(record), length(done))
    for N in NLIST
        todo = [m for m in MLIST if (string(m), string(N)) ∉ done]
        isempty(todo) && continue
        tm = @elapsed Q = matrix(N)
        for m in todo
            # Proposition B.1 needs D_N > 0; where it is not, there is no bound at this (m, N),
            # and the row is left off the record rather than stopping the run
            row = try
                certify_row(m, Q)
            catch e
                (e isa ErrorException && occursin("D_N not positive", e.msg)) || rethrow()
                @printf("m = %d N = %4d: D_N is not positive, no bound\n", m, N)
                continue
            end
            r, enc, tb = row
            report(m, N, r, enc)
            A, B, _, a = CONSTS[m]
            append_record(record, Any[m, N, PREC, OVERSAMPLE, A, B, join(string.(a), ","), r.Mφ, r.hs, r.φhs, Upper(MW), r.RN, r.KN, r.δN,
                                      string(Float64(inf(r.DN), RoundDown)), r.Rs, r.εN, r.dN,
                                      r.rnorm, r.EP, r.E2, r.Eμ, r.total,
                                      write_endpoint(inf(enc))[1], write_endpoint(sup(enc))[1],
                                      precision(inf(enc)), precision(sup(enc)),
                                      round(tm; digits = 1), round(tb; digits = 1)])
            # the coefficients of h_N and u~ at the largest N, for the figure; midpoints only.
            # They depend on N and the matrix, not on m.
            if N == maximum(NLIST) && m == first(todo)
                open(joinpath(OUT, "$SCRIPT.functions_os$OVERSAMPLE.$COMMIT.$HOST.tsv"), "w") do io
                    println(io, "j\tre_h\tim_h\tre_u\tim_u")
                    for (i, j) in enumerate(-N:N)
                        h, u = r.hN[i], r.ut[i]
                        println(io, j, '\t', Float64(mid(real(h))), '\t', Float64(mid(imag(h))), '\t',
                                Float64(mid(real(u))), '\t', Float64(mid(imag(u))))
                    end
                end
            end
        end
    end
    @printf("# wrote %s\n", record)
end
