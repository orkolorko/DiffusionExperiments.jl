# # A posteriori bound on V_a(h) for T(y) = 2y + sin(2 pi y)/10
#
#     julia --project=. -t 16 docs/literate/aposteriori_adapted.jl
#
# For the study of the CoarseDenseFineSparse paper (lem:adapted, subsec:doubling there); the
# record goes to ~/ResearchData/CoarseDenseFineSparse_Data/data.
#
# The invariant density h satisfies h = Lh, so the glued form of lem:adapted, in which the
# coefficient of ||f^(i)||_1 is the supremum over boxes of sum_j a_j W_{j,i} (W_{j,i} the summand of
# RIM's `dfly_coefficient_matrix` before its maximum; CoarseDenseFineSparseExperiments
# 62108bf `glued_adapted_constants`), gives
#     V_a(h) <= A_g V_a(h) + int S_0 |h|,   S_0 := sum_{j>=1} a_j W_{j,0},
# hence V_a(h) <= int S_0 |h| / (1 - A_g), which is finite a priori since h is analytic. Then
#     int S_0 |h| <= sum_b sup_b S_0 * int_b |h_N| + (sum_b sup_b S_0^2 |b|)^{1/2} ||h - h_N||_{L^2},
# over the boxes b of `inverse_derivative_enclosures`, with ||h - h_N||_{L^2} <= d_N of thm:main
# (`theorem_bound_fourier_strip`, as in example2.jl) and, on a box of centre c and width w,
#     int_b |h_N| <= w (|h_N(c)| + (w/2) sum_j 2 pi |j| |h_j|).
# Compared, each at the target A* of its own grid minimum (the grid of lem:adapted: 256 points,
# 32 for m = 7): the sum of suprema B/(1-A) of lem:adapted, the glued B_g/(1-A_g), and the
# a posteriori int S_0 |h| / (1 - A_g).

using DiffusionExperiments
using CertifiedRecords
using IntervalArithmetic: interval, inf, sup, mid, diam
using LinearAlgebra: BLAS
using RigorousInvariantMeasures
using Symbolics
using Printf
const RIM = RigorousInvariantMeasures
const SE = Base.get_extension(RIM, :SymbolicsExt)

const SCRIPT = splitext(basename(@__FILE__))[1]
const HOST = gethostname()
const COMMIT = try readchomp(`git -C $(pkgdir(DiffusionExperiments)) rev-parse --short HEAD`) catch; "unknown" end
const OUT = get(ENV, "OUT", joinpath(homedir(), "ResearchData", "CoarseDenseFineSparse_Data", "data"))
const PREC = parse(Int, get(ENV, "PREC", "1280"))
const NH = parse(Int, get(ENV, "N", "64"))
const MS = parse.(Int, split(get(ENV, "MS", "3,5,7"), ","))
setprecision(BigFloat, PREC)
const T = BigFloat

t_start = time()
@printf("# %s on %s, %d Julia threads, %d BLAS threads, %d bits, commit %s; N = %d, MS = %s\n", SCRIPT,
        HOST, Threads.nthreads(), BLAS.get_num_threads(), PREC, COMMIT, NH, MS)

# ## Stage 1: h_N and d_N >= ||h - h_N||_{L^2}, as in example2.jl
const MW = sup(doubling_weak_bound(; T = T))
const CERTS = doubling_annulus_certificates(0.01:0.01:0.27)
th = @elapsed begin
    Q = doubling_bessel_matrix(NH; T = T)
    r = theorem_bound_fourier_strip(Q, CERTS, MW; Ms = 0:400)
end
r.best === nothing && error("no certificate and M give A < 1 and D_N > 0 at N = $NH")
const dN = r.best.dN
const hN = r.hN                                  # j = -N:N, point intervals
@printf("#   N = %d: ||h - h_N||_{L^2} <= d_N = %s (%.1f s)\n", NH, fmt_upper(Upper(sup(dN))), th)

# sum_j 2 pi |j| |h_j| >= sup |h_N'|
const twoπ = 2 * interval(T, π)
const DH = sum(twoπ * abs(j) * sqrt(real(hN[j+NH+1])^2 + imag(hN[j+NH+1])^2) for j = -NH:NH)

# int over the box X of |h_N|, by the bound in the header
function boxmass(X)
    w = interval(T, sup(diam(X)))
    c = interval(T, mid(X))
    re = sum(real(hN[j+NH+1]) * Base.cospi(2j * c) - imag(hN[j+NH+1]) * Base.sinpi(2j * c) for j = -NH:NH)
    im = sum(real(hN[j+NH+1]) * Base.sinpi(2j * c) + imag(hN[j+NH+1]) * Base.cospi(2j * c) for j = -NH:NH)
    return w * (sqrt(re^2 + im^2) + w / 2 * DH)
end

# ## Stage 2: the per-box weights W_{j,i}, as in glued_adapted_constants
D = mod1_dynamic(x -> 2x + RIM.sinpi(2x) / 10; full_branch = true)

function box_weights(D, m)
    H = SE.inverse_derivative_enclosures(D, m)
    mons = [SE.dfly_monomials(j) for j = 0:m]
    return map(H) do h
        W = fill(interval(0.0), m + 1, m + 1)
        for j = 0:m, i = 0:j
            terms = [t for t in mons[j+1] if t.i == i]
            isempty(terms) || (W[j+1, i+1] = sum(SE._monomial_on_box(h, t.n, t.coeff, t.p) for t in terms))
        end
        W
    end
end

# the boxes of inverse_derivative_enclosures, in the same order
boxes(D, nb = 1024) = [br.X[1] + (br.X[2] - br.X[1]) * interval((b - 1) / nb, b / nb)
                       for br in RIM.branches(D) for b = 1:nb]

const BX = boxes(D)
const MASS = [sup(boxmass(interval(T, inf(X), sup(X)))) for X in BX]
const WID = [sup(diam(X)) for X in BX]
@printf("#   sum of the box masses of |h_N| <= %.10g\n", sum(MASS))

function glued_AB(W, m, a)
    A = 0.0
    for i = 1:m, Wb in W
        A = max(A, sup(sum(interval(a[j]) * Wb[j+1, i+1] for j = i:m) / interval(a[i])))
    end
    S0 = [sup(sum(interval(a[j]) * Wb[j+1, 1] for j = 1:m)) for Wb in W]
    return A, maximum(S0), S0
end

function posterior(S0)
    m1 = sum(interval(T, s) * interval(T, M) for (s, M) in zip(S0, MASS))
    l2 = sqrt(sum(interval(T, s)^2 * interval(T, w) for (s, w) in zip(S0, WID)))
    return sup(m1 + l2 * dN)
end

hb(A, B) = sup(interval(T, B) / (1 - interval(T, A)))
up(x) = fmt_upper(Upper(x))

record = joinpath(OUT, "$SCRIPT.doubling.$COMMIT.$HOST.tsv")
created = open_record(record, run_header(DiffusionExperiments, SCRIPT; prec = PREC, N = NH, d_N = up(sup(dN))),
                      ["m", "grid", "Astar_sum", "A_sum", "B_sum", "hbound_sum", "Astar_glued", "A_glued",
                       "B_glued", "hbound_glued", "Astar_post", "A_post", "intS0h", "hbound_post", "t"])
done = recorded_keys(record, "m")
for m in MS
    (string(m),) in done && continue
    t = @elapsed begin
        C = SE.dfly_coefficient_matrix(D, m)
        W = box_weights(D, m)
        grid = m == 7 ? 32 : 256
        cmax = maximum(C[i+1, i+1] for i = 1:m)
        bs = (Inf,); bg = (Inf,); bp = (Inf,)
        for s = 1:grid
            Astar = cmax + (1 - cmax) * s / (grid + 1)
            a = SE._dfly_weights(C, m, Astar)
            As, Bs = SE._dfly_AB(C, m, a)
            Ag, Bg, S0 = glued_AB(W, m, a)
            I0 = posterior(S0)
            v = hb(As, Bs); v < bs[1] && (bs = (v, Astar, As, Bs))
            v = hb(Ag, Bg); v < bg[1] && (bg = (v, Astar, Ag, Bg))
            v = hb(Ag, I0); v < bp[1] && (bp = (v, Astar, Ag, I0))
        end
    end
    @printf("m = %d (%.1f s)\n", m, t)
    @printf("  sum of sups:  V_a(h) <= %s at A* = %.5f (A <= %s, B <= %s)\n", up(bs[1]), bs[2], up(bs[3]), up(bs[4]))
    @printf("  glued:        V_a(h) <= %s at A* = %.5f (A <= %s, B <= %s)\n", up(bg[1]), bg[2], up(bg[3]), up(bg[4]))
    @printf("  a posteriori: V_a(h) <= %s at A* = %.5f (A <= %s, int S_0|h| <= %s)\n", up(bp[1]), bp[2], up(bp[3]), up(bp[4]))
    append_record(record, Any[m, m == 7 ? 32 : 256, bs[2], up(bs[3]), up(bs[4]), up(bs[1]), bg[2], up(bg[3]),
                              up(bg[4]), up(bg[1]), bp[2], up(bp[3]), up(bp[4]), up(bp[1]), round(t; digits = 1)])
end
created && save_environment(record)
@printf("# wrote %s; wall clock %.1f s\n", record, time() - t_start)
