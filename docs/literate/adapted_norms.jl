# # The seminorm adapted to the doubling map: Appendix `app:adapted`
#
# The coefficient matrix ``c_{j,i}`` of the perturbed doubling map
# ``T(y) = 2y + \tfrac1{10}\sin 2\pi y`` for ``m = 3, 5, 7``, and, on a grid of targets
# ``A^*`` in ``(\max_i c_{i,i}, 1)``, the certified ``A``, ``B`` of the seminorm whose
# weights are chosen for ``A^*``, with an upper bound on ``B/(1 - A)``. The figure is drawn
# by `plots/figures.jl` from the scan record.
#
#     julia --project=. -t 1 docs/literate/adapted_norms.jl
#
# The work is in functions of the package:
#
# - `doubling_coefficient_matrix`: the ``c_{j,i}``;
# - `doubling_dfly_at`: ``A``, ``B``, the weights and ``B/(1-A)`` at one target.
#
# Three modes, chosen by what is on disk:
#
# - **from scratch**: no record of this commit and machine, every ``(m, A^*)`` is run;
# - **continue**: the record exists, and only the rows it lacks are run;
# - **re-certify**: `VERIFY=1 RECORD=<scan record>` evaluates every row again at its own
#   ``m`` and ``A^*`` and checks that the recomputed upper bounds are the recorded ones.

using DiffusionExperiments
using CertifiedRecords
using Symbolics                 # the higher-order dfly is a package extension
using Printf

const SCRIPT = splitext(basename(@__FILE__))[1]
const HOST = gethostname()
const COMMIT = try readchomp(`git -C $(pkgdir(DiffusionExperiments)) rev-parse --short HEAD`) catch; "unknown" end
const OUT = get(ENV, "OUT", joinpath(homedir(), "ResearchData", "Diffusion_Data"))

# ## Parameters
#
# ``m = 3, 5, 7``. The grid has `GRID` points for ``m \le 5`` and `GRID7` for ``m = 7``,
# where one evaluation of the coefficient matrix takes minutes; the points are
# ``\max_ic_{i,i} + (1 - \max_ic_{i,i})t/(n+1)``, ``t = 1, \dots, n``, as in `dfly`.

const MLIST = parse.(Int, split(get(ENV, "MLIST", "3,5,7"), ","))
const GRID = parse(Int, get(ENV, "GRID", "256"))
const GRID7 = parse(Int, get(ENV, "GRID7", "32"))
const VERIFY = get(ENV, "VERIFY", "0") == "1"
setprecision(BigFloat, 256)

@printf("# %s on %s, %d threads, commit %s; m = %s, grid %d (%d for m = 7)\n", SCRIPT, HOST,
        Threads.nthreads(), COMMIT, join(MLIST, ","), GRID, GRID7)

# ## Stage 1: the coefficient matrices
#
# Upper bounds, written with all their digits (they are `Float64` upper endpoints).

const CMAT = Dict(m => doubling_coefficient_matrix(m) for m in MLIST)
for m in MLIST
    @printf("#   m = %d:\n", m)
    for j in 0:m
        println("#     j = $j: ", join([repr(CMAT[m][j+1, i+1]) for i in 0:j], "  "))
    end
end
targets(m) = (cmax = maximum(CMAT[m][i+1, i+1] for i in 1:m); n = m == 7 ? GRID7 : GRID;
              [cmax + (1 - cmax) * t / (n + 1) for t in 1:n])

const COLS = ["m", "A_target", "A", "B", "ratio_upper", "weights"]

if VERIFY
    # ## Re-certify
    file = ENV["RECORD"]
    rows = last(read_record(file))
    bad = 0
    for d in rows
        m, At = parse(Int, d["m"]), parse(Float64, d["A_target"])
        A, B, a, ratio = doubling_dfly_at(m, At)
        ok = repr(A) == d["A"] && repr(B) == d["B"] && fmt_upper(ratio) == d["ratio_upper"]
        ok || @printf("m = %d A* = %s: recomputed A = %s, B = %s differ from the record\n", m, d["A_target"], repr(A), repr(B))
        global bad += !ok
    end
    @printf("# %d rows re-certified, %d differ\n", length(rows), bad)
    bad == 0 || error("$bad rows of $file do not re-certify")
else
    # ## Stage 2: the scan, and the matrices on record
    cfile = joinpath(OUT, "$SCRIPT.coefficients.$COMMIT.$HOST.tsv")
    open(cfile, "w") do io
        println(io, "m\tj\ti\tc_upper")
        for m in MLIST, j in 0:m, i in 0:j
            println(io, m, '\t', j, '\t', i, '\t', repr(CMAT[m][j+1, i+1]))
        end
    end
    record = joinpath(OUT, "$SCRIPT.scan.$COMMIT.$HOST.tsv")
    created = open_record(record, run_header(DiffusionExperiments, SCRIPT; grid = GRID, grid7 = GRID7), COLS)
    done = recorded_keys(record, "m", "A_target")
    @printf("# %s %s, %d rows already on record\n", created ? "started" : "continuing",
            basename(record), length(done))
    for m in MLIST, At in targets(m)
        (string(m), repr(At)) in done && continue
        A, B, a, ratio = doubling_dfly_at(m, At)
        append_record(record, Any[m, repr(At), repr(A), repr(B), fmt_upper(ratio), join(repr.(a), ",")])
        @printf("m = %d A* = %.6f: A <= %.10g, B <= %.10g, B/(1-A) <= %s\n", m, At, A, B, fmt_upper(ratio))
        flush(stdout)
    end
    # the target `dfly` itself chooses, for comparison
    for m in MLIST
        A, B, _, a = doubling_constants(m)
        @printf("# m = %d: dfly chooses A = %.10g, B = %.10g, weights %s\n", m, A, B, join(repr.(a), ", "))
    end
    @printf("# wrote %s and %s\n", record, cfile)
end
