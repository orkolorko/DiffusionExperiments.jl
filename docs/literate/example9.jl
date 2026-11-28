# # Example 9: the distribution of the Birkhoff sums
#
# Section 6 of the paper, Figure "histograms" and Table "hist-variance": the normalised Birkhoff
# sums ``(S_n - n\mu_N)/\sqrt n`` over independent Float64 orbits started at points distributed by
# Lebesgue measure, binned on ``[-5\sigma_{\mathrm{cert}}, 5\sigma_{\mathrm{cert}})``, and their
# sample mean and variance against the certified ``\sigma^2``. These are estimates.
#
#     julia --project=. -t 64 docs/literate/example9.jl
#
# Orbit ``i`` of a system starts at `x0` from `Xoshiro(SEED * 1_000_003 + i)`, which also draws
# its noise. The work is in functions of the package, each documented where it lives:
#
# - `empirical_system`: the map, the observable, ``\mu_N`` and ``\sigma^2_{\mathrm{cert}}``, read
#   from the newest records of Examples 1 to 4;
# - `normalised_birkhoff_sums`: one orbit, at every ``n`` of the list;
# - `histogram_counts`: the bins.
#
# Three modes, chosen by what is on disk:
#
# - **from scratch**: no record of this commit and machine, every system is run;
# - **continue**: the record exists, and only the systems it lacks are run;
# - **re-certify**: `VERIFY=1 RECORD=<moments file>` runs every system of a record again with
#   its own orbits, seed and ``n``, and compares the moments with the recorded ones, which they
#   must equal.

using DiffusionExperiments
using CertifiedRecords
using Printf

const SCRIPT = splitext(basename(@__FILE__))[1]
const HOST = gethostname()
const COMMIT = try readchomp(`git -C $(pkgdir(DiffusionExperiments)) rev-parse --short HEAD`) catch; "unknown" end
const OUT = get(ENV, "OUT", joinpath(homedir(), "ResearchData", "Diffusion_Data"))
const T_START = time()

# ## Parameters
#
# The values of Section 6: Lanford's map with ``x^2``, the perturbed doubling map, the unimodal
# map and Lanford's map with noise ``\xi = 1/10``; ``10^6`` orbits; ``n`` from 10 to ``10^5``;
# 200 bins.

const VERIFY = get(ENV, "VERIFY", "0") == "1"
const SYSTEMS = split(get(ENV, "SYSTEMS", "lanford_x2,doubling,unimodal_xi0.1,noise_xi0.1"), ",")
const ORBITS = parse(Int, get(ENV, "ORBITS", "1000000"))
const NLIST = parse.(Int, split(get(ENV, "NLIST", "10,100,1000,10000,100000"), ","))
const SEED = parse(Int, get(ENV, "SEED", "20261005"))
const NBINS = parse(Int, get(ENV, "NBINS", "200"))
const SRCHOST = get(ENV, "SRCHOST", HOST)
issorted(NLIST) || error("NLIST must be increasing")

@printf("# %s on %s, %d threads, commit %s\n", SCRIPT, HOST, Threads.nthreads(), COMMIT)

# ## Stage 1: the sums
#
# For one system, the matrix ``Z`` of normalised sums, one row per orbit and one column per
# ``n``.

function sums(sys, orbits, ns, seed)
    Z = Matrix{Float64}(undef, orbits, length(ns))
    t = @elapsed Threads.@threads :dynamic for i = 1:orbits
        Z[i, :] = normalised_birkhoff_sums(sys, ns, seed * 1_000_003 + i)
    end
    return Z, t
end

# ## Stage 2: moments and histograms
#
# For each ``n``: the sample mean and variance over the orbits, the number of values outside
# ``\pm5\sigma_{\mathrm{cert}}``, and the counts in each bin.

function moments(Z, k, σ)
    z = view(Z, :, k)
    m = sum(z) / length(z)
    v = sum((z .- m) .^ 2) / (length(z) - 1)
    return m, v, count(x -> !(-5σ <= x < 5σ), z)
end

const MCOLS = ["system", "n", "mean", "variance", "outside", "sigma2_cert", "orbits", "seed",
               "cert_record"]
const HCOLS = ["system", "n", "left", "right", "count"]

if VERIFY
    # ## Re-certify
    file = ENV["RECORD"]
    recrows = last(read_record(file))
    bad = let bad = 0
        for name in unique(d["system"] for d in recrows)
            mine = filter(d -> d["system"] == name, recrows)
            sys = empirical_system(name, OUT; host = SRCHOST)
            string(sys.σ2cert) == mine[1]["sigma2_cert"] ||
                error("$name: the records in $OUT give sigma2_cert = $(sys.σ2cert), the run had $(mine[1]["sigma2_cert"])")
            ns = [parse(Int, d["n"]) for d in mine]
            Z, _ = sums(sys, parse(Int, mine[1]["orbits"]), ns, parse(Int, mine[1]["seed"]))
            for (k, d) in enumerate(mine)
                m, v, out = moments(Z, k, sqrt(sys.σ2cert))
                ok = (string(m), string(v), string(out)) == (d["mean"], d["variance"], d["outside"])
                @printf("%-14s n = %6d: variance %.6f (cert %.6f) %s\n", name, ns[k], v, sys.σ2cert,
                        ok ? "as recorded" : "DIFFERS from the record")
                bad += !ok
            end
        end
        bad
    end
    @printf("# %d rows re-run, %d differ\n", length(recrows), bad)
    bad == 0 || error("$bad rows of $file do not reproduce")
else
    mfile = joinpath(OUT, "$SCRIPT.moments.$COMMIT.$HOST.tsv")
    hfile = joinpath(OUT, "$SCRIPT.histograms.$COMMIT.$HOST.tsv")
    header = run_header(DiffusionExperiments, SCRIPT; orbits = ORBITS, seed = SEED, nbins = NBINS,
                        srchost = SRCHOST)
    created = open_record(mfile, header, MCOLS)
    open_record(hfile, header, HCOLS)
    done = recorded_keys(mfile, "system")
    @printf("# %s %s, %d systems already on record\n", created ? "started" : "continuing",
            basename(mfile), length(done))
    for name in SYSTEMS
        (name,) ∈ done && continue
        sys = empirical_system(name, OUT; host = SRCHOST)
        σ = sqrt(sys.σ2cert)
        @printf("%s: mu_N = %.15g, sigma^2_cert = %.15g; %d orbits, n up to %d\n", name, sys.μN,
                sys.σ2cert, ORBITS, NLIST[end])
        Z, t = sums(sys, ORBITS, NLIST, SEED)
        edges = range(-5σ, 5σ; length = NBINS + 1)
        for (k, n) in enumerate(NLIST)
            counts = histogram_counts(view(Z, :, k), -5σ, 5σ, NBINS)
            for b = 1:NBINS
                append_record(hfile, Any[name, n, edges[b], edges[b+1], counts[b]])
            end
            m, v, out = moments(Z, k, σ)
            @printf("   n = %6d: mean %+.4e, variance %.6f (cert %.6f), outside +-5 sigma: %d\n", n, m,
                    v, sys.σ2cert, out)
            append_record(mfile, Any[name, n, m, v, out, sys.σ2cert, ORBITS, SEED,
                                     basename(sys.files[1])])
        end
        @printf("   %.1f s\n", t)
    end
    # the Manifest of the run beside its record, and the numbers the paper quotes from it
    save_environment(mfile)
    @printf("# summary %s\n", basename(write_summary(mfile, ["system", "n"], ["mean" => "exact", "variance" => "exact", "outside" => "count", "sigma2_cert" => "exact", "orbits" => "count"]; script = SCRIPT)))

    @printf("# wrote %s and %s\n", mfile, hfile)
end
@printf("# wall time %.1f s\n", time() - T_START)
