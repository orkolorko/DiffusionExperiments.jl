# # Example 11, scan figure: λ(ξ) and σ²(ξ) around the zero of the Lyapunov exponent
#
# From the records in ~/ResearchData/Diffusion_Data: the `point` rows of the newest
# `example11.lyapunov_scan` record of the host (λ at each ξ), and the rows of the `example5`
# records named in `SIGMA2` (σ² of cos 2πx at the same noise, σ = ξ). Every certified interval
# is drawn by its endpoints, the lower one a blue ∧ and the upper one a red ∨. Rows of σ² whose
# enclosure is wider than `MAXWIDTH` are left out and listed. The figure goes beside the records,
# its name carrying this script, the scan record's commit and the host.
#
#     julia --project=plots docs/literate/example11_scan_figure.jl

ENV["GKSwstype"] = "100"
using CairoMakie, CertifiedRecords, Printf

const SCRIPT = splitext(basename(@__FILE__))[1]
const HOST = get(ENV, "HOST", gethostname())
const DATA = get(ENV, "DATA", joinpath(homedir(), "ResearchData", "Diffusion_Data"))
const SIGMA2 = split(get(ENV, "SIGMA2", "example5.logistic_noise.fdac1b6.$HOST.tsv," *
                                        "example5.logistic_noise.4887d3d.$HOST.tsv"), ",")
const MAXWIDTH = parse(Float64, get(ENV, "MAXWIDTH", "0.01"))
const XI0 = 0.000840493962032          # the certified zero, example11.lyapunov_zero.1a9e5d3

scan = latest_record(DATA, "example11.lyapunov_scan"; host = HOST)
println("reading ", basename(scan))
pts = sort(filter(d -> d["stage"] == "point", last(read_record(scan))); by = d -> parse(Float64, d["xi_c"]))
commit = split(basename(scan), ".")[end-2]

ξλ = [parse(Float64, d["xi_c"]) for d in pts]
λlo = [parse(Float64, d["lambda_lo"]) for d in pts]
λhi = [parse(Float64, d["lambda_hi"]) for d in pts]

# σ²: for each σ the narrowest enclosure over the records read
best = Dict{Float64,Tuple{Float64,Float64,String}}()
for f in SIGMA2
    p = joinpath(DATA, f)
    isfile(p) || (println("missing ", f); continue)
    println("reading ", f)
    for d in last(read_record(p))
        σ, lo, hi = parse(Float64, d["sigma"]), parse(Float64, d["sigma2_lo"]), parse(Float64, d["sigma2_hi"])
        (!haskey(best, σ) || hi - lo < best[σ][2] - best[σ][1]) && (best[σ] = (lo, hi, f))
    end
end
ξs = sort([σ for σ in keys(best) if best[σ][2] - best[σ][1] <= MAXWIDTH])
for σ in sort(collect(keys(best)))
    lo, hi, f = best[σ]
    @printf("sigma2 at %-8g [%.10g, %.10g] width %.3g  %s%s\n", σ, lo, hi, hi - lo, f,
            hi - lo <= MAXWIDTH ? "" : "  (left out)")
end

fig = Figure(size = (520, 440))
ax1 = Axis(fig[1, 1]; ylabel = "λ(ξ)", xticklabelsvisible = false, xgridvisible = false,
           ygridcolor = (:black, 0.08), topspinevisible = false, rightspinevisible = false)
ax2 = Axis(fig[2, 1]; xlabel = "ξ", ylabel = "σ²(cos 2πx)", xgridvisible = false,
           ygridcolor = (:black, 0.08), topspinevisible = false, rightspinevisible = false)
linkxaxes!(ax1, ax2)
for ax in (ax1, ax2)
    vlines!(ax, [XI0]; color = (:black, 0.3), linestyle = :dash)
end
hlines!(ax1, [0.0]; color = (:black, 0.3))
scatter!(ax1, ξλ, λlo; marker = '∧', color = :blue, markersize = 11)
scatter!(ax1, ξλ, λhi; marker = '∨', color = :red, markersize = 11)
scatter!(ax2, ξs, [best[σ][1] for σ in ξs]; marker = '∧', color = :blue, markersize = 11)
scatter!(ax2, ξs, [best[σ][2] for σ in ξs]; marker = '∨', color = :red, markersize = 11)
out = joinpath(DATA, "$SCRIPT.lyapunov_sigma2.$commit.$HOST")
save(out * ".pdf", fig)
save(out * ".png", fig; px_per_unit = 2)
println("wrote ", out, ".pdf and .png")
