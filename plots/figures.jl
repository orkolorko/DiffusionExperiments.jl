# Figures for Section 5 of the paper, from the TSV files the two scripts write in
# ~/ResearchData/Diffusion_Data. The host is part of every input name; the figures
# go to ~/Write/Diffusion/images.
#
#   HOST=nighthawk julia --project=plots plots/figures.jl

using CairoMakie, DelimitedFiles, Printf

const HOST = get(ENV, "HOST", gethostname())
const DATA = joinpath(homedir(), "ResearchData", "Diffusion_Data")
const OUT = get(ENV, "OUT", joinpath(homedir(), "Write", "Diffusion", "images"))

const C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]   # categorical slots 1-4
const MK = [:circle, :rect, :utriangle, :diamond]

function table(name)
    raw, hdr = readdlm(joinpath(DATA, "$name.$HOST.tsv"), '\t', String; header = true)
    col(c) = raw[:, findfirst(==(c), vec(hdr))]
    return col
end
log10b(s) = (x = parse(BigFloat, s); Float64(log10(x)))

set_theme!(fontsize = 11, fonts = (; regular = "TeX Gyre Pagella", bold = "TeX Gyre Pagella Bold"))

# --- radius of the enclosure against N -------------------------------------------
series = [("lanford_theorem_x2", "Lanford, x²"),
          ("lanford_theorem_cos", "Lanford, cos 2πx"),
          ("noise_theorem_xi0.02", "noise ξ = 0.02, cos 2πx"),
          ("noise_theorem_xi0.1", "noise ξ = 0.1, cos 2πx")]
fig = Figure(size = (430, 300))
ax = Axis(fig[1, 1]; xscale = log2, xlabel = "N", ylabel = "log₁₀ of the radius",
          xticks = [64, 128, 256, 512], xgridvisible = false,
          ygridcolor = (:black, 0.08), topspinevisible = false, rightspinevisible = false)
for (i, (f, lab)) in enumerate(series)
    isfile(joinpath(DATA, "$f.$HOST.tsv")) || (@warn "missing $f"; continue)
    col = table(f)
    N = parse.(Int, col("N"))
    y = log10b.(col("bound"))
    keep = N .>= 64
    lines!(ax, N[keep], y[keep]; color = C[i], linewidth = 2, label = lab)
    scatter!(ax, N[keep], y[keep]; color = C[i], marker = MK[i], markersize = 9,
             strokecolor = :white, strokewidth = 1.5, label = lab)
end
axislegend(ax; position = :lb, merge = true, framevisible = false, labelsize = 10)
save(joinpath(OUT, "bound_vs_N.pdf"), fig)

# --- h and u, observable cos 2πx --------------------------------------------------
x = range(0, 1; length = 801)
cheb(c, x) = (t = 2x - 1; θ = acos(clamp(t, -1, 1)); sum(c[k+1] * cos(k * θ) for k = 0:length(c)-1))
four(re, im, js, x) = sum(re[i] * cos(2π * js[i] * x) - im[i] * sin(2π * js[i] * x) for i in eachindex(js))

function chebfun(name)
    raw, _ = readdlm(joinpath(DATA, "$name.$HOST.tsv"), '\t', Float64; header = true)
    return raw[:, 2], raw[:, 3]
end
function fourfun(name)
    raw, _ = readdlm(joinpath(DATA, "$name.$HOST.tsv"), '\t', Float64; header = true)
    js = Int.(raw[:, 1])
    return (x -> four(raw[:, 2], raw[:, 3], js, x)), (x -> four(raw[:, 4], raw[:, 5], js, x))
end

hc, uc = chebfun("lanford_functions_cos")
curves = Any[("ξ = 0", x -> cheb(hc, x), x -> cheb(uc, x))]
for ξ in ("0.02", "0.1")
    f = "noise_functions_xi$ξ"
    isfile(joinpath(DATA, "$f.$HOST.tsv")) || continue
    h, u = fourfun(f)
    push!(curves, ("ξ = $ξ", h, u))
end

fig = Figure(size = (640, 250))
axh = Axis(fig[1, 1]; xlabel = "x", title = "invariant density h", titlealign = :left,
           titlefont = :regular, xgridvisible = false, ygridcolor = (:black, 0.08),
           topspinevisible = false, rightspinevisible = false)
axu = Axis(fig[1, 2]; xlabel = "x", title = "Poisson solution u, φ = cos 2πx", titlealign = :left,
           titlefont = :regular, xgridvisible = false, ygridcolor = (:black, 0.08),
           topspinevisible = false, rightspinevisible = false)
for (i, (lab, h, u)) in enumerate(curves)
    lines!(axh, x, h.(x); color = C[i], linewidth = 2, label = lab)
    lines!(axu, x, u.(x); color = C[i], linewidth = 2, label = lab)
end
Legend(fig[1, 3], axh; framevisible = false, labelsize = 10)
save(joinpath(OUT, "density_poisson.pdf"), fig)
println("wrote ", joinpath(OUT, "bound_vs_N.pdf"), " and density_poisson.pdf")

# --- histograms of (S_n - n mu_N)/sqrt(n) against N(0, sigma^2_cert) ----------------------
hsys = [("lanford_x2", "Lanford, φ = x²"), ("doubling", "perturbed doubling, φ = cos 2πx"),
        ("unimodal_xi0.1", "unimodal, ξ = 0.1, φ = cos πx"), ("noise_xi0.1", "Lanford, ξ = 0.1, φ = cos 2πx")]
hn = parse.(Int, split(get(ENV, "HIST_N", "10,1000,100000"), ","))
fig = Figure(size = (640, 470))
for (p, (name, lab)) in enumerate(hsys)
    f = joinpath(DATA, "birkhoff_histograms_$name.$HOST.tsv")
    isfile(f) || (@warn "missing $f"; continue)
    raw, _ = readdlm(f, '\t', Float64; header = true)
    mom, _ = readdlm(joinpath(DATA, "birkhoff_moments_$name.$HOST.tsv"), '\t', Float64; header = true)
    σ2 = mom[1, 5]
    ax = Axis(fig[(p - 1) ÷ 2 + 1, (p - 1) % 2 + 1]; title = lab, titlealign = :left, titlefont = :regular,
              titlesize = 10, xgridvisible = false, ygridcolor = (:black, 0.08),
              topspinevisible = false, rightspinevisible = false)
    for (i, n) in enumerate(hn)
        rows = raw[:, 1] .== n
        any(rows) || continue
        l, r, c = raw[rows, 2], raw[rows, 3], raw[rows, 4]
        dens = c ./ (sum(c) .* (r .- l))
        stairs!(ax, [l; r[end]], [dens; dens[end]]; step = :post, color = C[i], linewidth = 1.5,
                label = "n = $n")
    end
    z = range(-4sqrt(σ2), 4sqrt(σ2); length = 400)
    lines!(ax, z, exp.(-z .^ 2 ./ (2σ2)) ./ sqrt(2π * σ2); color = :black, linewidth = 1.2,
           linestyle = :dash, label = "N(0, σ²)")
    xlims!(ax, -4sqrt(σ2), 4sqrt(σ2))
    p == 1 && axislegend(ax; position = :lt, framevisible = false, labelsize = 9)
end
save(joinpath(OUT, "birkhoff_histograms.pdf"), fig)
println("wrote ", joinpath(OUT, "birkhoff_histograms.pdf"))
