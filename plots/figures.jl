# Figures for Sections 1, 5 and 6 of the paper, from the records that examples 1, 3 and 9
# (docs/literate) write in ~/ResearchData/Diffusion_Data: for each, the newest record of the
# host, whose name is printed. The figures go to ~/Write/Diffusion/images.
#
#   HOST=nighthawk julia --project=plots plots/figures.jl

using CairoMakie, CertifiedRecords, Printf

const HOST = get(ENV, "HOST", gethostname())
const DATA = get(ENV, "DATA", joinpath(homedir(), "ResearchData", "Diffusion_Data"))
const OUT = get(ENV, "OUT", joinpath(homedir(), "Write", "Diffusion", "images"))

const C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]   # categorical slots 1-4
const MK = [:circle, :rect, :utriangle, :diamond]

# the rows of the newest record `prefix` of HOST that satisfy `keep`, and its name
function rows(prefix, keep = d -> true)
    f = latest_record(DATA, prefix; host = HOST)
    println("reading ", basename(f))
    return filter(keep, last(read_record(f)))
end
log10b(s) = (x = parse(BigFloat, s); Float64(log10(x)))

set_theme!(fontsize = 11, fonts = (; regular = "TeX Gyre Pagella", bold = "TeX Gyre Pagella Bold"))

# --- radius of the enclosure against N -------------------------------------------
series = [(("example1.lanford", d -> d["obs"] == "x2"), "Lanford, x²"),
          (("example1.lanford", d -> d["obs"] == "cos"), "Lanford, cos 2πx"),
          (("example3.lanford_noise", d -> d["xi"] == "0.02"), "noise ξ = 0.02, cos 2πx"),
          (("example3.lanford_noise", d -> d["xi"] == "0.1"), "noise ξ = 0.1, cos 2πx")]
fig = Figure(size = (430, 300))
ax = Axis(fig[1, 1]; xscale = log2, xlabel = "N", ylabel = "log₁₀ of the radius",
          xticks = [64, 128, 256, 512], xgridvisible = false,
          ygridcolor = (:black, 0.08), topspinevisible = false, rightspinevisible = false)
for (i, (f, lab)) in enumerate(series)
    rs = rows(f...)
    isempty(rs) && (@warn "no rows for $lab"; continue)
    N = [parse(Int, d["N"]) for d in rs]
    y = [log10b(d["bound"]) for d in rs]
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

col(rs, c) = [parse(Float64, d[c]) for d in rs]
chebfun(prefix) = (rs = rows(prefix); (col(rs, "h_k"), col(rs, "u_k")))
function fourfun(prefix)
    rs = rows(prefix)
    js = [parse(Int, d["j"]) for d in rs]
    reh, imh, reu, imu = col(rs, "re_h"), col(rs, "im_h"), col(rs, "re_u"), col(rs, "im_u")
    return (x -> four(reh, imh, js, x)), (x -> four(reu, imu, js, x))
end

hc, uc = chebfun("example1.functions_cos")
curves = Any[("ξ = 0", x -> cheb(hc, x), x -> cheb(uc, x))]
for ξ in ("0.02", "0.1")
    h, u = try fourfun("example3.functions_xi$ξ") catch e; (@warn sprint(showerror, e); continue) end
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
hist = rows("example9.histograms")
mom = rows("example9.moments")
for (p, (name, lab)) in enumerate(hsys)
    hs = filter(d -> d["system"] == name, hist)
    isempty(hs) && (@warn "no histogram for $name"; continue)
    raw = hcat(col(hs, "n"), col(hs, "left"), col(hs, "right"), col(hs, "count"))
    σ2 = parse(Float64, first(d["sigma2_cert"] for d in mom if d["system"] == name))
    local ax = Axis(fig[(p - 1) ÷ 2 + 1, (p - 1) % 2 + 1]; title = lab, titlealign = :left, titlefont = :regular,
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

# --- Appendix app:adapted: B/(1 - A) against the target A* -------------------------
# From the newest record of docs/literate/adapted_norms.jl: for each m, the certified upper
# bound on B/(1 - A) at each target, and the target at which it is least, marked.
scan = rows("adapted_norms.scan")
fig = Figure(size = (430, 300))
ax = Axis(fig[1, 1]; xlabel = "A*", ylabel = "log₁₀ of B/(1 − A)", xgridvisible = false,
          ygridcolor = (:black, 0.08), topspinevisible = false, rightspinevisible = false)
for (i, m) in enumerate(sort(unique(parse.(Int, getindex.(scan, "m")))))
    sm = filter(d -> parse(Int, d["m"]) == m, scan)
    At = [parse(Float64, d["A_target"]) for d in sm]
    y = [log10b(d["ratio_upper"]) for d in sm]
    o = sortperm(At)
    lines!(ax, At[o], y[o]; color = C[i], linewidth = 2, label = "m = $m")
    k = argmin(y)
    scatter!(ax, [At[k]], [y[k]]; color = C[i], marker = MK[i], markersize = 9,
             strokecolor = :white, strokewidth = 1.5, label = "m = $m")
end
axislegend(ax; position = :lt, merge = true, framevisible = false, labelsize = 10)
save(joinpath(OUT, "adapted_norm_scan.pdf"), fig)
println("wrote ", joinpath(OUT, "adapted_norm_scan.pdf"))
