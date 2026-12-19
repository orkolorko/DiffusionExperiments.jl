# # Figures
#
# The figures of sec:intro, sec:examples and sec:empirical of the paper, from the records that examples 1, 3, 5 and 9
# write in ~/ResearchData/Diffusion_Data: for each, the newest record of the host, whose name
# is printed. The figures go to ~/Write/Diffusion/images; the environment is `plots`, which
# has CairoMakie.
#
#     HOST=nighthawk julia --project=plots docs/literate/figures.jl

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
series = [(() -> rows("example1.lanford", d -> d["obs"] == "x2"), "Lanford, x²"),
          (() -> rows("example1.lanford", d -> d["obs"] == "cos"), "Lanford, cos 2πx"),
          (() -> rows("example3.lanford_noise", d -> d["xi"] == "0.02"), "noise ξ = 0.02, cos 2πx"),
          (() -> rows("example3.lanford_noise", d -> d["xi"] == "0.1"), "noise ξ = 0.1, cos 2πx")]
fig = Figure(size = (430, 300))
ax = Axis(fig[1, 1]; xscale = log2, xlabel = "N", ylabel = "log₁₀ of the radius",
          xticks = [64, 128, 256, 512], xgridvisible = false,
          ygridcolor = (:black, 0.08), topspinevisible = false, rightspinevisible = false)
for (i, (f, lab)) in enumerate(series)
    rs = f()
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
# Σ_k c_k (2k+1)^{1/2} P_k(2x - 1), the orthonormal Legendre series, by the three-term recurrence
function legendre_sum(c, x)
    t = 2x - 1
    p0, p1 = 1.0, t
    s = c[1] + (length(c) > 1 ? c[2] * sqrt(3) * p1 : 0.0)
    for k = 1:length(c)-2
        p0, p1 = p1, ((2k + 1) * t * p1 - k * p0) / (k + 1)
        s += c[k+2] * sqrt(2k + 3) * p1
    end
    return s
end
four(re, im, js, x) = sum(re[i] * cos(2π * js[i] * x) - im[i] * sin(2π * js[i] * x) for i in eachindex(js))

col(rs, c) = [parse(Float64, d[c]) for d in rs]
legfun(prefix) = (rs = rows(prefix); (col(rs, "h_k"), col(rs, "u_k")))
function fourfun(prefix)
    rs = rows(prefix)
    js = [parse(Int, d["j"]) for d in rs]
    reh, imh, reu, imu = col(rs, "re_h"), col(rs, "im_h"), col(rs, "re_u"), col(rs, "im_u")
    return (x -> four(reh, imh, js, x)), (x -> four(reu, imu, js, x))
end

hc, uc = legfun("example1.functions_cos")
curves = Any[("ξ = 0", x -> legendre_sum(hc, x), x -> legendre_sum(uc, x))]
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

# --- sigma^2 of the logistic map with noise, against the noise ----------------------------
#
# For each noise level, the certified enclosure [sigma2_lo, sigma2_hi] at the N with the smallest
# bound, read from its decimals; the lower end marked by a blue caret ∧ and the upper end by a red
# caret ∨, as in Figure 4 of the noise-induced order paper (Galatolo, Monge, Nisoli 2020). Nothing
# joins the points. The enclosures are those of the record of example 5 of LOGISTIC_COMMIT (default
# ee36b2b, K = 512, the published one: the newest record of the prefix is no longer it, since the
# K = 4096 runs of 2026-12-17/19 write records of the same prefix) in [0.005, 0.2], replaced or
# completed, down to XI_MIN (default 0.005), by those of the records of the prefixes in
# EXTRA_PREFIXES (comma-separated, default none; later entries and, within a prefix, newer
# records replace earlier ones). Left, the
# whole range on a log axis; right, the noise levels in ZOOM = "lo,hi" (default XI_MIN,0.015) on a
# linear axis.
const LOGISTIC_COMMIT = get(ENV, "LOGISTIC_COMMIT", "ee36b2b")
const XI_MIN = parse(Float64, get(ENV, "XI_MIN", "0.005"))
const EXTRA_PREFIXES = filter(!isempty, split(get(ENV, "EXTRA_PREFIXES", ""), ","))
const ZOOM = parse.(Float64, split(get(ENV, "ZOOM", "$XI_MIN,0.015"), ","))
lfile = joinpath(DATA, "example5.logistic_noise.$LOGISTIC_COMMIT.$HOST.tsv")
println("reading ", basename(lfile))
# per noise level, the row with the smallest bound
function best_rows(rs, keep)
    b = Dict{Float64,Dict{String,String}}()
    for d in rs
        σ = parse(Float64, d["sigma"])
        keep(σ) || continue
        (!haskey(b, σ) || parse(BigFloat, d["bound"]) < parse(BigFloat, b[σ]["bound"])) && (b[σ] = d)
    end
    return b
end
enclosure(b, σs) = ([Float64(parse(BigFloat, b[σ]["sigma2_lo"]), RoundDown) for σ in σs],
                    [Float64(parse(BigFloat, b[σ]["sigma2_hi"]), RoundUp) for σ in σs])
lbest = best_rows(last(read_record(lfile)), σ -> 0.005 <= σ <= 0.2)
lsrc = Dict(σ => basename(lfile) for σ in keys(lbest))
# an entry of EXTRA_PREFIXES ending in .tsv is one record of DATA, taken as it stands
for prefix in EXTRA_PREFIXES, f in (endswith(prefix, ".tsv") ? [joinpath(DATA, prefix)] :
                                    records(DATA, prefix; host = HOST))   # oldest first: newer replace
    println("reading ", basename(f))
    for (σ, d) in best_rows(last(read_record(f)), σ -> XI_MIN <= σ <= 0.2)
        lbest[σ] = d
        lsrc[σ] = basename(f)
    end
end
σs = sort(collect(keys(lbest)))
lo, hi = enclosure(lbest, σs)
for f in unique(values(lsrc))
    @printf("logistic: %d noise levels from %s\n", count(==(f), values(lsrc)), f)
end
@printf("logistic: %d noise levels, largest radius %.3g at sigma = %g\n", length(σs),
        maximum((hi .- lo) ./ 2), σs[argmax(hi .- lo)])
fig = Figure(size = (640, 260))
ax = Axis(fig[1, 1]; xscale = log10, xlabel = "ξ", ylabel = "σ²(cos 2πx)",
          xticks = filter(>=(XI_MIN), [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]),
          xgridvisible = false,
          ygridcolor = (:black, 0.08), topspinevisible = false, rightspinevisible = false)
const BLUE, RED = "#2a78d6", "#d03030"
# carets, as in Figure 4 of Galatolo, Monge and Nisoli (2020): the tip of each caret is the bound,
# ∧ below the lower end and ∨ above the upper end, so that the enclosure lies between the tips. The
# markers are chevrons whose tip is the origin of the marker, which Makie places at the data point.
const CARET_UP = BezierPath([MoveTo(Point2f(0, 0)), LineTo(Point2f(0.5, -1)), LineTo(Point2f(0.36, -1)),
                             LineTo(Point2f(0, -0.28)), LineTo(Point2f(-0.36, -1)), LineTo(Point2f(-0.5, -1)),
                             ClosePath()])
const CARET_DOWN = BezierPath([MoveTo(Point2f(0, 0)), LineTo(Point2f(0.5, 1)), LineTo(Point2f(0.36, 1)),
                               LineTo(Point2f(0, 0.28)), LineTo(Point2f(-0.36, 1)), LineTo(Point2f(-0.5, 1)),
                               ClosePath()])
bounds!(a, x, l, h, ms) = (scatter!(a, x, l; marker = CARET_UP, color = BLUE, markersize = ms);
                           scatter!(a, x, h; marker = CARET_DOWN, color = RED, markersize = ms))
bounds!(ax, σs, lo, hi, 6)
z = ZOOM[1] .<= σs .<= ZOOM[2]
@printf("logistic, zoom: %d noise levels in [%g, %g], largest radius %.3g\n", count(z), ZOOM...,
        maximum((hi[z] .- lo[z]) ./ 2))
axz = Axis(fig[1, 2]; xlabel = "ξ", xgridvisible = false,
           ygridcolor = (:black, 0.08), topspinevisible = false, rightspinevisible = false)
bounds!(axz, σs[z], lo[z], hi[z], 7)
# the zero of the Lyapunov exponent of the noisy logistic map, certified unique in [N_lo, N_hi] by
# example 11 (the `certify` row of the record of LYAPUNOV_COMMIT, default 1a9e5d3, K = 2048), drawn
# as a transparent band of that width with its two edges, on each panel whose range contains it
const LYAPUNOV_COMMIT = get(ENV, "LYAPUNOV_COMMIT", "1a9e5d3")
yfile = joinpath(DATA, "example11.lyapunov_zero.$LYAPUNOV_COMMIT.$HOST.tsv")
println("reading ", basename(yfile))
yrow = only(filter(d -> d["stage"] == "certify" && d["unique"] == "true", last(read_record(yfile))))
ξlo = Float64(parse(BigFloat, yrow["N_lo"]), RoundDown)
ξhi = Float64(parse(BigFloat, yrow["N_hi"]), RoundUp)
@printf("Lyapunov zero: unique in [%.12g, %.12g], width %.3g\n", ξlo, ξhi, ξhi - ξlo)
const ZCOL = "#7a3fb0"
for (a, l) in ((ax, XI_MIN), (axz, ZOOM[1]))
    ξlo >= l || continue
    vspan!(a, ξlo, ξhi; color = (ZCOL, 0.25))
    vlines!(a, [ξlo, ξhi]; color = (ZCOL, 0.5), linewidth = 0.75)
end
save(joinpath(OUT, "sigma2_vs_noise.pdf"), fig)
println("wrote ", joinpath(OUT, "sigma2_vs_noise.pdf"))

# --- mean of cos 2πx against the noise level, logistic map ---------------------------------
# The same rows as the figure above. The record holds mu_N as the midpoint, to the last bit, of the
# real part of the interval (h_N(-1) + h_N(1))/2, whose two summands are Float64 points (h_N is a
# point vector), so the midpoint is within 2 eps(mu_N) of that number; and |mu - mu_N| <= c_N =
# ||phi|| d_N = d_N/sqrt(2) by thm:main, with d_N recorded as an upper bound. The enclosure
# mu_N -+ (c_N + 2 eps(mu_N)) is formed with nextfloat/prevfloat after each rounded operation.
function mean_enclosure(d)
    μ = parse(Float64, d["mu_N"])
    cN = nextfloat(nextfloat(sqrt(0.5)) * parse(Float64, d["d_N"]))
    r = nextfloat(cN + 2eps(μ))
    return prevfloat(μ - r), nextfloat(μ + r)
end
mlo = [mean_enclosure(lbest[σ])[1] for σ in σs]
mhi = [mean_enclosure(lbest[σ])[2] for σ in σs]
@printf("logistic, mean: largest radius %.3g at sigma = %g\n", maximum((mhi .- mlo) ./ 2),
        σs[argmax(mhi .- mlo)])
fig = Figure(size = (640, 260))
axm = Axis(fig[1, 1]; xscale = log10, xlabel = "ξ", ylabel = rich("∫ cos 2πx dμ", subscript("ξ")),
           xticks = filter(>=(XI_MIN), [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]),
           xgridvisible = false,
           ygridcolor = (:black, 0.08), topspinevisible = false, rightspinevisible = false)
bounds!(axm, σs, mlo, mhi, 6)
axmz = Axis(fig[1, 2]; xlabel = "ξ", xgridvisible = false,
            ygridcolor = (:black, 0.08), topspinevisible = false, rightspinevisible = false)
bounds!(axmz, σs[z], mlo[z], mhi[z], 7)
for (a, l) in ((axm, XI_MIN), (axmz, ZOOM[1]))
    ξlo >= l || continue
    vspan!(a, ξlo, ξhi; color = (ZCOL, 0.25))
    vlines!(a, [ξlo, ξhi]; color = (ZCOL, 0.5), linewidth = 0.75)
end
save(joinpath(OUT, "mean_vs_noise.pdf"), fig)
println("wrote ", joinpath(OUT, "mean_vs_noise.pdf"))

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
