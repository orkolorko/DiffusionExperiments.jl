# Shared by the scripts that simulate orbits (batch_means.jl, birkhoff_histograms.jl,
# float_cycles.jl, correlation_bias.jl): reading the TSV files of ~/ResearchData/Diffusion_Data,
# the maps as Float64 orbits, and mu_N and the certified sigma^2 from the files the theorem
# scripts write.

using Random

function readtsv(path)
    lines = readlines(path)
    header = split(lines[1], '\t')
    rows = [split(l, '\t') for l in lines[2:end] if !isempty(l)]
    return header, rows
end
column(header, rows, name) = [r[findfirst(==(name), header)] for r in rows]

# --- Chebyshev series on [-1,1] (index k+1 holds the coefficient of T_k) --------------------

"Chebyshev coefficients of f on [-1,1] from its values at the n+1 extrema (DCT-I by direct sum)."
function chebcoeffs(f, n)
    v = [f(cospi(j / n)) for j = 0:n]
    w(j) = j == 0 || j == n ? 0.5 : 1.0
    c = [2 / n * sum(w(j) * v[j+1] * cospi(j * k / n) for j = 0:n) for k = 0:n]
    c[1] /= 2
    c[end] /= 2
    return c
end
"ell(T_k) = (1/2) int_{-1}^1 T_k = 1/(1 - k^2) for even k, 0 for odd k."
ellT(k) = iseven(k) ? 1 / (1 - k^2) : 0.0
"ell(a b) for Chebyshev series a, b."
function ell_product(a, b)
    s = 0.0
    for (i, ai) in pairs(a), (j, bj) in pairs(b)
        m, k = i - 1, j - 1
        s += ai * bj * (ellT(m + k) + ellT(abs(m - k))) / 2
    end
    return s
end

# --- the maps ----------------------------------------------------------------------------

"Lanford's map T(x) = x(5 - x)/2 mod 1 on [0,1]."
lanford(x::Float64) = (y = x * (5.0 - x) * 0.5; y >= 1.0 ? y - 1.0 : y)
lanford(x::BigFloat) = (y = x * (5 - x) / 2; y >= 1 ? y - 1 : y)

"The perturbed doubling map T(y) = 2y + sin(2 pi y)/10 mod 1."
doubling(y::Float64) = (z = 2y + sinpi(2y) / 10; z - floor(z))

"T_{3.5,1}(x) = 1 - 2|x|^3.5 on [-1,1); reduction modulo 2 to [-1,1)."
unimodal(x::Float64) = 1 - 2 * abs(x)^3.5
mod2(z::Float64) = mod(z + 1, 2.0) - 1

# --- the systems: one step, the observable, mu_N and the certified sigma^2 ----------------

"""
    system(name; host) -> (step, φ, x0, μN, σ2cert, σ2rad)

`name` is one of lanford_x2, lanford_cos, noise_xi0.1, noise_xi0.02, doubling, unimodal_xi0.1.
`step(x, rng)` is one iterate, drawing the noise from `rng`; `x0(rng)` a starting point distributed
according to Lebesgue measure; `μN` the mean of φ against the computed density h_N.
"""
function system(name; host = gethostname(),
                data = get(ENV, "DATADIR", joinpath(homedir(), "ResearchData", "Diffusion_Data")))
    function cert(file)
        h, r = readtsv(joinpath(data, file))
        Ns = parse.(Int, column(h, r, "N"))
        i = argmax(Ns)
        return Float64(parse(BigFloat, column(h, r, "sigma2_mid")[i])),
               parse(BigFloat, column(h, r, "sigma2_rad")[i])
    end
    function fourier_mean(file, sgn)        # phi = sgn * cos 2 pi y; Fourier coefficients on T
        h, r = readtsv(joinpath(data, file))
        js = parse.(Int, column(h, r, "j"))
        reh = parse.(Float64, column(h, r, "re_h"))
        c(j) = reh[findfirst(==(j), js)]
        return sgn * (c(-1) + c(1)) / 2
    end
    if name in ("lanford_x2", "lanford_cos")
        obs = name == "lanford_x2" ? :x2 : :cos
        h, r = readtsv(joinpath(data, "lanford_functions_$(obs).$host.tsv"))
        hk = parse.(Float64, column(h, r, "h_k"))          # Chebyshev in t = 2x - 1
        φk = obs == :x2 ? [3 / 8, 1 / 2, 1 / 8] : chebcoeffs(t -> -cospi(t), 64)
        φ = obs == :x2 ? (x -> x * x) : (x -> cospi(2x))
        σ2, rad = cert("lanford_theorem_$(obs).$host.tsv")
        return (step = (x, rng) -> lanford(x), φ = φ, x0 = rand, μN = ell_product(hk, φk), σ2cert = σ2,
                σ2rad = rad)
    elseif startswith(name, "noise_xi")
        ξ = parse(Float64, name[9:end])
        σ2, rad = cert("noise_theorem_xi$(ξ).$host.tsv")
        return (step = (x, rng) -> mod(lanford(x) + ξ * randn(rng), 1.0), φ = x -> cospi(2x),
                x0 = rand, μN = fourier_mean("noise_functions_xi$(ξ).$host.tsv", 1),
                σ2cert = σ2, σ2rad = rad)
    elseif name == "doubling"
        σ2, rad = cert("doubling_theorem_m7_os8.$host.tsv")
        return (step = (y, rng) -> doubling(y), φ = y -> cospi(2y), x0 = rand,
                μN = fourier_mean("doubling_functions_m7_os8.$host.tsv", 1), σ2cert = σ2, σ2rad = rad)
    elseif name == "unimodal_xi0.1"
        ξ = 0.1
        σ2, rad = cert("unimodal_noise_theorem_a3.5_b1.0_xi0.1_os8192.$host.tsv")
        # in y = (x + 1)/2, phi = cos(pi x) = -cos(2 pi y)
        return (step = (x, rng) -> mod2(unimodal(x) + ξ * randn(rng)), φ = x -> cospi(x),
                x0 = rng -> 2rand(rng) - 1,
                μN = fourier_mean("unimodal_noise_functions_a3.5_b1.0_xi0.1_os8192.$host.tsv", -1),
                σ2cert = σ2, σ2rad = rad)
    end
    error("unknown system $name")
end
