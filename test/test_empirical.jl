# The stages of examples 2 to 10 that are not covered by test_theorem.jl: the maps of
# Systems.jl and the estimators of Empirical.jl, on inputs whose answer is known.

using DiffusionExperiments
using IntervalArithmetic: interval, inf, sup, in_interval
using Test

@testset "doubling map" begin
    s = interval(BigFloat, 1 // 10)
    ψ = doubling_strip(s)
    @test in_interval(big"0.2" + sinh(big(π) / 5) / 10, ψ)
    @test in_interval(2 * big"0.25" + Base.sinpi(big"0.5") / 10, doubling_map(interval(BigFloat, 1 // 4)))
    @test doubling_step(0.25) == 0.6
end

@testset "deterministic matrix and its cache" begin
    f = tempname() * ".jls"
    P, how = deterministic_matrix(2, 0.915, 4; oversample = 8, cache = f)
    @test occursin("written to", how) && isfile(f)
    P2, how2 = deterministic_matrix(2, 0.915, 4; oversample = 8, cache = f)
    @test occursin("read from", how2) && P2.c == P.c && P2.r == P.r
    _, how3 = deterministic_matrix(2, 0.915, 4; oversample = 16, cache = f)
    @test occursin("written to", how3)                     # another sampling: rebuilt
    Q = unimodal_noise_matrix(2, 0.915, 0.1, 4; oversample = 8, T = Float64)
    @test size(Q) == (9, 9)
end

@testset "Chebyshev series" begin
    c = chebcoeffs(x -> x^2, 8)                            # x^2 = (T_0 + T_2)/2
    @test c[1] ≈ 0.5 && c[3] ≈ 0.5 && maximum(abs, c[[2; 4:end]]) < 1e-15
    cb = chebcoeffs(x -> x^2, 8; T = BigFloat)
    @test eltype(cb) == BigFloat && abs(cb[3] - big"0.5") < big"1e-70"
    @test ell_product([1.0], [1.0]) == 1                   # ell(T_0 T_0) = 1
    @test ell_product([0.0, 1.0], [0.0, 1.0]) ≈ 1 / 3      # ell(T_1^2) = (ell(T_2) + 1)/2
end

@testset "certified sigma^2 from a record" begin
    lo1, hi1 = big"0.25", big"0.75"
    lo2, hi2 = BigFloat("0.4999"; precision = 300), BigFloat("0.5003"; precision = 300)
    row(lo, hi) = Dict("sigma2_lo" => string(lo), "sigma2_hi" => string(hi),
                       "lo_bits" => string(precision(lo)), "hi_bits" => string(precision(hi)), "id" => "$lo")
    c = certified_sigma2([row(lo1, hi1), row(lo2, hi2)])
    @test c.row["id"] == "$lo2"
    @test c.centre == (lo2 + hi2) / 2 && c.rad == (hi2 - lo2) / 2 && c.mid == Float64(c.centre)
end

@testset "batch means" begin
    sys = (step = (x, rng) -> mod(x + 0.25, 1.0), φ = x -> x, x0 = rand, μN = 0.0)
    a = batch_orbit(sys, Float64, 7, [10, 100], 1000, 5)
    @test a == batch_orbit(sys, Float64, 7, [10, 100], 1000, 5)
    @test a[1] == [100, 10]
    e = batch_means_estimate(10, 4, 2.0, 3.0, 1.0)
    @test e.est_mu == 7.5 && e.est_grand == 10 * (3 - 1) / 3
    @test e.sd == sqrt(0.5) && e.Z_mu == 6.5 / sqrt(0.5)
end

@testset "Birkhoff sums and histograms" begin
    sys = (step = (x, rng) -> x, φ = x -> 1.0, x0 = rng -> 0.0, μN = 1.0)
    @test normalised_birkhoff_sums(sys, [1, 4, 9], 1) == [0.0, 0.0, 0.0]
    @test histogram_counts([-1.0, -0.5, 0.0, 0.49, 0.5, 2.0], -1.0, 1.0, 4) == [1, 1, 2, 1]
end

@testset "Brent's cycle detection" begin
    @test brent_cycle(x -> mod(x + 1, 5), 0, 100) == (0, 5)
    @test brent_cycle(x -> x < 3 ? x + 1 : 3, 0, 100) == (3, 1)
    @test brent_cycle(x -> x + 1, 0, 50) == (-1, -1)
end

@testset "correlations and the expected estimator" begin
    op = (Q = fill(0.5, 1, 1), h = [1.0], mulφ = v -> 2v, ellφ = v -> v[1])
    C, μ = correlations(op)
    @test μ == 1 && C[1] == 1 && C[2] == 0.5 && C[3] == 0.25
    @test abs(C[end]) < 1e-30 && abs(C[end-20]) >= 1e-30
    @test expected_batch_mean([1.0, 0.5], 2.0, 1) == 1.0
    @test expected_batch_mean([1.0, 0.5], 2.0, 2) == 1.5
end

@testset "random logistic map" begin
    a = logistic_orbit(3.83, 1e-3, "uniform", [10, 100], 1000, 100, 3)
    @test a == logistic_orbit(3.83, 1e-3, "uniform", [10, 100], 1000, 100, 3)
    @test a[1] == [100, 10]
    @test_throws ErrorException logistic_orbit(3.83, 0.5, "uniform", [10], 1000, 0, 3)
end
