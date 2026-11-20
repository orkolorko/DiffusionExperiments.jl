# The record I/O and the two stages added for the drivers in docs/literate.
using Test
using DiffusionExperiments
using IntervalArithmetic
using IntervalArithmetic: mid

@testset "records and stages" begin
    @testset "fmt_upper writes an upper bound" begin
        setprecision(BigFloat, 256) do
            for x in (big"1.23456749999999999", big"9.9999995", big"3.677076e0" + big"1e-40",
                      big"1e-300" / 3)
                s = fmt_upper(interval(BigFloat, x))
                @test parse(BigFloat, s) >= x
                @test parse(BigFloat, s) <= x * (1 + big"2e-6")
            end
            @test fmt_upper(7) == "7"
        end
    end

    @testset "a record round trip" begin
        dir = mktempdir()
        f = joinpath(dir, "r.tsv")
        h = run_header("test"; a = 1)
        @test startswith(h, "# test on ")
        @test occursin("# a = 1", h)
        @test open_record(f, h, ["obs", "N", "b"])
        @test !open_record(f, h, ["obs", "N", "b"])          # an existing record is left alone
        append_record(f, Any[:x2, 64, interval(BigFloat, 2)])
        header, rows = read_record(f)
        @test length(header) == 3
        @test rows == [Dict("obs" => "x2", "N" => "64", "b" => fmt_upper(interval(BigFloat, 2)))]
    end

    @testset "chebyshev_observable" begin
        setprecision(BigFloat, 256) do
            T = BigFloat
            ρ = interval(T, 3.75)
            c, τ = chebyshev_observable(:x2, 2, ρ)
            @test iszero(sup(τ))
            # sum c_k T_k(t) at t = 2x - 1 against x^2
            for x in (0.0, 0.3, 1.0)
                t = 2x - 1
                @test isapprox(Float64(mid(c[1] + c[2] * t + c[3] * (2t^2 - 1))), x^2; atol = 1e-15)
            end
            N = 64
            c, τ = chebyshev_observable(:cos, N, ρ)
            @test sup(τ) < 1e-30
            for x in (0.0, 0.17, 0.5, 0.9)
                t = 2 * big(x) - 1
                v = sum(c[k+1] * interval(T, cos(k * acos(t))) for k = 0:N)
                @test in_interval(Base.cospi(2 * big(x)), v + interval(T, -sup(τ), sup(τ)))
            end
            @test_throws ArgumentError chebyshev_observable(:sin, N, ρ)
        end
    end
end
