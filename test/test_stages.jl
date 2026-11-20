# The stages added for the drivers in docs/literate.
using Test
using DiffusionExperiments
using IntervalArithmetic
using IntervalArithmetic: mid

@testset "stages" begin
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
