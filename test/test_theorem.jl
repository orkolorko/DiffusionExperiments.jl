# The evaluators of Theorem 4.3: each exported routine run once on an input whose
# answer is known, or against an independent computation.
using Test
using DiffusionExperiments
const DE = DiffusionExperiments
using IntervalArithmetic
using IntervalArithmetic: mid, radius
using RigorousInvariantMeasures
using GenericFFT, GenericSchur, FFTW, Symbolics

@testset "theorem evaluators" begin
    setprecision(BigFloat, 256) do
        T = BigFloat
        iv(x) = interval(T, x)

        @testset "Chebyshev product" begin
            # T_1 T_1 = (T_0 + T_2)/2, T_1 T_2 = (T_1 + T_3)/2
            p = cheb_product([iv(0), iv(1)], [iv(0), iv(1), iv(0)])
            @test all(isthin.(p))
            @test mid.(p) == T[1 // 2, 0, 1 // 2, 0]
            p = cheb_product([iv(0), iv(1)], [iv(0), iv(0), iv(1)])
            @test mid.(p) == T[0, 1 // 2, 0, 1 // 2]
        end

        @testset "multiplication by cos 2 pi x in the weighted seminorm" begin
            twopi = 2 * big(pi)
            # a = (0, ..., 0, 1): the unweighted bound of the paper's earlier version
            for m in (3, 5, 7)
                M = multiplication_bound_sobolev([zeros(m - 1); 1.0], T)
                old = max(1 + twopi^m, (1 + twopi)^m - twopi^m)
                @test inf(M) <= old <= sup(M) && radius(M) < 1e-60 * old
            end
            # a = (3, 1): c_0 = 3(2 pi) + (2 pi)^2, c_1 = 3 + 2(2 pi), c_2 = 1, and
            # C = min(c_1 + c_2, max(c_1/3, c_2/1))
            M = multiplication_bound_sobolev([3.0, 1.0], T)
            c0, c1 = 3twopi + twopi^2, 3 + 2twopi
            @test inf(M) <= max(1 + c0, min(c1 + 1, max(c1 / 3, 1))) <= sup(M)
            @test_throws ArgumentError DE.theorem_bound_fourier_sobolev(zeros(Complex{Interval{T}}, 3, 3), 0.5, 1.0, 1.0, [1.0, 2.0])
        end

        @testset "mean-zero resolvent of the zero operator" begin
            # Q = 0 on U^0: (I - Q)^{-1} = I, of norm 1 in any norm
            for d in ([iv(3)^k for k = 0:8], [k == 0 ? iv(2) : iv(1) for k = 0:8])
                r = DE.meanzero_resolvent_bound(zeros(Interval{T}, 9, 9), d, iv(0))
                @test 1 <= sup(r.R) < 1 + 1e-12
            end
        end

        @testset "Fresnel entries against quadrature" begin
            # int_0^1 e^{2 pi i k x} e^{-2 pi i j T(x)} dx, T(x) = 2.5x - 0.5x^2
            Q = lanford_noise_matrix(3, 0.0)
            f(j, k, x) = cis(2π * k * x - 2π * j * (2.5x - 0.5x^2))
            M = 20000
            for j = -3:3, k = -3:3
                xs = ((1:M) .- 0.5) ./ M
                q = sum(f(j, k, x) for x in xs) / M
                z = Q[j+4, k+4]
                @test abs(real(q) - Float64(mid(real(z)))) < 1e-6
                @test abs(imag(q) - Float64(mid(imag(z)))) < 1e-6
                @test sup(radius(real(z))) < 1e-60
            end
        end
    end

    @testset "Lanford, x^2: enclosure contains Wormell's" begin
        setprecision(BigFloat, 512) do
            T = BigFloat
            f = x -> 2 * x + 0.5 * x * (1 - x)
            G = BernsteinGeometry(3.5, mod1_dynamic(f); T = T)
            ρ = interval(T, 3.75)
            Dbig = mod1_dynamic(f; T = BigFloat)
            asm(K) = chebyshev_operator(Dbig, 3.75, K)
            cert = single_space_certificate(asm(128), G, ρ)
            @test sup(cert.α) < 0.01
            φ = [interval(T, 3) / 8, interval(T, 1) / 2, interval(T, 1) / 8]
            r = theorem_bound_chebyshev(asm(64), G, ρ, cert.Rs, φ)
            W = big"0.3601094861991606728988241868285767492416699977972288643589778658381744031036174779814027832110836467690394108480319999606647"
            @test sup(r.total) < 1e-30
            enclosure = interval(T, inf(r.σ2) - sup(r.total), sup(r.σ2) + sup(r.total))
            @test issubset_interval(interval(T, W - big"6e-124", W + big"6e-124"), enclosure)
        end
    end
end
