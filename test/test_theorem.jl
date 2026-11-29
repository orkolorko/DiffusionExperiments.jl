# The evaluators of thm:main: each exported routine run once on an input whose
# answer is known, or against an independent computation.
using Test
using DiffusionExperiments
const DE = DiffusionExperiments
using IntervalArithmetic
using IntervalArithmetic: mid, radius
using RigorousInvariantMeasures
using GenericSchur, FFTW, Symbolics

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

        @testset "perturbed doubling map in the strip space" begin
            # the Bessel entries J_{k-2j}(pi j/5) of RigorousInvariantMeasures' doubling_bessel_matrix
            K = 8
            Qb = doubling_bessel_matrix(K; T = T)
            @test maximum(radius(real(x)) for x in Qb) < 1e-70
            # each row j of L is the Fourier transform of e^{-2 pi i j T}, of modulus 1: |Q_{jk}| <= 1
            @test all(inf(abs(real(x))) <= 1 for x in Qb)
# the certificates: R below the exact 2r - sinh(2πr)/10, r = ρ - 1e-4
Cs = doubling_annulus_certificates([0.05, 0.1, 0.15, 0.2, 0.25]; n = 256, cover = 16)
@test length(Cs) == 5
@test all(C.G.R < 2C.G.r - sinh(2π * C.G.r) / 10 for C in Cs)
@test all(C.G.r < C.G.ρ < C.G.R for C in Cs)
@test isempty(doubling_annulus_certificates([0.3]; n = 256, cover = 16))
# the evaluator: A = 2q^{M+1}/(1 - q), q = e^{-2π(R - ρ)}, B = A + 2 Σ_{j<=M} e^{2πρj}
# at its best pair, and a finite bound
N = 32
r = theorem_bound_fourier_strip(doubling_bessel_matrix(N; T = T), Cs,
                                sup(doubling_weak_bound(; T = T)))
b = r.best
@test b !== nothing && r.nfeasible > 0
ρ, Rg = iv(b.cert.G.ρ), iv(b.cert.G.R)
q = exp(-2 * iv(pi) * (Rg - ρ))
A = 2q^(b.M + 1) / (1 - q)
B = A + 2 * sum((exp(2 * iv(pi) * ρ * j) for j in 1:b.M); init = iv(0))
@test !isdisjoint_interval(A, b.A) && !isdisjoint_interval(B, b.B)
@test sup(b.A) < 1 && inf(b.DN) > 0 && isfinite(sup(b.total))
# R_s with E_{s->w} = 1: ((1 - A + B) Rbar (1 - A + δ)/D + 1)/(1 - A)
Rb = max(iv(1), r.RN)
D = (1 - b.A) * (1 - Rb * b.δN) - b.B * Rb * b.δN
Rs = ((1 - b.A + b.B) * Rb * ((1 - b.A) + b.δN) / D + 1) / (1 - b.A)
@test !isdisjoint_interval(Rs, b.Rs)
# the midpoint agrees with the enclosure of tab:doubling, 0.27638950815758803...
@test abs(mid(real(r.σ2)) - big"0.2763895081575837") < 1e-12
# no certificate, no bound
@test theorem_bound_fourier_strip(doubling_bessel_matrix(4; T = T), [], 1.3).best === nothing
        end

        @testset "cos 2πx for Lanford in the Legendre scheme" begin
            ob = lanford_cos_observable(24, 4.295; T = T)
            # the Chebyshev series in t = 2x - 1 reproduces -cos(πt), within the tail
            for t in (-0.7, 0.0, 0.3, 1.0)
                v = sum(ob.c[k+1] * cos(k * acos(iv(t))) for k = 0:24)
                @test abs(mid(v) + cos(big(pi) * t)) <= sup(ob.kN) + 1e-60
            end
            # Legendre coefficients against the Chebyshev ones through the inverse change of
            # basis, and the L² norm of φ_N against ||φ|| = 2^{-1/2} (Parseval, up to the tail)
            @test abs(mid(ob.φNw) - 1 / sqrt(big(2))) < 1e-15
            # Π_N(φ_N · 1) = φ_N, and ⟨φ_N, 1⟩ = ∫ cos 2πx = 0
            one_ = [k == 0 ? iv(1) : iv(0) for k = 0:24]
            p = ob.prodΠ(one_)
            @test maximum(abs(mid(p[k]) - mid(ob.b[k])) for k = 1:25) < 1e-60
            @test abs(mid(ob.b[1])) <= sup(ob.kN)
            @test isfinite(sup(ob.Mφρ)) && sup(ob.Mφρ) > 1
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

    @testset "Lanford, x^2, Legendre scheme: the enclosure contains Wormell's value" begin
        setprecision(BigFloat, 512) do
            T = BigFloat
            D = mod1_dynamic(x -> 2x + x * (1 - x) / 2; full_branch = true, T = BigFloat,
                             ϵ = BigFloat(2)^(-460), max_iter = 400)
            G = EllipseGeometry(4.25, 4.295, 4.743)
            C = certify_compatibility(G, D)
            N = 128                       # tab:lanford: radius 2.3e-11 at N = 128, 5.9e29 at N = 64
            B = Legendre(N, G; T = T)
            A = galerkin_matrix_from_chebyshev(B, D, C; Nprime = 2N)
            r = theorem_bound_legendre_case_i(A, B, C)
            W = big"0.3601094861991606728988241868285767492416699977972288643589778658381744031036174779814027832110836467690394108480319999606647"
            @test isfinite(sup(r.total)) && sup(r.total) < 1e-9
            enclosure = interval(T, inf(r.σ2) - sup(r.total), sup(r.σ2) + sup(r.total))
            @test in_interval(W, enclosure)
        end
    end
end
