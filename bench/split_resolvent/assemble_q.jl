# Step 1 of the split-resolvent test (run with the DiffusionExperiments project): at one ξ, the
# noisy Galerkin matrix Q at N from the cached BigFloat K = 4096 matrix of example5.jl; times
# RIM's _fourier_resolvent (verified SVD of the whole I - Q on j ≠ 0, then the Banach step), and
# writes the ball of Q on j ≠ 0 (midpoints, radii) for step 2 (split.jl, CertifiedPseudospectra).
#     julia --project=. -t 32 bench/split_resolvent/assemble_q.jl XI N OUTFILE
using DiffusionExperiments, RigorousInvariantMeasures, BallArithmetic, Serialization, Printf
using IntervalArithmetic: IntervalArithmetic
ξ, N, out = parse(Float64, ARGS[1]), parse(Int, ARGS[2]), ARGS[3]
cache = joinpath(homedir(), "ResearchData", "Diffusion_Data",
                 "example5.galerkin_T_a2.0_b0.915_K4096_os64_R12_bits128.$(gethostname()).jls")
P = deserialize(cache).P
Q = galerkin_noise_matrix(P, ξ, N; T = Float64)
t = @elapsed RN, Rbar, minv, Δ = RigorousInvariantMeasures._fourier_resolvent(Q)
@printf("xi = %g N = %d: _fourier_resolvent %.1f s, minv = %.9g, Delta = %.3e, R_N <= %.9g\n",
        ξ, N, t, minv, IntervalArithmetic.sup(Δ), IntervalArithmetic.sup(RN))
keep = [i for i = 1:size(Q, 1) if i != N + 1]
B = BallMatrix(Q[keep, keep])
serialize(out, (xi = ξ, N = N, c = Matrix(mid(B)), r = Matrix(rad(B)), t_full = t,
                RN = IntervalArithmetic.sup(RN), minv = minv, Delta = IntervalArithmetic.sup(Δ)))
