# Step 2 of the split-resolvent test (run with the CertifiedPseudospectra project): reads the ball
# of Q on j ≠ 0 written by assemble_q.jl and bounds σ_min(I - Q) from below by the split
# certificate (certify_split, resolvent_floor at z = 1) with the frame of the coordinate vectors
# |j| ≤ m, for each m given; the far block is bounded by the caller (far_bound): ‖G22‖ by the norm
# of the far block of the ball and ‖A‖ by the norm of the ball, BallArithmetic's upper_bound_L2_opnorm.
#     julia --project=<CertifiedPseudospectra> -t 32 split.jl INFILE m1,m2,...
using CertifiedPseudospectra, BallArithmetic, Serialization, Printf
d = deserialize(ARGS[1])
ms = parse.(Int, split(ARGS[2], ","))
N = d.N
A = BallMatrix(d.c, d.r)
n = size(A, 1)                                     # 2N, layout j = -N..-1, 1..N
pos(j) = j < 0 ? j + N + 1 : j + N
abar = upper_bound_L2_opnorm(A)
@printf("xi = %g N = %d: full SVD route R_N <= %.9g in %.1f s (minv %.9g, Delta %.3e); ||A|| <= %.6g\n",
        d.xi, N, d.RN, d.t_full, d.minv, d.Delta, abar)
for m in ms
    low = [pos(j) for j in -m:m if j != 0]
    far = setdiff(1:n, low)
    t = @elapsed begin
        gbar = upper_bound_L2_opnorm(BallMatrix(d.c[far, far], d.r[far, far]))
        Qf = zeros(n, length(low))
        for (k, i) in enumerate(low)
            Qf[i, k] = 1.0
        end
        sc = certify_split(LinOp(A), Qf; compression = :none, far_bound = (gbar, abar))
        rf = resolvent_floor(sc, 1.0)
    end
    @printf("m = %4d: ||G22|| <= %.3e, gamma1 <= %.3e, gamma2 <= %.3e, sigma11 >= %.6g, sigma22 >= %.6g, floor %.9g (ok %s), 1/floor = %.9g; %.1f s\n",
            m, gbar, rf.γ1, rf.γ2, rf.σ11, rf.σ22, rf.floor, rf.ok, 1 / rf.floor, t)
    flush(stdout)
end
