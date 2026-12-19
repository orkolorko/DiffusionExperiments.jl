# Step 2 of the split-resolvent test with CertifiedPseudospectra's own frame and far block (run with
# the CertifiedPseudospectra project): reads the ball A of Q on j ≠ 0 written by assemble_q.jl; for
# each radius R given, helper_diagnose (uncertified) proposes ks = K = #{σ_i ≥ R} and the sweep order
# m; the frame is two_sided_frame (def:Q: Arnoldi eigendirections of modulus > R and the ks leading
# left and right Ritz singular vectors, rank-revealing QR), the far block is certified by
# certify_far_block inside certify_split (order m, target R), and resolvent_floor at z = 1 bounds
# σ_min(I - A) from below.
#     julia --project=<CertifiedPseudospectra> -t 32 split_frame.jl INFILE R ks1,ks2,...|auto
using CertifiedPseudospectra, BallArithmetic, Serialization, Printf
d = deserialize(ARGS[1])
R = parse(Float64, ARGS[2])
kss = ARGS[3] == "auto" ? [nothing] : parse.(Int, split(ARGS[3], ","))
A = BallMatrix(d.c, d.r)
op = LinOp(A)
n = size(A, 1)
@printf("xi = %g N = %d: full SVD route R_N <= %.9g in %.1f s\n", d.xi, d.N, d.RN, d.t_full)
Am = d.c
Amh = Matrix(adjoint(Am))
for ks in kss
    t = @elapsed begin
        h = helper_diagnose(op, R; ks = ks, verbose = true)
        Q, info = two_sided_frame(x -> Am * x, x -> Amh * x, n, R; ks = h.ks, T = ComplexF64)
        sc = certify_split(op, Q; compression = :none, order = h.m, target = R)
        rf = resolvent_floor(sc, 1.0)
    end
    @printf("R = %g: dim Q = %d (eig %d, ks %d), ||G22|| <= %.4g, gamma1 <= %.3e, gamma2 <= %.3e, sigma11 >= %.6g, sigma22 >= %.6g, floor %.9g (ok %s), 1/floor = %.9g; %.1f s %s\n",
            R, size(Q, 2), info.neig, info.ks, sc.gbar, rf.γ1, rf.γ2, rf.σ11, rf.σ22, rf.floor,
            rf.ok, 1 / rf.floor, t, sc.time)
    flush(stdout)
end
