import Pkg
Pkg.activate("/home/isaia/Dropbox/Lavoro/Collaborators/Lirio-LopezVereau-Nisoli/Notebooks/Diffusion_Coefficient")
using RigorousInvariantMeasures, IntervalArithmetic, FFTW, LinearAlgebra
const RIM = RigorousInvariantMeasures
const EXT = Base.get_extension(RigorousInvariantMeasures, :FFTWExt)
const interval_fft = EXT.interval_fft

D = mod1_dynamic(x -> 2 * x + 0.5 * x * (1 - x))

# ---- Fast assembler -------------------------------------------------------
# Key facts exploited:
#  (1) ϕ_m(x) = exp(2πi m x) = z^m with z = exp(2πi x): one transcendental per
#      dual point instead of one per (basis function, dual point) pair.
#      Powers are built by binary exponentiation from a table of z^(2^p) so the
#      interval radius grows by ~log2(k) ulps, not k ulps.
#  (2) The weight 1/|T'(x)| is real, so the dual vector for frequency -m is the
#      elementwise conjugate of the one for +m.  Only m = 0..k is computed.
function assemble_fast(B::FourierAnalytic, D; ϵ = 0.0, max_iter = 100)
    n = length(B)
    k = (n - 1) ÷ 2
    npts = length(B.p)

    cd = RIM.Dual(B, D; ϵ, max_iter)
    x, labels, xp = cd.x, cd.xlabel, cd.xp
    nd = length(x)

    twopi_i = 2 * interval(pi) * im

    # z_j = exp(2πi x_j), weight c_j = 1/|T'(x_j)|
    z = Vector{Complex{Interval{Float64}}}(undef, nd)
    c = Vector{Complex{Interval{Float64}}}(undef, nd)
    @inbounds for j = 1:nd
        z[j] = exp(twopi_i * x[j])
        c[j] = complex(interval(1.0), interval(0.0)) / abs(xp[j])
    end

    # table of z^(2^p)
    nbits = k == 0 ? 1 : (floor(Int, log2(k)) + 1)
    pow2 = Matrix{Complex{Interval{Float64}}}(undef, nd, nbits)
    @inbounds for j = 1:nd
        pow2[j, 1] = z[j]
    end
    # Build the table by direct exp rather than repeated squaring: 11 extra
    # transcendentals per point is negligible, and it keeps each factor at
    # ~1 ulp instead of compounding the squaring error.
    @inbounds for p = 2:nbits
        s = interval(2.0^(p - 1))
        for j = 1:nd
            pow2[j, p] = exp(twopi_i * s * x[j])
        end
    end

    M = zeros(Complex{Interval{Float64}}, (n, n))
    w = Vector{Complex{Interval{Float64}}}(undef, npts)
    acc = Vector{Complex{Interval{Float64}}}(undef, nd)

    for m = 0:k
        # acc_j = c_j * z_j^m  via binary exponentiation
        @inbounds for j = 1:nd
            acc[j] = c[j]
        end
        mm = m
        p = 1
        while mm > 0
            if isodd(mm)
                @inbounds for j = 1:nd
                    acc[j] = acc[j] * pow2[j, p]
                end
            end
            mm >>= 1
            p += 1
        end

        fill!(w, complex(interval(0.0), interval(0.0)))
        @inbounds for j = 1:nd
            v = acc[j]
            if !isempty_interval(real(v)) && !isempty_interval(imag(v))
                w[labels[j]] += v
            end
        end

        F = interval_fft(w)
        M[:, m+1] = [F[1:k+1]; F[end-k+1:end]]

        if m > 0                       # frequency -m: conjugate of +m
            Fc = interval_fft(conj.(w))
            M[:, n-m+1] = [Fc[1:k+1]; Fc[end-k+1:end]]
        end
    end
    return M
end

# ---- validation against the current assembler -----------------------------
function check(k, npts)
    B = FourierAnalytic(k, npts, W{3,1})
    t_ref = @elapsed Mref = RIM.assemble(B, D; ϵ = 1e-14, max_iter = 100)
    t_new = @elapsed Mnew = assemble_fast(B, D; ϵ = 1e-14, max_iter = 100)

    contained = all(issubset_interval(real(Mref[i]), real(Mnew[i])) &&
                    issubset_interval(imag(Mref[i]), imag(Mnew[i]))
                    for i in eachindex(Mref))
    overlap = all(!isempty_interval(intersect_interval(real(Mref[i]), real(Mnew[i]))) &&
                  !isempty_interval(intersect_interval(imag(Mref[i]), imag(Mnew[i])))
                  for i in eachindex(Mref))
    maxrad_ref = maximum(max(radius(real(z)), radius(imag(z))) for z in Mref)
    maxrad_new = maximum(max(radius(real(z)), radius(imag(z))) for z in Mnew)
    maxmiddiff = maximum(abs(complex(mid(real(a)), mid(imag(a))) -
                             complex(mid(real(b)), mid(imag(b))))
                         for (a, b) in zip(Mref, Mnew))
    println("k=$k npts=$npts  t_ref=$(round(t_ref,digits=3))s t_new=$(round(t_new,digits=3))s " *
            "speedup=$(round(t_ref/t_new,digits=1))x  overlap=$overlap ref⊆new=$contained " *
            "maxrad_ref=$maxrad_ref maxrad_new=$maxrad_new maxmiddiff=$maxmiddiff")
    flush(stdout)
end

check(16, 128)   # warmup + correctness
check(64, 1024)
check(128, 2048)
check(256, 4096)

# ---- full notebook size, fast assembler only ------------------------------
B_full = FourierAnalytic(1024, 16384, W{3,1})
GC.gc()
t = @elapsed Mfull = assemble_fast(B_full, D; ϵ = 1e-14, max_iter = 100)
println("FULL k=1024 npts=16384: t_new = $(round(t,digits=2)) s, size=$(size(Mfull)), " *
        "maxrad=$(maximum(max(radius(real(z)),radius(imag(z))) for z in Mfull))")
