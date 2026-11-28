module DiffusionExperiments

using LinearAlgebra
using IntervalArithmetic
using IntervalArithmetic: mid, radius, mag
using BallArithmetic: BallArithmetic, BallMatrix
using RigorousInvariantMeasures
using ArbNumerics: ArbNumerics, ArbReal, ArbComplex, setworkingprecision
using Random: Xoshiro, randn
using Serialization: Serialization
using CertifiedRecords: read_record, read_endpoint, latest_record, open_record, append_record,
                        run_header, summary_row, SUMMARY_COLUMNS, read_double
using PlateauExperiment: PlateauExperiment
using FFTW   # activates the FFTWExt extension of RigorousInvariantMeasures (FourierAdjoint assembly)
const RIM = RigorousInvariantMeasures

# The content of the paper (~/Write/Diffusion): the constants of Appendix C and
# the evaluator of Theorem 4.3 for the Chebyshev and the Fourier schemes, and the
# aliasing bound of the Fourier matrix of an analytic circle map. The operator, its
# Bernstein geometry and the verified SVD come from RigorousInvariantMeasures and
# BallArithmetic.
include("ChebyshevPoisson.jl")
include("FourierTheorem.jl")
include("LegendreCaseI.jl")
include("FourierNoise.jl")
include("AnalyticCircleMap.jl")
include("Systems.jl")
include("Empirical.jl")
include("Summary.jl")

end
