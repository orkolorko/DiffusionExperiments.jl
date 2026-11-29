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

# The content of the paper (~/Write/Diffusion): the evaluator of thm:main for the Legendre
# scheme of app:legendre and the Fourier scheme of app:schemes, the exact Fresnel matrix of
# Lanford's map with noise, the maps of the examples, and the estimators of sec:empirical.
# The operators, the geometries, the Lasota-Yorke constants and the verified singular values
# come from RigorousInvariantMeasures and BallArithmetic.
include("FourierTheorem.jl")
include("LegendreCaseI.jl")
include("FourierNoise.jl")
include("Systems.jl")
include("Empirical.jl")
include("Summary.jl")

end
