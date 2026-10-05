module DiffusionExperiments

using LinearAlgebra
using IntervalArithmetic
using IntervalArithmetic: mid, radius, mag
using BallArithmetic: BallArithmetic, BallMatrix
using RigorousInvariantMeasures
const RIM = RigorousInvariantMeasures

# The content of the paper (~/Write/Diffusion): the constants of Appendix C and
# the evaluator of Theorem 4.3 for the Chebyshev scheme. The operator, its
# Bernstein geometry and the verified SVD come from RigorousInvariantMeasures and
# BallArithmetic.
include("ChebyshevPoisson.jl")
include("FourierNoise.jl")

end
