using DiffusionExperiments
using Test

@testset "DiffusionExperiments.jl" begin
    # Write your tests here.
end

include("test_reproducibility.jl")
include("test_theorem.jl")
