# The documentation, and the examples of the paper as markdown pages and notebooks.
#
#     julia --project=docs docs/make.jl
#
# Each docs/literate/exampleN.jl is turned by Literate into docs/src/examples/exampleN.md
# and docs/notebooks/exampleN.ipynb, neither executed: the examples run at the paper's
# parameters for minutes to hours, and are run by hand, writing to ~/ResearchData.

using DiffusionExperiments
using Documenter
using Literate

const LIT = joinpath(@__DIR__, "literate")
const MD = joinpath(@__DIR__, "src", "examples")
const NB = joinpath(@__DIR__, "notebooks")
## in the order of their number, example10 after example9, each with its companions
## (example1_scan.jl after example1.jl), and the figures last
const EXAMPLES = [sort(filter(f -> occursin(r"^example\d+(_\w+)?\.jl$", f), readdir(LIT));
                       by = f -> (parse(Int, match(r"\d+", f).match), f));
                  "figures.jl"]

for f in EXAMPLES
    name = splitext(f)[1]
    Literate.markdown(joinpath(LIT, f), MD; name = name, documenter = false, execute = false)
    Literate.notebook(joinpath(LIT, f), NB; name = name, execute = false)
end

DocMeta.setdocmeta!(DiffusionExperiments, :DocTestSetup, :(using DiffusionExperiments); recursive=true)

makedocs(;
    modules=[DiffusionExperiments],
    authors="Isaia Nisoli",
    sitename="DiffusionExperiments.jl",
    format=Documenter.HTML(;
        canonical="https://orkolorko.github.io/DiffusionExperiments.jl",
        edit_link="main",
        assets=String[],
    ),
    pages=[
        "Home" => "index.md",
        "Examples" => ["examples/$(splitext(f)[1]).md" for f in EXAMPLES],
    ],
)

deploydocs(;
    repo="github.com/orkolorko/DiffusionExperiments.jl",
    devbranch="main",
)
