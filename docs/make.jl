using DiffusionExperiments
using Documenter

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
    ],
)

deploydocs(;
    repo="github.com/orkolorko/DiffusionExperiments.jl",
    devbranch="main",
)
