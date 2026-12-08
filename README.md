# DiffusionExperiments

The computations of

> J. H. Lírio, I. Nisoli, S. Galatolo, *High-accuracy certified computation of diffusion coefficients
> for deterministic and random dynamical systems*, [arXiv:2612.09220](https://arxiv.org/abs/2612.09220).

The package holds the evaluator of the paper's Theorem 4.4 (`thm:main`) for the Legendre scheme of
its Appendix A.2 and the Fourier scheme of its Appendix A.1, the exact Galerkin matrix of Lanford's
map with Gaussian noise, the maps of the examples, and the estimators of its Section 6. The
operators, the geometries, the Lasota–Yorke constants and the verified singular-value bounds come
from [RigorousInvariantMeasures.jl](https://github.com/JuliaDynamics/RigorousInvariantMeasures.jl)
and [BallArithmetic.jl](https://github.com/JuliaBallArithmetic/BallArithmetic.jl); the records are
written with [CertifiedRecords.jl](https://github.com/orkolorko/CertifiedRecords.jl). The exact
commits of these packages are pinned in `[sources]` of `Project.toml`.

## The examples

One driver per experiment, in `docs/literate/`, each printing the constants it uses and writing a
record whose name carries the driver, the commit and the machine:

| driver | in the paper |
|---|---|
| `example1.jl`, `example1_scan.jl` | Lanford's map, Legendre scheme: tab:lanford |
| `example2.jl` | perturbed doubling map, Fourier scheme on a strip: tab:doubling |
| `example3.jl` | Lanford's map with Gaussian noise: tab:lanford-noise |
| `example4.jl` | a unimodal map with Gaussian noise: tab:unimodal |
| `example5.jl` | the logistic map with Gaussian noise, against the noise: tab:logistic, fig:logistic-sigma |
| `example6.jl`, `example7.jl` | batch means against the certified values: tab:empirical |
| `example8.jl` | the cycles of the Float64 orbits of Lanford's map |
| `example9.jl` | the distribution of the Birkhoff sums: tab:hist-variance, fig:histograms |
| `example10.jl` | a batch means scan of the random logistic map |
| `figures.jl` | the figures, from the records (environment `plots`) |

`PIPELINE` gives the order and the outputs; `production.sh` runs them all from one clean commit,
logging the start, the end and the exit status of each driver. `example1.jl` to `example10.jl`
also re-certify a record (`VERIFY=1 RECORD=<file> julia --project=. docs/literate/exampleN.jl`) and
continue an interrupted run.

## The data

The records of the runs behind the paper are deposited on Harvard Dataverse,
[doi:10.7910/DVN/Z47DGX](https://doi.org/10.7910/DVN/Z47DGX), with their checksums, the Julia
Manifest of each run and the logs.

## Citing

See `CITATION.bib`.
