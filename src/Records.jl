# The records the drivers in docs/literate write and read back: a header naming the run,
# one row per certified quantity, and the printing of an upper bound so that the text
# written is itself an upper bound.
#
# checked: provenance -- SelfConsistentExperiments.provenance (src/sc/io.jl:88) takes the
# commit of the package it lives in, from its own @__DIR__; the header here must name the
# commit of DiffusionExperiments, and depending on that package for it would be wrong.

export run_header, fmt_upper, open_record, append_record, read_record

@doc raw"""
    run_header(script; params...) -> String

The header every driver writes above its rows, as `#` lines: the script, the machine,
the time, the commit of DiffusionExperiments and whether its working tree was clean,
the Julia version and the thread count, then the parameters of the run. A run whose
commit is not recorded cannot be repeated, and a run from a dirty tree says so.
"""
function run_header(script::AbstractString; params...)
    root = pkgdir(@__MODULE__)
    commit = try readchomp(`git -C $root rev-parse --short HEAD`) catch; "unknown" end
    dirty = try !isempty(readchomp(`git -C $root status --porcelain`)) catch; true end
    buf = IOBuffer()
    println(buf, "# $script on $(gethostname()), ", Libc.strftime("%Y-%m-%dT%H:%M:%S", time()))
    println(buf, "# DiffusionExperiments $commit", dirty ? " (working tree dirty)" : "",
            ", julia ", VERSION, ", ", Threads.nthreads(), " threads")
    isempty(params) || println(buf, "# ", join(["$k = $v" for (k, v) in pairs(params)], ", "))
    return String(take!(buf))
end

@doc raw"""
    fmt_upper(x) -> String

Seven significant digits of an upper bound, written so that the decimal written is
at least the bound. For an interval `x` the bound is `sup(x)`; it is multiplied by
`1 + 10^{-6}` in BigFloat and then rounded to nearest at seven significant digits,
which moves it by at most a relative `5\cdot10^{-7}`, so the decimal is at least
`sup(x)(1 + 10^{-6})(1 - 5\cdot10^{-7})(1 - 2^{-p}) \ge sup(x)` at precision
`p \ge 64`. Anything that is not an interval is written as it is.
"""
function fmt_upper(x::Interval)
    s = BigFloat(sup(x))
    return isfinite(s) ? Printf.@sprintf("%.6e", s * (1 + big"1e-6")) : string(s)
end
fmt_upper(x) = string(x)

"""
    open_record(file, header, columns) -> Bool

Start `file` with `header` and the tab-separated `columns`, unless it already exists,
in which case nothing is written; returns whether it was created.
"""
function open_record(file::AbstractString, header::AbstractString, columns)
    isfile(file) && return false
    mkpath(dirname(file))
    open(file, "w") do io
        print(io, header)
        println(io, join(columns, '\t'))
    end
    return true
end

"""
    append_record(file, row)

Append one row; every interval is written by [`fmt_upper`](@ref) as an upper bound,
everything else as it is.
"""
append_record(file::AbstractString, row) =
    open(io -> println(io, join(fmt_upper.(row), '\t')), file, "a")

"""
    read_record(file) -> (header, rows)

The `#` lines of `file`, and its rows as `Dict{String,String}` keyed by column.
"""
function read_record(file::AbstractString)
    header = String[]
    cols = String[]
    rows = Dict{String,String}[]
    for line in eachline(file)
        if startswith(line, "#")
            push!(header, line)
        elseif isempty(cols)
            cols = String.(split(line, '\t'))
        elseif !isempty(line)
            push!(rows, Dict(c => String(v) for (c, v) in zip(cols, split(line, '\t'))))
        end
    end
    return header, rows
end
