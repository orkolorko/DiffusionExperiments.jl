# The record of the numbers a section of the paper quotes, beside the record of the run, so
# that no number of the paper lives only in a log (the summary records of CertifiedRecords).

export write_summary

@doc raw"""
    write_summary(record, keys, columns; script) -> String

Writes, beside `record` (a record of CertifiedRecords), the summary record of the numbers the
paper quotes from it, and returns its path: `<example>.<tag>.<commit>.<host>.tsv` gives
`<example>.summary_<tag>.<commit>.<host>.tsv`, overwritten at each call.  Every row of
`record` gives one summary row per entry `column => kind` of `columns`, named
`column[key=value, …]` by the columns `keys`; `kind` is

- `"upper"`: an upper bound written in the record as a decimal, read with rounding upward;
- `"lower"`: a lower bound, read with rounding downward;
- `"exact"`: a double written in full (`read_double`), a choice or a computed value;
- `"count"`: an integer;
- `"enclosure"`: the ends `<column>_lo`, `<column>_hi` with their bits `lo_bits`, `hi_bits`,
  read back exactly, as the two rows `<column>_lo[…]` and `<column>_hi[…]` of kinds `lo` and `hi`;

all written by `summary_row`, every float in full with its precision.  The decimals of upper
and lower bounds are read at 256 bits, so the bound written is at least (at most) the decimal.
"""
function write_summary(record::AbstractString, keys, columns; script::AbstractString)
    dir, base = dirname(record), basename(record)
    parts = split(base, '.')
    length(parts) >= 5 && parts[end] == "tsv" ||
        throw(ArgumentError("write_summary: $base is not <example>.<tag>.<commit>.<host>.tsv"))
    parts[2] = "summary_" * parts[2]
    out = joinpath(dir, join(parts, '.'))
    rm(out; force = true)
    open_record(out, run_header(DiffusionExperiments, script; stage = "summary", record = base) *
                     "# kind: upper, an upper bound; lower, a lower bound; exact, a double or a choice\n" *
                     "# written exactly; count; lo/hi, an end of an enclosure at bits bits\n",
                SUMMARY_COLUMNS)
    dec(s, mode) = setprecision(BigFloat, 256) do
        setrounding(() -> parse(BigFloat, s), BigFloat, mode)
    end
    for d in last(read_record(record))
        name(c) = c * "[" * join(("$k=$(d[k])" for k in keys), ", ") * "]"
        for (c, kind) in columns
            if kind == "enclosure"
                append_record(out, summary_row(name(c * "_lo"), "lo", read_endpoint(d[c*"_lo"], d["lo_bits"])))
                append_record(out, summary_row(name(c * "_hi"), "hi", read_endpoint(d[c*"_hi"], d["hi_bits"])))
            elseif kind == "upper"
                append_record(out, summary_row(name(c), "upper", dec(d[c], RoundUp)))
            elseif kind == "lower"
                append_record(out, summary_row(name(c), "lower", dec(d[c], RoundDown)))
            elseif kind == "exact"
                append_record(out, summary_row(name(c), "exact", read_double(d[c])))
            elseif kind == "count"
                append_record(out, summary_row(name(c), "count", parse(Int, d[c])))
            else
                throw(ArgumentError("write_summary: kind $kind"))
            end
        end
    end
    return out
end
