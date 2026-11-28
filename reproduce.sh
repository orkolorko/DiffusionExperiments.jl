#!/bin/bash
# Run the whole pipeline from nothing, in the order PIPELINE declares. The examples run in
# the package environment, docs/literate/figures.jl in the plots environment.
set -euo pipefail
cd "$(dirname "$0")"
julia --project=. --startup-file=no -e 'using Pkg; Pkg.instantiate()'
julia --project=plots --startup-file=no -e 'using Pkg; Pkg.instantiate()'
grep -vE '^\s*#|^\s*$' PIPELINE | cut -d: -f1 | while read -r s; do
  s=$(echo "$s" | xargs)
  proj=.
  [[ $s == docs/literate/figures.jl ]] && proj=plots
  echo "=== $s"
  julia --project=$proj --startup-file=no -t auto "$s"
done
echo "=== pipeline complete"
