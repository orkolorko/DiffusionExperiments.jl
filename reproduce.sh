#!/bin/bash
# Run the whole pipeline from nothing, in the order PIPELINE declares.
set -euo pipefail
cd "$(dirname "$0")"
julia --project=. --startup-file=no -e 'using Pkg; Pkg.instantiate()'
grep -vE '^\s*#|^\s*$' PIPELINE | cut -d: -f1 | while read -r s; do
  s=$(echo "$s" | xargs)
  echo "=== $s"
  julia --project=. --startup-file=no "$s"
done
echo "=== pipeline complete"
