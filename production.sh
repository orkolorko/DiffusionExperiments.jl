#!/bin/bash
# The production run behind the paper and the Dataverse deposit: every driver of PIPELINE from
# one commit, on one machine.  Examples 1 to 5 (the certified enclosures) run side by side;
# examples 6 to 10 read their records and run after them, one at a time; the figures last.
# Each driver logs to $OUT/logs/<driver>.<commit>.<host>.log, and the run to
# $OUT/logs/production.<commit>.<host>.log, one line per start and end with its exit status.
#
#   ./production.sh
#
# The working tree must be clean: the records name the commit they were made from.
set -uo pipefail
cd "$(dirname "$0")"
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "the working tree is not clean"; exit 1; }
COMMIT=$(git rev-parse --short HEAD)
HOST=$(hostname)
OUT=${OUT:-$HOME/ResearchData/Diffusion_Data}
LOGS=$OUT/logs
mkdir -p "$LOGS"
RUN=$LOGS/production.$COMMIT.$HOST.log
echo "# commit $COMMIT on $HOST" >> "$RUN"
stamp() { date +%Y-%m-%dT%H:%M:%S%:z; }
run() {   # run <driver> <threads> <project>
  local name; name=$(basename "$1" .jl)
  echo "$(stamp) start $name" >> "$RUN"
  julia --project="$3" --startup-file=no -t "$2" "$1" > "$LOGS/$name.$COMMIT.$HOST.log" 2>&1
  local status=$?   # before $(stamp), whose subshell would reset $? to 0
  echo "$(stamp) end   $name status $status" >> "$RUN"
}
julia --project=. --startup-file=no -e 'using Pkg; Pkg.instantiate()'
julia --project=plots --startup-file=no -e 'using Pkg; Pkg.instantiate()'
run docs/literate/example1.jl 48 . &
run docs/literate/example2.jl 16 . &
run docs/literate/example3.jl 16 . &
run docs/literate/example4.jl 16 . &
run docs/literate/example5.jl 16 . &
wait
for n in 6 7 8 9 10; do
  run docs/literate/example$n.jl 64 .
done
run docs/literate/figures.jl 4 plots
echo "$(stamp) production complete" >> "$RUN"
