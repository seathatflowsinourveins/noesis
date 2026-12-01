#!/usr/bin/env bash
# Regenerate the mutants of entry_hold.qnt and run each against the property it names.
# Prints one line per mutant: KILLED|SURVIVED <mutant> <module>.<property> rc=<n>
# A mutant that does not typecheck, or whose non-zero exit is not a violation or a failing
# test, prints ERROR. Before the mutants, every check runs on the unmutated spec and must
# pass (BASELINE). Exit 0 only when every baseline passes and every mutant is killed.
# Sampled runs: --seed 0x2a --max-samples $SAMPLES --max-steps $STEPS (random simulation,
# typescript backend; not a proof).
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPEC="$HERE/../entry_hold.qnt"
scratch=$(mktemp -d) || exit 2
trap 'rm -rf "$scratch"' EXIT
OUT="${OUT:-$scratch/mutants}"
export QUINT_HOME="${QUINT_HOME:-$scratch/quint-home}"
mkdir -p "$QUINT_HOME" || exit 2
QUINT="${QUINT:-quint}"
command -v "$QUINT" >/dev/null || { echo "ERROR quint not found at $QUINT" >&2; exit 2; }
SEED=0x2a
SAMPLES="${SAMPLES:-2000}"
STEPS="${STEPS:-50}"
LOG="$OUT/logs"

python3 -I "$HERE/gen_entry_hold.py" "$SPEC" "$OUT" || { echo "ERROR generator failed"; exit 2; }
mkdir -p "$LOG" || exit 2

check() {  # file module kind property logfile -> sets RC and OUTCOME (pass|fail|error)
  local file=$1 module=$2 kind=$3 prop=$4 log=$5
  if [ "$kind" = run ]; then
    "$QUINT" run "$file" --main "$module" --backend typescript --seed "$SEED" \
      --max-samples "$SAMPLES" --max-steps "$STEPS" --invariant "$prop" --verbosity 2 \
      >"$log" 2>&1
    RC=$?
    if [ "$RC" -eq 0 ]; then OUTCOME=pass
    elif grep -q "^\[violation\]" "$log"; then OUTCOME=fail
    else OUTCOME=error; fi
  else
    "$QUINT" test "$file" --main "$module" --backend typescript --seed "$SEED" \
      --max-samples 1 --match "^${prop}\$" >"$log" 2>&1
    RC=$?
    if [ "$RC" -eq 0 ] && grep -q "ok ${prop} passed" "$log"; then OUTCOME=pass
    elif [ "$RC" -ne 0 ] && grep -qF ") $prop failed after" "$log"; then OUTCOME=fail
    else OUTCOME=error; fi
  fi
}

status=0
declare -A BASE
while IFS=$'\t' read -r _ module kind prop _; do
  key="$module.$kind.$prop"
  [ -n "${BASE[$key]:-}" ] && continue
  check "$SPEC" "$module" "$kind" "$prop" "$LOG/baseline.$module.$prop.log"
  BASE[$key]=$OUTCOME
  if [ "$OUTCOME" = pass ]; then echo "BASELINE ok $module.$prop rc=$RC"
  else cat "$LOG/baseline.$module.$prop.log" >&2; echo "BASELINE FAIL $module.$prop rc=$RC"; exit 1; fi
done <"$OUT/manifest.tsv"

while IFS=$'\t' read -r mutant module kind prop file _; do
  if ! "$QUINT" typecheck "$file" >"$LOG/$mutant.typecheck.log" 2>&1; then
    echo "ERROR $mutant $module.$prop typecheck"; status=1; continue
  fi
  check "$file" "$module" "$kind" "$prop" "$LOG/$mutant.log"
  case $OUTCOME in
    fail) echo "KILLED $mutant $module.$prop rc=$RC" ;;
    pass) echo "SURVIVED $mutant $module.$prop rc=$RC"; status=1 ;;
    *) echo "ERROR $mutant $module.$prop rc=$RC"; status=1 ;;
  esac
done <"$OUT/manifest.tsv"
exit $status
