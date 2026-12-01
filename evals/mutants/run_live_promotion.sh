#!/usr/bin/env bash
# Regenerate the live_promotion mutants and check that each one is killed by its property.
# Prints one line per (mutant, property): "KILLED|SURVIVED <mutant> <module>::<property> rc=<n>".
# A mutant counts as KILLED only when it typechecks, `quint run --invariant <property>` exits
# non-zero AND prints "[violation]". The unmutated spec must pass the same command first.
# Exit 0 only when every mutant is killed. Sampled: seed 0x2a, 500 traces, 20 steps (1 for the
# pure module, whose invariants do not depend on the state).
set -u -o pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPEC="${SPEC:-$HERE/../live_promotion.qnt}"
scratch=$(mktemp -d) || exit 2
trap 'rm -rf "$scratch"' EXIT
OUT="${OUT:-$scratch/mutants}"
export QUINT_HOME="${QUINT_HOME:-$scratch/quint-home}"
mkdir -p "$QUINT_HOME" || exit 2
Q="${QUINT:-quint}"
SEED=0x2a
SAMPLES=500

command -v "$Q" >/dev/null || { echo "FATAL quint not found at $Q" >&2; exit 2; }
[ -f "$SPEC" ] || { echo "FATAL spec not found at $SPEC" >&2; exit 2; }

python3 -I "$HERE/gen_live_promotion.py" "$SPEC" "$OUT" || { echo "FATAL generator failed" >&2; exit 2; }

steps_for() { if [ "$1" = "promotion_pure" ]; then echo 1; else echo 20; fi; }

qrun() { # file module property
  "$Q" run "$1" --main "$2" --backend typescript --seed "$SEED" --max-samples "$SAMPLES" \
    --max-steps "$(steps_for "$2")" --invariant "$3" 2>&1
}

fail=0
declare -A baseline_done=()
while IFS=$'\t' read -r mutant module _ prop _; do
  [ -n "$mutant" ] || continue
  key="$module/$prop"
  if [ -z "${baseline_done[$key]:-}" ]; then
    qrun "$SPEC" "$module" "$prop" > "$OUT/baseline.$module.$prop.out"; brc=$?
    if [ "$brc" -ne 0 ]; then
      cat "$OUT/baseline.$module.$prop.out" >&2
      echo "FATAL baseline $module $prop rc=$brc" >&2; exit 1
    fi
    baseline_done[$key]=1
  fi
  mfile="$OUT/$mutant.qnt"
  if ! "$Q" typecheck "$mfile" > "$OUT/$mutant.typecheck.out" 2>&1; then
    echo "SURVIVED $mutant $module::$prop rc=typecheck-failed"; fail=1; continue
  fi
  log="$OUT/$mutant.$module.$prop.out"
  qrun "$mfile" "$module" "$prop" > "$log"; rc=$?
  if [ "$rc" -ne 0 ] && grep -q "^\[violation\]" "$log"; then
    echo "KILLED $mutant $module::$prop rc=$rc"
  else
    echo "SURVIVED $mutant $module::$prop rc=$rc"; fail=1
  fi
done < "$OUT/manifest.tsv"

exit "$fail"
