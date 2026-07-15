#!/usr/bin/env bash
# verify_sample.sh <file-with-problem-names>
# Runs the equivalence harness on each problem, printing PASS/FAIL/ERROR.
# Uses a per-problem watchdog so large/slow ones don't block.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
LIST="${1:?usage: verify_sample.sh <namefile>}"
pass=0; fail=0; err=0
while read -r p; do
  [ -z "$p" ] && continue
  out=$( { CUTESTC_HESS_MAX=400 "$HERE/test_gen.sh" "$p" 30 2>&1; } & pid=$!;
         ( sleep 40 && kill -9 $pid 2>/dev/null ) & wd=$!;
         wait $pid 2>/dev/null; kill $wd 2>/dev/null )
  if echo "$out" | grep -q "^PASS"; then
     echo "PASS  $p"; pass=$((pass+1))
  elif echo "$out" | grep -q "^FAIL"; then
     echo "FAIL  $p  ($(echo "$out" | grep -m1 mismatch | cut -c1-45))"; fail=$((fail+1))
  else
     echo "ERR   $p  ($(echo "$out" | grep -iE 'error|timeout' | tail -1 | cut -c1-40))"; err=$((err+1))
  fi
done < "$LIST"
echo "---- pass=$pass fail=$fail err=$err ----"
