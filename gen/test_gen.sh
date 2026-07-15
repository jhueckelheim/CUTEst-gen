#!/usr/bin/env bash
# test_gen.sh <PROBLEM> [npts]
# Generate C from SIF with sif2c, then check equivalence against reference CUTEst.
# The reference (sifdecoder + libcutest) is used ONLY as the test oracle, never by sif2c.
set -euo pipefail
PROB="${1:?usage: test_gen.sh <PROBLEM> [npts]}"
NPTS="${2:-300}"

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"
CUTEST="$ROOT/CUTEst"; POC="$ROOT/poc"
SIFDECODER="$ROOT/SIFDecode/builddir/sifdecoder"
LIB="$CUTEST/builddir"; INC="$CUTEST/include"
SIF="$CUTEST/sif/${PROB}.SIF"
[ -f "$SIF" ] || SIF="$ROOT/mastsif/${PROB}.SIF"

lc="$(echo "$PROB" | tr '[:upper:]' '[:lower:]')"
GEN="$HERE/generated/${lc}.c"

echo ">> sif2c: generating C from ${PROB}.SIF"
python3 -m sif2c "$SIF" -o "$GEN"

WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT
cp "$SIF" "$WORK/"; cd "$WORK"
echo ">> reference oracle: decode + build"
"$SIFDECODER" "${PROB}.SIF" >/dev/null 2>&1
gfortran -c ELFUN.f GROUP.f RANGE.f
clang -std=c99 -O2 -I"$INC" -I"$POC/include" -c "$POC/tests/equiv_test.c" -o equiv.o
clang -std=c99 -O2 -I"$POC/include" -c "$GEN" -o prob.o
gfortran equiv.o prob.o ELFUN.o GROUP.o RANGE.o "$LIB/libcutest_double.a" -lm -o eq 2>&1 \
    | grep -v "duplicate lib" || true
echo ">> equivalence test ($NPTS points)"
./eq OUTSDIF.d "$NPTS"
