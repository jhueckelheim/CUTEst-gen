#!/usr/bin/env bash
#
# run_equiv.sh <PROBLEM> [num_random_points] [seed]
#
# Checks equivalence between the reference CUTEst (Fortran) and the CUTEst-C
# problem file for one problem. <PROBLEM> is the base name of a SIF file in
# CUTEst/sif (e.g. HS3) and must have a matching problems/<prob>.c (lowercased).
#
# Steps: decode the SIF -> compile ELFUN/GROUP/RANGE -> compile the C problem
# and the equivalence driver -> link against libcutest_double.a -> run.
set -euo pipefail

PROB="${1:?usage: run_equiv.sh <PROBLEM> [npts] [seed]}"
NPTS="${2:-100}"
SEED="${3:-12345}"

# --- locate repo pieces (this script lives in poc/tests) ---
HERE="$(cd "$(dirname "$0")" && pwd)"
POC="$(dirname "$HERE")"
ROOT="$(dirname "$POC")"
CUTEST="$ROOT/CUTEst"
SIFDECODER="$ROOT/SIFDecode/builddir/sifdecoder"
LIBDIR="$CUTEST/builddir"
INC="$CUTEST/include"

SIF="$CUTEST/sif/${PROB}.SIF"
CSRC="$POC/problems/$(echo "$PROB" | tr '[:upper:]' '[:lower:]').c"

[[ -f "$SIF"  ]] || { echo "no SIF file: $SIF"; exit 2; }
[[ -f "$CSRC" ]] || { echo "no C problem: $CSRC"; exit 2; }
[[ -x "$SIFDECODER" ]] || { echo "sifdecoder not built: $SIFDECODER"; exit 2; }
[[ -f "$LIBDIR/libcutest_double.a" ]] || { echo "libcutest_double.a not built"; exit 2; }

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
cp "$SIF" "$WORK/"
cd "$WORK"

echo ">> decoding $PROB"
"$SIFDECODER" "${PROB}.SIF" > decode.log 2>&1 || { cat decode.log; exit 2; }

echo ">> compiling reference artifacts + driver"
gfortran -c ELFUN.f GROUP.f RANGE.f
clang -std=c99 -O2 -I"$INC" -I"$POC/include" -c "$HERE/equiv_test.c" -o equiv_test.o
clang -std=c99 -O2 -I"$POC/include" -c "$CSRC" -o problem.o
gfortran equiv_test.o problem.o ELFUN.o GROUP.o RANGE.o \
    "$LIBDIR/libcutest_double.a" -lm -o equiv_test 2>&1 | grep -v "duplicate lib" || true

echo ">> running equivalence test ($NPTS random points, seed $SEED)"
./equiv_test OUTSDIF.d "$NPTS" "$SEED"
