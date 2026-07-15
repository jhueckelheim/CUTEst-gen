# CUTEst-gen

Generate clean, self-contained, dependency-free **C** implementations of the
[CUTEst](https://github.com/ralna/CUTEst) optimization test problems directly from
their `.SIF` source files — **no Fortran, no SIFDecode, no code from the reference at
run time**.

Each generated problem exposes a small, readable C API (value, gradient, Hessian,
constraints, Jacobian, plus metadata) so it can be dropped into any solver or benchmark
with only a C99 compiler and `libm`.

## Why

CUTEst problems are normally consumed via SIFDecode (which emits Fortran) plus the CUTEst
Fortran library. This project provides an **independent, pure-Python translator**
(`sif2c`) that reads the SIF text itself and emits standalone C, checked for numerical
equivalence against the reference CUTEst build.

## Repository layout

```
gen/
  sif2c/            the pure-Python SIF -> C translator
    sif.py          SIF parser -> structured problem model
    preprocess.py   SIF index-set language: parameters, DO/OD/ND loops, indexed names
    expr.py         Fortran arithmetic AST: parse, symbolic diff, C emitter
    codegen.py      groups-partially-separable assembly -> obj/grad/hess/cons/jac
    __main__.py     CLI:  python -m sif2c PROBLEM.SIF -o out.c
  test_gen.sh       generate one problem and check equivalence vs reference CUTEst
  verify_sample.sh  batch equivalence check over a list of problems
  coverage_report.py  run the translator over the whole collection, report coverage
  README.md         translator internals, spec conformance, known gaps

poc/
  include/cutestc.h the generated-C problem API
  problems/*.c      hand-written reference translations (used to validate the design)
  tests/            equivalence-test driver (diffs C vs the reference CUTEst library)
```

## The generated C API (`poc/include/cutestc.h`)

Each problem is one `.c` file defining a `cutestc_problem` with metadata (n, m, bounds,
start point, classification) and plain functions:

```c
double obj (const double *x);              /* objective value            */
void   grad(const double *x, double *g);   /* objective gradient  [n]    */
void   hess(const double *x, double *h);   /* dense objective Hessian    */
void   cons(const double *x, double *c);   /* constraint bodies   [m]    */
void   jac (const double *x, double *J);   /* dense Jacobian     [m*n]   */
```

## Quick start

```bash
# 1. Get the reference material (used only as an oracle / SIF source)
git clone https://github.com/ralna/CUTEst        # examples + Fortran library
git clone https://github.com/ralna/SIFDecode     # reference decoder (for the oracle)
git clone https://bitbucket.org/optrove/sif mastsif   # the full ~1542-problem collection

# 2. Generate C for one problem
cd gen
python3 -m sif2c ../mastsif/ROSENBR.SIF -o rosenbr.c

# 3. (optional) verify it matches the reference CUTEst build
./test_gen.sh ROSENBR 500      # decodes+builds the reference, diffs f/grad/hess/cons/jac
```

The reference clones and all generated output are git-ignored; only the translator and
test harness live in this repo.

## Status

The translator is grounded in the official SIF specification
(`CUTEst/doc/pdf/sif.pdf`) and validated by differential testing against the reference
CUTEst library. Current coverage over the full `mastsif` collection and the list of
supported / unsupported SIF features are documented in [`gen/README.md`](gen/README.md).

## Dependencies

- Translator: Python 3 standard library only.
- Generated C: C99 + `libm`.
- Verification only: a built reference CUTEst + SIFDecode (Fortran) as the test oracle.
