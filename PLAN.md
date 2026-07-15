# CUTEst-C: A Pure-C Benchmark Suite of Self-Contained Test Functions

## 1. Goal

Reimplement the CUTEst optimization test problems as **plain, self-contained, readable
C functions** - one C file per problem. No Fortran, no SIF decoder, no custom data-file
formats, no code generation, no external dependencies (C99 + libm only). Each problem file
directly spells out its objective, constraints, and derivatives as ordinary C, so a reader
can open `hs11.c` and immediately see the math.

This replaces the earlier data/bytecode-interpreter idea. Every problem is transparent C.

## 2. What is installed and used only as a *reference oracle*

- **CUTEst v2.7.1** built in `CUTEst/builddir` (Meson/gfortran/clang), 18/18 tests pass.
- **SIFDecode** built in `SIFDecode/builddir` (`sifdecoder` standalone binary works).
- These stay in the tree **only to generate ground-truth values** for verification. They are
  not a runtime dependency of the resulting benchmark suite.

## 3. Proof of concept (already done and verified)

A minimal working suite lives in `poc/`:

- `poc/include/cutestc.h` - the whole public API (see design below).
- `poc/problems/hs3.c`  - HS3, unconstrained, hand-written from `sif/HS3.SIF`.
- `poc/problems/hs11.c` - HS11, one constraint, hand-written from `sif/HS11.SIF`.
- `poc/driver.c` - evaluates a problem at its start point.

**Verification performed against the reference library** (decode with `sifdecoder`, link the
decoded `ELFUN/GROUP/RANGE` with `libcutest_double.a`, call `CUTEST_ufn/ugr/cfn/cgr`):

| problem | quantity        | CUTEst-C            | reference           | match |
|---------|-----------------|---------------------|---------------------|-------|
| HS11    | f(x0)           | -24.98              | -24.98              | yes   |
| HS11    | grad f(x0)      | (-0.2, 0.2)         | (-0.2, 0.2)         | yes   |
| HS11    | c(x0)           | -23.91              | -23.91              | yes   |
| HS11    | Jacobian(x0)    | (-9.8, 1)           | (-9.8, 1)           | yes   |
| HS3     | f(x0)           | 1.00081             | 1.00081             | yes   |
| HS3     | grad f(x0)      | (0.00018, 0.99982)  | (0.00018, 0.99982)  | yes   |

The HS3 pass is important: the first hand translation was wrong because SIF's group `'SCALE'`
semantics are non-obvious (it scales the group value by `1/s`, giving `f = x2 + (x2-x1)^2/1e5`,
not `x2 + 1e5*(x2-x1)^2`). The differential test caught it immediately. **This is why the
reference-oracle verification loop is mandatory for every problem.**

## 4. Public API design (`cutestc.h`)

One slim struct per problem holding metadata plus separate function pointers for
value and each derivative order:

```c
typedef struct {
    const char *name, *classif;     /* "HS11", "SQR2-AN-2-1" */
    int n, m;                       /* #vars, #general constraints */
    const double *x0, *xl, *xu;     /* start point and variable bounds [n] */
    const double *cl, *cu;          /* constraint bounds [m] (equalities: cl==cu) */
    cutestc_obj_fn  obj;   /* f(x)                                    */
    cutestc_grad_fn grad;  /* grad f(x) -> g[n]                       */
    cutestc_hess_fn hess;  /* dense objective Hessian (row-major)     */
    cutestc_cons_fn cons;  /* c(x) -> c[m], or NULL                   */
    cutestc_jac_fn  jac;   /* dense Jacobian m x n row-major, or NULL */
} cutestc_problem;

const cutestc_problem *cutestc_get_problem(void);
```

Value and derivatives are **separate functions** (`obj`, `grad`, `hess`; `cons`, `jac`) rather
than fused, so each derivative order is an independent, readable entry point. The struct is
kept (deliberately slim) so a registry + benchmark runner can iterate problems generically by
name/classification without hardcoding symbol names.

Design choices:
- **Readability first.** Objective/gradient/Hessian/constraints are literal C expressions in
  the math of the problem, not table lookups. `CUTESTC_INF = 1e20` matches CUTEst's bound
  convention.
- **Dense derivatives** in v1 (Jacobian `m x n`, Hessian `n x n`, row-major C order). Sparse
  variants are an additive later phase; dense keeps small/medium problems maximally readable.
- **0-based, row-major** throughout (natural C), unlike the Fortran-oriented `cutest.h`.
- Analytic derivatives are written by hand and checked against both the reference library and
  finite differences.

## 5. Workflow to port each problem (repeatable, per-problem)

1. Read `CUTEst/sif/<PROB>.SIF`; understand variables, groups, elements, group/element types,
   constants, scales, bounds, start point, constraint senses.
2. Write `problems/<prob>.c` as self-contained C: objective, analytic gradient, dense Hessian,
   constraints + analytic Jacobian, plus all metadata.
3. Decode the same SIF with `sifdecoder`, link against `libcutest_double.a`, and dump reference
   `f, g, H, c, J` at the start point **and at several randomized in-bounds points**.
4. Diff CUTEst-C vs reference to ~1e-12 relative (exact for polynomial problems). Also verify
   the hand Hessian/Jacobian against finite differences of the gradient.
5. Only when all points agree is the problem accepted into the suite.

This loop is scriptable: a single harness decodes + builds + evaluates the reference and the
C version and reports pass/fail per problem.

## 6. Repository layout (target)

```
cutestc/
  include/cutestc.h            # public API (from poc)
  problems/<prob>.c            # one readable file per problem
  src/registry.c              # optional: name -> get_problem() table for a runner
  tests/oracle/               # scripts to build reference values from CUTEst+SIFDecode
  tests/diff_test.c           # differential + finite-difference checker
  bench/runner.c              # loads a problem, times evaluations
  meson.build / Makefile      # trivial: just C files + libm
CUTEst/  SIFDecode/            # reference oracle only (already built)
```

## 7. Milestones

- **M0 (done):** Reference CUTEst + SIFDecode installed and building; tests green.
- **M1 (done):** API header + 2 verified problems (HS3, HS11) + reference-diff workflow proven.
- **M2:** Automated oracle harness (decode -> build -> dump `f/g/H/c/J`) + finite-difference
  checker wired into `meson test`.
- **M3:** Port the remaining in-repo problems (`ALLINITU`, `ALLINITC`, `HS21`, `GAUSSELM`,
  `JANNSON3`, `CONT6-QQ`, ...); each accepted only after passing the oracle.
- **M4:** A problem registry + benchmark runner (select by name/classification, time
  evaluations, report), and a `bench` mode.
- **M5:** Scale to the broader CUTEst collection in batches by problem family (HS*, then
  larger classes), tracking coverage. Group by SIF element/group types so recurring math is
  written once and reused as small readable helpers where it aids clarity (never as an
  opaque interpreter).
- **M6:** Optional sparse-derivative API, and CSV/JSON coverage + accuracy report.

## 8. Risks and decisions

- **Non-obvious SIF semantics** (group/element SCALE, internal-variable RANGE transforms,
  constants, constraint senses N/L/G/E). Mitigation: the mandatory per-problem reference diff.
- **Hand-derivative errors.** Mitigation: finite-difference cross-check in addition to the
  reference oracle.
- **`EXTERNAL` Fortran-element problems** in the full collection cannot be made Fortran-free
  by translation alone; re-derive their math from the source paper or scope them out.
- **Scale of the full collection (~1500 problems).** This is inherently incremental; the value
  is delivered continuously as families are completed, with automated verification gating each.
- **Determinism vs. portability of transcendental functions:** define tolerance policy
  (exact for polynomials; relative 1e-12 elsewhere) up front.
