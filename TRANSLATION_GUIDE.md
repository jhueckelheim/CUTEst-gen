# CUTEst-C Translation Guide (for one problem per agent)

You are translating **one** CUTEst SIF test problem into a self-contained, readable,
pure-C file, then proving it matches the reference CUTEst library with the equivalence
test harness. Work only on your assigned problem.

## 0. Absolute rules

1. **Never modify the test harness.** Do NOT edit any of:
   - `poc/tests/equiv_test.c`
   - `poc/tests/run_equiv.sh`
   - `poc/include/cutestc.h`
   - anything under `CUTEst/` or `SIFDecode/` (these are the reference oracle).
   If you believe the harness or header is wrong or insufficient for your problem,
   **STOP and ask the user** (state exactly what and why). Do not work around it.
2. You may only create/edit **one file**: `poc/problems/<prob>.c` (lowercase problem name).
3. The goal is a **plainly written, readable** C function — literal math, not tables or
   interpreters. Someone reading the file should see the problem's equations directly.
4. Do not add dependencies. C99 + `<math.h>` only.
5. Iterate until the equivalence test PASSES, or until you hit something that genuinely
   requires the user (e.g. an `EXTERNAL` Fortran element that cannot be re-derived, or a
   suspected harness limitation). Then ask.

## 1. What the target file must contain

Fill in the API from `poc/include/cutestc.h`. One `cutestc_problem` with **separate**
functions:

```c
#include "cutestc.h"
#include <math.h>   /* only if you need sin/cos/exp/... */

static const double x0[N] = { ... };   /* start point            */
static const double xl[N] = { ... };   /* lower bounds (use -CUTESTC_INF) */
static const double xu[N] = { ... };   /* upper bounds (use  CUTESTC_INF) */
/* constrained problems only: */
static const double cl[M] = { ... };   /* constraint lower bounds */
static const double cu[M] = { ... };   /* constraint upper bounds; equality => cl==cu */

static double obj(const double *x)            { ... return f; }
static void   grad(const double *x, double *g){ ... g[i] = df/dx_i; }
static void   hess(const double *x, double *h){ ... h[i*N+j] = d2f/dx_i dx_j; } /* row-major, symmetric */
static void   cons(const double *x, double *c){ ... c[i] = c_i(x); }            /* constrained only */
static void   jac (const double *x, double *J){ ... J[i*N+j] = dc_i/dx_j; }     /* row-major, constrained only */

static const cutestc_problem P = {
    .name = "PROB", .classif = "....",   /* copy classification line from the SIF */
    .n = N, .m = M,
    .x0 = x0, .xl = xl, .xu = xu,
    .cl = cl, .cu = cu,                  /* both NULL if M == 0 */
    .obj = obj, .grad = grad, .hess = hess,
    .cons = cons, .jac = jac,            /* both NULL if M == 0 */
};
const cutestc_problem *cutestc_get_problem(void) { return &P; }
```

Look at `poc/problems/hs3.c` (unconstrained) and `poc/problems/hs11.c` (constrained) as
worked, verified examples. Match their style: a header comment stating the problem, its
math, and how it maps from the SIF.

## 2. How CUTEst / SIF actually defines the function

CUTEst objective and each constraint are **groups-partially-separable**:

```
row_value = SUM over groups g in this row:  GSCALE_g * group_g( arg_g )
arg_g     = ( a_g^T x  -  constant_g  +  SUM over elements e in g: ESCALE_e * elem_e(x) ) / SCALE_g
```

Key SIF sections and what they mean:

- `VARIABLES` — the variables x1..xn (order defines indices 0..n-1 in C).
- `GROUPS` / `ROWS` — each row is a group. Prefix letter:
  - `N` = objective group (all N-groups summed give the objective),
  - `L` / `G` / `E` = constraint (<=, >=, =). The linear part is given here as
    `<group> <var> <coef> ...`.
- `CONSTANTS` — the `constant_g` subtracted inside the group argument (RHS of constraints,
  or objective shift). NOTE the sign: arg includes `- constant_g`.
- `RANGES` — makes an L/G constraint two-sided; affects cl/cu.
- `BOUNDS` — variable bounds. `FR`=free (±INF), `LO`/`UP`=one-sided, `FX`=fixed (xl==xu),
  `'DEFAULT'` sets all. Default bound if unspecified is [0, +INF).
- `START POINT` — x0 (default 0 for unspecified vars).
- `ELEMENT TYPE` / `ELEMENT USES` — nonlinear element functions, their elemental variables
  (`EV`), internal variables (`IV`), and parameters (`EP`/`P`). `ELEMENT USES` maps each
  element instance's variables to problem variables and sets parameter values.
- `GROUP TYPE` / `GROUP USES` — the outer group function applied to each argument, and which
  elements/scales belong to each group. `TRIVIAL`/identity group means the value is the arg
  itself; `L2` means the arg is squared.
- The `ELEMENTS` and `GROUPS` routine sections (after the first `ENDATA`) give the actual
  formulas: `F` = value, `G` = first derivative wrt each (internal) variable, `H` = second
  derivatives, `A`/`R`/`T` = temporaries/ranges/type. Translate these formulas directly.

### Scales — the classic trap
- A group `'SCALE' s` **divides** the argument, and the group value is scaled such that the
  effective contribution matches the reference. **Do not guess the sign/direction** — verify
  against the reference (Section 4). Element `'SCALE'` and the `ESCALE` in `GROUP USES`
  multiply the element value.
- HS3 shows why: the naive reading gave `1e5*(...)` but the reference is `(...)/1e5`.

### Internal variables / RANGE
Some elements declare internal variables via `IV` and a `R` (range) transform in the
ELEMENTS section (e.g. `X = Y + Z`). The `F/G/H` formulas are written in the internal
variables; apply the chain rule back to the elemental (problem) variables when forming the
gradient/Hessian in x.

## 3. Recommended workflow

1. Read `CUTEst/sif/<PROB>.SIF` fully. Identify n, m, variables, groups (objective vs each
   constraint), constants, bounds, start point, element and group formulas.
2. **Decode it to cross-read the generated math** (optional but very helpful):
   ```
   cd $(mktemp -d) && cp <repo>/CUTEst/sif/<PROB>.SIF .
   <repo>/SIFDecode/builddir/sifdecoder <PROB>.SIF
   # inspect ELFUN.f (element F/G/H), GROUP.f (group F/G/H), OUTSDIF.d (data/bounds/x0)
   ```
   These generated files are the ground truth for the exact formulas and index maps. You
   translate their math into clean C — do not copy Fortran verbatim, express it readably.
3. Write `poc/problems/<prob>.c` with analytic `obj`, `grad`, `hess`, and (if m>0) `cons`,
   `jac`. Derivatives are by hand; double-check them.
4. Run the equivalence test (Section 4). Read the mismatch report: it names the quantity
   (f/grad/hess/cons/jac), the index, and reference vs your value at the failing point.
5. Fix and repeat until PASS. Common fixes: constant sign, scale direction, missing group,
   Hessian symmetry/row-major indexing, chain rule for internal variables, bound defaults.

## 4. Running the equivalence test (the only success criterion)

```
cd <repo>/poc
./tests/run_equiv.sh <PROB> 500
```

- It decodes the SIF, links your C file against the reference `libcutest_double.a`, and
  compares f, grad, hess (and cons, jac) at x0 + 500 random in-bounds points.
- **PASS** line + exit code 0 = done. Any mismatch prints details and exits 1.
- Tolerance is relative+absolute `1e-9`. Polynomial problems should match ~exactly;
  transcendental ones within tolerance.
- Prerequisites are already built in this repo: `CUTEst/builddir/libcutest_double.a` and
  `SIFDecode/builddir/sifdecoder`. If they are missing, STOP and tell the user.

## 5. When to stop and ask the user

- The problem uses an `EXTERNAL` element (Fortran source) whose math you cannot re-derive
  from the SIF/paper.
- You suspect the harness, header, or reference build is wrong/insufficient.
- You would need to change anything other than `poc/problems/<prob>.c`.
- Persistent mismatch you cannot explain after genuine effort — report the exact failing
  quantity, point, and ref-vs-c values.

## 6. Definition of done

`./tests/run_equiv.sh <PROB> 500` prints `PASS <PROB>` and exits 0, with `poc/problems/<prob>.c`
being clean, readable, self-contained C that plainly expresses the problem's math.
