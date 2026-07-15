# sif2c: a direct SIF-to-C translator (pure Python)

This is the **alternative path** to hand translation. `sif2c` reads a CUTEst `.SIF`
file directly and emits a clean, self-contained C file implementing the
`cutestc.h` API (`obj`, `grad`, `hess`, `cons`, `jac` + metadata), suitable for the
equivalence harness in `poc/tests/`.

## No external dependencies

- **Does NOT use** `sifdecoder`, `OUTSDIF.d`, the decoded `ELFUN.f`/`GROUP.f`/`RANGE.f`,
  or the CUTEst/SIFDecode Fortran at all. It parses the SIF text itself.
- Pure Python standard library only. Emitted C is C99 + `<math.h>`.
- The reference CUTEst build is used ONLY by the test harness to check equivalence,
  never by the translator.

## Conformance to the official SIF specification

The implementation is checked against the authoritative spec
`CUTEst/doc/pdf/sif.pdf` (Conn, Gould, Orban, Toint). Confirmed consistent:
- Problem form (2.1)-(2.4): `F(x) = sum_i g_i( sum_j w_ij f_j(xbar_j) + a_i^T x - b_i )`,
  box bounds, equality (2.3) and two-sided inequality (2.4) constraints. Matches the
  obj/grad/hess/cons/jac assembly.
- Group `'SCALE' s`: the group is *divided* by s (implemented as gscale = 1/s).
- Default variable bounds `[0, +inf)`; default start point 0; RANGES make G/L two-sided.
- Parameter cards (Fig 3.5) IE/IR/IA/IS/IM/ID/I=/I+/I-/I*/I/, RE/RI/RA/RS/RM/RD/RF/
  R=/R+/R-/R*/R//R(, and the A* array family; intrinsics ABS/SQRT/EXP/LOG/LOG10/SIN/
  COS/TAN/ARCSIN/ARCCOS/ARCTAN/HYPSIN/HYPCOS/HYPTAN.
- Do-loops: `DO`/`OD`(one)/`ND`(all), `DI` increment cards (incl. negative steps),
  index arithmetic; loop vars retain last value (residual) after close.

Bugs found and fixed via the spec audit:
- `IS`/`ID` and `RS` had operand order reversed (spec: field4 op field3).
- Missing intrinsics (LOG10, ARCSIN, ARCCOS, HYP*) and the entire `A*` array-parameter
  card family were unimplemented.
- `DI` (do-loop increment / stride) was unsupported (~92 problems use it).

Further fixes (round 2, spec-driven):
- **Operator precedence**: `-a**b` now parses as `-(a**b)` per Fortran (was `(-a)**b`).
  This was a real numerical bug affecting every element/group formula using `-x**2`
  (e.g. CHNROSNB, ENSO); fixed in `expr.py`.
- **Indexed parameters in value fields**: `Z`/`ZV`/`ZP` cards and `A*`/`R*` operands
  now flatten indexed names like `X(I)`/`Y(I)` -> `X3`, so real-parameter data arrays
  used as coefficients resolve (BOXBOD, ENSO, LANCZOS*, BENNETT5, ...).
- **F/G/H/A continuation cards** (`F+`,`G+`,`H+`,`A+`) now append to the previous
  expression (DIXMAAN*, ENSO Hessians).
- **Multiple named sets**: when several START POINT / CONSTANTS / RANGES vectors are
  given, the FIRST named set is used (CUTEst's convention) - fixes wrong start points
  (BOXBOD had START1/START2).
- **Comma-literal names**: `RE F1,1 ...` and references `F(1,1)` normalize to `F11`.
- **Space-separated signs**: coefficients written as `- 2.0` / `+ 1.0` are rejoined.
- **Two-char data indicators** `XE/ZE/XL/XU/...` stripped in CONSTANTS/RANGES/START.

Verified PASS (equivalence harness) after these fixes: the 8 originals plus BOXBOD,
LANCZOS1, BENNETT5, CHNROSNB, DIXMAANB, and more.

Codegen scalability fix:
- **Trivial-group Hessian**: a group with the identity group function has g'' = 0, so its
  outer-product Hessian term (g2 * da_i * da_j) is zero. Previously these were still
  emitted, so a problem expressed as one big summed group over n variables produced
  O(n^2) dead statements (DIXMAANB: 15.5M lines). Now skipped entirely -> DIXMAANB drops
  to ~61K lines. Correctness unchanged (verified on the core set + CHNROSNB).
- Missing differentiable intrinsics added to the expression engine (LOG10, ARCSIN,
  ARCCOS, ARCTAN, HYPSIN/HYPCOS/HYPTAN and aliases).
- **Multi-index name flattening now uses a separator** (F(1,11) -> F1_11) to avoid the
  collision F(1,11) vs F(11,1) that silently corrupted coefficients (PORTFL1).

Still-known gaps (tracked): multi-line continuation with *blank* field 1 (only explicit
`+` handled); Fortran logical/conditional expressions (`.LE.`, two-arg `SIGN`) in a few
element bodies; the quadratic objective group (`HESSIAN`/`QUADRATIC` sections); and
truly large-n problems still emit straight-line (not loop) C, so while generation is now
tractable, compiling n~10000+ at -O2 remains slow (loop-based codegen is the next step).

## The math sif2c reproduces

CUTEst functions are groups-partially-separable. For each row (objective is the sum of
all `N` groups; each constraint is one `L`/`G`/`E` group):

    arg_g   = ( SUM_j A[g,j]*x[j]  -  constant_g  +  SUM_e ESCALE[g,e]*elem_e(x) ) / SCALE_g
    value_g = GSCALE_g * group_g(arg_g)          (group_g = identity if the group is "trivial")
    f(x)    = SUM over N-groups g of value_g
    c_i(x)  = value of the single group for constraint row i   (WITHOUT the constant folded
              into the constraint bound; see bounds handling)

Elements are small nonlinear functions of a few problem variables, possibly through an
internal-variable linear transform (RANGE): the F/G/H formulas are written in internal
variables u = R * v, and the chain rule maps derivatives back to x.

## Pipeline

1. **lexer/parser** (`sif.py`): tokenize the fixed-ish-field SIF and build a `Problem`
   model: variables, groups (with kind N/L/G/E), linear coefficients, constants, ranges,
   bounds, start point, element types/uses, group types/uses, scales, and the element &
   group F/G/H expression sources.
2. **expression** (`expr.py`): parse the arithmetic in F/G/H / temporaries into an AST,
   with symbolic differentiation for gradient/Hessian and a C emitter. Supports
   `+ - * / **`, unary minus, parentheses, numeric literals, named params/temporaries,
   and intrinsics (`SIN COS EXP LOG SQRT TAN ...`).
3. **assembly + codegen** (`codegen.py`): combine the model + differentiated element/group
   functions into C `obj/grad/hess/cons/jac`, applying scales, constants, linear terms,
   group functions (and their derivatives via chain rule), and RANGE transforms.
4. **CLI** (`__main__.py`): `python -m sif2c PROB.SIF -o out.c`.

## Constrained vs unconstrained differences (handled explicitly)

- **Unconstrained**: every group is `N` (objective). `m = 0`; no `cons`/`jac`; `cl`/`cu` NULL.
- **Constrained**: groups are a mix of `N` (objective) and `L`/`G`/`E` (constraints).
  - Constraint bounds come from the group kind and any `RANGES`:
    - `E` (equality): `cl = cu = rhs`
    - `L` (<=): `cl = -inf, cu = rhs`  (two-sided if a RANGE is given)
    - `G` (>=): `cl = rhs, cu = +inf`  (two-sided if a RANGE is given)
    where `rhs` is the group `constant` (CONSTANTS section; default 0).
  - The CUTEst convention: the constraint body returned by `cfn` is the group value with
    the constant left in the bound, matching how `poc` hand translations (e.g. HS11, HS21)
    were verified. sif2c reproduces exactly that convention (validated against the harness).
  - Variable bound defaults also differ subtly; default is [0, +inf) unless `FR`/`LO`/etc.

## Validation

Generated C is checked with the existing harness:

    python -m sif2c CUTEst/sif/HS11.SIF -o poc/problems/hs11_gen.c   # (temp name)
    cd poc && ./tests/run_equiv.sh ...

Development order: ROSENBR (unconstrained, scale+constant+element) -> HS21/HS11
(constrained) -> ALLINITU (many element/group types, temporaries, intrinsics, RANGE) ->
larger parameterized problems.

## Status (verified against reference CUTEst; f + grad + hess + cons + jac)

| problem  | kind          | features exercised                                     | result |
|----------|---------------|-------------------------------------------------------|--------|
| ROSENBR  | unconstrained | group SCALE, CONSTANTS, element                       | PASS   |
| HS3      | unconstrained | group SCALE, trivial + L2 groups                      | PASS   |
| HS21     | constrained   | element escale, constraint bounds                     | PASS   |
| HS11     | constrained   | element params (EP), constraint (G), constant         | PASS   |
| ALLINITU | unconstrained | 4 element types, temporaries, SIN/COS, RANGE (IV)     | PASS   |
| ALLINITC | constrained   | ALLINITU + constraints                                | PASS   |
| ROSENMMX | constrained   | X-prefixed group entries (XN/XL), shared element type | PASS   |
| JANNSON4 | constrained   | DO/ND loops, IE params, indexed vars X(I) (n=10000)   | PASS   |

Run one:  `./test_gen.sh HS11 300`   (reference used only as the test oracle)

The index-set / parameter / loop language is implemented in `preprocess.py` as a
proper **program-counter + loop-stack interpreter** matching SIFDecode semantics:
- `IE/RE/IA/IM/RI/RM/RF/R(/R+/...` integer & real parameter arithmetic, resolved with
  correct precedence (numeric literal before name lookup, so a stray param can't shadow
  a literal), and target names kept verbatim (no self-substitution pollution).
- `DO`/`OD`/`ND` loops: `OD` closes one level, `ND` cascades closed **all** open levels
  (verified against `sifdecode.f90` lines 2699-2755). Statements may appear at any
  nesting depth (fixes GAUSSELM's mixed-level bodies). Loop variables retain their last
  value as a *residual* after a loop closes, so trailing statements like KISSING2's
  `Z P(I,n)` after an `ND` still resolve `I`.
- Indexed-name flattening `X(I)->X1`, `E(I,J)->EIJ`; comma-literal names `X1,1,1->X111`.
- `Z`-lines whose coefficient is a parameter value.

This unlocked JANNSON4 and ROSENMMX (fully passing) and made GAUSSELM, KISSING2, and
CONT6-QQ **parse** with near-correct dimensions.

## Known remaining work

1. **Variable / group declaration ordering.** For the parameterized problems the
   remaining failures are ordering mismatches: CUTEst indexes variables and constraints
   by their exact first-appearance order in the (looped) VARIABLES/GROUPS sections, and
   for triangular loop ranges (GAUSSELM `DO J K N / DO I K N`) my flattened order does
   not yet match SIFDecode's. GAUSSELM parses the right *count* (n=14, m=11) but the
   variable positions differ, so bounds/x0/derivatives are permuted. KISSING2 is off by
   a few groups (m=597 vs 625) from the same class of indexing detail. Fixing this needs
   replicating SIFDecode's canonical ordering rules exactly.
2. **A few parameter tags / edge cases.** LUBRIFC hits a `positive input` error (an
   intrinsic/param domain case) that needs the specific tag semantics.
3. **Loop-based codegen for large n.** Correctness is fine, but the generator emits
   fully-unrolled straight-line C, so JANNSON3 (n=20000) yields a 20 MB file the C
   compiler can't process in reasonable time. Large problems need emitted C `for` loops
   over the repeated structure instead of unrolling. CONT6-QQ (n~20000) is also blocked
   on this even though it now parses.

Status: 8 problems fully verified (ROSENBR, HS3, HS11, HS21, ALLINITU, ALLINITC,
ROSENMMX, JANNSON4). GAUSSELM/KISSING2/CONT6-QQ parse via the new loop engine but need
the ordering work in item 1; JANNSON3/CONT6-QQ additionally need item 3.
