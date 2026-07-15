/*
 * equiv_test.c - equivalence checker between reference CUTEst and CUTEst-C.
 *
 * For a single problem it compares, at the SIF start point and at many
 * randomized in-bounds points:
 *
 *     objective value   f(x)
 *     objective grad    g(x)          (CUTEST_ugr / CUTEST_cgr)
 *     objective Hessian H(x)          (CUTEST_udh / CUTEST_cdh with y = 0)
 *     constraints       c(x)          (CUTEST_cfn)          [if m > 0]
 *     Jacobian          J(x)          (CUTEST_cgr)          [if m > 0]
 *
 * The reference side needs the decoded problem: this executable is linked
 * against the problem's ELFUN/GROUP/RANGE objects + libcutest_double.a, and
 * reads OUTSDIF.d at run time. The CUTEst-C side is the problem .c file that
 * implements cutestc_get_problem().
 *
 * Usage:  ./equiv_test [OUTSDIF.d] [num_random_points] [seed]
 * Exit code 0 = all checks pass, 1 = at least one mismatch, 2 = setup error.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "cutest_c.h"   /* reference (Fortran) CUTEst C interface */
#include "cutestc.h"    /* CUTEst-C self-contained problem API     */

/* ---- tolerance --------------------------------------------------------- */
/* pass if |a-b| <= ATOL + RTOL*max(|a|,|b|) */
#define ATOL 1e-9
#define RTOL 1e-9

/*
 * Dense-Hessian guard. The reference (CUTEST_udh/cdh) and the C `hess` both
 * produce a dense n x n matrix, which is O(n^2) memory/time and does not scale
 * to large problems (e.g. n=20000 -> ~3 GB per matrix). When n exceeds this
 * threshold the dense Hessian check is skipped (reported as SKIP, not failed).
 * Override at run time with --hess-max=<N>, or disable the skip with a huge N.
 * f / grad / cons / jac are still fully checked.
 */
#define HESS_MAX_DEFAULT 2000
static long g_hess_max = HESS_MAX_DEFAULT;

static int close_enough(double a, double b)
{
    double diff = fabs(a - b);
    double scale = fabs(a) > fabs(b) ? fabs(a) : fabs(b);
    return diff <= ATOL + RTOL * scale;
}

/* worst relative/absolute error over an array, and index of the worst */
static double max_err(const double *a, const double *b, int len, int *worst)
{
    double worst_err = 0.0;
    *worst = -1;
    for (int i = 0; i < len; i++) {
        double diff = fabs(a[i] - b[i]);
        double scale = fabs(a[i]) > fabs(b[i]) ? fabs(a[i]) : fabs(b[i]);
        double err = diff / (ATOL + RTOL * (scale > 0 ? scale : 1.0));
        if (err > worst_err) { worst_err = err; *worst = i; }
    }
    return worst_err;
}

/* uniform sample in [lo, hi], clamping CUTEst infinities to a finite box */
static double sample(double lo, double hi)
{
    const double BIG = 10.0;   /* box half-width when a bound is infinite */
    if (lo <= -CUTESTC_INF) lo = -BIG;
    if (hi >=  CUTESTC_INF) hi =  BIG;
    if (hi < lo) { double t = lo; lo = hi; hi = t; }
    double u = (double)rand() / (double)RAND_MAX;
    return lo + u * (hi - lo);
}

/* ---- one comparison at a point ----------------------------------------- */
/* returns number of failed checks at this point */
static int check_point(const cutestc_problem *p, const double *x,
                       const char *label, int verbose)
{
    integer status, n = p->n, m = p->m, lh1 = p->n;
    int fails = 0;
    int worst;
    double err;

    /* skip the O(n^2) dense Hessian on large problems */
    int check_hess = (p->hess != NULL) && ((long)n <= g_hess_max);

    double *gref = malloc(n * sizeof(double));
    double *href = check_hess ? malloc((size_t)n * n * sizeof(double)) : NULL;
    double *cref = m ? malloc(m * sizeof(double)) : NULL;
    double *jref = m ? malloc((size_t)m * n * sizeof(double)) : NULL;

    double *gc = malloc(n * sizeof(double));
    double *hc = check_hess ? malloc((size_t)n * n * sizeof(double)) : NULL;
    double *cc = m ? malloc(m * sizeof(double)) : NULL;
    double *jc = m ? malloc((size_t)m * n * sizeof(double)) : NULL;

    double *y = m ? calloc(m, sizeof(double)) : NULL; /* multipliers = 0 */

    /* -------- reference values -------- */
    double fref;
    if (m == 0) {
        CUTEST_ufn_c(&status, &n, x, &fref);
        CUTEST_ugr_c(&status, &n, x, gref);
        if (check_hess) CUTEST_udh_c(&status, &n, x, &lh1, href);
    } else {
        CUTEST_cfn_c(&status, &n, &m, x, &fref, cref);
        logical grlagf = 0, jtrans = 0;
        /* cgr: objective gradient in gref, Jacobian in jref (row-major in _c API) */
        CUTEST_cgr_c(&status, &n, &m, x, y, &grlagf, gref, &jtrans, &m, &n, jref);
        /* cdh with y = 0 -> Hessian of the objective only */
        if (check_hess) CUTEST_cdh_c(&status, &n, &m, x, y, &lh1, href);
    }

    /* -------- CUTEst-C values -------- */
    double fc = p->obj(x);
    p->grad(x, gc);
    if (check_hess) p->hess(x, hc);
    if (m) { p->cons(x, cc); if (p->jac) p->jac(x, jc); }

    /* -------- compare -------- */
    if (!close_enough(fref, fc)) {
        fails++;
        printf("  [%s] f mismatch: ref=%.15g  c=%.15g  (|d|=%.3g)\n",
               label, fref, fc, fabs(fref - fc));
    } else if (verbose) {
        printf("  [%s] f ok: %.15g\n", label, fc);
    }

    err = max_err(gref, gc, n, &worst);
    if (err > 1.0) {
        fails++;
        printf("  [%s] grad mismatch at [%d]: ref=%.15g c=%.15g (err=%.2e x tol)\n",
               label, worst, gref[worst], gc[worst], err);
    } else if (verbose) {
        printf("  [%s] grad ok (worst err=%.2e x tol)\n", label, err);
    }

    if (check_hess) {
        err = max_err(href, hc, n * n, &worst);
        if (err > 1.0) {
            fails++;
            printf("  [%s] hess mismatch at [%d,%d]: ref=%.15g c=%.15g (err=%.2e x tol)\n",
                   label, worst / n, worst % n, href[worst], hc[worst], err);
        } else if (verbose) {
            printf("  [%s] hess ok (worst err=%.2e x tol)\n", label, err);
        }
    } else if (p->hess && verbose) {
        printf("  [%s] hess SKIPPED (n=%d > hess-max=%ld; O(n^2) dense check)\n",
               label, n, g_hess_max);
    }

    if (m) {
        err = max_err(cref, cc, m, &worst);
        if (err > 1.0) {
            fails++;
            printf("  [%s] cons mismatch at [%d]: ref=%.15g c=%.15g (err=%.2e x tol)\n",
                   label, worst, cref[worst], cc[worst], err);
        } else if (verbose) {
            printf("  [%s] cons ok (worst err=%.2e x tol)\n", label, err);
        }
        if (p->jac) {
            err = max_err(jref, jc, m * n, &worst);
            if (err > 1.0) {
                fails++;
                printf("  [%s] jac mismatch at [%d,%d]: ref=%.15g c=%.15g (err=%.2e x tol)\n",
                       label, worst / n, worst % n, jref[worst], jc[worst], err);
            } else if (verbose) {
                printf("  [%s] jac ok (worst err=%.2e x tol)\n", label, err);
            }
        }
    }

    free(gref); free(href); free(cref); free(jref);
    free(gc); free(hc); free(cc); free(jc); free(y);
    return fails;
}

/* verify the C problem metadata (bounds, start point) matches the reference */
static int check_setup(const cutestc_problem *p, const double *x0,
                       const double *bl, const double *bu)
{
    int fails = 0, worst;
    if (max_err(p->x0, x0, p->n, &worst) > 1.0) {
        printf("  x0 mismatch at [%d]: ref=%.15g c=%.15g\n",
               worst, x0[worst], p->x0[worst]);
        fails++;
    }
    if (max_err(p->xl, bl, p->n, &worst) > 1.0) {
        printf("  lower-bound mismatch at [%d]: ref=%.15g c=%.15g\n",
               worst, bl[worst], p->xl[worst]);
        fails++;
    }
    if (max_err(p->xu, bu, p->n, &worst) > 1.0) {
        printf("  upper-bound mismatch at [%d]: ref=%.15g c=%.15g\n",
               worst, bu[worst], p->xu[worst]);
        fails++;
    }
    return fails;
}

int main(int argc, char **argv)
{
    /* collect positional args, and honor --hess-max=<N> in any position */
    const char *pos[3] = { NULL, NULL, NULL };
    int np = 0;
    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "--hess-max=", 11) == 0) {
            g_hess_max = atol(argv[i] + 11);
        } else if (np < 3) {
            pos[np++] = argv[i];
        }
    }
    /* env var override (lets run_equiv.sh set it without touching arg order) */
    const char *env = getenv("CUTESTC_HESS_MAX");
    if (env && *env) g_hess_max = atol(env);

    const char *fname = pos[0] ? pos[0] : "OUTSDIF.d";
    int npts = pos[1] ? atoi(pos[1]) : 100;
    unsigned seed = pos[2] ? (unsigned)atoi(pos[2]) : 12345u;
    srand(seed);

    const cutestc_problem *p = cutestc_get_problem();

    /* ---- set up the reference problem and pull its dimensions/bounds ---- */
    integer status, input = 55, out = 6, buffer = 77, n, m;
    FORTRAN_open_c(&input, fname, &status);
    if (status != 0) { fprintf(stderr, "cannot open %s\n", fname); return 2; }
    CUTEST_cdimen_c(&status, &input, &n, &m);

    if (n != p->n || m != p->m) {
        printf("FAIL %s: dimension mismatch  ref n=%d m=%d  vs  c n=%d m=%d\n",
               p->name, n, m, p->n, p->m);
        return 1;
    }

    double *x0 = malloc(n * sizeof(double));
    double *bl = malloc(n * sizeof(double));
    double *bu = malloc(n * sizeof(double));

    if (m == 0) {
        CUTEST_usetup_c(&status, &input, &out, &buffer, &n, x0, bl, bu);
    } else {
        double *v = calloc(m, sizeof(double));
        double *cl = malloc(m * sizeof(double)), *cu = malloc(m * sizeof(double));
        logical *equ = malloc(m * sizeof(logical)), *lin = malloc(m * sizeof(logical));
        integer eo = 1, lo = 1, vo = 1;
        CUTEST_csetup_c(&status, &input, &out, &buffer, &n, &m, x0, bl, bu,
                        v, cl, cu, equ, lin, &eo, &lo, &vo);
        free(v); free(cl); free(cu); free(equ); free(lin);
    }
    if (status != 0) { fprintf(stderr, "setup failed (status=%d)\n", status); return 2; }

    printf("== %s (%s)  n=%d m=%d ==\n", p->name, p->classif, n, m);

    int total_fails = check_setup(p, x0, bl, bu);

    /* test at the start point (verbose) then at random points (quiet) */
    total_fails += check_point(p, x0, "x0", 1);

    double *x = malloc(n * sizeof(double));
    for (int t = 0; t < npts; t++) {
        for (int i = 0; i < n; i++) x[i] = sample(bl[i], bu[i]);
        char lbl[32];
        snprintf(lbl, sizeof lbl, "rand%d", t);
        total_fails += check_point(p, x, lbl, 0);
    }

    free(x0); free(bl); free(bu); free(x);

    if (total_fails == 0) {
        printf("PASS %s: all checks agree (%d random points, tol atol=%g rtol=%g)\n",
               p->name, npts, ATOL, RTOL);
        return 0;
    }
    printf("FAIL %s: %d mismatched check(s)\n", p->name, total_fails);
    return 1;
}
