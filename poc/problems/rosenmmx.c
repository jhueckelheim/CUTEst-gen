/*
 * ROSENMMX - Rosen minmax problem.   classification LQR2-AN-5-4
 *
 * Variables: X1, X2, X3, X4, U  (indices 0..4)
 *
 *   minimize   f(x) = U
 *
 *   subject to (4 constraints, all L-type, i.e. c_i(x) <= 0):
 *
 *   F1: -U - 5*X1 - 5*X2 - 21*X3 + 7*X4
 *         + X1^2 + X2^2 + 2*X3^2 + X4^2  <= 0
 *
 *   F2: -U + 5*X1 - 15*X2 - 11*X3 - 3*X4 - 80
 *         + 11*X1^2 + 11*X2^2 + 12*X3^2 + 11*X4^2  <= 0
 *
 *   F3: -U - 15*X1 - 5*X2 - 21*X3 - 3*X4 - 100
 *         + 11*X1^2 + 21*X2^2 + 12*X3^2 + 21*X4^2  <= 0
 *
 *   F4: -U + 15*X1 - 15*X2 - 21*X3 - 3*X4 - 50
 *         + 11*X1^2 + 11*X2^2 + 12*X3^2 + X4^2  <= 0
 *
 * Derived from CUTEst/sif/ROSENMMX.SIF:
 *   - OBJ group (N-type): linear = U
 *   - Fi groups (L-type): linear parts from GROUPS section, CONSTANTS subtracted,
 *     quadratic elements SQ (v^2) scaled by ESCALE from GROUP USES.
 *   - All variables free (FR DEFAULT).
 *   - No start point specified -> x0 = 0.
 */
#include "cutestc.h"

static const double x0[5] = { 0.0, 0.0, 0.0, 0.0, 0.0 };
static const double xl[5] = { -CUTESTC_INF, -CUTESTC_INF, -CUTESTC_INF, -CUTESTC_INF, -CUTESTC_INF };
static const double xu[5] = {  CUTESTC_INF,  CUTESTC_INF,  CUTESTC_INF,  CUTESTC_INF,  CUTESTC_INF };

static const double cl[4] = { -CUTESTC_INF, -CUTESTC_INF, -CUTESTC_INF, -CUTESTC_INF };
static const double cu[4] = { 0.0, 0.0, 0.0, 0.0 };

static double obj(const double *x)
{
    return x[4]; /* U */
}

static void grad(const double *x, double *g)
{
    (void)x;
    g[0] = 0.0;
    g[1] = 0.0;
    g[2] = 0.0;
    g[3] = 0.0;
    g[4] = 1.0; /* dU/dU */
}

static void hess(const double *x, double *h)
{
    (void)x;
    for (int i = 0; i < 25; i++) h[i] = 0.0;
}

static void cons(const double *x, double *c)
{
    double x1 = x[0], x2 = x[1], x3 = x[2], x4 = x[3], u = x[4];

    c[0] = -u - 5.0*x1 - 5.0*x2 - 21.0*x3 + 7.0*x4
           + x1*x1 + x2*x2 + 2.0*x3*x3 + x4*x4;

    c[1] = -u + 5.0*x1 - 15.0*x2 - 11.0*x3 - 3.0*x4 - 80.0
           + 11.0*x1*x1 + 11.0*x2*x2 + 12.0*x3*x3 + 11.0*x4*x4;

    c[2] = -u - 15.0*x1 - 5.0*x2 - 21.0*x3 - 3.0*x4 - 100.0
           + 11.0*x1*x1 + 21.0*x2*x2 + 12.0*x3*x3 + 21.0*x4*x4;

    c[3] = -u + 15.0*x1 - 15.0*x2 - 21.0*x3 - 3.0*x4 - 50.0
           + 11.0*x1*x1 + 11.0*x2*x2 + 12.0*x3*x3 + x4*x4;
}

static void jac(const double *x, double *J)
{
    double x1 = x[0], x2 = x[1], x3 = x[2], x4 = x[3];

    /* F1: dc/dx1..dx4, dU */
    J[0*5+0] = -5.0  + 2.0*x1;
    J[0*5+1] = -5.0  + 2.0*x2;
    J[0*5+2] = -21.0 + 4.0*x3;
    J[0*5+3] =  7.0  + 2.0*x4;
    J[0*5+4] = -1.0;

    /* F2 */
    J[1*5+0] =  5.0  + 22.0*x1;
    J[1*5+1] = -15.0 + 22.0*x2;
    J[1*5+2] = -11.0 + 24.0*x3;
    J[1*5+3] = -3.0  + 22.0*x4;
    J[1*5+4] = -1.0;

    /* F3 */
    J[2*5+0] = -15.0 + 22.0*x1;
    J[2*5+1] = -5.0  + 42.0*x2;
    J[2*5+2] = -21.0 + 24.0*x3;
    J[2*5+3] = -3.0  + 42.0*x4;
    J[2*5+4] = -1.0;

    /* F4 */
    J[3*5+0] =  15.0 + 22.0*x1;
    J[3*5+1] = -15.0 + 22.0*x2;
    J[3*5+2] = -21.0 + 24.0*x3;
    J[3*5+3] = -3.0  + 2.0*x4;
    J[3*5+4] = -1.0;
}

static const cutestc_problem P = {
    .name = "ROSENMMX", .classif = "LQR2-AN-5-4",
    .n = 5, .m = 4,
    .x0 = x0, .xl = xl, .xu = xu,
    .cl = cl, .cu = cu,
    .obj = obj, .grad = grad, .hess = hess, .cons = cons, .jac = jac,
};

const cutestc_problem *cutestc_get_problem(void) { return &P; }
