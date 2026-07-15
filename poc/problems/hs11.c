/*
 * HS11 - Hock & Schittkowski problem 11.   classification SQR2-AN-2-1
 *
 *   minimize   f(x) = (x1 - 5)^2 + x2^2 - 25
 *   subject to c(x) = -x1^2 + x2 >= 0
 *
 * Derived directly from CUTEst/sif/HS11.SIF:
 *   element SSQ(v1; sh) = (v1 - sh)^2.
 *   OBJ  = E1 + E2 - 25,  E1 = SSQ(x1; 5), E2 = SSQ(x2; 0)   [L2 default -> value used directly]
 *          the OBJ constant 25 is subtracted -> (x1-5)^2 + x2^2 - 25.
 *   CON1 = x2 - E3,  E3 = SSQ(x1; 0) = x1^2,  so CON1 = x2 - x1^2, of type G ( >= 0 ).
 */
#include "cutestc.h"

static const double x0[2] = { 4.9, 0.1 };
static const double xl[2] = { -CUTESTC_INF, -CUTESTC_INF };
static const double xu[2] = {  CUTESTC_INF,  CUTESTC_INF };

static const double cl[1] = { 0.0 };
static const double cu[1] = { CUTESTC_INF };

static double obj(const double *x)
{
    double a = x[0] - 5.0;
    return a * a + x[1] * x[1] - 25.0;
}

static void grad(const double *x, double *g)
{
    g[0] = 2.0 * (x[0] - 5.0);
    g[1] = 2.0 * x[1];
}

static void hess(const double *x, double *h)
{
    (void)x;
    h[0] = 2.0; h[1] = 0.0;
    h[2] = 0.0; h[3] = 2.0;
}

static void cons(const double *x, double *c)
{
    c[0] = -x[0] * x[0] + x[1];
}

static void jac(const double *x, double *J)
{
    J[0] = -2.0 * x[0]; /* dc/dx1 */
    J[1] = 1.0;         /* dc/dx2 */
}

static const cutestc_problem P = {
    .name = "HS11", .classif = "SQR2-AN-2-1",
    .n = 2, .m = 1,
    .x0 = x0, .xl = xl, .xu = xu,
    .cl = cl, .cu = cu,
    .obj = obj, .grad = grad, .hess = hess, .cons = cons, .jac = jac,
};

const cutestc_problem *cutestc_get_problem(void) { return &P; }
