/*
 * HS21 - Hock & Schittkowski problem 21.   classification QLR2-AN-2-1
 *
 *   minimize   f(x) = 0.01*x1^2 + x2^2 - 100
 *   subject to c(x) = 10*x1 - x2 - 10 >= 0
 *              2 <= x1 <= 50,  -50 <= x2 <= 50
 *
 * Derived directly from CUTEst/sif/HS21.SIF:
 *   Element type SQ: f(v1) = v1^2.
 *   OBJ group (N): no linear terms, constant = 100 (subtracted).
 *     E1 maps V1->X1 with ESCALE 0.01, E2 maps V1->X2 with ESCALE 1.0 (default).
 *     OBJ = 0.01*x1^2 + x2^2 - 100.
 *   CON1 group (G, >= 0): linear 10*x1 - 1*x2, constant = 10 (subtracted).
 *     CON1 = 10*x1 - x2 - 10 >= 0.
 */
#include "cutestc.h"

static const double x0[2] = { -1.0, -1.0 };
static const double xl[2] = {  2.0, -50.0 };
static const double xu[2] = { 50.0,  50.0 };

static const double cl[1] = { 0.0 };
static const double cu[1] = { CUTESTC_INF };

static double obj(const double *x)
{
    return 0.01 * x[0] * x[0] + x[1] * x[1] - 100.0;
}

static void grad(const double *x, double *g)
{
    g[0] = 0.02 * x[0];
    g[1] = 2.0  * x[1];
}

static void hess(const double *x, double *h)
{
    (void)x;
    h[0] = 0.02; h[1] = 0.0;
    h[2] = 0.0;  h[3] = 2.0;
}

static void cons(const double *x, double *c)
{
    c[0] = 10.0 * x[0] - x[1] - 10.0;
}

static void jac(const double *x, double *J)
{
    (void)x;
    J[0] = 10.0;  /* dc/dx1 */
    J[1] = -1.0;  /* dc/dx2 */
}

static const cutestc_problem P = {
    .name = "HS21", .classif = "QLR2-AN-2-1",
    .n = 2, .m = 1,
    .x0 = x0, .xl = xl, .xu = xu,
    .cl = cl, .cu = cu,
    .obj = obj, .grad = grad, .hess = hess, .cons = cons, .jac = jac,
};

const cutestc_problem *cutestc_get_problem(void) { return &P; }
