/*
 * ROSENBR - Rosenbrock "banana valley" problem.   classification SUR2-AN-2-0
 *
 *   minimize   f(x) = 100*(x2 - x1^2)^2 + (x1 - 1)^2
 *   subject to x1, x2 free
 *
 * Derived directly from CUTEst/sif/ROSENBR.SIF:
 *   element SQ(V1) = V1^2  (so E1 = X1^2).
 *   group type L2: squares the argument, i.e. group_value = arg^2.
 *
 *   G1: linear = X2*1.0, SCALE = 0.01, element E1 with ESCALE = -1.0.
 *       arg_G1 = X2 + (-1.0)*X1^2 = X2 - X1^2
 *       SCALE acts as GSCALE = 1/0.01 = 100 on the group value (see HS3 note).
 *       contribution = 100 * (X2 - X1^2)^2
 *
 *   G2: linear = X1*1.0, constant = 1.0 (subtracted inside arg), L2 type.
 *       arg_G2 = X1 - 1.0
 *       contribution = (X1 - 1)^2
 *
 *   f = 100*(X2 - X1^2)^2 + (X1 - 1)^2
 *
 *   Start point: x0 = (-1.2, 1.0), bounds: free.
 */
#include "cutestc.h"
#include <math.h>

static const double x0[2] = { -1.2, 1.0 };
static const double xl[2] = { -CUTESTC_INF, -CUTESTC_INF };
static const double xu[2] = {  CUTESTC_INF,  CUTESTC_INF };

static double obj(const double *x)
{
    double a = x[1] - x[0] * x[0];
    double b = x[0] - 1.0;
    return 100.0 * a * a + b * b;
}

static void grad(const double *x, double *g)
{
    double a = x[1] - x[0] * x[0];
    double b = x[0] - 1.0;
    g[0] = 100.0 * 2.0 * a * (-2.0 * x[0]) + 2.0 * b;
    g[1] = 100.0 * 2.0 * a;
}

static void hess(const double *x, double *h)
{
    double a = x[1] - x[0] * x[0];
    h[0] = 100.0 * 2.0 * (-2.0 * x[0]) * (-2.0 * x[0]) + 100.0 * 2.0 * a * (-2.0) + 2.0;
    h[1] = 100.0 * 2.0 * (-2.0 * x[0]);
    h[2] = h[1];
    h[3] = 100.0 * 2.0;
}

static const cutestc_problem P = {
    .name = "ROSENBR", .classif = "SUR2-AN-2-0",
    .n = 2, .m = 0,
    .x0 = x0, .xl = xl, .xu = xu,
    .cl = NULL, .cu = NULL,
    .obj = obj, .grad = grad, .hess = hess, .cons = NULL, .jac = NULL,
};

const cutestc_problem *cutestc_get_problem(void) { return &P; }
