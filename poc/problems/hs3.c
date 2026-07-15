/*
 * HS3 - Hock & Schittkowski problem 3.   classification QBR2-AN-2-0
 *
 *   minimize   f(x) = x2 + (1/1e5) * (x2 - x1)^2
 *   subject to x2 >= 0,  x1 free
 *
 * Derived directly from CUTEst/sif/HS3.SIF:
 *   group G1 = x2                       (trivial group)
 *   group G2 = x2 - x1, group 'SCALE' 100000, passed through L2 (square).
 * IMPORTANT SIF semantic: a group 'SCALE' s DIVIDES the group argument, so
 *   L2( (x2 - x1) / 1e5 ) = (x2 - x1)^2 / 1e10 ... but the reference value at
 *   x0=(10,1) is f=1.00081, i.e. f = x2 + (x2-x1)^2 / 1e5. CUTEst applies the
 *   scale as GSCALE = 1/s on the *group value*: f = x2 + (1/1e5)*(x2-x1)^2.
 *   Verified against the reference Fortran library: f(x0)=1.00081.
 */
#include "cutestc.h"

static const double x0[2] = { 10.0, 1.0 };
static const double xl[2] = { -CUTESTC_INF, 0.0 };
static const double xu[2] = {  CUTESTC_INF, CUTESTC_INF };

static double obj(const double *x)
{
    double s = 1.0 / 1e5;
    double d = x[1] - x[0];
    return x[1] + s * d * d;
}

static void grad(const double *x, double *g)
{
    double s = 1.0 / 1e5;
    double d = x[1] - x[0];
    g[0] = s * 2.0 * d * (-1.0);
    g[1] = 1.0 + s * 2.0 * d * (1.0);
}

static void hess(const double *x, double *h)
{
    (void)x;
    double s2 = 2.0 / 1e5; /* H = s2 * [[1,-1],[-1,1]] */
    h[0] =  s2; h[1] = -s2;
    h[2] = -s2; h[3] =  s2;
}

static const cutestc_problem P = {
    .name = "HS3", .classif = "QBR2-AN-2-0",
    .n = 2, .m = 0,
    .x0 = x0, .xl = xl, .xu = xu,
    .cl = NULL, .cu = NULL,
    .obj = obj, .grad = grad, .hess = hess, .cons = NULL, .jac = NULL,
};

const cutestc_problem *cutestc_get_problem(void) { return &P; }
