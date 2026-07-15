/*
 * ALLINITC - "All in it" verification problem.   classification OOR2-AY-4-1
 *
 *   n=4 variables: X1 (free), X2 ([1,+inf)), X3 ([-1e10,1]), X4 (fixed=2)
 *   m=1 equality constraint: X1^2 + X2^2 - 1 = 0
 *
 * Objective = sum of 12 groups (FT1..FT6 + FNT1..FNT6):
 *
 *   FT1  : TRIVIAL(0)                                  = 0
 *   FT2  : TRIVIAL(X3 - 1)                             = X3 - 1
 *   FT3  : TRIVIAL(X1^2)                               = X1^2
 *   FT4  : TRIVIAL(X2^2 + (X3+X4)^2)                  = X2^2 + (X3+X4)^2
 *   FT5  : TRIVIAL(X4 - 3 + sin^2(X3) + X1^2*X2^2)   = X4-3+sin^2(X3)+X1^2*X2^2
 *   FT6  : TRIVIAL(sin^2(X3))                          = sin^2(X3)
 *   FNT1 : L2(0)                                       = 0
 *   FNT2 : L2(X4 - 1)                                  = (X4-1)^2
 *   FNT3 : L2(X2^2)                                    = X2^4
 *   FNT4 : L2(X3^2 + (X4+X1)^2)                       = (X3^2 + (X4+X1)^2)^2
 *   FNT5 : L2(X1 - 4 + sin^2(X4) + X2^2*X3^2)        = (X1-4+sin^2(X4)+X2^2*X3^2)^2
 *   FNT6 : L2(sin^2(X4))                               = sin^4(X4)
 *
 * Constraint C1 (equality):
 *   TRIVIAL(X1^2 + X2^2 - 1) = 0  =>  c(x) = X1^2 + X2^2 - 1
 *
 * SIF element types:
 *   SQR(x)        = x^2
 *   SQR2(y,z)     = (y+z)^2   [internal var X = Y + Z]
 *   SINSQR(x)     = sin^2(x)
 *   PRODSQR(x,y)  = x^2 * y^2
 *
 * Start point: (0, 0, 0, 2) [X4 fixed at 2, others default to 0]
 */
#include "cutestc.h"
#include <math.h>

static const double x0[4] = { 0.0, 0.0, 0.0, 0.0 };
static const double xl[4] = { -CUTESTC_INF, 1.0, -1.0e10, 2.0 };
static const double xu[4] = {  CUTESTC_INF, CUTESTC_INF, 1.0, 2.0 };

static const double cl[1] = { 0.0 };
static const double cu[1] = { 0.0 };

static double obj(const double *x)
{
    double x1 = x[0], x2 = x[1], x3 = x[2], x4 = x[3];

    double ft1 = 0.0;
    double ft2 = x3 - 1.0;
    double ft3 = x1 * x1;
    double ft4 = x2 * x2 + (x3 + x4) * (x3 + x4);
    double sin3 = sin(x3);
    double ft5 = x4 - 3.0 + sin3 * sin3 + x1 * x1 * x2 * x2;
    double ft6 = sin3 * sin3;

    double fnt1 = 0.0;
    double fnt2_arg = x4 - 1.0;
    double fnt2 = fnt2_arg * fnt2_arg;
    double fnt3_arg = x2 * x2;
    double fnt3 = fnt3_arg * fnt3_arg;
    double fnt4_arg = x3 * x3 + (x4 + x1) * (x4 + x1);
    double fnt4 = fnt4_arg * fnt4_arg;
    double sin4 = sin(x4);
    double fnt5_arg = x1 - 4.0 + sin4 * sin4 + x2 * x2 * x3 * x3;
    double fnt5 = fnt5_arg * fnt5_arg;
    double fnt6 = sin4 * sin4 * sin4 * sin4;

    return ft1 + ft2 + ft3 + ft4 + ft5 + ft6
         + fnt1 + fnt2 + fnt3 + fnt4 + fnt5 + fnt6;
}

static void grad(const double *x, double *g)
{
    double x1 = x[0], x2 = x[1], x3 = x[2], x4 = x[3];

    double sin3 = sin(x3), cos3 = cos(x3);
    double sin4 = sin(x4), cos4 = cos(x4);

    double sin3sq = sin3 * sin3;
    double sin4sq = sin4 * sin4;
    double x1sq = x1 * x1, x2sq = x2 * x2, x3sq = x3 * x3;
    double x34 = x3 + x4;
    double x14 = x4 + x1;

    double fnt4_arg = x3sq + x14 * x14;
    double fnt5_arg = x1 - 4.0 + sin4sq + x2sq * x3sq;

    g[0] = 0.0;
    g[1] = 0.0;
    g[2] = 0.0;
    g[3] = 0.0;

    /* FT2: d/dx3 (x3-1) = 1 */
    g[2] += 1.0;

    /* FT3: d/dx1 (x1^2) = 2*x1 */
    g[0] += 2.0 * x1;

    /* FT4: d/dx2 (x2^2 + (x3+x4)^2) = 2*x2
             d/dx3 = 2*(x3+x4)
             d/dx4 = 2*(x3+x4) */
    g[1] += 2.0 * x2;
    g[2] += 2.0 * x34;
    g[3] += 2.0 * x34;

    /* FT5: d/dx4 1 = 1
             d/dx3 sin^2(x3) = 2*sin3*cos3
             d/dx1 x1^2*x2^2 = 2*x1*x2^2
             d/dx2 x1^2*x2^2 = 2*x1^2*x2 */
    g[3] += 1.0;
    g[2] += 2.0 * sin3 * cos3;
    g[0] += 2.0 * x1 * x2sq;
    g[1] += 2.0 * x1sq * x2;

    /* FT6: d/dx3 sin^2(x3) = 2*sin3*cos3 */
    g[2] += 2.0 * sin3 * cos3;

    /* FNT2: d/dx4 (x4-1)^2 = 2*(x4-1) */
    g[3] += 2.0 * (x4 - 1.0);

    /* FNT3: d/dx2 (x2^2)^2 = 4*x2^3 */
    g[1] += 4.0 * x2 * x2 * x2;

    /* FNT4: d/darg = 2*fnt4_arg; arg = x3^2 + (x4+x1)^2
              d/dx1 = 2*fnt4_arg * 2*(x4+x1)
              d/dx3 = 2*fnt4_arg * 2*x3
              d/dx4 = 2*fnt4_arg * 2*(x4+x1) */
    g[0] += 2.0 * fnt4_arg * 2.0 * x14;
    g[2] += 2.0 * fnt4_arg * 2.0 * x3;
    g[3] += 2.0 * fnt4_arg * 2.0 * x14;

    /* FNT5: d/darg = 2*fnt5_arg; arg = x1 - 4 + sin^2(x4) + x2^2*x3^2
              d/dx1 = 2*fnt5_arg * 1
              d/dx2 = 2*fnt5_arg * 2*x2*x3^2
              d/dx3 = 2*fnt5_arg * 2*x2^2*x3
              d/dx4 = 2*fnt5_arg * 2*sin4*cos4 */
    g[0] += 2.0 * fnt5_arg * 1.0;
    g[1] += 2.0 * fnt5_arg * 2.0 * x2 * x3sq;
    g[2] += 2.0 * fnt5_arg * 2.0 * x2sq * x3;
    g[3] += 2.0 * fnt5_arg * 2.0 * sin4 * cos4;

    /* FNT6: d/dx4 sin^4(x4) = 4*sin^3(x4)*cos(x4) */
    g[3] += 4.0 * sin4 * sin4 * sin4 * cos4;
}

static void hess(const double *x, double *h)
{
    double x1 = x[0], x2 = x[1], x3 = x[2], x4 = x[3];

    double sin3 = sin(x3), cos3 = cos(x3);
    double sin4 = sin(x4), cos4 = cos(x4);

    double sin3sq = sin3 * sin3, cos3sq = cos3 * cos3;
    double sin4sq = sin4 * sin4, cos4sq = cos4 * cos4;
    double x1sq = x1 * x1, x2sq = x2 * x2, x3sq = x3 * x3;
    double x34 = x3 + x4;
    double x14 = x4 + x1;

    double fnt4_arg = x3sq + x14 * x14;
    double fnt5_arg = x1 - 4.0 + sin4sq + x2sq * x3sq;

    for (int i = 0; i < 16; i++) h[i] = 0.0;

#define H(i,j) h[(i)*4+(j)]

    /* FT3: d2/dx1^2 = 2 */
    H(0,0) += 2.0;

    /* FT4: d2/dx2^2 = 2
             d2/dx3^2 = 2
             d2/dx4^2 = 2
             d2/dx3dx4 = 2 */
    H(1,1) += 2.0;
    H(2,2) += 2.0;
    H(3,3) += 2.0;
    H(2,3) += 2.0; H(3,2) += 2.0;

    /* FT5: d2/dx3^2 (sin^2x3) = 2*(cos^2x3 - sin^2x3)
             d2/dx1^2 (x1^2*x2^2) = 2*x2^2
             d2/dx2^2 (x1^2*x2^2) = 2*x1^2
             d2/dx1dx2 (x1^2*x2^2) = 4*x1*x2 */
    H(2,2) += 2.0 * (cos3sq - sin3sq);
    H(0,0) += 2.0 * x2sq;
    H(1,1) += 2.0 * x1sq;
    H(0,1) += 4.0 * x1 * x2; H(1,0) += 4.0 * x1 * x2;

    /* FT6: d2/dx3^2 sin^2(x3) = 2*(cos^2x3 - sin^2x3) */
    H(2,2) += 2.0 * (cos3sq - sin3sq);

    /* FNT2: d2/dx4^2 (x4-1)^2 = 2 */
    H(3,3) += 2.0;

    /* FNT3: d2/dx2^2 (x2^2)^2 = 12*x2^2 */
    H(1,1) += 12.0 * x2sq;

    /* FNT4: L2(arg) where arg = x3^2 + (x4+x1)^2
       Value = arg^2, d(arg^2)/d(xi) = 2*arg * d(arg)/d(xi)
       d2/d(xi)d(xj) = 2*(d(arg)/d(xi))*(d(arg)/d(xj)) + 2*arg*d2(arg)/d(xi)d(xj)
       d(arg)/dx1 = 2*(x4+x1),  d(arg)/dx3 = 2*x3,  d(arg)/dx4 = 2*(x4+x1)
       d2(arg)/dx1^2 = 2, d2(arg)/dx3^2 = 2, d2(arg)/dx4^2 = 2
       d2(arg)/dx1dx4 = 2, d2(arg)/dx3dx4 = 0, d2(arg)/dx1dx3 = 0 */
    {
        double da1 = 2.0 * x14; /* d(arg)/dx1 */
        double da3 = 2.0 * x3;  /* d(arg)/dx3 */
        double da4 = 2.0 * x14; /* d(arg)/dx4 */
        H(0,0) += 2.0 * da1 * da1 + 2.0 * fnt4_arg * 2.0;
        H(1,1) += 0.0;
        H(2,2) += 2.0 * da3 * da3 + 2.0 * fnt4_arg * 2.0;
        H(3,3) += 2.0 * da4 * da4 + 2.0 * fnt4_arg * 2.0;
        H(0,2) += 2.0 * da1 * da3; H(2,0) += 2.0 * da1 * da3;
        H(0,3) += 2.0 * da1 * da4 + 2.0 * fnt4_arg * 2.0;
        H(3,0) += 2.0 * da1 * da4 + 2.0 * fnt4_arg * 2.0;
        H(2,3) += 2.0 * da3 * da4; H(3,2) += 2.0 * da3 * da4;
    }

    /* FNT5: L2(arg) where arg = x1 - 4 + sin^2(x4) + x2^2*x3^2
       d(arg)/dx1 = 1
       d(arg)/dx2 = 2*x2*x3^2
       d(arg)/dx3 = 2*x2^2*x3
       d(arg)/dx4 = 2*sin4*cos4
       d2(arg)/dx1^2 = 0
       d2(arg)/dx2^2 = 2*x3^2
       d2(arg)/dx3^2 = 2*x2^2
       d2(arg)/dx4^2 = 2*(cos4^2 - sin4^2)
       d2(arg)/dx2dx3 = 4*x2*x3
       others = 0
    */
    {
        double da1 = 1.0;
        double da2 = 2.0 * x2 * x3sq;
        double da3 = 2.0 * x2sq * x3;
        double da4 = 2.0 * sin4 * cos4;
        H(0,0) += 2.0 * da1 * da1;
        H(1,1) += 2.0 * da2 * da2 + 2.0 * fnt5_arg * 2.0 * x3sq;
        H(2,2) += 2.0 * da3 * da3 + 2.0 * fnt5_arg * 2.0 * x2sq;
        H(3,3) += 2.0 * da4 * da4 + 2.0 * fnt5_arg * 2.0 * (cos4sq - sin4sq);
        H(0,1) += 2.0 * da1 * da2; H(1,0) += 2.0 * da1 * da2;
        H(0,2) += 2.0 * da1 * da3; H(2,0) += 2.0 * da1 * da3;
        H(0,3) += 2.0 * da1 * da4; H(3,0) += 2.0 * da1 * da4;
        H(1,2) += 2.0 * da2 * da3 + 2.0 * fnt5_arg * 4.0 * x2 * x3;
        H(2,1) += 2.0 * da2 * da3 + 2.0 * fnt5_arg * 4.0 * x2 * x3;
        H(1,3) += 2.0 * da2 * da4; H(3,1) += 2.0 * da2 * da4;
        H(2,3) += 2.0 * da3 * da4; H(3,2) += 2.0 * da3 * da4;
    }

    /* FNT6: sin^4(x4)
       d/dx4 = 4*sin^3(x4)*cos(x4)
       d2/dx4^2 = 12*sin^2(x4)*cos^2(x4) - 4*sin^4(x4)
                = 4*sin^2(x4)*(3*cos^2(x4) - sin^2(x4)) */
    H(3,3) += 4.0 * sin4sq * (3.0 * cos4sq - sin4sq);

#undef H
}

static void cons(const double *x, double *c)
{
    c[0] = x[0] * x[0] + x[1] * x[1] - 1.0;
}

static void jac(const double *x, double *J)
{
    J[0] = 2.0 * x[0];
    J[1] = 2.0 * x[1];
    J[2] = 0.0;
    J[3] = 0.0;
}

static const cutestc_problem P = {
    .name = "ALLINITC", .classif = "OOR2-AY-4-1",
    .n = 4, .m = 1,
    .x0 = x0, .xl = xl, .xu = xu,
    .cl = cl, .cu = cu,
    .obj = obj, .grad = grad, .hess = hess, .cons = cons, .jac = jac,
};

const cutestc_problem *cutestc_get_problem(void) { return &P; }
