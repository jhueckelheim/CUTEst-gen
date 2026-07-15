/*
 * ALLINITU - "All in it" problem.   classification OUR2-AY-4-0
 *
 * Source: N. Gould, private communication. SIF input: Nick Gould, June 1990.
 *
 * 4 variables (X1..X4), all free, no constraints.
 * Start point: x0 = (0, 0, 0, 0) (not specified in SIF -> default 0).
 *
 * Groups FT1-FT6 use TRIVIAL (identity) group type; FNT1-FNT6 use L2 (square).
 *
 * Objective = sum of all group values:
 *
 *   FT1  (TRIVIAL, no terms)       : 0
 *   FT2  (TRIVIAL, arg=X3-1)       : X3 - 1
 *   FT3  (TRIVIAL, +SQR(X1))       : X1^2
 *   FT4  (TRIVIAL, +SQR(X2)+SQR2(X3,X4))  : X2^2 + (X3+X4)^2
 *   FT5  (TRIVIAL, arg=X4-3+SINSQR(X3)+PRODSQR(X1,X2)) : X4-3+sin^2(X3)+X1^2*X2^2
 *   FT6  (TRIVIAL, +SINSQR(X3))    : sin^2(X3)
 *   FNT1 (L2, no terms)            : 0
 *   FNT2 (L2, arg=X4-1)            : (X4-1)^2
 *   FNT3 (L2, +SQR(X2))            : (X2^2)^2 = X2^4
 *   FNT4 (L2, +SQR(X3)+SQR2(X4,X1)): (X3^2 + (X4+X1)^2)^2
 *   FNT5 (L2, arg=X1-4+SINSQR(X4)+PRODSQR(X2,X3)): (X1-4+sin^2(X4)+X2^2*X3^2)^2
 *   FNT6 (L2, +SINSQR(X4))         : (sin^2(X4))^2 = sin^4(X4)
 *
 * Element formulas (from ELEMENTS section):
 *   SQR(X)      = X^2
 *   SQR2(Y,Z)   = (Y+Z)^2   [internal var X = Y+Z]
 *   SINSQR(X)   = sin^2(X)
 *   PRODSQR(X,Y)= X^2 * Y^2
 */
#include "cutestc.h"
#include <math.h>

static const double x0[4] = { 0.0, 0.0, 0.0, 0.0 };
static const double xl[4] = { -CUTESTC_INF, -CUTESTC_INF, -CUTESTC_INF, -CUTESTC_INF };
static const double xu[4] = {  CUTESTC_INF,  CUTESTC_INF,  CUTESTC_INF,  CUTESTC_INF };

static double obj(const double *x)
{
    double x1 = x[0], x2 = x[1], x3 = x[2], x4 = x[3];

    double ft2  = x3 - 1.0;
    double ft3  = x1 * x1;
    double ft4  = x2 * x2 + (x3 + x4) * (x3 + x4);
    double ft5  = x4 - 3.0 + sin(x3) * sin(x3) + x1 * x1 * x2 * x2;
    double ft6  = sin(x3) * sin(x3);

    double fnt2 = (x4 - 1.0) * (x4 - 1.0);
    double fnt3 = x2 * x2 * x2 * x2;
    double tmp4 = x3 * x3 + (x4 + x1) * (x4 + x1);
    double fnt4 = tmp4 * tmp4;
    double tmp5 = x1 - 4.0 + sin(x4) * sin(x4) + x2 * x2 * x3 * x3;
    double fnt5 = tmp5 * tmp5;
    double s4   = sin(x4);
    double fnt6 = s4 * s4 * s4 * s4;

    return ft2 + ft3 + ft4 + ft5 + ft6 + fnt2 + fnt3 + fnt4 + fnt5 + fnt6;
}

static void grad(const double *x, double *g)
{
    double x1 = x[0], x2 = x[1], x3 = x[2], x4 = x[3];

    double s3 = sin(x3), c3 = cos(x3);
    double s4 = sin(x4), c4 = cos(x4);

    double tmp4 = x3 * x3 + (x4 + x1) * (x4 + x1);
    double tmp5 = x1 - 4.0 + s4 * s4 + x2 * x2 * x3 * x3;

    /* df/dx1 */
    /* FT3: 2*x1 */
    /* FT5: 2*x1*x2^2 */
    /* FNT4: 2*tmp4 * 2*(x4+x1) = 4*tmp4*(x1+x4) */
    /* FNT5: 2*tmp5 * 1 */
    g[0] = 2.0 * x1
         + 2.0 * x1 * x2 * x2
         + 4.0 * tmp4 * (x1 + x4)
         + 2.0 * tmp5;

    /* df/dx2 */
    /* FT4: 2*x2 */
    /* FT5: 2*x1^2*x2 */
    /* FNT3: 4*x2^3 */
    /* FNT5: 2*tmp5 * 2*x2*x3^2 */
    g[1] = 2.0 * x2
         + 2.0 * x1 * x1 * x2
         + 4.0 * x2 * x2 * x2
         + 2.0 * tmp5 * 2.0 * x2 * x3 * x3;

    /* df/dx3 */
    /* FT2: 1 */
    /* FT4: 2*(x3+x4) */
    /* FT5: 2*sin(x3)*cos(x3) */
    /* FT6: 2*sin(x3)*cos(x3) */
    /* FNT4: 2*tmp4 * 2*x3 */
    /* FNT5: 2*tmp5 * 2*x2^2*x3 */
    g[2] = 1.0
         + 2.0 * (x3 + x4)
         + 2.0 * s3 * c3
         + 2.0 * s3 * c3
         + 4.0 * tmp4 * x3
         + 2.0 * tmp5 * 2.0 * x2 * x2 * x3;

    /* df/dx4 */
    /* FT4: 2*(x3+x4) */
    /* FT5: 1 */
    /* FNT2: 2*(x4-1) */
    /* FNT4: 2*tmp4 * 2*(x4+x1) */
    /* FNT5: 2*tmp5 * 2*sin(x4)*cos(x4) */
    /* FNT6: 4*sin^3(x4)*cos(x4) */
    g[3] = 2.0 * (x3 + x4)
         + 1.0
         + 2.0 * (x4 - 1.0)
         + 4.0 * tmp4 * (x1 + x4)
         + 2.0 * tmp5 * 2.0 * s4 * c4
         + 4.0 * s4 * s4 * s4 * c4;
}

static void hess(const double *x, double *h)
{
    double x1 = x[0], x2 = x[1], x3 = x[2], x4 = x[3];

    double s3 = sin(x3), c3 = cos(x3);
    double s4 = sin(x4), c4 = cos(x4);

    double tmp4 = x3 * x3 + (x4 + x1) * (x4 + x1);
    double tmp5 = x1 - 4.0 + s4 * s4 + x2 * x2 * x3 * x3;

    /* H[i*4+j] = d2f/dxi dxj */

    /* H[0,0] = d2f/dx1^2 */
    /* FT3: 2 */
    /* FT5: 2*x2^2 */
    /* FNT4: 4*(x1+x4)^2 * 2 + ... wait, 4*tmp4 + 4*(x1+x4)*(2*(x1+x4))... */
    /* d/dx1 [4*tmp4*(x1+x4)] = 4*(d(tmp4)/dx1)*(x1+x4) + 4*tmp4*(1) */
    /* d(tmp4)/dx1 = 2*(x4+x1) => 4*2*(x1+x4)^2 + 4*tmp4 */
    /* FNT5: 2 */
    h[0*4+0] = 2.0
             + 2.0 * x2 * x2
             + 8.0 * (x1 + x4) * (x1 + x4) + 4.0 * tmp4
             + 2.0;

    /* H[0,1] = d2f/dx1 dx2 */
    /* FT5: 4*x1*x2 */
    /* FNT5: 2 * 2*x2*x3^2 */
    h[0*4+1] = 4.0 * x1 * x2
             + 4.0 * x2 * x3 * x3;
    h[1*4+0] = h[0*4+1];

    /* H[0,2] = d2f/dx1 dx3 */
    /* FNT4: d/dx3 [4*tmp4*(x1+x4)] = 4*(2*x3)*(x1+x4) */
    /* FNT5: 2 * 2*x2^2*x3 */
    h[0*4+2] = 8.0 * x3 * (x1 + x4)
             + 4.0 * x2 * x2 * x3;
    h[2*4+0] = h[0*4+2];

    /* H[0,3] = d2f/dx1 dx4 */
    /* FNT4: d/dx4 [4*tmp4*(x1+x4)] = 4*(2*(x4+x1))*(x1+x4) + 4*tmp4*(1)
           = 8*(x1+x4)^2 + 4*tmp4 */
    /* FNT5: 2 * 2*s4*c4 */
    h[0*4+3] = 8.0 * (x1 + x4) * (x1 + x4) + 4.0 * tmp4
             + 4.0 * s4 * c4;
    h[3*4+0] = h[0*4+3];

    /* H[1,1] = d2f/dx2^2 */
    /* FT4: 2 */
    /* FT5: 2*x1^2 */
    /* FNT3: 12*x2^2 */
    /* FNT5: 2*(2*x2*x3^2)^2 ... wait */
    /* d/dx2 [2*tmp5 * 2*x2*x3^2] = 2*(2*x2*x3^2)*(2*x2*x3^2) + 2*tmp5*(2*x3^2) */
    /* = 8*x2^2*x3^4 + 4*tmp5*x3^2 */
    h[1*4+1] = 2.0
             + 2.0 * x1 * x1
             + 12.0 * x2 * x2
             + 8.0 * x2 * x2 * x3 * x3 * x3 * x3 + 4.0 * tmp5 * x3 * x3;

    /* H[1,2] = d2f/dx2 dx3 */
    /* FT4: 0 */
    /* FNT5: d/dx3 [4*tmp5*x2*x3^2] */
    /* = 4*x2*(2*x2^2*x3)*x3^2 + 4*tmp5*x2*(2*x3) -- wait let me redo */
    /* df/dx2 = ... + 4*tmp5*x2*x3^2 */
    /* d/dx3 [4*tmp5*x2*x3^2] = 4*x2*(d(tmp5)/dx3)*x3^2 + 4*tmp5*x2*(2*x3) */
    /* d(tmp5)/dx3 = 2*x2^2*x3 */
    /* = 4*x2*(2*x2^2*x3)*x3^2 + 8*tmp5*x2*x3 */
    /* = 8*x2^3*x3^3 + 8*tmp5*x2*x3 */
    h[1*4+2] = 8.0 * x2 * x2 * x2 * x3 * x3 * x3 + 8.0 * tmp5 * x2 * x3;
    h[2*4+1] = h[1*4+2];

    /* H[1,3] = d2f/dx2 dx4 */
    /* FNT5: d/dx4 [4*tmp5*x2*x3^2] = 4*x2*x3^2 * d(tmp5)/dx4 */
    /* d(tmp5)/dx4 = 2*s4*c4 */
    /* = 8*x2*x3^2*s4*c4 */
    h[1*4+3] = 8.0 * x2 * x3 * x3 * s4 * c4;
    h[3*4+1] = h[1*4+3];

    /* H[2,2] = d2f/dx3^2 */
    /* FT4: 2 */
    /* FT5: 2*(c3^2 - s3^2) */
    /* FT6: 2*(c3^2 - s3^2) */
    /* FNT4: d/dx3 [4*tmp4*x3] = 4*(2*x3)*x3 + 4*tmp4 = 8*x3^2 + 4*tmp4 */
    /* FNT5: d/dx3 [4*tmp5*x2^2*x3] = 4*x2^2*(2*x2^2*x3)*x3 + 4*tmp5*x2^2 */
    /*      = 8*x2^4*x3^2 + 4*tmp5*x2^2 */
    h[2*4+2] = 2.0
             + 2.0 * (c3 * c3 - s3 * s3)
             + 2.0 * (c3 * c3 - s3 * s3)
             + 8.0 * x3 * x3 + 4.0 * tmp4
             + 8.0 * x2 * x2 * x2 * x2 * x3 * x3 + 4.0 * tmp5 * x2 * x2;

    /* H[2,3] = d2f/dx3 dx4 */
    /* FT4: 2 */
    /* FNT4: d/dx4 [4*tmp4*x3] = 4*x3*d(tmp4)/dx4 = 4*x3*2*(x4+x1) = 8*x3*(x1+x4) */
    /* FNT5: d/dx4 [4*tmp5*x2^2*x3] = 4*x2^2*x3 * 2*s4*c4 = 8*x2^2*x3*s4*c4 */
    h[2*4+3] = 2.0
             + 8.0 * x3 * (x1 + x4)
             + 8.0 * x2 * x2 * x3 * s4 * c4;
    h[3*4+2] = h[2*4+3];

    /* H[3,3] = d2f/dx4^2 */
    /* FT4: 2 */
    /* FNT2: 2 */
    /* FNT4: d/dx4 [4*tmp4*(x1+x4)] = 4*(2*(x4+x1))*(x1+x4) + 4*tmp4 */
    /*      = 8*(x1+x4)^2 + 4*tmp4 */
    /* FNT5: d/dx4 [4*tmp5*s4*c4] = 4*(2*s4*c4)*(s4*c4) + 4*tmp5*(c4^2 - s4^2) */
    /*      = 8*s4^2*c4^2 + 4*tmp5*(c4^2 - s4^2) */
    /* FNT6: d/dx4 [4*s4^3*c4] = 4*(3*s4^2*c4^2 - s4^4) = 12*s4^2*c4^2 - 4*s4^4 */
    h[3*4+3] = 2.0
             + 2.0
             + 8.0 * (x1 + x4) * (x1 + x4) + 4.0 * tmp4
             + 8.0 * s4 * s4 * c4 * c4 + 4.0 * tmp5 * (c4 * c4 - s4 * s4)
             + 12.0 * s4 * s4 * c4 * c4 - 4.0 * s4 * s4 * s4 * s4;
}

static const cutestc_problem P = {
    .name = "ALLINITU", .classif = "OUR2-AY-4-0",
    .n = 4, .m = 0,
    .x0 = x0, .xl = xl, .xu = xu,
    .cl = NULL, .cu = NULL,
    .obj = obj, .grad = grad, .hess = hess, .cons = NULL, .jac = NULL,
};

const cutestc_problem *cutestc_get_problem(void) { return &P; }
