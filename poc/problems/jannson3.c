/*
 * JANNSON3 - CUTEst problem.   classification OQR2-AN-V-3
 *
 * Source: C. Jannson, "Convex-concave extensions", BIT 40(2) 2000:291-313, example 3.
 * SIF input: Nick Gould, September 2000.
 *
 * n = 2N = 20000 variables  x[0..19999], all bounded in [-1, 1].
 * m = 3 constraints (1 equality, 2 inequality).
 *
 * Variables:  X(I) for I=1..2N, i.e. C index x[I-1].
 *             First N = 10000 are "x-half", next N are "y-half".
 *
 * Objective (all XN groups summed):
 *   G   (L22, arg = x[0]^2 - x[1]):      0.5*(x[0]^2 - x[1])^2
 *   G(0)(L2,  arg = x[0] - 1):            (x[0] - 1)^2
 *   G(I)(L2,  arg = x[I-1] - 1) I=1..2N: (x[I-1] - 1)^2
 *
 *   f(x) = 0.5*(x[0]^2 - x[1])^2 + sum_{i=0}^{2N-1} (x[i] - 1)^2
 *
 *   Note: G(0) = G0 and G(1) both contribute (x[0]-1)^2, so x[0] is counted twice.
 *
 * Constraints:
 *   c[0] = sum_{i=0}^{2N-1} x[i] - 1          (equality, = 0)
 *   c[1] = sum_{i=0}^{2N-1} x[i]^2 - 0.75     (L-type, <= 0)
 *   c[2] = sum_{i=0}^{N-1} x[i]*x[N+i] - 1/(5*2N)  (L-type, <= 0)
 *
 * From SIF: CONSTANTS P = 1/5N where N=10000, 5N=50000, so 1/5N = 1/50000.
 */
#include "cutestc.h"
#include <math.h>
#include <string.h>

#define N2 20000   /* 2*N, total number of variables */
#define N1 10000   /* N, half the variables */

static double x0_arr[N2];  /* all zeros, defined by absence of START POINT section */
static double xl_arr[N2];  /* all -1 */
static double xu_arr[N2];  /* all +1 */

static const double cl_arr[3] = { 0.0,          -CUTESTC_INF, -CUTESTC_INF };
static const double cu_arr[3] = { 0.0,           0.0,          0.0          };

/* Initialise arrays at program start via a constructor.
   We use a regular function called from each entry point (lazy init with a flag). */
static int arrays_initialised = 0;

static void init_arrays(void)
{
    if (arrays_initialised) return;
    for (int i = 0; i < N2; i++) {
        x0_arr[i] = 0.0;
        xl_arr[i] = -1.0;
        xu_arr[i] =  1.0;
    }
    arrays_initialised = 1;
}

/*
 * Objective:
 *   f = 0.5*(x[0]^2 - x[1])^2  +  (x[0]-1)^2  +  sum_{i=0}^{2N-1}(x[i]-1)^2
 *
 * The G0 group contributes (x[0]-1)^2 and G(1) also contributes (x[0]-1)^2,
 * so x[0] appears in both. The sum over G(I) I=1..2N covers x[0]..x[2N-1].
 * Adding G(0)=G0 doubles x[0]'s contribution, giving:
 *   f = 0.5*(x[0]^2 - x[1])^2 + 2*(x[0]-1)^2 + sum_{i=1}^{2N-1}(x[i]-1)^2
 */
static double obj(const double *x)
{
    init_arrays();
    double s = x[0] * x[0] - x[1];
    double f = 0.5 * s * s;
    for (int i = 0; i < N2; i++) {
        double d = x[i] - 1.0;
        f += d * d;
    }
    double d0 = x[0] - 1.0;
    f += d0 * d0;  /* extra G(0) = G0 contribution for x[0] */
    return f;
}

static void grad(const double *x, double *g)
{
    init_arrays();
    double s = x[0] * x[0] - x[1];
    /* df/dx[0] from G (L22): 0.5*2*s * 2*x[0] = 2*s*x[0] */
    /* df/dx[1] from G (L22): 0.5*2*s * (-1)  = -s       */
    /* df/dx[i] from G(I) loop (L2): 2*(x[i]-1)           */
    /* df/dx[0] from G(0) extra (L2): 2*(x[0]-1)           */
    for (int i = 0; i < N2; i++) {
        g[i] = 2.0 * (x[i] - 1.0);
    }
    g[0] += 2.0 * s * x[0] + 2.0 * (x[0] - 1.0);  /* G contrib + G(0) extra */
    g[1] += -s;
}

static void hess(const double *x, double *h)
{
    init_arrays();
    double s = x[0] * x[0] - x[1];
    /* Zero out the Hessian */
    memset(h, 0, (size_t)N2 * N2 * sizeof(double));

    /* Diagonal from G(I) L2 groups: 2 for each i */
    for (int i = 0; i < N2; i++) {
        h[i * N2 + i] = 2.0;
    }
    /* G(0) = G0 extra: adds 2 to h[0,0] */
    h[0] += 2.0;

    /* G group (L22, type 2): arg = x[0]^2 - x[1], group_H=1, element_H=2 for SQR.
     * L22 group: F = 0.5*arg^2, F'' = 1 (group Hessian),
     *             F' = arg (group gradient).
     * Element E(1) = SQR(x[0]): f=x^2, g=2x, h=2.
     *
     * Full Hessian of the group contribution:
     *   Let a = arg = x[0]^2 - x[1] = e(x[0]) + linear_part
     *   da/dx[0] = 2*x[0]  (from element derivative)
     *   da/dx[1] = -1       (from linear coeff of G)
     *
     *   Hessian of 0.5*a^2:
     *     d2/dx[i]dx[j] = (da/dx[i])*(da/dx[j]) * F''(a) + F'(a) * d2a/dx[i]dx[j]
     *     F''(a) = 1 (L22 second deriv),  F'(a) = a = s
     *     d2a/dx[0]dx[0] = 2 (from element SQR Hessian: H_XX = 2)
     *     d2a/dx[0]dx[1] = 0
     *     d2a/dx[1]dx[1] = 0
     *
     *   h[0,0] += (2*x[0])^2 * 1 + s * 2 = 4*x[0]^2 + 2*s
     *   h[0,1] += (2*x[0])*(-1) * 1 + s*0 = -2*x[0]
     *   h[1,0] += same = -2*x[0]
     *   h[1,1] += (-1)*(-1) * 1 + s*0 = 1
     */
    double x0 = x[0];
    h[0 * N2 + 0] += 4.0 * x0 * x0 + 2.0 * s;
    h[0 * N2 + 1] += -2.0 * x0;
    h[1 * N2 + 0] += -2.0 * x0;
    h[1 * N2 + 1] += 1.0;
}

static void cons(const double *x, double *c)
{
    init_arrays();
    double sumx = 0.0, sumx2 = 0.0, sumprod = 0.0;
    for (int i = 0; i < N2; i++) sumx  += x[i];
    for (int i = 0; i < N2; i++) sumx2 += x[i] * x[i];
    for (int i = 0; i < N1; i++) sumprod += x[i] * x[N1 + i];
    c[0] = sumx  - 1.0;
    c[1] = sumx2 - 0.75;
    c[2] = sumprod - 1.0 / 50000.0;
}

static void jac(const double *x, double *J)
{
    init_arrays();
    (void)x;
    /* J is m*n = 3 * 20000, row-major: J[i*N2+j] = dc_i/dx_j */

    /* c[0] = sum(x) - 1: dc[0]/dx[j] = 1 for all j */
    for (int j = 0; j < N2; j++) J[0 * N2 + j] = 1.0;

    /* c[1] = sum(x^2) - 0.75: dc[1]/dx[j] = 2*x[j] */
    for (int j = 0; j < N2; j++) J[1 * N2 + j] = 2.0 * x[j];

    /* c[2] = sum_{i=0}^{N1-1} x[i]*x[N1+i] - 1/50000:
     *   dc[2]/dx[j]      = x[N1+j]  for j in [0, N1)
     *   dc[2]/dx[N1+j]   = x[j]     for j in [0, N1)
     */
    for (int j = 0; j < N1; j++) {
        J[2 * N2 + j]       = x[N1 + j];
        J[2 * N2 + N1 + j]  = x[j];
    }
}

static const cutestc_problem P = {
    .name    = "JANNSON3",
    .classif = "OQR2-AN-V-3",
    .n = N2,
    .m = 3,
    .x0 = x0_arr,
    .xl = xl_arr,
    .xu = xu_arr,
    .cl = cl_arr,
    .cu = cu_arr,
    .obj  = obj,
    .grad = grad,
    .hess = hess,
    .cons = cons,
    .jac  = jac,
};

const cutestc_problem *cutestc_get_problem(void)
{
    init_arrays();
    return &P;
}
