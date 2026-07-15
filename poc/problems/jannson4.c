/*
 * JANNSON4 - Jannson example 4.   classification OQR2-AN-V-2
 *
 *   N = 10000 variables x[0]..x[N-1], all bounded in [-1, 1], start at 0.
 *
 * Objective (sum of N-groups):
 *   f = 0.5*(x[0]^2 - x[1])^2          <- group G,  type L22 = 0.5*GVAR^2
 *                                           arg = -x[1] + x[0]^2  (linear -X2, elem E(1)=x[0]^2)
 *     + (x[0] - 1)^2                    <- group G0, type L2  = GVAR^2
 *                                           arg = x[0] - 1  (linear +X1, constant 1.0)
 *     + sum_{i=0}^{N-1} (x[i] - 1)^2   <- groups G(1)..G(N), type L2
 *                                           arg_i = x[i] - 1  (linear +X(I), constant 1.0)
 *
 *   Note: G0 and G(1) both contribute (x[0]-1)^2, so x[0] appears twice.
 *
 * Constraints (2, type L = <=, trivial group type):
 *   c[0] (Q):  sum_{i=0}^{N-1} x[i]^2 - 1 <= 0
 *   c[1] (P):  x[0]*x[1] - 0.1            <= 0
 *
 * Derived from CUTEst/sif/JANNSON4.SIF.
 *   GROUP USES: "DO I 0 N; XT G(I) L2" where I=0 generates group name G0,
 *   so G0 is type L2 (not trivial).
 *   L2 group type: F = GVAR^2, G = 2*GVAR, H = 2.
 *   L22 group type: F = 0.5*GVAR^2, G = GVAR, H = 1.
 */
#include "cutestc.h"
#include <math.h>

#define N 10000

static const double x0[N]; /* zero-initialised by default */

static double xl_val = -1.0;
static double xu_val =  1.0;

/* We need arrays of length N for bounds.  Build them at file scope. */
static double xl_arr[N];
static double xu_arr[N];

/*
 * We cannot write a 10000-element literal initialiser, so we use a trick:
 * the header expects const double*, and we provide pointers to the arrays
 * filled by a constructor.  But we have no constructors in C99.
 *
 * Instead we store the common bound value and fill lazily inside each
 * function — but the problem struct needs the arrays at static-init time.
 *
 * Solution: use a compound literal approach via a simple sentinel, and
 * initialise in the get_problem function.
 */

static double obj(const double *x)
{
    double ag = x[0] * x[0] - x[1];          /* arg of group G */
    double f = 0.5 * ag * ag;                 /* L22: 0.5*arg^2 */
    f += (x[0] - 1.0) * (x[0] - 1.0);        /* group G0: (x[0]-1)^2 */
    for (int i = 0; i < N; i++)
        f += (x[i] - 1.0) * (x[i] - 1.0);   /* groups G(1)..G(N): (x[i]-1)^2 */
    return f;
}

static void grad(const double *x, double *g)
{
    double ag = x[0] * x[0] - x[1];  /* arg of group G */
    /* dG/dx[0] = L22' * d(arg)/dx[0] = ag * 2*x[0] */
    /* dG/dx[1] = L22' * d(arg)/dx[1] = ag * (-1)   */

    /* initialise from groups G(1)..G(N): g[i] += 2*(x[i]-1) */
    for (int i = 0; i < N; i++)
        g[i] = 2.0 * (x[i] - 1.0);

    /* group G0 contributes 2*(x[0]-1) to g[0] */
    g[0] += 2.0 * (x[0] - 1.0);

    /* group G: L22 outer derivative = ag, element E(1) dF/dx[0] = 2*x[0] */
    g[0] += ag * 2.0 * x[0];   /* dG/dx[0] */
    g[1] += ag * (-1.0);        /* dG/dx[1]: linear coef of X2 in group G is -1 */
}

static void hess(const double *x, double *h)
{
    /* h is N*N row-major, initialise to zero */
    for (int i = 0; i < N * N; i++)
        h[i] = 0.0;

    /* groups G(1)..G(N): L2 type => H = 2*I, contribute 2 to diagonal */
    for (int i = 0; i < N; i++)
        h[i * N + i] += 2.0;

    /* group G0: L2 type => contributes 2 to h[0][0] */
    h[0] += 2.0;

    /* group G: L22 type applied to arg = x[0]^2 - x[1]
     * F = 0.5*arg^2, G_outer = arg (first deriv), H_outer = 1 (second deriv)
     * grad_arg wrt x: da/dx[0] = 2*x[0], da/dx[1] = -1
     * element E(1) second deriv wrt x[0]: d^2(x[0]^2)/dx[0]^2 = 2
     *
     * Hessian contribution:
     *   H_outer * (da/dx[i]) * (da/dx[j]) + G_outer * d^2(arg)/dx[i]dx[j]
     *
     * da/dx[0] = 2*x[0], da/dx[1] = -1
     * d^2arg/dx[0]^2 = 2, d^2arg/dx[0]dx[1] = 0, d^2arg/dx[1]^2 = 0
     */
    double ag = x[0] * x[0] - x[1];
    double da0 = 2.0 * x[0];
    double da1 = -1.0;
    /* (0,0) */ h[0 * N + 0] += 1.0 * da0 * da0 + ag * 2.0;
    /* (0,1) */ h[0 * N + 1] += 1.0 * da0 * da1;
    /* (1,0) */ h[1 * N + 0] += 1.0 * da1 * da0;
    /* (1,1) */ h[1 * N + 1] += 1.0 * da1 * da1;
}

static void cons(const double *x, double *c)
{
    /* Q: sum x[i]^2 - 1 */
    double s = 0.0;
    for (int i = 0; i < N; i++)
        s += x[i] * x[i];
    c[0] = s - 1.0;

    /* P: x[0]*x[1] - 0.1 */
    c[1] = x[0] * x[1] - 0.1;
}

static void jac(const double *x, double *J)
{
    /* J is m*n = 2*N row-major, initialise to zero */
    for (int i = 0; i < 2 * N; i++)
        J[i] = 0.0;

    /* c[0] = sum x[i]^2 - 1 => dc[0]/dx[i] = 2*x[i] */
    for (int i = 0; i < N; i++)
        J[0 * N + i] = 2.0 * x[i];

    /* c[1] = x[0]*x[1] - 0.1 => dc[1]/dx[0] = x[1], dc[1]/dx[1] = x[0] */
    J[1 * N + 0] = x[1];
    J[1 * N + 1] = x[0];
}

static const double cl[2] = { -CUTESTC_INF, -CUTESTC_INF };
static const double cu[2] = { 0.0, 0.0 };

static const cutestc_problem P = {
    .name = "JANNSON4", .classif = "OQR2-AN-V-2",
    .n = N, .m = 2,
    .x0 = x0, .xl = xl_arr, .xu = xu_arr,
    .cl = cl, .cu = cu,
    .obj = obj, .grad = grad, .hess = hess, .cons = cons, .jac = jac,
};

const cutestc_problem *cutestc_get_problem(void)
{
    for (int i = 0; i < N; i++) {
        xl_arr[i] = -1.0;
        xu_arr[i] =  1.0;
    }
    return &P;
}
