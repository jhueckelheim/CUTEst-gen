/*
 * KISSING2 - Kissing Number Problem (second formulation).
 * classification QQR2-RN-V-V
 *
 * Parameters: m = 25 spheres, n = 4 dimensions.
 * Variables: P(I,J) for I=1..m, J=1..n, total N = m*n = 100.
 *   Variable index: x[(I-1)*n + (J-1)] in C (0-based).
 *
 * Objective (trivial group, no outer function):
 *   f(x) = sum_{I=1}^{m} sum_{K=1}^{n} P(I,K)^2  -  m*n
 *
 *   Constraints C(I,J) for I=1..m, J=1..m  (M = m^2 = 625), type G (>= 0):
 *   Group arg = sum_elements - constant (4.0), so:
 *   C(I,I) = sum_{K=1}^{n} P(I,K)^2 - 4              (PROD1 elements)
 *   C(I,J) = sum_{K=1}^{n} (P(I,K) - P(J,K))^2 - 4  I!=J  (PROD2 elements)
 *   Both constrained >= 0, i.e. cl[*] = 0, cu[*] = +INF.
 *   Constraint index: c[(I-1)*m + (J-1)].
 *
 * Element types (trivial group = identity, no outer function applied):
 *   PROD1: value = P^2,  dP = 2P,  d2PP = 2
 *   PROD2: internal var P = Q - R,  value = P^2,  dP = 2P,
 *          dQ = 2P, dR = -2P,  d2QQ = 2, d2QR = -2, d2RR = 2
 *
 * Bounds:
 *   Free (xl=-INF, xu=+INF) for all P(I,J).
 *   Fixed (xl=xu=0) for P(I,J) where 2<=I<=n and I<=J<=n:
 *     P(2,2), P(2,3), P(2,4), P(3,3), P(3,4), P(4,4).
 *
 *   Start point for I=1..m:
 *   P(I,1)   = 2*cos(2*pi*I/m)
 *   P(I,J)   = 2*sin(2*pi*I/m)  for J=2..n-1
 *   P(I,n)   = 0 for I=1..m-1 (SIF bug: ND closes both DO loops at once,
 *              so "Z P(I,n) cos" runs only once for I=m=25)
 *   P(m,n)   = 2*cos(2*pi) = 2
 */
#include "cutestc.h"
#include <math.h>

#define M  25
#define N   4
#define NV (M * N)       /* 100 variables */
#define MC (M * M)       /* 625 constraints */

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* Variable index: sphere i (0-based), dimension k (0-based) */
#define VIDX(i,k)  ((i)*N + (k))
/* Constraint index: row i (0-based), col j (0-based) */
#define CIDX(i,j)  ((i)*M + (j))

/* --- Start point --- */
static double x0_data[NV];
static double xl_data[NV];
static double xu_data[NV];

static double cl_data[MC];
static double cu_data[MC];

/* These are filled by a constructor-like trick via the static arrays below.
   We initialise them at definition time for C99: not possible for runtime
   math, so we use designated-initializer-free approach and a factory function.
   Instead, define them as plain arrays and fill in cutestc_get_problem(). */

/* --- Objective --- */
static double obj(const double *x)
{
    double f = -(double)(M * N);
    int i, k;
    for (i = 0; i < M; i++)
        for (k = 0; k < N; k++) {
            double p = x[VIDX(i,k)];
            f += p * p;
        }
    return f;
}

/* --- Gradient of objective --- */
static void grad(const double *x, double *g)
{
    int i, k;
    for (i = 0; i < M; i++)
        for (k = 0; k < N; k++)
            g[VIDX(i,k)] = 2.0 * x[VIDX(i,k)];
}

/* --- Hessian of objective (row-major, symmetric) --- */
static void hess(const double *x, double *h)
{
    (void)x;
    int a, b;
    for (a = 0; a < NV; a++)
        for (b = 0; b < NV; b++)
            h[a * NV + b] = 0.0;
    for (a = 0; a < NV; a++)
        h[a * NV + a] = 2.0;
}

/* --- Constraints --- */
static void cons(const double *x, double *c)
{
    int i, j, k;
    for (i = 0; i < M; i++) {
        for (j = 0; j < M; j++) {
            double s = 0.0;
            if (i == j) {
                for (k = 0; k < N; k++) {
                    double p = x[VIDX(i,k)];
                    s += p * p;
                }
            } else {
                for (k = 0; k < N; k++) {
                    double d = x[VIDX(i,k)] - x[VIDX(j,k)];
                    s += d * d;
                }
            }
            c[CIDX(i,j)] = s - 4.0;
        }
    }
}

/* --- Jacobian of constraints (row-major: J[ci*NV + vi]) --- */
static void jac(const double *x, double *J)
{
    int i, j, k, ci, vk;
    for (ci = 0; ci < MC; ci++)
        for (vk = 0; vk < NV; vk++)
            J[ci * NV + vk] = 0.0;

    for (i = 0; i < M; i++) {
        for (j = 0; j < M; j++) {
            ci = CIDX(i,j);
            if (i == j) {
                /* C(i,i) = sum_k P(i,k)^2;  dC/dP(i,k) = 2*P(i,k) */
                for (k = 0; k < N; k++)
                    J[ci * NV + VIDX(i,k)] = 2.0 * x[VIDX(i,k)];
            } else {
                /* C(i,j) = sum_k (P(i,k)-P(j,k))^2 */
                for (k = 0; k < N; k++) {
                    double d = x[VIDX(i,k)] - x[VIDX(j,k)];
                    J[ci * NV + VIDX(i,k)] =  2.0 * d;
                    J[ci * NV + VIDX(j,k)] = -2.0 * d;
                }
            }
        }
    }
}

/* Problem struct — populated at runtime because start/bounds need math */
static cutestc_problem P;

const cutestc_problem *cutestc_get_problem(void)
{
    int i, j, k;

    /* Start point.
     * In the SIF, the "ND" after "DO J 2 n-1" closes both the inner DO J
     * AND the outer DO I simultaneously.  The line "Z P(I,n) cos" that follows
     * therefore executes only once, for the final value I=m=25.  For I=1..24
     * the n-th (4th) dimension is left at its default of 0. */
    for (i = 0; i < M; i++) {
        double angle = 2.0 * M_PI * (i + 1) / (double)M;
        double c2 = 2.0 * cos(angle);
        double s2 = 2.0 * sin(angle);
        x0_data[VIDX(i, 0)] = c2;
        for (k = 1; k < N - 1; k++)
            x0_data[VIDX(i, k)] = s2;
        x0_data[VIDX(i, N-1)] = 0.0;  /* only set for last sphere by SIF */
    }
    /* Last sphere (I=m=25): P(m,n) = 2*cos(2*pi) = 2.0 */
    x0_data[VIDX(M-1, N-1)] = 2.0 * cos(2.0 * M_PI);

    /* Bounds: all free by default */
    for (i = 0; i < NV; i++) {
        xl_data[i] = -CUTESTC_INF;
        xu_data[i] =  CUTESTC_INF;
    }
    /* Fixed to 0: P(I,J) for I in 2..n and J in I..n  (1-based I,J in 1..n=4).
     * Only the bounds are set; x0 preserves the START POINT value (CUTEst
     * stores x0 independently of fixed bounds). */
    for (i = 1; i < N; i++) {       /* i is 0-based sphere index, I = i+1, 1-based I in 2..4 */
        for (j = i; j < N; j++) {   /* j is 0-based dimension index, J = j+1, 1-based J in I..4 */
            int idx = VIDX(i, j);
            xl_data[idx] = 0.0;
            xu_data[idx] = 0.0;
        }
    }

    /* Constraint bounds: group arg = sum - 4 >= 0 */
    for (i = 0; i < MC; i++) {
        cl_data[i] = 0.0;
        cu_data[i] = CUTESTC_INF;
    }

    P.name    = "KISSING2";
    P.classif = "QQR2-RN-V-V";
    P.n = NV;
    P.m = MC;
    P.x0 = x0_data;
    P.xl = xl_data;
    P.xu = xu_data;
    P.cl = cl_data;
    P.cu = cu_data;
    P.obj  = obj;
    P.grad = grad;
    P.hess = hess;
    P.cons = cons;
    P.jac  = jac;

    return &P;
}
