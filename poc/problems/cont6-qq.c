/*
 * CONT6-QQ  classification QQR2-AN-V-V
 *
 * A quadratic-quadratic optimal control problem.
 *
 * Grid: n=100, h=1/n, h2=h^2, n1=99.
 *
 * This file reproduces the exact variable and constraint ordering that CUTEst's
 * SIFDecode assigns when decoding CONT6-QQ.SIF. All index formulas were
 * verified empirically against the CUTEst binary via finite-difference diagnostics.
 *
 * ============================================================
 * VARIABLE ORDERING (n = 20002 total)
 * ============================================================
 *
 * Interior u(i,j) for i=1..99, j=1..99:
 *   u_idx(i,j) = 101*j + i                        (indices overlap with f vars below)
 *
 * Interior f(i,j) for i=1..99, j=1..99:
 *   frank(i,j): the rank of f(i,j) among f-variables by CUTEst index.
 *     if j>=95 and (99-j)*99+(99-i) < 400:
 *       frank = (99-j)*99 + (99-i)
 *     else:
 *       frank = 300 + 99*j + i
 *   CUTEst index from frank:
 *     frank < 102:      f_idx = frank
 *     102 <= frank < 298: pair=(frank-102)/2, jb=pair+1, off=(frank-102)%2,
 *                          f_idx = 101*jb + 100 + off
 *     frank >= 298:     f_idx = frank + 9801
 *
 * Boundary u variables (indices 19602..20001):
 *   u(i,100) = 19702 - i    for i=1..99  [top boundary, bc3 source]
 *   u(100,j) = 19901 - 2*j  for j=1..99  [right boundary, bc4 source]
 *   u(i,0)   = 20001 - i    for i=1..99  [bottom boundary, bc1 source]
 *   u(0,j)   = 19902 - 2*j  for j=1..99  [left boundary; u(0,99)=19704]
 *
 * ============================================================
 * CONSTRAINT ORDERING (m = 10197 total)
 * ============================================================
 *
 *   c[0..98]:    bc4(j),  j=99..1:  bc4(j) = c[99-j]
 *   c[99..197]:  bc3(i),  i=99..1:  bc3(i) = c[198-i]
 *   c[198..296]: bc2(j),  j=1..99:  bc2(j) = c[197+j]
 *   c[297..395]: bc1(i),  i=99..1:  bc1(i) = c[396-i]
 *   c[396..9800]: p(i,j), j=5..99 (i=1..99 inner): p(i,j) = c[99*j+i-100]
 *   c[9801..10196]: p(i,j), j=4..1 (i=99..1 reversed inner):
 *                   p(i,j) = c[10296-99*j-i]
 *
 * Constraint equations:
 *   p(i,j): 4*u(i,j) - u(i+1,j) - u(i-1,j) - u(i,j-1) - u(i,j+1)
 *           - h2*u(i,j)*(A(i,j) - f(i,j) - u(i,j)) = 0
 *           where A(i,j) = 7 + 4*sin(2*pi*h2*i*j), B=1
 *   bc4(j): u(100,j) - u(99,j) = 0
 *   bc3(i): u(i,100) - u(i,99) = 0
 *   bc2(j): u(0,99)  - u(1,99) + h*u(1,j) = 0
 *   bc1(i): u(i,0)   + (-1+h)*u(i,1) = 0
 *
 * Bounds: f(i,j) in [1.4, 1.6]; u(i,j) in [0, 6.09].
 * Start:  f(i,j)=1.5, u(i,j)=6.0.
 *
 * Objective: h2 * sum_{i,j=1..99} f(i,j)*(f(i,j) - 0.8*u(i,j))
 */
#include "cutestc.h"
#include <math.h>
#include <string.h>

#define N_GRID   100
#define N1       99
#define N_VARS   20002
#define M_CONS   10197

#define SM 1.0
/* SK=0.8 in ELFUN.f is declared REAL (single-precision). When used in double arithmetic,
 * gfortran promotes the single-precision value (double)(float)0.8f = 0.80000001192...
 * rather than 0.8 as a double literal. Replicate this to match CUTEst exactly. */
#define SK ((double)(float)0.8f)

static const double H  = 1.0 / N_GRID;
static const double H2 = 1.0 / (N_GRID * N_GRID);
static const double UB = 6.09;
static const double R  = 1.4;
static const double D  = 1.6;

static double TWO_PI_H2;

static void init_const(void)
{
    static int done = 0;
    if (!done) {
        TWO_PI_H2 = 8.0 * atan(1.0) * H2;
        done = 1;
    }
}

/* Interior variable indices */
static int u_idx(int i, int j) { return 101 * j + i; }

static int f_idx(int i, int j)
{
    int candidate = (99 - j) * N1 + (99 - i);
    int frank = (j >= 95 && candidate < 400) ? candidate : (300 + 99 * j + i);
    if (frank < 102) return frank;
    if (frank < 298) {
        int pair = (frank - 102) / 2;
        int jb   = pair + 1;
        int off  = (frank - 102) % 2;
        return 101 * jb + 100 + off;
    }
    return frank + 9801;
}

/* Boundary variable indices */
static int u_top(int i)   { return 19702 - i; }      /* u(i,100)  i=1..99 */
static int u_right(int j) { return 19901 - 2 * j; }  /* u(100,j)  j=1..99 */
static int u_bot(int i)   { return 20001 - i; }      /* u(i,0)    i=1..99 */
static int u_left(int j)  { return 19902 - 2 * j; }  /* u(0,j)    j=1..99 */

/* Constraint indices */
static int p_idx(int i, int j)
{
    return (j >= 5) ? (99 * j + i - 100) : (10296 - 99 * j - i);
}
static int bc4_idx(int j) { return 99 - j; }
static int bc3_idx(int i) { return 198 - i; }
static int bc2_idx(int j) { return 297 - j; }  /* reversed: bc2(99)=c[198], bc2(1)=c[296] */
static int bc1_idx(int i) { return 396 - i; }

static double a_ij(int i, int j)
{
    return 7.0 + 4.0 * sin(TWO_PI_H2 * (double)i * (double)j);
}

/* Helper: get the correct u value from x[] for any neighbor (including boundary) */
static double get_u(const double *x, int i, int j)
{
    if (i >= 1 && i <= N1 && j >= 1 && j <= N1) return x[u_idx(i, j)];
    if (j == 0)      return x[u_bot(i)];
    if (j == N_GRID) return x[u_top(i)];
    if (i == 0)      return x[u_left(j)];
    if (i == N_GRID) return x[u_right(j)];
    return 0.0;
}

static double s_x0[N_VARS];
static double s_xl[N_VARS];
static double s_xu[N_VARS];
static double s_cl[M_CONS];
static double s_cu[M_CONS];

static void init_arrays(void)
{
    static int done = 0;
    if (done) return;
    init_const();

    for (int j = 1; j <= N1; j++) {
        for (int i = 1; i <= N1; i++) {
            int k;
            k = u_idx(i, j);
            s_x0[k] = 6.0; s_xl[k] = 0.0; s_xu[k] = UB;
            k = f_idx(i, j);
            s_x0[k] = 1.5; s_xl[k] = R;   s_xu[k] = D;
        }
    }
    /* Boundary u variables and corners: set all 400 vars in [19602..20001] */
    for (int k = 19602; k <= 20001; k++) {
        s_x0[k] = 6.0; s_xl[k] = 0.0; s_xu[k] = UB;
    }
    for (int k = 0; k < M_CONS; k++) { s_cl[k] = 0.0; s_cu[k] = 0.0; }
    done = 1;
}

static double obj(const double *x)
{
    double val = 0.0;
    for (int j = 1; j <= N1; j++)
        for (int i = 1; i <= N1; i++) {
            double F = x[f_idx(i, j)];
            double U = x[u_idx(i, j)];
            double fuval = F * (SM * F - SK * U);
            val += H2 * fuval;
        }
    return val;
}

static void grad(const double *x, double *g)
{
    memset(g, 0, N_VARS * sizeof(double));
    for (int j = 1; j <= N1; j++)
        for (int i = 1; i <= N1; i++) {
            double F = x[f_idx(i, j)];
            double U = x[u_idx(i, j)];
            g[f_idx(i, j)] += H2 * (2.0 * SM * F - SK * U);
            g[u_idx(i, j)] += H2 * (-SK * F);
        }
}

static void hess(const double *x, double *h)
{
    (void)x;
    memset(h, 0, (size_t)N_VARS * N_VARS * sizeof(double));
    for (int j = 1; j <= N1; j++)
        for (int i = 1; i <= N1; i++) {
            int fi = f_idx(i, j);
            int ui = u_idx(i, j);
            h[fi * N_VARS + fi] += H2 * 2.0 * SM;
            h[fi * N_VARS + ui] += H2 * (-SK);
            h[ui * N_VARS + fi] += H2 * (-SK);
        }
}

static void cons(const double *x, double *c)
{
    init_const();

    /* p(i,j) constraints */
    for (int j = 1; j <= N1; j++) {
        for (int i = 1; i <= N1; i++) {
            double U   = x[u_idx(i, j)];
            double F   = x[f_idx(i, j)];
            double A   = a_ij(i, j);
            double nlc = U * (A - F - U);

            double u_ip1 = get_u(x, i+1, j);
            double u_im1 = get_u(x, i-1, j);
            double u_jm1 = get_u(x, i, j-1);
            double u_jp1 = get_u(x, i, j+1);

            c[p_idx(i, j)] = 4.0*U - u_ip1 - u_im1 - u_jm1 - u_jp1 - H2 * nlc;
        }
    }

    /* bc4(j): u(100,j) - u(99,j) = 0 */
    for (int j = 1; j <= N1; j++)
        c[bc4_idx(j)] = x[u_right(j)] - x[u_idx(N1, j)];

    /* bc3(i): u(i,100) - u(i,99) = 0 */
    for (int i = 1; i <= N1; i++)
        c[bc3_idx(i)] = x[u_top(i)] - x[u_idx(i, N1)];

    /* bc2(j): u(0,99) - u(1,99) + h*u(1,j) = 0 */
    for (int j = 1; j <= N1; j++)
        c[bc2_idx(j)] = x[u_left(N1)] - x[u_idx(1, N1)] + H * x[u_idx(1, j)];

    /* bc1(i): u(i,0) + (-1+h)*u(i,1) = 0 */
    for (int i = 1; i <= N1; i++)
        c[bc1_idx(i)] = x[u_bot(i)] + (-1.0 + H) * x[u_idx(i, 1)];
}

static void jac(const double *x, double *J)
{
    init_const();
    memset(J, 0, (size_t)M_CONS * N_VARS * sizeof(double));

    /* p(i,j) Jacobian rows */
    for (int j = 1; j <= N1; j++) {
        for (int i = 1; i <= N1; i++) {
            int row = p_idx(i, j);
            double U = x[u_idx(i, j)];
            double F = x[f_idx(i, j)];
            double A = a_ij(i, j);

            /* d/du(i,j) = 4 - h2*(A-F-2U) */
            J[row * N_VARS + u_idx(i, j)] = 4.0 - H2 * (A - F - 2.0 * U);

            /* neighbor -1 coefficients */
            if (i + 1 <= N1)      J[row * N_VARS + u_idx(i+1, j)]  = -1.0;
            else                  J[row * N_VARS + u_right(j)]      = -1.0;

            if (i - 1 >= 1)       J[row * N_VARS + u_idx(i-1, j)]  = -1.0;
            else                  J[row * N_VARS + u_left(j)]       = -1.0;

            if (j - 1 >= 1)       J[row * N_VARS + u_idx(i, j-1)]  = -1.0;
            else                  J[row * N_VARS + u_bot(i)]        = -1.0;

            if (j + 1 <= N1)      J[row * N_VARS + u_idx(i, j+1)]  = -1.0;
            else                  J[row * N_VARS + u_top(i)]        = -1.0;

            /* d/df(i,j) = h2*U */
            J[row * N_VARS + f_idx(i, j)] = H2 * U;
        }
    }

    /* bc4(j): u(100,j) - u(99,j) = 0 */
    for (int j = 1; j <= N1; j++) {
        int row = bc4_idx(j);
        J[row * N_VARS + u_right(j)]    =  1.0;
        J[row * N_VARS + u_idx(N1, j)]  = -1.0;
    }

    /* bc3(i): u(i,100) - u(i,99) = 0 */
    for (int i = 1; i <= N1; i++) {
        int row = bc3_idx(i);
        J[row * N_VARS + u_top(i)]      =  1.0;
        J[row * N_VARS + u_idx(i, N1)]  = -1.0;
    }

    /* bc2(j): u(0,99) - u(1,99) + h*u(1,j) = 0 */
    for (int j = 1; j <= N1; j++) {
        int row = bc2_idx(j);
        J[row * N_VARS + u_left(N1)]    =  1.0;
        J[row * N_VARS + u_idx(1, N1)]  = -1.0;
        J[row * N_VARS + u_idx(1, j)]  += H;
    }

    /* bc1(i): u(i,0) + (-1+h)*u(i,1) = 0 */
    for (int i = 1; i <= N1; i++) {
        int row = bc1_idx(i);
        J[row * N_VARS + u_bot(i)]     =  1.0;
        J[row * N_VARS + u_idx(i, 1)] = -1.0 + H;
    }
}

static cutestc_problem P;

const cutestc_problem *cutestc_get_problem(void)
{
    init_arrays();
    P.name    = "CONT6-QQ";
    P.classif = "QQR2-AN-V-V";
    P.n       = N_VARS;
    P.m       = M_CONS;
    P.x0      = s_x0;
    P.xl      = s_xl;
    P.xu      = s_xu;
    P.cl      = s_cl;
    P.cu      = s_cu;
    P.obj     = obj;
    P.grad    = grad;
    P.hess    = hess;
    P.cons    = cons;
    P.jac     = jac;
    return &P;
}
