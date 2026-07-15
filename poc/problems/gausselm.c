/*
 * GAUSSELM - Maximum pivot growth in Gaussian elimination with complete pivoting.
 * classification LOR2-AN-V-V   (N=3: n=14, m=11)
 *
 * SIF input: Ph. Toint and N. Gould, Dec 1989.
 *
 * The problem models Gaussian elimination on an N×N matrix with complete
 * pivoting. Variables X(I,J,K) represent the (I,J) entry at elimination step K.
 * For N=3 there are 14 variables. CUTEst reorders them (via csetup with
 * eo=1, lo=1) to place linear constraints first and equalities last:
 *
 * Variable mapping (CUTEst order, 0-indexed):
 *   x[ 0] = X(1,1,1): x0=1/3, fixed xl=xu=1          (pivot, K=1)
 *   x[ 1] = X(1,2,1): x0=4/9, xl=-1, xu=1
 *   x[ 2] = X(1,3,1): x0=5/9, xl=-1, xu=1
 *   x[ 3] = X(2,1,1): x0=4/9, xl=-1, xu=1
 *   x[ 4] = X(3,2,2): x0=7/9, xl=-INF, xu=INF (free, K=2)
 *   x[ 5] = X(2,3,2): x0=7/9, xl=-INF, xu=INF (free, K=2)
 *   x[ 6] = X(3,1,1): x0=5/9, xl=-1, xu=1
 *   x[ 7] = X(2,2,2): x0=6/9, xl=0, xu=INF   (pivot, K=2)
 *   x[ 8] = X(3,3,1): x0=7/9, xl=-1, xu=1
 *   x[ 9] = X(3,2,1): x0=6/9, xl=-1, xu=1
 *   x[10] = X(2,3,1): x0=6/9, xl=-1, xu=1
 *   x[11] = X(2,2,1): x0=5/9, xl=-1, xu=1
 *   x[12] = X(3,3,2): x0=8/9, xl=-INF, xu=INF (free, K=2)
 *   x[13] = X(3,3,3): x0=1,   xl=0, xu=INF   (pivot, K=3)
 *
 * Objective: minimize -X(3,3,3) = -x[13]   (linear)
 *
 * Constraints (CUTEst order - linear inequalities first, then equalities):
 *   ELIM element: A(I,J,K) = X(I,K,K)*X(K,J,K)/X(K,K,K) = V1*V2/V3
 *
 *   c[ 0] = P(3,3,2): X(3,3,2)+X(2,2,2) >= 0  -> x[12]+x[7] >= 0
 *   c[ 1] = M(3,3,2): X(3,3,2)-X(2,2,2) <= 0  -> x[12]-x[7] <= 0
 *   c[ 2] = P(3,2,2): X(3,2,2)+X(2,2,2) >= 0  -> x[4]+x[7]  >= 0
 *   c[ 3] = M(3,2,2): X(3,2,2)-X(2,2,2) <= 0  -> x[4]-x[7]  <= 0
 *   c[ 4] = P(2,3,2): X(2,3,2)+X(2,2,2) >= 0  -> x[5]+x[7]  >= 0
 *   c[ 5] = M(2,3,2): X(2,3,2)-X(2,2,2) <= 0  -> x[5]-x[7]  <= 0
 *   c[ 6] = E(3,3,2): X(3,3,3)-X(3,3,2)+X(3,2,2)*X(2,3,2)/X(2,2,2) = 0
 *                    = x[13]-x[12]+x[4]*x[5]/x[7]
 *   c[ 7] = E(3,3,1): X(3,3,2)-X(3,3,1)+X(3,1,1)*X(1,3,1)/X(1,1,1) = 0
 *                    = x[12]-x[8]+x[6]*x[2]/x[0]
 *   c[ 8] = E(2,3,1): X(2,3,2)-X(2,3,1)+X(2,1,1)*X(1,3,1)/X(1,1,1) = 0
 *                    = x[5]-x[10]+x[3]*x[2]/x[0]
 *   c[ 9] = E(3,2,1): X(3,2,2)-X(3,2,1)+X(3,1,1)*X(1,2,1)/X(1,1,1) = 0
 *                    = x[4]-x[9]+x[6]*x[1]/x[0]
 *   c[10] = E(2,2,1): X(2,2,2)-X(2,2,1)+X(2,1,1)*X(1,2,1)/X(1,1,1) = 0
 *                    = x[7]-x[11]+x[3]*x[1]/x[0]
 *
 * Start point: x[i] = (I+J+K)/9 for X(I,J,K) (from SIF START POINT loop).
 * Bounds: submatrix K=1 entries in [-1,1]; pivots X(K,K,K) >= 0; X(1,1,1)=1 fixed;
 *         remaining K>=2 off-pivot entries free.
 */
#include "cutestc.h"

#define N 14
#define M 11

static const double x0[N] = {
    1.0/3.0,   /* x[ 0] = X(1,1,1) = (1+1+1)/9 */
    4.0/9.0,   /* x[ 1] = X(1,2,1) = (1+2+1)/9 */
    5.0/9.0,   /* x[ 2] = X(1,3,1) = (1+3+1)/9 */
    4.0/9.0,   /* x[ 3] = X(2,1,1) = (2+1+1)/9 */
    7.0/9.0,   /* x[ 4] = X(3,2,2) = (3+2+2)/9 */
    7.0/9.0,   /* x[ 5] = X(2,3,2) = (2+3+2)/9 */
    5.0/9.0,   /* x[ 6] = X(3,1,1) = (3+1+1)/9 */
    6.0/9.0,   /* x[ 7] = X(2,2,2) = (2+2+2)/9 */
    7.0/9.0,   /* x[ 8] = X(3,3,1) = (3+3+1)/9 */
    6.0/9.0,   /* x[ 9] = X(3,2,1) = (3+2+1)/9 */
    6.0/9.0,   /* x[10] = X(2,3,1) = (2+3+1)/9 */
    5.0/9.0,   /* x[11] = X(2,2,1) = (2+2+1)/9 */
    8.0/9.0,   /* x[12] = X(3,3,2) = (3+3+2)/9 */
    1.0        /* x[13] = X(3,3,3) = (3+3+3)/9 */
};

static const double xl[N] = {
    1.0,            /* x[ 0] = X(1,1,1): fixed at 1 */
   -1.0,            /* x[ 1] = X(1,2,1): K=1 submatrix */
   -1.0,            /* x[ 2] = X(1,3,1) */
   -1.0,            /* x[ 3] = X(2,1,1) */
   -CUTESTC_INF,    /* x[ 4] = X(3,2,2): free */
   -CUTESTC_INF,    /* x[ 5] = X(2,3,2): free */
   -1.0,            /* x[ 6] = X(3,1,1): K=1 submatrix */
    0.0,            /* x[ 7] = X(2,2,2): pivot >= 0 */
   -1.0,            /* x[ 8] = X(3,3,1): K=1 submatrix */
   -1.0,            /* x[ 9] = X(3,2,1) */
   -1.0,            /* x[10] = X(2,3,1) */
   -1.0,            /* x[11] = X(2,2,1) */
   -CUTESTC_INF,    /* x[12] = X(3,3,2): free */
    0.0             /* x[13] = X(3,3,3): pivot >= 0 */
};

static const double xu[N] = {
    1.0,            /* x[ 0] = X(1,1,1): fixed at 1 */
    1.0,            /* x[ 1] = X(1,2,1) */
    1.0,            /* x[ 2] = X(1,3,1) */
    1.0,            /* x[ 3] = X(2,1,1) */
    CUTESTC_INF,    /* x[ 4] = X(3,2,2): free */
    CUTESTC_INF,    /* x[ 5] = X(2,3,2): free */
    1.0,            /* x[ 6] = X(3,1,1) */
    CUTESTC_INF,    /* x[ 7] = X(2,2,2) */
    1.0,            /* x[ 8] = X(3,3,1) */
    1.0,            /* x[ 9] = X(3,2,1) */
    1.0,            /* x[10] = X(2,3,1) */
    1.0,            /* x[11] = X(2,2,1) */
    CUTESTC_INF,    /* x[12] = X(3,3,2): free */
    CUTESTC_INF     /* x[13] = X(3,3,3) */
};

static const double cl[M] = {
    0.0,            /* c[ 0] = P(3,3,2): >= 0 */
   -CUTESTC_INF,    /* c[ 1] = M(3,3,2): <= 0 */
    0.0,            /* c[ 2] = P(3,2,2): >= 0 */
   -CUTESTC_INF,    /* c[ 3] = M(3,2,2): <= 0 */
    0.0,            /* c[ 4] = P(2,3,2): >= 0 */
   -CUTESTC_INF,    /* c[ 5] = M(2,3,2): <= 0 */
    0.0,            /* c[ 6] = E(3,3,2): equality */
    0.0,            /* c[ 7] = E(3,3,1): equality */
    0.0,            /* c[ 8] = E(2,3,1): equality */
    0.0,            /* c[ 9] = E(3,2,1): equality */
    0.0             /* c[10] = E(2,2,1): equality */
};

static const double cu[M] = {
    CUTESTC_INF,    /* c[ 0] = P(3,3,2): >= 0 */
    0.0,            /* c[ 1] = M(3,3,2): <= 0 */
    CUTESTC_INF,    /* c[ 2] = P(3,2,2): >= 0 */
    0.0,            /* c[ 3] = M(3,2,2): <= 0 */
    CUTESTC_INF,    /* c[ 4] = P(2,3,2): >= 0 */
    0.0,            /* c[ 5] = M(2,3,2): <= 0 */
    0.0,            /* c[ 6] = E(3,3,2): equality */
    0.0,            /* c[ 7] = E(3,3,1): equality */
    0.0,            /* c[ 8] = E(2,3,1): equality */
    0.0,            /* c[ 9] = E(3,2,1): equality */
    0.0             /* c[10] = E(2,2,1): equality */
};

static double obj(const double *x)
{
    return -x[13];
}

static void grad(const double *x, double *g)
{
    (void)x;
    for (int i = 0; i < N; i++) g[i] = 0.0;
    g[13] = -1.0;
}

static void hess(const double *x, double *h)
{
    (void)x;
    for (int i = 0; i < N * N; i++) h[i] = 0.0;
}

static void cons(const double *x, double *c)
{
    c[0]  =  x[12] + x[7];
    c[1]  =  x[12] - x[7];
    c[2]  =  x[4]  + x[7];
    c[3]  =  x[4]  - x[7];
    c[4]  =  x[5]  + x[7];
    c[5]  =  x[5]  - x[7];
    c[6]  =  x[13] - x[12] + x[4]  * x[5]  / x[7];
    c[7]  =  x[12] - x[8]  + x[6]  * x[2]  / x[0];
    c[8]  =  x[5]  - x[10] + x[3]  * x[2]  / x[0];
    c[9]  =  x[4]  - x[9]  + x[6]  * x[1]  / x[0];
    c[10] =  x[7]  - x[11] + x[3]  * x[1]  / x[0];
}

static void jac(const double *x, double *J)
{
    for (int i = 0; i < M * N; i++) J[i] = 0.0;
#define JJ(i,j) J[(i)*N+(j)]

    /* c[0] = x[12] + x[7] */
    JJ(0,  7) =  1.0;
    JJ(0, 12) =  1.0;

    /* c[1] = x[12] - x[7] */
    JJ(1,  7) = -1.0;
    JJ(1, 12) =  1.0;

    /* c[2] = x[4] + x[7] */
    JJ(2,  4) =  1.0;
    JJ(2,  7) =  1.0;

    /* c[3] = x[4] - x[7] */
    JJ(3,  4) =  1.0;
    JJ(3,  7) = -1.0;

    /* c[4] = x[5] + x[7] */
    JJ(4,  5) =  1.0;
    JJ(4,  7) =  1.0;

    /* c[5] = x[5] - x[7] */
    JJ(5,  5) =  1.0;
    JJ(5,  7) = -1.0;

    /* c[6] = x[13] - x[12] + x[4]*x[5]/x[7]
       ELIM element A(3,3,2): V1=X(3,2,2)=x[4], V2=X(2,3,2)=x[5], V3=X(2,2,2)=x[7]
       d/dx[4]  = x[5]/x[7]
       d/dx[5]  = x[4]/x[7]
       d/dx[7]  = -x[4]*x[5]/x[7]^2
       d/dx[12] = -1
       d/dx[13] =  1 */
    JJ(6,  4) =  x[5] / x[7];
    JJ(6,  5) =  x[4] / x[7];
    JJ(6,  7) = -x[4] * x[5] / (x[7] * x[7]);
    JJ(6, 12) = -1.0;
    JJ(6, 13) =  1.0;

    /* c[7] = x[12] - x[8] + x[6]*x[2]/x[0]
       ELIM element A(3,3,1): V1=X(3,1,1)=x[6], V2=X(1,3,1)=x[2], V3=X(1,1,1)=x[0]
       d/dx[0]  = -x[6]*x[2]/x[0]^2
       d/dx[2]  = x[6]/x[0]
       d/dx[6]  = x[2]/x[0]
       d/dx[8]  = -1
       d/dx[12] =  1 */
    JJ(7,  0) = -x[6] * x[2] / (x[0] * x[0]);
    JJ(7,  2) =  x[6] / x[0];
    JJ(7,  6) =  x[2] / x[0];
    JJ(7,  8) = -1.0;
    JJ(7, 12) =  1.0;

    /* c[8] = x[5] - x[10] + x[3]*x[2]/x[0]
       ELIM element A(2,3,1): V1=X(2,1,1)=x[3], V2=X(1,3,1)=x[2], V3=X(1,1,1)=x[0]
       d/dx[0]  = -x[3]*x[2]/x[0]^2
       d/dx[2]  = x[3]/x[0]
       d/dx[3]  = x[2]/x[0]
       d/dx[5]  =  1
       d/dx[10] = -1 */
    JJ(8,  0) = -x[3] * x[2] / (x[0] * x[0]);
    JJ(8,  2) =  x[3] / x[0];
    JJ(8,  3) =  x[2] / x[0];
    JJ(8,  5) =  1.0;
    JJ(8, 10) = -1.0;

    /* c[9] = x[4] - x[9] + x[6]*x[1]/x[0]
       ELIM element A(3,2,1): V1=X(3,1,1)=x[6], V2=X(1,2,1)=x[1], V3=X(1,1,1)=x[0]
       d/dx[0]  = -x[6]*x[1]/x[0]^2
       d/dx[1]  = x[6]/x[0]
       d/dx[4]  =  1
       d/dx[6]  = x[1]/x[0]
       d/dx[9]  = -1 */
    JJ(9,  0) = -x[6] * x[1] / (x[0] * x[0]);
    JJ(9,  1) =  x[6] / x[0];
    JJ(9,  4) =  1.0;
    JJ(9,  6) =  x[1] / x[0];
    JJ(9,  9) = -1.0;

    /* c[10] = x[7] - x[11] + x[3]*x[1]/x[0]
       ELIM element A(2,2,1): V1=X(2,1,1)=x[3], V2=X(1,2,1)=x[1], V3=X(1,1,1)=x[0]
       d/dx[0]  = -x[3]*x[1]/x[0]^2
       d/dx[1]  = x[3]/x[0]
       d/dx[3]  = x[1]/x[0]
       d/dx[7]  =  1
       d/dx[11] = -1 */
    JJ(10,  0) = -x[3] * x[1] / (x[0] * x[0]);
    JJ(10,  1) =  x[3] / x[0];
    JJ(10,  3) =  x[1] / x[0];
    JJ(10,  7) =  1.0;
    JJ(10, 11) = -1.0;

#undef JJ
}

static const cutestc_problem P = {
    .name = "GAUSSELM", .classif = "LOR2-AN-V-V",
    .n = N, .m = M,
    .x0 = x0, .xl = xl, .xu = xu,
    .cl = cl, .cu = cu,
    .obj = obj, .grad = grad, .hess = hess, .cons = cons, .jac = jac,
};

const cutestc_problem *cutestc_get_problem(void) { return &P; }
