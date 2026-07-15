/*
 * LUBRIFC - Elastodynamic lubrication problem by Kostreva.
 * Classification: QOR2-MN-V-V
 *
 * Source: M.M. Kostreva, "Elasto-hydrodynamic lubrification: a non-linear
 * complementarity problem", Int. J. Numer. Methods Fluids, 4:377-397, 1984.
 * SIF: Ph. Toint, June 1990. Corrected by S. Leyffer, September 2000.
 *
 * Parameters: NN=50, N=5*NN=250, 2N=500
 *   ALPHA=1.838, LAMBDA=1.642, XA=-3.0, XF=2.0
 *   DX = (XF-XA)/N = 5/250 = 0.02,  PI = 3.1415926535
 *
 * SIF variables (declaration order): K, P(0..500 even), H(1..499 odd), R(2..498 even)
 *
 * CUTEst variable ordering (n=751, 0-based):
 *   x[0]        = R(498)      [0,+inf)
 *   x[1]        = R(496)      [0,+inf)
 *   x[2..250]   = P(2..498)   [0,3]      x[2+(I-2)/2] = P(I), I=2,4,...,498
 *   x[251..497] = R(494..2)   [0,+inf)   x[249+(498-I)/2] = R(I), I=2,...,494
 *   x[498..501] = H(493..499) free        x[501-(499-J)/2] = H(J), J=493,495,497,499
 *   x[502..747] = H(491..1)   free        x[498+(499-J)/2] = H(J), J=1,...,491
 *   x[748]      = P(500)      fixed=0
 *   x[749]      = P(0)        fixed=0
 *   x[750]      = K           [0,+inf)
 *
 * CUTEst constraint ordering (m=500, 0-based):
 *   c[0]       = R0:     sum(2*DX/PI * P(I), I=2..498) + DX/PI*P(500) - 1  [linear]
 *   c[1..250]  = DH(J),  J=499,497,...,1  (c[1+(499-J)/2] = DH(J))         [linear]
 *   c[251..499]= DR(I),  I=498,496,...,2  (c[251+(498-I)/2] = DR(I))        [nonlinear]
 *
 * Objective: f(x) = SUM_{I=2,4,...,498} P(I)*R(I)    (COMPL group)
 *
 * Constraint bodies (all equality = 0):
 *   R0:    sum_{I=2..498,even} (2*DX/PI)*P(I) + (DX/PI)*P(500) - 1
 *   DH(J): K - H(J) + sum_{I=2..498,even} C(I,J)*P(I) + XJ^2 + 1
 *          where XJ = XA + J*(DX/2),  C(I,J) defined below.
 *   DR(I): (LAMBDA/DX)*(H(I+1)-H(I-1)) - R(I) + (1/DX^2)*(ER(I-1) - ER(I+1))
 *          where ER(J) = (P(J-1)-P(J+1))*H(J)^3*exp(-ALPHA/2*(P(J-1)+P(J+1)))
 *
 * C(I,J) coefficient, with g(k) = k*(DX/2)*log(|k*(DX/2)|):
 *   C(2,  J) = g(-J)/(2*PI) - g(4-J)/PI
 *   C(I', J) = (g(I'-2-J) - g(I'+2-J)) / PI    for I'=4,...,496
 *   C(498, J) = g(496-J)/PI - g(500-J)/(2*PI)
 */
#include "cutestc.h"
#include <math.h>

#define NN  50
#define N   (5*NN)          /* 250 */
#define TN  (2*N)           /* 500 */
#define NV  751
#define NC  500

static const double ALPHA  = 1.838;
static const double LAMBDA = 1.642;
static const double XA     = -3.0;
static const double PI_VAL = 3.1415926535;
static const double DX     = 5.0 / (5.0 * NN);   /* 0.02 */

/* Derived constants */
#define DX_HALF   (DX * 0.5)
#define L_DX      (LAMBDA / DX)     /* 82.1 */
#define INV_DX2   (1.0 / (DX * DX))/* 2500 */
#define TWO_DX_PI (2.0 * DX / PI_VAL)
#define DX_PI     (DX / PI_VAL)

/* Variable index helpers (CUTEst ordering) */
static int P_IDX(int I) {
    if (I == 0)   return 749;
    if (I == TN)  return 748;
    return (I - 2) / 2 + 2;        /* I=2..498: x[2..250] */
}
static int H_IDX(int J) {
    /* J=493..499: x[501-(499-J)/2]; J=1..491: x[498+(499-J)/2] */
    if (J >= 493) return 501 - (499 - J) / 2;
    return 498 + (499 - J) / 2;
}
static int R_IDX(int I) {
    if (I == 498) return 0;
    if (I == 496) return 1;
    return 249 + (498 - I) / 2;    /* I=2..494: x[251..497] */
}
#define K_IDX 750

/* Constraint index helpers (CUTEst ordering) */
#define R0_IDX    0
static int DH_IDX(int J) { return 1 + (499 - J) / 2; }   /* J=1..499 odd */
static int DR_IDX(int I) { return 251 + (498 - I) / 2; }  /* I=2..498 even */

/* g(k) = k*(DX/2)*log(|k*(DX/2)|); odd function, g(0)=0 */
static double g(int k)
{
    double v = (double)k * DX_HALF;
    double av = (v < 0.0) ? -v : v;
    if (av == 0.0) return 0.0;
    return v * log(av);
}

/* C(I',J) coefficient of P(I') in DH(J) constraint */
static double C_coef(int Ip, int J)
{
    double inv_pi = 1.0 / PI_VAL;
    if (Ip == 2)
        return g(-J) * (0.5 * inv_pi) - g(4 - J) * inv_pi;
    if (Ip == TN - 2) /* 498 */
        return g(Ip - 2 - J) * inv_pi - g(TN - J) * (0.5 * inv_pi);
    return (g(Ip - 2 - J) - g(Ip + 2 - J)) * inv_pi;
}

/* REY element: ER(J) = (P(J-1)-P(J+1))*H(J)^3*exp(-ALPHA/2*(P(J-1)+P(J+1))) */
static double ER(const double *x, int J)
{
    double pa    = x[P_IDX(J - 1)];
    double pb    = x[P_IDX(J + 1)];
    double h     = x[H_IDX(J)];
    double ha    = -0.5 * ALPHA;
    double earg  = ha * (pa + pb);
    double e     = exp(earg);
    double pampb = pa - pb;
    double hcb   = h * h * h;
    return pampb * hcb * e;
}

/* ---------- Objective ---------- */

static double obj(const double *x)
{
    double f = 0.0;
    int I;
    for (I = 2; I <= TN - 2; I += 2)
        f += x[P_IDX(I)] * x[R_IDX(I)];
    return f;
}

static void grad(const double *x, double *gout)
{
    int k;
    for (k = 0; k < NV; ++k) gout[k] = 0.0;
    int I;
    for (I = 2; I <= TN - 2; I += 2) {
        gout[P_IDX(I)] = x[R_IDX(I)];
        gout[R_IDX(I)] = x[P_IDX(I)];
    }
}

static void hess(const double *x, double *h)
{
    (void)x;
    int k;
    for (k = 0; k < NV * NV; ++k) h[k] = 0.0;
    int I;
    for (I = 2; I <= TN - 2; I += 2) {
        int p = P_IDX(I);
        int r = R_IDX(I);
        h[p * NV + r] = 1.0;
        h[r * NV + p] = 1.0;
    }
}

/* ---------- Constraints ---------- */

static void cons(const double *x, double *c)
{
    int I, J;

    /* c[0] = R0 */
    {
        double val = 0.0;
        for (I = 2; I <= TN - 2; I += 2)
            val += TWO_DX_PI * x[P_IDX(I)];
        val += DX_PI * x[P_IDX(TN)];
        c[R0_IDX] = val - 1.0;
    }

    /* c[1..250] = DH(J) for J=499,497,...,1 */
    for (J = 1; J <= TN - 1; J += 2) {
        double xj  = XA + (double)J * DX_HALF;
        double rhs = xj * xj + 1.0;   /* = -(constant_g) = XJ^2+1 */
        double val = x[K_IDX] - x[H_IDX(J)] + rhs;
        for (I = 2; I <= TN - 2; I += 2)
            val += C_coef(I, J) * x[P_IDX(I)];
        c[DH_IDX(J)] = val;
    }

    /* c[251..499] = DR(I) for I=498,496,...,2 */
    for (I = 2; I <= TN - 2; I += 2) {
        double er_im1 = ER(x, I - 1);
        double er_ip1 = ER(x, I + 1);
        c[DR_IDX(I)] = L_DX * (x[H_IDX(I + 1)] - x[H_IDX(I - 1)])
                       - x[R_IDX(I)]
                       + INV_DX2 * (er_im1 - er_ip1);
    }
}

static void jac(const double *x, double *J_out)
{
    int I, J;
    int k;
    for (k = 0; k < NC * NV; ++k) J_out[k] = 0.0;

    /* Row 0: R0 */
    for (I = 2; I <= TN - 2; I += 2)
        J_out[R0_IDX * NV + P_IDX(I)] = TWO_DX_PI;
    J_out[R0_IDX * NV + P_IDX(TN)] = DX_PI;

    /* Rows 1..250: DH(J) for J=499..1 */
    for (J = 1; J <= TN - 1; J += 2) {
        int row = DH_IDX(J);
        J_out[row * NV + K_IDX]    =  1.0;
        J_out[row * NV + H_IDX(J)] = -1.0;
        for (I = 2; I <= TN - 2; I += 2)
            J_out[row * NV + P_IDX(I)] = C_coef(I, J);
    }

    /* Rows 251..499: DR(I) for I=498..2 */
    for (I = 2; I <= TN - 2; I += 2) {
        int row = DR_IDX(I);

        /* Linear terms */
        J_out[row * NV + H_IDX(I + 1)] =  L_DX;
        J_out[row * NV + H_IDX(I - 1)] = -L_DX;
        J_out[row * NV + R_IDX(I)]     = -1.0;

        /* Nonlinear: ER(I-1) with ESCALE +INV_DX2, ER(I+1) with ESCALE -INV_DX2 */
        /* ER(J): PA=P(J-1), PB=P(J+1), H=H(J). Derivatives of F=(PA-PB)*HCB*E:
         * dF/dPA = T1*HCB*E  where T1=(PA-PB)*HA+1, HA=-ALPHA/2
         * dF/dPB = T2*HCB*E  where T2=(PA-PB)*HA-1
         * dF/dH  = 3*(PA-PB)*H^2*E */

        /* ER(I-1): J=I-1, PA=P(I-2), PB=P(I), H=H(I-1) */
        {
            int Jj   = I - 1;
            double pa    = x[P_IDX(Jj - 1)];
            double pb    = x[P_IDX(Jj + 1)];
            double hv    = x[H_IDX(Jj)];
            double ha    = -0.5 * ALPHA;
            double pampb = pa - pb;
            double e     = exp(ha * (pa + pb));
            double hsq   = hv * hv;
            double hcb   = hsq * hv;
            double t1    = pampb * ha + 1.0;
            double t2    = pampb * ha - 1.0;
            J_out[row * NV + P_IDX(Jj - 1)] += INV_DX2 * (t1 * hcb * e);
            J_out[row * NV + P_IDX(Jj + 1)] += INV_DX2 * (t2 * hcb * e);
            J_out[row * NV + H_IDX(Jj)]     += INV_DX2 * (3.0 * pampb * hsq * e);
        }

        /* ER(I+1): J=I+1, PA=P(I), PB=P(I+2), H=H(I+1) — subtracted */
        {
            int Jj   = I + 1;
            double pa    = x[P_IDX(Jj - 1)];
            double pb    = x[P_IDX(Jj + 1)];
            double hv    = x[H_IDX(Jj)];
            double ha    = -0.5 * ALPHA;
            double pampb = pa - pb;
            double e     = exp(ha * (pa + pb));
            double hsq   = hv * hv;
            double hcb   = hsq * hv;
            double t1    = pampb * ha + 1.0;
            double t2    = pampb * ha - 1.0;
            J_out[row * NV + P_IDX(Jj - 1)] -= INV_DX2 * (t1 * hcb * e);
            J_out[row * NV + P_IDX(Jj + 1)] -= INV_DX2 * (t2 * hcb * e);
            J_out[row * NV + H_IDX(Jj)]     -= INV_DX2 * (3.0 * pampb * hsq * e);
        }
    }
}

/* ---------- Static metadata arrays (filled in init_arrays) ---------- */

static double x0_arr[NV];
static double xl_arr[NV];
static double xu_arr[NV];
static double cl_arr[NC];
static double cu_arr[NC];
static int    initialized = 0;

static void init_arrays(void)
{
    int I, J;

    /* Default: xl=0 (CUTEst default), xu=+INF */
    for (I = 0; I < NV; ++I) {
        xl_arr[I] = 0.0;
        xu_arr[I] = CUTESTC_INF;
        x0_arr[I] = 0.0;
    }

    /* P(I=2..498): [0, 3] */
    for (I = 2; I <= TN - 2; I += 2) {
        xl_arr[P_IDX(I)] = 0.0;
        xu_arr[P_IDX(I)] = 3.0;
    }

    /* P(0) and P(500): fixed at 0 */
    xl_arr[P_IDX(0)]  = 0.0;
    xu_arr[P_IDX(0)]  = 0.0;
    xl_arr[P_IDX(TN)] = 0.0;
    xu_arr[P_IDX(TN)] = 0.0;

    /* H(J): free */
    for (J = 1; J <= TN - 1; J += 2) {
        xl_arr[H_IDX(J)] = -CUTESTC_INF;
        xu_arr[H_IDX(J)] =  CUTESTC_INF;
    }

    /* K: free (XR = free in this context) */
    xl_arr[K_IDX] = -CUTESTC_INF;
    xu_arr[K_IDX] =  CUTESTC_INF;

    /* R(I): [0, +INF) (default) */
    for (I = 2; I <= TN - 2; I += 2) {
        xl_arr[R_IDX(I)] = 0.0;
        xu_arr[R_IDX(I)] = CUTESTC_INF;
    }

    /* Start point: DEFAULT = 0 for all */

    /* P(I=2..200) = 0.02*XI + 0.06 where XI = XA + I*(DX/2) */
    {
        int fourNN = 4 * NN;  /* = 200 */
        for (I = 2; I <= fourNN; I += 2) {
            double xi  = XA + (double)I * DX_HALF;
            x0_arr[P_IDX(I)] = 0.02 * xi + 0.06;
        }
    }
    /* P(I=202..400) = sqrt(max(0, 1-XI^2)) */
    {
        int fourNN  = 4 * NN;  /* 200 */
        int eightNN = 8 * NN;  /* 400 */
        for (I = fourNN + 2; I <= eightNN; I += 2) {
            double xi  = XA + (double)I * DX_HALF;
            double val = 1.0 - xi * xi;
            x0_arr[P_IDX(I)] = (val > 0.0) ? sqrt(val) : 0.0;
        }
    }
    /* P(I=402..500): already 0 */

    /* H(J) start: XJ^2 where XJ = XA + J*(DX/2) */
    for (J = 1; J <= TN - 1; J += 2) {
        double xj = XA + (double)J * DX_HALF;
        x0_arr[H_IDX(J)] = xj * xj;
    }

    /* Constraint bounds: all equalities */
    for (I = 0; I < NC; ++I) {
        cl_arr[I] = 0.0;
        cu_arr[I] = 0.0;
    }
}

/* Wrappers */
static double _obj(const double *x) { return obj(x); }
static void   _grad(const double *x, double *g) { grad(x, g); }
static void   _hess(const double *x, double *h) { hess(x, h); }
static void   _cons(const double *x, double *c) { cons(x, c); }
static void   _jac(const double *x, double *J)  { jac(x, J); }

static cutestc_problem P;

const cutestc_problem *cutestc_get_problem(void)
{
    if (!initialized) {
        init_arrays();
        initialized = 1;
    }
    P.name    = "LUBRIFC";
    P.classif = "QOR2-MN-V-V";
    P.n       = NV;
    P.m       = NC;
    P.x0      = x0_arr;
    P.xl      = xl_arr;
    P.xu      = xu_arr;
    P.cl      = cl_arr;
    P.cu      = cu_arr;
    P.obj     = _obj;
    P.grad    = _grad;
    P.hess    = _hess;
    P.cons    = _cons;
    P.jac     = _jac;
    return &P;
}
