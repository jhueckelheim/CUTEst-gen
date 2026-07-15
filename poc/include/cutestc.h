/*
 * CUTEst-C: pure-C, self-contained reimplementation of CUTEst test problems.
 *
 * Each problem is one readable .c file that fills in a `cutestc_problem`
 * describing its metadata and provides plain C functions for the objective,
 * constraints, and their derivatives. No Fortran, no decoder, no data files.
 *
 * Value and derivatives are separate functions: obj / grad / hess for the
 * objective, and cons / jac for the constraints.
 */
#ifndef CUTESTC_H
#define CUTESTC_H

#include <stddef.h>

#define CUTESTC_INF 1e20 /* CUTEst convention for +/- "infinity" bounds */

/* Objective value: return f(x). */
typedef double (*cutestc_obj_fn)(const double *x);

/* Objective gradient: fill g[n] with grad f(x). */
typedef void (*cutestc_grad_fn)(const double *x, double *g);

/* Objective Hessian: fill h[n*n] (row-major, symmetric). */
typedef void (*cutestc_hess_fn)(const double *x, double *h);

/* Constraint bodies: fill c[m] with c_i(x). */
typedef void (*cutestc_cons_fn)(const double *x, double *c);

/* Constraint Jacobian: fill J[m*n] row-major, J[i*n+j] = dc_i/dx_j. */
typedef void (*cutestc_jac_fn)(const double *x, double *J);

typedef struct {
    const char *name;      /* problem name, e.g. "HS11"              */
    const char *classif;   /* SIF classification, e.g. "SQR2-AN-2-1" */
    int n;                 /* number of variables                    */
    int m;                 /* number of general constraints          */

    const double *x0;      /* starting point         [n]             */
    const double *xl;      /* lower bounds on x      [n]             */
    const double *xu;      /* upper bounds on x      [n]             */

    /* constraint bodies live in [cl, cu]; equalities have cl==cu.    */
    const double *cl;      /* lower bounds on c(x)   [m] or NULL     */
    const double *cu;      /* upper bounds on c(x)   [m] or NULL     */

    cutestc_obj_fn  obj;   /* objective value                        */
    cutestc_grad_fn grad;  /* objective gradient                     */
    cutestc_hess_fn hess;  /* dense objective Hessian, or NULL       */
    cutestc_cons_fn cons;  /* constraint bodies, or NULL             */
    cutestc_jac_fn  jac;   /* dense constraint Jacobian, or NULL     */
} cutestc_problem;

/* Every problem file defines exactly one of these. */
const cutestc_problem *cutestc_get_problem(void);

#endif /* CUTESTC_H */
