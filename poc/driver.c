#include <stdio.h>
#include "cutestc.h"

int main(void)
{
    const cutestc_problem *p = cutestc_get_problem();
    double g[8], h[64], c[8], J[64];

    printf("problem %s (%s)  n=%d m=%d\n", p->name, p->classif, p->n, p->m);

    double f = p->obj(p->x0);
    printf("f(x0) = %.15g\n", f);

    p->grad(p->x0, g);
    printf("grad  =");
    for (int i = 0; i < p->n; i++) printf(" %.15g", g[i]);
    printf("\n");

    if (p->hess) {
        p->hess(p->x0, h);
        printf("hess  =");
        for (int i = 0; i < p->n * p->n; i++) printf(" %.15g", h[i]);
        printf("\n");
    }
    if (p->cons) {
        p->cons(p->x0, c);
        printf("c(x0) =");
        for (int i = 0; i < p->m; i++) printf(" %.15g", c[i]);
        printf("\n");
    }
    if (p->jac) {
        p->jac(p->x0, J);
        printf("J     =");
        for (int i = 0; i < p->m * p->n; i++) printf(" %.15g", J[i]);
        printf("\n");
    }
    return 0;
}
