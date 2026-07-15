"""Generate a self-contained C file (cutestc.h API) from a parsed SIF Problem.

Strategy: rather than emit long closed-form expressions, emit C that mirrors the
CUTEst groups-partially-separable assembly numerically at run time, but with all
structure (which elements/vars/params/scales belong to each group) baked in as
straight-line C. Element and group function values AND their derivatives are
computed by evaluating the symbolically-differentiated element/group formulas.

For each group g and point x:
    arg  = ( linear_g(x) - const_g + sum_e escale * elem_e(x) ) / scale_g
    val  = gscale_g * G_g(arg)              (G_g = identity if trivial)
    d val/dx_j = gscale_g * G_g'(arg) * (d arg/dx_j)
The objective is the sum of val over N-groups; constraint i is the val of its row.
Hessian (objective only, matching the harness which uses y=0):
    d2 val = gscale * [ G_g''(arg) * darg (x) darg^T  +  G_g'(arg) * d2 arg ]
where d2 arg comes from the element Hessians (scaled), divided by scale_g.

Elements with internal variables (RANGE) evaluate F/G/H in internal coords
u = R v and map back:  d/dv = R^T d/du,  d2/dv2 = R^T (d2/du2) R.
"""

from __future__ import annotations
from . import expr
from .expr import _simp


def _f(v: float) -> str:
    if v == int(v) and abs(v) < 1e15:
        return f"{int(v)}.0"
    return repr(v)


class CGen:
    def __init__(self, p):
        self.p = p
        self.lines = []

    def emit(self, s=""):
        self.lines.append(s)

    # ---- element evaluation helpers (emit a C block computing value/grad/hess) ----

    def _element_local(self, eu, tmp_prefix):
        """Return (value_expr, grad_map, hess_map) as C-source strings for one
        element instance, expressed in terms of x[...] via its var_map.

        grad_map: {problem_var_index: c_expr}   (d elem / d x_j)
        hess_map: {(i,j): c_expr}               (d2 elem / d x_i d x_j), i<=j
        """
        et = self.p.etypes[eu.etype]
        # map elemental variable -> problem variable index
        # substitution environment: symbol name -> C expression
        env = {}
        for ev in et.evars:
            xv = eu.var_map.get(ev)
            if xv is None:
                raise ValueError(f"element {eu.name}: EV {ev} unmapped")
            env[ev] = f"x[{self.p.var_index[xv]}]"
        for pn in et.params:
            if pn not in eu.params:
                raise ValueError(f"element {eu.name}: EP {pn} unset")
            env[pn] = _f(eu.params[pn])

        # internal-variable transform u = R v (each ivar is a linear combo of evars)
        # Build ivar -> {evar: coef}
        rmap = {iv: m for (iv, m) in et.ranges}
        has_internal = bool(et.ivars) and bool(rmap)

        # working (differentiation) variables and their C expressions
        if has_internal:
            work_vars = et.ivars
            # each internal var value in C:  sum coef * env[evar]
            for iv in et.ivars:
                terms = [f"{_f(c)} * {env[ev]}" for ev, c in rmap[iv].items()]
                env[iv] = "(" + " + ".join(terms) + ")"
        else:
            work_vars = et.evars

        # temporaries (A lines): name = expr in terms of env; substitute inline
        # We inline temporaries by parsing and substituting names.
        temp_ast = {}
        for tname, tsrc in et.temps:
            temp_ast[tname] = expr.parse(tsrc)

        def subst(node):
            """Return AST with temporaries expanded (recursively) but env-vars kept
            as Var so we can differentiate w.r.t. work variables."""
            if isinstance(node, expr.Var):
                if node.name in temp_ast:
                    return subst(temp_ast[node.name])
                return node
            for attr in ("a", "b", "arg"):
                if hasattr(node, attr):
                    setattr(node, attr, subst(getattr(node, attr)))
            return node

        f_ast = subst(expr.parse(et.f_src))

        # value in work vars, then substitute env for C emission
        def to_c(node):
            return _emit_with_env(_simp(node), env)

        value = to_c(f_ast)

        # gradient wrt work vars (use explicit G lines if present, else diff F)
        gwork = {}
        for wv in work_vars:
            if wv in et.g_src:
                gast = subst(expr.parse(et.g_src[wv]))
            else:
                gast = f_ast_diff(f_ast, wv)
            gwork[wv] = gast

        # hessian wrt work vars (explicit H if present else diff)
        hwork = {}
        for i, a in enumerate(work_vars):
            for b in work_vars[i:]:
                key = (a, b)
                if key in et.h_src:
                    hast = subst(expr.parse(et.h_src[key]))
                elif (b, a) in et.h_src:
                    hast = subst(expr.parse(et.h_src[(b, a)]))
                else:
                    hast = f_ast_diff(gwork[a], b)
                hwork[(a, b)] = hast

        # map work-var derivatives back to problem variables
        # d elem / d x_j = sum_wv (d elem/d wv) * (d wv / d x_j)
        # d wv/d x_j: for evars it's 1 if that evar maps to x_j; for ivars it's R coef.
        # Build dwork_dx[wv] = {xj_index: coef}
        dwork_dx = {}
        for wv in work_vars:
            if has_internal:
                coefs = {}
                for ev, c in rmap[wv].items():
                    xj = self.p.var_index[eu.var_map[ev]]
                    coefs[xj] = coefs.get(xj, 0.0) + c
                dwork_dx[wv] = coefs
            else:
                xj = self.p.var_index[eu.var_map[wv]]
                dwork_dx[wv] = {xj: 1.0}

        grad_map = {}   # xj -> c_expr
        for wv in work_vars:
            gexpr = to_c(gwork[wv])
            for xj, c in dwork_dx[wv].items():
                term = gexpr if c == 1.0 else f"({_f(c)} * {gexpr})"
                grad_map[xj] = term if xj not in grad_map else f"{grad_map[xj]} + {term}"

        # Chain rule for the element Hessian in problem variables:
        #   Hx[i,j] = sum over ordered work-var pairs (a,b) of R[a,i]*Hwork[a,b]*R[b,j]
        # We accumulate into a symmetric numeric-coefficient map keyed by (a,b)-expr,
        # summing coefficients, and finally emit only the upper triangle (i<=j).
        # coeff_terms[(lo,hi)] = { hwork_c_expr : total_coefficient }
        coeff_terms = {}
        wv_list = work_vars
        for ai, a in enumerate(wv_list):
            for bi, b in enumerate(wv_list):
                # hwork stored for a<=b (by construction); look up canonical
                key_ab = (a, b) if (a, b) in hwork else (b, a)
                hexpr = to_c(hwork[key_ab])
                for xi, ci in dwork_dx[a].items():
                    for xj, cj in dwork_dx[b].items():
                        if xi > xj:
                            continue  # store upper triangle only; full ordered sum
                                      # is captured because we iterate a,b over ALL pairs
                        coef = ci * cj
                        if coef == 0.0:
                            continue
                        bucket = coeff_terms.setdefault((xi, xj), {})
                        bucket[hexpr] = bucket.get(hexpr, 0.0) + coef

        hess_map = {}
        for key, bucket in coeff_terms.items():
            parts = []
            for hexpr, coef in bucket.items():
                if coef == 0.0:
                    continue
                parts.append(hexpr if coef == 1.0 else f"({_f(coef)} * {hexpr})")
            if parts:
                hess_map[key] = " + ".join(parts)

        return value, grad_map, hess_map

    # ---- group function: returns (val, d1, d2) C expressions in terms of `arg` ----

    def _group_funcs(self, gtype_name):
        """Return C-expression templates (as python format strings using {a} for the
        group argument) for the group value, first, and second derivative.
        A trivial group (no type) is the identity: val=a, d1=1, d2=0."""
        if gtype_name is None:
            return "{a}", "1.0", "0.0"
        gt = self.p.gtypes[gtype_name]
        env = {gt.arg: "{a}"}
        for tname, tsrc in gt.temps:
            env[tname] = _emit_with_env(_simp(expr.parse(tsrc)), env)
        f_ast = expr.parse(gt.f_src)
        val = _emit_with_env(_simp(f_ast), env)
        if gt.g_src:
            d1 = _emit_with_env(_simp(expr.parse(gt.g_src)), env)
        else:
            d1 = _emit_with_env(_simp(f_ast.diff(gt.arg)), env)
        if gt.h_src:
            d2 = _emit_with_env(_simp(expr.parse(gt.h_src)), env)
        else:
            d2 = _emit_with_env(_simp(f_ast.diff(gt.arg).diff(gt.arg)), env)
        return val, d1, d2

    def _gtype_of(self, gname):
        gu = self.p.guses.get(gname)
        if gu and gu.gtype:
            return gu.gtype
        return self.p.default_gtype

    def _elements_of(self, gname):
        gu = self.p.guses.get(gname)
        return gu.elements if gu else []

    # ---- per-group argument assembly ----

    def _emit_group_block(self, gname, want_hess):
        """Emit C computing, for group `gname`:
             a         : the group argument (after linear, constant, elements, scale)
             da[n]     : d a / d x   (only nonzero entries assigned)
             gval,gd1,gd2 : group value and derivatives of G wrt a
        Returns a dict describing what was emitted (nonzero da indices, hess terms)."""
        p = self.p
        g = p.groups[gname]
        n = p.n
        pre = f"g_{_cident(gname)}"
        L = self.emit

        # collect element contributions symbolically
        elem_vals = []       # C exprs summed into the argument (already escale-scaled)
        grad_accum = {}      # xj -> list of C terms  (d arg_raw / d xj)
        hess_accum = {}      # (i,j) -> list of C terms

        # linear part
        for var, coef in g.linear.items():
            xj = p.var_index[var]
            grad_accum.setdefault(xj, []).append(_f(coef))
            elem_vals.append(f"{_f(coef)} * x[{xj}]")

        # nonlinear elements
        for elem_name, escale in self._elements_of(gname):
            eu = p.euses[elem_name]
            val, gmap, hmap = self._element_local(eu, elem_name)
            s = "" if escale == 1.0 else f"{_f(escale)} * "
            elem_vals.append(f"{s}({val})")
            for xj, ex in gmap.items():
                term = ex if escale == 1.0 else f"{_f(escale)} * ({ex})"
                grad_accum.setdefault(xj, []).append(term)
            if want_hess:
                for key, ex in hmap.items():
                    term = ex if escale == 1.0 else f"{_f(escale)} * ({ex})"
                    hess_accum.setdefault(key, []).append(term)

        const = p.constants.get(gname, 0.0)
        raw = " + ".join(elem_vals) if elem_vals else "0.0"
        if const != 0.0:
            raw = f"({raw}) - {_f(const)}"
        L(f"    double {pre}_a = {raw};")

        # A group 'SCALE' s multiplies the GROUP VALUE (and its derivatives) by 1/s;
        # it does NOT divide the argument (verified: HS3, ROSENBR).
        gscale = 1.0 / g.scale if g.scale != 1.0 else 1.0

        # group function value/derivs (of G wrt the argument a)
        gval, gd1, gd2 = self._group_funcs(self._gtype_of(gname))
        # A trivial (identity) group has g'' == 0: the outer-product Hessian
        # term (g2 * da_i * da_j) vanishes. Detect that so _emit_hess can skip
        # the O(nnz^2) contributions entirely (crucial for big summed groups).
        g2_zero = (gd2.strip() in ("0.0", "0", "-0.0"))
        L(f"    double {pre}_g1 = {gd1.format(a=pre + '_a')};")
        if want_hess and not g2_zero:
            L(f"    double {pre}_g2 = {gd2.format(a=pre + '_a')};")

        # d arg / d x_j  (raw, argument is unscaled)
        da = {}
        for xj, terms in grad_accum.items():
            e = " + ".join(terms)
            L(f"    double {pre}_da{xj} = {e};")
            da[xj] = f"{pre}_da{xj}"

        return {
            "pre": pre, "gval": gval, "g1": f"{pre}_g1",
            "g2": (None if g2_zero else f"{pre}_g2") if want_hess else None,
            "g2_zero": g2_zero,
            "a": f"{pre}_a", "da": da, "hess": hess_accum, "scale": 1.0,
            "gscale": gscale,
        }

    # ---- full file ----

    def generate(self):
        p = self.p
        n, m = p.n, len(p.constraint_groups)
        L = self.emit
        cid = _cident(p.name)

        # header comment + includes
        L(f"/* Auto-generated by sif2c from {p.name}.SIF - do not edit by hand.")
        L(f" * classification {p.classification}   n={n} m={m}")
        L(" * Pure C (C99 + math.h); groups-partially-separable assembly. */")
        L('#include "cutestc.h"')
        L("#include <math.h>")
        L("")

        # metadata arrays
        dstart = getattr(p, "_default_start", 0.0)
        x0 = [p.start.get(v, dstart) for v in p.variables]
        xl, xu = self._var_bounds()
        L(f"static const double x0[{n}] = {{ {', '.join(_cf(v) for v in x0)} }};")
        L(f"static const double xl[{n}] = {{ {', '.join(_cf(v) for v in xl)} }};")
        L(f"static const double xu[{n}] = {{ {', '.join(_cf(v) for v in xu)} }};")
        if m:
            cl, cu = self._con_bounds()
            L(f"static const double cl[{m}] = {{ {', '.join(_cf(v) for v in cl)} }};")
            L(f"static const double cu[{m}] = {{ {', '.join(_cf(v) for v in cu)} }};")
        L("")

        self._emit_obj(n)
        self._emit_grad(n)
        self._emit_hess(n)
        if m:
            self._emit_cons(n, m)
            self._emit_jac(n, m)

        # problem struct
        L("static const cutestc_problem P = {")
        L(f'    .name = "{p.name}", .classif = "{p.classification}",')
        L(f"    .n = {n}, .m = {m},")
        L("    .x0 = x0, .xl = xl, .xu = xu,")
        if m:
            L("    .cl = cl, .cu = cu,")
            L("    .obj = obj, .grad = grad, .hess = hess, .cons = cons, .jac = jac,")
        else:
            L("    .cl = NULL, .cu = NULL,")
            L("    .obj = obj, .grad = grad, .hess = hess, .cons = NULL, .jac = NULL,")
        L("};")
        L("")
        L("const cutestc_problem *cutestc_get_problem(void) { return &P; }")
        return "\n".join(self.lines) + "\n"

    def _emit_obj(self, n):
        L = self.emit
        L("static double obj(const double *x)")
        L("{")
        L("    double f = 0.0;")
        for gname in self.p.objective_groups:
            info = self._emit_group_block(gname, want_hess=False)
            gval = info["gval"].format(a=info["a"])
            L(f"    f += {_gs(info)}({gval});")
            L("")
        L("    return f;")
        L("}")
        L("")

    def _emit_grad(self, n):
        L = self.emit
        L("static void grad(const double *x, double *g)")
        L("{")
        L(f"    for (int i = 0; i < {n}; i++) g[i] = 0.0;")
        for gname in self.p.objective_groups:
            info = self._emit_group_block(gname, want_hess=False)
            for xj, daexpr in info["da"].items():
                L(f"    g[{xj}] += {_gs(info)}{info['g1']} * {daexpr};")
            L("")
        L("}")
        L("")

    def _emit_hess(self, n):
        L = self.emit
        L("static void hess(const double *x, double *h)")
        L("{")
        L(f"    for (int i = 0; i < {n}*{n}; i++) h[i] = 0.0;")
        for gname in self.p.objective_groups:
            info = self._emit_group_block(gname, want_hess=True)
            da = info["da"]
            # term 1: g2 * da_i * da_j  -- only for nonlinear groups (g'' != 0).
            # Trivial/identity groups have g2 == 0, so the whole outer product is
            # skipped (otherwise a single large summed group would emit O(nnz^2)
            # dead statements, e.g. DIXMAAN* with n groups in one).
            if not info.get("g2_zero"):
                items = sorted(da.items())
                for a_i in range(len(items)):
                    for b_i in range(a_i, len(items)):
                        xi, ei = items[a_i]
                        xj, ej = items[b_i]
                        lo, hi = min(xi, xj), max(xi, xj)
                        L(f"    h[{lo}*{n}+{hi}] += {_gs(info)}{info['g2']} * {ei} * {ej};")
            # term 2: g1 * d2 arg   (element hessians)
            for (xi, xj), terms in info["hess"].items():
                e = " + ".join(terms)
                lo, hi = min(xi, xj), max(xi, xj)
                L(f"    h[{lo}*{n}+{hi}] += {_gs(info)}{info['g1']} * ({e});")
            L("")
        # symmetrize
        L(f"    for (int i = 0; i < {n}; i++)")
        L(f"        for (int j = i+1; j < {n}; j++)")
        L(f"            h[j*{n}+i] = h[i*{n}+j];")
        L("}")
        L("")

    def _emit_cons(self, n, m):
        L = self.emit
        L("static void cons(const double *x, double *c)")
        L("{")
        for ci, gname in enumerate(self.p.constraint_groups):
            info = self._emit_group_block(gname, want_hess=False)
            gval = info["gval"].format(a=info["a"])
            L(f"    c[{ci}] = {_gs(info)}({gval});")
            L("")
        L("}")
        L("")

    def _emit_jac(self, n, m):
        L = self.emit
        L("static void jac(const double *x, double *J)")
        L("{")
        L(f"    for (int i = 0; i < {m}*{n}; i++) J[i] = 0.0;")
        for ci, gname in enumerate(self.p.constraint_groups):
            info = self._emit_group_block(gname, want_hess=False)
            for xj, daexpr in info["da"].items():
                L(f"    J[{ci}*{n}+{xj}] += {_gs(info)}{info['g1']} * {daexpr};")
            L("")
        L("}")
        L("")

    # ---- bounds ----

    def _var_bounds(self):
        p = self.p
        lo = getattr(p, "_default_lo", 0.0)
        up = getattr(p, "_default_up", 1e20)
        xl, xu = [], []
        for v in p.variables:
            xl.append(p.bounds_lo.get(v, lo))
            xu.append(p.bounds_up.get(v, up))
        return xl, xu

    def _con_bounds(self):
        p = self.p
        cl, cu = [], []
        for gname in p.constraint_groups:
            g = p.groups[gname]
            rhs = p.constants.get(gname, 0.0)
            rng = p.ranges.get(gname)
            if g.kind == "E":
                cl.append(rhs); cu.append(rhs)
            elif g.kind == "L":
                if rng is not None:
                    cl.append(rhs - abs(rng)); cu.append(rhs)
                else:
                    cl.append(-1e20); cu.append(rhs)
            elif g.kind == "G":
                if rng is not None:
                    cl.append(rhs); cu.append(rhs + abs(rng))
                else:
                    cl.append(rhs); cu.append(1e20)
            else:
                cl.append(-1e20); cu.append(1e20)
        return cl, cu


def _gs(info):
    """Emit a 'gscale * ' prefix for a group, or '' when the scale is 1."""
    gs = info.get("gscale", 1.0)
    return "" if gs == 1.0 else f"{_f(gs)} * "


def _cident(name):
    return "".join(ch if ch.isalnum() else "_" for ch in name)


def _cf(v):
    if v >= 1e20:
        return "CUTESTC_INF"
    if v <= -1e20:
        return "-CUTESTC_INF"
    if v == int(v) and abs(v) < 1e15:
        return f"{int(v)}.0"
    return repr(v)


def f_ast_diff(node, var):
    return _simp(node.diff(var))


def _emit_with_env(node, env):
    """Emit C for an AST, replacing bare Var names using env (name->C expr)."""
    if isinstance(node, expr.Num):
        return node.to_c()
    if isinstance(node, expr.Var):
        return env.get(node.name, node.name)
    if isinstance(node, expr.Neg):
        return f"(-{_emit_with_env(node.a, env)})"
    if isinstance(node, expr.Call):
        cname, _ = expr.INTRINSICS[node.fname]
        return f"{cname}({_emit_with_env(node.arg, env)})"
    if isinstance(node, expr.Add):
        return f"({_emit_with_env(node.a, env)} + {_emit_with_env(node.b, env)})"
    if isinstance(node, expr.Sub):
        return f"({_emit_with_env(node.a, env)} - {_emit_with_env(node.b, env)})"
    if isinstance(node, expr.Mul):
        return f"({_emit_with_env(node.a, env)} * {_emit_with_env(node.b, env)})"
    if isinstance(node, expr.Div):
        return f"({_emit_with_env(node.a, env)} / {_emit_with_env(node.b, env)})"
    if isinstance(node, expr.Pow):
        # reuse Pow.to_c by temporarily emitting children
        a = _emit_with_env(node.a, env)
        if isinstance(node.b, expr.Num) and node.b.v == int(node.b.v) and 0 < node.b.v <= 4:
            return "(" + " * ".join([a] * int(node.b.v)) + ")"
        return f"pow({a}, {_emit_with_env(node.b, env)})"
    raise ValueError(f"cannot emit {type(node)}")
