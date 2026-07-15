"""SIF file parser -> structured Problem model.

Parses the subset of the SIF language used by the CUTEst test problems into an
explicit model. Handles both unconstrained (all N groups) and constrained
(N + L/G/E groups) problems. Does not depend on SIFDecode or OUTSDIF.d.

SIF fields are column-oriented but in practice whitespace-separated tokens work
for the problems here; we tokenize each data line into whitespace fields and
also track the 1-char "indicator" in columns 2-3.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional

INF = 1e20

# Section headers that introduce blocks in the "data" part of a SIF file.
DATA_SECTIONS = {
    "VARIABLES", "COLUMNS", "GROUPS", "ROWS", "CONSTANTS", "RHS", "RHS'",
    "RANGES", "BOUNDS", "START POINT", "ELEMENT TYPE", "ELEMENT USES",
    "GROUP TYPE", "GROUP USES", "OBJECT BOUND", "HESSIAN", "QUADRATIC",
}


@dataclass
class ElementUse:
    name: str
    etype: str
    var_map: dict = field(default_factory=dict)   # internal EV name -> problem var
    params: dict = field(default_factory=dict)     # EP name -> value


@dataclass
class GroupUse:
    # elements (with their scale) attached to this group, plus group type
    elements: list = field(default_factory=list)   # list of (elem_name, escale)
    gtype: Optional[str] = None                    # group type name or None (trivial)


@dataclass
class ElementType:
    name: str
    evars: list = field(default_factory=list)      # elemental variable names
    ivars: list = field(default_factory=list)      # internal variable names (if any)
    params: list = field(default_factory=list)     # parameter names
    ranges: list = field(default_factory=list)     # (ivar, {evar: coef}) transforms
    temps: list = field(default_factory=list)      # (name, expr_src) assignments (A/R lines)
    f_src: Optional[str] = None
    g_src: dict = field(default_factory=dict)      # ivar/evar -> expr src
    h_src: dict = field(default_factory=dict)      # (a,b) -> expr src
    _last: tuple = None                            # last F/G/H/A target (for +cont.)


@dataclass
class GroupType:
    name: str
    arg: str                                       # the GV argument name (e.g. GVAR)
    params: list = field(default_factory=list)
    temps: list = field(default_factory=list)
    f_src: Optional[str] = None
    g_src: Optional[str] = None
    h_src: Optional[str] = None
    _last: tuple = None                            # last F/G/H/A target (for +cont.)


@dataclass
class Group:
    name: str
    kind: str                                      # 'N','L','G','E'
    linear: dict = field(default_factory=dict)     # var -> coef
    constant: float = 0.0
    scale: float = 1.0                             # group 'SCALE'
    range: Optional[float] = None                  # from RANGES


@dataclass
class Problem:
    name: str = ""
    classification: str = ""
    variables: list = field(default_factory=list)
    var_index: dict = field(default_factory=dict)
    groups: dict = field(default_factory=dict)     # name -> Group
    group_order: list = field(default_factory=list)
    constants: dict = field(default_factory=dict)
    ranges: dict = field(default_factory=dict)
    bounds_lo: dict = field(default_factory=dict)
    bounds_up: dict = field(default_factory=dict)
    start: dict = field(default_factory=dict)
    etypes: dict = field(default_factory=dict)     # name -> ElementType
    euses: dict = field(default_factory=dict)      # name -> ElementUse
    euse_order: list = field(default_factory=list)
    gtypes: dict = field(default_factory=dict)     # name -> GroupType
    guses: dict = field(default_factory=dict)      # group name -> GroupUse
    default_gtype: Optional[str] = None
    default_etype: Optional[str] = None
    _start_set: Optional[str] = None               # first START POINT set name
    _const_set: Optional[str] = None               # first CONSTANTS set name
    _range_set: Optional[str] = None               # first RANGES set name

    @property
    def n(self):
        return len(self.variables)

    @property
    def constraint_groups(self):
        return [g for g in self.group_order if self.groups[g].kind != "N"]

    @property
    def objective_groups(self):
        return [g for g in self.group_order if self.groups[g].kind == "N"]


def _fields(line: str):
    """Whitespace-split, then re-attach a standalone leading sign to the number
    that follows it (SIF often writes coefficients as '- 2.0' or '+ 1.0')."""
    toks = line.split()
    out = []
    i = 0
    while i < len(toks):
        t = toks[i]
        if t in ("-", "+") and i + 1 < len(toks) and _looks_numeric(toks[i + 1]):
            out.append(t + toks[i + 1])
            i += 2
        else:
            out.append(t)
            i += 1
    return out


def _looks_numeric(tok: str) -> bool:
    try:
        _num(tok)
        return True
    except ValueError:
        return False


# leading column indicators for CONSTANTS/RANGES/START data lines. In looped
# SIF these are X, Z, or two-char X?/Z? variants (XE, ZE, XV, ZV, ...). Plain
# SIF has no such indicator (the line starts directly with the set name).
_INDICATORS = {"X", "Z", "D", "A", "V"}


def _strip_indicator(f):
    """Drop a leading indicator token so the line starts with the set name."""
    if not f:
        return f
    t = f[0]
    if t in _INDICATORS:
        return f[1:]
    # two-char indicators like XE/ZE/XV/ZV/XL/XU begin with X or Z
    if len(t) == 2 and t[0] in ("X", "Z") and t[1].isalpha():
        return f[1:]
    return f


def _num(tok: str) -> float:
    return float(tok.replace("D", "E").replace("d", "E"))


def _strip_comment(line: str) -> str:
    # A line whose first non-blank char is '*' is a comment. Inline stars are data.
    return line


def parse_sif(path: str) -> Problem:
    from .preprocess import expand
    lines = expand(path)          # resolve parameters, loops, indexed names
    return parse_lines(lines)


def parse_lines(lines) -> Problem:
    p = Problem()
    section = None
    # which named routine block we're in: 'INIT' (data), 'ELEMENTS', 'GROUPS'
    part = "DATA"
    seen_endata = 0   # number of ENDATA seen; data block ends at the first
    cur_etype: Optional[ElementType] = None
    cur_gtype: Optional[GroupType] = None
    temporaries: list = []   # pending TEMPORARIES declarations for current routine

    lines = [ln.rstrip("\n") for ln in lines]
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        idx += 1
        if not line.strip():
            continue
        if line.lstrip().startswith("*"):
            # classification is conventionally written as a comment line
            stripped = line.lstrip("* ").rstrip()
            if stripped.lower().startswith("classification"):
                p.classification = stripped.split(None, 1)[1].strip()
            continue

        head = line.strip()

        # ---- top-level structural keywords ----
        if head.startswith("NAME"):
            f = _fields(line)
            p.name = f[1] if len(f) > 1 else ""
            continue
        if head.startswith("classification"):
            p.classification = head.split(None, 1)[1].strip()
            continue
        if head == "ENDATA":
            section = None
            cur_etype = cur_gtype = None
            seen_endata += 1
            if seen_endata >= 1 and part == "DATA":
                part = "AFTER_DATA"   # subsequent GROUPS/ELEMENTS are routine bodies
            continue

        # entering the ELEMENTS / GROUPS routine parts (only after the data block)
        first_word = head.split()[0]
        if first_word == "ELEMENTS" and part != "DATA":
            part = "ELEMENTS"
            section = None
            continue
        if first_word == "GROUPS" and part != "DATA":
            part = "GROUPS_ROUTINE"
            section = None
            continue

        # section headers (must match exactly at line start, allowing 'START POINT')
        matched_section = None
        for sec in sorted(DATA_SECTIONS, key=len, reverse=True):
            if head == sec or head.startswith(sec + " ") or head == sec:
                if head == sec:
                    matched_section = sec
                    break
        if matched_section is None:
            # some sections have a trailing problem name, e.g. "GROUPS   HS3"
            first = head.split()[0]
            two = " ".join(head.split()[:2]) if len(head.split()) >= 2 else ""
            if two in DATA_SECTIONS:
                matched_section = two
            elif first in DATA_SECTIONS and first not in ("GROUPS",):
                matched_section = first
            elif first == "GROUPS" and part == "DATA":
                matched_section = "GROUPS"

        if matched_section:
            section = matched_section
            if section == "GROUP TYPE" and part == "GROUPS_ROUTINE":
                pass
            continue

        if part == "DATA":
            _parse_data_line(p, section, line)
        elif part == "ELEMENTS":
            cur_etype = _parse_elements_line(p, line, cur_etype, temporaries)
        elif part == "GROUPS_ROUTINE":
            cur_gtype = _parse_groups_routine_line(p, line, cur_gtype, temporaries)

    # finalize var index
    p.var_index = {v: i for i, v in enumerate(p.variables)}
    _finalize_bounds(p)
    return p


# --------------------------------------------------------------------------
# DATA part
# --------------------------------------------------------------------------

def _parse_data_line(p: Problem, section, line):
    f = _fields(line)
    if not f:
        return

    if section in ("VARIABLES", "COLUMNS"):
        # variable declaration lines. In looped SIF the first token is a column
        # indicator ('X' = declare); the name follows. In plain SIF it's just the
        # name. Detect and strip a bare 'X'/'XR'/'XF' indicator.
        if f[0] in ("X", "XR", "XF", "XV") and len(f) >= 2:
            f = f[1:]
        name = f[0]
        if name not in p.var_index:
            p.var_index[name] = len(p.variables)
            p.variables.append(name)
        # COLUMNS may also carry linear group entries (var group coef ...)
        if section == "COLUMNS" and len(f) >= 3:
            _add_linear(p, f)
        return

    if section in ("GROUPS", "ROWS"):
        _parse_group_decl(p, f)
        return

    if section in ("CONSTANTS", "RHS", "RHS'"):
        # [indicator] <set-name> <group> <val> [<group> <val>]  (first set wins)
        f = _strip_indicator(f)
        if p._const_set is None:
            p._const_set = f[0]
        elif f[0] != p._const_set:
            return
        toks = f[1:]
        for i in range(0, len(toks) - 1, 2):
            p.constants[toks[i]] = _num(toks[i + 1])
        return

    if section == "RANGES":
        f = _strip_indicator(f)
        if p._range_set is None:
            p._range_set = f[0]
        elif f[0] != p._range_set:
            return
        toks = f[1:]
        for i in range(0, len(toks) - 1, 2):
            p.ranges[toks[i]] = _num(toks[i + 1])
        return

    if section == "BOUNDS":
        _parse_bound(p, f)
        return

    if section == "START POINT":
        # forms:
        #   [ind] <set-name> <var> <val> [<var> <val>]
        #   V     <set-name> 'DEFAULT' <val>   -> default start for all components
        # Several named starting vectors may exist; CUTEst uses the FIRST one.
        if f[0] == "V":
            f = f[1:]
        f = _strip_indicator(f)
        set_name = f[0]
        if p._start_set is None:
            p._start_set = set_name
        elif set_name != p._start_set:
            return  # ignore later starting vectors
        toks = f[1:]
        for i in range(0, len(toks) - 1, 2):
            key = toks[i]
            if key == "'DEFAULT'":
                p._default_start = _num(toks[i + 1])
            else:
                p.start[key] = _num(toks[i + 1])
        return

    if section == "ELEMENT TYPE":
        _parse_element_type_decl(p, f)
        return

    if section == "ELEMENT USES":
        _parse_element_use(p, f)
        return

    if section == "GROUP TYPE":
        _parse_group_type_decl(p, f)
        return

    if section == "GROUP USES":
        _parse_group_use(p, f)
        return

    if section == "OBJECT BOUND":
        return  # not needed for evaluation


def _parse_group_decl(p: Problem, f):
    # forms:  <kind> <group> [<var> <coef> ...]
    #         <group> <var> <coef> ...        (kind defaults to N/objective)
    # 'X' prefix (XN/XL/XG/XE) is the same kind with an explicit field layout;
    # 'Z' prefix uses a parameter value in the last column (handled after expansion).
    kinds = {"N", "L", "G", "E"}
    if f and len(f[0]) == 2 and f[0][0] in ("X", "Z") and f[0][1] in kinds:
        f = [f[0][1]] + f[1:]
    if f[0] in kinds:
        kind = f[0]
        gname = f[1]
        rest = f[2:]
    else:
        kind = "N"
        gname = f[0]
        rest = f[1:]
    g = p.groups.get(gname)
    if g is None:
        g = Group(name=gname, kind=kind)
        p.groups[gname] = g
        p.group_order.append(gname)
    else:
        if f[0] in kinds:
            g.kind = kind
    # linear entries / SCALE
    i = 0
    while i < len(rest) - 1:
        key = rest[i]
        if key == "'SCALE'":
            g.scale = _num(rest[i + 1])
        else:
            var = key
            coef = _num(rest[i + 1])
            g.linear[var] = g.linear.get(var, 0.0) + coef
        i += 2


def _add_linear(p, f):
    var = f[0]
    rest = f[1:]
    for i in range(0, len(rest) - 1, 2):
        gname = rest[i]
        coef = _num(rest[i + 1])
        g = p.groups.get(gname)
        if g is None:
            g = Group(name=gname, kind="N")
            p.groups[gname] = g
            p.group_order.append(gname)
        g.linear[var] = g.linear.get(var, 0.0) + coef


def _parse_bound(p: Problem, f):
    # <btype> <probname> <var|'DEFAULT'> [<val>]
    btype = f[0]
    # strip X/Z indicator prefix on bound types: XL->LO? No: XL means 'L' bound
    # (lower). The SIF bound codes are LO/UP/FX/FR/MI/PL; the X-variants are
    # XL/XU/XX/XR/XF and Z-variants ZL/ZU set the same with a value/param.
    prefix_map = {
        "XL": "LO", "XU": "UP", "XX": "FX", "XR": "FR", "XF": "FR",
        "ZL": "LO", "ZU": "UP", "ZX": "FX",
    }
    btype = prefix_map.get(btype, btype)
    if btype not in ("LO", "UP", "FX", "FR", "MI", "PL"):
        return  # ignore variable-scaling 'V' lines etc. (don't affect f/grad/hess)
    target = f[2] if len(f) > 2 else None
    val = _num(f[3]) if len(f) > 3 else None
    if target == "'DEFAULT'":
        # record per-side defaults; applied in _finalize_bounds
        if btype == "FR":
            p._def_lo, p._def_up = -INF, INF
        elif btype == "LO":
            p._def_lo = val
        elif btype == "UP":
            p._def_up = val
        elif btype == "FX":
            p._def_lo = p._def_up = val
        elif btype == "MI":
            p._def_lo = -INF
        elif btype == "PL":
            p._def_up = INF
        return
    if btype == "FR":
        p.bounds_lo[target] = -INF
        p.bounds_up[target] = INF
    elif btype == "LO":
        p.bounds_lo[target] = val
    elif btype == "UP":
        p.bounds_up[target] = val
    elif btype == "FX":
        p.bounds_lo[target] = val
        p.bounds_up[target] = val
    elif btype == "MI":
        p.bounds_lo[target] = -INF
    elif btype == "PL":
        p.bounds_up[target] = INF


def _parse_element_type_decl(p: Problem, f):
    # 'EV' <etype> <var> [<var>] | 'IV' <etype> <ivar> | 'EP' <etype> <param>
    tag = f[0]
    etname = f[1]
    et = p.etypes.get(etname)
    if et is None:
        et = ElementType(name=etname)
        p.etypes[etname] = et
    for tok in f[2:]:
        if tag == "EV":
            et.evars.append(tok)
        elif tag == "IV":
            et.ivars.append(tok)
        elif tag == "EP":
            et.params.append(tok)


def _parse_element_use(p: Problem, f):
    # 'T' <elem|'DEFAULT'> <etype> | 'V' <elem> <evar> <var> | 'P' <elem> <param> <val>
    tag = f[0]
    if tag in ("T", "XT"):
        target = f[1]
        etype = f[2]
        if target == "'DEFAULT'":
            p.default_etype = etype
            return
        eu = p.euses.get(target)
        if eu is None:
            eu = ElementUse(name=target, etype=etype)
            p.euses[target] = eu
            p.euse_order.append(target)
        else:
            eu.etype = etype
        return
    # V / P lines target an element instance
    target = f[1]
    eu = p.euses.get(target)
    if eu is None:
        eu = ElementUse(name=target, etype=p.default_etype)
        p.euses[target] = eu
        p.euse_order.append(target)
    if tag == "V":
        # <elem> <evar> <var> [<evar> <var>]
        rest = f[2:]
        for i in range(0, len(rest) - 1, 2):
            eu.var_map[rest[i]] = rest[i + 1]
    elif tag == "P":
        rest = f[2:]
        for i in range(0, len(rest) - 1, 2):
            eu.params[rest[i]] = _num(rest[i + 1])


def _parse_group_type_decl(p: Problem, f):
    # 'GV' <gtype> <arg>
    if f[0] == "GV":
        gt = p.gtypes.get(f[1])
        if gt is None:
            gt = GroupType(name=f[1], arg=f[2])
            p.gtypes[f[1]] = gt


def _parse_group_use(p: Problem, f):
    # 'T' <group|'DEFAULT'> <gtype> | 'E' <group> <elem> [<escale>] <elem> ...
    tag = f[0]
    if tag in ("T", "XT"):
        target = f[1]
        gtype = f[2]
        if target == "'DEFAULT'":
            p.default_gtype = gtype
            return
        gu = p.guses.setdefault(target, GroupUse())
        gu.gtype = gtype
        return
    if tag in ("E", "XE"):
        target = f[1]
        gu = p.guses.setdefault(target, GroupUse())
        rest = f[2:]
        i = 0
        while i < len(rest):
            elem = rest[i]
            escale = 1.0
            if i + 1 < len(rest):
                # next token is an escale if it parses as a number
                try:
                    escale = _num(rest[i + 1])
                    i += 2
                except ValueError:
                    i += 1
            else:
                i += 1
            gu.elements.append((elem, escale))
        return


# --------------------------------------------------------------------------
# ELEMENTS routine part
# --------------------------------------------------------------------------

def _parse_elements_line(p: Problem, line, cur, temporaries):
    f = _fields(line)
    if not f:
        return cur
    tag = f[0]
    if tag == "TEMPORARIES":
        return cur
    if tag == "T":
        # start a new element type body
        etname = f[1]
        cur = p.etypes.get(etname)
        if cur is None:
            cur = ElementType(name=etname)
            p.etypes[etname] = cur
        return cur
    if cur is None:
        return cur
    if tag == "A":
        # 'A' <tempname> <expr...>
        expr = line.split(None, 2)[2]
        cur.temps.append((f[1], expr))
        cur._last = ("A", len(cur.temps) - 1)
    elif tag == "A+":
        i = cur._last[1]
        cur.temps[i] = (cur.temps[i][0], cur.temps[i][1] + " " + line.split(None, 1)[1])
    elif tag == "R":
        # 'R' <ivar> <evar> <coef> [<evar> <coef>]  -> internal-variable transform
        _parse_range_line(cur, f, line)
    elif tag == "F":
        cur.f_src = line.split(None, 1)[1] if len(f) > 1 else ""
        cur._last = ("F", None)
    elif tag == "F+":
        cur.f_src = (cur.f_src or "") + " " + line.split(None, 1)[1]
    elif tag == "G":
        cur.g_src[f[1]] = line.split(None, 2)[2]
        cur._last = ("G", f[1])
    elif tag == "G+":
        k = cur._last[1]
        cur.g_src[k] = cur.g_src[k] + " " + line.split(None, 1)[1]
    elif tag == "H":
        cur.h_src[(f[1], f[2])] = line.split(None, 3)[3]
        cur._last = ("H", (f[1], f[2]))
    elif tag == "H+":
        k = cur._last[1]
        cur.h_src[k] = cur.h_src[k] + " " + line.split(None, 1)[1]
    return cur


def _parse_range_line(cur: ElementType, f, line):
    # 'R' <ivar> <evar> <coef> [<evar> <coef>]
    ivar = f[1]
    rest = f[2:]
    m = {}
    for i in range(0, len(rest) - 1, 2):
        m[rest[i]] = _num(rest[i + 1])
    cur.ranges.append((ivar, m))


# --------------------------------------------------------------------------
# GROUPS routine part
# --------------------------------------------------------------------------

def _parse_groups_routine_line(p: Problem, line, cur, temporaries):
    f = _fields(line)
    if not f:
        return cur
    tag = f[0]
    if tag == "TEMPORARIES":
        return cur
    if tag == "T":
        gtname = f[1]
        cur = p.gtypes.get(gtname)
        if cur is None:
            cur = GroupType(name=gtname, arg="GVAR")
            p.gtypes[gtname] = cur
        return cur
    if cur is None:
        return cur
    if tag == "A":
        cur.temps.append((f[1], line.split(None, 2)[2]))
        cur._last = ("A", len(cur.temps) - 1)
    elif tag == "A+":
        i = cur._last[1]
        cur.temps[i] = (cur.temps[i][0], cur.temps[i][1] + " " + line.split(None, 1)[1])
    elif tag == "F":
        cur.f_src = line.split(None, 1)[1] if len(f) > 1 else ""
        cur._last = ("F", None)
    elif tag == "F+":
        cur.f_src = (cur.f_src or "") + " " + line.split(None, 1)[1]
    elif tag == "G":
        cur.g_src = line.split(None, 1)[1] if len(f) > 1 else ""
        cur._last = ("G", None)
    elif tag == "G+":
        cur.g_src = (cur.g_src or "") + " " + line.split(None, 1)[1]
    elif tag == "H":
        cur.h_src = line.split(None, 1)[1] if len(f) > 1 else ""
        cur._last = ("H", None)
    elif tag == "H+":
        cur.h_src = (cur.h_src or "") + " " + line.split(None, 1)[1]
    return cur


# --------------------------------------------------------------------------
# Post-processing
# --------------------------------------------------------------------------

def _finalize_bounds(p: Problem):
    p._default_lo = getattr(p, "_def_lo", 0.0)
    p._default_up = getattr(p, "_def_up", INF)
