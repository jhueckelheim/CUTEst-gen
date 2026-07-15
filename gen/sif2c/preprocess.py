"""SIF index-set / parameter / loop preprocessor.

CUTEst SIF files may be "parameterized": they declare integer and real
parameters, use DO/OD/ND loops, and reference indexed names like P(I,J) and
coefficients given by parameter name (the 'Z' line variants). This module
evaluates all of that and expands the file into a flat list of fully-instantiated
lines that the plain parser in sif.py can consume.

It works line-by-line, maintaining:
  - an integer/real parameter table (evaluated eagerly), and
  - a loop stack, so that lines inside DO...OD/ND are replayed for each index.

Only the constructs that appear in the CUTEst test set are implemented, but the
set is the standard SIF index language, so it generalizes.
"""

from __future__ import annotations
import math
import re

# Intrinsics allowed on RF/R(/AF/A( parameter cards (SIF spec section 3.2.3).
INTRINSIC = {
    "ABS": abs, "SQRT": math.sqrt, "EXP": math.exp,
    "LOG": math.log, "LOG10": math.log10,
    "SIN": math.sin, "COS": math.cos, "TAN": math.tan,
    "ARCSIN": math.asin, "ARCCOS": math.acos, "ARCTAN": math.atan,
    "ATAN": math.atan,  # tolerated alias
    "HYPSIN": math.sinh, "HYPCOS": math.cosh, "HYPTAN": math.tanh,
    "SINH": math.sinh, "COSH": math.cosh, "TANH": math.tanh,  # tolerated aliases
}


def _num(tok):
    return float(tok.replace("D", "E").replace("d", "E"))


class Preprocessor:
    def __init__(self):
        self.params = {}          # name -> number (int params stored as int)

    # -- parameter evaluation -------------------------------------------------

    def val(self, tok, env=None):
        """Resolve a token to a number: a literal, a loop index (env), or a
        parameter name (including an indexed array element like X(I)). Literal
        parse is tried first so a stray param cannot shadow a numeric literal."""
        try:
            return _num(tok)
        except ValueError:
            pass
        if env and tok in env:
            return float(env[tok])
        if tok in self.params:
            return self.params[tok]
        # indexed array element, e.g. X(I) -> X3 : flatten then look up
        if "(" in tok or "," in tok:
            flat = self.subst_indices(tok, env or {})
            if flat != tok and flat in self.params:
                return self.params[flat]
        raise KeyError(f"unknown parameter or number: {tok!r}")

    def ival(self, tok, env=None):
        return int(round(self.val(tok, env)))

    def do_param(self, f, env=None):
        """Execute a parameter-definition line (I*/R* tags). f = raw tokens; the
        target name f[1] is kept verbatim, arguments are resolved via env+params."""
        if env is None:
            env = {}
        tag = f[0]
        name = f[1]
        rest = f[2:]

        # 'A' array-parameter cards behave exactly like the corresponding 'R'
        # cards; the difference is that the target and operands are array
        # elements.
        if tag[0] == "A" and len(tag) == 2 and tag[1] in "EIASMD=+-*/(":
            tag = "R" + tag[1]

        # Flatten an indexed / comma-literal target name, e.g. Q(I)->Q3, F1,1->F11,
        # so definitions and later references use the same key.
        if "(" in name or "," in name:
            name = self.subst_indices(name, env)

        v = lambda t: self.val(t, env)          # resolve operand (param/loopvar/literal)
        iv = lambda t: self.ival(t, env)

        # integer parameters
        if tag == "IE":
            self.params[name] = int(round(_num(rest[0])))
        elif tag == "IR":  # int from real (truncate)
            self.params[name] = int(v(rest[0]))
        elif tag == "IA":  # name = src + const
            self.params[name] = iv(rest[0]) + int(round(_num(rest[1])))
        elif tag == "IM":  # name = src * const
            self.params[name] = iv(rest[0]) * int(round(_num(rest[1])))
        elif tag == "IS":  # spec: field4 (numerical) - field3 (param)
            self.params[name] = int(round(_num(rest[1]))) - iv(rest[0])
        elif tag == "ID":  # spec: field4 (numerical) / field3 (param)
            self.params[name] = int(round(_num(rest[1]))) // iv(rest[0])
        elif tag == "I=":
            self.params[name] = iv(rest[0])
        elif tag == "I+":
            self.params[name] = iv(rest[0]) + iv(rest[1])
        elif tag == "I-":
            self.params[name] = iv(rest[0]) - iv(rest[1])
        elif tag == "I*":
            self.params[name] = iv(rest[0]) * iv(rest[1])
        elif tag == "I/":
            self.params[name] = iv(rest[0]) // iv(rest[1])
        # real parameters
        elif tag == "RE":
            self.params[name] = _num(rest[0])
        elif tag == "RI":  # real from integer parameter
            self.params[name] = float(v(rest[0]))
        elif tag == "RA":
            self.params[name] = v(rest[0]) + _num(rest[1])
        elif tag == "RM":
            self.params[name] = v(rest[0]) * _num(rest[1])
        elif tag == "RS":  # spec: field4 (numerical) - field3 (param)
            self.params[name] = _num(rest[1]) - v(rest[0])
        elif tag == "RD":
            self.params[name] = _num(rest[1]) / v(rest[0])
        elif tag == "RF":  # name = FUNC(arg)
            fn = INTRINSIC[rest[0].upper()]
            self.params[name] = fn(v(rest[1]))
        elif tag == "R=":
            self.params[name] = v(rest[0])
        elif tag == "R+":
            self.params[name] = v(rest[0]) + v(rest[1])
        elif tag == "R-":
            self.params[name] = v(rest[0]) - v(rest[1])
        elif tag == "R*":
            self.params[name] = v(rest[0]) * v(rest[1])
        elif tag == "R/":
            self.params[name] = v(rest[0]) / v(rest[1])
        elif tag == "R(":  # name = FUNC(arg)
            fn = INTRINSIC[rest[0].upper()]
            self.params[name] = fn(v(rest[1]))
        else:
            raise ValueError(f"unknown parameter tag {tag}")

    # -- index substitution in names ------------------------------------------

    def subst_indices(self, tok, env):
        """Flatten an indexed name to a unique flat identifier using the loop env.
        Single index:  X(3)   -> X3        (separatorless, matches scalar params
                                             like 'RE X3' and single-index arrays).
        Multi  index:  F(1,11)-> F1_11     (underscore-separated to avoid the
                                             ambiguity F(1,11) vs F(11,1)).
        Comma-literal source names (F1,11) are normalized the same way, so a
        definition 'RE F1,11' and a reference 'F(1,11)' produce the same key."""
        # comma-literal form written without parentheses (e.g. X1,1 or F1,11)
        if "," in tok and "(" not in tok:
            m2 = re.match(r"^([A-Za-z][A-Za-z0-9_]*?)(\d+(?:,\d+)+)$", tok)
            if m2:
                return m2.group(1) + m2.group(2).replace(",", "_")
        m = re.match(r"^([A-Za-z][A-Za-z0-9_]*)\((.*)\)$", tok)
        if not m:
            return tok
        base, args = m.group(1), m.group(2)
        parts = [a.strip() for a in args.split(",")]
        vals = [str(self._eval_index(a, env)) for a in parts]
        sep = "" if len(vals) == 1 else "_"
        return base + sep.join(vals)

    def _eval_index(self, tok, env):
        # A bare integer literal is always itself (must be tried BEFORE name lookup
        # so that a stray parameter cannot shadow a literal like '2').
        try:
            return int(tok)
        except ValueError:
            pass
        if tok in env:
            return env[tok]
        if tok in self.params:
            return int(round(self.params[tok]))
        try:
            return int(round(_num(tok)))
        except ValueError:
            # simple 'a+b'/'a-b' index arithmetic
            for op, fn in (("+", lambda x, y: x + y), ("-", lambda x, y: x - y)):
                if op in tok:
                    a, b = tok.split(op, 1)
                    return fn(self._eval_index(a.strip(), env),
                              self._eval_index(b.strip(), env))
            raise


PARAM_TAGS = {
    "IE", "IR", "IA", "IM", "IS", "ID", "I=", "I+", "I-", "I*", "I/",
    "RE", "RI", "RA", "RM", "RS", "RD", "RF", "R=", "R+", "R-", "R*", "R/", "R(",
    # array real-parameter cards (same arithmetic as R*, indexed target)
    "AE", "AI", "AA", "AM", "AS", "AD", "AF", "A=", "A+", "A-", "A*", "A/", "A(",
}

# data-line tags whose name/coefficient fields need index + parameter substitution
NAME_FIELD_TAGS = None  # substitution is applied structurally below


def expand(path: str) -> list:
    """Read a SIF file and return a list of fully-expanded (flat) lines with all
    parameters/loops resolved and indexed names flattened. The result is valid
    input for sif.parse_sif via parse_string()."""
    with open(path) as fh:
        raw = [ln.rstrip("\n") for ln in fh]

    pp = Preprocessor()
    out = []
    _run_program(raw, pp, out)
    return out


class _Loop:
    """One active DO frame in the loop stack."""
    __slots__ = ("idx", "cur", "end", "step", "body_pc")

    def __init__(self, idx, cur, end, body_pc, step=1):
        self.idx = idx          # loop variable name
        self.cur = cur          # current integer value
        self.end = end          # inclusive final bound
        self.step = step        # increment (may be negative; set by a DI card)
        self.body_pc = body_pc  # program counter of the first body line

    def has_more(self):
        return (self.cur + self.step <= self.end) if self.step > 0 \
            else (self.cur + self.step >= self.end)

    def empty(self):
        return (self.cur > self.end) if self.step > 0 else (self.cur < self.end)


def _run_program(lines, pp: Preprocessor, out):
    """Expand the whole file using a program-counter + loop-stack interpreter.

    This models true SIF loop semantics: `DO` pushes a frame (recording where its
    body starts); an `OD <idx>` or `ND` iterates the innermost frame -- if it has
    remaining values it jumps the PC back to the body start with the next value,
    otherwise it pops the frame. `ND` closes *all* currently open frames, so it is
    handled by repeatedly iterating/popping until the stack returns to the depth
    it had when that `ND`'s outermost matching `DO` was opened.

    Statements may appear at any nesting level between loop headers; each executes
    with the environment given by the current loop stack, so mixed-level bodies
    (as in GAUSSELM) expand correctly.
    """
    stack = []          # list of _Loop
    residual = {}       # last value of each loop var after its loop closed
    pc = 0
    n = len(lines)

    def env():
        # residual first, then active stack (active wins)
        e = dict(residual)
        for fr in stack:
            e[fr.idx] = fr.cur
        return e

    while pc < n:
        line = lines[pc]
        s = line.strip()
        if not s or line.lstrip().startswith("*"):
            if not stack:
                out.append(line)   # keep top-level comments (classification)
            pc += 1
            continue
        f = s.split()
        tag = f[0]

        if tag == "DO":
            idx = f[1]
            e = env()
            start = pp._eval_index(f[2], e)
            end = pp._eval_index(f[3], e)
            step = 1
            body_pc = pc + 1
            # an optional DI card immediately after the DO sets the increment
            nxt = _next_stmt(lines, pc + 1)
            if nxt is not None:
                nf = lines[nxt].split()
                if nf and nf[0] == "DI" and nf[1] == idx:
                    step = pp._eval_index(nf[2], e)
                    body_pc = nxt + 1
            frame = _Loop(idx, start, end, body_pc, step)
            stack.append(frame)
            if frame.empty():
                # loop skipped per spec (start beyond end for the given step)
                pc = _skip_loop_body(lines, pc)
                stack.pop()
                continue
            pc = body_pc
            continue

        if tag == "DI":
            # a stray DI (already consumed by its DO); skip
            pc += 1
            continue

        if tag == "OD":
            # close exactly one (innermost) frame
            pc = _after_or_back(stack, pc, residual)
            continue

        if tag == "ND":
            # close every open frame; iterate innermost repeatedly
            pc = _handle_nd(stack, pc, residual)
            continue

        if tag in PARAM_TAGS:
            pp.do_param(f, env())
            pc += 1
            continue

        out.append(_expand_data_line(line, f, pp, env()))
        pc += 1


def _next_stmt(lines, i):
    """Index of the next non-blank, non-comment line at or after i, or None."""
    while i < len(lines):
        s = lines[i].strip()
        if s and not lines[i].lstrip().startswith("*"):
            return i
        i += 1
    return None


def _after_or_back(stack, pc, residual):
    """Handle an OD: advance the innermost frame by its step; if more iterations
    remain jump back to its body, else record residual, pop, and continue."""
    frame = stack[-1]
    if frame.has_more():
        frame.cur += frame.step
        return frame.body_pc
    residual[frame.idx] = frame.cur
    stack.pop()
    return pc + 1


def _handle_nd(stack, pc, residual):
    """Handle an ND terminator, which closes ALL currently-open loops (matching
    SIFDecode: ND cascades level 3->2->1->0). We iterate the innermost frame; if
    it still has values, jump to its body. Otherwise record its residual value,
    pop it, and continue closing the next frame, until all are exhausted."""
    while stack:
        frame = stack[-1]
        if frame.has_more():
            frame.cur += frame.step
            return frame.body_pc
        residual[frame.idx] = frame.cur
        stack.pop()
    return pc + 1


def _skip_loop_body(lines, do_pc):
    """Return the pc just past the terminator that closes the DO at do_pc, used to
    skip empty loops (start>end). Depth-tracks DO/OD/ND, where ND closes to 0."""
    depth = 0
    i = do_pc
    n = len(lines)
    while i < n:
        t = lines[i].split()
        if t:
            if t[0] == "DO":
                depth += 1
            elif t[0] == "OD":
                depth -= 1
                if depth == 0:
                    return i + 1
            elif t[0] == "ND":
                return i + 1
        i += 1
    return n


def _is_int(t):
    try:
        int(t)
        return True
    except ValueError:
        return False


def _sub_token(tok, pp, env):
    """Resolve a token used as a parameter argument to a literal string."""
    # keep intrinsic names (for RF/R() ) as-is
    if tok.upper() in INTRINSIC:
        return tok
    if tok in env:
        return str(env[tok])
    if tok in pp.params:
        v = pp.params[tok]
        return str(v)
    return tok


def _expand_data_line(line, f, pp, env):
    """Flatten indexed names and resolve 'Z'-line parameter coefficients.

    The leading indicator (col 2-3) plus fields are whitespace-tokenized here.
    A 'Z' prefix on a data tag means the final field is a PARAMETER name giving
    the numeric coefficient; we replace it with its value and drop the 'Z'."""
    tag = f[0]
    toks = f[:]

    z_line = tag.startswith("Z") and tag not in ("Z=",)
    # 'Z' alone is a distinct tag used in CONSTANTS/START ('Z prob name param')
    if tag == "Z":
        # forms: Z <prob> <name> <param>   (value from parameter)
        prob = toks[1]
        name = pp.subst_indices(toks[2], env)
        # the value field is a parameter, possibly an indexed array element Y(I)
        pval = pp.val(pp.subst_indices(_resolve(toks[3], pp, env), env))
        return f"    {prob} {name} {_fmt(pval)}"

    # generic: substitute indices in every token; for tags beginning with Z where
    # the last token is a parameter, resolve it.
    new = [toks[0]]
    for t in toks[1:]:
        new.append(pp.subst_indices(t, env))

    if z_line:
        # the last field is a parameter name -> value; strip the leading Z from tag
        base_tag = toks[0][1:]
        last = new[-1]
        try:
            val = pp.val(_resolve(last, pp, env))
            new[-1] = _fmt(val)
        except KeyError:
            pass
        new[0] = base_tag
    return "    " + " ".join(new)


def _resolve(tok, pp, env):
    if tok in env:
        return str(env[tok])
    return tok


def _fmt(v):
    if v == int(v) and abs(v) < 1e15:
        return f"{int(v)}.0"
    return repr(v)
