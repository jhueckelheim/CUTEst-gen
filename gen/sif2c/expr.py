"""Arithmetic expression AST for SIF element/group formulas.

Supports the operators and intrinsics that appear in SIF F/G/H and temporary
definitions, with symbolic differentiation and a C emitter.

Grammar (informal):
    expr   := term (('+'|'-') term)*
    term   := power (('*'|'/') power)*
    power  := unary ('**' power)?          # right-assoc
    unary  := ('-'|'+') unary | atom
    atom   := number | name | name '(' expr ')' | '(' expr ')'

Numbers may use Fortran 'D' exponent (1.0D0) or 'E'.  Names are parameters,
temporaries, or variables; intrinsics are recognized when followed by '('.
"""

from __future__ import annotations
import re

# name -> (C function, d/dx builder).  SIF names (HYPSIN, ARCSIN, ...) and the
# common aliases (SINH, ASIN, ...) both map here.
INTRINSICS = {
    "SIN": ("sin", lambda a: Call("COS", a)),
    "COS": ("cos", lambda a: Neg(Call("SIN", a))),
    "EXP": ("exp", lambda a: Call("EXP", a)),
    "LOG": ("log", lambda a: Div(Num(1.0), a)),
    "LOG10": ("log10", lambda a: Div(Num(0.4342944819032518), a)),  # 1/ln(10) / a
    "SQRT": ("sqrt", lambda a: Div(Num(0.5), Call("SQRT", a))),
    "TAN": ("tan", lambda a: Div(Num(1.0), Mul(Call("COS", a), Call("COS", a)))),
    "ATAN": ("atan", lambda a: Div(Num(1.0), Add(Num(1.0), Mul(a, a)))),
    "ARCTAN": ("atan", lambda a: Div(Num(1.0), Add(Num(1.0), Mul(a, a)))),
    "ASIN": ("asin", lambda a: Div(Num(1.0), Call("SQRT", Sub(Num(1.0), Mul(a, a))))),
    "ARCSIN": ("asin", lambda a: Div(Num(1.0), Call("SQRT", Sub(Num(1.0), Mul(a, a))))),
    "ACOS": ("acos", lambda a: Neg(Div(Num(1.0), Call("SQRT", Sub(Num(1.0), Mul(a, a)))))),
    "ARCCOS": ("acos", lambda a: Neg(Div(Num(1.0), Call("SQRT", Sub(Num(1.0), Mul(a, a)))))),
    "SINH": ("sinh", lambda a: Call("COSH", a)),
    "HYPSIN": ("sinh", lambda a: Call("COSH", a)),
    "COSH": ("cosh", lambda a: Call("SINH", a)),
    "HYPCOS": ("cosh", lambda a: Call("SINH", a)),
    "TANH": ("tanh", lambda a: Sub(Num(1.0), Mul(Call("TANH", a), Call("TANH", a)))),
    "HYPTAN": ("tanh", lambda a: Sub(Num(1.0), Mul(Call("TANH", a), Call("TANH", a)))),
    "ABS": ("fabs", None),  # non-differentiable; handled if it ever appears
}


class Node:
    def diff(self, var: str) -> "Node":
        raise NotImplementedError

    def to_c(self) -> str:
        raise NotImplementedError

    def simplify(self) -> "Node":
        return self


def _is_num(n, v=None):
    return isinstance(n, Num) and (v is None or n.v == v)


def _simp(n: "Node") -> "Node":
    """Recursively fold constants and drop identity operations."""
    if isinstance(n, (Num, Var)):
        return n
    if isinstance(n, Neg):
        a = _simp(n.a)
        if _is_num(a):
            return Num(-a.v)
        return Neg(a)
    if isinstance(n, Call):
        return Call(n.fname, _simp(n.arg))
    if isinstance(n, Add):
        a, b = _simp(n.a), _simp(n.b)
        if _is_num(a) and _is_num(b):
            return Num(a.v + b.v)
        if _is_num(a, 0.0):
            return b
        if _is_num(b, 0.0):
            return a
        return Add(a, b)
    if isinstance(n, Sub):
        a, b = _simp(n.a), _simp(n.b)
        if _is_num(a) and _is_num(b):
            return Num(a.v - b.v)
        if _is_num(b, 0.0):
            return a
        if _is_num(a, 0.0):
            return _simp(Neg(b))
        return Sub(a, b)
    if isinstance(n, Mul):
        a, b = _simp(n.a), _simp(n.b)
        if _is_num(a) and _is_num(b):
            return Num(a.v * b.v)
        if _is_num(a, 0.0) or _is_num(b, 0.0):
            return Num(0.0)
        if _is_num(a, 1.0):
            return b
        if _is_num(b, 1.0):
            return a
        return Mul(a, b)
    if isinstance(n, Div):
        a, b = _simp(n.a), _simp(n.b)
        if _is_num(a, 0.0):
            return Num(0.0)
        if _is_num(b, 1.0):
            return a
        if _is_num(a) and _is_num(b) and b.v != 0.0:
            return Num(a.v / b.v)
        return Div(a, b)
    if isinstance(n, Pow):
        a, b = _simp(n.a), _simp(n.b)
        if _is_num(b, 1.0):
            return a
        if _is_num(b, 0.0):
            return Num(1.0)
        return Pow(a, b)
    return n


class Num(Node):
    def __init__(self, v: float):
        self.v = float(v)

    def diff(self, var):
        return Num(0.0)

    def to_c(self):
        # emit with enough precision for round-trip
        return repr(self.v)

    def __repr__(self):
        return f"Num({self.v})"


class Var(Node):
    """A named symbol: parameter, temporary, or (internal/elemental) variable."""

    def __init__(self, name: str):
        self.name = name

    def diff(self, var):
        return Num(1.0) if self.name == var else Num(0.0)

    def to_c(self):
        return self.name

    def __repr__(self):
        return f"Var({self.name})"


class Add(Node):
    def __init__(self, a, b):
        self.a, self.b = a, b

    def diff(self, v):
        return Add(self.a.diff(v), self.b.diff(v))

    def to_c(self):
        return f"({self.a.to_c()} + {self.b.to_c()})"


class Sub(Node):
    def __init__(self, a, b):
        self.a, self.b = a, b

    def diff(self, v):
        return Sub(self.a.diff(v), self.b.diff(v))

    def to_c(self):
        return f"({self.a.to_c()} - {self.b.to_c()})"


class Mul(Node):
    def __init__(self, a, b):
        self.a, self.b = a, b

    def diff(self, v):
        return Add(Mul(self.a.diff(v), self.b), Mul(self.a, self.b.diff(v)))

    def to_c(self):
        return f"({self.a.to_c()} * {self.b.to_c()})"


class Div(Node):
    def __init__(self, a, b):
        self.a, self.b = a, b

    def diff(self, v):
        # (a'b - a b') / b^2
        num = Sub(Mul(self.a.diff(v), self.b), Mul(self.a, self.b.diff(v)))
        return Div(num, Mul(self.b, self.b))

    def to_c(self):
        return f"({self.a.to_c()} / {self.b.to_c()})"


class Neg(Node):
    def __init__(self, a):
        self.a = a

    def diff(self, v):
        return Neg(self.a.diff(v))

    def to_c(self):
        return f"(-{self.a.to_c()})"


class Pow(Node):
    """a ** b.  In SIF the exponent is (nearly) always a constant integer/real."""

    def __init__(self, a, b):
        self.a, self.b = a, b

    def diff(self, v):
        if isinstance(self.b, Num):
            n = self.b.v
            # d/dv a^n = n a^(n-1) a'
            return Mul(Mul(Num(n), Pow(self.a, Num(n - 1.0))), self.a.diff(v))
        # general a^b: a^b (b' ln a + b a'/a)
        term = Add(Mul(self.b.diff(v), Call("LOG", self.a)),
                   Mul(self.b, Div(self.a.diff(v), self.a)))
        return Mul(Pow(self.a, self.b), term)

    def to_c(self):
        if isinstance(self.b, Num) and self.b.v == float(int(self.b.v)) and abs(self.b.v) <= 4:
            n = int(self.b.v)
            if n == 0:
                return "1.0"
            base = self.a.to_c()
            if n > 0:
                return "(" + " * ".join([base] * n) + ")"
            return "(1.0 / (" + " * ".join([base] * (-n)) + "))"
        return f"pow({self.a.to_c()}, {self.b.to_c()})"


class Call(Node):
    def __init__(self, fname: str, arg: Node):
        self.fname = fname.upper()
        self.arg = arg

    def diff(self, v):
        cname, dfn = INTRINSICS[self.fname]
        if dfn is None:
            raise ValueError(f"cannot differentiate intrinsic {self.fname}")
        return Mul(dfn(self.arg), self.arg.diff(v))

    def to_c(self):
        cname, _ = INTRINSICS[self.fname]
        return f"{cname}({self.arg.to_c()})"


# --------------------------------------------------------------------------
# Parser
# --------------------------------------------------------------------------

_TOKEN = re.compile(r"""
      (?P<num>\d+\.?\d*(?:[dDeE][+-]?\d+)?|\.\d+(?:[dDeE][+-]?\d+)?)
    | (?P<name>[A-Za-z][A-Za-z0-9_]*)
    | (?P<op>\*\*|[-+*/()])
    | (?P<ws>\s+)
""", re.VERBOSE)


def _tokenize(s: str):
    toks = []
    i = 0
    while i < len(s):
        m = _TOKEN.match(s, i)
        if not m:
            raise ValueError(f"bad char in expression {s!r} at {i}: {s[i:i+10]!r}")
        i = m.end()
        if m.lastgroup == "ws":
            continue
        if m.lastgroup == "num":
            txt = m.group().replace("D", "E").replace("d", "E")
            toks.append(("num", float(txt)))
        elif m.lastgroup == "name":
            toks.append(("name", m.group()))
        else:
            toks.append(("op", m.group()))
    return toks


class _P:
    def __init__(self, toks):
        self.t = toks
        self.i = 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else (None, None)

    def next(self):
        tok = self.t[self.i]
        self.i += 1
        return tok

    def expr(self):
        node = self.term()
        while self.peek() == ("op", "+") or self.peek() == ("op", "-"):
            op = self.next()[1]
            rhs = self.term()
            node = Add(node, rhs) if op == "+" else Sub(node, rhs)
        return node

    def term(self):
        node = self.unary()
        while self.peek() == ("op", "*") or self.peek() == ("op", "/"):
            op = self.next()[1]
            rhs = self.unary()
            node = Mul(node, rhs) if op == "*" else Div(node, rhs)
        return node

    def unary(self):
        # In Fortran, '**' binds tighter than unary minus: -a**b == -(a**b).
        if self.peek() == ("op", "-"):
            self.next()
            return Neg(self.unary())
        if self.peek() == ("op", "+"):
            self.next()
            return self.unary()
        return self.power()

    def power(self):
        node = self.atom()
        if self.peek() == ("op", "**"):
            self.next()
            rhs = self.unary()  # right-assoc; exponent may be signed
            node = Pow(node, rhs)
        return node

    def atom(self):
        kind, val = self.peek()
        if kind == "num":
            self.next()
            return Num(val)
        if kind == "op" and val == "(":
            self.next()
            node = self.expr()
            assert self.next() == ("op", ")"), "expected )"
            return node
        if kind == "name":
            self.next()
            if self.peek() == ("op", "("):
                self.next()
                arg = self.expr()
                assert self.next() == ("op", ")"), "expected ) after call"
                return Call(val, arg)
            return Var(val)
        raise ValueError(f"unexpected token {kind} {val}")


def parse(s: str) -> Node:
    """Parse a SIF arithmetic expression string into an AST."""
    return _P(_tokenize(s)).expr()
