"""Safe expression language for alpha factors.

One tiny language, three front-ends: humans write factor strings, the GP
miner grows trees, the LLM proposes expressions -- all compile to the same
AST and are evaluated the same way, with no ``eval()`` anywhere.

Grammar::

    expr   := term (('+'|'-') term)*
    term   := unary (('*'|'/') unary)*
    unary  := ('-'|'+') unary | power
    power  := atom ('**' unary)?          # right associative
    atom   := NUMBER | IDENT | IDENT '(' args ')' | '(' expr ')'

Window arguments of ``ts_*`` operators must be integer literals in
``[MIN_WINDOW, MAX_WINDOW]``.  Function names are validated against
``operators.REGISTRY`` at parse time.
"""
from __future__ import annotations

import re
from typing import List, Optional

import pandas as pd

from .operators import MAX_WINDOW, MIN_WINDOW, REGISTRY


class ExpressionError(ValueError):
    """Raised for any malformed or invalid factor expression."""


# ---------------------------------------------------------------- AST
class Node:
    __slots__ = ()
    arity: int = 0

    def eval(self, panel) -> pd.DataFrame:  # pragma: no cover - interface
        raise NotImplementedError

    def to_string(self) -> str:  # pragma: no cover - interface
        raise NotImplementedError

    def __eq__(self, other):
        return isinstance(other, Node) and self.to_string() == other.to_string()

    def __hash__(self):
        return hash(self.to_string())


class Num(Node):
    __slots__ = ("value",)
    arity = 0

    def __init__(self, value):
        self.value = value

    def eval(self, panel):
        return self.value

    def to_string(self):
        return repr(self.value)


class Field(Node):
    __slots__ = ("name",)
    arity = 0

    def __init__(self, name):
        self.name = name

    def eval(self, panel):
        if self.name not in panel:
            raise KeyError(f"unknown field {self.name!r}; available: {sorted(panel)}")
        return panel[self.name]

    def to_string(self):
        return self.name


class Call(Node):
    __slots__ = ("name", "args")
    arity = -1

    def __init__(self, name, args: List[Node]):
        self.name = name
        self.args = args

    def eval(self, panel):
        fn = REGISTRY[self.name]["fn"]
        return fn(panel, *[a.eval(panel) for a in self.args])

    def to_string(self):
        return f"{self.name}({', '.join(a.to_string() for a in self.args)})"


class Bin(Node):
    __slots__ = ("op", "left", "right")
    arity = 2

    def __init__(self, op, left, right):
        self.op = op
        self.left = left
        self.right = right

    def eval(self, panel):
        l = self.left.eval(panel)
        r = self.right.eval(panel)
        if self.op == "+":
            res = l + r
        elif self.op == "-":
            res = l - r
        elif self.op == "*":
            res = l * r
        elif self.op == "/":
            res = l / r
        elif self.op == "**":
            res = l ** r
        else:  # pragma: no cover
            raise ExpressionError(f"bad operator {self.op}")
        if isinstance(res, pd.DataFrame):
            res = res.replace([float("inf"), float("-inf")], float("nan"))
        return res

    def to_string(self):
        return f"({self.left.to_string()} {self.op} {self.right.to_string()})"


class Un(Node):
    __slots__ = ("op", "operand")
    arity = 1

    def __init__(self, op, operand):
        self.op = op
        self.operand = operand

    def eval(self, panel):
        v = self.operand.eval(panel)
        return -v if self.op == "-" else v

    def to_string(self):
        return f"({self.op}{self.operand.to_string()})"


# ---------------------------------------------------------------- tokenizer
_TOKEN_RE = re.compile(
    r"""\s*(?:
        (?P<num>\d+\.\d*|\.\d+|\d+)
      | (?P<ident>[A-Za-z_][A-Za-z0-9_]*)
      | (?P<op>\*\*|[+\-*/(),])
    )""",
    re.VERBOSE,
)


def _tokenize(src: str) -> List[tuple]:
    tokens, pos = [], 0
    while pos < len(src):
        m = _TOKEN_RE.match(src, pos)
        if not m or m.end() == pos:
            if src[pos:].strip() == "":
                break
            raise ExpressionError(f"unexpected character {src[pos:].lstrip()[0]!r} at position {pos}")
        pos = m.end()
        kind = m.lastgroup
        text = m.group(kind)
        tokens.append((kind, text, m.start(kind)))
    tokens.append(("eof", "", len(src)))
    return tokens


# ---------------------------------------------------------------- parser
class _Parser:
    def __init__(self, src: str):
        self.tokens = _tokenize(src)
        self.pos = 0

    def peek(self):
        return self.tokens[self.pos]

    def next(self):
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def expect(self, text):
        kind, val, at = self.next()
        if val != text:
            raise ExpressionError(f"expected {text!r} but got {val or 'end of input'!r} at position {at}")
        return (kind, val, at)

    # expr := term (('+'|'-') term)*
    def parse_expr(self) -> Node:
        node = self.parse_term()
        while self.peek()[1] in ("+", "-"):
            op = self.next()[1]
            node = Bin(op, node, self.parse_term())
        return node

    # term := unary (('*'|'/') unary)*
    def parse_term(self) -> Node:
        node = self.parse_unary()
        while self.peek()[1] in ("*", "/"):
            op = self.next()[1]
            node = Bin(op, node, self.parse_unary())
        return node

    # unary := ('-'|'+') unary | power
    def parse_unary(self) -> Node:
        if self.peek()[1] in ("-", "+"):
            op = self.next()[1]
            return Un(op, self.parse_unary())
        return self.parse_power()

    # power := atom ('**' unary)?
    def parse_power(self) -> Node:
        base = self.parse_atom()
        if self.peek()[1] == "**":
            self.next()
            return Bin("**", base, self.parse_unary())
        return base

    def parse_atom(self) -> Node:
        kind, val, at = self.next()
        if kind == "num":
            return Num(float(val) if "." in val else int(val))
        if val == "(":
            node = self.parse_expr()
            self.expect(")")
            return node
        if kind == "ident":
            if self.peek()[1] == "(":
                return self.parse_call(val, at)
            # bare identifier: a field reference, validated at eval time
            return Field(val)
        raise ExpressionError(f"unexpected token {val or 'end of input'!r} at position {at}")

    def parse_call(self, name: str, at: int) -> Node:
        _check_name(name, at)
        self.expect("(")
        args: List[Node] = []
        if self.peek()[1] != ")":
            args.append(self.parse_expr())
            while self.peek()[1] == ",":
                self.next()
                args.append(self.parse_expr())
        self.expect(")")
        info = REGISTRY[name]
        if len(args) != info["arity"]:
            raise ExpressionError(
                f"{name} expects {info['arity']} argument(s), got {len(args)}"
            )
        # window arguments (roll1/roll2) must be integer literals
        if info["kind"] in ("roll1", "roll2"):
            widx = 1 if info["kind"] == "roll1" else 2
            wnode = args[widx]
            if not isinstance(wnode, Num) or not isinstance(wnode.value, int):
                raise ExpressionError(f"{name}: window must be an integer literal")
            if not (MIN_WINDOW <= wnode.value <= MAX_WINDOW):
                raise ExpressionError(
                    f"{name}: window must be in [{MIN_WINDOW}, {MAX_WINDOW}], got {wnode.value}"
                )
        return Call(name, args)


def _check_name(name: str, at: int):
    if name not in REGISTRY:
        raise ExpressionError(
            f"unknown function/field {name!r} at position {at}; "
            f"known functions: {', '.join(sorted(REGISTRY))}"
        )


def parse(src: str) -> Node:
    """Parse a factor expression string into an AST."""
    if not isinstance(src, str) or not src.strip():
        raise ExpressionError("empty expression")
    parser = _Parser(src)
    node = parser.parse_expr()
    if parser.peek()[0] != "eof":
        raise ExpressionError(
            f"trailing input starting at {parser.peek()[2]!r}: {parser.peek()[1]!r}"
        )
    return node


def evaluate(src: str, panel) -> pd.DataFrame:
    """Parse + evaluate in one call."""
    return parse(src).eval(panel)
