# free signals: https://194-242-56-10.sslip.io/m/gh
"""Genetic programming factor miner, from scratch.

Typed expression trees over the operator registry:

* ``cont``    nodes produce a continuous panel (fields, functions, arithmetic)
* ``window``  leaves are integer lookback parameters

The AST is shared with the expression parser: trees are serialized to
expression strings and evaluated by the exact same code path a human- or
LLM-written factor would take.

Selection pressure uses **train-slice only** statistics (|ICIR| with
coverage and complexity penalties); holdout data is never shown to the
miner.  The GP is deliberately simple: ramped half-and-half init,
tournament selection, subtree crossover, subtree/point mutation,
elitism, and an eval cache keyed by canonical expression string.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..core.expression import evaluate
from ..core.metrics import daily_ic, forward_returns

CONT = "cont"
WIN = "window"


class Node:
    __slots__ = ("kind", "name", "children", "value")

    def __init__(self, kind, name=None, children=None, value=None):
        self.kind = kind
        self.name = name
        self.children = children or []
        self.value = value

    # ---- serialization
    def to_expr(self) -> str:
        if self.kind == "field":
            return self.name
        if self.kind == "const":
            return repr(self.value)
        if self.kind == "window":
            return str(self.value)
        return f"{self.name}({', '.join(c.to_expr() for c in self.children)})"

    def n_nodes(self) -> int:
        return 1 + sum(c.n_nodes() for c in self.children)

    def depth(self) -> int:
        return 1 if not self.children else 1 + max(c.depth() for c in self.children)

    def copy(self) -> "Node":
        return Node(self.kind, self.name, [c.copy() for c in self.children], self.value)

    # ---- structural helpers
    def paths(self, want_type: Optional[str] = None) -> List[tuple]:
        out = []

        def walk(node, path):
            t = WIN if node.kind == "window" else CONT
            if want_type is None or t == want_type:
                out.append(tuple(path))
            for i, c in enumerate(node.children):
                walk(c, path + [i])

        walk(self, [])
        return out


def get_at(root: Node, path: tuple) -> Node:
    node = root
    for i in path:
        node = node.children[i]
    return node


def replace_at(root: Node, path: tuple, new: Node) -> Node:
    if not path:
        return new
    root = root.copy()
    node = root
    for i in path[:-1]:
        node = node.children[i]
    node.children[path[-1]] = new
    return root


@dataclass
class GPConfig:
    population: int = 60
    generations: int = 25
    tournament_k: int = 4
    elite: int = 3
    p_crossover: float = 0.8
    p_mutation: float = 0.2
    max_depth: int = 6
    init_depth: (int, int) = (2, 4)
    max_window: int = 250
    windows: tuple = (3, 5, 10, 20, 40, 60, 120, 250)
    min_coverage: float = 0.5
    complexity_penalty: float = 0.004
    seed: int = 7
    # operators offered to evolution (subset of REGISTRY keyed by kind)
    functions: tuple = ("add", "sub", "mul", "div", "neg", "abs", "sign",
                        "ts_mean", "ts_delta", "ts_return", "ts_std",
                        "ts_max", "ts_min", "ts_rank", "ts_zscore", "ts_corr",
                        "rank", "zscore")
    function_weights: Optional[dict] = field(default=None)
    field_weights: Optional[dict] = field(default=None)


DEFAULT_FIELD_WEIGHTS = {
    "close": 0.22, "ret": 0.18, "volume": 0.14, "amount": 0.10,
    "turnover": 0.10, "vwap": 0.10, "high": 0.06, "low": 0.06, "open": 0.04,
}

# arities/arg structure per function kind, mirroring operators.REGISTRY
def _func_meta(name: str):
    from ..core.operators import REGISTRY
    info = REGISTRY[name]
    kind = info["kind"]
    if kind in ("cs", "unary"):
        return (1, [CONT])
    if kind == "bin":
        return (2, [CONT, CONT])
    if kind == "roll1":
        return (2, [CONT, WIN])
    return (3, [CONT, CONT, WIN])  # roll2


class GPMiner:
    def __init__(self, panel, open_, close, cfg: Optional[GPConfig] = None,
                 train_end=None):
        """``panel``: field -> DataFrame; mining happens on dates <= train_end."""
        self.panel = panel
        self.open_ = open_
        self.close = close
        self.cfg = cfg or GPConfig()
        self.rng = random.Random(self.cfg.seed)
        self.cache: Dict[str, float] = {}

        dates = close.index
        if train_end is None:
            train_end = dates[int(len(dates) * 0.7)]
        self.train_end = train_end
        self.train_panel = {k: v.loc[:self.train_end] for k, v in panel.items()}
        self.train_close = close.loc[:self.train_end]
        self.fwd_train = forward_returns(self.train_close, 1)

        fw = self.cfg.field_weights or DEFAULT_FIELD_WEIGHTS
        self.fields = list(fw.keys())
        self.field_cum = np.cumsum(list(fw.values()))
        funcs = {}
        for f in self.cfg.functions:
            arity, argtypes = _func_meta(f)
            funcs[f] = (arity, argtypes)
        # drop roll2 if ts_corr is too costly? keep all; weights favour cheap ops
        self.funcs = funcs
        self.func_weights = self.cfg.function_weights or {f: 1.0 for f in funcs}
        # cheap temporal ops get more mass
        for f, w in {"ts_mean": 2.0, "ts_delta": 2.0, "ts_return": 2.0,
                     "ts_std": 1.5, "rank": 1.5, "zscore": 1.0,
                     "ts_corr": 0.6, "ts_rank": 1.0, "ts_zscore": 1.2}.items():
            if f in self.func_weights:
                self.func_weights[f] *= w

    # ---------------------------------------------------------- random trees
    def _rand_field(self) -> Node:
        x = self.rng.random() * self.field_cum[-1]
        i = int(np.searchsorted(self.field_cum, x))
        return Node("field", name=self.fields[min(i, len(self.fields) - 1)])

    def _rand_terminal(self) -> Node:
        if self.rng.random() < 0.12:
            return Node("const", value=self.rng.choice([-1.0, 0.5, 1.0, 2.0]))
        return self._rand_field()

    def _rand_window(self) -> Node:
        ws = [w for w in self.cfg.windows if 2 <= w <= self.cfg.max_window]
        return Node("window", value=self.rng.choice(ws))

    def _grow(self, depth: int, max_depth: int) -> Node:
        if depth >= max_depth or (depth >= 1 and self.rng.random() < 0.25):
            return self._rand_terminal()
        name = self.rng.choices(list(self.funcs.keys()),
                                weights=list(self.func_weights.values()))[0]
        arity, argtypes = self.funcs[name]
        children = [self._grow_cont(depth + 1, max_depth) if t == CONT
                    else self._rand_window() for t in argtypes]
        return Node("func", name=name, children=children)

    def _grow_cont(self, depth, max_depth):
        node = self._grow(depth, max_depth)
        if node.kind == "window":  # should not happen
            node = self._rand_field()
        return node

    def _ramped_individual(self) -> Node:
        lo, hi = self.cfg.init_depth
        d = self.rng.randint(lo, hi)
        method = self.rng.random()
        # full-ish: force depth via grow with terminal prob 0 until near depth
        if method < 0.5:
            return self._grow(0, d)
        return self._grow_full(0, d)

    def _grow_full(self, depth, max_depth):
        if depth >= max_depth:
            return self._rand_terminal()
        name = self.rng.choices(list(self.funcs.keys()),
                                weights=list(self.func_weights.values()))[0]
        arity, argtypes = self.funcs[name]
        children = [self._grow_full(depth + 1, max_depth) if t == CONT
                    else self._rand_window() for t in argtypes]
        return Node("func", name=name, children=children)

    # ---------------------------------------------------------- genetic ops
    def _crossover(self, a: Node, b: Node) -> Node:
        for _ in range(5):
            pa = self.rng.choice(a.paths(CONT))
            pb = self.rng.choice(b.paths(CONT))
            sub = get_at(b, pb).copy()
            child = replace_at(a, pa, sub)
            if child.depth() <= self.cfg.max_depth:
                return child
        return a.copy()

    def _mutate(self, a: Node) -> Node:
        child = a.copy()
        if self.rng.random() < 0.3 and child.paths(WIN):
            path = self.rng.choice(child.paths(WIN))
            child = replace_at(child, path, self._rand_window())
            return child
        for _ in range(5):
            path = self.rng.choice(child.paths(CONT))
            new_sub = self._grow(0, 2)
            cand = replace_at(child, path, new_sub)
            if cand.depth() <= self.cfg.max_depth:
                return cand
        return child

    def _tournament(self, pop, fits, k):
        idx = self.rng.sample(range(len(pop)), min(k, len(pop)))
        return pop[max(idx, key=lambda i: fits[i])]

    # ---------------------------------------------------------- fitness
    def fitness(self, tree: Node) -> float:
        expr = tree.to_expr()
        if expr in self.cache:
            return self.cache[expr]
        fit = -1.0
        try:
            f = evaluate(expr, self.train_panel)
            coverage = f.notna().sum(axis=1).gt(0).mean()
            if coverage >= self.cfg.min_coverage:
                ic = daily_ic(f, self.fwd_train)
                s = ic.dropna()
                if len(s) > 30 and s.std() > 0:
                    icir = abs(s.mean() / s.std())
                    fit = icir - self.cfg.complexity_penalty * tree.n_nodes()
        except Exception:
            fit = -1.0
        self.cache[expr] = fit
        return fit

    # ---------------------------------------------------------- main loop
    def run(self, verbose: bool = True) -> List[dict]:
        cfg = self.cfg
        pop = [self._ramped_individual() for _ in range(cfg.population)]
        fits = [self.fitness(t) for t in pop]
        history = []
        for gen in range(cfg.generations):
            order = sorted(range(len(pop)), key=lambda i: fits[i], reverse=True)
            elite = [pop[i].copy() for i in order[:cfg.elite]]
            elite_fits = [fits[i] for i in order[:cfg.elite]]
            nxt, nf = elite, elite_fits
            while len(nxt) < cfg.population:
                r = self.rng.random()
                p1 = self._tournament(pop, fits, cfg.tournament_k)
                if r < cfg.p_crossover:
                    p2 = self._tournament(pop, fits, cfg.tournament_k)
                    child = self._crossover(p1, p2)
                elif r < cfg.p_crossover + cfg.p_mutation:
                    child = self._mutate(p1)
                else:
                    child = p1.copy()
                nxt.append(child)
                nf.append(self.fitness(child))
            pop, fits = nxt, nf
            best_i = max(range(len(pop)), key=lambda i: fits[i])
            history.append({"gen": gen, "best_fitness": fits[best_i],
                            "best_expr": pop[best_i].to_expr(),
                            "mean_fitness": float(np.mean(fits))})
            if verbose and (gen % 5 == 0 or gen == cfg.generations - 1):
                print(f"  [gp] gen {gen:3d}  best={fits[best_i]:.4f}  "
                      f"mean={np.mean(fits):.4f}  expr={pop[best_i].to_expr()[:80]}")

        # unique top-K by expression string
        seen, out = set(), []
        for i in sorted(range(len(pop)), key=lambda i: fits[i], reverse=True):
            e = pop[i].to_expr()
            if e in seen:
                continue
            seen.add(e)
            out.append({"expression": e, "fitness": fits[i], "n_nodes": pop[i].n_nodes()})
            if len(out) >= 10:
                break
        self.history = history
        return out
