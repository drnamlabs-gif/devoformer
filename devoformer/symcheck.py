# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Symbolic-solution check (SRBench style), sympy only.

A model m solves target f when, after simplification, f - m or f / m is a
constant, or df/dv / dm/dv is the same constant for every variable v (this
allows the affine map of linear scaling). Fitted float constants are first
turned into simple rationals / multiples of pi (nsimplify, tolerance 1e-5).

check_many runs every check in its own process and kills it at the time limit
(sympy can hang on long expressions; a pool timeout would only stop waiting).
Pairs whose numeric test error is already large are skipped as 'no': a
symbolic solution on noiseless data has a numeric error at round-off level.
"""
import multiprocessing as mp
import time

import numpy as np
import sympy as sp

X = sp.symbols(" ".join("x%d" % (i + 1) for i in range(9)), positive=True)
LOC = {**{"x%d" % (i + 1): X[i] for i in range(9)}, "pi": sp.pi, "log": sp.log, "ln": sp.log,
       "tanh": sp.tanh, "sq": lambda a: a**2, "asin": sp.asin, "acos": sp.acos, "arcsin": sp.asin,
       "arccos": sp.acos, "sqrt": sp.sqrt, "exp": sp.exp, "sin": sp.sin, "cos": sp.cos, "cot": sp.cot}
NUMERIC_GATE = 1e-4


def is_const(e):
    return e.is_number or not (e.free_symbols & set(X))


def simple_number(v, max_den=100, rel=1e-6):
    """v -> 0 if |v| < 1e-5; p/q, (p/q)*pi or (p/q)/pi with q <= max_den when within rel; else v."""
    from fractions import Fraction
    v = float(v)
    if abs(v) < 1e-5:  # fitted residue of a constant that should vanish
        return sp.Integer(0)
    for scale, sym in ((1.0, sp.Integer(1)), (np.pi, sp.pi), (1 / np.pi, 1 / sp.pi)):
        fr = Fraction(v / scale).limit_denominator(max_den)
        if abs(float(fr) * scale - v) <= rel * max(1.0, abs(v)):
            return sp.Rational(fr.numerator, fr.denominator) * sym
    return sp.Float(v)


def rationalise(e):
    """Float constants -> simple rationals / multiples of pi. Expanding first merges
    products of fitted constants (e.g. 84.23 * -0.009325 / pi -> -1/4) before rounding.
    Constants with no simple form stay floats (an affine offset may be any number)."""
    if not e.atoms(sp.Float):
        return [e]
    out = []
    for g in (e, sp.expand(e)):
        try:
            g = g.xreplace({c: simple_number(c) for c in g.atoms(sp.Float)})
            out.append(g)
        except Exception:
            pass
    return out or [e]


def symbolic_check(args):
    f_s, m_s, nv = args
    f, m0 = sp.sympify(f_s, locals=LOC), sp.sympify(m_s, locals=LOC)
    f = rationalise(f)[0]
    return any(_check(f, m, nv) for m in rationalise(m0))


def _check(f, m, nv):
    if not (m.free_symbols & set(X)):
        return False
    for e in (f - m, f / m):
        try:
            if is_const(sp.simplify(e)):
                return True
        except Exception:
            pass
    ratios = []
    for v in X[:nv]:
        dm, df = sp.diff(m, v), sp.diff(f, v)
        if dm == 0:
            if sp.simplify(df) != 0:
                return False
            continue
        r = sp.simplify(df / dm)
        if not is_const(r):
            return False
        ratios.append(r)
    return bool(ratios) and all(sp.simplify(r - ratios[0]) == 0 for r in ratios[1:])


def _run(args, q):
    try:
        q.put(bool(symbolic_check(args)))
    except Exception:
        q.put(False)


def check_many(pairs, timeout=60, gate=None, workers=8):
    """pairs: (target str, model str, nv). gate[i] False -> skipped (False)."""
    ctx = mp.get_context("spawn")
    res = [False] * len(pairs)
    todo = [i for i in range(len(pairs)) if gate is None or gate[i]]
    running = {}
    while todo or running:
        while todo and len(running) < workers:
            i = todo.pop(0)
            q = ctx.Queue()
            p = ctx.Process(target=_run, args=(pairs[i], q), daemon=True)
            p.start()
            running[i] = (p, q, time.time())
        for i, (p, q, t0) in list(running.items()):
            if not q.empty():
                res[i] = q.get()
                p.join(); del running[i]
            elif not p.is_alive():
                del running[i]
            elif time.time() - t0 > timeout:
                p.kill(); p.join(); del running[i]
        time.sleep(0.05)
    return res
