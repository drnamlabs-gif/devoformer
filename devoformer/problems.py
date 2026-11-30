# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""The 133 ground-truth problems of SRBench: 119 Feynman equations and 14 Strogatz ODE targets (data from PMLB).

A problem carries train and test points (X, y, Xt, yt), the number of variables nv, and its target as text.
Feynman: 64 train and 1000 test points drawn uniformly on the variable ranges of the PMLB metadata.
Strogatz: the 400 simulated points of PMLB, 100 for training and 300 for testing.
"""
import gzip, json, os, re

import numpy as np
import sympy as sp

import constants as N
import symcheck as SC

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
EXACT, R2 = 1e-6, 0.0316          # test NRMSE thresholds: exact fit, and R^2 > 0.999
NP_NS = {"sin": np.sin, "cos": np.cos, "sqrt": np.sqrt, "exp": np.exp, "arcsin": np.arcsin,
         "arccos": np.arccos, "tan": np.tan, "tanh": np.tanh, "log": np.log, "ln": np.log, "pi": np.pi}
ODE_RHS = re.compile(r"[xy]' = (.+)")


def feynman_rows():
    return json.load(open(os.path.join(DATA, "feynman", "feynman.json")))


class Feq(object):
    def __init__(self, row, seed, n_train=64, n_test=1000):
        self.name, self.rhs = row["name"], row["formula"].split("=", 1)[1].strip()
        self.vars = list(row["ranges"])
        self.ranges = [row["ranges"][v] for v in self.vars]
        self.nv = len(self.vars)
        rng = np.random.default_rng(seed)
        self.X, self.y = self.sample(rng, n_train)
        self.Xt, self.yt = self.sample(rng, n_test)

    def sample(self, rng, n):
        X = np.zeros((n, N.NV))
        for j, (lo, hi) in enumerate(self.ranges):
            X[:, j] = rng.uniform(lo, hi, n)
        with np.errstate(all="ignore"):
            y = eval(self.rhs, {**NP_NS, **{v: X[:, j] for j, v in enumerate(self.vars)}})
        return X, np.broadcast_to(np.asarray(y, float), (n,)).copy()


def _ode_rhs(name):
    meta = open(os.path.join(DATA, "strogatz", "meta", name + ".yaml"), encoding="utf-8").read()
    return ODE_RHS.search(meta).group(1).strip()


class Ode(object):
    def __init__(self, name, rng, n_train=100):
        self.name, self.nv = name, 2
        self.rhs = _ode_rhs(name)
        rows = np.loadtxt(gzip.open(os.path.join(DATA, "strogatz", "tsv", name + ".tsv.gz"), "rt"), skiprows=1)
        t, xy = rows[:, 0], rows[:, 1:3]
        idx = rng.permutation(len(rows))
        X = np.zeros((len(rows), N.NV)); X[:, :2] = xy
        tr, te = idx[:n_train], idx[n_train:]
        self.X, self.y, self.Xt, self.yt = X[tr], t[tr], X[te], t[te]


def names():
    stro = sorted(f[:-7] for f in os.listdir(os.path.join(DATA, "strogatz", "tsv")))
    return [r["name"] for r in feynman_rows()] + stro


def make(name, seed=0, noise=0.0):
    """Problem `name` with the data seed of the report's suite: 100000 * seed + index of the problem."""
    j = names().index(name)
    dseed = 100000 * seed + j
    if name.startswith("strogatz"):
        eq = Ode(name, np.random.default_rng(dseed))
    else:
        eq = Feq({r["name"]: r for r in feynman_rows()}[name], dseed)
    if noise > 0:
        r = np.random.default_rng(dseed + 7)
        eq.y = eq.y + r.normal(0, noise * np.sqrt(np.mean(eq.y ** 2)), len(eq.y))
        eq.yt = eq.yt + r.normal(0, noise * np.sqrt(np.mean(eq.yt ** 2)), len(eq.yt))
    eq.dseed = dseed
    return eq


def target(name):
    """The target as a sympy string in x1..x9, and its number of variables."""
    if name.startswith("strogatz"):
        return str(sp.sympify(_ode_rhs(name), locals={**SC.LOC, "x": SC.X[0], "y": SC.X[1]})), 2
    r = {q["name"]: q for q in feynman_rows()}[name]
    loc = dict(SC.LOC)
    for j, v in enumerate(r["ranges"]):
        loc[v] = SC.X[j]
    return str(sp.sympify(r["formula"].split("=", 1)[1], locals=loc)), len(r["ranges"])


def show(e, eq):
    """Infix text of a tree, with its constants fitted on the training points."""
    return N.infix_fitted(e, eq.X, eq.y)


def test_error(e, eq):
    return float(N.scaled_nrmse(e, eq.X, eq.y, eq.Xt, eq.yt)[1])
