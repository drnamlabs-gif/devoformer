# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""The former with its constants adapter. The base former stays frozen; this adds:

  token 'c'   a free constant. The toolkit proposes skeletons; each 'c' is
              fitted per environment by least squares (lifetime learning: the
              genome carries the skeleton, the constants are learned, not inherited)
  ranges      negative and wide variable ranges, read through a zero-initialised
              adapter on sign(x)*log(1+|x|) added to the base point embedding
  LoRA        rank-16 adapters on the feed-forward layers of encoder and decoder

At initialisation the model's outputs on the base vocabulary equal v3's exactly.
Only adapter weights are saved (weights/constants_adapter.pt); load_model() rebuilds
base + adapter. Decoding, legal mask and codon mapping are the former's, rebound to the
extended vocabulary.
"""
import math, os, types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import least_squares

import former as B
from former import (BIN, BIN_P, UN, UN_P, VARS, CONSTS, CONST_VAL, FN, OPS, SYM, NV, MAX_TOK,
                  N_POINTS, PAD, BOS, EOS, RANGES, RANGE_P, normalise, relabel)

TOKENS = B.TOKENS + ["c"]
IDX = {t: i for i, t in enumerate(TOKENS)}
ARITY = {**B.ARITY, "c": 0}
ARITY_ID = torch.tensor([0, 0, 0] + [ARITY[t] for t in TOKENS[3:]])
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_PATH = os.path.join(ROOT, "weights", "former_base_seed42.pt")
ADAPTER_PATH = os.path.join(ROOT, "weights", "constants_adapter.pt")
P_REPLAY = 0.3


# ---------------------------------------------------------------- data with constants

def sample_const(rng):
    u = rng.random()
    if u < 0.3:
        v = float(rng.integers(1, 6))
    elif u < 0.5:
        v = (0.5, 1 / 3, 1.5, 0.25, 0.1)[rng.integers(5)]
    else:
        v = float(10 ** rng.uniform(-2, 2))
    return v if rng.random() < 0.7 else -v


def sample_expr(rng, n_ops, nv):
    """Returns (tokens, constant values in prefix order)."""
    if n_ops == 0:
        u = rng.random()
        if u < 0.65:
            return ["x%d" % (1 + rng.integers(nv))], []
        if u < 0.8:
            return [CONSTS[rng.integers(3)]], []
        return ["c"], [sample_const(rng)]
    if rng.random() < 0.25:
        f = UN[rng.choice(len(UN), p=UN_P)]
        a, ca = sample_expr(rng, n_ops - 1, nv)
        if rng.random() < 0.3:  # f(c*u + c)
            a, ca = ["add", "mul", "c"] + a + ["c"], [sample_const(rng)] + ca + [sample_const(rng)]
        t, ct = [f] + a, ca
        if rng.random() < 0.3:  # c*f(...)
            t, ct = ["mul", "c"] + t, [sample_const(rng)] + ct
        return t, ct
    k = int(rng.integers(n_ops))
    a, ca = sample_expr(rng, k, nv)
    b, cb = sample_expr(rng, n_ops - 1 - k, nv)
    return [BIN[rng.choice(4, p=BIN_P)]] + a + b, ca + cb


def sample_X(rng, nv, n):
    X = np.zeros((n, NV))
    for v in range(nv):
        u = rng.random()
        if u < 0.5:
            lo, hi = RANGES[rng.choice(len(RANGES), p=RANGE_P)][0]
        elif u < 0.75:
            a = (1, 2, 3, 5, 10)[rng.integers(5)]
            lo, hi = -a, a
        else:
            lo = (0, 1, 5, 10)[rng.integers(4)]
            hi = lo + (10, 20, 50)[rng.integers(3)]
        X[:, v] = rng.uniform(lo, hi, n)
    return X


def sample_one(rng):
    """(token ids, XY) or None. A share P_REPLAY comes from v3's own distribution."""
    if rng.random() < P_REPLAY:
        return B.sample_one(rng)
    nv_max = int(rng.integers(1, NV + 1))
    e, cs = sample_expr(rng, int(rng.integers(max(1, nv_max - 1), B.MAX_OPS + 1)), nv_max)
    if len(e) > MAX_TOK:
        return None
    e, nv = relabel(e, rng)
    if nv == 0:
        return None
    X = sample_X(rng, nv, N_POINTS)
    y = evaluate(e, X, cs)
    if not np.all(np.isfinite(y)) or np.abs(y).max() > 1e6:
        return None
    yn = normalise(y)
    if yn is None:
        return None
    XY = np.zeros((N_POINTS, NV + 1), dtype=np.float32)
    XY[:, :NV], XY[:, NV] = X, yn
    return [BOS] + [IDX[t] for t in e] + [EOS], XY


def make_dataset(n, seed):
    rng = np.random.default_rng(seed)
    toks = np.full((n, MAX_TOK + 2), PAD, dtype=np.int64)
    XY = np.zeros((n, N_POINTS, NV + 1), dtype=np.float32)
    k = 0
    while k < n:
        s = sample_one(rng)
        if s is None:
            continue
        toks[k, :len(s[0])], XY[k] = s
        k += 1
    return toks, XY


# ---------------------------------------------------------------- expressions with constants

def evaluate(tokens, X, consts=None):
    cs = iter(consts if consts is not None else [1.0] * tokens.count("c"))

    def rec(i):
        t = tokens[i]
        if t in VARS:
            return X[:, int(t[1:]) - 1], i + 1
        if t == "c":
            return np.full(len(X), next(cs)), i + 1
        if t in CONST_VAL:
            return np.full(len(X), CONST_VAL[t]), i + 1
        a, i = rec(i + 1)
        if t in FN:
            return FN[t](a), i
        b, i = rec(i)
        return OPS[t](a, b), i
    with np.errstate(all="ignore"):
        return rec(0)[0]


def infix(tokens, consts=None):
    cs = iter(consts) if consts is not None else None

    def rec(i):
        t = tokens[i]
        if t in VARS:
            return t, i + 1
        if t == "c":
            return ("c" if cs is None else repr(float(next(cs)))), i + 1
        if t in CONST_VAL:
            return {"one": "1", "two": "2", "pi": "pi"}[t], i + 1
        a, i = rec(i + 1)
        if t in FN:
            return ("(%s)**2" % a if t == "sq" else "%s(%s)" % (t, a)), i
        b, i = rec(i)
        return "(%s %s %s)" % (a, SYM[t], b), i
    return rec(0)[0]


def _scale(p, y):
    v = p.var()
    b = ((p - p.mean()) * (y - y.mean())).mean() / v if v > 1e-12 else 0.0
    return y.mean() - b * p.mean(), b


_FIT = {}


def fit(tokens, X, y, restarts=3):
    """Constants by least squares, with the affine map (linear scaling) solved in
    closed form inside the residual. Returns (consts, train NRMSE)."""
    key = (tuple(tokens), X.ctypes.data, X.shape, y.ctypes.data)
    if key in _FIT:
        return _FIT[key]
    k = tokens.count("c")
    sy = y.std() + 1e-12

    def resid(c):
        p = evaluate(tokens, X, c)
        if not np.all(np.isfinite(p)):
            return np.full(len(y), 1e6)
        a, b = _scale(p, y)
        return (a + b * p - y) / sy

    best = (np.ones(k), math.inf)
    if k == 0:
        r = resid([])
        best = ([], float(np.sqrt(np.mean(r ** 2))))
    else:
        rng = np.random.default_rng(len(tokens) * 7919 + k)
        for s in range(restarts):
            c0 = np.ones(k) if s == 0 else rng.normal(0, 2, k)
            try:
                sol = least_squares(resid, c0, method="lm", max_nfev=60 * (k + 1))
                e = float(np.sqrt(np.mean(sol.fun ** 2)))
                if e < best[1]:
                    best = (sol.x, e)
            except Exception:
                pass
            if best[1] < 1e-10:
                break
    if len(_FIT) > 200000:
        _FIT.clear()
    _FIT[key] = (list(best[0]), best[1])
    return _FIT[key]


def scaled_nrmse(tokens, X, y, Xt=None, yt=None):
    cs, tr = fit(tokens, X, y)
    if not np.isfinite(tr):
        return math.inf, math.inf
    if Xt is None:
        return tr, None
    p = evaluate(tokens, X, cs)
    a, b = _scale(p, y)
    pt = evaluate(tokens, Xt, cs)
    te = float(np.sqrt(np.mean((a + b * pt - yt) ** 2)) / (yt.std() + 1e-12))
    return tr, te if np.isfinite(te) else math.inf


def infix_fitted(tokens, X, y):
    return infix(tokens, fit(tokens, X, y)[0])


# ---------------------------------------------------------------- model: frozen v3 + adapters

class LoRA(nn.Module):
    def __init__(self, lin, r=16, alpha=16):
        super().__init__()
        self.lin = lin
        self.A = nn.Parameter(torch.randn(r, lin.in_features) / math.sqrt(lin.in_features))
        self.B = nn.Parameter(torch.zeros(lin.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.lin(x) + (x @ self.A.t() @ self.B.t()) * self.scale


class NSR(nn.Module):
    def __init__(self, base_path=BASE_PATH):
        super().__init__()
        self.base = B.NSR()
        self.base.load_state_dict(torch.load(base_path, map_location="cpu"))
        for p in self.base.parameters():
            p.requires_grad_(False)
        for layer in list(self.base.enc.layers) + list(self.base.dec.layers):
            layer.linear1, layer.linear2 = LoRA(layer.linear1), LoRA(layer.linear2)
        for layer in self.base.enc.layers:  # torch's fused fast path reads linear1.weight directly
            layer.activation_relu_or_gelu = 0
        d = self.base.tok.embedding_dim
        self.adapt = nn.Sequential(nn.Linear(NV, d), nn.GELU(), nn.Linear(d, d))
        nn.init.zeros_(self.adapt[2].weight); nn.init.zeros_(self.adapt[2].bias)
        cid = [B.IDX[t] for t in CONSTS]
        self.c_emb = nn.Parameter(self.base.tok.weight[cid].mean(0).clone())
        self.c_w = nn.Parameter(self.base.head.weight[cid].mean(0).clone())
        self.c_b = nn.Parameter(self.base.head.bias[cid].mean().clone())

    def encode(self, xy):
        x = xy[..., :NV]
        return self.base.enc(self.base.point(xy) + self.adapt(torch.sign(x) * torch.log1p(x.abs())))

    def decode(self, memory, tgt):
        L = tgt.shape[1]
        W = torch.cat([self.base.tok.weight, self.c_emb[None]], 0)
        h = F.embedding(tgt, W) + self.base.pos(torch.arange(L, device=tgt.device))
        mask = torch.triu(torch.full((L, L), float("-inf"), device=tgt.device), 1)
        h = self.base.dec(h, memory, tgt_mask=mask)
        return torch.cat([self.base.head(h), (h @ self.c_w + self.c_b)[..., None]], -1)

    def forward(self, xy, tgt):
        return self.decode(self.encode(xy), tgt)

    def adapter_state(self):
        return {k: v for k, v in self.state_dict().items()
                if not k.startswith("base.") or ".A" in k or ".B" in k}


def load_model(adapter_path=ADAPTER_PATH, device=B.DEV):
    m = NSR()
    if adapter_path and os.path.exists(adapter_path):
        m.load_state_dict(torch.load(adapter_path, map_location="cpu"), strict=False)
    return m.to(device).eval()


# the former's decoding functions, rebound to this module's vocabulary (TOKENS, IDX, ARITY_ID)
def _rebind(f):
    inner = getattr(f, "__wrapped__", f)
    g = types.FunctionType(inner.__code__, globals(), inner.__name__, inner.__defaults__, inner.__closure__)
    return torch.no_grad()(g) if inner is not f else g


legal_mask = _rebind(B.legal_mask)
points = _rebind(B.points)
beam_search = _rebind(B.beam_search)
codon_map_batch = _rebind(B.codon_map_batch)
