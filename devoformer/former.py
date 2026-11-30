# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""The former: a set-encoder transformer for symbolic regression, up to 9 variables.

Tokens (prefix): add sub mul div | sin cos sqrt exp log tanh asin acos sq | x1..x9 one two pi
Points: (x1..x9, y_norm); unused variables are 0. Variable ranges are drawn from the
empirical distribution of Feynman variable ranges (no formulas are used).
Training data is generated on the fly (sample_one). This file also holds decoding, the
legal mask and linear scaling.
"""
import math, os

import numpy as np
import torch
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(30 / 32)  # shared 5090: stay under 30GB
import torch.nn as nn

DEV = os.environ.get("DEVOFORMER_DEVICE", "cuda")  # "cpu" for CPU-only test runs (e.g. VACC)

BIN = ["add", "sub", "mul", "div"]
BIN_P = [0.2, 0.15, 0.35, 0.3]  # products and ratios dominate physical laws
UN = ["sin", "cos", "sqrt", "exp", "log", "tanh", "asin", "acos", "sq"]
UN_P = [0.1, 0.12, 0.16, 0.1, 0.05, 0.03, 0.03, 0.03, 0.38]
VARS = ["x%d" % (i + 1) for i in range(9)]
CONSTS = ["one", "two", "pi"]
TOKENS = ["<pad>", "<bos>", "<eos>"] + BIN + UN + VARS + CONSTS
IDX = {t: i for i, t in enumerate(TOKENS)}
PAD, BOS, EOS = 0, 1, 2
ARITY = {**{t: 2 for t in BIN}, **{t: 1 for t in UN}, **{t: 0 for t in VARS + CONSTS}}
ARITY_ID = torch.tensor([0, 0, 0] + [ARITY[t] for t in TOKENS[3:]])
NV, MAX_OPS, MAX_TOK, N_POINTS = 9, 20, 48, 128
CONST_VAL = {"one": 1.0, "two": 2.0, "pi": math.pi}
FN = {"sin": np.sin, "cos": np.cos, "sqrt": np.sqrt, "exp": np.exp, "log": np.log,
      "tanh": np.tanh, "asin": np.arcsin, "acos": np.arccos, "sq": np.square}
OPS = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide}
SYM = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
# variable ranges of the Feynman list (lo, hi) with their frequencies; no formulas used
RANGES = [((1, 5), 289), ((1, 3), 85), ((1, 2), 44), ((3, 10), 9), ((0, 6), 6), ((0, 1), 5),
          ((4, 6), 4), ((2, 5), 3), ((3, 4), 3), ((3, 5), 2), ((2, 4), 2), ((1, 10), 2)]
RANGE_P = np.array([w for _, w in RANGES], float) / sum(w for _, w in RANGES)


def sample_expr(rng, n_ops, nv):
    if n_ops == 0:
        if rng.random() < 0.75:
            return ["x%d" % (1 + rng.integers(nv))]
        return [CONSTS[rng.integers(3)]]
    if rng.random() < 0.25:
        return [UN[rng.choice(len(UN), p=UN_P)]] + sample_expr(rng, n_ops - 1, nv)
    k = int(rng.integers(n_ops))
    return [BIN[rng.choice(4, p=BIN_P)]] + sample_expr(rng, k, nv) + sample_expr(rng, n_ops - 1 - k, nv)


def relabel(e, rng):
    """Variables actually used become x1..xk in random order; returns (expr, k)."""
    used = sorted({t for t in e if t in VARS})
    perm = rng.permutation(len(used))
    m = {v: VARS[int(p)] for v, p in zip(used, perm)}
    return [m.get(t, t) for t in e], len(used)


def evaluate(tokens, X):
    """X: (n, NV)."""
    def rec(i):
        t = tokens[i]
        if t in VARS:
            return X[:, int(t[1:]) - 1], i + 1
        if t in CONST_VAL:
            return np.full(len(X), CONST_VAL[t]), i + 1
        a, i = rec(i + 1)
        if t in FN:
            return FN[t](a), i
        b, i = rec(i)
        return OPS[t](a, b), i
    with np.errstate(all="ignore"):
        return rec(0)[0]


def infix(tokens):
    def rec(i):
        t = tokens[i]
        if t in VARS:
            return t, i + 1
        if t in CONST_VAL:
            return {"one": "1", "two": "2", "pi": "pi"}[t], i + 1
        a, i = rec(i + 1)
        if t in FN:
            return ("(%s)**2" % a if t == "sq" else "%s(%s)" % (t, a)), i
        b, i = rec(i)
        return "(%s %s %s)" % (a, SYM[t], b), i
    return rec(0)[0]


def normalise(y):
    s = y.std()
    return (y - y.mean()) / s if np.isfinite(s) and s > 1e-8 else None


def sample_X(rng, nv, n):
    X = np.zeros((n, NV))
    for v in range(nv):
        lo, hi = RANGES[rng.choice(len(RANGES), p=RANGE_P)][0]
        X[:, v] = rng.uniform(lo, hi, n)
    return X


def sample_one(rng):
    """One training example: (token ids, XY of shape (N_POINTS, NV+1)) or None."""
    nv_max = int(rng.integers(1, NV + 1))
    n_ops = int(rng.integers(max(1, nv_max - 1), MAX_OPS + 1))
    e = sample_expr(rng, n_ops, nv_max)
    if len(e) > MAX_TOK:
        return None
    e, nv = relabel(e, rng)
    if nv == 0:
        return None
    X = sample_X(rng, nv, N_POINTS)
    y = evaluate(e, X)
    if not np.all(np.isfinite(y)) or np.abs(y).max() > 1e6:
        return None
    yn = normalise(y)
    if yn is None:
        return None
    ids = [BOS] + [IDX[t] for t in e] + [EOS]
    XY = np.zeros((N_POINTS, NV + 1), dtype=np.float32)
    XY[:, :NV], XY[:, NV] = X, yn
    return ids, XY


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


class NSR(nn.Module):
    def __init__(self, d=384, heads=8, enc_layers=4, dec_layers=8, ff=1536):
        super().__init__()
        self.point = nn.Sequential(nn.Linear(NV + 1, d), nn.GELU(), nn.Linear(d, d))
        self.tok = nn.Embedding(len(TOKENS), d)
        self.pos = nn.Embedding(MAX_TOK + 2, d)
        self.enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, heads, ff, 0.0, batch_first=True, norm_first=True),
            enc_layers, enable_nested_tensor=False)
        self.dec = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d, heads, ff, 0.0, batch_first=True, norm_first=True), dec_layers)
        self.head = nn.Linear(d, len(TOKENS))

    def encode(self, xy):
        return self.enc(self.point(xy))

    def decode(self, memory, tgt):
        L = tgt.shape[1]
        h = self.tok(tgt) + self.pos(torch.arange(L, device=tgt.device))
        mask = torch.triu(torch.full((L, L), float("-inf"), device=tgt.device), 1)
        return self.head(self.dec(h, memory, tgt_mask=mask))

    def forward(self, xy, tgt):
        return self.decode(self.encode(xy), tgt)


def legal_mask(slots, t, nv):
    room = MAX_TOK - (t + 1)
    new = slots[:, None] + ARITY_ID.to(slots.device)[None, :] - 1
    ok = (new >= 0) & (new <= room)
    ok[:, :3] = False
    for v in range(nv, NV):  # variables the environment does not have
        ok[:, IDX[VARS[v]]] = False
    return ok


def points(X, y, device):
    yn = normalise(np.asarray(y, dtype=np.float64))
    xy = np.concatenate([X, yn[:, None]], 1)
    return torch.tensor(xy, dtype=torch.float32, device=device)[None]


@torch.no_grad()
def beam_search(model, X, y, nv, width=32, device=DEV):
    mem = model.encode(points(X, y, device))
    seqs = torch.full((1, 1), BOS, dtype=torch.long, device=device)
    score = torch.zeros(1, device=device)
    slots = torch.ones(1, dtype=torch.long, device=device)
    done = []
    for t in range(MAX_TOK):
        logp = model.decode(mem.expand(len(seqs), -1, -1), seqs)[:, -1].float().log_softmax(-1)
        logp = logp.masked_fill(~legal_mask(slots, t, nv), float("-inf"))
        cand = (score[:, None] + logp).flatten()
        top = cand.topk(min(width, int(torch.isfinite(cand).sum())))
        rows, toks = top.indices // len(TOKENS), top.indices % len(TOKENS)
        seqs = torch.cat([seqs[rows], toks[:, None]], 1)
        score = top.values
        slots = slots[rows] + ARITY_ID.to(device)[toks] - 1
        fin = slots == 0
        for r in fin.nonzero().flatten().tolist():
            done.append([TOKENS[i] for i in seqs[r, 1:].tolist()])
        keep = ~fin
        if not keep.any():
            break
        seqs, score, slots = seqs[keep], score[keep], slots[keep]
    return done


@torch.no_grad()
def codon_map_batch(model, X, y, nv, genomes, k=4, device=DEV):
    """Codon g[t] picks the legal token of rank (g[t] mod k): the toolkit reads
    the data (environment) and the partial expression (state) at every step."""
    n = len(genomes)
    mem = model.encode(points(X, y, device))
    G = torch.tensor([list(g[:MAX_TOK]) + [0] * (MAX_TOK - len(g[:MAX_TOK])) for g in genomes],
                     dtype=torch.long, device=device)
    seqs = torch.full((n, 1), BOS, dtype=torch.long, device=device)
    slots = torch.ones(n, dtype=torch.long, device=device)
    for t in range(MAX_TOK):
        live = slots > 0
        if not live.any():
            break
        logits = model.decode(mem.expand(n, -1, -1), seqs)[:, -1].float()
        logits = logits.masked_fill(~legal_mask(slots, t, nv), float("-inf"))
        order = logits.argsort(-1, descending=True)
        n_legal = torch.isfinite(logits).sum(-1)
        rank = G[:, t] % torch.clamp(n_legal, max=k)
        tok = order.gather(1, rank[:, None]).squeeze(1)
        tok = torch.where(live, tok, torch.full_like(tok, PAD))
        seqs = torch.cat([seqs, tok[:, None]], 1)
        slots = torch.where(live, slots + ARITY_ID.to(device)[tok] - 1, slots)
    return [[TOKENS[i] for i in seqs[r, 1:].tolist() if i != PAD] for r in range(n)]


def scaled_nrmse(tokens, X, y, Xt=None, yt=None):
    """Linear-scaled RMSE / std(y) on train (and test with the train a, b)."""
    p = evaluate(tokens, X)
    if not np.all(np.isfinite(p)):
        return math.inf, math.inf
    v = p.var()
    b = ((p - p.mean()) * (y - y.mean())).mean() / v if v > 1e-12 else 0.0
    a = y.mean() - b * p.mean()
    tr = float(np.sqrt(np.mean((a + b * p - y) ** 2)) / (y.std() + 1e-12))
    if Xt is None:
        return tr, None
    pt = evaluate(tokens, Xt)
    te = float(np.sqrt(np.mean((a + b * pt - yt) ** 2)) / (yt.std() + 1e-12))
    return tr, te if np.isfinite(te) else math.inf
