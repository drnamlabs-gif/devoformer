# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""DevoFormer: the genome is a grammar, the frozen former develops the solution inside it.

  genome       mask (which tokens are allowed) and bias (lean toward or away from each token)
  development  beam search of the former restricted and tilted by the grammar
               (mask -> -inf logit, bias -> added to the logit); the former itself is unchanged
  phenotype    the beam tree that fits the data best, constants fitted by least squares
  fast loop    tournament selection, uniform crossover of mask and bias, mutation = flip a token
               on or off, or shift one bias; BUDGET distinct grammars per problem
"""
import numpy as np
import torch

import constants as N

POP, BUDGET, BEAM = 100, 2000, 16
GRAM_TOKS = N.BIN + N.UN + N.CONSTS + ["c"]     # variables are always allowed


class Grammar(torch.nn.Module):
    """The former seen through a grammar: logits + bias, masked tokens at -inf."""

    def __init__(self, former, bias):
        super().__init__()
        self.former, self.bias = former, bias

    def encode(self, xy):
        return self.former.encode(xy)

    def decode(self, mem, tgt):
        return self.former.decode(mem, tgt) + self.bias


def to_bias(G):
    b = torch.zeros(len(N.TOKENS), device=N.B.DEV)
    for k, t in enumerate(GRAM_TOKS):
        b[N.IDX[t]] = float(G["bias"][k]) if G["mask"][k] else -1e4
    return b


def show(G):
    off = [t for t, ok in zip(GRAM_TOKS, G["mask"]) if not ok]
    lean = [f"{t}{b:+.1f}" for t, b, ok in zip(GRAM_TOKS, G["bias"], G["mask"]) if ok and abs(b) > 0.5]
    return f"off={off} lean={lean}"


def base_grammar():
    return dict(mask=np.ones(len(GRAM_TOKS), bool), bias=np.zeros(len(GRAM_TOKS)))


def key(G):
    return G["mask"].tobytes() + np.round(G["bias"], 2).tobytes()


def mutate(r, G):
    G = dict(mask=G["mask"].copy(), bias=G["bias"].copy())
    for _ in range(int(r.integers(1, 3))):
        k = int(r.integers(len(GRAM_TOKS)))
        if r.random() < 0.3:
            G["mask"][k] = not G["mask"][k]
        else:
            G["bias"][k] = float(np.clip(G["bias"][k] + r.normal(0, 1.5), -6, 6))
    return G


def crossover(r, A, B):
    pick = r.random(len(GRAM_TOKS)) < 0.5
    return dict(mask=np.where(pick, A["mask"], B["mask"]), bias=np.where(pick, A["bias"], B["bias"]))


def develop(former, G, eq):
    """Best tree of the beam inside grammar G, with its training error: (error, tree)."""
    best = (np.inf, ["x1"])
    for e in N.beam_search(Grammar(former, to_bias(G)), eq.X, eq.y, eq.nv, width=BEAM):
        err = N.fit(e, eq.X, eq.y)[1]
        if err < best[0]:
            best = (err, e)
    return best


def evolve(former, eq, seed, log=None, verbose=False):
    """Fast loop with selection. Returns (grammar, tree, number of distinct grammars)."""
    r = np.random.default_rng(seed)
    cache = {}

    def score(G):
        k = key(G)
        if k not in cache:
            cache[k] = develop(former, G, eq)
        return cache[k]

    pop = [base_grammar()] + [mutate(r, base_grammar()) for _ in range(POP - 1)]
    gen = 0
    while True:
        res = [score(G) for G in pop]
        b = int(np.argmin([s[0] for s in res]))
        if log is not None:
            log.append(dict(gen=gen, evals=len(cache), best=float(res[b][0]), tree=N.infix(res[b][1]), grammar=show(pop[b])))
        if verbose:
            print(f"   gen {gen:2d} grammars {len(cache):4d} best {res[b][0]:.2e}  {N.infix(res[b][1])[:60]}", flush=True)
        if res[b][0] < 1e-10 or len(cache) >= BUDGET:
            return pop[b], res[b][1], len(cache)
        kids = [pop[b]]
        while len(kids) < POP:
            a = min(r.integers(0, POP, 3), key=lambda i: res[i][0])
            child = pop[a]
            if r.random() < 0.5:
                o = min(r.integers(0, POP, 3), key=lambda i: res[i][0])
                child = crossover(r, pop[a], pop[o])
            kids.append(mutate(r, child))
        pop = kids
        gen += 1


def random_grammars(former, eq, seed):
    """No selection: BUDGET distinct grammars drawn independently (base grammar mutated 1 to 20 times)."""
    r = np.random.default_rng(seed)
    seen, best = set(), (np.inf, ["x1"])
    tries = 0
    while len(seen) < BUDGET and tries < 20 * BUDGET and best[0] >= 1e-10:
        tries += 1
        G = base_grammar()
        for _ in range(int(r.integers(1, 21))):
            G = mutate(r, G)
        k = key(G)
        if k in seen:
            continue
        seen.add(k)
        cand = develop(former, G, eq)
        if cand[0] < best[0]:
            best = cand
    return best[1], len(seen)
