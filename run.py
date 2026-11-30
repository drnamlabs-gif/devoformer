# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Run DevoFormer on the SRBench ground-truth problems.

  python run.py list                                   the 133 problem names
  python run.py solve PROBLEM [ARM] [SEED] [WORLD]     one problem; prints the expression and the checks
  python run.py suite K k [ARM] [SEED] [WORLD]         worker k of K over all problems (resumable)
  python run.py report [ARM] [SEED] [WORLD]            symbolic check and summary of a finished suite

  ARM    random   2000 random grammars, no selection (default; the strongest arm of the report)
         evolved  2000 grammars with selection
         beam     no grammar: beam search of width 64
  SEED   data and search seed (default 0)
  WORLD  base     the former with its constants adapter (default)
         lorentz  the former adapted to the world grammar with the Lorentz rule (data/worlds/w1_lorentz.bnf)

Results: runs/<world>/s<seed>/<arm>/<problem>.json. Set DEVOFORMER_DEVICE=cpu to run without a GPU.
"""
import hashlib, json, os, random, sys, time

ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]                 # the symbolic checker starts worker processes that re-import this file
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "devoformer"))
WEIGHTS = os.path.join(ROOT, "weights")
ADAPTERS = {"base": "constants_adapter.pt", "lorentz": "world_lorentz_adapter.pt"}
ARMS = ("random", "evolved", "beam")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def load(world):
    import constants as N
    base, adapter = os.path.join(WEIGHTS, "former_base_seed42.pt"), os.path.join(WEIGHTS, ADAPTERS[world])
    for p in (base, adapter):
        if not os.path.exists(p):
            sys.exit(f"missing weights: {p} (see README, section Weights)")
    return N.load_model(adapter), dict(base=sha(base), adapter=sha(adapter))


def run_one(former, name, arm, seed):
    import numpy as np
    import torch
    import constants as N
    import grammar as GG
    import problems as PB
    eq = PB.make(name, seed)
    random.seed(eq.dseed); np.random.seed(eq.dseed % 2**32); torch.manual_seed(eq.dseed)
    t0 = time.time()
    if arm == "evolved":
        _, e, nev = GG.evolve(former, eq, eq.dseed)
    elif arm == "random":
        e, nev = GG.random_grammars(former, eq, eq.dseed)
    else:
        cands = N.beam_search(former, eq.X, eq.y, eq.nv, width=64)
        e = min(cands, key=lambda c: N.scaled_nrmse(c, eq.X, eq.y)[0])
        nev = len(cands)
    return dict(name=name, arm=arm, seed=seed, data_seed=eq.dseed, test=PB.test_error(e, eq),
                train=float(N.fit(e, eq.X, eq.y)[1]), evals=nev, expr=PB.show(e, eq), tokens=list(e), secs=time.time() - t0)


def symbolic(rows):
    import sympy as sp
    import problems as PB
    import symcheck as SC
    pairs, gate = [], []
    for r in rows:
        f, nv = PB.target(r["name"])
        try:
            m = str(sp.sympify(r["expr"].replace("^", "**"), locals=SC.LOC))
        except Exception:
            m = "0"
        pairs.append((f, m, nv)); gate.append(r["test"] < SC.NUMERIC_GATE)
    return [bool(s) for s in SC.check_many(pairs, timeout=60, gate=gate, workers=min(8, max(1, len(pairs))))]


def out_dir(world, seed, arm):
    return os.path.join(ROOT, "runs", world, f"s{seed}", arm)


def opts(a):
    arm = a[0] if len(a) > 0 else "random"
    seed = int(a[1]) if len(a) > 1 else 0
    world = a[2] if len(a) > 2 else "base"
    assert arm in ARMS and world in ADAPTERS, __doc__
    return arm, seed, world


def main():
    if not ARGS or ARGS[0] not in ("list", "solve", "suite", "report"):
        sys.exit(__doc__)
    import problems as PB
    if ARGS[0] == "list":
        print("\n".join(PB.names()))
    elif ARGS[0] == "solve":
        arm, seed, world = opts(ARGS[2:])
        former, model = load(world)
        r = run_one(former, ARGS[1], arm, seed)
        r["symbolic"] = symbolic([r])[0]
        print(f"{r['name']}  target: {PB.target(r['name'])[0]}")
        print(f"  found:    {r['expr']}")
        print(f"  test NRMSE {r['test']:.2e}   symbolic {r['symbolic']}   evaluations {r['evals']}   {r['secs']:.0f} s")
    elif ARGS[0] == "suite":
        import torch
        torch.set_num_threads(1)
        K, k = int(ARGS[1]), int(ARGS[2])
        arm, seed, world = opts(ARGS[3:])
        former, model = load(world)
        d = out_dir(world, seed, arm); os.makedirs(d, exist_ok=True)
        for name in PB.names()[k::K]:
            p = os.path.join(d, name + ".json")
            if os.path.exists(p):
                continue
            r = run_one(former, name, arm, seed); r["model"] = model
            json.dump(r, open(p, "w"), indent=1)
            print(f"[{k}/{K}] {name:22s} test {r['test']:.1e} grammars {r['evals']:4d} ({r['secs']:.0f}s)", flush=True)
    else:
        arm, seed, world = opts(ARGS[1:])
        d = out_dir(world, seed, arm)
        rows = [json.load(open(os.path.join(d, n + ".json"))) for n in PB.names() if os.path.exists(os.path.join(d, n + ".json"))]
        for r, s in zip(rows, symbolic(rows)):
            r["symbolic"] = s
        fe = [r for r in rows if r["name"].startswith("feynman")]
        summ = dict(done=len(rows), symbolic=sum(r["symbolic"] for r in rows), feynman=sum(r["symbolic"] for r in fe),
                    strogatz=sum(r["symbolic"] for r in rows) - sum(r["symbolic"] for r in fe),
                    exact=sum(r["test"] < PB.EXACT for r in rows), r2=sum(r["test"] < PB.R2 for r in rows))
        json.dump(dict(summary=summ, rows=rows), open(os.path.join(d, "summary.json"), "w"), indent=1)
        print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
