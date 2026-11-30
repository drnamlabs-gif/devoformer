# DevoFormer

**A grammar as the genome, a pretrained transformer as development.**

DevoFormer is a symbolic-regression system. In genetic programming a genome encodes a solution. Here a
genome encodes a *grammar*, and a pretrained transformer (the *former*) develops the solution inside that
grammar while it reads the data.

- The former is trained once on random expressions and then frozen.
- A grammar is a mask and a bias over the former's output tokens, applied at decoding. A new grammar needs
  no training.
- Free constants are fitted to the data during development.

Technical report: [report/devoformer.pdf](report/devoformer.pdf), also at
<https://drnamlabs.com/papers/devoformer.pdf>.

## Results in the report

133 ground-truth problems of SRBench (119 Feynman, 14 Strogatz), no noise, 2000 evaluations per problem,
seed 0. For DevoFormer one evaluation is one grammar, which develops a beam of 16 expressions.

| Method | Symbolic | Exact | R² > 0.999 |
|---|---|---|---|
| DevoFormer, random grammars (no selection) | 79 | 83 | 111 |
| DevoFormer, evolved grammars | 75 | 83 | 115 |
| Same former, beam search of width 64 | 69 | 71 | 93 |
| Operon | 22 | 22 | 26 |
| Grammatical evolution | 21 | 22 | 26 |
| PySR | 3 | 3 | 4 |
| gplearn | 2 | 2 | 2 |

Selection among grammars adds nothing within a problem: random grammars solve as many problems as evolved
ones. The gain over plain decoding comes from decoding one model under many grammars. The report states
the limits of these numbers (one seed, no noise, budgets counted in grammars, baselines far below their
intended budgets).

## Install

```
pip install -r requirements.txt
```

A GPU is recommended. Set `DEVOFORMER_DEVICE=cpu` to run without one (about 8 s per grammar on one core).

## Weights

The two adapters are in `weights/`. The frozen base former (105 MB) is a release asset:

```
gh release download v1.0 -R drnamlabs-gif/devoformer -p former_base_seed42.pt -D weights
```

or download `former_base_seed42.pt` from the
[v1.0 release](https://github.com/drnamlabs-gif/devoformer/releases/tag/v1.0) into `weights/`.

## Run

```
python run.py list                                     # the 133 problem names
python run.py solve feynman_III_12_43                  # one problem, random grammars, seed 0
python run.py solve feynman_I_10_7 random 42 lorentz   # the former adapted to the world with the Lorentz rule
python run.py suite 8 0 random 0                       # worker 0 of 8 over all problems (resumable)
python run.py report random 0                          # symbolic check and summary
```

Arms: `random` (2000 random grammars), `evolved` (2000 grammars with selection), `beam` (no grammar).

## Layout

| Path | Content |
|---|---|
| `devoformer/former.py` | the former: set encoder, decoder, sampling of training expressions, beam search |
| `devoformer/constants.py` | constants adapter on the frozen former, least-squares fitting of constants |
| `devoformer/grammar.py` | the grammar genome, development, the fast loop with and without selection |
| `devoformer/problems.py` | the SRBench problems and their targets |
| `devoformer/symcheck.py` | symbolic-solution check with sympy (SRBench criterion) |
| `data/worlds/` | the world grammars the former and its Lorentz adapter were trained on |
| `results/seed0/` | per-problem results behind the report's main table, every arm |
| `results/world_lorentz_seed42/` | per-problem results of the world-grammar experiment |

The results of the rank-genome arms, grammatical evolution, Operon, PySR and gplearn are included in
`results/seed0/`. The code that produced those arms is not part of this release.

## Cite

Please cite both the report and the repository.

```
@techreport{le2026devoformer,
  author      = {Nam H. Le},
  title       = {DevoFormer: a grammar as the genome, a pretrained transformer as development},
  institution = {drnamlabs.com},
  year        = {2026},
  month       = dec,
  url         = {https://drnamlabs.com/papers/devoformer.pdf},
  note        = {Code: https://github.com/drnamlabs-gif/devoformer}
}

@misc{le2026devoformercode,
  author       = {Nam H. Le},
  title        = {DevoFormer: code, weights and results},
  year         = {2026},
  howpublished = {\url{https://github.com/drnamlabs-gif/devoformer}}
}
```

## Licence

Copyright (c) 2026 Nam H. Le. All rights reserved. You may read this material and run it unmodified to
verify the report or as a cited baseline in non-commercial research. Everything else requires written
permission. See [LICENSE](LICENSE).

Data under `data/feynman` and `data/strogatz` are derived from [PMLB](https://github.com/EpistasisLab/pmlb)
and [SRBench](https://github.com/cavalab/srbench).
