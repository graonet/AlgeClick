# Reproduction package

Everything reported in *Canonical forms of one-hot codes via blocker
projections* is recomputed from the instance data by the scripts here. No value
in the paper is typed into the code; the claimed values appear only as the
assertions being tested.

## Run everything

```bash
bash reproduce/run_all.sh      # writes reproduce/logs/*.log
```

Requires Python 3.8 or later and `sympy` (see `requirements.txt`); the checks
below need no other dependency.

## Scripts

| script | what it does |
|--------|--------------|
| `reproduce_paper.py` | Recomputes every number in the manuscript and exits non-zero on any disagreement. |
| `make_figures.py` | Regenerates Figures 3 and 4 from the computed counts and cliques. |
| `emit_triples.py` | Regenerates `TRIPLES.md` and `triples.tex` from `AlgeClick/encode.py`. |
| `../verify_blocker_projection.py` | Exhaustive audit of the blocker-projection identity over the three block profiles. |
| `../canonical_form.py` | Canonical form from the local criterion, with a witness per generator; also prints the clique sequences of both reactivity models. |

## What is checked

- **Encoding (§2).** 8 families, 17 handles, 30 admissible triples, 42
  variables, all active, every codeword of support 3.
- **Quadratics (§3).** 300 same-block quadratics, over active variables only.
- **Canonical form (§7).** 14 852 minimal generators = 300 structural +
  14 552 residual; by stratum 13 915 / 128 / 509 / 0; the 2 915 tractable
  subproblems yield 637; `|tau|` in the dualisation stratum ranges over 7–24.
- **Blocker projection (§5), audited in §6.** All 4 368 one-hot codes over the profiles
  (2,2), (2,2,2) and (2,3,2), and all 154 512 code–assignment pairs, including
  the three empty codes. Zero failures.
- **Multi-step (§8).** N_k = 30, 312, 1280, 1536, 0 and omega = 4 under the
  symmetric relation; 2!·N_2 = 624 ordered two-step points.
- **Redundancy of J_disj (Remark 8.1).** All 96 ordered pairs of
  distinct-family triples sharing a handle are excluded by J_cross alone.
- **Examples 7.1 and 7.2.** All three factors of each generator are necessary.
- **Blocker conventions.** b(∅) = {∅} and b({∅}) = ∅.

## Scope

The reactivity relation is the symmetric closure of the admissible-pair data,
a modelling assumption and not an experimental measurement. The conjugate in
Figure 1 is a hypothetical design. The combinatorial results hold for whatever
admissible-pair data is supplied.
