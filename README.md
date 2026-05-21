# AlgeClick

**Algebraic Varieties and Ideal Theory for Combinatorial Reaction Network Design**

AlgeClick is a Python framework that recasts the design of multiplexed
bioorthogonal click-chemistry assemblies — for example, the two-step
construction of an antibody–drug conjugate (ADC) from an antibody, a
bifunctional linker, and a cytotoxic payload — as a problem in commutative
algebra. Feasibility, optimality, and enumeration questions become canonical
computations on a polynomial ideal: ideal membership, Gröbner bases, Hilbert
functions, elimination, and primary decomposition.

The framework is application-agnostic. It only depends on the combinatorial
structure of reaction families and reactive-group handles, so it equally
applies to ADCs, surface labelling, bioconjugation, or any other constrained
combinatorial assembly problem.

The accompanying paper, *Algebraic Varieties and Ideal Theory in Combinatorial
Reaction Network Design*, is currently under submission to the SIAM Journal on
Applied Algebraic Geometry (SIAGA). The LaTeX sources and figures are kept in
a separate location and are not included in this repository.

---

## Mathematical overview

Let

- `F = {f₁, …, f_r}`  — reaction-family indicator variables,
- `H = {h₁, …, h_m}`  — source-side handle indicators,
- `H' = {h'₁, …, h'_m}` — target-side handle indicators.

The **assembly polynomial ring** is `R = k[F, H, H']` over a characteristic-zero
field `k` (default `ℚ`). Three ideals carve out the feasible region:

```
J_bool   = ⟨ x² − x  :  x ∈ F ∪ H ∪ H' ⟩                (Boolean constraints)
J_sel    = ⟨ Σf − 1, Σh − 1, Σh' − 1 ⟩                  (exactly-one-per-slot)
K_compat = ⟨ f_i · h_a · h'_b  :  (a, b) ∉ Pairs(i) ⟩   (chemical compatibility)
```

The **assembly ideal** is `I = J_bool + J_sel + K_compat`, and

```
V(I) ∩ {0,1}^n   ←→   feasible (family, h, h') triples
```

is in bijection with the abstract assembly space.

Key results proved (and computationally verified over `ℚ` with SymPy) on the
current bioorthogonal click landscape (`|F| = 8` families, `|H| = 17` handles):

| Invariant | Value |
|---|---|
| Feasible single-step triples `|V(I)|` | 30 |
| Diagnostic handles | 12 |
| Toric-ideal generators | 2 |
| ML degree | 1 |
| Maximum orthogonal multiplicity `ω(G_⊥)` | 4 |

`I` is zero-dimensional and radical; `R/I ≅ k × … × k`.

---

## Module layout

| Module | Purpose |
|---|---|
| [`ring.py`](ring.py) | Polynomial-ring construction and variable-scheme management. |
| [`constraints.py`](constraints.py) | Ideal generators: `J_bool`, `J_sel`, `K_compat`, and extensions. |
| [`assembly.py`](assembly.py) | High-level `AssemblyVariety`: Gröbner bases, feasibility, enumeration. |
| [`encode.py`](encode.py) | Bridge from ClickChem `config.py` data to algebraic objects. |
| [`theory.py`](theory.py) | Formal proofs: feasibility correspondence, functorial extension, fibre decomposition, growth bounds, radicality, parametric analysis. |
| [`elimination.py`](elimination.py) | Elimination ideals, handle-diagnosticity theorem, primary decomposition, layered filtration. |
| [`statistics.py`](statistics.py) | Algebraic statistics: design matrix, log-linear model on `V(I)`, toric ideal, sufficient statistics, ML-degree bounds. |
| [`multistep.py`](multistep.py) | Multi-step ideal `I^(k)`, orthogonality graph `G_⊥`, bottleneck-corridor analysis, `ω(G_⊥) = 4`. |
| [`geometry.py`](geometry.py) | Polyhedral geometry: Newton polytope, `conv(V(I))`, face lattice, normal fan, 1-skeleton. |
| [`visualise.py`](visualise.py) | Publication figures: HC graph, fibre structure, variety projections. |
| [`design_space.py`](design_space.py) | High-level design-space exploration utilities. |
| [`demo.py`](demo.py) | Interactive end-to-end walkthrough. |
| [`tests/`](tests/) | Pytest suite (ring construction, ideal counts, enumeration, Gröbner basis, encoder bridge). |

---

## Installation

The framework targets Python ≥ 3.10. The only hard dependency is SymPy
(for polynomial rings, Gröbner bases, and ideal arithmetic).

```bash
git clone <repository-url> AlgeClick
cd AlgeClick
pip install -r requirements.txt
```

Optional extras used by `visualise.py`, `statistics.py`, and `geometry.py`
(NumPy, matplotlib, networkx, scipy) can be installed as needed.

---

## Quick start

Run the interactive demo from the project root:

```bash
python3 demo.py
```

The demo walks through, in seven sections:

1. Building a minimal toy system (2 families × 4 handles).
2. Inspecting the three ideal layers (`J_bool`, `J_sel`, `K_compat`).
3. Enumerating `V(I) ∩ {0,1}^n`.
4. Feasibility queries via ideal membership.
5. The full ClickChem variety (6 families × 12 handles, 30 feasible triples).
6. Adjoining concrete linkers.
7. The Hilbert numerator of `R/I`.

### Programmatic use

```python
from ring import build_ring
from assembly import build_variety

families = ["SPAAC", "IEDDA"]
handles  = ["azide", "strained_alkyne", "tetrazine", "TCO"]
pairs = {
    "SPAAC": [("strained_alkyne", "azide"), ("azide", "strained_alkyne")],
    "IEDDA": [("TCO", "tetrazine"),          ("tetrazine", "TCO")],
}

R = build_ring(families, handles)
V = build_variety(R, pairs)

print(V.count())                # number of feasible triples
print(V.feasible_triples())     # explicit enumeration
print(V.is_feasible("SPAAC", "azide", "strained_alkyne"))   # True
print(V.is_feasible("SPAAC", "TCO",   "tetrazine"))         # False
```

### Full ClickChem variety

```python
from encode import from_clickchem_config

V = from_clickchem_config(include_linkers=False)
print(V.summary())                  # |V(I)| = 30, etc.
for fam, h1, h2 in V.feasible_triples():
    print(fam, h1, "+", h2)
```

If the parent project ships a `src/config.py` with `CLICK_FAMILY_REQUIREMENTS`,
the encoder reads it directly; otherwise it falls back to the defaults defined
in [encode.py](encode.py).

---

## Running the tests

```bash
pytest tests/
```

The suite covers ring construction, ideal-generator counts, point
enumeration, the Gröbner-basis computation on a small sub-problem, the
`is_feasible` oracle, and the encoder bridge end-to-end.

---

## Regenerating the figures

The publication figures (variety projections, Newton polytope, interaction
graph, orthogonality structure, growth / extension diagrams, selectivity
plots) are produced by [`visualise.py`](visualise.py) and
[`geometry.py`](geometry.py). They are intentionally excluded from version
control — run the scripts to regenerate them locally.

---

## Repository layout

```
AlgeClick/
├── __init__.py            # package docstring and version
├── ring.py                # polynomial ring + variable scheme
├── constraints.py         # ideal generators
├── assembly.py            # AssemblyVariety
├── encode.py              # ClickChem → algebra bridge
├── theory.py              # formal proofs
├── elimination.py         # elimination + diagnosticity
├── statistics.py          # algebraic statistics
├── multistep.py           # multi-step ideal + orthogonality
├── geometry.py            # polyhedral geometry
├── visualise.py           # publication figures
├── design_space.py        # design-space exploration
├── demo.py                # interactive walkthrough
├── tests/                 # pytest suite
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Citing

If you use AlgeClick in academic work, please cite the accompanying paper:

> Ribas Ripoll, V. *Algebraic Varieties and Ideal Theory in Combinatorial
> Reaction Network Design*. Submitted to SIAM Journal on Applied Algebraic
> Geometry (SIAGA).

**AMS subject classifications:** 13P25, 14M25, 62R01, 05E40.

**Keywords:** Boolean varieties, radical ideals, elimination ideals, toric
ideals, algebraic statistics, bioorthogonal chemistry, combinatorial assembly.

---

## Author

Vicent Ribas Ripoll

Contributions, issues, and pull requests are welcome.
