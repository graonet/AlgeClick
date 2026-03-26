#!/usr/bin/env python3
"""
demo.py — Interactive walkthrough of the algebraic assembly framework.

Run from the project root:

    python3 algebra/demo.py

Or import pieces in a REPL:

    >>> from algebra.encode import from_clickchem_config
    >>> V = from_clickchem_config()
    >>> V.feasible_triples()
"""

import sys, os

# ensure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ring import build_ring
from constraints import (
    boolean_generators, selection_generators,
    compatibility_generators, assembly_ideal_generators,
    J_bool, J_sel, K_compat,
)
from assembly import build_variety
from encode import (
    from_clickchem_config,
    DEFAULT_REQUIRED_PAIRS, DEFAULT_HANDLES, DEFAULT_FAMILIES,
)


def header(text):
    print(f"\n{'='*60}")
    print(f"  {text}")
    print(f"{'='*60}\n")


# ──────────────────────────────────────────────────────────────
# 1. Build a minimal toy system to see the algebra at work
# ──────────────────────────────────────────────────────────────

header("1. Toy system: 2 families × 4 handles")

MINI_FAMILIES = ["SPAAC", "IEDDA"]
MINI_HANDLES  = ["azide", "strained_alkyne", "tetrazine", "TCO"]
MINI_PAIRS = {
    "SPAAC": [("strained_alkyne", "azide"), ("azide", "strained_alkyne")],
    "IEDDA": [("TCO", "tetrazine"), ("tetrazine", "TCO")],
}

R = build_ring(MINI_FAMILIES, MINI_HANDLES)
print(f"Ring:       {R}")
print(f"Variables:  {R.scheme.n_vars}")
print(f"Partition:  {list(R.scheme.slot_partition().keys())}")

# Peek at the generators (SymPy PolyElement objects — real polynomials)
f_spaac = R.family_gen("SPAAC")
h_azide = R.h1_gen("azide")
print(f"\nf_SPAAC            = {f_spaac}")
print(f"h_azide            = {h_azide}")
print(f"f_SPAAC * h_azide  = {f_spaac * h_azide}")
print(f"f_SPAAC² − f_SPAAC = {f_spaac**2 - f_spaac}   (∈ J_bool)")


# ──────────────────────────────────────────────────────────────
# 2. Inspect the three ideal layers
# ──────────────────────────────────────────────────────────────

header("2. Ideal generators  I = J_bool + J_sel + K_compat")

n_bool  = len(J_bool(R))
n_sel   = len(J_sel(R))
n_compat = len(K_compat(R, MINI_PAIRS))
n_total = n_bool + n_sel + n_compat

print(f"J_bool  : {n_bool:>3} generators   (x² − x for each variable)")
print(f"J_sel   : {n_sel:>3} generators   (Σ = 1 per slot)")
print(f"K_compat: {n_compat:>3} generators   (forbidden family × handle products)")
print(f"Total   : {n_total:>3} generators")

# Show a few compatibility generators
print("\nSample K_compat generators (first 5):")
for g in K_compat(R, MINI_PAIRS)[:5]:
    print(f"  {g}")


# ──────────────────────────────────────────────────────────────
# 3. Enumerate the variety V(I) ∩ {0,1}^n
# ──────────────────────────────────────────────────────────────

header("3. Feasible assemblies (toy system)")

V = build_variety(R, MINI_PAIRS)
print(f"|V(I) ∩ {{0,1}}^{R.scheme.n_vars}| = {V.count()}\n")

for fam, h1, h2 in V.feasible_triples():
    print(f"  ({fam:>5},  {h1:>16} → {h2})")


# ──────────────────────────────────────────────────────────────
# 4. Feasibility oracle
# ──────────────────────────────────────────────────────────────

header("4. Feasibility checks (ideal membership)")

tests = [
    ("SPAAC", "azide", "strained_alkyne"),
    ("IEDDA", "tetrazine", "TCO"),
    ("SPAAC", "TCO", "tetrazine"),       # cross-family — should fail
    ("IEDDA", "azide", "strained_alkyne"), # wrong handles for IEDDA
]

for fam, h1, h2 in tests:
    ok = V.is_feasible(fam, h1, h2)
    mark = "✓" if ok else "✗"
    print(f"  {mark}  ({fam}, {h1}, {h2})")


# ──────────────────────────────────────────────────────────────
# 5. Full ClickChem system (6 families × 12 handles = 30 vars)
# ──────────────────────────────────────────────────────────────

header("5. Full ClickChem abstract assembly variety")

Vfull = from_clickchem_config(include_linkers=False)
print(Vfull.summary())

print("\nAll 18 feasible triples:\n")
for fam, h1, h2 in Vfull.feasible_triples():
    print(f"  {fam:<18}  {h1:>16} + {h2}")


# ──────────────────────────────────────────────────────────────
# 6. Adjoin concrete linkers
# ──────────────────────────────────────────────────────────────

header("6. Concrete linker extension")

linker_specs = [
    {"click_family": "SPAAC",
     "cap1_options": ["azide"],
     "cap2_options": ["strained_alkyne", "DBCO"]},
    {"click_family": "SPAAC",
     "cap1_options": ["strained_alkyne", "DBCO"],
     "cap2_options": ["azide"]},
    {"click_family": "IEDDA",
     "cap1_options": ["tetrazine"],
     "cap2_options": ["TCO"]},
    {"click_family": "Thiol-Maleimide",
     "cap1_options": ["thiol"],
     "cap2_options": ["maleimide"]},
]

R2 = build_ring(DEFAULT_FAMILIES, DEFAULT_HANDLES, linker_count=len(linker_specs))
V2 = build_variety(R2, DEFAULT_REQUIRED_PAIRS, linker_specs)

print(f"Ring with linkers: {R2.scheme.n_vars} variables ({R2.scheme.n_vars - 30} linker vars)")
print(f"Feasible (family, h1, h2, linker) 4-tuples: {V2.count()}\n")

# Decode the points to show which linker is selected
scheme = R2.scheme
for pt in V2.enumerate_points():
    fam = next(f for f in scheme.families if pt[str(scheme.family_syms[f])] == 1)
    h1  = next(h for h in scheme.handles  if pt[str(scheme.h1_syms[h])] == 1)
    h2  = next(h for h in scheme.handles  if pt[str(scheme.h2_syms[h])] == 1)
    lj  = next(i for i in range(scheme.linker_count) if pt[str(scheme.linker_syms[i])] == 1)
    print(f"  L{lj}: ({fam}, {h1} → {h2})")


# ──────────────────────────────────────────────────────────────
# 7. Hilbert numerator (degree structure)
# ──────────────────────────────────────────────────────────────

header("7. Hilbert numerator of R/I")

terms = V.hilbert_numerator_terms()
print(f"Toy system:  {terms}")
print(f"  → All feasible points live in degree {terms[0][0]} (= number of slots)")
print(f"  → dim_k(R/I)_d = {terms[0][1]}  for d = {terms[0][0]}")

terms_full = Vfull.hilbert_numerator_terms()
print(f"\nFull system: {terms_full}")
print(f"  → dim_k(R/I) = {terms_full[0][1]} = |V(I) ∩ {{0,1}}^30|")


print(f"\n{'='*60}")
print("  Done. The algebra module is at  algebra/")
print(f"{'='*60}\n")
