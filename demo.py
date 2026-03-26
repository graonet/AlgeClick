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
import sympy
from sympy import solve

# ensure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algebra.ring import build_ring
from algebra.constraints import (
    boolean_generators, selection_generators,
    compatibility_generators, assembly_ideal_generators,
    J_bool, J_sel, K_compat,
)
from algebra.assembly import build_variety
from algebra.encode import (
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

header("1. Toy system: 2 families x 4 handles")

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

# Peek at polynomial arithmetic
f_spaac = R.family_gen("SPAAC")
h_azide = R.h1_gen("azide")
print(f"\nf_SPAAC            = {f_spaac}")
print(f"h_azide            = {h_azide}")
print(f"f_SPAAC * h_azide  = {f_spaac * h_azide}")
print(f"f_SPAAC^2 - f_SPAAC = {f_spaac**2 - f_spaac}   (in J_bool)")


# ──────────────────────────────────────────────────────────────
# 2. Inspect the three ideal layers
# ──────────────────────────────────────────────────────────────

header("2. Ideal generators  I = J_bool + J_sel + K_compat")

n_bool  = len(J_bool(R))
n_sel   = len(J_sel(R))
n_compat = len(K_compat(R, MINI_PAIRS))
n_total = n_bool + n_sel + n_compat

print(f"J_bool  : {n_bool:>3} generators   (x^2 - x for each variable)")
print(f"J_sel   : {n_sel:>3} generators   (sum = 1 per slot)")
print(f"K_compat: {n_compat:>3} generators   (forbidden family x handle products)")
print(f"Total   : {n_total:>3} generators")

print("\nSample K_compat generators (first 5):")
for g in K_compat(R, MINI_PAIRS)[:5]:
    print(f"  {g}")


# ──────────────────────────────────────────────────────────────
# 3. Enumerate the variety V(I) ∩ {0,1}^n
# ──────────────────────────────────────────────────────────────

header("3. Feasible assemblies (toy system)")

V = build_variety(R, MINI_PAIRS)
print(f"|V(I) cap {{0,1}}^{R.scheme.n_vars}| = {V.count()}\n")

for fam, h1, h2 in V.feasible_triples():
    print(f"  ({fam:>5},  {h1:>16} -> {h2})")


# ──────────────────────────────────────────────────────────────
# 4. Groebner basis + Shape Lemma (the algebraic core)
# ──────────────────────────────────────────────────────────────

header("4. Groebner basis — Shape Lemma")

gb = V.groebner()
print(f"Reduced GB: {len(gb)} elements (from {V.n_generators} generators)\n")
for i, g in enumerate(gb):
    print(f"  g[{i:2d}] = {g}")

print("\nBack-substitution: solve(GB) recovers V(I)...")
syms = list(R.scheme.all_symbols)
solutions = solve(gb, syms, dict=True)
print(f"Points recovered: {len(solutions)}")
for sol in solutions:
    names = {str(k): int(v) for k, v in sol.items()}
    fam = next(f for f in MINI_FAMILIES if names.get(f'f_{f}') == 1)
    h1 = next(h for h in MINI_HANDLES if names.get(f'h_{h}') == 1)
    h2 = next(h for h in MINI_HANDLES if names.get(f'hp_{h}') == 1)
    print(f"  ({fam}, {h1} -> {h2})")


# ──────────────────────────────────────────────────────────────
# 5. Feasibility oracle
# ──────────────────────────────────────────────────────────────

header("5. Feasibility checks (ideal membership)")

tests = [
    ("SPAAC", "azide", "strained_alkyne"),
    ("IEDDA", "tetrazine", "TCO"),
    ("SPAAC", "TCO", "tetrazine"),        # cross-family — fails
    ("IEDDA", "azide", "strained_alkyne"), # wrong handles for IEDDA
]

for fam, h1, h2 in tests:
    ok = V.is_feasible(fam, h1, h2)
    mark = "+" if ok else "-"
    print(f"  [{mark}]  ({fam}, {h1}, {h2})")


# ──────────────────────────────────────────────────────────────
# 6. Full ClickChem system (6 families x 12 handles = 30 vars)
# ──────────────────────────────────────────────────────────────

header("6. Full ClickChem abstract assembly variety")

Vfull = from_clickchem_config(include_linkers=False)
print(Vfull.summary())

print("\nAll 18 feasible triples:\n")
for fam, h1, h2 in Vfull.feasible_triples():
    print(f"  {fam:<18}  {h1:>16} + {h2}")


# ──────────────────────────────────────────────────────────────
# 7. Family-stratified Groebner (scales to full system)
# ──────────────────────────────────────────────────────────────

header("7. Family-stratified Groebner basis")

print("Computing per-family GB (24 vars each, not 30)...\n")
family_gbs = Vfull.groebner_by_family()
for fam, gb_elems in family_gbs.items():
    # Count points: solve this fibre
    n_pts = len([p for p in Vfull.feasible_triples() if p[0] == fam])
    print(f"  {fam:<18}  GB: {len(gb_elems):>2} elements,  {n_pts} assemblies")


# ──────────────────────────────────────────────────────────────
# 8. Weighted Hilbert series (optimality)
# ──────────────────────────────────────────────────────────────

header("8. Weighted Hilbert series")

# Use the actual viability priors from ClickChem
FAMILY_WEIGHTS = {
    "IEDDA": 1.00,
    "SPAAC": 0.90,
    "Oxime": 0.60,
    "Thiol-Maleimide": 0.60,
    "CuAAC": 0.25,
    "Hydrazone": 0.50,
}

whs = Vfull.weighted_hilbert_series(FAMILY_WEIGHTS)
print(f"Total weighted measure: {whs['total']:.2f}")
print(f"\nPer-family contributions:")
for fam, w in sorted(whs['by_family'].items(), key=lambda x: -x[1]):
    print(f"  {fam:<18}  {w:.2f}")

best_triple, best_w = whs['argmax']
print(f"\nArgmax: {best_triple} with weight {best_w:.2f}")


# ──────────────────────────────────────────────────────────────
# 9. Policy presets as ideal restrictions
# ──────────────────────────────────────────────────────────────

header("9. Policy presets (ideal quotients)")

comparison = Vfull.compare_presets(["ADC", "PDC", "Marker", "LNP"])

print("Feasible assemblies per preset:")
for preset, count in comparison["counts"].items():
    print(f"  {preset:<8} {count:>2} assemblies")

print("\nExclusive assemblies (in A but not in B):")
for preset, excl in comparison["exclusive_to"].items():
    for key, triples in excl.items():
        other = key.replace("not_in_", "")
        families = set(t[0] for t in triples)
        print(f"  {preset} \\ {other}: {len(triples)} assemblies ({', '.join(families)})")


# ──────────────────────────────────────────────────────────────
# 10. Concrete linkers
# ──────────────────────────────────────────────────────────────

header("10. Concrete linker extension")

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
print(f"Feasible 4-tuples: {V2.count()}\n")

scheme = R2.scheme
for pt in V2.enumerate_points():
    fam = next(f for f in scheme.families if pt[str(scheme.family_syms[f])] == 1)
    h1  = next(h for h in scheme.handles  if pt[str(scheme.h1_syms[h])] == 1)
    h2  = next(h for h in scheme.handles  if pt[str(scheme.h2_syms[h])] == 1)
    lj  = next(i for i in range(scheme.linker_count) if pt[str(scheme.linker_syms[i])] == 1)
    print(f"  L{lj}: ({fam}, {h1} -> {h2})")


# ──────────────────────────────────────────────────────────────

print(f"\n{'='*60}")
print("  Done. The algebra module is at  algebra/")
print(f"{'='*60}\n")
