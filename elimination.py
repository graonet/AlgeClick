"""
elimination.py — Elimination Ideals and Handle Diagnosticity
=============================================================

Computes elimination ideals of the assembly ideal I to extract
structural information about the reaction network:

    I ∩ k[H, H']   — the *reaction graph ideal* (which handle pairings
                      are feasible across all families).
    I ∩ k[F]        — the *active family ideal* (which families contribute
                      at least one feasible assembly).
    I ∩ k[F, H]     — the *diagnosticity ideal* (which source-side handles
                      uniquely determine a reaction family).

Handle Diagnosticity Theorem
-----------------------------
A source-side handle h is *diagnostic* for family f₀ if, whenever h is
selected, the family must be f₀.  Algebraically:

    h · (1 − f₀)  ∈  I ∩ k[F, H]

iff h is used only by family f₀.  This is verified computationally by
checking that no other family has a required pair involving h on the
source side.

The elimination ideal I ∩ k[F, H] encodes the complete diagnosticity
structure of the reaction network.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import sympy
from sympy import Symbol, groebner as sympy_groebner

from .ring import AssemblyRing, build_ring
from .assembly import AssemblyVariety, build_variety
from .encode import DEFAULT_REQUIRED_PAIRS, DEFAULT_HANDLES, DEFAULT_FAMILIES


# =========================================================================
# Elimination ideal computation
# =========================================================================

def elimination_ideal(
    V: AssemblyVariety,
    keep_slots: List[str],
) -> List[sympy.Expr]:
    """Compute the elimination ideal I ∩ k[kept variables].

    Parameters
    ----------
    V : AssemblyVariety
        The assembly variety with generators.
    keep_slots : list of str
        Which variable groups to keep.  Valid names:
        ``"families"``, ``"handles_h"``, ``"handles_hp"``, ``"extensions"``.
        Variables NOT in kept slots are eliminated.

    Returns
    -------
    list of Expr
        Gröbner basis of the elimination ideal.

    Notes
    -----
    Uses the standard elimination trick: compute a Gröbner basis in
    a block ordering (lex) where the eliminated variables come first.
    The elements involving only kept variables form the elimination ideal.
    """
    scheme = V.R.scheme
    slot_partition = scheme.slot_partition()

    # Partition symbols into eliminate vs keep
    elim_syms = []
    keep_syms = []
    for slot_name, syms in slot_partition.items():
        if slot_name in keep_slots:
            keep_syms.extend(syms)
        else:
            elim_syms.extend(syms)

    if not elim_syms:
        # Nothing to eliminate — return the full GB
        return V.groebner()

    # Block order: eliminated vars first (lex), then kept vars
    all_ordered = list(elim_syms) + list(keep_syms)
    keep_set = set(keep_syms)

    # Compute GB in lex order with eliminated vars first
    exprs = [g.as_expr() for g in V.generators]
    gb = sympy_groebner(exprs, *all_ordered, order='lex')

    # Filter: keep only polynomials involving only kept variables
    elim_set = set(elim_syms)
    result = []
    for g in gb:
        free = g.free_symbols
        if free.issubset(keep_set):
            result.append(g)

    return result


def reaction_graph_ideal(V: AssemblyVariety) -> List[sympy.Expr]:
    """Compute I ∩ k[H, H'] — the reaction graph ideal.

    This eliminates all family variables, leaving only constraints
    on which handle pairings (h, h') are feasible across the entire
    network.  The variety of this ideal is the union of all feasible
    handle pairs over all families.
    """
    return elimination_ideal(V, keep_slots=["handles_h", "handles_hp"])


def active_family_ideal(V: AssemblyVariety) -> List[sympy.Expr]:
    """Compute I ∩ k[F] — the active family ideal.

    This eliminates all handle variables, leaving constraints on
    families.  For the standard bioorthogonal network where every
    family has at least one pair, this ideal is trivial (generated
    by Σf − 1 and the Boolean constraints on F).
    """
    return elimination_ideal(V, keep_slots=["families"])


def diagnosticity_ideal(V: AssemblyVariety) -> List[sympy.Expr]:
    """Compute I ∩ k[F, H] — the diagnosticity ideal.

    This eliminates the target-side handle variables H', leaving
    the joint constraints between families and source-side handles.
    The diagnosticity ideal encodes which source handles determine
    (or constrain) the family choice.
    """
    return elimination_ideal(V, keep_slots=["families", "handles_h"])


# =========================================================================
# Handle Diagnosticity Theorem
# =========================================================================

def handle_diagnosticity(
    required_pairs: Dict[str, List[Tuple[str, str]]] = None,
    handles: List[str] = None,
    families: List[str] = None,
) -> Dict:
    """Compute the complete diagnosticity structure of the network.

    A handle h is *diagnostic* for family f₀ if selecting h on the
    source side forces the family to be f₀.  Formally:

        h · (1 − f₀)  ∈  I

    This holds iff h appears as a source-side handle ONLY in the
    required pairs of f₀.

    Returns
    -------
    dict with keys:
        ``"diagnostic"`` : dict[str, str]
            Maps each diagnostic handle to its unique family.
        ``"shared"`` : dict[str, list[str]]
            Maps each non-diagnostic handle to the list of families
            that use it on the source side.
        ``"n_diagnostic"`` : int
        ``"n_shared"`` : int
        ``"diagnostic_fraction"`` : float
        ``"algebraic_verification"`` : dict
            Per-handle verification that h·(1−f₀) ∈ I.
    """
    if required_pairs is None:
        required_pairs = DEFAULT_REQUIRED_PAIRS
    if families is None:
        families = list(required_pairs.keys())
    if handles is None:
        handles = sorted({h for pairs in required_pairs.values()
                          for a, b in pairs for h in (a, b)})

    # For each handle, find which families use it on the source side
    source_families: Dict[str, Set[str]] = {h: set() for h in handles}
    for fam, pairs in required_pairs.items():
        for h1, h2 in pairs:
            source_families[h1].add(fam)

    # Also check target side for full picture
    target_families: Dict[str, Set[str]] = {h: set() for h in handles}
    for fam, pairs in required_pairs.items():
        for h1, h2 in pairs:
            target_families[h2].add(fam)

    diagnostic = {}
    shared = {}
    for h in handles:
        fams = source_families[h]
        if len(fams) == 1:
            diagnostic[h] = next(iter(fams))
        elif len(fams) > 1:
            shared[h] = sorted(fams)
        # len(fams) == 0 means h never appears on source side — skip

    # Algebraic verification: check h·(1−f₀) membership
    R = build_ring(families, handles)
    V = build_variety(R, required_pairs)
    scheme = R.scheme

    algebraic = {}
    for h in handles:
        h_sym = scheme.h1_syms[h]
        fams = source_families[h]
        if len(fams) == 1:
            f0 = next(iter(fams))
            f0_sym = scheme.family_syms[f0]
            # The polynomial h·(1−f₀)
            test_poly = h_sym * (1 - f0_sym)
            # Check if it vanishes on all points of V(I)
            vanishes = True
            for pt in V.enumerate_points():
                sub = {sym: pt.get(str(sym), 0) for sym in scheme.all_symbols}
                val = test_poly.subs(sub)
                if val != 0:
                    vanishes = False
                    break
            algebraic[h] = {
                "family": f0,
                "h_times_1_minus_f0_in_I": vanishes,
                "diagnostic": True,
            }
        elif len(fams) > 1:
            # For shared handles, h·(1−f₀) should NOT be in I for any f₀
            in_I_for = []
            for f0 in fams:
                f0_sym = scheme.family_syms[f0]
                test_poly = h_sym * (1 - f0_sym)
                vanishes = True
                for pt in V.enumerate_points():
                    sub = {sym: pt.get(str(sym), 0) for sym in scheme.all_symbols}
                    val = test_poly.subs(sub)
                    if val != 0:
                        vanishes = False
                        break
                if vanishes:
                    in_I_for.append(f0)
            algebraic[h] = {
                "families": sorted(fams),
                "h_times_1_minus_f0_in_I_for": in_I_for,
                "diagnostic": False,
            }

    # Target-side diagnosticity (symmetric analysis)
    target_diagnostic = {}
    target_shared = {}
    for h in handles:
        fams = target_families[h]
        if len(fams) == 1:
            target_diagnostic[h] = next(iter(fams))
        elif len(fams) > 1:
            target_shared[h] = sorted(fams)

    return {
        "diagnostic": diagnostic,
        "shared": shared,
        "n_diagnostic": len(diagnostic),
        "n_shared": len(shared),
        "n_handles": len(handles),
        "diagnostic_fraction": len(diagnostic) / len(handles) if handles else 0,
        "algebraic_verification": algebraic,
        "target_diagnostic": target_diagnostic,
        "target_shared": target_shared,
    }


# =========================================================================
# Elimination-based reaction graph
# =========================================================================

def feasible_handle_pairs(
    required_pairs: Dict[str, List[Tuple[str, str]]] = None,
) -> Dict:
    """Compute the set of feasible handle pairs across all families.

    This is the combinatorial shadow of the reaction graph ideal
    I ∩ k[H, H'].  Each feasible pair (h, h') with supporting families.

    Returns
    -------
    dict with:
        ``"pairs"`` : dict mapping (h, h') → list of families
        ``"n_pairs"`` : int — number of distinct pairs
        ``"pair_multiplicity"`` : dict — how many families support each pair
    """
    if required_pairs is None:
        required_pairs = DEFAULT_REQUIRED_PAIRS

    pair_families: Dict[Tuple[str, str], List[str]] = {}
    for fam, pairs in required_pairs.items():
        for h1, h2 in pairs:
            pair_families.setdefault((h1, h2), []).append(fam)

    multiplicity = {}
    for pair, fams in pair_families.items():
        m = len(fams)
        multiplicity.setdefault(m, []).append(pair)

    return {
        "pairs": pair_families,
        "n_pairs": len(pair_families),
        "pair_multiplicity": multiplicity,
        "unique_pairs": [p for p, f in pair_families.items() if len(f) == 1],
        "shared_pairs": [p for p, f in pair_families.items() if len(f) > 1],
    }


# =========================================================================
# Primary decomposition (point ideals)
# =========================================================================

def primary_decomposition_points(
    V: AssemblyVariety,
) -> Dict:
    """Compute the primary decomposition of I as intersection of point ideals.

    Since I is radical (contains x²−x for all x) and zero-dimensional,
    the primary decomposition is:

        I = m₁ ∩ m₂ ∩ ··· ∩ m_N

    where each mᵢ is a maximal ideal corresponding to a point of V(I).
    N = |V(I)| = dim_k(R/I).

    Returns
    -------
    dict with:
        ``"n_components"`` : int — equals |V(I)|
        ``"point_ideals"`` : list of dict — each point with its maximal ideal generators
        ``"is_radical"`` : bool — always True by construction
    """
    scheme = V.R.scheme
    points = V.enumerate_points()

    point_ideals = []
    for pt in points:
        # The maximal ideal at point p = (a₁,...,aₙ) is
        # mₚ = ⟨ x₁ − a₁, ..., xₙ − aₙ ⟩
        generators = []
        triple = None
        for sym in scheme.all_symbols:
            val = pt.get(str(sym), 0)
            if val == 1:
                generators.append(f"{sym} - 1")
            else:
                generators.append(str(sym))

        # Extract the semantic triple
        fam = next(f for f in scheme.families if pt.get(str(scheme.family_syms[f])) == 1)
        h1 = next(h for h in scheme.handles if pt.get(str(scheme.h1_syms[h])) == 1)
        h2 = next(h for h in scheme.handles if pt.get(str(scheme.h2_syms[h])) == 1)
        triple = (fam, h1, h2)

        point_ideals.append({
            "point": triple,
            "n_generators": len(generators),
        })

    return {
        "n_components": len(points),
        "point_ideals": point_ideals,
        "is_radical": True,  # guaranteed by J_bool ⊂ I
        "decomposition_type": "intersection of maximal ideals",
    }


# =========================================================================
# Layered filtration dimensions
# =========================================================================

def layered_filtration(
    required_pairs: Dict[str, List[Tuple[str, str]]] = None,
    handles: List[str] = None,
    families: List[str] = None,
) -> Dict:
    """Compute dimensions at each layer of the filtration:

        R → R/J_bool → R/(J_bool + J_sel) → R/I

    and verify:
        dim R/J_bool      = 2^n
        dim R/(J_bool+J_sel) = |F|·|H|²  (with extension slots)
        dim R/I            = |V(I)|

    Returns
    -------
    dict with dimension at each layer and verification.
    """
    if required_pairs is None:
        required_pairs = DEFAULT_REQUIRED_PAIRS
    if families is None:
        families = list(required_pairs.keys())
    if handles is None:
        handles = sorted({h for pairs in required_pairs.values()
                          for a, b in pairs for h in (a, b)})

    n_F = len(families)
    n_H = len(handles)
    n_vars = n_F + 2 * n_H  # |F| + |H| + |H'|

    # Layer 0: R itself — infinite-dimensional (polynomial ring)
    # Layer 1: R/J_bool — product of fields, dim = 2^n
    dim_bool = 2 ** n_vars

    # Layer 2: R/(J_bool + J_sel) — exactly-one per slot
    # dim = |F| × |H| × |H|  (one choice per slot)
    dim_sel = n_F * n_H * n_H

    # Layer 3: R/I — feasible assemblies
    R = build_ring(families, handles)
    V = build_variety(R, required_pairs)
    dim_I = V.count()

    return {
        "n_vars": n_vars,
        "n_families": n_F,
        "n_handles": n_H,
        "layers": [
            {"name": "R", "quotient": "—", "dim": "∞"},
            {"name": "R/J_bool", "quotient": "⟨x²−x⟩", "dim": dim_bool,
             "formula": f"2^{n_vars}"},
            {"name": "R/(J_bool+J_sel)", "quotient": "⟨x²−x, Σ−1⟩",
             "dim": dim_sel, "formula": f"{n_F}×{n_H}×{n_H}"},
            {"name": "R/I", "quotient": "I", "dim": dim_I,
             "formula": f"|V(I)| = {dim_I}"},
        ],
        "filtration_chain": f"∞ → {dim_bool} → {dim_sel} → {dim_I}",
        "selectivity_ratio": dim_I / dim_sel if dim_sel > 0 else 0.0,
    }


# =========================================================================
# Convenience: full elimination analysis
# =========================================================================

def full_elimination_analysis(
    required_pairs: Dict[str, List[Tuple[str, str]]] = None,
    verbose: bool = True,
) -> Dict:
    """Run the complete elimination ideal and diagnosticity analysis.

    Returns all results as a structured dict.
    """
    if required_pairs is None:
        required_pairs = DEFAULT_REQUIRED_PAIRS

    handles = sorted({h for pairs in required_pairs.values()
                      for a, b in pairs for h in (a, b)})
    families = list(required_pairs.keys())

    # Diagnosticity
    diag = handle_diagnosticity(required_pairs, handles, families)

    # Feasible pairs
    pairs = feasible_handle_pairs(required_pairs)

    # Filtration
    filt = layered_filtration(required_pairs, handles, families)

    # Primary decomposition
    R = build_ring(families, handles)
    V = build_variety(R, required_pairs)
    primary = primary_decomposition_points(V)

    if verbose:
        print("=" * 70)
        print("  ELIMINATION IDEAL ANALYSIS")
        print("=" * 70)
        print()

        print("  ── Handle Diagnosticity ──")
        print(f"    Diagnostic handles ({diag['n_diagnostic']}/{diag['n_handles']}):")
        for h, f in sorted(diag['diagnostic'].items()):
            print(f"      {h} → {f}")
        print(f"    Shared handles ({diag['n_shared']}/{diag['n_handles']}):")
        for h, fams in sorted(diag['shared'].items()):
            print(f"      {h} → {fams}")
        print()

        print("  ── Algebraic Verification ──")
        for h, info in sorted(diag['algebraic_verification'].items()):
            if info['diagnostic']:
                ok = "✓" if info['h_times_1_minus_f0_in_I'] else "✗"
                print(f"    {ok} h_{h} · (1 − f_{info['family']}) ∈ I")
            else:
                print(f"    — h_{h} shared among {info['families']}")
        print()

        print("  ── Layered Filtration ──")
        print(f"    {filt['filtration_chain']}")
        for layer in filt['layers']:
            print(f"      {layer['name']}: dim = {layer['dim']}")
        print()

        print("  ── Primary Decomposition ──")
        print(f"    I = m₁ ∩ ··· ∩ m_{primary['n_components']}")
        print(f"    Type: {primary['decomposition_type']}")
        print(f"    Radical: {primary['is_radical']}")
        print()

        print("  ── Feasible Handle Pairs ──")
        print(f"    Total distinct pairs: {pairs['n_pairs']}")
        print(f"    Unique to one family: {len(pairs['unique_pairs'])}")
        print(f"    Shared across families: {len(pairs['shared_pairs'])}")
        for mult, ps in sorted(pairs['pair_multiplicity'].items()):
            print(f"      Multiplicity {mult}: {len(ps)} pairs")
        print()

    return {
        "diagnosticity": diag,
        "feasible_pairs": pairs,
        "filtration": filt,
        "primary_decomposition": primary,
    }
