"""
constraints.py — Ideal Generators for the Assembly Problem
==========================================================

Constructs the three ideals whose sum defines the feasible assembly variety:

    I = J_bool + J_sel + K_compat

where

    J_bool   = ⟨ x² − x  :  x ∈ generators ⟩
                Boolean (idempotent) constraints — every variable is 0 or 1.

    J_sel    = ⟨ Σ f_i − 1,  Σ h_j − 1,  Σ h'_j − 1 ⟩
                Exactly‑one‑per‑slot selection constraints.

    K_compat = ⟨ f_i · h_a · h'_b  :  (a, b) ∉ RequiredPairs(i) ⟩
                Chemical compatibility — forbid handle pairs that family i
                cannot catalyse.

Optional extensions (for application‑specific refinement):

    K_ext  = ⟨ l_j · h_a     : a ∉ S₁(j),
               l_j · h'_b    : b ∉ S₂(j),
               l_j · f_i     : family(j) ≠ i ⟩
               Extension‑variable compatibility constraints.

Theory
------
V(J_bool) = {0,1}^n  (the Boolean hypercube).
V(J_bool + J_sel) selects exactly the indicator vectors with one 1 per slot.
Adding K_compat carves out the chemically infeasible points.

The quotient  R / I  is a finite‑dimensional k‑vector space whose dimension
equals |V(I)|, the number of feasible assemblies.  The Gröbner basis of I
(in lex order) gives a *shape lemma* that directly enumerates the points.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set, Tuple

from .ring import AssemblyRing


# ---------------------------------------------------------------------------
# Type alias for readability
# ---------------------------------------------------------------------------
Poly = object  # SymPy PolyElement


# ---------------------------------------------------------------------------
# J_bool: Boolean (idempotent) constraints
# ---------------------------------------------------------------------------

def boolean_generators(R: AssemblyRing) -> List[Poly]:
    """Return  { x² − x  :  x ∈ generators of R }.

    These ensure V(J_bool) ⊆ {0,1}^n.
    """
    return [g**2 - g for g in R.gens]


# ---------------------------------------------------------------------------
# J_sel: exactly‑one‑per‑slot
# ---------------------------------------------------------------------------

def selection_generators(R: AssemblyRing) -> List[Poly]:
    """Return  { Σ slot − 1 }  for each slot (families, h, h', [extensions]).

    Together with the Boolean generators, these restrict to indicator
    vectors with exactly one 1 in each slot.
    """
    scheme = R.scheme
    gens: List[Poly] = []

    # families
    f_sum = sum(R.family_gen(f) for f in scheme.families) - R.one
    gens.append(f_sum)

    # handle slot 1 (source side)
    h1_sum = sum(R.h1_gen(h) for h in scheme.handles) - R.one
    gens.append(h1_sum)

    # handle slot 2 (target side)
    h2_sum = sum(R.h2_gen(h) for h in scheme.handles) - R.one
    gens.append(h2_sum)

    # extension variables (if present): exactly one
    if scheme.extension_count > 0:
        l_sum = sum(R.extension_gen(i) for i in range(scheme.extension_count)) - R.one
        gens.append(l_sum)

    return gens


# ---------------------------------------------------------------------------
# K_compat: chemical compatibility
# ---------------------------------------------------------------------------

def compatibility_generators(
    R: AssemblyRing,
    required_pairs: Dict[str, List[Tuple[str, str]]],
) -> List[Poly]:
    """Return incompatibility generators for every family.

    Parameters
    ----------
    required_pairs : dict
        Maps each family name to a list of allowed (handle1, handle2) pairs.
        Example::

            {"SPAAC": [("strained_alkyne", "azide"), ("azide", "strained_alkyne")],
             "CuAAC": [("alkyne", "azide"), ("azide", "alkyne")],
             ...}

    Returns
    -------
    list[Poly]
        Generators  f_i · h_a · h'_b  for every family i and every
        handle pair (a, b) that is *not* in ``required_pairs[i]``.

    Notes
    -----
    The number of generators is  |F| · |H|² − Σ_i |Pairs(i)|.
    For a system with 6 families and 11 handles this is ≈ 720 − ~20 = ~700
    generators — modest for Gröbner‑basis computation.
    """
    scheme = R.scheme
    families = scheme.families
    handles = scheme.handles

    # pre‑build allowed sets for fast lookup
    allowed: Dict[str, Set[Tuple[str, str]]] = {}
    for fam, pairs in required_pairs.items():
        allowed[fam] = set(pairs)

    gens: List[Poly] = []
    for fam in families:
        fi = R.family_gen(fam)
        fam_allowed = allowed.get(fam, set())
        for a in handles:
            ha = R.h1_gen(a)
            for b in handles:
                if (a, b) not in fam_allowed:
                    hpb = R.h2_gen(b)
                    gens.append(fi * ha * hpb)

    return gens


# ---------------------------------------------------------------------------
# K_ext: extension‑variable compatibility (optional)
# ---------------------------------------------------------------------------

def extension_compatibility_generators(
    R: AssemblyRing,
    extension_specs: Sequence[Dict],
) -> List[Poly]:
    """Generators enforcing extension → (family, h, h') consistency.

    Parameters
    ----------
    extension_specs : sequence of dict
        Each dict must have keys:
        - ``"cap1_options"`` : list[str]  — allowed source‑side handles.
        - ``"cap2_options"`` : list[str]  — allowed target‑side handles.
        - ``"click_family"`` : str        — the extension's reaction family.

    Returns
    -------
    list[Poly]
        Three kinds of generators per extension j:
        -  l_j · h_a      for a ∉ cap1_options(j)
        -  l_j · h'_b     for b ∉ cap2_options(j)
        -  l_j · f_i      for i ≠ click_family(j)
    """
    scheme = R.scheme
    gens: List[Poly] = []

    for j, spec in enumerate(extension_specs):
        lj = R.extension_gen(j)
        cap1 = set(spec["cap1_options"])
        cap2 = set(spec["cap2_options"])
        fam = spec["click_family"]

        # cap1 incompatibility
        for h in scheme.handles:
            if h not in cap1:
                gens.append(lj * R.h1_gen(h))

        # cap2 incompatibility
        for h in scheme.handles:
            if h not in cap2:
                gens.append(lj * R.h2_gen(h))

        # family incompatibility
        for f in scheme.families:
            if f != fam:
                gens.append(lj * R.family_gen(f))

    return gens


# ---------------------------------------------------------------------------
# Full assembly ideal
# ---------------------------------------------------------------------------

def assembly_ideal_generators(
    R: AssemblyRing,
    required_pairs: Dict[str, List[Tuple[str, str]]],
    extension_specs: Optional[Sequence[Dict]] = None,
) -> List[Poly]:
    """Return all generators of the assembly ideal  I = J_bool + J_sel + K_compat [+ K_ext].

    This is the main entry point: pass the result to a Gröbner‑basis
    computation or directly to ``assembly.AssemblyVariety``.
    """
    gens: List[Poly] = []
    gens.extend(boolean_generators(R))
    gens.extend(selection_generators(R))
    gens.extend(compatibility_generators(R, required_pairs))
    if extension_specs is not None and R.scheme.extension_count > 0:
        gens.extend(extension_compatibility_generators(R, extension_specs))
    return gens


# backward‑compatible alias
linker_compatibility_generators = extension_compatibility_generators


# ---------------------------------------------------------------------------
# Individual ideal accessors (for paper / analysis purposes)
# ---------------------------------------------------------------------------

def J_bool(R: AssemblyRing) -> List[Poly]:
    """The Boolean ideal generators."""
    return boolean_generators(R)

def J_sel(R: AssemblyRing) -> List[Poly]:
    """The selection ideal generators."""
    return selection_generators(R)

def K_compat(
    R: AssemblyRing,
    required_pairs: Dict[str, List[Tuple[str, str]]],
) -> List[Poly]:
    """The compatibility ideal generators."""
    return compatibility_generators(R, required_pairs)
