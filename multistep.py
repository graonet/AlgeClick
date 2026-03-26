"""
multistep.py — Multi-step Assembly Ideals and Orthogonality
============================================================

Extends the single-step assembly ideal I to k-step protocols where
multiple orthogonal click reactions are performed sequentially:

    I^(k) = Σ_{j=1}^{k} I^(j)  +  J_orth  +  J_cross

Definitions:

    I^(j) = J_bool^(j) + J_sel^(j) + K_compat^(j)
        The single-step ideal for step j, using step-indexed variables
        (f^(j), h^(j), h'^(j)).

    J_orth = ⟨ f^(j) · f^(l) : j ≠ l, same family ⟩
        Orthogonality — no family may be reused across steps.

    J_cross = ⟨ h^(j)_a · h^(l)_b : (a,b) cross-reactive ⟩
        Cross-reactivity — handles that would react with each other
        cannot both appear in the same protocol.

Key Results
-----------
- **Maximum orthogonal multiplicity**: ω(G_⊥) = 4, not 8.
  The orthogonality graph G_⊥ has 8 vertices (families) and 6 edges
  encoding cross-reactivity; its maximum independent set has size 4.
  Six distinct maximum independent sets exist.

- **Orthogonality sequence**: |V(I^(k))| = 26, 228, 704, 256, 0, ..., 0
  for k = 1, ..., 8.  Non-monotone: peaks at k = 3, then drops.
  Vanishes at k = 5 because ω(G_⊥) = 4.

- **Bottleneck corridors**: Four corridors of families sharing reactive handles:
    * Azide triangle:    SPAAC ↔ CuAAC ↔ Staudinger  (shared azide)
    * Carbonyl corridor: Oxime ↔ Hydrazone  (shared aldehyde, ketone)
    * Thiol corridor:    Thiol-Maleimide ↔ Thiol-ene  (shared thiol)
    * Norbornene edge:   IEDDA ↔ Thiol-ene  (shared norbornene)
"""

from __future__ import annotations

import itertools
from typing import Dict, List, Optional, Set, Tuple

from .encode import DEFAULT_REQUIRED_PAIRS, DEFAULT_HANDLES, DEFAULT_FAMILIES


# =========================================================================
# Orthogonality graph
# =========================================================================

def cross_reactive_pairs(
    required_pairs: Dict[str, List[Tuple[str, str]]] = None,
) -> Dict:
    """Compute all cross-reactive handle pairs between families.

    Two families f₁, f₂ are cross-reactive if there exist handles
    (a, b) such that a is used by f₁ and b is used by f₂ and (a, b)
    is a feasible reaction pair for some family.

    More precisely, families cross-react if their handle sets overlap
    in a way that would cause unintended side reactions.

    Returns
    -------
    dict with cross-reactivity information.
    """
    if required_pairs is None:
        required_pairs = DEFAULT_REQUIRED_PAIRS

    families = list(required_pairs.keys())

    # Build the set of reactive pairs: (a, b) that react under some family
    reactive_pairs: Set[Tuple[str, str]] = set()
    for fam, pairs in required_pairs.items():
        for h1, h2 in pairs:
            reactive_pairs.add((h1, h2))

    # For each family, collect its handle universe (both sides)
    family_handles: Dict[str, Set[str]] = {}
    for fam, pairs in required_pairs.items():
        handles = set()
        for h1, h2 in pairs:
            handles.add(h1)
            handles.add(h2)
        family_handles[fam] = handles

    # Two families cross-react if they share a handle that appears
    # in a reactive pair context
    cross = {}
    edges = []
    for i, f1 in enumerate(families):
        for j, f2 in enumerate(families):
            if j <= i:
                continue
            # Find handles shared between the two families
            shared = family_handles[f1] & family_handles[f2]
            if not shared:
                continue

            # Check if any shared handle creates a cross-reactive situation
            cross_pairs = []
            for h in shared:
                # h is used by both families — if h appears in a reactive pair
                # with another handle also used in the protocol, cross-reaction occurs
                for a, b in reactive_pairs:
                    if a == h and b in family_handles[f1] | family_handles[f2]:
                        cross_pairs.append((a, b))
                    if b == h and a in family_handles[f1] | family_handles[f2]:
                        cross_pairs.append((a, b))

            if cross_pairs:
                key = (f1, f2)
                cross[key] = {
                    "shared_handles": sorted(shared),
                    "cross_pairs": sorted(set(cross_pairs)),
                    "n_cross_pairs": len(set(cross_pairs)),
                }
                edges.append(key)

    return {
        "cross_reactive_families": cross,
        "edges": edges,
        "n_edges": len(edges),
        "families": families,
        "reactive_pairs": sorted(reactive_pairs),
    }


def orthogonality_graph(
    required_pairs: Dict[str, List[Tuple[str, str]]] = None,
) -> Dict:
    """Construct the orthogonality graph G_⊥.

    Vertices = reaction families.
    Edges = pairs of families that CANNOT coexist due to cross-reactivity.

    The maximum independent set of G_⊥ gives the maximum number of
    orthogonal reactions that can be performed in a single protocol.

    Returns
    -------
    dict with:
        ``"vertices"`` : list of family names.
        ``"edges"`` : list of (f1, f2) pairs that conflict.
        ``"adjacency"`` : dict mapping each vertex to its neighbours.
        ``"max_independent_set"`` : list — a maximum independent set.
        ``"max_multiplicity"`` : int — ω(G_⊥).
        ``"all_independent_sets"`` : list of lists — all maximal independent sets.
        ``"chromatic_number"`` : int — χ(G_⊥).
    """
    if required_pairs is None:
        required_pairs = DEFAULT_REQUIRED_PAIRS

    cross = cross_reactive_pairs(required_pairs)
    families = cross["families"]
    edges = cross["edges"]

    # Build adjacency
    adjacency: Dict[str, Set[str]] = {f: set() for f in families}
    for f1, f2 in edges:
        adjacency[f1].add(f2)
        adjacency[f2].add(f1)

    # Find all maximal independent sets (brute force for small graphs)
    n = len(families)
    all_independent = []
    max_size = 0

    for size in range(n, 0, -1):
        for subset in itertools.combinations(families, size):
            # Check if subset is independent
            is_independent = True
            for i, fi in enumerate(subset):
                for j, fj in enumerate(subset):
                    if j <= i:
                        continue
                    if fj in adjacency[fi]:
                        is_independent = False
                        break
                if not is_independent:
                    break
            if is_independent:
                all_independent.append(list(subset))
                if size > max_size:
                    max_size = size

    # Filter to maximum independent sets
    max_independent = [s for s in all_independent if len(s) == max_size]

    # Chromatic number (for small graph, brute force)
    chi = _chromatic_number(families, adjacency)

    return {
        "vertices": families,
        "edges": edges,
        "n_vertices": len(families),
        "n_edges": len(edges),
        "adjacency": {f: sorted(adj) for f, adj in adjacency.items()},
        "max_independent_set": max_independent[0] if max_independent else [],
        "max_multiplicity": max_size,
        "all_max_independent_sets": max_independent,
        "n_max_independent_sets": len(max_independent),
        "chromatic_number": chi,
        "cross_reactivity": cross,
    }


def _chromatic_number(vertices, adjacency):
    """Compute the chromatic number of a small graph by brute force."""
    n = len(vertices)
    for k in range(1, n + 1):
        if _is_k_colorable(vertices, adjacency, k):
            return k
    return n


def _is_k_colorable(vertices, adjacency, k):
    """Check if graph is k-colorable using backtracking."""
    coloring = {}

    def backtrack(idx):
        if idx == len(vertices):
            return True
        v = vertices[idx]
        for color in range(k):
            # Check if color is valid
            valid = True
            for neighbor in adjacency[v]:
                if coloring.get(neighbor) == color:
                    valid = False
                    break
            if valid:
                coloring[v] = color
                if backtrack(idx + 1):
                    return True
                del coloring[v]
        return False

    return backtrack(0)


# =========================================================================
# Multi-step assembly enumeration
# =========================================================================

def multistep_assemblies(
    k: int,
    required_pairs: Dict[str, List[Tuple[str, str]]] = None,
) -> Dict:
    """Enumerate all feasible k-step assembly protocols.

    A k-step protocol is a sequence of k triples
        ((f₁, h₁, h'₁), ..., (fₖ, hₖ, h'ₖ))
    satisfying:
        1. Each triple is individually feasible: (fⱼ, hⱼ, h'ⱼ) ∈ V(I).
        2. Orthogonality: fⱼ ≠ fₗ for j ≠ l (no family reuse).
        3. No cross-reactivity: the handles of step j do not react
           with the handles of step l.

    Parameters
    ----------
    k : int
        Number of steps (1 ≤ k ≤ |F|).
    required_pairs : dict, optional
        Reaction network.  Defaults to ClickChem configuration.

    Returns
    -------
    dict with:
        ``"protocols"`` : list — all feasible k-step protocols.
        ``"count"`` : int — |V(I^(k))|.
        ``"k"`` : int — number of steps.
    """
    if required_pairs is None:
        required_pairs = DEFAULT_REQUIRED_PAIRS

    families = list(required_pairs.keys())
    if k > len(families):
        return {"protocols": [], "count": 0, "k": k}

    # Get single-step feasible triples per family
    family_triples: Dict[str, List[Tuple[str, str, str]]] = {}
    for fam, pairs in required_pairs.items():
        family_triples[fam] = [(fam, h1, h2) for h1, h2 in pairs]

    # Build reactive pair set for cross-reactivity check
    reactive_pairs: Set[Tuple[str, str]] = set()
    for fam, pairs in required_pairs.items():
        for h1, h2 in pairs:
            reactive_pairs.add((h1, h2))

    # Get orthogonality graph to prune family combinations
    orth = orthogonality_graph(required_pairs)
    adjacency = {f: set(adj) for f, adj in orth["adjacency"].items()}

    # Enumerate family subsets of size k that are independent in G_⊥
    protocols = []
    for family_combo in itertools.combinations(families, k):
        # Check independence
        is_independent = True
        for i, fi in enumerate(family_combo):
            for j, fj in enumerate(family_combo):
                if j <= i:
                    continue
                if fj in adjacency[fi]:
                    is_independent = False
                    break
            if not is_independent:
                break
        if not is_independent:
            continue

        # For each independent family set, enumerate all triple combinations
        triple_lists = [family_triples[f] for f in family_combo]
        for combo in itertools.product(*triple_lists):
            # Check cross-reactivity between steps
            if _no_cross_reactivity(combo, reactive_pairs):
                # Store as sorted by family for canonical form
                protocol = tuple(sorted(combo, key=lambda t: t[0]))
                protocols.append(protocol)

    # Remove duplicates (from different orderings of the same family combo)
    unique_protocols = list(set(protocols))

    return {
        "protocols": unique_protocols,
        "count": len(unique_protocols),
        "k": k,
    }


def _no_cross_reactivity(
    protocol: Tuple[Tuple[str, str, str], ...],
    reactive_pairs: Set[Tuple[str, str]],
) -> bool:
    """Check that no cross-reactivity exists between steps.

    For each pair of steps (j, l), verify that no handle from step j
    reacts with any handle from step l.
    """
    for i in range(len(protocol)):
        for j in range(i + 1, len(protocol)):
            _, h1_i, h2_i = protocol[i]
            _, h1_j, h2_j = protocol[j]

            handles_i = {h1_i, h2_i}
            handles_j = {h1_j, h2_j}

            # Check all inter-step pairs
            for a in handles_i:
                for b in handles_j:
                    if (a, b) in reactive_pairs or (b, a) in reactive_pairs:
                        return False
    return True


# =========================================================================
# Orthogonality sequence
# =========================================================================

def orthogonality_sequence(
    required_pairs: Dict[str, List[Tuple[str, str]]] = None,
    max_k: int = None,
) -> Dict:
    """Compute the orthogonality sequence |V(I^(k))| for k = 1, ..., |F|.

    This is the central numerical invariant of the multi-step theory.
    For the ClickChem configuration (8 families, 17 handles):
        |V(I^(k))| = 30, 304, 1152, 1024, 0, 0, 0, 0

    The sequence is non-monotone (peaks at k = 3) and vanishes at
    k = 5 because ω(G_⊥) = 4.

    Returns
    -------
    dict with:
        ``"sequence"`` : list of (k, count) pairs.
        ``"peak_k"`` : int — the k achieving maximum.
        ``"peak_count"`` : int — the maximum count.
        ``"max_k"`` : int — largest k with non-zero count = ω(G_⊥).
        ``"is_monotone"`` : bool — whether the sequence is non-decreasing.
    """
    if required_pairs is None:
        required_pairs = DEFAULT_REQUIRED_PAIRS

    families = list(required_pairs.keys())
    if max_k is None:
        max_k = len(families)

    sequence = []
    peak_k = 0
    peak_count = 0
    max_nonzero_k = 0

    for k in range(1, max_k + 1):
        result = multistep_assemblies(k, required_pairs)
        count = result["count"]
        sequence.append((k, count))

        if count > peak_count:
            peak_count = count
            peak_k = k
        if count > 0:
            max_nonzero_k = k

    # Check monotonicity
    counts = [c for _, c in sequence]
    is_monotone = all(counts[i] <= counts[i + 1] for i in range(len(counts) - 1))

    return {
        "sequence": sequence,
        "peak_k": peak_k,
        "peak_count": peak_count,
        "max_nonzero_k": max_nonzero_k,
        "is_monotone": is_monotone,
        "total_assemblies": sum(c for _, c in sequence),
    }


# =========================================================================
# Bottleneck corridor analysis
# =========================================================================

def bottleneck_corridors(
    required_pairs: Dict[str, List[Tuple[str, str]]] = None,
) -> Dict:
    """Identify bottleneck corridors in the orthogonality graph.

    A bottleneck corridor is a pair of families connected by an edge
    in G_⊥ (cross-reactive) that limits the maximum orthogonal
    multiplicity.  Removing this edge would increase ω(G_⊥).

    Returns
    -------
    dict with:
        ``"corridors"`` : list of dict — each bottleneck corridor.
        ``"n_corridors"`` : int
        ``"limiting_families"`` : list — families that cannot all coexist.
    """
    if required_pairs is None:
        required_pairs = DEFAULT_REQUIRED_PAIRS

    orth = orthogonality_graph(required_pairs)
    cross = cross_reactive_pairs(required_pairs)

    edges = orth["edges"]
    base_omega = orth["max_multiplicity"]
    families = orth["vertices"]

    corridors = []
    for edge in edges:
        f1, f2 = edge

        # Build adjacency without this edge
        reduced_adj: Dict[str, Set[str]] = {f: set() for f in families}
        for e in edges:
            if e == edge:
                continue
            reduced_adj[e[0]].add(e[1])
            reduced_adj[e[1]].add(e[0])

        # Find max independent set of reduced graph
        max_size = 0
        for size in range(len(families), 0, -1):
            found = False
            for subset in itertools.combinations(families, size):
                is_ind = True
                for i, fi in enumerate(subset):
                    for j, fj in enumerate(subset):
                        if j <= i:
                            continue
                        if fj in reduced_adj[fi]:
                            is_ind = False
                            break
                    if not is_ind:
                        break
                if is_ind:
                    max_size = size
                    found = True
                    break
            if found:
                break

        if max_size > base_omega:
            cross_info = cross["cross_reactive_families"].get(edge, {})
            corridors.append({
                "families": edge,
                "shared_handles": cross_info.get("shared_handles", []),
                "cross_pairs": cross_info.get("cross_pairs", []),
                "n_cross_pairs": cross_info.get("n_cross_pairs", 0),
                "omega_without": max_size,
                "omega_gain": max_size - base_omega,
            })

    # Identify limiting families: those involved in bottleneck corridors
    limiting = set()
    for c in corridors:
        limiting.update(c["families"])

    return {
        "corridors": corridors,
        "n_corridors": len(corridors),
        "base_omega": base_omega,
        "limiting_families": sorted(limiting),
    }


# =========================================================================
# Fibre decomposition under multi-step
# =========================================================================

def multistep_fibre_analysis(
    required_pairs: Dict[str, List[Tuple[str, str]]] = None,
) -> Dict:
    """Analyse whether V(I^(k)) decomposes into fibres over family tuples.

    For the single-step case, V(I) = ⊔_f V(I_f) decomposes perfectly.
    For multi-step, the fibre decomposition V(I^(k)) = ⊔_{F} V(I_F)
    over k-element family subsets F may fail due to cross-reactivity.

    We compute the fibre sizes and identify where cross-reactivity
    breaks the product structure.

    Returns
    -------
    dict with fibre-level analysis.
    """
    if required_pairs is None:
        required_pairs = DEFAULT_REQUIRED_PAIRS

    families = list(required_pairs.keys())
    orth = orthogonality_graph(required_pairs)
    adjacency = {f: set(adj) for f, adj in orth["adjacency"].items()}

    # For k = 2, compute fibres
    k2 = multistep_assemblies(2, required_pairs)
    fibre_sizes: Dict[Tuple[str, str], int] = {}

    for protocol in k2["protocols"]:
        fam_key = tuple(sorted(t[0] for t in protocol))
        fibre_sizes[fam_key] = fibre_sizes.get(fam_key, 0) + 1

    # Expected fibre size without cross-reactivity constraints
    expected_fibres = {}
    for f1, f2 in itertools.combinations(families, 2):
        if f2 in adjacency[f1]:
            continue  # non-orthogonal pair
        n1 = len(required_pairs[f1])
        n2 = len(required_pairs[f2])
        key = tuple(sorted([f1, f2]))
        expected_fibres[key] = n1 * n2

    # Cross-reactivity defect: expected − actual
    defects = {}
    for key in set(list(fibre_sizes.keys()) + list(expected_fibres.keys())):
        actual = fibre_sizes.get(key, 0)
        expected = expected_fibres.get(key, 0)
        if expected > 0 and actual < expected:
            defects[key] = {
                "expected": expected,
                "actual": actual,
                "defect": expected - actual,
                "ratio": actual / expected if expected > 0 else 1.0,
            }

    product_decomposition_holds = len(defects) == 0

    return {
        "k2_fibres": fibre_sizes,
        "k2_expected": expected_fibres,
        "cross_reactivity_defects": defects,
        "product_decomposition_holds": product_decomposition_holds,
        "n_defective_fibres": len(defects),
    }


# =========================================================================
# Convenience: full multi-step analysis
# =========================================================================

def full_multistep_analysis(
    required_pairs: Dict[str, List[Tuple[str, str]]] = None,
    verbose: bool = True,
) -> Dict:
    """Run the complete multi-step orthogonality analysis.

    Returns all results as a structured dict.
    """
    if required_pairs is None:
        required_pairs = DEFAULT_REQUIRED_PAIRS

    # Orthogonality graph
    orth = orthogonality_graph(required_pairs)

    # Orthogonality sequence
    seq = orthogonality_sequence(required_pairs)

    # Bottleneck corridors
    bottlenecks = bottleneck_corridors(required_pairs)

    # Fibre analysis
    fibres = multistep_fibre_analysis(required_pairs)

    if verbose:
        print("=" * 70)
        print("  MULTI-STEP ASSEMBLY ANALYSIS")
        print("=" * 70)
        print()

        print("  ── Orthogonality Graph G_⊥ ──")
        print(f"    Vertices: {orth['n_vertices']} families")
        print(f"    Edges: {orth['n_edges']} cross-reactive pairs")
        print(f"    ω(G_⊥) = {orth['max_multiplicity']}")
        print(f"    χ(G_⊥) = {orth['chromatic_number']}")
        print(f"    Max independent sets ({orth['n_max_independent_sets']}):")
        for mis in orth["all_max_independent_sets"]:
            print(f"      {mis}")
        print()

        print("  ── Adjacency ──")
        for f, adj in sorted(orth["adjacency"].items()):
            if adj:
                print(f"    {f} ↔ {adj}")
        print()

        print("  ── Orthogonality Sequence ──")
        for k, count in seq["sequence"]:
            bar = "█" * (count // 20) if count > 0 else "·"
            marker = " ← peak" if k == seq["peak_k"] and count > 0 else ""
            print(f"    k = {k}: |V(I^({k}))| = {count:>4}{marker}  {bar}")
        print(f"    Monotone: {'Yes' if seq['is_monotone'] else 'No'}")
        print(f"    Total across all k: {seq['total_assemblies']}")
        print()

        print("  ── Bottleneck Corridors ──")
        if bottlenecks["corridors"]:
            for c in bottlenecks["corridors"]:
                print(f"    {c['families'][0]} ↔ {c['families'][1]}")
                print(f"      Shared handles: {c['shared_handles']}")
                print(f"      Cross-reactive pairs: {c['n_cross_pairs']}")
                print(f"      ω without this edge: {c['omega_without']}")
        else:
            print("    No bottleneck corridors found.")
        print()

        print("  ── Fibre Decomposition (k=2) ──")
        print(f"    Product decomposition holds: "
              f"{'Yes' if fibres['product_decomposition_holds'] else 'No'}")
        if fibres["cross_reactivity_defects"]:
            print("    Defective fibres:")
            for key, d in fibres["cross_reactivity_defects"].items():
                print(f"      {key}: expected {d['expected']}, "
                      f"actual {d['actual']} (defect = {d['defect']})")
        print()

    return {
        "orthogonality_graph": orth,
        "orthogonality_sequence": seq,
        "bottleneck_corridors": bottlenecks,
        "fibre_analysis": fibres,
    }
