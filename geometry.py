"""
geometry.py — Polyhedral Geometry of the Assembly Variety
==========================================================

Computes and visualises the geometric objects naturally associated
with the assembly ideal I and the variety V(I):

1. **Newton polytope of K_compat**: the convex hull of the exponent
   vectors of the compatibility generators.  This is a 0/1 polytope
   in R^n whose vertices correspond to forbidden (family, h1, h2)
   triples — the *complement* of the variety in the selection fibre.

2. **V(I)-polytope**: the convex hull of V(I) ∩ {0,1}^n, projected
   into meaningful 2D and 3D subspaces via PCA and family-aware
   projections.

3. **Normal fan structure**: the normal fan of the Newton polytope
   stratifies the weight space into regions corresponding to different
   initial ideals — this is the algebraic analogue of "which assembly
   is optimal" as weights vary.

4. **Face lattice of the V(I)-polytope**: which subsets of feasible
   triples form faces (= can be simultaneously optimal under some
   linear functional).

These are honest geometric invariants of the algebraic objects,
not borrowed from a different mathematical context.

Connection to algebraic statistics (Pachter–Sturmfels framework):
The Newton polytope controls the combinatorics of the toric variety
associated with the assembly ideal.  The normal fan gives the
secondary polytope structure analogous to that in [Cueto–Morton–
Sturmfels 2009] for the RBM, but here the underlying polytope
is much more tractable because V(I) is finite and the ideal is
generated in low degree.
"""

from __future__ import annotations

import math
import itertools
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch
from matplotlib.collections import PatchCollection, LineCollection
import matplotlib.colors as mcolors

from .ring import build_ring, AssemblyRing
from .assembly import AssemblyVariety, build_variety
from .constraints import (
    boolean_generators, selection_generators, compatibility_generators
)
from .encode import DEFAULT_REQUIRED_PAIRS, DEFAULT_HANDLES, DEFAULT_FAMILIES

# Reuse the colour palette
from .visualise import FAMILY_COLOURS


# =========================================================================
# Core computations
# =========================================================================

def variety_point_matrix(V: AssemblyVariety) -> Tuple[np.ndarray, List[str], List[Tuple]]:
    """Return V(I) as a matrix of 0/1 vectors + metadata.

    Returns
    -------
    matrix : ndarray of shape (|V|, n_vars)
        Each row is a feasible point as a 0/1 vector.
    var_names : list of str
        Variable names in column order.
    triples : list of (family, h1, h2)
        The semantic triple for each row.
    """
    scheme = V.R.scheme
    var_names = [str(s) for s in scheme.all_symbols]
    pts = V.enumerate_points()
    triples = V.feasible_triples()

    mat = np.zeros((len(pts), scheme.n_vars), dtype=int)
    for i, pt in enumerate(pts):
        for j, name in enumerate(var_names):
            mat[i, j] = pt.get(name, 0)

    return mat, var_names, triples


def newton_exponents(V: AssemblyVariety) -> Dict[str, np.ndarray]:
    """Compute exponent vectors of each ideal component.

    Returns a dict with keys 'boolean', 'selection', 'compatibility',
    each mapping to an ndarray of exponent vectors.
    """
    scheme = V.R.scheme
    sym_list = list(scheme.all_symbols)

    def _extract(gens):
        vecs = []
        for g in gens:
            poly_dict = g.as_expr().as_coefficients_dict()
            for monom, coeff in poly_dict.items():
                if coeff == 0:
                    continue
                exp = tuple(
                    int(monom.as_powers_dict().get(sym, 0))
                    for sym in sym_list
                )
                vecs.append(exp)
        return np.array(list(set(vecs))) if vecs else np.empty((0, len(sym_list)))

    return {
        "boolean": _extract(boolean_generators(V.R)),
        "selection": _extract(selection_generators(V.R)),
        "compatibility": _extract(compatibility_generators(V.R, V.required_pairs)),
    }


def pca_projection(data: np.ndarray, n_components: int = 2) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project data to top principal components via SVD.

    Returns (projected, singular_values, components).
    """
    centroid = data.mean(axis=0)
    centered = data - centroid
    U, S, Vt = np.linalg.svd(centered, full_matrices=False)
    proj = centered @ Vt[:n_components].T
    return proj, S[:n_components], Vt[:n_components]


def affine_dimension(data: np.ndarray) -> int:
    """Affine dimension of a point configuration."""
    centered = data - data.mean(axis=0)
    _, S, _ = np.linalg.svd(centered, full_matrices=False)
    return int(np.sum(S > 1e-10))


def convex_hull_2d(points: np.ndarray) -> np.ndarray:
    """Compute 2D convex hull via gift wrapping. Returns vertex indices."""
    n = len(points)
    if n < 3:
        return np.arange(n)

    # Find leftmost point
    start = np.argmin(points[:, 0])
    hull = []
    current = start

    while True:
        hull.append(current)
        candidate = 0
        for i in range(n):
            if i == current:
                continue
            # Cross product to determine turn direction
            v1 = points[candidate] - points[current]
            v2 = points[i] - points[current]
            cross = v1[0] * v2[1] - v1[1] * v2[0]
            if candidate == current or cross < 0 or (
                cross == 0 and np.linalg.norm(v2) > np.linalg.norm(v1)
            ):
                candidate = i
        current = candidate
        if current == start:
            break

    return np.array(hull)


def face_lattice_analysis(V: AssemblyVariety) -> Dict:
    """Analyse which subsets of V(I) form faces of conv(V(I)).

    A face is a subset F ⊆ V(I) such that there exists a linear
    functional w with w·p = c for all p ∈ F and w·p < c for all
    p ∈ V(I)\\F.

    We test natural linear functionals:
    - family indicators (which triples share a family)
    - handle indicators (which triples share a handle)
    - combined weights

    Returns a dict describing the face structure.
    """
    mat, var_names, triples = variety_point_matrix(V)
    scheme = V.R.scheme
    n_pts = len(triples)

    faces = {}

    # Family-induced faces: w = e_{f_i} selects all triples with family i
    for fam in scheme.families:
        fam_idx = [i for i, t in enumerate(triples) if t[0] == fam]
        faces[f"family_{fam}"] = {
            "type": "family fibre",
            "vertices": fam_idx,
            "dimension": len(fam_idx) - 1,
            "description": f"V(I_{{{fam}}}): fibre over family {fam}",
        }

    # Handle-induced faces: w = e_{h_j} selects all triples using handle j on side 1
    for h in scheme.handles:
        h1_idx = [i for i, t in enumerate(triples) if t[1] == h]
        if h1_idx:
            faces[f"h1_{h}"] = {
                "type": "handle-1 slice",
                "vertices": h1_idx,
                "dimension": len(h1_idx) - 1,
                "description": f"Points with source handle h={h}",
            }
        h2_idx = [i for i, t in enumerate(triples) if t[2] == h]
        if h2_idx:
            faces[f"h2_{h}"] = {
                "type": "handle-2 slice",
                "vertices": h2_idx,
                "dimension": len(h2_idx) - 1,
                "description": f"Points with target handle h'={h}",
            }

    # Edges: pairs of points that form 1-dimensional faces
    # Two points form an edge of conv(V(I)) iff they differ in exactly
    # one slot (same family + one handle differs, or same handles + family differs)
    edges = []
    for i, j in itertools.combinations(range(n_pts), 2):
        ti, tj = triples[i], triples[j]
        n_diff = sum(1 for a, b in zip(ti, tj) if a != b)
        if n_diff == 1:
            edges.append((i, j, "adjacent"))
        elif n_diff == 2 and ti[0] == tj[0]:
            edges.append((i, j, "same_family"))

    # Vertex classification
    vertex_degrees = defaultdict(int)
    for i, j, _ in edges:
        vertex_degrees[i] += 1
        vertex_degrees[j] += 1

    return {
        "n_vertices": n_pts,
        "affine_dimension": affine_dimension(mat),
        "faces": faces,
        "n_family_faces": len(scheme.families),
        "edges": edges,
        "n_edges": len(edges),
        "vertex_degrees": dict(vertex_degrees),
    }


def normal_fan_analysis(V: AssemblyVariety) -> Dict:
    """Analyse the normal fan of conv(V(I)).

    The normal fan partitions the weight space R^n into cones, where
    each cone C_F corresponds to a face F of the polytope.  The maximal
    cones correspond to vertices (= feasible triples).

    For the assembly variety, a weight vector w ∈ R^n assigns a score
    w·p to each feasible point p.  The cone of vertex p is the set of
    all w for which p is the unique optimiser.

    The normal fan encodes: "as we vary the scoring weights, which
    assembly is optimal?"  This is the algebraic version of the
    sensitivity analysis.
    """
    mat, var_names, triples = variety_point_matrix(V)
    n_pts, n_vars = mat.shape

    # For each pair of vertices, the separating hyperplane is
    # { w : w·(p_i - p_j) = 0 }
    # The normal fan has n_pts maximal cones.

    # Compute the edge directions (p_i - p_j) for adjacent vertices
    edge_directions = []
    for i in range(n_pts):
        for j in range(i + 1, n_pts):
            diff = mat[i] - mat[j]
            if np.abs(diff).sum() <= 4:  # close enough to be adjacent
                edge_directions.append({
                    "i": i, "j": j,
                    "triple_i": triples[i],
                    "triple_j": triples[j],
                    "hamming_distance": int(np.abs(diff).sum()),
                    "direction": diff.tolist(),
                })

    # The combinatorial type of the normal fan is determined by the
    # oriented matroid of the point configuration.
    # For our 0/1 polytope, the key invariant is the number of
    # oriented pairs (how many weight vectors make each point optimal).

    # Compute: for each point p, how many other points q satisfy
    # p - q having specific sign patterns?  This gives the
    # "combinatorial neighbourhood" in the normal fan.
    fan_cones = {}
    for i, ti in enumerate(triples):
        # The cone of point i is defined by: w·(p_i - p_j) > 0 for all j ≠ i
        # The number of defining inequalities is n_pts - 1
        # But many are redundant; the irredundant ones are the "neighbours"
        neighbours = []
        for j, tj in enumerate(triples):
            if i == j:
                continue
            diff = mat[i] - mat[j]
            hamming = int(np.abs(diff).sum())
            if hamming <= 4:
                neighbours.append((j, tj, hamming))

        fan_cones[i] = {
            "triple": ti,
            "family": ti[0],
            "n_close_neighbours": len(neighbours),
            "close_neighbours": neighbours,
        }

    return {
        "n_maximal_cones": n_pts,
        "ambient_dimension": n_vars,
        "edge_directions": edge_directions,
        "fan_cones": fan_cones,
    }


# =========================================================================
# Visualisation: Newton Polytope
# =========================================================================

def plot_newton_polytope(
    V: AssemblyVariety,
    save_path: str = None,
    figsize: Tuple[float, float] = (14, 7),
) -> plt.Figure:
    """Visualise the Newton polytope of the assembly ideal.

    Left panel: PCA projection of the compatibility exponent vectors
    (the degree-3 generators), colour-coded by which family they forbid.

    Right panel: the "complement view" — the 20 feasible points (filled)
    against the 994 forbidden points (hollow), showing how V(I) sits as
    the complement of Newt(K_compat) within the selection polytope.
    """
    scheme = V.R.scheme
    triples = V.feasible_triples()

    # Get compatibility exponents and label each by family
    compat_gens = compatibility_generators(V.R, V.required_pairs)
    sym_list = list(scheme.all_symbols)

    # Each compat gen is f_i * h_a * hp_b → exponent vector has 1 in position
    # of f_i, h_a, hp_b
    fam_labels = []
    exp_vecs = []
    for g in compat_gens:
        exp = []
        for sym in sym_list:
            exp.append(int(g.as_expr().as_powers_dict().get(sym, 0)))
        exp_vecs.append(exp)
        # Which family? Check which f_i is nonzero
        for fam in scheme.families:
            fam_sym = scheme.family_syms[fam]
            idx = [str(s) for s in sym_list].index(str(fam_sym))
            if exp[idx] == 1:
                fam_labels.append(fam)
                break

    exp_array = np.array(exp_vecs)

    # Also build the feasible exponent vectors (same structure: f_i, h_a, hp_b all = 1)
    feas_mat, _, feas_triples = variety_point_matrix(V)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # ── Left panel: PCA of forbidden triples ──
    all_points = np.vstack([exp_array, feas_mat])
    proj, svals, components = pca_projection(all_points, 2)

    n_forbidden = len(exp_array)
    n_feasible = len(feas_mat)
    proj_forbidden = proj[:n_forbidden]
    proj_feasible = proj[n_forbidden:]

    # Draw forbidden points (small, by family colour)
    for fam in scheme.families:
        colour = FAMILY_COLOURS.get(fam, "#999999")
        mask = [i for i, f in enumerate(fam_labels) if f == fam]
        if mask:
            ax1.scatter(proj_forbidden[mask, 0], proj_forbidden[mask, 1],
                       c=colour, s=8, alpha=0.25, marker="x", linewidths=0.5)

    # Draw feasible points (large, filled)
    for i, (fam, h1, h2) in enumerate(feas_triples):
        colour = FAMILY_COLOURS.get(fam, "#999999")
        ax1.scatter(proj_feasible[i, 0], proj_feasible[i, 1],
                   c=colour, s=120, alpha=0.95, marker="o",
                   edgecolors="white", linewidths=2, zorder=5)

    # Convex hull of feasible points
    if n_feasible >= 3:
        hull_idx = convex_hull_2d(proj_feasible)
        hull_pts = proj_feasible[hull_idx]
        hull_pts = np.vstack([hull_pts, hull_pts[0]])  # close the polygon
        ax1.plot(hull_pts[:, 0], hull_pts[:, 1], "k-", linewidth=1.5, alpha=0.4, zorder=4)
        ax1.fill(hull_pts[:, 0], hull_pts[:, 1], alpha=0.05, color="blue")

    # Legend
    for fam in scheme.families:
        colour = FAMILY_COLOURS.get(fam, "#999999")
        ax1.scatter([], [], c=colour, s=60, label=fam, marker="o")
    ax1.legend(loc="upper right", fontsize=8, framealpha=0.9)

    ax1.set_xlabel(f"PC1 (\u03c3\u2081 = {svals[0]:.2f})", fontsize=10)
    ax1.set_ylabel(f"PC2 (\u03c3\u2082 = {svals[1]:.2f})", fontsize=10)
    ax1.set_title("Newton Polytope: PCA Projection\n"
                  f"994 forbidden (\u00d7) vs 20 feasible (\u25cf) in R\u00b3\u00b2",
                  fontsize=11, fontweight="bold")
    ax1.grid(True, alpha=0.15)

    # ── Right panel: per-family decomposition (mini Newton polytopes) ──
    # Show how many forbidden vs feasible per family
    fam_counts = {}
    for fam in scheme.families:
        n_forb = sum(1 for f in fam_labels if f == fam)
        n_feas = sum(1 for t in feas_triples if t[0] == fam)
        fam_counts[fam] = (n_feas, n_forb)

    fams = list(fam_counts.keys())
    feasible_counts = [fam_counts[f][0] for f in fams]
    forbidden_counts = [fam_counts[f][1] for f in fams]
    colours = [FAMILY_COLOURS.get(f, "#999999") for f in fams]

    y = np.arange(len(fams))
    bar_height = 0.35

    bars1 = ax2.barh(y - bar_height/2, feasible_counts, bar_height,
                     color=colours, alpha=0.9, label="Feasible |V(I_f)|",
                     edgecolor="white", linewidth=1.5)
    bars2 = ax2.barh(y + bar_height/2, forbidden_counts, bar_height,
                     color=colours, alpha=0.25, label="Forbidden (Newt)",
                     edgecolor=colours, linewidth=1.5, linestyle="--")

    for i, (nf, nb) in enumerate(zip(feasible_counts, forbidden_counts)):
        ax2.text(nf + 1, y[i] - bar_height/2, str(nf),
                va="center", fontsize=9, fontweight="bold",
                color=colours[i])
        ax2.text(nb + 1, y[i] + bar_height/2, str(nb),
                va="center", fontsize=9, alpha=0.6)

    ax2.set_yticks(y)
    ax2.set_yticklabels(fams, fontsize=10, fontweight="bold")
    ax2.set_xlabel("Number of triples", fontsize=10)
    ax2.set_title("Feasible vs Forbidden per Family\n"
                  "V(I_f) \u2282 {0,1}^n \\ Newt(K_compat)",
                  fontsize=11, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=9)
    ax2.grid(True, alpha=0.15, axis="x")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


# =========================================================================
# Visualisation: V(I)-Polytope Projections
# =========================================================================

def plot_variety_polytope(
    V: AssemblyVariety,
    save_path: str = None,
    figsize: Tuple[float, float] = (16, 12),
) -> plt.Figure:
    """Visualise conv(V(I)) via algebraically motivated projections.

    V(I) lives on the Segre variety  Seg(P^{|F|-1} × P^{|H|-1} × P^{|H|-1})
    inside P^{n-1}.  Each feasible point is a pure tensor  e_f ⊗ e_{h1} ⊗ e_{h2}.
    The three natural projections are the factor maps of this Segre product:

    (a) Segre product view: the three factor spaces F, H, H' shown as a
        trilinear coordinate plot — the algebraic analogue of a ternary diagram.
    (b) π_{F×H}: projection onto Family × Source Handle.
    (c) π_{H×H'}: projection onto Handle × Handle' (reaction coordinates).
    (d) 1-skeleton of conv(V(I)) — the edge graph of the polytope.

    No PCA.  Every axis has intrinsic algebraic meaning.
    """
    mat, var_names, triples = variety_point_matrix(V)
    scheme = V.R.scheme

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    ax_segre, ax_fh1, ax_h1h2, ax_graph = axes.flat

    fam_idx = {f: i for i, f in enumerate(scheme.families)}
    h_idx = {h: i for i, h in enumerate(scheme.handles)}
    n_F = len(scheme.families)
    n_H = len(scheme.handles)

    # ── (a) Segre product: trilinear coordinates ──
    # Map each point (f, h1, h2) to barycentric coords of the three factor
    # indices, normalised to a triangular layout:
    #   vertex_F  at top,  vertex_H at bottom-left,  vertex_H' at bottom-right
    # The barycentric coordinate is (f_index/|F|, h1_index/|H|, h2_index/|H|)
    # normalised so they sum to 1.
    tri_top    = np.array([0.5, math.sqrt(3)/2])   # F vertex
    tri_left   = np.array([0.0, 0.0])              # H vertex
    tri_right  = np.array([1.0, 0.0])              # H' vertex

    for i, (fam, h1, h2) in enumerate(triples):
        colour = FAMILY_COLOURS.get(fam, "#999999")
        # Barycentric weights from the factor indices
        wf  = (fam_idx[fam] + 0.5) / n_F
        wh1 = (h_idx[h1] + 0.5) / n_H
        wh2 = (h_idx[h2] + 0.5) / n_H
        total = wf + wh1 + wh2
        wf, wh1, wh2 = wf/total, wh1/total, wh2/total

        pos = wf * tri_top + wh1 * tri_left + wh2 * tri_right
        # Small jitter to separate overlapping points
        pos += np.random.RandomState(i).uniform(-0.012, 0.012, 2)

        ax_segre.scatter(pos[0], pos[1], c=colour, s=110, zorder=5,
                        edgecolors="white", linewidths=2)
        ax_segre.annotate(f"{h1[:3]}\u2192{h2[:3]}",
                         pos, fontsize=5.5, ha="center", va="bottom",
                         xytext=(0, 7), textcoords="offset points")

    # Draw the triangle
    tri = np.array([tri_top, tri_left, tri_right, tri_top])
    ax_segre.plot(tri[:, 0], tri[:, 1], "k-", lw=1.5, alpha=0.3)
    ax_segre.fill(tri[:, 0], tri[:, 1], alpha=0.03, color="gray")

    # Label vertices
    ax_segre.text(tri_top[0], tri_top[1] + 0.04, "F  (families)",
                 ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax_segre.text(tri_left[0] - 0.03, tri_left[1] - 0.04, "H  (source)",
                 ha="center", va="top", fontsize=10, fontweight="bold",
                 color="#4CAF50")
    ax_segre.text(tri_right[0] + 0.03, tri_right[1] - 0.04, "H'  (target)",
                 ha="center", va="top", fontsize=10, fontweight="bold",
                 color="#FF9800")

    # Segre description
    ax_segre.set_title(
        f"(a) Segre Embedding:  V(I) \u2282 Seg(\u2119\u2075 \u00d7 \u2119\u00b9\u00b2 \u00d7 \u2119\u00b9\u00b2)\n"
        f"Trilinear coordinates from factor indices",
        fontsize=10, fontweight="bold")
    ax_segre.set_xlim(-0.1, 1.1)
    ax_segre.set_ylim(-0.12, 1.0)
    ax_segre.set_aspect("equal")
    ax_segre.axis("off")

    # Family legend
    for fam in scheme.families:
        colour = FAMILY_COLOURS.get(fam, "#999999")
        ax_segre.scatter([], [], c=colour, s=60, label=fam)
    ax_segre.legend(loc="upper right", fontsize=7, framealpha=0.9)

    # ── (b) π_{F×H}: Family × Source Handle ──
    np.random.seed(7)
    for i, (fam, h1, h2) in enumerate(triples):
        colour = FAMILY_COLOURS.get(fam, "#999999")
        x = fam_idx[fam] + np.random.uniform(-0.15, 0.15)
        y = h_idx[h1]
        ax_fh1.scatter(x, y, c=colour, s=100, zorder=5,
                      edgecolors="white", linewidths=2)
        ax_fh1.annotate(f"\u2192{h2[:4]}", (x, y),
                       fontsize=6, ha="left", va="center",
                       xytext=(8, 0), textcoords="offset points")

    ax_fh1.set_xticks(range(n_F))
    ax_fh1.set_xticklabels(scheme.families, fontsize=8, rotation=30, ha="right")
    ax_fh1.set_yticks(range(n_H))
    ax_fh1.set_yticklabels(scheme.handles, fontsize=8)
    ax_fh1.set_title("(b) Factor Projection \u03c0$_{F \\times H}$\n"
                     "Family \u00d7 Source Handle",
                     fontsize=10, fontweight="bold")
    ax_fh1.grid(True, alpha=0.15)

    # ── (c) π_{H×H'}: Handle₁ × Handle₂ ──
    np.random.seed(13)
    for i, (fam, h1, h2) in enumerate(triples):
        colour = FAMILY_COLOURS.get(fam, "#999999")
        x = h_idx[h1] + np.random.uniform(-0.1, 0.1)
        y = h_idx[h2] + np.random.uniform(-0.1, 0.1)
        ax_h1h2.scatter(x, y, c=colour, s=100, zorder=5,
                       edgecolors="white", linewidths=2)
        ax_h1h2.annotate(fam[:4], (x, y),
                        fontsize=6, ha="center", va="bottom",
                        xytext=(0, 6), textcoords="offset points",
                        color=colour, fontweight="bold")

    # Diagonal (h1 = h2): no click reaction is self-conjugating
    ax_h1h2.plot([-0.5, n_H - 0.5], [-0.5, n_H - 0.5],
                "k--", alpha=0.15, lw=1)
    ax_h1h2.text(n_H - 1.5, n_H - 1.0, "h\u2081 = h\u2082\n(empty)",
                fontsize=7, alpha=0.3, ha="center", style="italic")

    ax_h1h2.set_xticks(range(n_H))
    ax_h1h2.set_xticklabels(scheme.handles, fontsize=7, rotation=45, ha="right")
    ax_h1h2.set_yticks(range(n_H))
    ax_h1h2.set_yticklabels(scheme.handles, fontsize=7)
    ax_h1h2.set_xlabel("Source handle (h)")
    ax_h1h2.set_ylabel("Target handle (h')")
    ax_h1h2.set_title("(c) Factor Projection \u03c0$_{H \\times H'}$\n"
                      "Reaction Coordinate Space",
                      fontsize=10, fontweight="bold")
    ax_h1h2.grid(True, alpha=0.15)

    # ── (d) 1-skeleton ──
    # Edges of conv(V(I)): two pure tensors e_f⊗e_{h1}⊗e_{h2} are
    # adjacent on the polytope iff they share at least 2 of 3 factor
    # indices (Hamming distance ≤ 2 in the indicator encoding).
    n = len(triples)
    adj = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(i+1, n):
            n_shared = sum(1 for a, b in zip(triples[i], triples[j]) if a == b)
            if n_shared >= 2:  # share 2 factors = Hamming distance 2
                adj[i, j] = adj[j, i] = 1
            elif n_shared == 1 and triples[i][0] == triples[j][0]:
                adj[i, j] = adj[j, i] = 2  # same family, both handles differ

    # Force-directed layout with family clustering
    np.random.seed(42)
    pos = np.random.randn(n, 2) * 0.5
    for _ in range(300):
        forces = np.zeros_like(pos)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                diff = pos[i] - pos[j]
                dist = max(np.linalg.norm(diff), 0.01)
                forces[i] += diff / (dist ** 2) * 0.1
                if adj[i, j] > 0:
                    forces[i] -= diff * dist * 0.05
            # Family clustering
            fam = triples[i][0]
            same_fam = [j for j in range(n) if triples[j][0] == fam and j != i]
            if same_fam:
                centroid = pos[same_fam].mean(axis=0)
                forces[i] += (centroid - pos[i]) * 0.03
        pos += forces * 0.08
        pos -= pos.mean(axis=0)

    # Draw edges
    for i in range(n):
        for j in range(i+1, n):
            if adj[i, j] == 1:
                ax_graph.plot([pos[i, 0], pos[j, 0]], [pos[i, 1], pos[j, 1]],
                            "k-", alpha=0.35, lw=1.8, zorder=1)
            elif adj[i, j] == 2:
                ax_graph.plot([pos[i, 0], pos[j, 0]], [pos[i, 1], pos[j, 1]],
                            "k:", alpha=0.15, lw=1.0, zorder=1)

    for i, (fam, h1, h2) in enumerate(triples):
        colour = FAMILY_COLOURS.get(fam, "#999999")
        ax_graph.scatter(pos[i, 0], pos[i, 1],
                        c=colour, s=150, zorder=5,
                        edgecolors="white", linewidths=2)
        ax_graph.annotate(f"{h1[:3]}\u2192{h2[:3]}",
                         (pos[i, 0], pos[i, 1]),
                         fontsize=5.5, ha="center", va="bottom",
                         xytext=(0, 8), textcoords="offset points")

    n_strong = sum(1 for i in range(n) for j in range(i+1, n) if adj[i, j] == 1)
    n_weak = sum(1 for i in range(n) for j in range(i+1, n) if adj[i, j] == 2)
    ax_graph.set_title(f"(d) 1-Skeleton of conv(V(I))\n"
                       f"{n} vertices, {n_strong} edges (Hamming 2), "
                       f"{n_weak} weak (Hamming 4, same family)",
                       fontsize=10, fontweight="bold")
    ax_graph.axis("off")

    for fam in scheme.families:
        colour = FAMILY_COLOURS.get(fam, "#999999")
        ax_graph.scatter([], [], c=colour, s=60, label=fam)
    ax_graph.legend(loc="lower right", fontsize=8, framealpha=0.9)

    fig.suptitle(
        f"V(I) \u2282 Seg(\u2119\u2075 \u00d7 \u2119\u00b9\u00b2 \u00d7 \u2119\u00b9\u00b2) \u2229 {{0,1}}^{scheme.n_vars}"
        f"  \u2014  20 pure tensors, affine dim {affine_dimension(mat)}",
        fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


# =========================================================================
# Summary computation
# =========================================================================

def geometric_summary(V: AssemblyVariety, verbose: bool = True) -> Dict:
    """Compute all geometric invariants and return a summary dict."""
    mat, var_names, triples = variety_point_matrix(V)
    newton = newton_exponents(V)
    faces = face_lattice_analysis(V)

    # Hamming distance spectrum
    dists = []
    for i, j in itertools.combinations(range(len(triples)), 2):
        d = int(np.abs(mat[i] - mat[j]).sum())
        dists.append(d)
    dist_spectrum = defaultdict(int)
    for d in dists:
        dist_spectrum[d] += 1

    summary = {
        "ambient_dimension": mat.shape[1],
        "n_vertices": len(triples),
        "affine_dimension": affine_dimension(mat),
        "newton_polytope": {
            "boolean_exponents": len(newton["boolean"]),
            "selection_exponents": len(newton["selection"]),
            "compatibility_exponents": len(newton["compatibility"]),
            "compatibility_affine_dim": affine_dimension(newton["compatibility"])
                if len(newton["compatibility"]) > 0 else 0,
        },
        "hamming_distance_spectrum": dict(dist_spectrum),
        "face_lattice": {
            "n_family_faces": faces["n_family_faces"],
            "n_edges_strong": sum(1 for e in faces["edges"] if e[2] == "adjacent"),
            "n_edges_weak": sum(1 for e in faces["edges"] if e[2] == "same_family"),
        },
    }

    if verbose:
        print("=" * 60)
        print("  GEOMETRIC INVARIANTS OF V(I)")
        print("=" * 60)
        print(f"  Ambient space: R^{summary['ambient_dimension']}")
        print(f"  Vertices of conv(V(I)): {summary['n_vertices']}")
        print(f"  Affine dimension: {summary['affine_dimension']}")
        print()
        print("  Newton polytope of I:")
        np_ = summary["newton_polytope"]
        print(f"    J_bool exponents: {np_['boolean_exponents']}")
        print(f"    J_sel exponents: {np_['selection_exponents']}")
        print(f"    K_compat exponents: {np_['compatibility_exponents']}")
        print(f"    K_compat affine dim: {np_['compatibility_affine_dim']}")
        print()
        print("  Hamming distance spectrum of V(I):")
        for d, count in sorted(summary["hamming_distance_spectrum"].items()):
            print(f"    d = {d}: {count} pairs")
        print()
        fl = summary["face_lattice"]
        print(f"  1-skeleton:")
        print(f"    Strong edges (share 2 components): {fl['n_edges_strong']}")
        print(f"    Weak edges (same family): {fl['n_edges_weak']}")
        print(f"    Family faces (fibres): {fl['n_family_faces']}")

    return summary


# =========================================================================
# Generate all geometry figures
# =========================================================================

def generate_geometry_figures(
    V: AssemblyVariety,
    output_dir: str = ".",
) -> List[str]:
    """Generate all geometric figures. Returns list of saved paths."""
    import os
    paths = []

    p = os.path.join(output_dir, "fig_newton_polytope.png")
    plot_newton_polytope(V, save_path=p)
    paths.append(p)
    plt.close()

    p = os.path.join(output_dir, "fig_variety_polytope.png")
    plot_variety_polytope(V, save_path=p)
    paths.append(p)
    plt.close()

    return paths
