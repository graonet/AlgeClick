"""
visualise.py — Algebraic Geometry Plots for the Assembly Variety
=================================================================

Produces publication-quality figures:

1. **Hammersley-Clifford interaction graph**: the tripartite graph
   whose cliques encode the factorisation of distributions over V(I).

2. **Variety projection**: the feasible assembly triples projected
   onto a 2D grid (family × handle-pair), coloured by fibre size.

3. **Fibre structure diagram**: for each family, the bipartite
   incidence graph of allowed (h1, h2) pairs.

4. **Variety as point cloud**: embed V(I) ∩ {0,1}^n into R^2 via
   a combinatorial layout and draw the points.

5. **Growth & extension analysis**: how |V(I)| grows as families
   are added, with the parametric extension formula.

6. **Selectivity landscape**: per-family selectivity ratios and the
   sandwich inequality visualised.

All plots use matplotlib; no other dependencies.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
import numpy as np

from .assembly import AssemblyVariety
from .encode import DEFAULT_REQUIRED_PAIRS, DEFAULT_HANDLES, DEFAULT_FAMILIES


# ── colour palette ──────────────────────────────────────────────

FAMILY_COLOURS = {
    "SPAAC":           "#2196F3",  # blue
    "CuAAC":           "#4CAF50",  # green
    "IEDDA":           "#FF5722",  # deep orange
    "Thiol-Maleimide": "#9C27B0",  # purple
    "Oxime":           "#FF9800",  # orange
    "Hydrazone":       "#795548",  # brown
    "Staudinger":      "#00BCD4",  # cyan
    "Thiol-ene":       "#8BC34A",  # light green
    "Photoclick":      "#E91E63",  # pink (hypothetical)
}

LAYER_COLOURS = {
    "families":       "#E3F2FD",
    "handles_h1":     "#E8F5E9",
    "handles_h2":     "#FFF3E0",
}


# =========================================================================
# 1. Hammersley-Clifford Interaction Graph
# =========================================================================

def plot_interaction_graph(
    required_pairs: Dict[str, List[Tuple[str, str]]] = None,
    save_path: str = None,
    figsize: Tuple[float, float] = (18, 12),
) -> plt.Figure:
    """Draw the tripartite interaction graph G of the assembly ideal.

    Nodes = variables in F ∪ H ∪ H'.
    Edges = (x, y) if x and y co-occur in some generator of K_compat.

    The maximal cliques of G are {(f_i, h_a, h'_b) : (a,b) ∈ Pairs(i)}.
    By Hammersley-Clifford, any positive distribution on V(I) factorises
    over these cliques.
    """
    if required_pairs is None:
        required_pairs = DEFAULT_REQUIRED_PAIRS

    families = list(required_pairs.keys())
    # Collect all handles
    all_handles = sorted({h for pairs in required_pairs.values() for a, b in pairs for h in (a, b)})

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    # Wider x-range to spread columns apart and avoid text overlap
    col_spacing = 1.8  # horizontal distance between columns
    ax.set_xlim(-1.2, 2 * col_spacing + 1.2)
    n_f = len(families)
    n_h = len(all_handles)
    max_n = max(n_f, n_h)
    ax.set_ylim(-0.5, max_n + 2.5)  # extra headroom for column labels
    ax.set_aspect("auto")  # allow stretching for readability
    ax.axis("off")

    # Layout: three columns with wider spacing
    # Positions
    f_pos = {}
    h1_pos = {}
    h2_pos = {}

    f_offset = (max_n - n_f) / 2
    h_offset = (max_n - n_h) / 2

    for i, fam in enumerate(families):
        f_pos[fam] = (0, max_n - (i + f_offset) - 0.5)
    for i, h in enumerate(all_handles):
        h1_pos[h] = (col_spacing, max_n - (i + h_offset) - 0.5)
        h2_pos[h] = (2 * col_spacing, max_n - (i + h_offset) - 0.5)

    # Draw edges (family → h1, family → h2 for each required pair)
    for fam, pairs in required_pairs.items():
        colour = FAMILY_COLOURS.get(fam, "#999999")
        h1_connected = set()
        h2_connected = set()
        for a, b in pairs:
            h1_connected.add(a)
            h2_connected.add(b)

        for h in h1_connected:
            ax.plot([f_pos[fam][0], h1_pos[h][0]],
                    [f_pos[fam][1], h1_pos[h][1]],
                    color=colour, alpha=0.4, linewidth=1.5, zorder=1)
        for h in h2_connected:
            # Connect from the first source handle to each target handle
            h1_ref = list(h1_connected)[0]
            ax.plot([h1_pos[h1_ref][0], h2_pos[h][0]],
                    [h1_pos[h1_ref][1], h2_pos[h][1]],
                    color=colour, alpha=0.2, linewidth=1.0, linestyle="--", zorder=1)

    # Draw specific clique edges (f → h1 → h2 triangles)
    for fam, pairs in required_pairs.items():
        colour = FAMILY_COLOURS.get(fam, "#999999")
        for a, b in pairs:
            # h1 → h2 edge for this specific pair
            ax.annotate("",
                xy=h2_pos[b], xytext=h1_pos[a],
                arrowprops=dict(arrowstyle="->", color=colour, alpha=0.6,
                                lw=1.2, connectionstyle="arc3,rad=0.1"),
                zorder=2)

    # Draw nodes
    node_size = 0.18
    for fam, (x, y) in f_pos.items():
        colour = FAMILY_COLOURS.get(fam, "#999999")
        circle = plt.Circle((x, y), node_size, color=colour, ec="white", lw=2, zorder=5)
        ax.add_patch(circle)
        ax.text(x - 0.3, y, fam, ha="right", va="center", fontsize=9, fontweight="bold")

    for h, (x, y) in h1_pos.items():
        circle = plt.Circle((x, y), node_size * 0.8, color="#4CAF50", alpha=0.7,
                            ec="white", lw=1.5, zorder=5)
        ax.add_patch(circle)
        ax.text(x, y + 0.3, h, ha="center", va="bottom", fontsize=7, rotation=45)

    for h, (x, y) in h2_pos.items():
        circle = plt.Circle((x, y), node_size * 0.8, color="#FF9800", alpha=0.7,
                            ec="white", lw=1.5, zorder=5)
        ax.add_patch(circle)
        ax.text(x, y + 0.3, h, ha="center", va="bottom", fontsize=7, rotation=45)

    # Column labels — positioned above the rotated handle text
    label_y = max_n + 1.8
    ax.text(0, label_y, "Families (F)", ha="center", fontsize=13, fontweight="bold",
            color="#333333")
    ax.text(col_spacing, label_y, "Source handles (H)", ha="center", fontsize=13, fontweight="bold",
            color="#4CAF50")
    ax.text(2 * col_spacing, label_y, "Target handles (H')", ha="center", fontsize=13, fontweight="bold",
            color="#FF9800")

    ax.set_title("Hammersley\u2013Clifford Interaction Graph\n"
                 "Cliques = feasible (family, h\u2081, h\u2082) triples",
                 fontsize=14, pad=20)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


# =========================================================================
# 2. Variety Projection (family × handle-pair heatmap)
# =========================================================================

def plot_variety_projection(
    V: AssemblyVariety,
    save_path: str = None,
    figsize: Tuple[float, float] = (14, 6),
) -> plt.Figure:
    """Project V(I) onto a 2D grid: rows = families, columns = (h1, h2) pairs.

    Each cell is coloured if the triple (family, h1, h2) is feasible.
    """
    triples = V.feasible_triples()
    families = V.R.scheme.families
    handles = V.R.scheme.handles

    # Build all (h1, h2) pairs that appear in any triple
    all_pairs = sorted(set((h1, h2) for _, h1, h2 in triples))

    # Feasibility matrix
    feasible = set(triples)
    matrix = np.zeros((len(families), len(all_pairs)))
    for i, fam in enumerate(families):
        for j, (h1, h2) in enumerate(all_pairs):
            if (fam, h1, h2) in feasible:
                matrix[i, j] = 1.0

    fig, ax = plt.subplots(1, 1, figsize=figsize)

    # Custom colourmap: white = infeasible, coloured = feasible
    for i, fam in enumerate(families):
        colour = FAMILY_COLOURS.get(fam, "#999999")
        for j in range(len(all_pairs)):
            if matrix[i, j] > 0:
                rect = plt.Rectangle((j - 0.4, i - 0.4), 0.8, 0.8,
                                     facecolor=colour, alpha=0.8,
                                     edgecolor="white", linewidth=2)
                ax.add_patch(rect)

    ax.set_xlim(-0.5, len(all_pairs) - 0.5)
    ax.set_ylim(-0.5, len(families) - 0.5)
    ax.set_xticks(range(len(all_pairs)))
    ax.set_xticklabels([f"{h1}\n\u2192 {h2}" for h1, h2 in all_pairs],
                       fontsize=6, rotation=0, ha="center")
    ax.set_yticks(range(len(families)))
    ax.set_yticklabels(families, fontsize=10, fontweight="bold")

    # Fibre count annotations
    for i, fam in enumerate(families):
        n = sum(1 for f, _, _ in triples if f == fam)
        ax.text(len(all_pairs) + 0.3, i, f"|Pairs| = {n}",
                va="center", fontsize=9, color="#666666")

    ax.set_title(f"Assembly Variety V(I) \u2014 {len(triples)} feasible triples\n"
                 f"Projection onto (Family \u00d7 Handle-pair)",
                 fontsize=13, pad=15)
    ax.set_xlabel("Handle pair (h \u2192 h')", fontsize=11)

    ax.invert_yaxis()
    ax.set_aspect("equal")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


# =========================================================================
# 3. Fibre Structure (bipartite incidence per family)
# =========================================================================

def plot_fibre_structure(
    required_pairs: Dict[str, List[Tuple[str, str]]] = None,
    save_path: str = None,
    figsize: Tuple[float, float] = (16, 8),
) -> plt.Figure:
    """Draw the bipartite (h1 → h2) incidence graph for each family.

    Each panel shows one family's fibre: left nodes = h1, right nodes = h2,
    edges = allowed pairs.  This is the internal structure of each
    irreducible component of V(I).
    """
    if required_pairs is None:
        required_pairs = DEFAULT_REQUIRED_PAIRS

    families = list(required_pairs.keys())
    n_fam = len(families)
    cols = 3
    rows = math.ceil(n_fam / cols)

    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    if rows == 1:
        axes = [axes]
    axes_flat = [ax for row in axes for ax in (row if hasattr(row, '__iter__') else [row])]

    for idx, fam in enumerate(families):
        ax = axes_flat[idx]
        pairs = required_pairs[fam]
        colour = FAMILY_COLOURS.get(fam, "#999999")

        h1s = sorted(set(a for a, _ in pairs))
        h2s = sorted(set(b for _, b in pairs))
        max_n = max(len(h1s), len(h2s))

        # Positions
        h1_y = {h: i for i, h in enumerate(h1s)}
        h2_y = {h: i for i, h in enumerate(h2s)}

        # Edges
        for a, b in pairs:
            ax.annotate("",
                xy=(1.0, h2_y[b]), xytext=(0.0, h1_y[a]),
                arrowprops=dict(arrowstyle="-|>", color=colour, lw=2.0,
                                connectionstyle="arc3,rad=0.15", alpha=0.7))

        # Nodes
        for h, y in h1_y.items():
            ax.plot(0, y, "o", markersize=12, color="#4CAF50", zorder=5,
                    markeredgecolor="white", markeredgewidth=2)
            ax.text(-0.15, y, h, ha="right", va="center", fontsize=8)

        for h, y in h2_y.items():
            ax.plot(1, y, "s", markersize=12, color="#FF9800", zorder=5,
                    markeredgecolor="white", markeredgewidth=2)
            ax.text(1.15, y, h, ha="left", va="center", fontsize=8)

        ax.set_xlim(-0.8, 1.8)
        ax.set_ylim(-0.5, max(max_n, 1) - 0.5)
        ax.set_title(f"{fam}\n|Pairs| = {len(pairs)}", fontsize=11,
                     fontweight="bold", color=colour)
        ax.axis("off")

    # Hide unused subplots
    for idx in range(n_fam, len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle("Family-Fibre Structure: bipartite incidence (h\u2081 \u2192 h\u2082) per family",
                 fontsize=14, y=1.02)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


# =========================================================================
# 4. Variety Point Cloud (combinatorial embedding in R^2)
# =========================================================================

def plot_variety_points(
    V: AssemblyVariety,
    save_path: str = None,
    figsize: Tuple[float, float] = (10, 8),
) -> plt.Figure:
    """Embed V(I) ∩ {0,1}^n into R^2 and draw each point.

    The embedding uses a polar layout: family determines the angle,
    handle-pair determines the radius.  Each point is a dot coloured
    by its family, positioned to show the fibre structure.
    """
    triples = V.feasible_triples()
    families = V.R.scheme.families

    fig, ax = plt.subplots(1, 1, figsize=figsize, subplot_kw={"projection": "polar"})

    # Family → angle sector
    n_fam = len(families)
    sector_size = 2 * math.pi / n_fam
    family_angles = {fam: i * sector_size + sector_size / 2 for i, fam in enumerate(families)}

    # Within each family sector, spread the pairs radially
    family_triples = defaultdict(list)
    for fam, h1, h2 in triples:
        family_triples[fam].append((h1, h2))

    for fam, pairs in family_triples.items():
        base_angle = family_angles[fam]
        colour = FAMILY_COLOURS.get(fam, "#999999")
        n = len(pairs)

        for i, (h1, h2) in enumerate(pairs):
            # Spread within sector
            angle = base_angle + (i - n / 2 + 0.5) * sector_size * 0.6 / max(n, 1)
            radius = 1.0 + i * 0.15

            ax.plot(angle, radius, "o", markersize=14, color=colour,
                    markeredgecolor="white", markeredgewidth=2, zorder=5)
            label = f"{h1[:3]}\u2192{h2[:3]}"
            ax.text(angle, radius + 0.25, label, ha="center", va="bottom",
                    fontsize=6, rotation=0)

    # Family labels at the outer ring
    for fam, angle in family_angles.items():
        colour = FAMILY_COLOURS.get(fam, "#999999")
        ax.text(angle, 2.8, fam, ha="center", va="center",
                fontsize=10, fontweight="bold", color=colour,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor=colour, alpha=0.9))

    ax.set_ylim(0, 3.2)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.set_title(f"V(I) \u2229 {{0,1}}^{V.R.scheme.n_vars} \u2014 {len(triples)} points\n"
                 f"Polar embedding by family sector",
                 fontsize=13, pad=30)
    ax.grid(True, alpha=0.2)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


# =========================================================================
# 5. Growth Curve & Functorial Extension
# =========================================================================

def plot_growth_and_extension(
    growth_curve: List[Dict],
    parametric_results: Dict = None,
    save_path: str = None,
    figsize: Tuple[float, float] = (14, 6),
) -> plt.Figure:
    """Two-panel figure showing the growth of V(I) and the extension formula.

    Left panel:  |V(I)| as families are added one by one (the growth curve).
    Right panel: |V(I')| = |V(I)| + k for varying k (parametric extension).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # ── Left panel: growth curve ──
    xs = [step["n_families"] for step in growth_curve]
    ys = [step["n_feasible"] for step in growth_curve]
    vars_ = [step["n_vars"] for step in growth_curve]
    gens_ = [step["n_generators"] for step in growth_curve]

    # Main line
    ax1.plot(xs, ys, "o-", color="#2196F3", linewidth=2.5, markersize=10,
             markeredgecolor="white", markeredgewidth=2, label="|V(I)|", zorder=5)

    # Annotate each point with family name
    fam_names_at = []
    for step in growth_curve:
        fam_names_at.append(step["families"][-1])

    for i, (x, y, fam) in enumerate(zip(xs, ys, fam_names_at)):
        colour = FAMILY_COLOURS.get(fam, "#999999")
        # Delta from previous
        delta = y - ys[i-1] if i > 0 else y
        ax1.annotate(f"+{fam}\n(+{delta})",
                     xy=(x, y), xytext=(x + 0.15, y + 1.5),
                     fontsize=8, color=colour, fontweight="bold",
                     arrowprops=dict(arrowstyle="->", color=colour,
                                     alpha=0.5, lw=1.0),
                     ha="left", va="bottom")

    # Secondary y-axis for generators
    ax1b = ax1.twinx()
    ax1b.bar(xs, gens_, width=0.3, alpha=0.15, color="#FF9800", label="generators")
    ax1b.set_ylabel("# ideal generators", fontsize=10, color="#FF9800")
    ax1b.tick_params(axis='y', labelcolor="#FF9800")

    ax1.set_xlabel("Number of families |F|", fontsize=11)
    ax1.set_ylabel("|V(I)|  (feasible assemblies)", fontsize=11)
    ax1.set_title("Growth of the Assembly Variety\nas families are added",
                  fontsize=12, fontweight="bold")
    ax1.set_xticks(xs)
    ax1.grid(True, alpha=0.2)
    ax1.legend(loc="upper left", fontsize=9)

    # ── Right panel: parametric extension ──
    if parametric_results:
        base_count = parametric_results.get("base_count", 20)
        ks = sorted(parametric_results["results_by_k"].keys())
        ext_counts = [parametric_results["results_by_k"][k]["extended_count"] for k in ks]
        expected = [base_count + k for k in ks]

        ax2.plot(ks, expected, "--", color="#999999", linewidth=1.5,
                 label=f"|V(I)| + k  (expected)", zorder=3)
        ax2.plot(ks, ext_counts, "s-", color="#E91E63", linewidth=2.0,
                 markersize=8, markeredgecolor="white", markeredgewidth=2,
                 label="|V(I')|  (computed)", zorder=5)

        # Fill the delta region
        ax2.fill_between(ks, base_count, ext_counts,
                         alpha=0.15, color="#E91E63")

        # Horizontal base line
        ax2.axhline(y=base_count, color="#2196F3", linewidth=1.5,
                    linestyle=":", alpha=0.7, label=f"|V(I)| = {base_count}")

        ax2.set_xlabel("k  (pairs in new family)", fontsize=11)
        ax2.set_ylabel("|V(I')|  (extended variety)", fontsize=11)
        ax2.set_title("Functorial Extension Theorem\n|V(I')| = |V(I)| + k",
                      fontsize=12, fontweight="bold")
        ax2.legend(loc="upper left", fontsize=9)
        ax2.grid(True, alpha=0.2)
    else:
        ax2.text(0.5, 0.5, "No parametric data", ha="center", va="center",
                 transform=ax2.transAxes)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


# =========================================================================
# 6. Selectivity Landscape
# =========================================================================

def plot_selectivity(
    growth_bounds: Dict,
    save_path: str = None,
    figsize: Tuple[float, float] = (10, 6),
) -> plt.Figure:
    """Visualise the selectivity ratio and the sandwich inequality.

    The selectivity σ = |V(I)| / (|F|·|H|²) measures how restrictive
    the chemistry is.  Low σ = highly selective, high σ = promiscuous.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # ── Left panel: sandwich inequality ──
    n_V = growth_bounds["n_variety"]
    lower = growth_bounds["lower_bound"]
    upper = growth_bounds["upper_bound"]

    ax1.barh(["Lower\n|F|", "Actual\n|V(I)|", "Upper\n|F|·|H|²"],
             [lower, n_V, upper],
             color=["#4CAF50", "#2196F3", "#FF5722"],
             alpha=0.7, edgecolor="white", linewidth=2)

    ax1.set_xlabel("Number of feasible assemblies", fontsize=10)
    ax1.set_title("Growth Rate Bounds (Theorem 6)\n"
                  f"|F| = {lower} \u2264 |V(I)| = {n_V} \u2264 |F|\u00b7|H|\u00b2 = {upper}",
                  fontsize=11, fontweight="bold")

    for i, (v, label) in enumerate([(lower, str(lower)), (n_V, str(n_V)),
                                     (upper, str(upper))]):
        ax1.text(v + upper * 0.02, i, label, va="center", fontsize=10, fontweight="bold")

    ax1.set_xlim(0, upper * 1.15)

    # ── Right panel: per-family selectivity ──
    fams = list(growth_bounds["family_selectivity"].keys())
    sigmas = [growth_bounds["family_selectivity"][f]["selectivity"] for f in fams]
    pairs = [growth_bounds["family_selectivity"][f]["pairs"] for f in fams]
    colours = [FAMILY_COLOURS.get(f, "#999999") for f in fams]

    bars = ax2.barh(fams, sigmas, color=colours, alpha=0.8,
                    edgecolor="white", linewidth=2)

    for i, (s, k) in enumerate(zip(sigmas, pairs)):
        ax2.text(s + 0.001, i, f"\u03c3 = {s:.4f}  (k={k})",
                 va="center", fontsize=9)

    ax2.set_xlabel("Selectivity ratio \u03c3 = |Pairs(f)| / |H|\u00b2", fontsize=10)
    ax2.set_title("Per-family Selectivity\n"
                  f"Global \u03c3 = {growth_bounds['selectivity_ratio']:.4f}",
                  fontsize=11, fontweight="bold")
    ax2.set_xlim(0, max(sigmas) * 1.6)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


# =========================================================================
# Master: generate all figures
# =========================================================================

def generate_all_figures(
    V: AssemblyVariety,
    output_dir: str = ".",
    required_pairs: Dict[str, List[Tuple[str, str]]] = None,
    theory_results: Dict = None,
) -> List[str]:
    """Generate all publication figures. Returns list of saved paths.

    Parameters
    ----------
    V : AssemblyVariety
        The variety to visualise (should be built from the complete config).
    output_dir : str
        Directory to save figures into.
    required_pairs : dict, optional
        Override for the interaction graph and fibre structure.
    theory_results : dict, optional
        Results from theory.prove_all() — needed for figures 5 and 6.
    """
    import os
    if required_pairs is None:
        required_pairs = V.required_pairs

    paths = []

    p = os.path.join(output_dir, "fig_interaction_graph.png")
    plot_interaction_graph(required_pairs, save_path=p)
    paths.append(p)
    plt.close()

    p = os.path.join(output_dir, "fig_variety_projection.png")
    plot_variety_projection(V, save_path=p)
    paths.append(p)
    plt.close()

    p = os.path.join(output_dir, "fig_fibre_structure.png")
    plot_fibre_structure(required_pairs, save_path=p)
    paths.append(p)
    plt.close()

    p = os.path.join(output_dir, "fig_variety_points.png")
    plot_variety_points(V, save_path=p)
    paths.append(p)
    plt.close()

    # Figures 5 and 6 require theory results
    if theory_results:
        if "unknown_family" in theory_results:
            p = os.path.join(output_dir, "fig_growth_extension.png")
            plot_growth_and_extension(
                theory_results["unknown_family"]["growth_curve"],
                theory_results["unknown_family"],
                save_path=p,
            )
            paths.append(p)
            plt.close()

        if "growth_bounds" in theory_results:
            p = os.path.join(output_dir, "fig_selectivity.png")
            plot_selectivity(theory_results["growth_bounds"], save_path=p)
            paths.append(p)
            plt.close()

    return paths
