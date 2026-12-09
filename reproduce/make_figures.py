"""Regenerate the computed figures of the manuscript from the instance data.

Writes elsevier/fig_stratification.pdf and elsevier/fig_orthogonality_new.pdf.
Every number drawn is recomputed here; none is typed in.

Usage:  python3 reproduce/make_figures.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(ROOT))

from AlgeClick.canonical_form import (  # noqa: E402
    build_instance, canonical_form, partial_assignments, orthogonality_sequence,
)

OUT = os.path.join(ROOT, "elsevier")


def stratification_figure():
    names, blocks, code = build_instance()
    cf, _ = canonical_form(names, blocks, code)
    gens, subs = {}, {}
    for sigma, tau, kind in cf:
        if kind == "residual":
            gens[len(sigma)] = gens.get(len(sigma), 0) + 1
    for sigma in partial_assignments(blocks):
        subs[len(sigma)] = subs.get(len(sigma), 0) + 1
    ks = sorted(subs)

    rows = [
        (r"$|\sigma| = 0$", "3-uniform", "hypergraph dualisation"),
        (r"$|\sigma| = 1$", "graph", "minimal vertex covers"),
        (r"$|\sigma| = 2$", "singletons", "unique: their union"),
        (r"$|\sigma| = 3$", "empty or $\\{\\emptyset\\}$", "closed form"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 3.6),
                                   gridspec_kw={"width_ratios": [1.35, 1]})

    ax1.axis("off")
    # generous, non-overlapping column origins
    cols = [0.00, 0.17, 0.42, 0.74]
    head = ["", r"$\mathrm{Res}(\sigma)$", "minimal transversals via", "cost"]
    for x, h in zip(cols, head):
        ax1.text(x, 0.88, h, fontsize=10, color="#555555", va="center")
    ax1.plot([0, 1.0], [0.80, 0.80], color="#999999", lw=0.8)
    costs = [("one subproblem", "#B03030"),
             ("polynomial delay", "#B07820"),
             ("closed form", "#2E7D32"),
             ("closed form", "#2E7D32")]
    for i, (lab, typ, via) in enumerate(rows):
        y = 0.66 - i * 0.18
        ax1.text(cols[0], y, lab, fontsize=10.5, va="center")
        ax1.text(cols[1], y, typ, fontsize=10, style="italic", va="center")
        ax1.text(cols[2], y, via, fontsize=10, va="center")
        ax1.text(cols[3], y, costs[i][0], fontsize=10, va="center",
                 color=costs[i][1], fontweight="bold")
    ax1.text(cols[0], -0.08, r"edge size $= 3 - |\sigma|$",
             fontsize=9.5, style="italic", color="#555555")
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.15, 1.0)

    w = 0.38
    xs = range(len(ks))
    ax2.bar([x - w / 2 for x in xs], [subs[k] for k in ks], w,
            label="subproblems", color="#AEC6E8")
    ax2.bar([x + w / 2 for x in xs], [gens.get(k, 0) for k in ks], w,
            label="generators", color="#1F4E79")
    ax2.set_yscale("symlog", linthresh=1)
    ax2.set_xticks(list(xs))
    ax2.set_xticklabels([r"$|\sigma| = %d$" % k for k in ks], fontsize=9.5)
    ax2.set_ylabel("count (log)", fontsize=9.5)
    ax2.set_title("output volume by stratum, not running time", fontsize=10.5)
    ax2.legend(fontsize=9, frameon=False)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(w_pad=2.5)
    path = os.path.join(OUT, "fig_stratification.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote %s  (generators %s, subproblems %s)"
          % (path, [gens.get(k, 0) for k in ks], [subs[k] for k in ks]))


def find_max_clique(triples, adjacent, size):
    """Extract one clique of the given size; raise if none exists."""
    import itertools
    for combo in itertools.combinations(triples, size):
        if all(adjacent(u, v) for u, v in itertools.combinations(combo, 2)):
            return list(combo)
    raise AssertionError("no clique of size %d found" % size)


def orthogonality_figure():
    sym, omega_s, triples, adjacent = orthogonality_sequence(symmetric=True)
    ori, omega_o, _, _ = orthogonality_sequence(symmetric=False)
    max_clique = find_max_clique(triples, adjacent, omega_s)
    print("maximum clique (size %d) read from the data: %s"
          % (omega_s, max_clique))
    sym, ori = list(sym), list(ori)
    n = max(len(sym), len(ori))
    sym += [0] * (n - len(sym))
    ori += [0] * (n - len(ori))
    ks = list(range(1, n + 1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 3.4),
                                   gridspec_kw={"width_ratios": [1, 1.1]})

    ax1.plot(ks, [v if v else float("nan") for v in sym], "o-",
             color="#1F4E79", lw=2, label="symmetric (adopted)")
    ax1.plot(ks, [v if v else float("nan") for v in ori], "s:",
             color="#B07820", lw=1.8, label="oriented (comparison)")
    ax1.set_yscale("log")
    ax1.set_xticks(ks)
    ax1.set_xlabel(r"$k$ (steps)", fontsize=10)
    ax1.set_ylabel(r"$N_k$ (log)", fontsize=10)
    ax1.set_title(r"clique counts; $\omega = %d$ and $%d$"
                  % (omega_s, omega_o), fontsize=10.5)
    ax1.legend(fontsize=9, frameon=False)
    ax1.spines[["top", "right"]].set_visible(False)

    ax2.axis("off")
    ax2.set_title("a maximum orthogonal protocol (symmetric relation)",
                  fontsize=10.5)
    steps = [(str(i + 1), f, "%s + %s" % (x.replace("_", " "),
                                          y.replace("_", " ")))
             for i, (f, x, y) in enumerate(max_clique)]
    for i, (num, fam, handles) in enumerate(steps):
        y = 0.80 - i * 0.20
        ax2.add_patch(plt.Rectangle((0.02, y - 0.065), 0.08, 0.13,
                                    facecolor="#1F4E79", edgecolor="none"))
        ax2.text(0.06, y, num, color="white", ha="center", va="center",
                 fontsize=10, fontweight="bold")
        ax2.text(0.15, y, fam, fontsize=10, va="center", fontweight="bold")
        ax2.text(0.47, y, handles, fontsize=9.5, va="center", color="#444444")
    ax2.text(0.02, 0.02,
             "the fifth step admitted by the oriented relation cross-reacts\n"
             "with step 4 through two same-role pairs",
             fontsize=9, style="italic", color="#B03030")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(-0.05, 1)

    fig.tight_layout(w_pad=2.0)
    path = os.path.join(OUT, "fig_orthogonality_new.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote %s  (symmetric %s, oriented %s)" % (path, sym, ori))


if __name__ == "__main__":
    stratification_figure()
    orthogonality_figure()
