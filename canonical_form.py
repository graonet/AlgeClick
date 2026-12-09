"""Canonical form of a one-hot assembly ideal, computed exactly.

Single source of truth for every count reported in the manuscript. Nothing here
is hard-coded: the instance is read from `AlgeClick.encode`, and each table is
regenerated from the computation.

The criterion implemented is the local one. A pseudo-monomial
`p(sigma, tau) = x_sigma * prod_{j in tau}(1 - x_j)` lies in CF(I(C)) exactly
when

  (i)  tau is a *minimal* transversal of Res(sigma), and
  (ii) for every i in sigma, tau is *not* a transversal of Res(sigma \\ {i}).

(i) says no negative factor can be dropped; (ii) says no positive factor can.
Together they are minimality under divisibility, and they are checkable one
candidate at a time, which is what makes the computation certifiable rather
than merely exhaustive.

Two hypergraphs must be kept apart and are a standing source of error:
an empty hypergraph (no edges) has the empty set as its unique minimal
transversal, whereas a hypergraph *containing* the empty edge has no
transversal at all.

Run as a script to print every table the manuscript reports.
"""

from __future__ import annotations

import itertools
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from AlgeClick.encode import (                                   # noqa: E402
    DEFAULT_REQUIRED_PAIRS as PAIRS,
    DEFAULT_FAMILIES as FAMILIES,
    DEFAULT_HANDLES as HANDLES,
)

__all__ = [
    "build_instance", "residual", "minimal_transversals",
    "canonical_form", "orthogonality_sequence",
]


# --------------------------------------------------------------------------
# the instance
# --------------------------------------------------------------------------

def build_instance(pairs=None, families=None, handles=None):
    """-> (names, blocks, code). `names[i]` is ('F'|'H'|'T', label)."""
    pairs = PAIRS if pairs is None else pairs
    families = FAMILIES if families is None else families
    handles = HANDLES if handles is None else handles

    names = ([("F", f) for f in families]
             + [("H", h) for h in handles]
             + [("T", h) for h in handles])
    idx = {nm: i for i, nm in enumerate(names)}
    blocks = {}
    for i, (b, _) in enumerate(names):
        blocks.setdefault(b, []).append(i)

    code = []
    for f in families:
        for (a, b) in pairs.get(f, []):
            code.append(frozenset({idx[("F", f)], idx[("H", a)], idx[("T", b)]}))
    return names, blocks, list(dict.fromkeys(code))


def residual(code, sigma):
    """Res(sigma): the supports of the codewords extending sigma, minus sigma."""
    return [frozenset(v - sigma) for v in code if sigma <= v]


# --------------------------------------------------------------------------
# minimal transversals, by Berge's incremental construction
# --------------------------------------------------------------------------

def minimal_transversals(edges):
    """All minimal transversals of a hypergraph given as a list of frozensets.

    No edges  -> the empty set is the unique minimal transversal.
    Empty edge present -> no transversal exists; returns [].
    """
    edges = list(dict.fromkeys(edges))
    if any(len(e) == 0 for e in edges):
        return []
    trans = [frozenset()]
    for e in edges:
        grown = []
        for t in trans:
            if t & e:
                grown.append(t)
            else:
                grown.extend(t | {v} for v in e)
        # keep only the minimal ones
        grown = list(dict.fromkeys(grown))
        grown.sort(key=len)
        minimal = []
        for t in grown:
            if not any(s <= t for s in minimal):
                minimal.append(t)
        trans = minimal
    return trans


# --------------------------------------------------------------------------
# the canonical form
# --------------------------------------------------------------------------

def partial_assignments(blocks):
    """Every choice of at most one variable per block, as a frozenset."""
    options = [[None] + blocks[b] for b in sorted(blocks)]
    for combo in itertools.product(*options):
        yield frozenset(x for x in combo if x is not None)


def canonical_form(names, blocks, code):
    """-> (generators, diagnostics).

    `generators` is a list of (sigma, tau, kind) with kind in
    {'structural', 'residual'}. Structural generators are the same-block
    quadratics forced by the one-hot encoding; they say nothing about Pairs.
    """
    active = set().union(*code) if code else set()
    gens = []

    # structural: x_i x_j for i != j in one block, both active.
    # (if a variable is inactive, x_i alone already lies in the ideal and
    #  divides every candidate containing it, so the quadratic is not minimal)
    for b, members in blocks.items():
        act = [i for i in members if i in active]
        for i, j in itertools.combinations(sorted(act), 2):
            gens.append((frozenset({i, j}), frozenset(), "structural"))
    for i in range(len(names)):
        if i not in active:
            gens.append((frozenset({i}), frozenset(), "structural"))

    # residual: one local test per candidate
    for sigma in partial_assignments(blocks):
        res = residual(code, sigma)
        for tau in minimal_transversals(res):
            if not sigma and not tau:
                continue
            # (ii) no positive factor may be dropped
            drop_ok = True
            for i in sigma:
                smaller = residual(code, sigma - {i})
                if all(tau & e for e in smaller):      # tau still a transversal
                    drop_ok = False
                    break
            if drop_ok:
                gens.append((sigma, frozenset(tau), "residual"))

    # global minimality across the two families of candidates
    gens.sort(key=lambda g: (len(g[0]) + len(g[1]), len(g[0])))
    kept = []
    for (s, t, kind) in gens:
        if any(s2 <= s and t2 <= t and (s2, t2) != (s, t) for (s2, t2, _) in kept):
            continue
        kept.append((s, t, kind))

    diag = {
        "n": len(names),
        "codewords": len(code),
        "partial_assignments": sum(1 for _ in partial_assignments(blocks)),
        "active_variables": len(active),
    }
    return kept, diag


# --------------------------------------------------------------------------
# multi-step orthogonality
# --------------------------------------------------------------------------

def orthogonality_sequence(pairs=None, families=None, symmetric=True,
                           native=False, maxk=8):
    """Clique counts N_k of the orthogonality graph.

    symmetric=True  : no admissible pair between ANY two of the four handles
                      of the two triples. This is the model adopted in the
                      paper: a reactive pair is reactive whichever role each
                      handle happens to play.
    symmetric=False : the oriented model, checking only source-against-target.
                      Reported for comparison; it admits a fifth step that
                      cross-reacts through two same-role pairs.
    native=True     : two families interfere when their whole handle
                      repertoires overlap.
    """
    pairs = PAIRS if pairs is None else pairs
    families = FAMILIES if families is None else families
    triples = list(dict.fromkeys(
        (f, a, b) for f in families for (a, b) in pairs.get(f, [])))
    admissible = set((a, b) for f in families for (a, b) in pairs.get(f, []))
    repertoire = {f: set(h for p in pairs.get(f, []) for h in p) for f in families}

    def reactive(x, y):
        return (x, y) in admissible or (y, x) in admissible

    def ok(u, v):
        if u[0] == v[0]:
            return False
        if native:
            return not (repertoire[u[0]] & repertoire[v[0]])
        if {u[1], u[2]} & {v[1], v[2]}:
            return False
        if symmetric:
            return not any(reactive(x, y)
                           for x in (u[1], u[2]) for y in (v[1], v[2]))
        return (u[1], v[2]) not in admissible and (v[1], u[2]) not in admissible

    seq = []
    for k in range(1, maxk + 1):
        c = sum(1 for S in itertools.combinations(triples, k)
                if all(ok(x, y) for x, y in itertools.combinations(S, 2)))
        seq.append(c)
        if c == 0:
            break
    omega = len(seq) - 1 if seq[-1] == 0 else len(seq)
    return seq, omega, triples, ok


def _fmt(names, sigma, tau):
    pos = " ".join("%s:%s" % names[i] for i in sorted(sigma))
    neg = " ".join("(1-%s:%s)" % names[i] for i in sorted(tau))
    return (pos + (" " if pos and neg else "") + neg) or "1"


def main():
    names, blocks, code = build_instance()
    gens, diag = canonical_form(names, blocks, code)

    print("instance: n = %(n)d, |C| = %(codewords)d, "
          "partial assignments = %(partial_assignments)d" % diag)
    print()

    res = [g for g in gens if g[2] == "residual"]
    stru = [g for g in gens if g[2] == "structural"]
    print("CANONICAL FORM: %d minimal generators" % len(gens))
    print("  structural (one-hot, say nothing about Pairs): %d" % len(stru))
    print("  residual   (carry the content of Pairs)      : %d" % len(res))
    print()

    print("by stratum |sigma|:")
    bys = Counter(len(s) for s, t, k in res)
    for k in sorted(bys):
        how = {0: "hypergraph dualisation", 1: "minimal vertex covers",
               2: "closed form", 3: "closed form"}[k]
        print("   |sigma| = %d : %5d   (%s)" % (k, bys[k], how))
    print()

    print("by shape (|sigma|,|tau|), residual generators only:")
    for shape, c in sorted(Counter((len(s), len(t)) for s, t, k in res).items()):
        print("   %-8s %5d" % (str(shape), c))
    print()

    print("the sigma = empty stratum, which a complete CF may not omit:")
    for s, t, k in res:
        if not s:
            print("   %s" % _fmt(names, s, t))
    print()

    for label, kw in (("symmetric (adopted)   ", dict(symmetric=True)),
                      ("oriented  (comparison)", dict(symmetric=False)),
                      ("native", dict(native=True))):
        seq, omega, _, _ = orthogonality_sequence(**kw)
        print("%-24s N_k = %-32s omega = %d" % (label, seq, omega))


if __name__ == "__main__":
    main()
