"""Recompute every number reported in the arXiv manuscript.

Canonical forms of one-hot codes via blocker projections.

Each check prints the value found and the value claimed in the paper, and the
script exits non-zero if any of them disagree.  Nothing is hardcoded except the
claimed values themselves, which are the assertions under test.

Usage:  python3 reproduce/reproduce_paper.py
"""
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from AlgeClick.canonical_form import (  # noqa: E402
    build_instance, canonical_form, residual, minimal_transversals,
    partial_assignments, orthogonality_sequence,
)
from AlgeClick.encode import (  # noqa: E402
    DEFAULT_REQUIRED_PAIRS as PAIRS, DEFAULT_FAMILIES as FAMILIES,
)

FAILURES = []


def check(label, found, claimed):
    ok = found == claimed
    print("  %-58s %-14s %s" % (label, found, "OK" if ok else
                                "MISMATCH (paper: %s)" % (claimed,)))
    if not ok:
        FAILURES.append((label, found, claimed))
    return ok


def section(title):
    print("\n" + title)
    print("-" * len(title))


def triples():
    return list(dict.fromkeys(
        (f, a, b) for f in FAMILIES for (a, b) in PAIRS.get(f, [])))


def main():
    print(__doc__.splitlines()[0])
    print("=" * 72)

    names, blocks, code = build_instance()
    T = triples()

    section("Section 2: the encoding (Example 2.4)")
    check("families r", len(FAMILIES), 8)
    check("handles m", len(blocks["H"]), 17)
    check("admissible triples |C|", len(T), 30)
    check("variables n = r + 2m", len(names), 42)
    check("codewords", len(code), 30)
    check("all codewords have support 3", {len(v) for v in code}, {3})
    active = set().union(*code)
    check("active variables", len(active), 42)

    section("Section 3: same-block quadratics")
    nq = sum(len(m) * (len(m) - 1) // 2 for m in blocks.values())
    check("same-block quadratics over active variables", nq, 300)

    section("Section 7: canonical form of the eight-family instance")
    cf, diag = canonical_form(names, blocks, code)
    structural = [g for g in cf if g[2] == "structural"]
    strata = {}
    for sigma, tau, kind in cf:
        if kind != "residual":
            continue
        strata.setdefault(len(sigma), []).append((sigma, tau))
    residual_total = sum(len(v) for v in strata.values())
    check("structural generators (same-block quadratics)",
          len(structural), 300)
    check("residual generators", residual_total, 14552)
    check("total generators", len(cf), 14852)
    for k, claimed in [(0, 13915), (1, 128), (2, 509), (3, 0)]:
        check("stratum |sigma| = %d" % k, len(strata.get(k, [])), claimed)
    pa = partial_assignments(blocks)
    counts = {}
    for sigma in pa:
        counts[len(sigma)] = counts.get(len(sigma), 0) + 1
    for k, claimed in [(0, 1), (1, 42), (2, 561), (3, 2312)]:
        check("partial assignments with |sigma| = %d" % k,
              counts.get(k, 0), claimed)
    check("tractable strata yield", residual_total - 13915, 637)
    pct = round(100.0 * 13915 / residual_total, 2)
    check("share of residual output in the dualisation stratum",
          pct, 95.62)
    tau0 = [len(tau) for sigma, tau in strata.get(0, [])]
    check("|tau| range in stratum |sigma| = 0",
          (min(tau0), max(tau0)), (7, 24))

    section("Section 6: exhaustive verification of Theorem 5.1")
    from AlgeClick.verify_blocker_projection import check_code, make_blocks
    total_codes = total_pairs = failures = 0
    for profile in [(2, 2), (2, 2, 2), (2, 3, 2)]:
        n = sum(profile)
        nm, bl = make_blocks(profile)
        words = [frozenset(s) for s in
                 itertools.product(*[list(b) for b in bl.values()])]
        npa = sum(1 for _ in partial_assignments(bl))
        ncodes = nfail = 0
        for r in range(len(words) + 1):
            for sub in itertools.combinations(words, r):
                ncodes += 1
                # check_code returns a 4-tuple; unpack it. Testing the tuple
                # itself is always truthy and would make this check vacuous.
                holds, nsig, _, notes = check_code(nm, bl, list(sub))
                if not holds or nsig != npa:
                    nfail += 1
        check("profile %s: codes" % (profile,), ncodes, 2 ** len(words))
        check("profile %s: partial assignments each" % (profile,), npa,
              {(2, 2): 9, (2, 2, 2): 27, (2, 3, 2): 36}[profile])
        check("profile %s: failures" % (profile,), nfail, 0)
        total_codes += ncodes
        total_pairs += ncodes * npa
        failures += nfail
    check("total codes", total_codes, 4368)
    check("total code-assignment pairs", total_pairs, 154512)
    check("total failures", failures, 0)

    section("Control: the audit can detect a violation")
    # A check that cannot fail is not a check. Corrupt the blocker on purpose
    # and confirm check_code reports it. If this control passes, the
    # exhaustive audit above is vacuous and the script aborts.
    import AlgeClick.verify_blocker_projection as vbp
    nm, bl = make_blocks((2, 2))
    words = [frozenset(s) for s in
             itertools.product(*[list(b) for b in bl.values()])]
    good, _, _, _ = vbp.check_code(nm, bl, words)
    check("unmutated code passes (positive control)", good, True)
    original = vbp.minimal_transversals
    try:
        vbp.minimal_transversals = lambda edges: original(edges)[:1]
        bad, _, _, _ = vbp.check_code(nm, bl, words)
    finally:
        vbp.minimal_transversals = original
    check("code with a truncated blocker fails (negative control)",
          bad, False)

    section("Section 8: multi-step assembly")
    counts, omega, trip, _ = orthogonality_sequence(symmetric=True)
    seq = list(counts)
    check("clique counts N_k, k = 1..5", seq[:5], [30, 312, 1280, 1536, 0])
    check("clique number omega", omega, 4)
    check("triples enumerated for the clique search", len(trip), 30)
    check("ordered two-step points 2! N_2", 2 * seq[1], 624)

    section("Remark 8.1: redundancy of the disjointness ideal")
    A = set((a, b) for f in FAMILIES for (a, b) in PAIRS.get(f, []))
    Asym = A | {(b, a) for (a, b) in A}
    shared = uncovered = 0
    for u, v in itertools.permutations(T, 2):
        if u[0] == v[0] or not ({u[1], u[2]} & {v[1], v[2]}):
            continue
        shared += 1
        if not any((x, y) in Asym
                   for x in (u[1], u[2]) for y in (v[1], v[2])):
            uncovered += 1
    check("ordered pairs sharing a handle", shared, 96)
    check("of those, not excluded by J_cross", uncovered, 0)

    section("Examples 7.1 and 7.2: minimality of all three factors")
    idx = {nm: i for i, nm in enumerate(names)}

    def in_ideal(sigma, tau):
        res = residual(code, frozenset(sigma))
        if any(len(e) == 0 for e in res):
            return True
        return all(set(tau) & set(e) for e in res)

    sp, az = idx[("F", "SPAAC")], [idx[("H", "azide")], idx[("T", "azide")]]
    check("f_SPAAC (1-h_azide)(1-t_azide) in I", in_ideal([sp], az), True)
    check("  drop f_SPAAC leaves the ideal", in_ideal([], az), False)
    for t in az:
        check("  drop %s leaves the ideal" % (names[t],),
              in_ideal([sp], [x for x in az if x != t]), False)
    cu, ha, ta = idx[("F", "CuAAC")], idx[("H", "azide")], idx[("T", "alkyne")]
    check("f_CuAAC h_azide (1-t_alkyne) in I", in_ideal([cu, ha], [ta]), True)
    check("  drop f_CuAAC leaves the ideal", in_ideal([ha], [ta]), False)
    check("  drop h_azide leaves the ideal", in_ideal([cu], [ta]), False)
    check("  drop (1-t_alkyne) leaves the ideal",
          in_ideal([cu, ha], []), False)

    section("Section 6: blocker conventions")
    check("b(empty hypergraph) = {empty set}",
          minimal_transversals([]), [frozenset()])
    check("b({empty edge}) = empty", minimal_transversals([frozenset()]), [])

    print("\n" + "=" * 72)
    if FAILURES:
        print("%d MISMATCH(ES):" % len(FAILURES))
        for label, found, claimed in FAILURES:
            print("  %s: found %s, paper says %s" % (label, found, claimed))
        return 1
    print("All reported values reproduced.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
