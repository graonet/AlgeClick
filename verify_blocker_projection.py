"""Exhaustive verification of the blocker projection identity.

For a one-hot code C on blocks B_1,...,B_d, write H for the hypergraph of its
supports, b(H) for the blocker (the minimal transversals of H), and for a
partial assignment sigma let D_sigma be the alternatives inside the assigned
blocks and U_sigma the union of the unassigned blocks. The identity under test
is

    b(Res(sigma)) = min_subseteq { T ∩ U_sigma : T in b(H), T ∩ sigma = ∅ }.

It is an instance of classical clutter minor duality --- Res(sigma) is the
minor (H \\ D_sigma) / sigma, and blockers exchange deletion and contraction ---
and is not claimed here as a new result. What this script establishes is that
the identity holds for *every* one-hot code of the sizes enumerated, so that a
single global dualisation determines every residual blocker by projection.

Two conventions must be kept apart, and getting them wrong is the usual source
of error: a hypergraph with no edges has the empty set as its unique minimal
transversal, whereas a hypergraph containing the empty edge has none.

Exhaustive coverage: every subcode of the full product, for block profiles
(2,2), (2,2,2) and (2,3,2) --- 16 + 256 + 4096 = 4368 codes.

    python3 AlgeClick/verify_blocker_projection.py
"""

from __future__ import annotations

import itertools
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from AlgeClick.canonical_form import (                           # noqa: E402
    build_instance, residual, minimal_transversals, partial_assignments,
    canonical_form,
)

PROFILES = [(2, 2), (2, 2, 2), (2, 3, 2)]


def make_blocks(profile):
    blocks, names, k = {}, [], 0
    for bi, size in enumerate(profile):
        label = chr(65 + bi)
        blocks[label] = list(range(k, k + size))
        names += [(label, j) for j in range(size)]
        k += size
    return names, blocks


def minimalise(sets):
    out = []
    for t in sorted(set(sets), key=len):
        if not any(s <= t for s in out):
            out.append(t)
    return sorted(out, key=lambda x: (len(x), sorted(x)))


def check_code(names, blocks, code):
    """-> (identity_holds, n_sigmas, |b(H)|, notes)."""
    H = [frozenset(v) for v in code]
    bH = minimal_transversals(H)
    notes = []
    for sigma in partial_assignments(blocks):
        assigned = {b for b in blocks if any(i in sigma for i in blocks[b])}
        U = frozenset(i for b in blocks if b not in assigned for i in blocks[b])
        lhs = minimalise(minimal_transversals(residual(code, sigma)))
        rhs = minimalise([frozenset(T & U) for T in bH if not (T & sigma)])
        if lhs != rhs:
            notes.append((sorted(sigma), len(lhs), len(rhs)))
            return False, 0, len(bH), notes
    return True, sum(1 for _ in partial_assignments(blocks)), len(bH), notes


def main():
    t0 = time.time()
    total = failures = 0
    empty_code_cases = 0
    print("blocker projection identity, exhaustive over one-hot subcodes\n")
    print("%-10s %8s %10s %10s" % ("profile", "codes", "checked", "failures"))
    for profile in PROFILES:
        names, blocks = make_blocks(profile)
        full = [frozenset(c) for c in
                itertools.product(*[blocks[k] for k in sorted(blocks)])]
        n_codes = fails = 0
        for r in range(len(full) + 1):
            for sub in itertools.combinations(full, r):
                code = list(sub)
                n_codes += 1
                if not code:
                    # C empty: I(C) = R and CF = {1}, but the projection
                    # identity is NOT vacuous here: with b(empty) = {empty set}
                    # both sides reduce to {empty set} for every sigma. It is
                    # checked like any other code and also counted separately.
                    empty_code_cases += 1
                ok, _, _, notes = check_code(names, blocks, code)
                if not ok:
                    fails += 1
                    print("   FAILURE, profile %s, code %s: %s"
                          % (profile, [sorted(e) for e in code], notes))
        total += n_codes
        failures += fails
        print("%-10s %8d %10d %10d"
              % ("x".join(map(str, profile)), n_codes, n_codes, fails))

    print("\ntotal codes enumerated : %d" % total)
    print("of which empty codes (checked, not skipped) : %d" % empty_code_cases)
    print("failures : %d" % failures)
    print("elapsed  : %.1f s" % (time.time() - t0))

    # the chemical instance
    names, blocks, code = build_instance()
    ok, nsig, nb, notes = check_code(names, blocks, code)
    print("\nchemical instance 8/17/30: |b(H)| = %d, sigmas = %d, identity %s"
          % (nb, nsig, "HOLDS" if ok else "FAILS"))

    gens, diag = canonical_form(names, blocks, code)
    res = [g for g in gens if g[2] == "residual"]
    stru = [g for g in gens if g[2] == "structural"]
    from collections import Counter
    bys = Counter(len(s) for s, t, k in res)
    print("  canonical form: %d total = %d structural + %d residual"
          % (len(gens), len(stru), len(res)))
    for k in sorted(bys):
        print("    |sigma| = %d : %6d" % (k, bys[k]))
    share = 100.0 * bys.get(0, 0) / max(1, len(res))
    print("  stratum 0 carries %.2f%% of the residual output "
          "(this is a share of OUTPUT, not of runtime)" % share)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
