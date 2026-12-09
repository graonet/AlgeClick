# Changelog

## arxiv-v1 — final freeze before arXiv submission

Manuscript: *Canonical forms of one-hot codes via blocker projections*
(arXiv category math.CO; secondary cs.DS, math.AC).

### Mathematical corrections

- **Neural ideal vs vanishing ideal (§3).** Added `Lemma 3.2` (a
  pseudo-monomial vanishing on `C` lies in `J_C`) and `Proposition 3.3`
  (`B ⊆ J_C` for one-hot codes, hence `I(C) = J_C`), so the canonical form is
  the same for both ideals. Verified by Gröbner reduction on five block
  profiles and on subcodes with inactive variables.
- **Inverted divisibility (local criterion).** The proof claimed that a proper
  divisor in `I` is divisible by an immediate one. Corrected: every proper
  divisor *divides* an immediate divisor, and ideal membership is preserved
  under multiplication.
- **Scope of the local criterion.** Parts (i)–(ii) of `Proposition 4.4` use only
  the residual hypergraph and divisibility, so they hold for any binary code;
  only the uniform stratification needs the one-hot structure. Stated
  explicitly.
- **Proposition 5.4** promoted from proof sketch to a full proof: bound on
  `|σ|`, deterministic enumeration order, the two degenerate blockers, the
  injection per fixed support, and the resulting input-and-output-polynomial
  bound on total time.
- **Lemma 2.2** now proved via the maximal ideals of the points and the
  Chinese Remainder Theorem, with the empty code handled separately.
- **Redundancy of `J_disj` (Remark 8.1).** Under the symmetric reactivity
  relation, handle disjointness follows from cross-reactivity: the two handles
  of an admissible triple are themselves an admissible pair. Verified by
  enumeration — all 96 ordered pairs of distinct-family triples sharing a
  handle are excluded by `J_cross` alone. The obsolete counterexample and the
  counts 700 / 652 were removed.
- **Blocker conventions** fixed explicitly: `b(∅) = {∅}`, `b({∅}) = ∅`. The
  projection identity is therefore not vacuous for the empty code. The two
  conventions were stated backwards inside the proof of `Proposition 5.4`,
  contradicting §6 of the same paper; corrected.
- **Quadratic count.** The 300 same-block quadratics presuppose that every
  variable is active; stated, and verified (all 42 are active).
- **Stratum `|σ| = 3`.** Its emptiness is a property of this instance, not a
  consequence of the stratification theorem. Corrected.
- **Examples 7.1 and 7.2.** Minimality now checked for all three factors, not
  only the negative ones.

### Complexity claims made consistent

Output volume is distinguished from running time throughout. The 95.62% figure
describes where the generators are, not a share of the computation. The
disclaimer about unbounded intermediate candidates was removed, since
`Proposition 5.4` bounds them. No claim of polynomial delay or of
fixed-parameter tractability is made.

### Editorial

Defensive framing and repeated novelty disclaimers removed; classical results
are attributed directly (clutter-minor duality to Cordovil–Fukuda–Moreira,
bounded-rank dualisation to Boros et al.). §8 renamed *Multi-step assembly: a
worked example*; its subsection now compares two reactivity models rather than
narrating a correction. §9 replaced by a conclusion, with the chemical
assumptions folded into the model definition. Notation: `d` for arity, `r` for
the number of families. Fixed a duplicated "and".

### Verification of the verification

An independent audit of the frozen PDF found two defects in the checking
apparatus itself, both now fixed:

- `reproduce_paper.py` tested `if not check_code(...)`, but `check_code`
  returns a 4-tuple and is always truthy, so the failure count over all
  154 512 code–assignment pairs was structurally pinned to zero. The check
  could not fail and was therefore worthless. It now unpacks the tuple, and a
  positive and a negative control (a deliberately truncated blocker) run
  alongside it, so a check that cannot fail is itself detected.
- `verify_blocker_projection.py` skipped the empty code as "vacuous". The
  identity in fact holds there non-vacuously — both sides reduce to `{∅}` —
  so the empty codes are now audited like any other.

Figure 2 still carried a "Hammersley–Clifford Interaction Graph" title baked
into the image, contradicting its own caption; regenerated. Figure 3 had three
pairs of colliding labels; regenerated with a column layout and a title that
names the quantity as output volume rather than cost.

### Reproducibility

New `reproduce/` package:

- `reproduce_paper.py` — recomputes every number in the manuscript and exits
  non-zero on disagreement. All checks pass.
- `emit_triples.py` — generates `TRIPLES.md` and `triples.tex` (the 30
  admissible triples) from `AlgeClick/encode.py`.
- `make_figures.py` — regenerates Figures 3 and 4 from the computed counts
  and cliques. The four-step protocol drawn in Figure 4 is extracted from the
  orthogonality graph, not written by hand.
- `run_all.sh` — runs everything and writes `reproduce/logs/`. Invoke with
  `bash`, not `python3`.

The exhaustive audit covers 4 368 one-hot codes and all 154 512
code–assignment pairs over the profiles (2,2), (2,2,2) and (2,3,2), including
the empty codes, with zero failures.

### Scope

The reactivity relation is the symmetric closure of the admissible-pair data,
a modelling assumption and not an experimental measurement. The conjugate in
Figure 1 is a hypothetical design. The combinatorial results are independent of
both.
