"""
algebra — Algebraic Varieties and Ideal Theory for Combinatorial Reaction Network Design

This package provides a general algebraic framework for constrained combinatorial
assembly problems, instantiated in bioorthogonal reaction networks.  The framework
reduces feasibility, optimality, and enumeration to canonical problems in
commutative algebra (ideal membership, Gröbner bases, Hilbert functions).

Mathematical overview
---------------------
Let F = {f₁, …, f_r}   be reaction‑family indicator variables,
    H = {h₁, …, h_m}   be source‑side handle indicators,
    H'= {h'₁, …, h'_m} be target‑side handle indicators.

The **assembly polynomial ring** is  R = k[F, H, H']  over a field k (default ℚ).

Three ideals carve out the feasible region:

  J_bool  = ⟨ x² − x  :  x ∈ F ∪ H ∪ H' ⟩        (Boolean constraints)
  J_sel   = ⟨ Σf − 1,  Σh − 1,  Σh' − 1 ⟩         (exactly‑one selection)
  K_compat= ⟨ f_i · h_a · h'_b : (a,b) ∉ Pairs(i) ⟩ (chemical compatibility)

The **assembly ideal** is  I = J_bool + J_sel + K_compat.

V(I) ∩ {0,1}^n  is in bijection with the set of feasible (family, h, h')
triples — the abstract assembly space of click chemistry.  The framework
is invariant to the particular application (ADCs, bioconjugation, surface
labelling, etc.) and depends only on the combinatorial compatibility
structure of reaction families and reactive‑group handles.

Modules
-------
ring          Polynomial ring construction and variable‑scheme management.
constraints   Ideal generators: J_bool, J_sel, K_compat, and extensions.
assembly      High‑level AssemblyVariety: Gröbner bases, feasibility, enumeration.
encode        Bridge from ClickChem config.py data to algebraic objects.
theory        Formal proofs: feasibility correspondence, functorial extension,
              fibre decomposition, growth bounds, radicality, parametric analysis.
elimination   Elimination ideals: reaction graph ideal, active family ideal,
              handle diagnosticity theorem, primary decomposition, layered filtration.
statistics    Algebraic statistics: design matrix, log‑linear model on V(I),
              toric ideal (2 binomials from Oxime–Hydrazone carbonyl exchange),
              sufficient statistics, ML degree bounds.
multistep     Multi‑step assembly ideal I^(k), orthogonality graph G_⊥,
              orthogonality sequence, bottleneck corridor analysis,
              maximum orthogonal multiplicity ω(G_⊥) = 4.
visualise     Publication figures: HC graph, fibre structure, variety projections.
geometry      Polyhedral geometry: Newton polytope, conv(V(I)), face lattice,
              normal fan, 1‑skeleton — the geometric invariants of the variety.
"""

__version__ = "0.1.0-dev"
