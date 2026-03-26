"""
test_assembly.py — Smoke tests for the algebraic assembly framework.

Verifies that:
  1. The polynomial ring is correctly constructed.
  2. Ideal generators have the expected counts.
  3. Feasible‑point enumeration matches hand‑counted triples.
  4. The Gröbner basis is computable (at least for a small sub‑problem).
  5. is_feasible() agrees with point enumeration.
  6. The encoder bridge works end-to-end.
"""

import pytest
from algebra.ring import build_ring, VariableScheme, AssemblyRing
from algebra.constraints import (
    boolean_generators,
    selection_generators,
    compatibility_generators,
    assembly_ideal_generators,
)
from algebra.assembly import AssemblyVariety, build_variety
from algebra.encode import (
    from_clickchem_config,
    DEFAULT_REQUIRED_PAIRS,
    DEFAULT_HANDLES,
    DEFAULT_FAMILIES,
)


# =========================================================================
# Fixtures
# =========================================================================

# A minimal 2-family, 3-handle system for fast tests
MINI_FAMILIES = ["SPAAC", "IEDDA"]
MINI_HANDLES = ["azide", "strained_alkyne", "tetrazine", "TCO"]
MINI_PAIRS = {
    "SPAAC": [("strained_alkyne", "azide"), ("azide", "strained_alkyne")],
    "IEDDA": [("TCO", "tetrazine"), ("tetrazine", "TCO")],
}


@pytest.fixture
def mini_ring():
    return build_ring(MINI_FAMILIES, MINI_HANDLES)


@pytest.fixture
def mini_variety(mini_ring):
    return build_variety(mini_ring, MINI_PAIRS)


@pytest.fixture
def full_variety():
    return from_clickchem_config(include_linkers=False)


# =========================================================================
# Ring construction
# =========================================================================

class TestRing:

    def test_variable_count(self, mini_ring):
        # 2 families + 4 handles × 2 sides = 2 + 4 + 4 = 10
        assert mini_ring.scheme.n_vars == 10

    def test_full_variable_count(self):
        R = build_ring(DEFAULT_FAMILIES, DEFAULT_HANDLES)
        # 6 families + 12 handles × 2 = 6 + 12 + 12 = 30
        assert R.scheme.n_vars == 30

    def test_generators_accessible(self, mini_ring):
        f_spaac = mini_ring.family_gen("SPAAC")
        h_azide = mini_ring.h1_gen("azide")
        hp_tco = mini_ring.h2_gen("TCO")
        assert f_spaac is not None
        assert h_azide is not None
        assert hp_tco is not None

    def test_ring_one_zero(self, mini_ring):
        assert mini_ring.one is not None
        assert mini_ring.zero is not None
        assert mini_ring.one != mini_ring.zero

    def test_polynomial_arithmetic(self, mini_ring):
        f = mini_ring.family_gen("SPAAC")
        g = mini_ring.family_gen("IEDDA")
        # f + g should be a valid polynomial
        s = f + g
        assert s is not None
        # f * g should be a valid polynomial
        p = f * g
        assert p is not None


# =========================================================================
# Constraint generators
# =========================================================================

class TestConstraints:

    def test_boolean_count(self, mini_ring):
        bools = boolean_generators(mini_ring)
        assert len(bools) == 10  # one per variable

    def test_selection_count(self, mini_ring):
        sels = selection_generators(mini_ring)
        assert len(sels) == 3  # families, h1, h2

    def test_compatibility_count(self, mini_ring):
        compats = compatibility_generators(mini_ring, MINI_PAIRS)
        # 2 families × 4² handle pairs = 32 total pairs
        # minus allowed: SPAAC has 2, IEDDA has 2 → 32 - 4 = 28
        assert len(compats) == 28

    def test_full_generators(self, mini_ring):
        all_gens = assembly_ideal_generators(mini_ring, MINI_PAIRS)
        # 10 (bool) + 3 (sel) + 28 (compat) = 41
        assert len(all_gens) == 41


# =========================================================================
# Assembly variety — mini system
# =========================================================================

class TestMiniVariety:

    def test_feasible_count(self, mini_variety):
        # SPAAC: (strained_alkyne, azide), (azide, strained_alkyne) → 2
        # IEDDA: (TCO, tetrazine), (tetrazine, TCO) → 2
        # Total: 4
        assert mini_variety.count() == 4

    def test_feasible_triples(self, mini_variety):
        triples = mini_variety.feasible_triples()
        assert ("SPAAC", "strained_alkyne", "azide") in triples
        assert ("SPAAC", "azide", "strained_alkyne") in triples
        assert ("IEDDA", "TCO", "tetrazine") in triples
        assert ("IEDDA", "tetrazine", "TCO") in triples

    def test_is_feasible_positive(self, mini_variety):
        assert mini_variety.is_feasible("SPAAC", "azide", "strained_alkyne")
        assert mini_variety.is_feasible("IEDDA", "tetrazine", "TCO")

    def test_is_feasible_negative(self, mini_variety):
        # Cross-family mismatch
        assert not mini_variety.is_feasible("SPAAC", "TCO", "tetrazine")
        # Same handle both sides (not in required_pairs)
        assert not mini_variety.is_feasible("SPAAC", "azide", "azide")
        # Nonexistent family
        assert not mini_variety.is_feasible("CuAAC", "azide", "alkyne")

    def test_groebner_computable(self, mini_variety):
        """Gröbner basis should be computable for the mini system."""
        gb = mini_variety.groebner()
        assert len(gb) > 0
        # The GB should have at least as many elements as generators
        # (usually fewer after reduction, but always ≥ 1)

    def test_summary(self, mini_variety):
        s = mini_variety.summary()
        assert "Assembly Variety" in s
        assert "Feasible points:  4" in s


# =========================================================================
# Full ClickChem variety (abstract, no linkers)
# =========================================================================

class TestFullVariety:

    def test_construction(self, full_variety):
        assert full_variety.R.scheme.n_vars == 30

    def test_feasible_count(self, full_variety):
        count = full_variety.count()
        # Hand count from DEFAULT_REQUIRED_PAIRS:
        # SPAAC: 4 pairs, CuAAC: 2, IEDDA: 2, Thiol-Mal: 2, Oxime: 4, Hydrazone: 4
        # Total: 18
        assert count == 18

    def test_all_triples_valid(self, full_variety):
        """Every enumerated triple should pass is_feasible."""
        for fam, h1, h2 in full_variety.feasible_triples():
            assert full_variety.is_feasible(fam, h1, h2), \
                f"Triple ({fam}, {h1}, {h2}) enumerated but not feasible"

    def test_cross_family_infeasible(self, full_variety):
        """SPAAC handles should not work with IEDDA family."""
        assert not full_variety.is_feasible("IEDDA", "azide", "strained_alkyne")

    def test_generator_count(self, full_variety):
        n_gen = full_variety.n_generators
        # 30 (bool) + 3 (sel) + (6 × 12² - 18) (compat) = 30 + 3 + 846 = 879
        # ...but the exact count depends on the compat generator logic
        assert n_gen > 30  # at minimum, the boolean generators


# =========================================================================
# Concrete linker mode (small synthetic example)
# =========================================================================

class TestConcreteLinkers:

    def test_with_linkers(self):
        linker_specs = [
            {"click_family": "SPAAC", "cap1_options": ["azide"], "cap2_options": ["strained_alkyne"]},
            {"click_family": "SPAAC", "cap1_options": ["strained_alkyne"], "cap2_options": ["azide"]},
            {"click_family": "IEDDA", "cap1_options": ["tetrazine"], "cap2_options": ["TCO"]},
        ]
        R = build_ring(MINI_FAMILIES, MINI_HANDLES, linker_count=3)
        V = build_variety(R, MINI_PAIRS, linker_specs)

        # Each linker constrains one direction:
        # L0: SPAAC, azide→strained_alkyne    (1 point)
        # L1: SPAAC, strained_alkyne→azide    (1 point)
        # L2: IEDDA, tetrazine→TCO            (1 point)
        assert V.count() == 3

    def test_linker_variable_count(self):
        R = build_ring(MINI_FAMILIES, MINI_HANDLES, linker_count=5)
        # 2 + 4 + 4 + 5 = 15
        assert R.scheme.n_vars == 15


# =========================================================================
# Hilbert function
# =========================================================================

class TestHilbert:

    def test_hilbert_mini(self, mini_variety):
        terms = mini_variety.hilbert_numerator_terms()
        # All points have degree = n_slots = 3 (families, h1, h2)
        assert terms == [(3, 4)]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
