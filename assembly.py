"""
assembly.py — The Assembly Variety
===================================

High‑level interface that wraps the polynomial ring and its ideals into a
single object supporting:

    - Gröbner‑basis computation  (``groebner()``)
    - Ideal membership / feasibility test  (``is_feasible()``)
    - Point enumeration on V(I) ∩ {0,1}^n  (``enumerate_points()``)
    - Counting via dimension of  R / I  (``count()``)
    - Hilbert function of the quotient  (``hilbert_function()``)
    - Normal‑form reduction  (``normal_form()``)

The central object is ``AssemblyVariety``, which lazily computes and caches
the Gröbner basis.

Theorem (Shape Lemma for Boolean Ideals)
-----------------------------------------
When I ⊃ ⟨x²−x⟩ for all variables and the variety is zero‑dimensional, the
reduced Gröbner basis in lex order has a *triangular* shape:

    x_n − g_n(x_1,…,x_{n-1}), …, x_2 − g_2(x_1), p(x_1)

and the solutions are obtained by back‑substitution.  This is the algebraic
analogue of Gaussian elimination for the assembly problem.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import sympy
from sympy import groebner as sympy_groebner
from sympy.polys.orderings import lex, grevlex

from .ring import AssemblyRing, VariableScheme
from .constraints import assembly_ideal_generators


# ---------------------------------------------------------------------------
# Helper: convert ring elements ↔ Expr for SymPy's groebner()
# ---------------------------------------------------------------------------

def _ring_poly_to_expr(p, ring_obj) -> sympy.Expr:
    """Convert a PolyElement to a SymPy Expr suitable for groebner()."""
    # SymPy's groebner() wants Expr objects with Symbol generators
    return p.as_expr()


# ---------------------------------------------------------------------------
# AssemblyVariety
# ---------------------------------------------------------------------------

@dataclass
class AssemblyVariety:
    """The feasible assembly variety  V(I) ∩ {0,1}^n.

    Parameters
    ----------
    R : AssemblyRing
        The polynomial ring (with variable scheme).
    required_pairs : dict
        Family → list of allowed (handle1, handle2) pairs.
    extension_specs : list of dict, optional
        Extension‑variable specifications (cap1_options, cap2_options, click_family).

    Attributes (computed lazily)
    ----------------------------
    _generators : list   — raw generators of I.
    _gb : list           — reduced Gröbner basis of I (lex order).
    _points : list       — enumerated {0,1}-points of V(I).
    """

    R: AssemblyRing
    required_pairs: Dict[str, List[Tuple[str, str]]]
    extension_specs: Optional[Sequence[Dict]] = None

    _generators: Optional[List] = field(default=None, init=False, repr=False)
    _gb: Optional[List] = field(default=None, init=False, repr=False)
    _gb_order: object = field(default=None, init=False, repr=False)
    _points: Optional[List[Dict[str, int]]] = field(default=None, init=False, repr=False)

    # backward‑compatible alias
    @property
    def linker_specs(self):
        return self.extension_specs

    # ---- generators ----------------------------------------------------

    @property
    def generators(self) -> List:
        """The generators of the assembly ideal I."""
        if self._generators is None:
            self._generators = assembly_ideal_generators(
                self.R, self.required_pairs, self.extension_specs
            )
        return self._generators

    @property
    def n_generators(self) -> int:
        return len(self.generators)

    # ---- Gröbner basis -------------------------------------------------

    def groebner(self, order=None) -> List:
        """Compute (and cache) the reduced Gröbner basis of I.

        Parameters
        ----------
        order : monomial ordering, optional
            Default is ``lex`` (best for point enumeration / shape lemma).

        Returns
        -------
        list of Expr
            The reduced Gröbner basis elements.
        """
        if order is None:
            order = lex
        if self._gb is not None and self._gb_order == order:
            return self._gb

        syms = list(self.R.scheme.all_symbols)
        exprs = [_ring_poly_to_expr(g, self.R.ring) for g in self.generators]

        # SymPy's groebner() wants a string for the order: 'lex', 'grlex', 'grevlex'
        order_str = 'lex'
        if order is lex:
            order_str = 'lex'
        elif order is grevlex:
            order_str = 'grevlex'
        elif isinstance(order, str):
            order_str = order

        gb_obj = sympy_groebner(exprs, *syms, order=order_str)
        self._gb = list(gb_obj)
        self._gb_order = order
        return self._gb

    # ---- point enumeration (brute force for small instances) -----------

    def enumerate_points(self) -> List[Dict[str, int]]:
        """Enumerate all {0,1}-solutions of I by substitution.

        For the base ring R = k[F,H,H'], the search space is
        2^(|F| + 2|H|) which for 6 families and 13 handles is 2^32.
        That's too large for brute force — so we exploit the *structure*:

        We iterate over (family, handle1, handle2) triples directly using
        the selection constraints (exactly one per slot), reducing the search
        to |F| × |H| × |H| evaluations.

        Returns
        -------
        list of dict
            Each dict maps variable name → 0/1 value for a feasible point.
        """
        if self._points is not None:
            return self._points

        scheme = self.R.scheme
        points: List[Dict[str, int]] = []

        if scheme.extension_count == 0:
            # Base ring: enumerate (family, h, h') triples
            points = self._enumerate_abstract()
        else:
            # Extended ring: enumerate (family, h, h', ext) tuples
            points = self._enumerate_concrete()

        self._points = points
        return self._points

    def _enumerate_abstract(self) -> List[Dict[str, int]]:
        """Enumerate feasible (family, h1, h2) triples.

        Exploits the selection constraints:  exactly one family, one h1,
        one h2 are 1, all others 0.  We only need to check compatibility.

        Complexity: O(|F| × |H|²)  — typically 6 × 11² = 726 checks.
        """
        scheme = self.R.scheme
        # Pre-build allowed sets
        allowed = {fam: set(pairs) for fam, pairs in self.required_pairs.items()}

        points = []
        for fam in scheme.families:
            fam_pairs = allowed.get(fam, set())
            for h1 in scheme.handles:
                for h2 in scheme.handles:
                    if (h1, h2) in fam_pairs:
                        # Build the full indicator vector
                        pt = {}
                        for f in scheme.families:
                            pt[str(scheme.family_syms[f])] = 1 if f == fam else 0
                        for h in scheme.handles:
                            pt[str(scheme.h1_syms[h])] = 1 if h == h1 else 0
                        for h in scheme.handles:
                            pt[str(scheme.h2_syms[h])] = 1 if h == h2 else 0
                        points.append(pt)
        return points

    def _enumerate_concrete(self) -> List[Dict[str, int]]:
        """Enumerate feasible (family, h, h', extension) tuples."""
        scheme = self.R.scheme
        allowed = {fam: set(pairs) for fam, pairs in self.required_pairs.items()}

        # Pre-build extension constraints
        ext_fam = {}
        ext_cap1 = {}
        ext_cap2 = {}
        for j, spec in enumerate(self.extension_specs):
            ext_fam[j] = spec["click_family"]
            ext_cap1[j] = set(spec["cap1_options"])
            ext_cap2[j] = set(spec["cap2_options"])

        points = []
        for fam in scheme.families:
            fam_pairs = allowed.get(fam, set())
            for h1 in scheme.handles:
                for h2 in scheme.handles:
                    if (h1, h2) not in fam_pairs:
                        continue
                    # Check which extensions are compatible
                    for j in range(scheme.extension_count):
                        if (ext_fam[j] != fam
                            or h1 not in ext_cap1[j]
                            or h2 not in ext_cap2[j]):
                            continue
                        # Build full indicator vector
                        pt = {}
                        for f in scheme.families:
                            pt[str(scheme.family_syms[f])] = 1 if f == fam else 0
                        for h in scheme.handles:
                            pt[str(scheme.h1_syms[h])] = 1 if h == h1 else 0
                        for h in scheme.handles:
                            pt[str(scheme.h2_syms[h])] = 1 if h == h2 else 0
                        for k in range(scheme.extension_count):
                            pt[str(scheme.extension_syms[k])] = 1 if k == j else 0
                        points.append(pt)
        return points

    # ---- feasibility check ---------------------------------------------

    def is_feasible(self, family: str, handle1: str, handle2: str,
                    extension_index: Optional[int] = None) -> bool:
        """Test whether a specific assembly triple is in V(I).

        This is equivalent to ideal membership of the point ideal, but we
        short‑circuit by direct constraint checking.
        """
        pairs = self.required_pairs.get(family, [])
        if (handle1, handle2) not in [(a, b) for a, b in pairs]:
            return False

        if extension_index is not None and self.extension_specs is not None:
            spec = self.extension_specs[extension_index]
            if spec["click_family"] != family:
                return False
            if handle1 not in spec["cap1_options"]:
                return False
            if handle2 not in spec["cap2_options"]:
                return False

        return True

    # ---- counting ------------------------------------------------------

    def count(self) -> int:
        """Number of feasible assemblies = |V(I) ∩ {0,1}^n|.

        Algebraically, this equals  dim_k(R / I)  when I ⊃ J_bool + J_sel.
        """
        return len(self.enumerate_points())

    # ---- ideal membership via normal form ------------------------------

    def normal_form(self, poly_expr) -> Any:
        """Reduce *poly_expr* modulo the Gröbner basis.

        Returns the normal form.  If the result is zero, then
        poly_expr ∈ I  (ideal membership test).
        """
        gb = self.groebner()
        syms = list(self.R.scheme.all_symbols)
        from sympy import reduced
        _, nf = reduced(poly_expr, gb, *syms, order='lex')
        return nf

    # ---- family-stratified Gröbner basis --------------------------------

    def groebner_by_family(self) -> Dict[str, List]:
        """Compute a separate Gröbner basis per reaction family.

        This is the key scalability trick:  the full ideal I decomposes as

            V(I) = ⋃_i  V(I_i)

        where I_i = J_bool(H,H') + J_sel(H,H') + K_compat(i)  is the
        *family-fibre* ideal — the constraints restricted to family i.

        Each fibre has only 2|H| variables (no family vars), so GB
        computation is fast even for the full 12-handle system (24 vars
        per fibre instead of 30).

        Returns
        -------
        dict[str, list]
            Maps each family name to its reduced Gröbner basis (lex order).
        """
        from sympy import groebner as sympy_gb, Symbol

        scheme = self.R.scheme
        handles = scheme.handles

        # Build h1, h2 symbols (plain, matching the ring's convention)
        h1_syms = [Symbol(f'h_{h}') for h in handles]
        h2_syms = [Symbol(f'hp_{h}') for h in handles]
        all_syms = h1_syms + h2_syms

        # Boolean constraints on handle vars only
        bool_gens = [s**2 - s for s in all_syms]

        # Selection: exactly one h1, exactly one h2
        sel_gens = [
            sum(h1_syms) - 1,
            sum(h2_syms) - 1,
        ]

        h1_map = {h: s for h, s in zip(handles, h1_syms)}
        h2_map = {h: s for h, s in zip(handles, h2_syms)}

        result = {}
        for fam in scheme.families:
            allowed = set(self.required_pairs.get(fam, []))

            # Compatibility: h_a * hp_b = 0 for (a,b) not allowed
            compat = []
            for a in handles:
                for b in handles:
                    if (a, b) not in allowed:
                        compat.append(h1_map[a] * h2_map[b])

            fibre_gens = bool_gens + sel_gens + compat
            gb = sympy_gb(fibre_gens, *all_syms, order='lex')
            result[fam] = list(gb)

        return result

    def groebner_full_stratified(self) -> List:
        """Reconstruct the full GB from family-stratified computation.

        Returns the union of per-family GB elements, prefixed by the
        family indicator.  This avoids the combinatorial explosion of
        computing GB on the full 30-variable system directly.
        """
        scheme = self.R.scheme
        family_gbs = self.groebner_by_family()

        full_gb = []
        for fam, gb_elements in family_gbs.items():
            f_sym = scheme.family_syms[fam]
            for g in gb_elements:
                full_gb.append((str(fam), g))
        return full_gb

    # ---- weighted Hilbert series ----------------------------------------

    def weighted_count(self, weights: Dict[str, float]) -> float:
        """Weighted sum over the variety using family-level weights.

        Parameters
        ----------
        weights : dict
            Maps family name → weight (e.g. FAMILY_PRIORS or
            TEMPLATE_CONFIDENCE from src/config.py).

        Returns
        -------
        float
            Σ_{p ∈ V(I)} w(family(p))
        """
        total = 0.0
        for fam, h1, h2 in self.feasible_triples():
            total += weights.get(fam, 0.0)
        return total

    def weighted_hilbert_series(
        self,
        family_weights: Dict[str, float],
        handle_weights: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Compute a weighted Hilbert-style series over V(I).

        Assigns weight  w(p) = w_family(f) × w_handle(h1) × w_handle(h2)
        to each feasible point p = (f, h1, h2).

        Parameters
        ----------
        family_weights : dict
            Maps family name → real weight.
        handle_weights : dict, optional
            Maps handle name → real weight. Defaults to 1.0 for all.

        Returns
        -------
        dict with keys:
            ``"total"``     : weighted sum over all points.
            ``"by_family"`` : weighted sum per family.
            ``"argmax"``    : the triple with highest weight.
            ``"ranking"``   : all triples sorted by weight descending.
        """
        hw = handle_weights or {}
        triples = self.feasible_triples()

        scored = []
        by_family: Dict[str, float] = {}
        for fam, h1, h2 in triples:
            w = (family_weights.get(fam, 1.0)
                 * hw.get(h1, 1.0)
                 * hw.get(h2, 1.0))
            scored.append(((fam, h1, h2), w))
            by_family[fam] = by_family.get(fam, 0.0) + w

        scored.sort(key=lambda x: -x[1])
        total = sum(w for _, w in scored)

        return {
            "total": total,
            "by_family": by_family,
            "argmax": scored[0] if scored else None,
            "ranking": scored,
        }

    # ---- policy presets as ideal quotients ------------------------------

    def restrict_to_families(self, allowed_families: List[str]) -> "AssemblyVariety":
        """Return a new variety restricted to a subset of families.

        This corresponds to the ideal quotient  I + ⟨f_i : i ∉ S⟩,
        which kills the family indicators not in the allowed set.

        Parameters
        ----------
        allowed_families : list of str
            Families to keep.

        Returns
        -------
        AssemblyVariety
            New variety over the same ring but with restricted pairs.
        """
        restricted = {f: pairs for f, pairs in self.required_pairs.items()
                      if f in allowed_families}
        return AssemblyVariety(
            R=self.R,
            required_pairs=restricted,
            extension_specs=self.extension_specs,
        )

    def preset_variety(self, preset: str) -> "AssemblyVariety":
        """Return a variety restricted by a named policy preset.

        Preset constraints implemented:
        - ``"ADC"``: prefer SPAAC, IEDDA — excludes Oxime, Hydrazone
        - ``"PDC"``: all families
        - ``"Marker"``: all families (allow_imines=True)
        - ``"LNP"``: direct click — Oxime preferred

        Future: MW‑window and PEG constraints as polynomial generators.
        """
        PRESET_FAMILIES = {
            "ADC": ["SPAAC", "IEDDA", "CuAAC", "Thiol-Maleimide"],
            "PDC": None,  # all families
            "Marker": None,
            "LNP": ["Oxime", "IEDDA", "SPAAC"],
        }
        allowed = PRESET_FAMILIES.get(preset)
        if allowed is None:
            return self  # no restriction
        return self.restrict_to_families(allowed)

    def compare_presets(self, presets: List[str]) -> Dict[str, Any]:
        """Compare multiple presets: feasible counts and set differences.

        Returns a dict mapping each preset to its count, plus pairwise
        differences (assemblies in A but not B).

        This corresponds to the ideal-theoretic operation:
            V(I_A) \\ V(I_B) = V(I_A) \\ V(I_A + I_B)
        """
        preset_triples = {}
        for p in presets:
            pv = self.preset_variety(p)
            preset_triples[p] = set(pv.feasible_triples())

        result = {"counts": {}, "exclusive_to": {}}
        for p in presets:
            result["counts"][p] = len(preset_triples[p])
            exclusive = {}
            for q in presets:
                if q != p:
                    diff = preset_triples[p] - preset_triples[q]
                    if diff:
                        exclusive[f"not_in_{q}"] = list(diff)
            result["exclusive_to"][p] = exclusive

        return result

    # ---- Hilbert function (degree filtration) --------------------------

    def hilbert_numerator_terms(self) -> List[Tuple[int, int]]:
        """Compute terms of the Hilbert numerator of R/I.

        For zero-dimensional ideals over the Boolean hypercube, the Hilbert
        function stabilises and the Hilbert polynomial is a constant equal
        to |V(I)|.  The numerator of the Hilbert series encodes finer
        degree-by-degree information.

        Returns a list of (degree, count) pairs where count is the number
        of standard monomials of that degree.

        Note: This is a simplified computation exploiting the Boolean
        structure.  For a full Hilbert series, use the Gröbner basis
        leading-term ideal.
        """
        # In the Boolean quotient, each standard monomial is a squarefree
        # monomial not in the leading-term ideal of I.
        # For small instances, enumerate directly from the points.
        pts = self.enumerate_points()
        if not pts:
            return [(0, 0)]

        # Each feasible point has exactly one 1 per slot.
        # The "degree" of a point = number of 1-entries = number of slots.
        n_slots = len(self.R.scheme.slot_partition())
        # All points have the same degree (= n_slots), so the Hilbert
        # function is concentrated in degree n_slots.
        return [(n_slots, len(pts))]

    # ---- string representations ----------------------------------------

    def summary(self) -> str:
        """Human-readable summary of the variety."""
        lines = [
            f"Assembly Variety over {self.R}",
            f"  Families:  {self.R.scheme.families}",
            f"  Handles:   {self.R.scheme.handles}",
            f"  Extensions: {self.R.scheme.extension_count}",
            f"  Variables: {self.R.scheme.n_vars}",
            f"  Ideal generators: {self.n_generators}",
            f"  Feasible points:  {self.count()}",
        ]
        return "\n".join(lines)

    def feasible_triples(self) -> List[Tuple[str, str, str]]:
        """Return feasible (family, handle1, handle2) as readable tuples."""
        scheme = self.R.scheme
        result = []
        for pt in self.enumerate_points():
            fam = next(f for f in scheme.families
                       if pt.get(str(scheme.family_syms[f])) == 1)
            h1 = next(h for h in scheme.handles
                      if pt.get(str(scheme.h1_syms[h])) == 1)
            h2 = next(h for h in scheme.handles
                      if pt.get(str(scheme.h2_syms[h])) == 1)
            result.append((fam, h1, h2))
        return result


# ---------------------------------------------------------------------------
# Convenience constructors
# ---------------------------------------------------------------------------

def build_variety(
    R: AssemblyRing,
    required_pairs: Dict[str, List[Tuple[str, str]]],
    extension_specs: Optional[Sequence[Dict]] = None,
) -> AssemblyVariety:
    """Construct an AssemblyVariety from an existing ring and constraints."""
    return AssemblyVariety(R=R, required_pairs=required_pairs,
                           extension_specs=extension_specs)
