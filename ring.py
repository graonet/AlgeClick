"""
ring.py — Assembly Polynomial Ring Construction
================================================

Defines the polynomial ring  R = k[F, H, H']  together with a *variable
scheme* that maps symbolic names to ring generators.

The ring is built incrementally:

    1. **Family slot**   F = {f_SPAAC, f_CuAAC, …}       — one per reaction family.
    2. **Handle slot 1** H = {h_azide, h_alkyne, …}       — source‑side reactive groups.
    3. **Handle slot 2** H'= {hp_azide, hp_alkyne, …}     — target‑side reactive groups.

The two handle slots represent the two complementary reactive groups
participating in a click reaction.  The naming is abstract and does not
presuppose any particular application (ADC payloads, surface labelling,
bioconjugation, etc.).  A feasible assembly is a triple (f, h, h')
where f ∈ F is a reaction family and (h, h') is a compatible handle pair.

All generators live in a single multivariate polynomial ring over ℚ (default)
so that ideal operations (sum, product, Gröbner) work without coercion.

Design note
-----------
SymPy's ``polys`` module is used rather than ``sympy.abc`` so that we get proper
polynomial‑ring objects with *lex* (or *grevlex*) monomial ordering, which is
essential for Gröbner‑basis computation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import sympy
from sympy import QQ, Symbol, symbols
from sympy.polys.orderings import lex, grevlex


# ---------------------------------------------------------------------------
# Variable‑naming helpers
# ---------------------------------------------------------------------------

def _family_var(name: str) -> str:
    """Canonical variable name for a family indicator."""
    return f"f_{_sanitize(name)}"


def _handle1_var(name: str) -> str:
    """Canonical variable name for a source‑side handle indicator."""
    return f"h_{_sanitize(name)}"


def _handle2_var(name: str) -> str:
    """Canonical variable name for a target‑side handle indicator."""
    return f"hp_{_sanitize(name)}"


def _extension_var(index: int) -> str:
    """Canonical variable name for an extension indicator (optional ring extension)."""
    return f"l_{index}"


def _sanitize(s: str) -> str:
    """Replace non‑alphanumeric characters so the name is a valid Python identifier."""
    return s.replace("-", "_").replace(" ", "_").replace("(", "").replace(")", "")


# ---------------------------------------------------------------------------
# VariableScheme: the bookkeeping layer
# ---------------------------------------------------------------------------

@dataclass
class VariableScheme:
    """Maps semantic names to SymPy Symbol objects inside a polynomial ring.

    Attributes
    ----------
    families : list[str]
        Reaction‑family names in insertion order (e.g. ``["SPAAC", "CuAAC", …]``).
    handles : list[str]
        Handle‑type names in insertion order (shared between both slots).
    extension_count : int
        Number of optional extension indicators (0 = base ring R = k[F,H,H']).
    symbols_by_name : dict[str, Symbol]
        Flat lookup:  canonical variable name → SymPy Symbol.
    family_syms : dict[str, Symbol]
        family name → Symbol  (convenience view).
    h1_syms : dict[str, Symbol]
        handle name → source‑side (slot 1) Symbol.
    h2_syms : dict[str, Symbol]
        handle name → target‑side (slot 2) Symbol.
    extension_syms : list[Symbol]
        Extension indicator symbols  [l_0, l_1, …].
    all_symbols : tuple[Symbol, ...]
        All symbols in ring‑insertion order.
    """

    families: List[str] = field(default_factory=list)
    handles: List[str] = field(default_factory=list)
    extension_count: int = 0

    # populated by build()
    symbols_by_name: Dict[str, Symbol] = field(default_factory=dict, repr=False)
    family_syms: Dict[str, Symbol] = field(default_factory=dict, repr=False)
    h1_syms: Dict[str, Symbol] = field(default_factory=dict, repr=False)
    h2_syms: Dict[str, Symbol] = field(default_factory=dict, repr=False)
    extension_syms: List[Symbol] = field(default_factory=list, repr=False)
    all_symbols: Tuple[Symbol, ...] = field(default_factory=tuple, repr=False)

    # backward‑compatible aliases
    @property
    def linker_count(self) -> int:
        return self.extension_count

    @property
    def linker_syms(self) -> List[Symbol]:
        return self.extension_syms

    # ---- construction --------------------------------------------------

    def build(self) -> "VariableScheme":
        """Create Symbol objects and populate lookup dicts.  Returns *self*."""
        ordered: list[Symbol] = []

        # 1. families
        for name in self.families:
            vn = _family_var(name)
            s = Symbol(vn)  # plain symbol — Boolean constraints handle integrality
            self.symbols_by_name[vn] = s
            self.family_syms[name] = s
            ordered.append(s)

        # 2. handle slot 1 (source side)
        for name in self.handles:
            vn = _handle1_var(name)
            s = Symbol(vn)
            self.symbols_by_name[vn] = s
            self.h1_syms[name] = s
            ordered.append(s)

        # 3. handle slot 2 (target side)
        for name in self.handles:
            vn = _handle2_var(name)
            s = Symbol(vn)
            self.symbols_by_name[vn] = s
            self.h2_syms[name] = s
            ordered.append(s)

        # 4. extension indicators (optional)
        self.extension_syms = []
        for i in range(self.extension_count):
            vn = _extension_var(i)
            s = Symbol(vn)
            self.symbols_by_name[vn] = s
            self.extension_syms.append(s)
            ordered.append(s)

        self.all_symbols = tuple(ordered)
        return self

    # ---- queries -------------------------------------------------------

    @property
    def n_vars(self) -> int:
        return len(self.all_symbols)

    @property
    def family_symbols(self) -> Tuple[Symbol, ...]:
        return tuple(self.family_syms[f] for f in self.families)

    @property
    def h1_symbols(self) -> Tuple[Symbol, ...]:
        return tuple(self.h1_syms[h] for h in self.handles)

    @property
    def h2_symbols(self) -> Tuple[Symbol, ...]:
        return tuple(self.h2_syms[h] for h in self.handles)

    def slot_partition(self) -> Dict[str, Tuple[Symbol, ...]]:
        """Return the three (or four) disjoint symbol groups."""
        d = {
            "families": self.family_symbols,
            "handles_h": self.h1_symbols,
            "handles_hp": self.h2_symbols,
        }
        if self.extension_syms:
            d["extensions"] = tuple(self.extension_syms)
        return d


# ---------------------------------------------------------------------------
# AssemblyRing: the polynomial ring wrapper
# ---------------------------------------------------------------------------

@dataclass
class AssemblyRing:
    """Thin wrapper around a SymPy polynomial ring R = k[x₁, …, xₙ].

    The ring is created lazily on first access to ``.ring`` or ``.gens``.
    All ideal‑theoretic operations in downstream modules accept an
    ``AssemblyRing`` rather than raw SymPy objects.

    Parameters
    ----------
    scheme : VariableScheme
        Already‑built variable scheme.
    ground_field
        SymPy domain for coefficients (default ``QQ``).
    ordering
        Monomial ordering (default ``grevlex``; use ``lex`` for
        elimination‑friendly bases).
    """

    scheme: VariableScheme
    ground_field: object = QQ
    ordering: object = grevlex

    _ring: object = field(default=None, init=False, repr=False)
    _gens: Tuple[object, ...] = field(default=None, init=False, repr=False)

    # ---- lazy construction ---------------------------------------------

    def _ensure_ring(self):
        if self._ring is None:
            syms = self.scheme.all_symbols
            # SymPy's ring() returns (ring_object, generators…)
            result = sympy.ring(
                [str(s) for s in syms],
                self.ground_field,
                self.ordering,
            )
            self._ring = result[0]
            self._gens = result[1:]
            # build name→generator map
            self._gen_map: Dict[str, object] = {}
            for sym, gen in zip(syms, self._gens):
                self._gen_map[str(sym)] = gen

    @property
    def ring(self):
        """The SymPy PolyRing object."""
        self._ensure_ring()
        return self._ring

    @property
    def gens(self) -> Tuple:
        """All generators in scheme order."""
        self._ensure_ring()
        return self._gens

    def gen(self, name: str):
        """Look up a generator by its canonical variable name (e.g. ``'f_SPAAC'``)."""
        self._ensure_ring()
        return self._gen_map[name]

    def family_gen(self, name: str):
        """Generator for family *name* (e.g. ``'SPAAC'``)."""
        return self.gen(_family_var(name))

    def h1_gen(self, name: str):
        """Generator for source‑side (slot 1) handle *name*."""
        return self.gen(_handle1_var(name))

    def h2_gen(self, name: str):
        """Generator for target‑side (slot 2) handle *name*."""
        return self.gen(_handle2_var(name))

    def extension_gen(self, index: int):
        """Generator for extension indicator *index*."""
        return self.gen(_extension_var(index))

    # backward‑compatible alias
    def linker_gen(self, index: int):
        return self.extension_gen(index)

    # ---- convenience ---------------------------------------------------

    @property
    def one(self):
        return self.ring.one

    @property
    def zero(self):
        return self.ring.zero

    def __repr__(self):
        n = self.scheme.n_vars
        fld = "ℚ" if self.ground_field is QQ else str(self.ground_field)
        oname = getattr(self.ordering, '__name__', None) or type(self.ordering).__name__
        return f"AssemblyRing({fld}[{n} vars], order={oname})"


# ---------------------------------------------------------------------------
# Convenience builder
# ---------------------------------------------------------------------------

def build_ring(
    families: Sequence[str],
    handles: Sequence[str],
    linker_count: int = 0,
    ground_field=QQ,
    ordering=grevlex,
) -> AssemblyRing:
    """One‑shot construction of an AssemblyRing from raw names.

    Parameters
    ----------
    families : sequence of str
        Reaction‑family names.
    handles : sequence of str
        Handle‑type names (used for *both* source and target slots).
    linker_count : int
        Number of extension indicators (0 for base ring).
    ground_field, ordering
        Forwarded to AssemblyRing.

    Returns
    -------
    AssemblyRing
        Ready‑to‑use ring with fully built variable scheme.
    """
    scheme = VariableScheme(
        families=list(families),
        handles=list(handles),
        extension_count=linker_count,
    ).build()
    return AssemblyRing(scheme=scheme, ground_field=ground_field, ordering=ordering)
