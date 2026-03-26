"""
encode.py — Bridge from ClickChem Configuration to Algebraic Objects
=====================================================================

Reads the concrete chemical data from ``src.config`` and constructs the
algebraic ring, ideals, and variety.  This is the *instantiation* layer
that connects the abstract algebra to the actual bioorthogonal chemistry.

The main entry point is ``from_clickchem_config()`` which returns a fully
constructed ``AssemblyVariety`` ready for analysis.

Handle Universe
---------------
The set of handles used in the polynomial ring is the *union* of all
handles appearing in any ``required_pairs`` entry.  Native anchors
(primary_amine, carboxylic_acid, …) that are not click handles are
excluded — they participate only as *installable* handles in the
planning layer, not as first‑class algebraic variables.

This keeps the ring small (typically 11 handles × 2 sides + 6 families
= 28 variables) while capturing the full combinatorial structure.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Attempt to import ClickChem config; fall back to hardcoded defaults
# so the algebra module remains usable standalone.
_CLICKCHEM_CONFIG_LOADED = False

try:
    # Add parent directory to path if needed
    _parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _parent not in sys.path:
        sys.path.insert(0, _parent)
    from src.config import (
        CLICK_FAMILY_REQUIREMENTS,
        HANDLE_TO_FAMILIES,
        FAMILY_PRIORS,
        PRESET_POLICY,
    )
    _CLICKCHEM_CONFIG_LOADED = True
except ImportError:
    pass

from .ring import AssemblyRing, VariableScheme, build_ring
from .assembly import AssemblyVariety, build_variety


# ---------------------------------------------------------------------------
# Default chemical data (mirrors src/config.py for standalone use)
# ---------------------------------------------------------------------------

DEFAULT_REQUIRED_PAIRS: Dict[str, List[Tuple[str, str]]] = {
    # ── SPAAC ──────────────────────────────────────────────────────
    # Strain-promoted azide-alkyne cycloaddition (copper-free).
    # DBCO is the dominant strained cyclooctyne; strained_alkyne
    # covers BCN and other variants.
    "SPAAC": [
        ("strained_alkyne", "azide"),
        ("azide", "strained_alkyne"),
        ("DBCO", "azide"),
        ("azide", "DBCO"),
    ],
    # ── CuAAC ──────────────────────────────────────────────────────
    # Copper-catalysed azide-alkyne cycloaddition (Huisgen 1,3-dipolar).
    "CuAAC": [
        ("alkyne", "azide"),
        ("azide", "alkyne"),
    ],
    # ── IEDDA ──────────────────────────────────────────────────────
    # Inverse electron-demand Diels-Alder.
    # TCO, norbornene, and cyclopropene are established dienophiles
    # for tetrazine.  Cyclopropene (esp. methylcyclopropene) provides
    # a smaller, genetically-encodable alternative (Patterson 2012,
    # Yang 2014).
    "IEDDA": [
        ("TCO", "tetrazine"),
        ("tetrazine", "TCO"),
        ("norbornene", "tetrazine"),
        ("tetrazine", "norbornene"),
        ("cyclopropene", "tetrazine"),
        ("tetrazine", "cyclopropene"),
    ],
    # ── Thiol-Maleimide ───────────────────────────────────────────
    # Thiol-Michael additions: maleimide is the canonical acceptor,
    # vinyl sulfone is a second established Michael acceptor with
    # slower kinetics but higher conjugate stability (Morales-Sanfrutos
    # 2010).  Both react selectively with thiol nucleophiles.
    "Thiol-Maleimide": [
        ("thiol", "maleimide"),
        ("maleimide", "thiol"),
        ("thiol", "vinyl_sulfone"),
        ("vinyl_sulfone", "thiol"),
    ],
    # ── Oxime ──────────────────────────────────────────────────────
    # Oxime ligation: aminooxy + carbonyl (aldehyde or ketone).
    "Oxime": [
        ("aminooxy", "aldehyde"),
        ("aldehyde", "aminooxy"),
        ("aminooxy", "ketone"),
        ("ketone", "aminooxy"),
    ],
    # ── Hydrazone ──────────────────────────────────────────────────
    # Hydrazone formation: hydrazine + carbonyl.
    "Hydrazone": [
        ("hydrazine", "aldehyde"),
        ("aldehyde", "hydrazine"),
        ("hydrazine", "ketone"),
        ("ketone", "hydrazine"),
    ],
    # ── Staudinger Ligation ──────────────────────────────────────
    # The founding bioorthogonal reaction (Bertozzi, 2000).
    # Triarylphosphine with ester trap + azide → amide bond.
    # Shares azide with SPAAC and CuAAC → three-way azide corridor.
    "Staudinger": [
        ("phosphine", "azide"),
        ("azide", "phosphine"),
    ],
    # ── Thiol-ene ────────────────────────────────────────────────
    # Radical thiol-ene coupling (photo- or thermal initiation).
    # Thiol adds across a terminal alkene or strained alkene
    # (norbornene).  Widely used in polymer chemistry, hydrogel
    # fabrication, and increasingly in bioconjugation.
    # Shares thiol with Thiol-Maleimide; norbornene with IEDDA.
    "Thiol-ene": [
        ("thiol", "norbornene"),
        ("norbornene", "thiol"),
        ("thiol", "alkene"),
        ("alkene", "thiol"),
    ],
}

# The canonical handle universe for bioorthogonal click chemistry.
# Contains every reactive‑group type that appears in any required_pairs entry.
# norbornene is a full IEDDA dienophile.
DEFAULT_HANDLES = [
    "azide",
    "alkyne",
    "strained_alkyne",
    "DBCO",
    "tetrazine",
    "TCO",
    "norbornene",
    "cyclopropene",
    "maleimide",
    "vinyl_sulfone",
    "thiol",
    "aldehyde",
    "ketone",
    "aminooxy",
    "hydrazine",
    "phosphine",
    "alkene",
]

DEFAULT_FAMILIES = [
    "SPAAC",
    "CuAAC",
    "IEDDA",
    "Thiol-Maleimide",
    "Oxime",
    "Hydrazone",
    "Staudinger",
    "Thiol-ene",
]

# ── Family name normalisation ──────────────────────────────────────
# config.py uses variant names in some dicts (e.g. "Oxime Ligation",
# "Hydrazone Ligation").  This map canonicalises to the short forms
# used throughout the algebra module.
FAMILY_NAME_NORMALISATION: Dict[str, str] = {
    "Oxime Ligation": "Oxime",
    "Hydrazone Ligation": "Hydrazone",
    "oxime": "Oxime",
    "hydrazone": "Hydrazone",
    "spaac": "SPAAC",
    "cuaac": "CuAAC",
    "iedda": "IEDDA",
    "thiol-maleimide": "Thiol-Maleimide",
    "Thiol_Maleimide": "Thiol-Maleimide",
    "staudinger": "Staudinger",
    "Staudinger Ligation": "Staudinger",
    "thiol-ene": "Thiol-ene",
    "Thiol_ene": "Thiol-ene",
    "Thiol-Ene": "Thiol-ene",
}

def normalise_family_name(name: str) -> str:
    """Canonicalise a family name to the short form used in the algebra."""
    return FAMILY_NAME_NORMALISATION.get(name, name)


# ---------------------------------------------------------------------------
# Extract required_pairs from ClickChem config
# ---------------------------------------------------------------------------

def _extract_required_pairs() -> Dict[str, List[Tuple[str, str]]]:
    """Build required_pairs from CLICK_FAMILY_REQUIREMENTS if available.

    Merges CLICK_FAMILY_REQUIREMENTS with COMPATIBLE_CLICKS to capture
    handles that appear in the execution layer but not in the planning layer
    (e.g. norbornene for IEDDA).  Family names are normalised.
    """
    if not _CLICKCHEM_CONFIG_LOADED:
        return DEFAULT_REQUIRED_PAIRS

    pairs: Dict[str, List[Tuple[str, str]]] = {}
    for fam, info in CLICK_FAMILY_REQUIREMENTS.items():
        canon = normalise_family_name(fam)
        raw = info.get("required_pairs", [])
        pair_set = set((a, b) for a, b in raw)
        pairs.setdefault(canon, set()).update(pair_set)

    # Also pull from COMPATIBLE_CLICKS if available (catches norbornene, etc.)
    try:
        from src.config import COMPATIBLE_CLICKS
        for (h1, h2), rxn_fam in COMPATIBLE_CLICKS.items():
            canon = normalise_family_name(rxn_fam)
            pairs.setdefault(canon, set()).add((h1, h2))
    except (ImportError, AttributeError):
        pass

    return {fam: sorted(p) for fam, p in pairs.items()}


def _extract_handle_universe(
    required_pairs: Dict[str, List[Tuple[str, str]]],
) -> List[str]:
    """Collect all handle names appearing in any required pair."""
    handles = set()
    for pairs in required_pairs.values():
        for a, b in pairs:
            handles.add(a)
            handles.add(b)
    return sorted(handles)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def from_clickchem_config(
    include_linkers: bool = False,
    linker_library_path: Optional[str] = None,
    max_linkers: int = 100,
) -> AssemblyVariety:
    """Construct an AssemblyVariety from the ClickChem configuration.

    Parameters
    ----------
    include_linkers : bool
        If True, load the linker library and add linker indicator variables.
    linker_library_path : str, optional
        Path to the linker JSON file.  Defaults to ``data/linkers_enriched.json``.
    max_linkers : int
        Maximum number of linkers to include (to keep the ring manageable).

    Returns
    -------
    AssemblyVariety
        Fully constructed variety ready for Gröbner basis, enumeration, etc.
    """
    required_pairs = _extract_required_pairs()
    families = list(required_pairs.keys())
    handles = _extract_handle_universe(required_pairs)

    linker_specs = None
    linker_count = 0

    if include_linkers:
        linker_specs = _load_linker_specs(
            linker_library_path or _default_linker_path(),
            max_linkers,
            handles,
            families,
        )
        linker_count = len(linker_specs)

    R = build_ring(
        families=families,
        handles=handles,
        linker_count=linker_count,
    )

    return build_variety(R, required_pairs, linker_specs)


def _default_linker_path() -> str:
    """Resolve the default linker library path."""
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, "data", "linkers_enriched.json")


def _load_linker_specs(
    path: str,
    max_linkers: int,
    handles: List[str],
    families: List[str],
) -> List[Dict]:
    """Load and normalise linker specs from the JSON library.

    Each linker is reduced to the algebraic essentials:
    ``cap1_options``, ``cap2_options``, ``click_family``.
    """
    handle_set = set(handles)
    family_set = set(families)

    with open(path) as f:
        raw = json.load(f)

    specs = []
    for entry in raw:
        fam = entry.get("click_family")
        if fam not in family_set:
            continue
        cap1 = [h for h in entry.get("cap1_options", []) if h in handle_set]
        cap2 = [h for h in entry.get("cap2_options", []) if h in handle_set]
        if not cap1 or not cap2:
            continue
        specs.append({
            "click_family": fam,
            "cap1_options": cap1,
            "cap2_options": cap2,
        })
        if len(specs) >= max_linkers:
            break

    return specs


# ---------------------------------------------------------------------------
# Preset‑aware variety (future extension)
# ---------------------------------------------------------------------------

def from_preset(
    preset: str = "ADC",
    include_linkers: bool = False,
    max_linkers: int = 100,
) -> AssemblyVariety:
    """Construct a variety with additional policy‑preset constraints.

    Currently delegates to ``from_clickchem_config()``; future versions will
    add polynomial generators encoding MW windows, PEG density targets, etc.
    """
    # TODO: translate PRESET_POLICY[preset] into polynomial constraints
    # e.g., MW window → additional variables and bound constraints
    return from_clickchem_config(
        include_linkers=include_linkers,
        max_linkers=max_linkers,
    )
