"""
design_space.py — Abstract Linker Design Space Analysis
========================================================

Instead of counting over a specific linker library, this module analyses
the *abstract type space* of linkers — the combinatorial product of
discrete property axes:

    T = Family × HandleType × Cleavable × CleavageType × AttachmentMode

Each cell in T is an *abstract linker type*.  A concrete linker library
populates some cells and leaves others empty.  The empty cells are
**design gaps** — places where new chemistry is needed.

The module provides:

    1. **Design space construction** from a linker library.
    2. **Gap detection**: which (family, property) cells are empty.
    3. **Fibre analysis**: for each assembly triple, what is the
       distribution of linker types in the fibre?
    4. **Bottleneck identification**: which property axis most
       constrains the design space?
    5. **Coverage density**: how uniformly populated is each family's
       type space?

Theory
------
The abstract type space T is a finite set.  The linker library defines
a measure μ on T (the count of concrete linkers per type cell).  The
*support* supp(μ) ⊆ T is the set of populated cells.  The *gap set*
is T \\ supp(μ).

For each assembly triple (f, h1, h2) ∈ V(I), the compatible fibre is:

    F(f, h1, h2) = { t ∈ T  :  family(t) = f, cap1(t) ∋ h1, cap2(t) ∋ h2 }

The *coverage* of an assembly triple is |supp(μ) ∩ F| / |F|.  Assembly
triples with low coverage are the ones most in need of new linker design.

The *bottleneck axis* is the property axis whose removal would most
increase the total coverage.  Formally, for each axis A, compute the
projection π_A: T → T/A (collapsing axis A), and compare |supp(π_A(μ))|
to |supp(μ)|.  The axis whose projection increases support the most is
the bottleneck.
"""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import product
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# Linker type: the abstract representation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LinkerType:
    """An abstract linker type — a point in the design space T.

    All fields are discrete.  Two LinkerTypes with the same field values
    are considered identical regardless of the concrete SMILES.
    """
    family: str
    handle_type: str
    cleavable: bool
    cleavage_type: Optional[str]  # None if non-cleavable
    attachment_mode: str

    def projection(self, drop_axes: Set[str]) -> tuple:
        """Project to a sub-space by dropping named axes."""
        fields = {
            "family": self.family,
            "handle_type": self.handle_type,
            "cleavable": self.cleavable,
            "cleavage_type": self.cleavage_type,
            "attachment_mode": self.attachment_mode,
        }
        return tuple(v for k, v in sorted(fields.items()) if k not in drop_axes)


# ---------------------------------------------------------------------------
# Design space
# ---------------------------------------------------------------------------

@dataclass
class DesignSpace:
    """The abstract linker type space with occupancy data.

    Attributes
    ----------
    type_counts : Counter[LinkerType]
        Number of concrete linkers per abstract type.
    axis_values : dict[str, set]
        Observed values for each property axis.
    families : set[str]
        Observed families (excluding None).
    """
    type_counts: Counter = field(default_factory=Counter)
    axis_values: Dict[str, Set] = field(default_factory=lambda: defaultdict(set))
    families: Set[str] = field(default_factory=set)

    # populated in build()
    _handle_to_family: Dict[str, str] = field(default_factory=dict, repr=False)

    @classmethod
    def from_library(cls, path: str, family_normalisation: Optional[Dict[str, str]] = None) -> "DesignSpace":
        """Load from linker library JSON and build the design space.

        Parameters
        ----------
        path : str
            Path to linkers_enriched.json.
        family_normalisation : dict, optional
            Maps variant names to canonical names, e.g.
            ``{"Oxime_Ligation": "Oxime", "Oxime Ligation": "Oxime"}``.
        """
        norm = family_normalisation or DEFAULT_FAMILY_NORM

        with open(path) as f:
            raw = json.load(f)

        ds = cls()
        for entry in raw:
            fam_raw = entry.get("click_family")
            if fam_raw is None:
                continue
            fam = norm.get(fam_raw, fam_raw)

            ht = entry.get("handle_type", "unknown")
            clv = bool(entry.get("cleavable", False))
            clt = entry.get("cleavage_type") if clv else None
            att = entry.get("payload_attachment_mode", "click_only")

            lt = LinkerType(
                family=fam,
                handle_type=ht,
                cleavable=clv,
                cleavage_type=str(clt) if clt else None,
                attachment_mode=str(att),
            )
            ds.type_counts[lt] += 1
            ds.families.add(fam)
            ds.axis_values["family"].add(fam)
            ds.axis_values["handle_type"].add(ht)
            ds.axis_values["cleavable"].add(clv)
            ds.axis_values["cleavage_type"].add(clt)
            ds.axis_values["attachment_mode"].add(att)
            ds._handle_to_family[ht] = fam

        return ds

    # ---- metrics -------------------------------------------------------

    @property
    def populated_types(self) -> Set[LinkerType]:
        """The support of μ — types with at least one concrete linker."""
        return set(self.type_counts.keys())

    @property
    def n_populated(self) -> int:
        return len(self.populated_types)

    @property
    def n_total_linkers(self) -> int:
        return sum(self.type_counts.values())

    def theoretical_max_types(self) -> int:
        """Upper bound on |T|: product of all axis cardinalities."""
        n = 1
        for axis, vals in self.axis_values.items():
            # filter out None values for cardinality
            real_vals = [v for v in vals if v is not None]
            if real_vals:
                n *= len(real_vals)
        return n

    # ---- gap detection -------------------------------------------------

    def gaps_by_family(self) -> Dict[str, Dict[str, Any]]:
        """For each family, identify missing property combinations.

        Returns a dict per family with:
        - ``populated``: number of populated type cells.
        - ``theoretical``: number of theoretically possible cells.
        - ``coverage``: populated / theoretical.
        - ``missing_cleavage_types``: cleavage types with no linkers.
        - ``missing_attachment_modes``: attachment modes with no linkers.
        - ``missing_handle_types``: handle types with no linkers.
        """
        result = {}
        for fam in sorted(self.families):
            fam_types = {lt for lt in self.populated_types if lt.family == fam}

            # What values appear for this family?
            fam_handles = {lt.handle_type for lt in fam_types}
            fam_cleavages = {lt.cleavage_type for lt in fam_types if lt.cleavable}
            fam_attachments = {lt.attachment_mode for lt in fam_types}
            fam_cleavable_vals = {lt.cleavable for lt in fam_types}

            # What values exist globally but not for this family?
            all_handles_for_any = self.axis_values["handle_type"]
            all_cleavages = {v for v in self.axis_values["cleavage_type"] if v is not None}
            all_attachments = self.axis_values["attachment_mode"]

            # Theoretical max for this family
            n_ht = max(len(fam_handles), 1)
            n_clv = 2  # True/False
            n_clt = max(len(all_cleavages), 1)
            n_att = max(len(all_attachments), 1)
            theoretical = n_ht * n_clv * n_att  # simplified

            result[fam] = {
                "populated": len(fam_types),
                "theoretical": theoretical,
                "coverage": len(fam_types) / max(theoretical, 1),
                "n_linkers": sum(self.type_counts[lt] for lt in fam_types),
                "cleavable_available": True in fam_cleavable_vals,
                "non_cleavable_available": False in fam_cleavable_vals,
                "missing_cleavage_types": sorted(all_cleavages - fam_cleavages),
                "missing_attachment_modes": sorted(all_attachments - fam_attachments),
                "handle_types": sorted(fam_handles),
            }

        return result

    def design_gaps(self) -> List[Dict[str, Any]]:
        """Identify the most impactful design gaps across all families.

        Returns a ranked list of gaps, each described by what's missing
        and why it matters (how many assembly triples it would unlock).
        """
        gaps = []
        by_fam = self.gaps_by_family()

        for fam, info in by_fam.items():
            # Gap: no non-cleavable linkers
            if not info["non_cleavable_available"]:
                gaps.append({
                    "family": fam,
                    "gap_type": "no_non_cleavable_linkers",
                    "description": f"{fam} has no non-cleavable linker variants",
                    "impact": "Marker and surface-labeling applications require non-cleavable linkers",
                    "severity": "medium",
                })

            # Gap: no cleavable linkers
            if not info["cleavable_available"]:
                gaps.append({
                    "family": fam,
                    "gap_type": "no_cleavable_linkers",
                    "description": f"{fam} has no cleavable linker variants",
                    "impact": "ADC applications require cleavable linkers for payload release",
                    "severity": "high",
                })

            # Gap: missing cleavage mechanisms
            for ctype in info["missing_cleavage_types"]:
                gaps.append({
                    "family": fam,
                    "gap_type": "missing_cleavage_type",
                    "description": f"{fam} lacks {ctype} cleavage mechanism",
                    "impact": f"Other families support {ctype}; {fam} doesn't",
                    "severity": "low",
                    "detail": ctype,
                })

        # Sort by severity
        severity_order = {"high": 0, "medium": 1, "low": 2}
        gaps.sort(key=lambda g: severity_order.get(g["severity"], 3))
        return gaps

    # ---- bottleneck analysis -------------------------------------------

    def bottleneck_analysis(self) -> Dict[str, Dict[str, Any]]:
        """Identify which property axis is the tightest bottleneck.

        For each axis, compute how much the populated type count would
        change if that axis were collapsed (projected away).  The axis
        whose removal causes the largest *relative* increase in
        coverage is the bottleneck.
        """
        axes = ["handle_type", "cleavable", "cleavage_type", "attachment_mode"]
        baseline = self.n_populated
        result = {}

        for axis in axes:
            # Project each populated type by dropping this axis
            projected = set()
            for lt in self.populated_types:
                projected.add(lt.projection({axis}))

            collapsed_count = len(projected)
            # A large drop from baseline to collapsed means many types
            # differ ONLY on this axis — it's not a bottleneck, it's
            # providing diversity.  A small drop means removing it
            # doesn't change much — it's either redundant or constraining.
            compression = 1.0 - collapsed_count / max(baseline, 1)

            result[axis] = {
                "original_types": baseline,
                "after_collapse": collapsed_count,
                "compression": compression,
                "interpretation": (
                    "high diversity (not a bottleneck)" if compression > 0.3
                    else "moderate diversity" if compression > 0.1
                    else "low diversity — potential bottleneck"
                ),
            }

        return result

    # ---- fibre analysis for assembly triples ---------------------------

    def fibre_for_triple(
        self,
        family: str,
        handle_type_filter: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Analyse the linker type fibre for a given family (and optional handle).

        Returns distribution of cleavable/non-cleavable, attachment modes,
        and cleavage types within the fibre.
        """
        fam_types = [lt for lt in self.populated_types if lt.family == family]
        if handle_type_filter:
            fam_types = [lt for lt in fam_types if lt.handle_type == handle_type_filter]

        n = len(fam_types)
        total_linkers = sum(self.type_counts[lt] for lt in fam_types)

        clv_dist = Counter(lt.cleavable for lt in fam_types)
        att_dist = Counter(lt.attachment_mode for lt in fam_types)
        clt_dist = Counter(lt.cleavage_type for lt in fam_types if lt.cleavable)

        return {
            "family": family,
            "handle_filter": handle_type_filter,
            "n_types": n,
            "n_linkers": total_linkers,
            "cleavable_types": clv_dist.get(True, 0),
            "non_cleavable_types": clv_dist.get(False, 0),
            "attachment_modes": dict(att_dist),
            "cleavage_types": dict(clt_dist),
        }

    # ---- summary -------------------------------------------------------

    def summary(self) -> str:
        lines = [
            f"Design Space Summary",
            f"  Families:         {len(self.families)}  ({', '.join(sorted(self.families))})",
            f"  Concrete linkers: {self.n_total_linkers:,}",
            f"  Abstract types:   {self.n_populated}  (populated cells in T)",
            f"  Handle types:     {len(self.axis_values['handle_type'])}",
            f"  Attachment modes: {len(self.axis_values['attachment_mode'])}",
            f"  Cleavage types:   {len([v for v in self.axis_values['cleavage_type'] if v])}",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Family name normalisation
# ---------------------------------------------------------------------------

DEFAULT_FAMILY_NORM = {
    "Oxime_Ligation": "Oxime",
    "Oxime Ligation": "Oxime",
    "Hydrazone Ligation": "Hydrazone",
}


# ---------------------------------------------------------------------------
# Convenience
# ---------------------------------------------------------------------------

def default_linker_path() -> str:
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, "data", "linkers_enriched.json")


def analyse_design_space(library_path: Optional[str] = None) -> DesignSpace:
    """One-shot: load library, build design space, return it."""
    path = library_path or default_linker_path()
    return DesignSpace.from_library(path)
