"""Read-only inspection of detailed and reduced Cantera mechanisms.

Each function returns a small summary for the orchestrator (counts, short lists) and
prints the full lists for the user in a console panel, so long species and reaction
lists never enter the LLM context.
"""
from __future__ import annotations

import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Any

from rich.panel import Panel
from rich.text import Text

from .console import console
from .parameter_validation import match_mechanism_name, standardize_species_name

DETAILED_DIR = Path("data/detailed_mechanisms")
REDUCED_DIR = Path("outputs/reduced_mechanisms")
METRICS_DIR = REDUCED_DIR / "metrics"

# <date>-<ID>-<mechanism>[-error<limit>]-reduced_<n_species>.yaml (pymars reduced_model_path;
# older runs have no -error part). The lazy parent group lets the optional error part match.
_REDUCED_RE = re.compile(
    r"^(?P<run>\d{4}-\d{2}-\d{2}-ID\d{3}-(?P<parent>.+?)(?:-error(?P<error>[\d.]+))?)-reduced_(?P<n>\d+)$"
)

MAX_SPECIES_FOR_LLM = 30          # removed species names sent to the orchestrator
MAX_REACTIONS_DISPLAYED = 500     # reactions printed in the console panel
MAX_REDUCED_SUGGESTIONS = 10      # reduced names listed when a name cannot be resolved


class MechanismNotFoundError(Exception):
    """The requested mechanism name could not be resolved to a file."""


class MechanismInspector:
    def __init__(self) -> None:
        # path -> (mtime, Solution); large mechanisms take seconds to load.
        self._cache: dict[Path, tuple[float, Any]] = {}

    # ------------------------------------------------------------------ resolution

    @staticmethod
    def _detailed_names() -> list[str]:
        return sorted(p.stem for p in DETAILED_DIR.glob("*.yaml"))

    @staticmethod
    def _reduced_names() -> list[str]:
        files = sorted(REDUCED_DIR.glob("*-reduced_*.yaml"),
                       key=lambda p: p.stat().st_mtime, reverse=True)
        return [_REDUCED_RE.match(p.stem).group("run") for p in files if _REDUCED_RE.match(p.stem)]

    def resolve(self, name: str, recommended: str | None = None) -> dict[str, Any]:
        """Map a user/orchestrator mechanism name to a file.

        Accepted: a detailed mechanism name (fuzzy), a reduced mechanism name as reported by
        Run_DRGEP (e.g. 2026-12-17-ID001-gri30-error10), a reduced file name, a path inside the
        mechanism folders, or 'recommended'.
        """
        raw = name.strip()
        if raw.lower() == "recommended":
            if not recommended:
                raise MechanismNotFoundError("No recommended mechanism yet: run DRGEP first.")
            raw = recommended
        stem = Path(raw).name.removesuffix(".yaml")

        # Reduced: exact file stem, or the run name without the -reduced_<n> suffix.
        candidates = [REDUCED_DIR / f"{stem}.yaml"] + sorted(REDUCED_DIR.glob(f"{stem}-reduced_*.yaml"))
        for path in candidates:
            match = _REDUCED_RE.match(path.stem)
            if path.is_file() and match:
                return {"label": match.group("run"), "path": path, "kind": "reduced",
                        "parent": match.group("parent"),
                        "error_limit_percent": float(match.group("error")) if match.group("error") else None}

        # Detailed: exact, then fuzzy on the files that exist.
        detailed = self._detailed_names()
        exact = DETAILED_DIR / f"{stem}.yaml"
        matched = stem if exact.is_file() else match_mechanism_name(stem, detailed, threshold=80) if detailed else None
        if matched:
            return {"label": matched, "path": DETAILED_DIR / f"{matched}.yaml", "kind": "detailed"}

        raise MechanismNotFoundError(
            f"Mechanism {name!r} not found. Detailed mechanisms: {detailed}. "
            f"Recent reduced mechanisms: {self._reduced_names()[:MAX_REDUCED_SUGGESTIONS]}."
        )

    def load(self, path: Path):
        import cantera as ct  # imported lazily: only these tools need it at call time

        mtime = path.stat().st_mtime
        cached = self._cache.get(path)
        if cached and cached[0] == mtime:
            return cached[1]
        solution = ct.Solution(str(path))
        self._cache[path] = (mtime, solution)
        return solution

    @staticmethod
    def _metrics(label: str) -> dict[str, Any]:
        path = METRICS_DIR / f"{label}-metrics.pkl"
        if not path.is_file():
            return {}
        with path.open("rb") as handle:
            metrics = pickle.load(handle)
        error = metrics.get("maximum_idt_error_percent")
        return {"maximum_idt_error_percent": round(float(error), 3)} if error is not None else {}

    # ------------------------------------------------------------------ tools

    def inspect(self, name: str, recommended: str | None = None) -> dict[str, Any]:
        info = self.resolve(name, recommended)
        gas = self.load(info["path"])
        species = list(gas.species_names)
        equations = [r.equation for r in gas.reactions()]

        body = Text()
        body.append(f"File: {info['path']}\n")
        body.append(f"{len(species)} species, {len(equations)} reactions, "
                    f"elements: {', '.join(gas.element_names)}\n\n")
        body.append("Species:\n", style="bold")
        body.append(", ".join(species) + "\n\n")
        body.append("Reactions:\n", style="bold")
        for i, eq in enumerate(equations[:MAX_REACTIONS_DISPLAYED], start=1):
            body.append(f"{i:>5}  {eq}\n")
        if len(equations) > MAX_REACTIONS_DISPLAYED:
            body.append(f"  ... {len(equations) - MAX_REACTIONS_DISPLAYED} more reactions in the file.\n")
        console.print(Panel(body, title=f"Mechanism {info['label']}", border_style="blue", title_align="left"))

        result = {
            "mechanism": info["label"], "kind": info["kind"],
            "n_species": len(species), "n_reactions": len(equations),
            "elements": list(gas.element_names),
            "note": "The full species and reaction lists were shown to the user; they are not included here.",
        }
        if info["kind"] == "reduced":
            result.update(parent_mechanism=info["parent"], error_limit_percent=info["error_limit_percent"],
                          **self._metrics(info["label"]))
        return result

    def check_species(self, name: str, species: list[str], recommended: str | None = None) -> dict[str, Any]:
        info = self.resolve(name, recommended)
        gas = self.load(info["path"])
        by_upper = {sp.upper(): sp for sp in gas.species_names}

        # Reactions in which each species is a reactant or product (third-body efficiencies excluded).
        participation: Counter[str] = Counter()
        for reaction in gas.reactions():
            for sp in set(reaction.reactants) | set(reaction.products):
                participation[sp] += 1

        rows = []
        for requested in species:
            names = [requested.strip()]
            if names[0].upper() not in by_upper:
                # Common names and groups, e.g. "formaldehyde" -> CH2O, "NOx" -> NO, NO2, N2O.
                names = standardize_species_name(requested) or names
            for candidate in names:
                found = by_upper.get(candidate.upper())
                rows.append({"requested": requested, "species": found or candidate,
                             "present": found is not None,
                             "n_reactions": participation[found] if found else 0})

        body = Text()
        for row in rows:
            mark, style = ("present", "green") if row["present"] else ("absent", "red")
            label = row["species"] if row["species"] == row["requested"] else f"{row['species']} ({row['requested']})"
            body.append(f"{label:<30} ", style="bold")
            body.append(mark, style=style)
            if row["present"]:
                body.append(f"  - in {row['n_reactions']} reactions")
            body.append("\n")
        console.print(Panel(body, title=f"Species in {info['label']}", border_style="blue", title_align="left"))

        return {"mechanism": info["label"], "kind": info["kind"], "species": rows}

    def compare(self, name: str, reference: str | None = None, recommended: str | None = None) -> dict[str, Any]:
        info = self.resolve(name, recommended)
        if reference is None:
            if info["kind"] != "reduced":
                raise MechanismNotFoundError(
                    "A reference mechanism is required when the first mechanism is not a reduced one.")
            reference = info["parent"]
        ref_info = self.resolve(reference, recommended)
        gas, ref = self.load(info["path"]), self.load(ref_info["path"])

        species, ref_species = set(gas.species_names), set(ref.species_names)
        removed_species = [sp for sp in ref.species_names if sp not in species]
        added_species = [sp for sp in gas.species_names if sp not in ref_species]

        # Multisets: duplicate reactions share an equation and must be counted, not deduplicated.
        eqs, ref_eqs = Counter(r.equation for r in gas.reactions()), Counter(r.equation for r in ref.reactions())
        removed_reactions = list((ref_eqs - eqs).elements())
        added_reactions = list((eqs - ref_eqs).elements())
        removed_set = set(removed_species)
        to_report = ref_eqs - eqs
        removed_with_species = []  # (equation, removed species it involves), in reference order
        for reaction in ref.reactions():
            if to_report[reaction.equation] > 0:
                to_report[reaction.equation] -= 1
                involved = sorted((set(reaction.reactants) | set(reaction.products)) & removed_set)
                removed_with_species.append((reaction.equation, involved))

        n_sp, n_rx = gas.n_species, gas.n_reactions
        n_sp_ref, n_rx_ref = ref.n_species, ref.n_reactions

        body = Text()
        body.append(f"{'':<12}{'species':>10}{'reactions':>12}\n", style="bold")
        body.append(f"{'reference':<12}{n_sp_ref:>10}{n_rx_ref:>12}   {ref_info['label']}\n")
        body.append(f"{'compared':<12}{n_sp:>10}{n_rx:>12}   {info['label']}\n")
        body.append(f"{'remaining':<12}{100 * n_sp / n_sp_ref:>9.1f}%{100 * n_rx / n_rx_ref:>11.1f}%\n\n")
        body.append(f"Removed species ({len(removed_species)}):\n", style="bold")
        body.append((", ".join(removed_species) or "none") + "\n\n")
        body.append(f"Removed reactions ({len(removed_reactions)}):\n", style="bold")
        for eq, involved in removed_with_species[:MAX_REACTIONS_DISPLAYED]:
            body.append(f"  {eq}")
            if involved:
                body.append(f"   [{', '.join(involved)}]", style="dim")
            body.append("\n")
        if len(removed_with_species) > MAX_REACTIONS_DISPLAYED:
            body.append(f"  ... {len(removed_with_species) - MAX_REACTIONS_DISPLAYED} more.\n")
        if added_species or added_reactions:
            body.append(f"\nOnly in the compared mechanism: {len(added_species)} species, "
                        f"{len(added_reactions)} reactions.\n", style="yellow")
            if added_species:
                body.append(", ".join(added_species) + "\n")
        console.print(Panel(body, title=f"Compare {info['label']} vs {ref_info['label']}",
                            border_style="blue", title_align="left"))

        result = {
            "mechanism": info["label"], "reference": ref_info["label"],
            "n_species": n_sp, "n_reactions": n_rx,
            "reference_n_species": n_sp_ref, "reference_n_reactions": n_rx_ref,
            "remaining_species_percent": round(100 * n_sp / n_sp_ref, 1),
            "remaining_reactions_percent": round(100 * n_rx / n_rx_ref, 1),
            "n_removed_species": len(removed_species), "n_removed_reactions": len(removed_reactions),
            "removed_species": removed_species[:MAX_SPECIES_FOR_LLM],
            "note": "Full lists of removed species and reactions were shown to the user.",
        }
        if len(removed_species) > MAX_SPECIES_FOR_LLM:
            result["removed_species_truncated"] = True
        if added_species or added_reactions:
            result.update(n_species_only_in_mechanism=len(added_species),
                          n_reactions_only_in_mechanism=len(added_reactions))
        if info["kind"] == "reduced":
            result.update(self._metrics(info["label"]))
        return result
