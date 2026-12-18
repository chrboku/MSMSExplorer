"""Comparison of SIRIUS results with the formulas and SMILES reported in the spectra."""

from __future__ import annotations

import csv
import json
import re
import tkinter as tk
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .mgf_parser import Spectrum
from .sirius import (
    FIELD_FORMULA,
    FIELD_FORMULA_TOP15,
    FIELD_STRUCTURE_TOP15,
)

try:
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False

STRUCTURE_TOP_LEVELS = (1, 3, 10, 15)
_FORMULA_KEYS = (
    "formula",
    "molecular_formula",
    "molecularformula",
    "ch$formula",
    "compound_formula",
    "sumformula",
    "sum_formula",
)
_SMILES_KEYS = (
    "smiles",
    "ch$smiles",
    "canonical_smiles",
    "isomeric_smiles",
    "smiles_code",
    "compound_smiles",
)
_FORMULA_PATTERN = re.compile(r"(?:[A-Z][a-z]?\d*)+")
_ELEMENT_PATTERN = re.compile(r"([A-Z][a-z]?)(\d*)")


@dataclass
class ComparisonRow:
    """Comparison result of one spectrum.

    Attributes:
        spectrum_id: ID of the spectrum.
        reported_formula: Formula reported in the metadata (as written).
        sirius_formula: SIRIUS rank 1 formula.
        formula_top1: Whether the reported formula is the rank 1 formula (None if not comparable).
        formula_rank: Rank of the reported formula among the SIRIUS formulas (None if not predicted).
        reported_smiles: SMILES reported in the metadata.
        sirius_smiles: SIRIUS top-1 structure SMILES.
        structure_rank: Rank of the reported structure among the SIRIUS structures (None if not found).
        structure_comparable: Whether both a reported SMILES and SIRIUS structures exist.
    """

    spectrum_id: Any
    reported_formula: str = ""
    sirius_formula: str = ""
    formula_top1: Optional[bool] = None
    formula_rank: Optional[int] = None
    reported_smiles: str = ""
    sirius_smiles: str = ""
    structure_rank: Optional[int] = None
    structure_comparable: bool = False


@dataclass
class ComparisonSummary:
    """Aggregated comparison counts."""

    n_spectra: int = 0
    n_with_sirius: int = 0
    formula_comparable: int = 0
    formula_top1: int = 0
    formula_predicted: int = 0
    structure_comparable: int = 0
    structure_top: Dict[int, int] = field(
        default_factory=lambda: {level: 0 for level in STRUCTURE_TOP_LEVELS}
    )


def normalize_formula(text: Optional[str]) -> Optional[str]:
    """Return a canonical neutral formula string (elements sorted alphabetically).

    Charge signs and enclosing brackets are removed; adduct notation such as
    ``[M+H]+`` is not a formula and yields None.

    Args:
        text: Formula as reported, for example ``C6H12O6``, ``[C6H12O6]+`` or ``C6H12O6 2+``.

    Returns:
        Optional[str]: Canonical formula like ``C6H12O6``, or None if not parseable.
    """
    if not text:
        return None
    tokens = str(text).strip().split()
    if not tokens:
        return None
    candidate = re.sub(r"[+-]\d*$", "", tokens[0])
    if candidate.startswith("[") and candidate.endswith("]"):
        candidate = candidate[1:-1]
    if not _FORMULA_PATTERN.fullmatch(candidate):
        return None
    counts: Counter = Counter()
    for element, number in _ELEMENT_PATTERN.findall(candidate):
        counts[element] += int(number) if number else 1
    return "".join(
        f"{element}{count if count != 1 else ''}"
        for element, count in sorted(counts.items())
    )


@lru_cache(maxsize=None)
def structure_key(smiles: str) -> Optional[str]:
    """Return the InChIKey first block (connectivity) of the largest fragment of a SMILES.

    Args:
        smiles: SMILES string.

    Returns:
        Optional[str]: 14 character key, or None if RDKit is missing or the SMILES is invalid.
    """
    if not RDKIT_AVAILABLE or not smiles:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles.strip().split()[0])
        if mol is None:
            return None
        mol = rdMolStandardize.LargestFragmentChooser().choose(mol)
        key = Chem.MolToInchiKey(mol)
    except Exception:
        return None
    return key[:14] if key else None


def _loads_list(text: Optional[str]) -> List[Dict[str, Any]]:
    if not text:
        return []
    try:
        value = json.loads(text)
    except (TypeError, ValueError):
        return []
    return value if isinstance(value, list) else []


def detect_key(keys: Sequence[str], candidates: Sequence[str]) -> str:
    """Find the metadata key that most likely holds a formula or SMILES.

    Args:
        keys: All metadata keys.
        candidates: Lower-case key names in order of preference.

    Returns:
        str: The detected key or an empty string.
    """
    lookup: Dict[str, str] = {}
    for key in keys:
        if key.upper().startswith("SIRIUS_"):
            continue
        lowered = key.strip().lower()
        lookup.setdefault(lowered, key)
        lookup.setdefault(lowered.split("///")[-1], key)
    return next((lookup[name] for name in candidates if name in lookup), "")


def has_sirius_results(spectrum: Spectrum) -> bool:
    """Return True if the spectrum carries SIRIUS formula results."""
    return bool(
        spectrum.metadata.get(FIELD_FORMULA)
        or spectrum.metadata.get(FIELD_FORMULA_TOP15)
    )


def compare_spectra(
    spectra: Sequence[Spectrum], formula_key: str, smiles_key: str
) -> Tuple[List[ComparisonRow], ComparisonSummary]:
    """Compare the SIRIUS results of all spectra with the reported formula and SMILES.

    Args:
        spectra: Spectra to compare; those without SIRIUS results are ignored.
        formula_key: Metadata key of the reported formula (may be empty).
        smiles_key: Metadata key of the reported SMILES (may be empty).

    Returns:
        Tuple[List[ComparisonRow], ComparisonSummary]: Per-spectrum rows and the summary.
    """
    rows: List[ComparisonRow] = []
    summary = ComparisonSummary(n_spectra=len(spectra))
    for spectrum in spectra:
        if not has_sirius_results(spectrum):
            continue
        summary.n_with_sirius += 1
        row = ComparisonRow(spectrum_id=spectrum.spectrum_id)

        sirius_formula = spectrum.metadata.get(FIELD_FORMULA, "")
        row.sirius_formula = sirius_formula
        reported = (
            str(spectrum.metadata.get(formula_key, "")).strip() if formula_key else ""
        )
        row.reported_formula = reported
        reported_norm = normalize_formula(reported)
        top_norm = normalize_formula(sirius_formula)
        if reported_norm and top_norm:
            summary.formula_comparable += 1
            row.formula_top1 = reported_norm == top_norm
            summary.formula_top1 += int(row.formula_top1)
            for index, entry in enumerate(
                _loads_list(spectrum.metadata.get(FIELD_FORMULA_TOP15))
            ):
                if normalize_formula(entry.get("formula")) == reported_norm:
                    row.formula_rank = entry.get("rank") or index + 1
                    break
            summary.formula_predicted += int(row.formula_rank is not None)

        structures = _loads_list(spectrum.metadata.get(FIELD_STRUCTURE_TOP15))
        reported_smiles = (
            str(spectrum.metadata.get(smiles_key, "")).strip() if smiles_key else ""
        )
        row.reported_smiles = reported_smiles
        if structures:
            row.sirius_smiles = structures[0].get("smiles") or ""
        reported_key = structure_key(reported_smiles) if reported_smiles else None
        if reported_key and structures:
            row.structure_comparable = True
            summary.structure_comparable += 1
            for index, entry in enumerate(structures):
                entry_key = (entry.get("inchikey") or "")[:14] or structure_key(
                    entry.get("smiles") or ""
                )
                if entry_key == reported_key:
                    row.structure_rank = entry.get("rank") or index + 1
                    break
            if row.structure_rank is not None:
                for level in STRUCTURE_TOP_LEVELS:
                    summary.structure_top[level] += int(row.structure_rank <= level)
        rows.append(row)
    return rows, summary


def _pct(count: int, total: int) -> str:
    return f"{count} / {total} ({100.0 * count / total:.1f}%)" if total else "n/a"


class SiriusKeyDialog:
    """Small dialog to select the metadata keys with the reported formula and SMILES."""

    def __init__(self, parent: tk.Misc, keys: Sequence[str]):
        """Create the dialog.

        Args:
            parent: Parent window.
            keys: All metadata keys of the loaded spectra.
        """
        self.parent = parent
        self.result: Optional[Tuple[str, str]] = None
        self.dialog = tk.Toplevel(parent)
        self.dialog.title("Compare SIRIUS results")
        self.dialog.transient(parent)
        self.dialog.resizable(False, False)

        values = sorted(k for k in keys if not k.upper().startswith("SIRIUS_"))
        self.formula_var = tk.StringVar(value=detect_key(keys, _FORMULA_KEYS))
        self.smiles_var = tk.StringVar(value=detect_key(keys, _SMILES_KEYS))

        frame = ttk.Frame(self.dialog, padding=12)
        frame.pack(fill="both", expand=True)
        ttk.Label(
            frame,
            text="Select the metadata fields holding the reported data. Leave a field empty to skip that comparison.",
            wraplength=420,
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
        for row, (label, var) in enumerate(
            (
                ("Sum formula field", self.formula_var),
                ("SMILES field", self.smiles_var),
            ),
            start=1,
        ):
            ttk.Label(frame, text=label).grid(
                row=row, column=0, sticky="w", padx=(0, 8)
            )
            ttk.Combobox(frame, textvariable=var, values=[""] + values, width=40).grid(
                row=row, column=1, pady=2
            )
        buttons = ttk.Frame(frame)
        buttons.grid(row=3, column=0, columnspan=2, sticky="e", pady=(12, 0))
        ttk.Button(buttons, text="Cancel", command=self.dialog.destroy).pack(
            side="right"
        )
        ttk.Button(buttons, text="Compare", command=self._on_ok).pack(
            side="right", padx=(0, 8)
        )

    def _on_ok(self) -> None:
        if not self.formula_var.get().strip() and not self.smiles_var.get().strip():
            messagebox.showerror(
                "Compare SIRIUS results",
                "Please select at least one field.",
                parent=self.dialog,
            )
            return
        self.result = (self.formula_var.get().strip(), self.smiles_var.get().strip())
        self.dialog.destroy()

    def show(self) -> Optional[Tuple[str, str]]:
        """Show the dialog modally.

        Returns:
            Optional[Tuple[str, str]]: Formula key and SMILES key, or None if cancelled.
        """
        self.dialog.grab_set()
        self.dialog.wait_window()
        return self.result


class SiriusComparisonWindow:
    """Popup showing the summary and the per-spectrum comparison table."""

    COLUMNS = (
        ("id", "Spectrum", 80),
        ("reported_formula", "Reported formula", 120),
        ("sirius_formula", "SIRIUS rank 1 formula", 130),
        ("formula_top1", "Formula = rank 1", 100),
        ("formula_rank", "Reported formula rank", 120),
        ("reported_smiles", "Reported SMILES", 220),
        ("sirius_smiles", "SIRIUS top-1 SMILES", 220),
        ("structure_rank", "Structure rank", 90),
        ("top1", "Top-1", 55),
        ("top3", "Top-3", 55),
        ("top10", "Top-10", 55),
        ("top15", "Top-15", 55),
    )

    def __init__(
        self,
        parent: tk.Misc,
        rows: Sequence[ComparisonRow],
        summary: ComparisonSummary,
        formula_key: str,
        smiles_key: str,
    ):
        """Create and show the window.

        Args:
            parent: Parent window.
            rows: Per-spectrum comparison rows.
            summary: Aggregated counts.
            formula_key: Metadata key used for the reported formula.
            smiles_key: Metadata key used for the reported SMILES.
        """
        self.rows = list(rows)
        self.table_rows: List[Tuple[Any, ...]] = [self._table_row(r) for r in self.rows]
        self._sort_reverse: Dict[str, bool] = {}

        self.window = tk.Toplevel(parent)
        self.window.title("SIRIUS vs. reported data")
        self.window.geometry("1250x700")
        self.window.transient(parent)

        main = ttk.Frame(self.window, padding=10)
        main.pack(fill="both", expand=True)

        box = ttk.LabelFrame(main, text="Summary", padding=8)
        box.pack(fill="x")
        lines: List[Tuple[str, str]] = [
            (
                "Spectra with SIRIUS results",
                f"{summary.n_with_sirius} of {summary.n_spectra}",
            )
        ]
        if formula_key:
            total = summary.formula_comparable
            lines += [
                (
                    f"Sum formula (field '{formula_key}'), comparable spectra",
                    str(total),
                ),
                (
                    "a) Reported formula = SIRIUS rank 1 formula",
                    _pct(summary.formula_top1, total),
                ),
                (
                    "b) Reported formula predicted by SIRIUS (any rank)",
                    _pct(summary.formula_predicted, total),
                ),
            ]
        if smiles_key:
            total = summary.structure_comparable
            lines.append(
                (f"Structure (field '{smiles_key}'), comparable spectra", str(total))
            )
            if not RDKIT_AVAILABLE:
                lines.append(
                    ("", "RDKit is not available, structures cannot be compared")
                )
            for letter, level in (("c", 1), ("d", 3), ("d", 10), ("d", 15)):
                lines.append(
                    (
                        f"{letter}) Reported structure in SIRIUS top-{level}",
                        _pct(summary.structure_top[level], total),
                    )
                )
        for row, (label, value) in enumerate(lines):
            ttk.Label(box, text=label).grid(row=row, column=0, sticky="w", padx=(0, 16))
            ttk.Label(box, text=value, font=("TkDefaultFont", 9, "bold")).grid(
                row=row, column=1, sticky="w"
            )
        ttk.Label(
            main,
            text=(
                "Formulas are compared as neutral formulas; structures by the InChIKey "
                "first block (connectivity, no stereochemistry)."
            ),
            foreground="gray40",
        ).pack(anchor="w", pady=(4, 6))

        table_frame = ttk.Frame(main)
        table_frame.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(
            table_frame, columns=[c[0] for c in self.COLUMNS], show="headings"
        )
        for key, title, width in self.COLUMNS:
            self.tree.heading(key, text=title, command=lambda k=key: self._sort(k))
            self.tree.column(key, width=width, anchor="w")
        vsb = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        hsb = ttk.Scrollbar(table_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)
        self._fill()

        buttons = ttk.Frame(main)
        buttons.pack(fill="x", pady=(8, 0))
        ttk.Button(buttons, text="Close", command=self.window.destroy).pack(
            side="right"
        )
        ttk.Button(buttons, text="Export CSV...", command=self._export).pack(
            side="right", padx=(0, 8)
        )

    @staticmethod
    def _flag(value: Optional[bool]) -> str:
        return "" if value is None else ("yes" if value else "no")

    def _table_row(self, row: ComparisonRow) -> Tuple[Any, ...]:
        def top(level: int) -> str:
            if not row.structure_comparable:
                return ""
            return self._flag(
                row.structure_rank is not None and row.structure_rank <= level
            )

        formula_rank: Any = ""
        if row.formula_top1 is not None:
            formula_rank = (
                row.formula_rank if row.formula_rank is not None else "not predicted"
            )
        structure_rank: Any = ""
        if row.structure_comparable:
            structure_rank = (
                row.structure_rank if row.structure_rank is not None else "not found"
            )
        return (
            row.spectrum_id,
            row.reported_formula,
            row.sirius_formula,
            self._flag(row.formula_top1),
            formula_rank,
            row.reported_smiles,
            row.sirius_smiles,
            structure_rank,
            top(1),
            top(3),
            top(10),
            top(15),
        )

    def _fill(self) -> None:
        self.tree.delete(*self.tree.get_children())
        for values in self.table_rows:
            self.tree.insert("", "end", values=values)

    def _sort(self, column: str) -> None:
        index = [c[0] for c in self.COLUMNS].index(column)

        def sort_key(values: Tuple[Any, ...]):
            value = values[index]
            if isinstance(value, (int, float)):
                return (0, float(value), "")
            text = str(value)
            try:
                return (0, float(text), "")
            except ValueError:
                return (1, 0.0, text.lower())

        reverse = not self._sort_reverse.get(column, True)
        self._sort_reverse = {column: reverse}
        self.table_rows.sort(key=sort_key, reverse=reverse)
        self._fill()

    def _export(self) -> None:
        path = filedialog.asksaveasfilename(
            parent=self.window,
            title="Export comparison",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
        )
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow([c[1] for c in self.COLUMNS])
                writer.writerows(self.table_rows)
        except OSError as exc:
            messagebox.showerror(
                "Export failed",
                f"Could not write the file:\n{exc}\n\nPlease check the path and permissions.",
                parent=self.window,
            )


def show_sirius_comparison(
    parent: tk.Misc, spectra: Sequence[Spectrum], keys: Sequence[str]
) -> None:
    """Ask for the metadata fields and show the SIRIUS comparison popup.

    Args:
        parent: Parent window.
        spectra: All loaded spectra.
        keys: All metadata keys of the loaded spectra.
    """
    if not any(has_sirius_results(s) for s in spectra):
        messagebox.showinfo(
            "No SIRIUS results",
            "None of the loaded spectra has SIRIUS results. Run the SIRIUS annotation first.",
            parent=parent,
        )
        return
    selection = SiriusKeyDialog(parent, keys).show()
    if selection is None:
        return
    formula_key, smiles_key = selection
    if smiles_key and not RDKIT_AVAILABLE:
        messagebox.showwarning(
            "RDKit missing",
            "RDKit is required to compare structures; only formulas will be compared.",
            parent=parent,
        )
    rows, summary = compare_spectra(spectra, formula_key, smiles_key)
    SiriusComparisonWindow(parent, rows, summary, formula_key, smiles_key)
