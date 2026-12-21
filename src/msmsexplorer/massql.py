"""
Subset of the Mass Spec Query Language (MassQL) for filtering MS/MS spectra.

Based on https://mwang87.github.io/MassQueryLanguage_Documentation/ and extended by
boolean operators (AND, OR, NOT), brackets, a fragment-difference condition (MS2DELTA)
and intensity qualifiers relative to the precursor or a reference fragment.
"""

import csv
import io
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .common_tags import TAG_PRECURSOR_MZ, find_common_float
from .molecular_formula import MolecularFormula

KEYWORDS = ("QUERY", "WHERE", "FILTER", "AND", "OR", "NOT")
DATA_TYPES = (
    "MS2DATA",
    "MS1DATA",
    "SCANINFO",
    "SCANSUM",
    "SCANNUM",
    "SCANMAXINT",
    "SCANRANGESUM",
    "SCANMAXMZ",
    "SCANRUN",
)
CONDITIONS = ("MS2PROD", "MS2MZ", "MS2NL", "MS2PREC", "MS2DELTA", "X")
UNSUPPORTED_CONDITIONS = (
    "MS1MZ",
    "RTMIN",
    "RTMAX",
    "SCANMIN",
    "SCANMAX",
    "CHARGE",
    "POLARITY",
    "MOBILITY",
)
VALUE_QUALIFIERS = (
    "TOLERANCEMZ",
    "TOLERANCEPPM",
    "INTENSITYVALUE",
    "INTENSITYPERCENT",
    "INTENSITYTICPERCENT",
    "INTENSITYPRECPERCENT",
    "INTENSITYREFPERCENT",
    "INTENSITYREFMZ",
    "INTENSITYMATCH",
    "INTENSITYMATCHPERCENT",
    "CARDINALITY",
)
QUALIFIERS = VALUE_QUALIFIERS + ("EXCLUDED", "INTENSITYMATCHREFERENCE")
UNSUPPORTED_QUALIFIERS = ("MASSDEFECT",)
DEFAULT_INTENSITY_MATCH_PERCENT = 10.0
FUNCTIONS = ("FORMULA", "AMINOACIDDELTA", "RANGE", "MASSDEFECT")

# Conditions that can be visualized in a spectrum, and the cap of hits per spectrum
ANNOTATION_KINDS = ("MS2PROD", "MS2NL", "MS2DELTA")
MAX_ANNOTATION_HITS = 100

# Amino acid residue formulas (amino acid minus H2O) used by aminoaciddelta()
AMINO_ACID_RESIDUES = {
    "G": "C2H3NO",
    "A": "C3H5NO",
    "S": "C3H5NO2",
    "P": "C5H7NO",
    "V": "C5H9NO",
    "T": "C4H7NO2",
    "C": "C3H5NOS",
    "L": "C6H11NO",
    "I": "C6H11NO",
    "N": "C4H6N2O2",
    "D": "C4H5NO3",
    "Q": "C5H8N2O2",
    "K": "C6H12N2O",
    "E": "C5H7NO3",
    "M": "C5H9NOS",
    "H": "C6H7N3O",
    "F": "C9H9NO",
    "R": "C6H12N4O",
    "Y": "C9H9NO2",
    "W": "C11H10N2O",
}

DOCUMENTATION = """\
MassQL - Mass Spec Query Language (subset)
Based on https://mwang87.github.io/MassQueryLanguage_Documentation/

QUERY STRUCTURE
  QUERY scaninfo(MS2DATA) WHERE <condition> AND <condition> ...
  The "QUERY ... WHERE" prefix is optional; only MS2DATA is supported.
  Keywords are case-insensitive. Text after # up to the end of the line is a
  comment, e.g. "MS2PROD=91.05 # phenyl fragment".

CONDITIONS  (<condition>=<value>)
  MS2PROD=m     fragment peak at m/z m is present (synonym: MS2MZ)
  MS2NL=d       neutral loss d from the precursor (peak at precursor m/z - d)
  MS2PREC=m     precursor m/z equals m
  MS2DELTA=d    two fragments differ by d (neutral loss between fragments)
  MS2PROD=ANY   any peak (useful together with intensity qualifiers)
  The precursor m/z is read from the metadata keys set for "Precursor m/z" in
  Preferences > Common.

LOGICAL OPERATORS
  AND, OR, NOT and brackets ( ) can be combined freely, e.g.
    (MS2PROD=85.03 OR MS2PROD=127.04) AND NOT MS2NL=18.011
  Precedence: NOT before AND before OR. Qualifiers (see below) belong to a
  single condition and cannot follow a bracketed group.

VALUES
  Numbers and arithmetic: MS2PROD=100+14, MS2NL=2*18.0106
  formula(H2O)          monoisotopic mass of a formula
  aminoaciddelta(GA)    sum of amino acid residue masses
  (100 OR 104 OR 106)   alternative values; one must match, or use
  :CARDINALITY=range(min=2, max=3) to require 2 to 3 of them

VARIABLE X  (relations between peaks)
  MS2PROD=X AND MS2PROD=X-18.0106    two fragments 18.0106 apart
  MS2PROD=X AND MS2NL=X+16           fragment X and loss X+16 from precursor
  X=range(min=100, max=500)          limit X
  X=massdefect(min=0.1, max=0.3)     limit the decimal part of X
  A spectrum matches if any X satisfies the whole query. X must be used in at
  least one condition that is not negated.

QUALIFIERS  (appended with ":" to a condition)
  TOLERANCEMZ=0.01         m/z tolerance in Da
  TOLERANCEPPM=10          m/z tolerance in ppm
  (default: the tolerance set below the editor)
  EXCLUDED                 inverts the condition (same as NOT)
  INTENSITYVALUE=1000      minimum absolute intensity of the peak
  INTENSITYPERCENT=10      minimum % of the most abundant peak
  INTENSITYTICPERCENT=5    minimum % of the sum of all peak intensities
  INTENSITYPRECPERCENT=50  minimum % of the precursor peak in the spectrum
                           (fails if no precursor peak is found)
  INTENSITYREFMZ=m:INTENSITYREFPERCENT=p
                           minimum p % of the most abundant peak at m/z m
                           (fails if no peak is found at m)
  For MS2DELTA the intensity qualifiers apply to both peaks.

INTENSITY RATIOS IN A CHAIN  (only in seed queries MS2PROD=X AND MS2PROD=X-c ...)
  MS2PROD=X:INTENSITYMATCH=Y:INTENSITYMATCHREFERENCE
                           this peak is the reference; Y is its intensity
  MS2PROD=X+1.997954:INTENSITYMATCH=Y*0.3:INTENSITYMATCHPERCENT=20
                           intensity of the peak is 0.3 * Y, +/- 20 %
  Exactly one condition of the chain is the reference (INTENSITYMATCHREFERENCE).
  INTENSITYMATCHPERCENT defaults to 10. The expression must be linear in Y.
  INTENSITYPERCENT and the other intensity qualifiers can be combined with it.

NOT SUPPORTED
  MS1 conditions, RT/scan/charge/polarity/mobility conditions, FILTER clauses,
  INTENSITYMATCH outside of seed queries.

The filter is evaluated when "Apply" is pressed; press it again after the
peaks of the spectra have been edited.
"""


class MassQLError(ValueError):
    """Raised when a MassQL query cannot be parsed or evaluated.

    Attributes:
        position (Optional[int]): Character offset of the error in the query, if known.
    """

    def __init__(self, message: str, position: Optional[int] = None):
        """Create the error.

        Args:
            message (str): Description of the problem.
            position (Optional[int]): Character offset of the problem in the query.
        """
        super().__init__(message)
        self.position = position


@dataclass(frozen=True)
class Tolerance:
    """An m/z tolerance in Da or ppm.

    Attributes:
        value (float): Tolerance value.
        unit (str): ``"Da"`` or ``"ppm"``.
    """

    value: float
    unit: str = "Da"

    def __post_init__(self):
        if self.unit not in ("Da", "ppm"):
            raise ValueError(f"Unknown tolerance unit '{self.unit}'")
        if not math.isfinite(self.value) or self.value < 0:
            raise ValueError("The tolerance must be a non-negative number")

    def window(self, mz: Any) -> Any:
        """Return the absolute tolerance in Da around the given m/z.

        Args:
            mz (float | np.ndarray): m/z value(s).

        Returns:
            float | np.ndarray: Half-width of the tolerance window in Da.
        """
        if self.unit == "ppm":
            return np.abs(mz) * self.value * 1e-6
        return self.value


# --------------------------------------------------------------------------- tokens


@dataclass(frozen=True)
class Token:
    """A lexical token of a MassQL query."""

    kind: str  # "number", "ident" or "op"
    text: str
    start: int
    end: int

    @property
    def upper(self) -> str:
        """Upper-case token text."""
        return self.text.upper()


_TOKEN_PATTERN = re.compile(
    r"(?P<ws>\s+)"
    r"|(?P<comment>#[^\n]*)"
    r"|(?P<number>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
    r"|(?P<ident>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<op>[()=:+\-*/,])"
)


def tokenize(text: str) -> List[Token]:
    """Split a MassQL query into tokens.

    Args:
        text (str): Query text.

    Returns:
        List[Token]: Tokens without whitespace and comments.

    Raises:
        MassQLError: If the text contains an unexpected character.
    """
    tokens = []
    pos = 0
    while pos < len(text):
        match = _TOKEN_PATTERN.match(text, pos)
        if match is None:
            raise MassQLError(f"Unexpected character '{text[pos]}'", pos)
        kind = match.lastgroup
        if kind in ("number", "ident", "op"):
            tokens.append(Token(kind, match.group(), match.start(), match.end()))
        pos = match.end()
    return tokens


# ------------------------------------------------------------------ value expressions


class ValueExpr:
    """Arithmetic expression for an m/z or mass value, optionally using the variable X."""

    def __init__(self, func: Callable[[Optional[float]], float], uses_x: bool, start):
        self._func = func
        self.uses_x = uses_x
        self.start = start
        self.slope = 0.0
        self.intercept = 0.0 if uses_x else func(None)
        if uses_x:
            self._linearize()

    def _linearize(self):
        """Describe the expression as slope * X + intercept (required to search X)."""
        f0, f1, f2 = self._func(0.0), self._func(1.0), self._func(2.0)
        self.intercept = f0
        self.slope = f1 - f0
        if abs(f2 - (2 * self.slope + f0)) > 1e-9 * max(1.0, abs(f2)):
            raise MassQLError("Expressions must be linear in X", self.start)

    def __call__(self, x: Optional[float]) -> float:
        """Evaluate the expression for the given value of X."""
        if not self.uses_x:
            return self.intercept
        if x is None:
            raise MassQLError("Variable X has no value", self.start)
        return self.slope * x + self.intercept

    def solve(self, values: np.ndarray) -> np.ndarray:
        """Return the values of X for which the expression equals each given value."""
        return (values - self.intercept) / self.slope


class _ValueList:
    """Bracketed list of alternative values, e.g. ``(100 OR 104)``."""

    def __init__(self, items: List[ValueExpr], start: int):
        self.items = items
        self.start = start


# -------------------------------------------------------------------- query nodes


@dataclass
class SpectrumData:
    """Peaks and precursor of one spectrum prepared for fast matching."""

    mz: np.ndarray
    intensity: np.ndarray
    precursor_mz: Optional[float]
    cache: Dict[int, np.ndarray] = field(default_factory=dict)

    @classmethod
    def from_spectrum(cls, spectrum: Any) -> "SpectrumData":
        """Build the matching data from a Spectrum object.

        Args:
            spectrum (Spectrum): Spectrum with ``ions`` (n x 2 array) and ``metadata``.

        Returns:
            SpectrumData: Peaks sorted by m/z and the precursor m/z (None if unknown).
        """
        ions = np.asarray(spectrum.ions, dtype=float)
        if ions.ndim != 2 or ions.shape[0] == 0 or ions.shape[1] < 2:
            mz = np.empty(0)
            intensity = np.empty(0)
        else:
            order = np.argsort(ions[:, 0], kind="stable")
            mz = ions[order, 0]
            intensity = ions[order, 1]
        return cls(mz, intensity, get_precursor_mz(spectrum))

    def peaks_in_window(self, center: float, tol: float) -> slice:
        """Return the slice of peaks within center +/- tol."""
        lo = np.searchsorted(self.mz, center - tol, side="left")
        hi = np.searchsorted(self.mz, center + tol, side="right")
        return slice(lo, hi)

    def max_intensity_at(self, center: float, tol: float) -> Optional[float]:
        """Return the highest intensity within center +/- tol, or None if there is no peak."""
        window = self.intensity[self.peaks_in_window(center, tol)]
        return float(window.max()) if window.size else None


def get_precursor_mz(spectrum: Any) -> Optional[float]:
    """Read the precursor m/z from the spectrum metadata.

    The metadata keys are the ones configured for the common tag "Precursor m/z"
    in the preferences; the first key found is used.

    Args:
        spectrum (Spectrum): Spectrum with a ``metadata`` dictionary.

    Returns:
        Optional[float]: Precursor m/z, or None if missing or not numeric.
    """
    mz = find_common_float(spectrum, TAG_PRECURSOR_MZ)
    return mz if mz is not None and math.isfinite(mz) else None


class Node:
    """Base class of the boolean query tree."""

    def evaluate(self, data: SpectrumData, x: Optional[float], tol: Tolerance) -> bool:
        """Return True if the spectrum satisfies this node for the given X."""
        raise NotImplementedError

    def conditions(self) -> List["Condition"]:
        """Return all peak conditions in this subtree."""
        return []

    def required_conditions(self) -> List["Condition"]:
        """Return conditions that must be true for the whole subtree to be true."""
        return []


class AndNode(Node):
    """Logical AND of child nodes."""

    def __init__(self, children: List[Node]):
        self.children = children

    def evaluate(self, data, x, tol):
        return all(child.evaluate(data, x, tol) for child in self.children)

    def conditions(self):
        return [c for child in self.children for c in child.conditions()]

    def required_conditions(self):
        return [c for child in self.children for c in child.required_conditions()]


class OrNode(Node):
    """Logical OR of child nodes."""

    def __init__(self, children: List[Node]):
        self.children = children

    def evaluate(self, data, x, tol):
        return any(child.evaluate(data, x, tol) for child in self.children)

    def conditions(self):
        return [c for child in self.children for c in child.conditions()]


class NotNode(Node):
    """Logical NOT of a child node."""

    def __init__(self, child: Node):
        self.child = child

    def evaluate(self, data, x, tol):
        return not self.child.evaluate(data, x, tol)

    def conditions(self):
        return self.child.conditions()


class XConstraint(Node):
    """Constraint on the variable X: ``range`` or ``massdefect``."""

    def __init__(self, kind: str, minimum: float, maximum: float):
        self.kind = kind
        self.minimum = minimum
        self.maximum = maximum

    def evaluate(self, data, x, tol):
        if x is None:
            return False
        value = x - math.floor(x) if self.kind == "MASSDEFECT" else x
        return self.minimum <= value <= self.maximum


class Condition(Node):
    """A peak condition (MS2PROD, MS2NL, MS2PREC, MS2DELTA) with its qualifiers."""

    def __init__(self, kind: str, values: Optional[List[ValueExpr]], start: int):
        self.kind = kind
        self.values = values  # None means ANY
        self.start = start
        self.tolerance: Optional[Tolerance] = None
        self.excluded = False
        self.cardinality: Tuple[float, float] = (1, math.inf)
        self.min_value: Optional[float] = None
        self.min_percent: Optional[float] = None
        self.min_tic_percent: Optional[float] = None
        self.min_prec_percent: Optional[float] = None
        self.min_ref_percent: Optional[float] = None
        self.ref_mz: Optional[ValueExpr] = None
        # Intensity relation to the reference peak of a seed query; the expression
        # is evaluated for Y, the intensity of the reference peak
        self.intensity_match: Optional[ValueExpr] = None
        self.intensity_match_percent: Optional[float] = None
        self.intensity_match_reference = False

    @property
    def uses_x(self) -> bool:
        """True if a value of this condition depends on X."""
        return any(v.uses_x for v in self.values or [])

    @property
    def has_intensity_match(self) -> bool:
        """True if the condition takes part in an INTENSITYMATCH relation."""
        return (
            self.intensity_match is not None
            or self.intensity_match_percent is not None
            or self.intensity_match_reference
        )

    def matches_intensity(self, intensity: float, reference: float) -> bool:
        """Check the intensity relation to the reference peak.

        Args:
            intensity (float): Intensity of the peak of this condition.
            reference (float): Intensity of the reference peak (Y).

        Returns:
            bool: True if there is no INTENSITYMATCH or the intensity is within
            INTENSITYMATCHPERCENT of the expected intensity.
        """
        if self.intensity_match is None:
            return True
        expected = self.intensity_match(reference)
        percent = self.intensity_match_percent
        if percent is None:
            percent = DEFAULT_INTENSITY_MATCH_PERCENT
        return abs(intensity - expected) <= percent / 100.0 * abs(expected)

    @property
    def has_intensity_qualifier(self) -> bool:
        """True if any intensity qualifier is set."""
        return self.has_intensity_match or any(
            q is not None
            for q in (
                self.min_value,
                self.min_percent,
                self.min_tic_percent,
                self.min_prec_percent,
                self.min_ref_percent,
            )
        )

    def conditions(self):
        return [self]

    def required_conditions(self):
        if self.excluded or self.cardinality[0] < 1:
            return []
        return [self]

    def _tol(self, default: Tolerance) -> Tolerance:
        return self.tolerance or default

    def peak_mask(
        self, data: SpectrumData, x: Optional[float], tol: Tolerance
    ) -> np.ndarray:
        """Return a boolean mask of peaks fulfilling the intensity qualifiers.

        Args:
            data (SpectrumData): Prepared spectrum.
            x (Optional[float]): Current value of X.
            tol (Tolerance): Default tolerance.

        Returns:
            np.ndarray: Boolean mask aligned with ``data.mz``.
        """
        x_dependent = self.ref_mz is not None and self.ref_mz.uses_x
        if not x_dependent and id(self) in data.cache:
            return data.cache[id(self)]

        intensity = data.intensity
        mask = np.ones(intensity.shape, dtype=bool)
        if self.min_value is not None:
            mask &= intensity >= self.min_value
        if intensity.size and self.min_percent is not None:
            mask &= intensity >= self.min_percent / 100.0 * intensity.max()
        if intensity.size and self.min_tic_percent is not None:
            mask &= intensity >= self.min_tic_percent / 100.0 * intensity.sum()
        tolerance = self._tol(tol)
        if self.min_prec_percent is not None:
            reference = None
            if data.precursor_mz is not None:
                reference = data.max_intensity_at(
                    data.precursor_mz, tolerance.window(data.precursor_mz)
                )
            if reference is None:
                mask[:] = False
            else:
                mask &= intensity >= self.min_prec_percent / 100.0 * reference
        if self.min_ref_percent is not None and self.ref_mz is not None:
            ref_mz = self.ref_mz(x)
            reference = data.max_intensity_at(ref_mz, tolerance.window(ref_mz))
            if reference is None:
                mask[:] = False
            else:
                mask &= intensity >= self.min_ref_percent / 100.0 * reference

        if not x_dependent:
            data.cache[id(self)] = mask
        return mask

    def _matches_value(
        self,
        data: SpectrumData,
        value: Optional[float],
        tol: Tolerance,
        mask: np.ndarray,
    ) -> bool:
        """Check a single (already evaluated) value of the condition."""
        if self.kind == "MS2PREC":
            if data.precursor_mz is None:
                return False
            return abs(data.precursor_mz - value) <= tol.window(value)

        if value is None:  # ANY
            return bool(mask.any())

        if self.kind == "MS2PROD":
            target = value
        elif self.kind == "MS2NL":
            if data.precursor_mz is None:
                return False
            target = data.precursor_mz - value
        else:  # MS2DELTA
            mz = data.mz[mask]
            if mz.size < 2:
                return False
            targets = mz + abs(value)
            window = tol.window(targets)
            lo = np.searchsorted(mz, targets - window, side="left")
            hi = np.searchsorted(mz, targets + window, side="right")
            # Exclude the peak itself when the difference is within the tolerance
            index = np.arange(mz.size)
            own = (lo <= index) & (index < hi)
            return bool(np.any(hi - lo - own > 0))

        return bool(mask[data.peaks_in_window(target, tol.window(target))].any())

    def evaluate(self, data, x, tol):
        tolerance = self._tol(tol)
        mask = self.peak_mask(data, x, tol)
        if self.values is None:
            result = self._matches_value(data, None, tolerance, mask)
        else:
            count = sum(
                self._matches_value(data, value(x), tolerance, mask)
                for value in self.values
            )
            result = self.cardinality[0] <= count <= self.cardinality[1]
        return result != self.excluded

    def x_candidates(self, data: SpectrumData, tol: Tolerance) -> np.ndarray:
        """Return values of X for which a value of this condition hits a peak exactly.

        Args:
            data (SpectrumData): Prepared spectrum.
            tol (Tolerance): Default tolerance.

        Returns:
            np.ndarray: Candidate values of X.
        """
        mask = (
            np.ones(data.mz.shape, dtype=bool)
            if self.ref_mz is not None and self.ref_mz.uses_x
            else self.peak_mask(data, None, tol)
        )
        mz = data.mz[mask]
        prec = data.precursor_mz
        if self.kind == "MS2PROD":
            observed = mz
        elif self.kind == "MS2NL":
            observed = prec - mz if prec is not None else np.empty(0)
        elif self.kind == "MS2PREC":
            observed = np.array([prec]) if prec is not None else np.empty(0)
        else:  # MS2DELTA
            diffs = mz[None, :] - mz[:, None]
            observed = diffs[diffs > 0]

        parts = [
            value.solve(observed)
            for value in self.values or []
            if value.uses_x and value.slope != 0
        ]
        return np.concatenate(parts) if parts else np.empty(0)


# ----------------------------------------------------------------------- parser


class _Parser:
    """Recursive-descent parser for the supported MassQL subset."""

    def __init__(self, text: str):
        self.text = text
        self.tokens = tokenize(text)
        self.index = 0
        self._y_variable = False  # True while parsing the expression of INTENSITYMATCH

    # token helpers
    def peek(self, offset: int = 0) -> Optional[Token]:
        index = self.index + offset
        return self.tokens[index] if index < len(self.tokens) else None

    def next(self) -> Token:
        token = self.peek()
        if token is None:
            raise MassQLError("Unexpected end of query", len(self.text))
        self.index += 1
        return token

    def at_word(self, *words: str) -> bool:
        token = self.peek()
        return token is not None and token.kind == "ident" and token.upper in words

    def at_op(self, op: str) -> bool:
        token = self.peek()
        return token is not None and token.kind == "op" and token.text == op

    def expect_op(self, op: str) -> Token:
        token = self.peek()
        if token is None or token.kind != "op" or token.text != op:
            position = token.start if token else len(self.text)
            found = f"'{token.text}'" if token else "end of query"
            raise MassQLError(f"Expected '{op}' but found {found}", position)
        return self.next()

    def expect_ident(self, what: str) -> Token:
        token = self.peek()
        if token is None or token.kind != "ident":
            position = token.start if token else len(self.text)
            raise MassQLError(f"Expected {what}", position)
        return self.next()

    # grammar
    def parse(self) -> Node:
        if not self.tokens:
            raise MassQLError("The query is empty", 0)
        if self.at_word("QUERY"):
            self.next()
            self._parse_data_type()
        if self.at_word("WHERE"):
            self.next()
        if self.peek() is None:
            raise MassQLError("No condition given after WHERE", len(self.text))
        root = self._parse_or()
        token = self.peek()
        if token is not None:
            if token.kind == "ident" and token.upper == "FILTER":
                raise MassQLError("FILTER clauses are not supported", token.start)
            raise MassQLError(f"Unexpected '{token.text}'", token.start)
        return root

    def _parse_data_type(self):
        start = self.peek()
        seen = []
        while self.peek() is not None and not self.at_word("WHERE"):
            token = self.next()
            if token.kind == "ident":
                seen.append(token)
        names = [t.upper for t in seen]
        if "MS1DATA" in names:
            token = seen[names.index("MS1DATA")]
            raise MassQLError("Only MS2DATA queries are supported", token.start)
        if "MS2DATA" not in names:
            position = start.start if start else len(self.text)
            raise MassQLError("Expected MS2DATA after QUERY", position)

    def _parse_or(self) -> Node:
        children = [self._parse_and()]
        while self.at_word("OR"):
            self.next()
            children.append(self._parse_and())
        return children[0] if len(children) == 1 else OrNode(children)

    def _parse_and(self) -> Node:
        children = [self._parse_not()]
        while self.at_word("AND"):
            self.next()
            children.append(self._parse_not())
        return children[0] if len(children) == 1 else AndNode(children)

    def _parse_not(self) -> Node:
        if self.at_word("NOT"):
            self.next()
            return NotNode(self._parse_not())
        if self.at_op("("):
            self.next()
            node = self._parse_or()
            self.expect_op(")")
            return node
        return self._parse_condition()

    def _parse_condition(self) -> Node:
        token = self.expect_ident("a condition such as MS2PROD, MS2NL or MS2DELTA")
        name = token.upper
        if name in UNSUPPORTED_CONDITIONS:
            raise MassQLError(f"Condition {token.text} is not supported", token.start)
        if name not in CONDITIONS:
            raise MassQLError(f"Unknown condition '{token.text}'", token.start)
        self.expect_op("=")

        if name == "X":
            func = self.expect_ident("range(...) or massdefect(...)")
            if func.upper not in ("RANGE", "MASSDEFECT"):
                raise MassQLError(
                    "X can only be limited with range(...) or massdefect(...)",
                    func.start,
                )
            minimum, maximum = self._parse_min_max(func.start)
            return XConstraint(func.upper, minimum, maximum)

        kind = "MS2PROD" if name == "MS2MZ" else name
        if self.at_word("ANY"):
            any_token = self.next()
            if kind != "MS2PROD":
                raise MassQLError("ANY is only allowed for MS2PROD", any_token.start)
            values = None
        else:
            value = self._parse_additive()
            values = value.items if isinstance(value, _ValueList) else [value]
        condition = Condition(kind, values, token.start)
        while self.at_op(":"):
            self.next()
            self._parse_qualifier(condition)
        self._validate_condition(condition)
        return condition

    def _parse_qualifier(self, condition: Condition):
        token = self.expect_ident("a qualifier")
        name = token.upper
        if name in UNSUPPORTED_QUALIFIERS:
            raise MassQLError(f"Qualifier {token.text} is not supported", token.start)
        if name not in QUALIFIERS:
            raise MassQLError(f"Unknown qualifier '{token.text}'", token.start)
        if name == "EXCLUDED":
            condition.excluded = True
            return
        if name == "INTENSITYMATCHREFERENCE":
            condition.intensity_match_reference = True
            return
        self.expect_op("=")
        if name == "INTENSITYMATCH":
            self._y_variable = True
            try:
                expression = self._parse_single_value()
            finally:
                self._y_variable = False
            if not expression.uses_x:
                raise MassQLError(
                    "INTENSITYMATCH must use the variable Y, e.g. Y*0.5",
                    expression.start,
                )
            condition.intensity_match = expression
            return
        if name == "CARDINALITY":
            func = self.expect_ident("range(min=..., max=...)")
            if func.upper != "RANGE":
                raise MassQLError("CARDINALITY expects range(...)", func.start)
            condition.cardinality = self._parse_min_max(func.start)
            return
        if name == "INTENSITYREFMZ":
            condition.ref_mz = self._parse_single_value()
            return

        value_start = self.peek().start if self.peek() else len(self.text)
        value = self._parse_constant()
        if value < 0:
            raise MassQLError(f"{token.text} must not be negative", value_start)
        if name == "TOLERANCEMZ":
            condition.tolerance = Tolerance(value, "Da")
        elif name == "TOLERANCEPPM":
            condition.tolerance = Tolerance(value, "ppm")
        elif name == "INTENSITYVALUE":
            condition.min_value = value
        elif name == "INTENSITYPERCENT":
            condition.min_percent = value
        elif name == "INTENSITYTICPERCENT":
            condition.min_tic_percent = value
        elif name == "INTENSITYPRECPERCENT":
            condition.min_prec_percent = value
        elif name == "INTENSITYREFPERCENT":
            condition.min_ref_percent = value
        elif name == "INTENSITYMATCHPERCENT":
            condition.intensity_match_percent = value

    def _validate_condition(self, condition: Condition):
        position = condition.start
        if (
            condition.intensity_match_percent is not None
            and condition.intensity_match is None
        ):
            raise MassQLError("INTENSITYMATCHPERCENT requires INTENSITYMATCH", position)
        if (condition.ref_mz is None) != (condition.min_ref_percent is None):
            raise MassQLError(
                "INTENSITYREFMZ and INTENSITYREFPERCENT must be used together", position
            )
        if condition.kind == "MS2PREC" and condition.has_intensity_qualifier:
            raise MassQLError(
                "Intensity qualifiers cannot be used with MS2PREC", position
            )
        minimum, maximum = condition.cardinality
        if minimum > maximum:
            raise MassQLError("CARDINALITY min must not exceed max", position)

    def _parse_min_max(self, position: int) -> Tuple[float, float]:
        """Parse ``(min=a, max=b)`` after range or massdefect."""
        self.expect_op("(")
        bounds: Dict[str, float] = {}
        while True:
            key = self.expect_ident("min or max")
            if key.upper not in ("MIN", "MAX") or key.upper in bounds:
                raise MassQLError("Expected min=... and max=...", key.start)
            self.expect_op("=")
            bounds[key.upper] = self._parse_constant()
            if not self.at_op(","):
                break
            self.next()
        self.expect_op(")")
        minimum = bounds.get("MIN", -math.inf)
        maximum = bounds.get("MAX", math.inf)
        if minimum > maximum:
            raise MassQLError("min must not be larger than max", position)
        return minimum, maximum

    def _parse_constant(self) -> float:
        """Parse an arithmetic expression that must not use X."""
        value = self._parse_single_value()
        if value.uses_x:
            raise MassQLError("X cannot be used here", value.start)
        return value(None)

    def _parse_single_value(self) -> ValueExpr:
        value = self._parse_additive()
        if isinstance(value, _ValueList):
            raise MassQLError("A list of values is not allowed here", value.start)
        return value

    def _parse_additive(self):
        left = self._parse_term()
        while self.at_op("+") or self.at_op("-"):
            op = self.next()
            right = self._parse_term()
            left = self._combine(op, left, right)
        return left

    def _parse_term(self):
        left = self._parse_factor()
        while self.at_op("*") or self.at_op("/"):
            op = self.next()
            right = self._parse_factor()
            left = self._combine(op, left, right)
        return left

    def _combine(self, op: Token, left, right) -> ValueExpr:
        for operand in (left, right):
            if isinstance(operand, _ValueList):
                raise MassQLError(
                    "A list of values cannot be used in arithmetic", operand.start
                )
        if op.text == "/" and not right.uses_x and right(None) == 0:
            raise MassQLError("Division by zero", op.start)
        if op.text == "/" and right.uses_x:
            raise MassQLError("Dividing by X is not supported", op.start)
        operations = {
            "+": lambda a, b: a + b,
            "-": lambda a, b: a - b,
            "*": lambda a, b: a * b,
            "/": lambda a, b: a / b,
        }
        operation = operations[op.text]
        lf, rf = left._func, right._func
        return ValueExpr(
            lambda x: operation(lf(x), rf(x)),
            left.uses_x or right.uses_x,
            left.start,
        )

    def _parse_factor(self):
        token = self.next()
        if token.kind == "op" and token.text == "-":
            operand = self._parse_factor()
            if isinstance(operand, _ValueList):
                raise MassQLError("A list of values cannot be negated", operand.start)
            func = operand._func
            return ValueExpr(lambda x: -func(x), operand.uses_x, token.start)
        if token.kind == "op" and token.text == "+":
            return self._parse_factor()
        if token.kind == "number":
            number = float(token.text)
            return ValueExpr(lambda _x: number, False, token.start)
        if token.kind == "op" and token.text == "(":
            items = [self._parse_additive()]
            while self.at_word("OR"):
                self.next()
                items.append(self._parse_additive())
            self.expect_op(")")
            if len(items) == 1:
                return items[0]
            for item in items:
                if isinstance(item, _ValueList):
                    raise MassQLError("Value lists cannot be nested", item.start)
            return _ValueList(items, token.start)
        if token.kind == "ident":
            name = token.upper
            if name == ("Y" if self._y_variable else "X"):
                return ValueExpr(lambda x: x, True, token.start)
            if name in ("FORMULA", "AMINOACIDDELTA"):
                self.expect_op("(")
                argument = self.expect_ident("a formula or amino acid sequence")
                self.expect_op(")")
                if name == "FORMULA":
                    mass = formula_mass(argument.text, argument.start)
                else:
                    mass = amino_acid_delta(argument.text, argument.start)
                return ValueExpr(lambda _x: mass, False, token.start)
            raise MassQLError(f"Unexpected '{token.text}' in value", token.start)
        raise MassQLError(f"Unexpected '{token.text}' in value", token.start)


def formula_mass(formula: str, position: Optional[int] = None) -> float:
    """Return the monoisotopic mass of a molecular formula such as ``C6H12O6``.

    Args:
        formula (str): Molecular formula without charges or brackets.
        position (Optional[int]): Position in the query, used for error messages.

    Returns:
        float: Monoisotopic mass.

    Raises:
        MassQLError: If the formula is malformed or contains unknown elements.
    """
    if not re.fullmatch(r"(?:[A-Z][a-z]?\d*)+", formula):
        raise MassQLError(f"Invalid formula '{formula}'", position)
    for element in re.findall(r"[A-Z][a-z]?", formula):
        if element not in MolecularFormula.ATOMIC_MASSES:
            raise MassQLError(f"Unknown element '{element}' in formula", position)
    return MolecularFormula(formula).get_exact_mass()


def amino_acid_delta(sequence: str, position: Optional[int] = None) -> float:
    """Return the summed residue masses of an amino acid sequence such as ``GA``.

    Args:
        sequence (str): One-letter amino acid codes.
        position (Optional[int]): Position in the query, used for error messages.

    Returns:
        float: Summed monoisotopic residue masses.

    Raises:
        MassQLError: If the sequence contains unknown amino acid codes.
    """
    total = 0.0
    for letter in sequence.upper():
        if letter not in AMINO_ACID_RESIDUES:
            raise MassQLError(f"Unknown amino acid '{letter}'", position)
        total += MolecularFormula(AMINO_ACID_RESIDUES[letter]).get_exact_mass()
    return total


# ------------------------------------------------------------------------ query


def _remove_comments(text: str) -> Tuple[str, List[int]]:
    """Remove every "#" and the text after it up to the end of its line.

    Args:
        text (str): Query text.

    Returns:
        Tuple[str, List[int]]: The query without comments, and for each character
        of that query (plus the end) its offset in the original text.
    """
    kept_chars = []
    offsets = []
    in_comment = False
    for index, char in enumerate(text):
        if char == "\n":
            in_comment = False
        elif char == "#":
            in_comment = True
        if not in_comment:
            kept_chars.append(char)
            offsets.append(index)
    offsets.append(len(text))
    return "".join(kept_chars), offsets


def strip_comments(text: str) -> str:
    """Return the query text without its comments.

    Args:
        text (str): Query text, possibly containing "#" comments.

    Returns:
        str: The query text with every comment removed.
    """
    return _remove_comments(text)[0]


MASSQL_TSV_COLUMNS = ("name", "description", "massql")


def parse_massql_tsv(content: str) -> List[Tuple[str, str, str]]:
    """Read named MassQL queries from tab-separated text.

    The first row is a header if it contains a column named "name", "description"
    or "massql" (case-insensitive). Otherwise the columns are taken by position:
    name, description and query. Rows without a query are skipped.

    Args:
        content (str): Text of the TSV file.

    Returns:
        List[Tuple[str, str, str]]: (name, description, query) of every row with a query.

    Raises:
        ValueError: If no row contains a query.
    """
    rows = [
        row
        for row in csv.reader(io.StringIO(content), delimiter="\t")
        if any(cell.strip() for cell in row)
    ]
    header = [cell.strip().lower() for cell in rows[0]] if rows else []
    if any(column in header for column in MASSQL_TSV_COLUMNS):
        columns = [
            header.index(column) if column in header else position
            for position, column in enumerate(MASSQL_TSV_COLUMNS)
        ]
        rows = rows[1:]
    else:
        columns = list(range(len(MASSQL_TSV_COLUMNS)))
    name_index, description_index, query_index = columns

    entries = []
    for row in rows:
        cells = [cell.strip() for cell in row]
        query = cells[query_index] if query_index < len(cells) else ""
        if not query:
            continue
        name = cells[name_index] if name_index < len(cells) else ""
        description = cells[description_index] if description_index < len(cells) else ""
        entries.append((name or f"Query {len(entries) + 1}", description, query))
    if not entries:
        raise ValueError(
            "No MassQL queries found. Put the queries into the column 'massql' "
            "(or the third column)."
        )
    return entries


class MassQLQuery:
    """A parsed MassQL query that can be matched against spectra.

    Attributes:
        text (str): The original query text, including comments.
        root (Node): Boolean query tree.
    """

    def __init__(self, text: str):
        """Parse the query.

        Args:
            text (str): MassQL query text. Comments start with "#".

        Raises:
            MassQLError: If the query is invalid or uses unsupported features. The
                error position refers to the original text.
        """
        self.text = text
        cleaned, offsets = _remove_comments(text)
        try:
            self._parse(cleaned)
        except MassQLError as error:
            if error.position is not None:
                error.position = offsets[min(error.position, len(offsets) - 1)]
            raise

    def _parse(self, text: str):
        """Build the query tree from text without comments.

        Args:
            text (str): MassQL query text without comments.

        Raises:
            MassQLError: If the query is invalid or uses unsupported features.
        """
        self.root = _Parser(text).parse()
        conditions = self.root.conditions()
        self._x_conditions = [c for c in conditions if c.uses_x]
        self.uses_x = bool(self._x_conditions) or self._uses_x_elsewhere(self.root)
        self._required_x_conditions = [
            c for c in self.root.required_conditions() if c.uses_x
        ]
        if self.uses_x and not any(
            v.slope != 0 for c in self._x_conditions for v in c.values or []
        ):
            raise MassQLError("X must be used in a peak condition, e.g. MS2PROD=X", 0)
        if any(c.has_intensity_match for c in conditions):
            try:
                self.annotation_conditions()
            except MassQLError as error:
                raise MassQLError(
                    f"INTENSITYMATCH is only supported in seed queries "
                    f"(MS2PROD=X AND MS2PROD=X-c ...): {error}",
                    error.position,
                ) from error

    @staticmethod
    def _uses_x_elsewhere(node: Node) -> bool:
        """Return True if X appears in constraints or reference m/z values."""
        if isinstance(node, XConstraint):
            return True
        if isinstance(node, Condition):
            return node.ref_mz is not None and node.ref_mz.uses_x
        children = getattr(node, "children", None) or (
            [node.child] if isinstance(node, NotNode) else []
        )
        return any(MassQLQuery._uses_x_elsewhere(child) for child in children)

    def _x_candidates(self, data: SpectrumData, tol: Tolerance) -> np.ndarray:
        """Collect candidate values of X from the peaks of the spectrum."""
        if self._required_x_conditions:
            # Any solution must satisfy every required condition, so the smallest
            # candidate set of a single required condition is sufficient
            best = None
            for condition in self._required_x_conditions:
                candidates = condition.x_candidates(data, tol)
                if best is None or candidates.size < best.size:
                    best = candidates
                if best.size == 0:
                    break
            candidates = best
        else:
            parts = [c.x_candidates(data, tol) for c in self._x_conditions]
            candidates = np.concatenate(parts) if parts else np.empty(0)
        candidates = candidates[np.isfinite(candidates)]
        return np.unique(np.round(candidates, 6))

    def matches(self, spectrum: Any, default_tolerance: Tolerance) -> bool:
        """Check whether a spectrum satisfies the query.

        Args:
            spectrum (Spectrum): Spectrum with ``ions`` and ``metadata``.
            default_tolerance (Tolerance): Tolerance for conditions without a
                TOLERANCEMZ/TOLERANCEPPM qualifier.

        Returns:
            bool: True if the spectrum matches.
        """
        data = SpectrumData.from_spectrum(spectrum)
        if any(c.has_intensity_match for c in self.root.conditions()):
            return bool(
                find_seed_hits(
                    self.annotation_conditions(), spectrum, default_tolerance
                )
            )
        if not self.uses_x:
            return self.root.evaluate(data, None, default_tolerance)
        return any(
            self.root.evaluate(data, float(x), default_tolerance)
            for x in self._x_candidates(data, default_tolerance)
        )

    def simple_condition(self) -> Condition:
        """Return the single condition of a query that can be visualized in a spectrum.

        Returns:
            Condition: The MS2PROD, MS2NL or MS2DELTA condition of the query.

        Raises:
            MassQLError: If the query has logical operators, the variable X, value
                lists, ANY, an EXCLUDED qualifier or another type of condition.
        """
        root = self.root
        if not isinstance(root, Condition):
            raise MassQLError(
                "Only queries with a single condition or a seed query "
                "(MS2PROD=X AND MS2PROD=X-c ...) can be visualized",
                0,
            )
        if root.kind not in ANNOTATION_KINDS:
            raise MassQLError(
                "Only MS2PROD, MS2NL and MS2DELTA conditions can be visualized",
                root.start,
            )
        if root.values is None or len(root.values) != 1 or self.uses_x:
            raise MassQLError(
                "Only a single numeric value (no ANY, value list or X) "
                "can be visualized",
                root.start,
            )
        if root.excluded:
            raise MassQLError("Excluded conditions cannot be visualized", root.start)
        if root.has_intensity_match:
            raise MassQLError(
                "INTENSITYMATCH needs a seed query with a reference condition",
                root.start,
            )
        return root

    def annotation_conditions(self) -> List[Condition]:
        """Return the conditions of a query that can be visualized in a spectrum.

        Two forms are supported: a single MS2PROD, MS2NL or MS2DELTA condition, or a
        seed query, i.e. several MS2PROD conditions connected by AND that all
        have the form ``X`` or ``X+c`` / ``X-c`` (c is a number or formula(...)) and
        of which at least one is the seed ``X`` itself, e.g.
        ``MS2PROD=X AND MS2PROD=X-formula(H2O) AND MS2PROD=X-14.2343``.

        Returns:
            List[Condition]: One condition for single queries; for seed queries all
            conditions with the seed (first ``X``) at the first position.

        Raises:
            MassQLError: If the query cannot be visualized.
        """
        if not isinstance(self.root, AndNode):
            return [self.simple_condition()]

        conditions: List[Condition] = []
        pending: List[Node] = [self.root]
        while pending:
            node = pending.pop(0)
            if isinstance(node, AndNode):
                pending[0:0] = node.children
            elif isinstance(node, Condition):
                conditions.append(node)
            else:
                raise MassQLError(
                    "Only MS2PROD conditions of the form X, X+c or X-c connected "
                    "by AND can be visualized",
                    0,
                )

        for condition in conditions:
            if condition.kind != "MS2PROD":
                raise MassQLError(
                    "Only MS2PROD conditions can be combined with X", condition.start
                )
            if condition.values is None or len(condition.values) != 1:
                raise MassQLError(
                    "Only a single value (no ANY or value list) can be visualized",
                    condition.start,
                )
            if condition.excluded:
                raise MassQLError(
                    "Excluded conditions cannot be visualized", condition.start
                )
            value = condition.values[0]
            if not value.uses_x or abs(value.slope - 1.0) > 1e-9:
                raise MassQLError(
                    "Every condition must have the form X, X+c or X-c", condition.start
                )
            if condition.ref_mz is not None and condition.ref_mz.uses_x:
                raise MassQLError(
                    "X cannot be used in intensity qualifiers", condition.start
                )

        seeds = [c for c in conditions if abs(c.values[0].intercept) < 1e-9]
        if not seeds:
            raise MassQLError(
                "One condition must be the seed MS2PROD=X", conditions[0].start
            )
        seed = seeds[0]
        references = [c for c in conditions if c.intensity_match_reference]
        if any(c.intensity_match is not None for c in conditions) and (
            len(references) != 1
        ):
            raise MassQLError(
                "Exactly one condition must be marked INTENSITYMATCHREFERENCE",
                conditions[0].start,
            )
        return [seed] + [c for c in conditions if c is not seed]


@dataclass(frozen=True)
class SeedHit:
    """A seed fragment and the products connected to it by fixed differences.

    Attributes:
        seed_index (int): Row of the seed fragment in ``spectrum.ions``.
        product_indices (Tuple[int, ...]): Rows of the product fragments, one for
            every condition after the seed, in the order of the conditions.
    """

    seed_index: int
    product_indices: Tuple[int, ...]


def find_seed_hits(
    conditions: List[Condition], spectrum: Any, default_tolerance: Tolerance
) -> List[SeedHit]:
    """Find all seed fragments of a spectrum for which every product is present.

    Args:
        conditions (List[Condition]): Result of ``MassQLQuery.annotation_conditions``
            of a seed query; the first condition is the seed.
        spectrum (Spectrum): Spectrum with ``ions`` and ``metadata``.
        default_tolerance (Tolerance): Tolerance for conditions without a
            TOLERANCEMZ/TOLERANCEPPM qualifier.

    Returns:
        List[SeedHit]: The hits, at most ``MAX_ANNOTATION_HITS``. For each product
        the peak closest to the expected m/z is used.
    """
    ions = np.asarray(spectrum.ions, dtype=float)
    if ions.ndim != 2 or ions.shape[0] == 0 or ions.shape[1] < 2:
        return []

    order = np.argsort(ions[:, 0], kind="stable")
    data = SpectrumData(ions[order, 0], ions[order, 1], get_precursor_mz(spectrum))
    seed, products = conditions[0], conditions[1:]
    masks = [c.peak_mask(data, None, default_tolerance) for c in products]
    reference = next(
        (i for i, c in enumerate(conditions) if c.intensity_match_reference), None
    )
    hits: List[SeedHit] = []

    def candidates(index: int, seed_mz: float, exclude: Tuple[int, ...]) -> List[int]:
        """Sorted rows of the product ``index`` closest to its expected m/z first."""
        condition = products[index]
        target = condition.values[0](seed_mz)
        window = condition._tol(default_tolerance).window(target)
        rows = [
            row
            for row in range(
                *data.peaks_in_window(target, window).indices(len(masks[index]))
            )
            if masks[index][row] and row not in exclude
        ]
        return sorted(rows, key=lambda row: abs(data.mz[row] - target))

    for seed_row in np.flatnonzero(seed.peak_mask(data, None, default_tolerance)):
        seed_mz = float(data.mz[seed_row])
        # Peaks of the reference condition to try; the others are matched to it
        if reference in (None, 0):
            reference_rows = [int(seed_row)]
        else:
            reference_rows = candidates(reference - 1, seed_mz, (int(seed_row),))
        for reference_row in reference_rows:
            if reference not in (None, 0) and not seed.matches_intensity(
                float(data.intensity[seed_row]), float(data.intensity[reference_row])
            ):
                continue
            found = _match_products(
                products,
                reference,
                reference_row,
                data.intensity,
                lambda i, exclude: candidates(i, seed_mz, exclude),
                int(seed_row),
            )
            if found is not None:
                hits.append(
                    SeedHit(int(order[seed_row]), tuple(int(order[r]) for r in found))
                )
                break
        if len(hits) >= MAX_ANNOTATION_HITS:
            break
    return hits


def _match_products(
    products: List[Condition],
    reference: Optional[int],
    reference_row: int,
    intensity: np.ndarray,
    candidates: Callable[[int, Tuple[int, ...]], List[int]],
    seed_row: int,
) -> Optional[List[int]]:
    """Pick the peak of every product, honoring the intensity relation to the reference.

    Args:
        products (List[Condition]): Product conditions (without the seed).
        reference (Optional[int]): Index of the reference condition in the full list
            of conditions (0 is the seed), or None if there is no reference.
        reference_row (int): Row of the reference peak; the seed row if it is the
            reference.
        intensity (np.ndarray): Intensities of the sorted peaks.
        candidates (Callable): Returns the rows of a product ordered by closeness to
            its expected m/z, excluding the given rows.
        seed_row (int): Row of the seed peak.

    Returns:
        Optional[List[int]]: One row per product, or None if a product is missing.
    """
    found = []
    for index, condition in enumerate(products):
        if reference is not None and index == reference - 1:
            found.append(reference_row)
            continue
        rows = candidates(index, (seed_row, reference_row))
        if reference is not None:
            ref_intensity = float(intensity[reference_row])
            rows = [
                row
                for row in rows
                if condition.matches_intensity(float(intensity[row]), ref_intensity)
            ]
        if not rows:
            return None
        found.append(rows[0])
    return found


@dataclass(frozen=True)
class AnnotationHit:
    """Peaks of a spectrum that fulfill a simple MassQL condition.

    Attributes:
        kind (str): ``"MS2PROD"``, ``"MS2NL"`` or ``"MS2DELTA"``.
        peak_indices (Tuple[int, ...]): Row indices into ``spectrum.ions``: the matched
            fragment (MS2PROD, MS2NL) or the lighter and the heavier fragment (MS2DELTA).
        precursor_mz (Optional[float]): Precursor m/z, from which an MS2NL was lost.
    """

    kind: str
    peak_indices: Tuple[int, ...]
    precursor_mz: Optional[float] = None


def find_annotation_hits(
    condition: Condition, spectrum: Any, default_tolerance: Tolerance
) -> List[AnnotationHit]:
    """Find the peaks of a spectrum that fulfill a simple condition.

    Args:
        condition (Condition): Condition returned by ``MassQLQuery.simple_condition``.
        spectrum (Spectrum): Spectrum with ``ions`` and ``metadata``.
        default_tolerance (Tolerance): Tolerance for conditions without a
            TOLERANCEMZ/TOLERANCEPPM qualifier.

    Returns:
        List[AnnotationHit]: The hits, at most ``MAX_ANNOTATION_HITS``. Empty if the
        spectrum has no peaks or (MS2NL) no known precursor m/z.
    """
    ions = np.asarray(spectrum.ions, dtype=float)
    if ions.ndim != 2 or ions.shape[0] == 0 or ions.shape[1] < 2:
        return []

    order = np.argsort(ions[:, 0], kind="stable")
    data = SpectrumData(ions[order, 0], ions[order, 1], get_precursor_mz(spectrum))
    tolerance = condition._tol(default_tolerance)
    mask = condition.peak_mask(data, None, default_tolerance)
    value = condition.values[0](None)
    hits: List[AnnotationHit] = []

    if condition.kind == "MS2DELTA":
        candidates = np.flatnonzero(mask)
        targets = data.mz[candidates] + abs(value)
        windows = tolerance.window(targets)
        lows = np.searchsorted(data.mz, targets - windows, side="left")
        highs = np.searchsorted(data.mz, targets + windows, side="right")
        for index, low, high in zip(candidates, lows, highs):
            for other in range(low, high):
                if other != index and mask[other]:
                    pair = (int(order[index]), int(order[other]))
                    hits.append(AnnotationHit("MS2DELTA", pair))
            if len(hits) >= MAX_ANNOTATION_HITS:
                break
        return hits[:MAX_ANNOTATION_HITS]

    precursor = None
    target = value
    if condition.kind == "MS2NL":
        if data.precursor_mz is None:
            return []
        precursor = data.precursor_mz
        target = precursor - value
    window = data.peaks_in_window(target, tolerance.window(target))
    for index in range(window.start, window.stop):
        if mask[index]:
            hits.append(AnnotationHit(condition.kind, (int(order[index]),), precursor))
    return hits[:MAX_ANNOTATION_HITS]


# ------------------------------------------------------------------ highlighting

_HIGHLIGHT_PATTERN = re.compile(
    r"(?P<comment>#[^\n]*)"
    r"|(?P<number>(?<![A-Za-z0-9_])(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
    r"|(?P<word>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<bracket>[()])"
    r"|(?P<operator>[=:+\-*/,])"
)


def highlight_spans(text: str) -> List[Tuple[str, int, int]]:
    """Classify parts of a query for syntax highlighting.

    Never raises; unknown words are reported as ``"unknown"``.

    Args:
        text (str): Query text.

    Returns:
        List[Tuple[str, int, int]]: (category, start, end) tuples. Categories are
        keyword, datatype, condition, qualifier, function, variable, number,
        comment, bracket, operator and unknown.
    """
    spans = []
    previous_word = ""
    for match in _HIGHLIGHT_PATTERN.finditer(text):
        category = match.lastgroup
        if category == "word":
            word = match.group().upper()
            if word in KEYWORDS:
                category = "keyword"
            elif word in DATA_TYPES:
                category = "datatype"
            elif word in ("X", "Y"):
                category = "variable"
            elif word in CONDITIONS or word in UNSUPPORTED_CONDITIONS:
                category = "condition"
            elif word in QUALIFIERS or word in UNSUPPORTED_QUALIFIERS:
                category = "qualifier"
            elif word in FUNCTIONS:
                category = "function"
            elif word in ("ANY", "MIN", "MAX"):
                category = "qualifier"
            elif previous_word == "(":
                # argument of formula(...) or aminoaciddelta(...)
                category = "number"
            else:
                category = "unknown"
        spans.append((category, match.start(), match.end()))
        previous_word = match.group() if category == "bracket" else ""
    return spans
