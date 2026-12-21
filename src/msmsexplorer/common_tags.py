"""Common metadata tags (precursor m/z, formula, ...) and the keys that hold them.

Metadata keys differ between file formats and sources. The user defines, per common
tag, an ordered list of metadata keys; the first key found in a spectrum is used.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional, Sequence

TAG_PRECURSOR_MZ = "precursor_mz"
TAG_FORMULA = "formula"
TAG_ION_MODE = "ion_mode"
TAG_ADDUCT = "adduct"
TAG_NAME = "name"
TAG_SMILES = "smiles"

# Tags in display order with their labels
COMMON_TAG_LABELS: Dict[str, str] = {
    TAG_PRECURSOR_MZ: "Precursor m/z",
    TAG_FORMULA: "Chemical formula",
    TAG_ION_MODE: "Ionization mode",
    TAG_ADDUCT: "Adduct",
    TAG_NAME: "Name",
    TAG_SMILES: "SMILES",
}

DEFAULT_COMMON_TAGS: Dict[str, List[str]] = {
    TAG_PRECURSOR_MZ: [
        "PEPMASS",
        "PRECURSOR_MZ",
        "PRECURSORMZ",
        "PRECURSOR_M/Z",
        "PRECURSOR MZ",
        "PRECURSOR_MASS",
        "PRECURSORMASS",
    ],
    TAG_FORMULA: [
        "FORMULA",
        "MOLECULAR_FORMULA",
        "MOLECULARFORMULA",
        "CH$FORMULA",
        "COMPOUND_FORMULA",
        "SUMFORMULA",
        "SUM_FORMULA",
    ],
    TAG_ION_MODE: ["IONMODE", "ION_MODE", "ION MODE", "POLARITY"],
    TAG_ADDUCT: [
        "ADDUCT",
        "PRECURSOR_TYPE",
        "PRECURSORTYPE",
        "PRECURSOR_ADDUCT",
        "ION_TYPE",
        "IONTYPE",
    ],
    TAG_NAME: ["NAME", "TITLE", "COMPOUND_NAME"],
    TAG_SMILES: [
        "SMILES",
        "CH$SMILES",
        "CANONICAL_SMILES",
        "ISOMERIC_SMILES",
        "SMILES_CODE",
        "COMPOUND_SMILES",
    ],
}

NAMING_SCHEME_COMMON_NAME = "Name (common tag)"


class CommonTags:
    """Ordered metadata keys per common tag.

    Attributes:
        keys (Dict[str, List[str]]): Metadata keys per tag, highest priority first.
    """

    def __init__(self, keys: Optional[Mapping[str, Sequence[str]]] = None):
        """Create the mapping.

        Args:
            keys (Optional[Mapping[str, Sequence[str]]]): Keys per tag. Tags that are
                missing use the defaults; a tag with an empty list has no keys.
        """
        self.keys: Dict[str, List[str]] = {}
        for tag, default in DEFAULT_COMMON_TAGS.items():
            configured = (keys or {}).get(tag)
            source = default if configured is None else configured
            self.keys[tag] = [str(key).strip() for key in source if str(key).strip()]

    def find_value(self, metadata: Mapping[str, Any], tag: str) -> Optional[str]:
        """Return the value of the first configured key that is present and not empty.

        Keys are matched case-insensitively; nested (flattened JSON) keys also match
        on their last path segment.

        Args:
            metadata (Mapping[str, Any]): Metadata of a spectrum.
            tag (str): One of the ``TAG_*`` constants.

        Returns:
            Optional[str]: The stripped value, or None if no configured key is found.
        """
        normalised: Dict[str, str] = {}
        for key, value in metadata.items():
            text = str(value).strip()
            if not text:
                continue
            upper = str(key).strip().upper()
            normalised.setdefault(upper, text)
            normalised.setdefault(upper.split("///")[-1], text)
        for key in self.keys.get(tag, []):
            text = normalised.get(key.upper())
            if text is not None:
                return text
        return None

    def find_key(self, available_keys: Sequence[str], tag: str) -> str:
        """Return the first configured key that exists in the available keys.

        Args:
            available_keys (Sequence[str]): Metadata keys that are present.
            tag (str): One of the ``TAG_*`` constants.

        Returns:
            str: The key as it appears in ``available_keys``, or an empty string.
        """
        lookup: Dict[str, str] = {}
        for key in available_keys:
            upper = key.strip().upper()
            lookup.setdefault(upper, key)
            lookup.setdefault(upper.split("///")[-1], key)
        return next(
            (
                lookup[key.upper()]
                for key in self.keys.get(tag, [])
                if key.upper() in lookup
            ),
            "",
        )


# The configuration is application wide: the plots, the MassQL matching and the
# SIRIUS export must all agree on the keys, so it is set once from the preferences.
_active = CommonTags()


def set_common_tags(keys: Optional[Mapping[str, Sequence[str]]]) -> None:
    """Make the given keys the application's common tag configuration.

    Args:
        keys (Optional[Mapping[str, Sequence[str]]]): Keys per tag, as stored in the
            configuration; None restores the defaults.
    """
    global _active
    _active = CommonTags(keys)


def get_common_tags() -> CommonTags:
    """Return the active common tag configuration."""
    return _active


def find_common_value(spectrum: Any, tag: str) -> Optional[str]:
    """Return the value of a common tag of a spectrum using the active configuration.

    Args:
        spectrum (Spectrum): Spectrum with a ``metadata`` dictionary.
        tag (str): One of the ``TAG_*`` constants.

    Returns:
        Optional[str]: The value of the first configured key that is found.
    """
    return _active.find_value(spectrum.metadata, tag)


def find_common_float(spectrum: Any, tag: str) -> Optional[float]:
    """Return the first number of a common tag value, e.g. ``"123.4 2+"`` gives 123.4.

    Args:
        spectrum (Spectrum): Spectrum with a ``metadata`` dictionary.
        tag (str): One of the ``TAG_*`` constants.

    Returns:
        Optional[float]: The number, or None if the tag is missing or not numeric.
    """
    text = find_common_value(spectrum, tag)
    if text is None:
        return None
    try:
        return float(re.split(r"[\s,;]+", text)[0])
    except ValueError:
        return None
