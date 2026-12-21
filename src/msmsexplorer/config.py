"""User configuration management for MGF Explorer."""

from __future__ import annotations

import copy
import json
import math
import os
import re
from typing import Any, Dict, List

from .common_tags import DEFAULT_COMMON_TAGS

CONFIG_DIR_NAME = ".msmsexplorer"
CONFIG_FILE_NAME = "config.json"

DEFAULT_MASSQL_TOLERANCE: Dict[str, Any] = {"value": 0.01, "unit": "Da"}

# Colors proposed for new MassQL annotations (cycled by list position)
MASSQL_ANNOTATION_COLORS: List[str] = [
    "#e6194b",
    "#3cb44b",
    "#f58231",
    "#911eb4",
    "#008080",
    "#9a6324",
    "#f032e6",
    "#808000",
]

DEFAULT_CONFIG: Dict[str, Any] = {
    "default_grouping_tags": [],
    "metadata_groups": [],
    "massql_annotations": [],
    "common_tags": copy.deepcopy(DEFAULT_COMMON_TAGS),
    "massql_annotation_tolerance": copy.deepcopy(DEFAULT_MASSQL_TOLERANCE),
    "show_massql_annotations": True,
    "show_precursor_mz": True,
    "massql_color_fragments": True,
    "massql_show_arrows": False,
}


def _get_config_dir() -> str:
    """Return the directory used to store the user configuration."""
    home_dir = os.path.expanduser("~")
    if not home_dir:
        home_dir = os.getcwd()
    return os.path.join(home_dir, CONFIG_DIR_NAME)


def get_config_path() -> str:
    """Return the full path to the configuration file."""
    return os.path.join(_get_config_dir(), CONFIG_FILE_NAME)


def _normalise_grouping_tags(raw_tags: Any) -> List[str]:
    """Normalise the grouping tags value into a cleaned list of strings."""
    if raw_tags is None:
        return []

    if isinstance(raw_tags, str):
        candidate = [part.strip() for part in raw_tags.split(",")]
    elif isinstance(raw_tags, list):
        candidate = [str(part).strip() for part in raw_tags]
    else:
        candidate = []

    return [tag for tag in candidate if tag]


def _normalise_metadata_groups(raw_groups: Any) -> List[Dict[str, Any]]:
    """Normalise the metadata groups structure into a predictable shape."""
    if not isinstance(raw_groups, list):
        return []

    normalised: List[Dict[str, Any]] = []
    for group in raw_groups:
        if not isinstance(group, dict):
            continue

        name = str(group.get("name", "")).strip()
        keys_raw = group.get("keys", [])

        if isinstance(keys_raw, str):
            keys = [part.strip() for part in keys_raw.split(",") if part.strip()]
        elif isinstance(keys_raw, list):
            keys = [str(part).strip() for part in keys_raw if str(part).strip()]
        else:
            keys = []

        normalised.append({"name": name or "", "keys": keys})

    return normalised


def _normalise_massql_annotations(raw_annotations: Any) -> List[Dict[str, Any]]:
    """Normalise the MassQL annotations into name, query, color and enabled entries."""
    if not isinstance(raw_annotations, list):
        return []

    normalised: List[Dict[str, Any]] = []
    for index, annotation in enumerate(raw_annotations):
        if not isinstance(annotation, dict):
            continue

        color = str(annotation.get("color", "")).strip()
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            color = MASSQL_ANNOTATION_COLORS[index % len(MASSQL_ANNOTATION_COLORS)]

        normalised.append(
            {
                "name": str(annotation.get("name", "")).strip(),
                "query": str(annotation.get("query", "")),
                "color": color.lower(),
                "enabled": bool(annotation.get("enabled", True)),
                "show_in_tree": bool(annotation.get("show_in_tree", False)),
            }
        )

    return normalised


def _normalise_massql_tolerance(raw_tolerance: Any) -> Dict[str, Any]:
    """Normalise the default MassQL annotation tolerance (value and Da/ppm unit)."""
    tolerance = copy.deepcopy(DEFAULT_MASSQL_TOLERANCE)
    if not isinstance(raw_tolerance, dict):
        return tolerance

    try:
        value = float(raw_tolerance.get("value", tolerance["value"]))
    except (TypeError, ValueError):
        value = tolerance["value"]
    if math.isfinite(value) and value >= 0:
        tolerance["value"] = value

    unit = raw_tolerance.get("unit")
    if unit in ("Da", "ppm"):
        tolerance["unit"] = unit
    return tolerance


def _normalise_common_tags(raw_tags: Any) -> Dict[str, List[str]]:
    """Normalise the common tag keys; missing tags use their default keys."""
    raw = raw_tags if isinstance(raw_tags, dict) else {}
    normalised: Dict[str, List[str]] = {}
    for tag, default in DEFAULT_COMMON_TAGS.items():
        keys = raw.get(tag)
        if not isinstance(keys, list):
            normalised[tag] = list(default)
            continue
        cleaned: List[str] = []
        for key in keys:
            text = str(key).strip()
            if text and text not in cleaned:
                cleaned.append(text)
        normalised[tag] = cleaned
    return normalised


def _normalise_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure required structure and value types for the configuration."""
    normalised = copy.deepcopy(DEFAULT_CONFIG)
    normalised.update({k: v for k, v in config.items() if k in DEFAULT_CONFIG})

    normalised["default_grouping_tags"] = _normalise_grouping_tags(
        normalised.get("default_grouping_tags")
    )
    normalised["metadata_groups"] = _normalise_metadata_groups(
        normalised.get("metadata_groups")
    )
    normalised["common_tags"] = _normalise_common_tags(normalised.get("common_tags"))
    normalised["massql_annotations"] = _normalise_massql_annotations(
        normalised.get("massql_annotations")
    )
    normalised["massql_annotation_tolerance"] = _normalise_massql_tolerance(
        normalised.get("massql_annotation_tolerance")
    )
    normalised["show_precursor_mz"] = bool(normalised.get("show_precursor_mz", True))
    normalised["massql_color_fragments"] = bool(
        normalised.get("massql_color_fragments", True)
    )
    normalised["massql_show_arrows"] = bool(normalised.get("massql_show_arrows", False))
    normalised["show_massql_annotations"] = bool(
        normalised.get("show_massql_annotations", True)
    )

    return normalised


def load_config() -> Dict[str, Any]:
    """Load the user configuration from disk, falling back to defaults."""
    config_path = get_config_path()
    try:
        with open(config_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
            if isinstance(data, dict):
                return _normalise_config(data)
    except FileNotFoundError:
        pass
    except Exception as exc:
        print(f"Warning: Failed to load config file {config_path}: {exc}")

    return copy.deepcopy(DEFAULT_CONFIG)


def save_config(config: Dict[str, Any]) -> None:
    """Persist the configuration to disk."""
    config_dir = _get_config_dir()
    os.makedirs(config_dir, exist_ok=True)

    config_path = get_config_path()
    normalised = _normalise_config(config)

    with open(config_path, "w", encoding="utf-8") as fh:
        json.dump(normalised, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
