"""Visualization of simple MassQL queries (annotations) in spectrum plots."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from .massql import (
    AnnotationHit,
    Condition,
    MassQLError,
    MassQLQuery,
    Tolerance,
    find_annotation_hits,
)

LABEL_ALPHA = 0.45
LABEL_FONT_SIZE = 8
LABEL_LINE_POINTS = 10  # Vertical distance between stacked labels
DASH_LENGTH = 2.0  # Length of one dash of a multi-annotation fragment (line widths)
MAX_DESCRIPTIONS_PER_PEAK = 6


@dataclass(frozen=True)
class CompiledAnnotation:
    """A named, colored and parsed MassQL annotation.

    Attributes:
        name (str): Label shown in the plot.
        color (str): Color as ``#rrggbb``.
        condition (Condition): The single condition of the query.
    """

    name: str
    color: str
    condition: Condition


@dataclass(frozen=True)
class AnnotationArrow:
    """A neutral loss arrow of an MS2NL or MS2DELTA hit.

    Attributes:
        annotation (CompiledAnnotation): The annotation the arrow belongs to.
        start_x (float): m/z where the loss starts (precursor or heavier fragment).
        end_x (float): m/z where the loss ends (the product fragment).
        height (float): Plotted height at which the arrow is drawn.
        peaks (Tuple[int, ...]): Rows of ``spectrum.ions`` taking part in the loss.
    """

    annotation: CompiledAnnotation
    start_x: float
    end_x: float
    height: float
    peaks: Tuple[int, ...]


@dataclass
class AnnotationResult:
    """What the annotations mean for the peaks of one spectrum.

    Attributes:
        descriptions (Dict[int, List[str]]): Roles of each peak (row of ``ions``).
        arrows (List[AnnotationArrow]): All neutral loss arrows of the spectrum.
        peak_artists (Dict[int, List[Any]]): Colored stick artists drawn per peak.
    """

    descriptions: Dict[int, List[str]] = field(default_factory=dict)
    arrows: List[AnnotationArrow] = field(default_factory=list)
    peak_artists: Dict[int, List[Any]] = field(default_factory=dict)


def parse_annotation_query(text: str) -> Condition:
    """Parse a query and check that it can be visualized.

    Args:
        text (str): MassQL query text.

    Returns:
        Condition: The single MS2PROD, MS2NL or MS2DELTA condition.

    Raises:
        MassQLError: If the query is invalid or cannot be visualized.
    """
    return MassQLQuery(text).simple_condition()


def compile_annotations(
    raw_annotations: Iterable[Dict[str, Any]],
) -> List[CompiledAnnotation]:
    """Parse the enabled annotations; invalid or unsupported queries are skipped.

    Args:
        raw_annotations (Iterable[Dict[str, Any]]): Entries with the keys name, query,
            color and enabled, as stored in the configuration.

    Returns:
        List[CompiledAnnotation]: The usable annotations in their original order.
    """
    compiled = []
    for entry in raw_annotations or []:
        if not entry.get("enabled", True):
            continue
        try:
            condition = parse_annotation_query(str(entry.get("query", "")))
        except MassQLError:
            continue
        name = str(entry.get("name", "")).strip() or "MassQL"
        compiled.append(
            CompiledAnnotation(name, str(entry.get("color", "#e6194b")), condition)
        )
    return compiled


def tolerance_from_config(raw_tolerance: Optional[Dict[str, Any]]) -> Tolerance:
    """Build the default annotation tolerance from the configuration.

    Args:
        raw_tolerance (Optional[Dict[str, Any] | Tolerance]): Dictionary with value
            and unit, or an existing tolerance.

    Returns:
        Tolerance: The tolerance, or 0.01 Da if the configuration is invalid.
    """
    try:
        if isinstance(raw_tolerance, Tolerance):
            return raw_tolerance
        raw = raw_tolerance or {}
        return Tolerance(float(raw.get("value", 0.01)), str(raw.get("unit", "Da")))
    except (TypeError, ValueError):
        return Tolerance(0.01, "Da")


def annotation_for_fragment(
    annotations: List[CompiledAnnotation], mz: float, tolerance: Tolerance
) -> Optional[CompiledAnnotation]:
    """Return the first MS2PROD annotation whose m/z matches a fragment m/z.

    Args:
        annotations (List[CompiledAnnotation]): Annotations in priority order.
        mz (float): Fragment m/z.
        tolerance (Tolerance): Tolerance for annotations without their own.

    Returns:
        Optional[CompiledAnnotation]: The matching annotation, or None.
    """
    for annotation in annotations:
        condition = annotation.condition
        if condition.kind != "MS2PROD":
            continue
        target = condition.values[0](None)
        applied = condition.tolerance or tolerance
        if abs(mz - target) <= applied.window(target):
            return annotation
    return None


def draw_annotations(
    ax: Any,
    spectrum: Any,
    plotted_intensities: np.ndarray,
    annotations: List[CompiledAnnotation],
    tolerance: Tolerance,
    color_fragments: bool = True,
    show_arrows: bool = False,
) -> AnnotationResult:
    """Draw MassQL annotations into the stick plot of one spectrum.

    Matching peaks are redrawn in the annotation color. A peak matching several
    annotations is drawn dashed, one dash per annotation in alternating colors.
    Neutral losses and fragment differences can get an arrow, and the annotation
    names are shown as faint labels next to the peak or arrow.

    Args:
        ax (matplotlib.axes.Axes): Axes with the stick plot; limits must be set.
        spectrum (Spectrum): Spectrum with ``ions`` and ``metadata``.
        plotted_intensities (np.ndarray): Plotted heights of the peaks (``ions`` order).
        annotations (List[CompiledAnnotation]): Annotations in priority order.
        tolerance (Tolerance): Tolerance for annotations without their own.
        color_fragments (bool): Redraw matching fragments in the annotation color and
            label them (neutral loss and difference hits are labeled at the fragment
            if no arrows are drawn).
        show_arrows (bool): Draw arrows for MS2NL and MS2DELTA hits, labeled at the arrow.

    Returns:
        AnnotationResult: Descriptions of the roles of each peak (row of
        ``spectrum.ions``) and all neutral loss arrows, independent of the drawing
        options.
    """
    result = AnnotationResult()
    descriptions = result.descriptions
    if not annotations or spectrum.ions.size == 0:
        return result

    mz = np.asarray(spectrum.ions[:, 0], dtype=float)
    heights = np.asarray(plotted_intensities, dtype=float)
    label_slots: Dict[Tuple[float, float], int] = {}
    matches: Dict[int, List[CompiledAnnotation]] = {}
    all_hits = []

    for annotation in annotations:
        hits = find_annotation_hits(annotation.condition, spectrum, tolerance)
        all_hits.append((annotation, hits))
        _describe_hits(annotation, hits, mz, tolerance, descriptions)
        for index in sorted({i for hit in hits for i in hit.peak_indices}):
            matches.setdefault(index, []).append(annotation)
        result.arrows.extend(_collect_arrows(annotation, hits, mz, heights, tolerance))

    if color_fragments:
        for index, matched in matches.items():
            result.peak_artists[index] = _draw_peak(
                ax, mz[index], heights[index], [a.color for a in matched]
            )

    for annotation, hits in all_hits:
        if not color_fragments:
            break
        for hit in hits:
            if hit.kind == "MS2PROD":
                index = hit.peak_indices[0]
                _draw_label(ax, annotation, mz[index], heights[index], label_slots)
            elif hit.kind == "MS2NL" and not show_arrows:
                index = hit.peak_indices[0]
                _draw_label(ax, annotation, mz[index], heights[index], label_slots)

    if show_arrows:
        draw_arrows(ax, result.arrows, label_slots)
    return result


def draw_arrows(
    ax: Any,
    arrows: List[AnnotationArrow],
    label_slots: Optional[Dict[Tuple[float, float], int]] = None,
) -> List[Any]:
    """Draw neutral loss arrows with their annotation names.

    Args:
        ax (matplotlib.axes.Axes): Axes with the stick plot.
        arrows (List[AnnotationArrow]): Arrows to draw.
        label_slots (Optional[Dict[Tuple[float, float], int]]): Label stacking state
            shared with other labels of the same axes.

    Returns:
        List[Any]: The created artists, so they can be removed again.
    """
    slots = {} if label_slots is None else label_slots
    artists = []
    for arrow in arrows:
        artists.append(
            _draw_arrow(
                ax, arrow.annotation.color, arrow.start_x, arrow.end_x, arrow.height
            )
        )
        artists.append(
            _draw_label(
                ax,
                arrow.annotation,
                (arrow.start_x + arrow.end_x) / 2,
                arrow.height,
                slots,
            )
        )
    return artists


def _precursor_peak(
    condition: Condition,
    hits: List[AnnotationHit],
    mz: np.ndarray,
    tolerance: Tolerance,
) -> Optional[int]:
    """Return the peak at the precursor m/z of an MS2NL query's hits, if present."""
    if not hits or condition.kind != "MS2NL":
        return None
    precursor = hits[0].precursor_mz
    nearest = int(np.argmin(np.abs(mz - precursor)))
    window = (condition.tolerance or tolerance).window(precursor)
    return nearest if abs(mz[nearest] - precursor) <= window else None


def _collect_arrows(
    annotation: CompiledAnnotation,
    hits: List[AnnotationHit],
    mz: np.ndarray,
    heights: np.ndarray,
    tolerance: Tolerance,
) -> List[AnnotationArrow]:
    """Build the arrows of the MS2NL and MS2DELTA hits of one annotation."""
    precursor_peak = _precursor_peak(annotation.condition, hits, mz, tolerance)
    arrows = []
    for hit in hits:
        if hit.kind == "MS2NL":
            index = hit.peak_indices[0]
            peaks = (index,) if precursor_peak is None else (index, precursor_peak)
            arrows.append(
                AnnotationArrow(
                    annotation,
                    hit.precursor_mz,
                    float(mz[index]),
                    heights[index],
                    peaks,
                )
            )
        elif hit.kind == "MS2DELTA":
            light, heavy = sorted(hit.peak_indices, key=lambda i: mz[i])
            arrows.append(
                AnnotationArrow(
                    annotation,
                    float(mz[heavy]),
                    float(mz[light]),
                    min(heights[light], heights[heavy]),
                    (light, heavy),
                )
            )
    return arrows


def _draw_peak(ax: Any, x: float, height: float, colors: List[str]) -> List[Any]:
    """Draw one stick in a single color, or dashed with one dash per color."""
    count = len(colors)
    if count == 1:
        return [ax.vlines(x, 0, height, colors=colors[0], linewidth=2.5, zorder=3)]
    # Dash lengths are in multiples of the line width; shifting the pattern by
    # (count - i) dashes puts the dash of color i at position i of the cycle
    return [
        ax.vlines(
            x,
            0,
            height,
            colors=color,
            linewidth=2.5,
            linestyle=(
                (count - i) * DASH_LENGTH % (count * DASH_LENGTH),
                (DASH_LENGTH, (count - 1) * DASH_LENGTH),
            ),
            zorder=3,
        )
        for i, color in enumerate(colors)
    ]


def _describe_hits(
    annotation: CompiledAnnotation,
    hits: List[AnnotationHit],
    mz: np.ndarray,
    tolerance: Tolerance,
    descriptions: Dict[int, List[str]],
) -> None:
    """Add a sentence per peak role of the hits of one annotation to descriptions."""
    condition = annotation.condition
    value = condition.values[0](None)
    name = annotation.name

    def add(index: int, text: str) -> None:
        lines = descriptions.setdefault(index, [])
        if len(lines) < MAX_DESCRIPTIONS_PER_PEAK and text not in lines:
            lines.append(text)

    precursor_peak = _precursor_peak(condition, hits, mz, tolerance)
    if precursor_peak is not None:
        add(precursor_peak, f"{name}: precursor, start of neutral loss {value:.4f}")

    for hit in hits:
        if hit.kind == "MS2PROD":
            add(hit.peak_indices[0], f"{name}: fragment m/z {value:.4f}")
        elif hit.kind == "MS2NL":
            index = hit.peak_indices[0]
            if index != precursor_peak:
                add(
                    index,
                    f"{name}: product of neutral loss {value:.4f} "
                    f"from precursor {hit.precursor_mz:.4f}",
                )
        else:
            light, heavy = sorted(hit.peak_indices, key=lambda i: mz[i])
            add(
                heavy,
                f"{name}: start of neutral loss {abs(value):.4f} "
                f"(to m/z {mz[light]:.4f})",
            )
            add(
                light,
                f"{name}: product of neutral loss {abs(value):.4f} "
                f"(from m/z {mz[heavy]:.4f})",
            )


def _draw_arrow(ax: Any, color: str, start_x: float, end_x: float, height: float):
    """Draw a horizontal arrow from start_x to end_x, clipped to the axes."""
    arrow = ax.annotate(
        "",
        xy=(end_x, height),
        xytext=(start_x, height),
        xycoords="data",
        textcoords="data",
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            linewidth=1.3,
            shrinkA=0,
            shrinkB=0,
            mutation_scale=10,
        ),
        zorder=4,
    )
    if arrow.arrow_patch is not None:
        arrow.arrow_patch.set_clip_path(ax.patch)
    return arrow


def _draw_label(
    ax: Any,
    annotation: CompiledAnnotation,
    x: float,
    y: float,
    label_slots: Dict[Tuple[float, float], int],
) -> Any:
    """Draw the faint annotation name above a peak or arrow; labels at one spot stack."""
    key = (round(float(x), 4), round(float(y), 6))
    slot = label_slots.get(key, 0)
    label_slots[key] = slot + 1
    return ax.annotate(
        annotation.name,
        xy=(x, y),
        xytext=(0, 3 + slot * LABEL_LINE_POINTS),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=LABEL_FONT_SIZE,
        color=annotation.color,
        alpha=LABEL_ALPHA,
        zorder=1,
        clip_on=True,
    )
