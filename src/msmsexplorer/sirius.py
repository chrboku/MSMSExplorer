"""SIRIUS integration: formula, fragment, CANOPUS and CSI:FingerID annotation of spectra.

SIRIUS is downloaded into the user configuration folder, started as a local REST
service (Nightsky API) and driven through HTTP. The MS/MS spectra are exported to a
temporary MGF file, imported into a temporary SIRIUS project, computed and the results
are fetched again and converted into spectrum metadata and fragment annotations.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .config import CONFIG_DIR_NAME
from .mgf_parser import Spectrum

SIRIUS_VERSION = "6.5.4"
SIRIUS_URL_TEMPLATE = (
    "https://github.com/sirius-ms/sirius/releases/download/"
    "v{version}/sirius-{version}-{platform}.zip"
)
TOP_K = 15
PROJECT_ID = "msmsexplorer"

# Metadata fields written by the SIRIUS annotation
FIELD_FORMULA = "SIRIUS_FORMULA"
FIELD_ADDUCT = "SIRIUS_ADDUCT"
FIELD_FORMULA_TOP1 = "SIRIUS_FORMULA_TOP1"
FIELD_FORMULA_TOP15 = "SIRIUS_FORMULA_TOP15"
FIELD_STRUCTURE_TOP1 = "SIRIUS_STRUCTURE_TOP1"
FIELD_STRUCTURE_TOP15 = "SIRIUS_STRUCTURE_TOP15"
FIELD_CANOPUS_TOP1 = "SIRIUS_CANOPUS_TOP1"
FIELD_CANOPUS_TOP15 = "SIRIUS_CANOPUS_TOP15"
SIRIUS_FIELDS = (
    FIELD_FORMULA,
    FIELD_ADDUCT,
    FIELD_FORMULA_TOP1,
    FIELD_FORMULA_TOP15,
    FIELD_STRUCTURE_TOP1,
    FIELD_STRUCTURE_TOP15,
    FIELD_CANOPUS_TOP1,
    FIELD_CANOPUS_TOP15,
)

ProgressCallback = Callable[[float, str], None]

_PRECURSOR_MZ_KEYS = (
    "PEPMASS",
    "PRECURSOR_MZ",
    "PRECURSORMZ",
    "PRECURSOR_M/Z",
    "PRECURSOR MZ",
)
_CHARGE_KEYS = ("CHARGE",)
_ION_MODE_KEYS = ("IONMODE", "ION_MODE", "ION MODE", "POLARITY")
_ADDUCT_KEYS = (
    "ADDUCT",
    "PRECURSOR_TYPE",
    "PRECURSORTYPE",
    "PRECURSOR_ADDUCT",
    "ION_TYPE",
    "IONTYPE",
)
_ADDUCT_PATTERN = re.compile(r"^\[\d*M(?:[+-]\d*[A-Za-z][A-Za-z0-9]*)*\]\d*[+-]$")


class SiriusError(RuntimeError):
    """Raised when SIRIUS cannot be set up, started or queried."""


class SiriusCancelled(Exception):
    """Raised when the user cancels a running SIRIUS operation."""


@dataclass
class SiriusSettings:
    """Settings of a SIRIUS annotation run (defaults follow MetExtract).

    Attributes:
        profile: Instrument profile, ``ORBITRAP`` or ``QTOF``.
        ms2_ppm: Allowed MS/MS mass deviation in ppm.
        enforced_elements: Elements that are always considered for formulas.
        detectable_elements: Elements that are only considered if indicated by the isotope pattern.
        fallback_adducts: Adducts considered if the ion mode cannot be derived from the spectrum.
        default_polarity: Ion mode (``+`` or ``-``) for spectra without ion mode metadata.
        structure_dbs: Structure databases searched by CSI:FingerID.
        num_candidates: Number of formula candidates computed per spectrum.
        annotate_fragments: Annotate fragments with the sum formulas of the top-ranked formula.
        run_canopus: Predict compound classes with CANOPUS.
        run_structures: Search structure databases with CSI:FingerID.
    """

    profile: str = "ORBITRAP"
    ms2_ppm: float = 15.0
    enforced_elements: str = "HCNOP"
    detectable_elements: List[str] = field(
        default_factory=lambda: ["B", "S", "Cl", "Se", "Br"]
    )
    fallback_adducts: List[str] = field(
        default_factory=lambda: ["[M+H]+", "[M+Na]+", "[M+K]+", "[M-H]-"]
    )
    default_polarity: str = "+"
    structure_dbs: List[str] = field(
        default_factory=lambda: [
            "BOKU_iBAM",
            "CHEBI",
            "COCONUT",
            "GNPS",
            "KEGG",
            "LOTUS",
            "PLANTCYC",
            "SUPERNATURAL",
        ]
    )
    num_candidates: int = 10
    annotate_fragments: bool = True
    run_canopus: bool = True
    run_structures: bool = True


@dataclass
class PrecursorInfo:
    """Precursor information of a spectrum as required by SIRIUS."""

    mz: float
    polarity: str
    adduct: Optional[str]
    polarity_assumed: bool


@dataclass
class FragmentHit:
    """A fragment sum formula assigned to an ion of a spectrum."""

    ion_index: int
    formula: str
    ppm_error: float
    theoretical_mass: float
    charge: int
    adduct: Optional[str]
    loss: Optional[str]


@dataclass
class SpectrumResult:
    """SIRIUS results for one spectrum."""

    metadata: Dict[str, str] = field(default_factory=dict)
    fragments: List[FragmentHit] = field(default_factory=list)


@dataclass
class AnnotationSummary:
    """Counts describing the outcome of applying SIRIUS results."""

    submitted: int = 0
    skipped_no_precursor: int = 0
    skipped_no_ions: int = 0
    polarity_assumed: int = 0
    annotated: int = 0
    fragment_annotations: int = 0
    log_hint: str = ""


# ---------------------------------------------------------------------------
# Installation
# ---------------------------------------------------------------------------


def get_install_dir() -> Path:
    """Return the folder the SIRIUS distribution is installed into.

    Returns:
        Path: ``~/.msmsexplorer/sirius/sirius-<version>``.
    """
    return (
        Path(os.path.expanduser("~"))
        / CONFIG_DIR_NAME
        / "sirius"
        / f"sirius-{SIRIUS_VERSION}"
    )


def _platform_tag() -> str:
    if sys.platform.startswith("win"):
        return "win-x64"
    if sys.platform.startswith("linux"):
        return "linux-x64"
    raise SiriusError(
        f"Automatic SIRIUS download is not supported on platform '{sys.platform}'."
    )


def find_executable(folder: Optional[Path] = None) -> Optional[Path]:
    """Return the SIRIUS command line executable below ``folder``.

    Args:
        folder: Folder to search; defaults to the installation folder.

    Returns:
        Optional[Path]: The executable, or None if SIRIUS is not installed.
    """
    folder = folder or get_install_dir()
    if not folder.is_dir():
        return None
    name = "sirius.exe" if sys.platform.startswith("win") else "sirius"
    return next((p for p in folder.rglob(name) if p.is_file()), None)


def start_gui(executable: Path) -> None:
    """Start the SIRIUS graphical user interface, for example to log in.

    Args:
        executable: Path of the SIRIUS command line executable.

    Raises:
        SiriusError: If the GUI cannot be started.
    """
    gui = executable.parent / "sirius-gui.exe"
    if gui.is_file():
        command = [str(gui)]
    else:
        command = [str(executable), "service", "--gui"]
    try:
        subprocess.Popen(
            command,
            cwd=str(executable.parent),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError as exc:
        raise SiriusError(f"Could not start SIRIUS: {exc}") from exc


def ensure_sirius(
    progress: Optional[ProgressCallback] = None,
    cancel: Optional[threading.Event] = None,
) -> Path:
    """Return the SIRIUS executable, downloading and extracting SIRIUS if necessary.

    Args:
        progress: Callback receiving a fraction (0-1) and a status message.
        cancel: Event that aborts the download when set.

    Returns:
        Path: Path of the SIRIUS executable.

    Raises:
        SiriusError: If the download or extraction fails.
        SiriusCancelled: If the download was cancelled.
    """
    existing = find_executable()
    if existing is not None:
        return existing

    folder = get_install_dir()
    url = SIRIUS_URL_TEMPLATE.format(version=SIRIUS_VERSION, platform=_platform_tag())

    def check_cancel() -> None:
        if cancel is not None and cancel.is_set():
            raise SiriusCancelled()

    try:
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "sirius.zip"

            def hook(block: int, block_size: int, total: int) -> None:
                check_cancel()
                if progress and total > 0:
                    done = min(block * block_size, total)
                    progress(
                        0.9 * done / total,
                        f"Downloading SIRIUS {SIRIUS_VERSION} "
                        f"({done / 1e6:.0f}/{total / 1e6:.0f} MB)",
                    )

            urllib.request.urlretrieve(url, archive, reporthook=hook)
            with zipfile.ZipFile(archive) as zf:
                members = zf.infolist()
                for i, member in enumerate(members):
                    check_cancel()
                    zf.extract(member, folder)
                    if progress and i % 50 == 0:
                        progress(0.9 + 0.1 * i / len(members), "Extracting SIRIUS...")
    except (SiriusCancelled, SiriusError):
        shutil.rmtree(folder, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(folder, ignore_errors=True)
        raise SiriusError(f"Could not download SIRIUS from {url}: {exc}") from exc

    executable = find_executable(folder)
    if executable is None:
        shutil.rmtree(folder, ignore_errors=True)
        raise SiriusError(f"SIRIUS executable not found after extraction in {folder}")
    if not sys.platform.startswith("win"):
        executable.chmod(executable.stat().st_mode | 0o111)
    return executable


# ---------------------------------------------------------------------------
# Spectrum preparation
# ---------------------------------------------------------------------------


def _find_value(spectrum: Spectrum, names: Sequence[str]) -> Optional[str]:
    """Return the first metadata value whose key matches one of ``names`` (case-insensitive).

    Nested (flattened JSON) keys match on their last path segment.
    """
    normalised = {}
    for key, value in spectrum.metadata.items():
        text = str(value).strip()
        if not text:
            continue
        normalised.setdefault(key.strip().upper(), text)
        normalised.setdefault(key.strip().upper().split("///")[-1], text)
    for name in names:
        if name in normalised:
            return normalised[name]
    return None


def _polarity_from_text(text: str) -> Optional[str]:
    lowered = text.strip().lower()
    if lowered.startswith(("pos", "+")) or lowered in ("p", "positive"):
        return "+"
    if lowered.startswith(("neg", "-")) or lowered in ("n", "negative"):
        return "-"
    return None


def extract_precursor(
    spectrum: Spectrum, default_polarity: str = "+"
) -> Optional[PrecursorInfo]:
    """Derive precursor m/z, ion mode and adduct of a spectrum from its metadata.

    Args:
        spectrum: Spectrum to inspect.
        default_polarity: Ion mode used if the metadata does not contain one.

    Returns:
        Optional[PrecursorInfo]: The precursor, or None if no usable precursor m/z exists.
    """
    mz_text = _find_value(spectrum, _PRECURSOR_MZ_KEYS)
    if mz_text is None:
        return None
    try:
        mz = float(re.split(r"[\s,;]+", mz_text.strip())[0])
    except ValueError:
        return None
    if mz <= 0:
        return None

    adduct = None
    adduct_text = _find_value(spectrum, _ADDUCT_KEYS)
    if adduct_text:
        candidate = re.sub(r"\s+", "", adduct_text)
        if _ADDUCT_PATTERN.match(candidate):
            adduct = candidate

    polarity = None
    charge_text = _find_value(spectrum, _CHARGE_KEYS)
    if charge_text:
        if "-" in charge_text:
            polarity = "-"
        elif "+" in charge_text:
            polarity = "+"
    if polarity is None:
        mode_text = _find_value(spectrum, _ION_MODE_KEYS)
        if mode_text:
            polarity = _polarity_from_text(mode_text)
    if polarity is None and adduct:
        polarity = adduct[-1]

    assumed = polarity is None
    if adduct and polarity and adduct[-1] != polarity:
        adduct = None
    return PrecursorInfo(
        mz=mz,
        polarity=polarity or default_polarity,
        adduct=adduct,
        polarity_assumed=assumed,
    )


def write_mgf(
    spectra: Sequence[Spectrum], path: Path, default_polarity: str = "+"
) -> Tuple[Dict[str, Spectrum], AnnotationSummary]:
    """Write spectra as SIRIUS input MGF; ``FEATURE_ID`` identifies the spectrum again.

    Args:
        spectra: Spectra to export.
        path: Output MGF file.
        default_polarity: Ion mode for spectra without ion mode metadata.

    Returns:
        Tuple[Dict[str, Spectrum], AnnotationSummary]: Mapping of FEATURE_ID to spectrum
        and the counts of exported and skipped spectra.
    """
    summary = AnnotationSummary()
    feature_map: Dict[str, Spectrum] = {}
    with open(path, "w", encoding="utf-8") as handle:
        for spectrum in spectra:
            if spectrum.ions.size == 0:
                summary.skipped_no_ions += 1
                continue
            precursor = extract_precursor(spectrum, default_polarity)
            if precursor is None:
                summary.skipped_no_precursor += 1
                continue
            feature_id = str(len(feature_map))
            feature_map[feature_id] = spectrum
            summary.polarity_assumed += int(precursor.polarity_assumed)
            handle.write("BEGIN IONS\n")
            handle.write(f"FEATURE_ID={feature_id}\nMSLEVEL=2\n")
            handle.write(f"PEPMASS={precursor.mz:.6f}\n")
            handle.write(f"CHARGE=1{precursor.polarity}\n")
            if precursor.adduct:
                handle.write(f"ADDUCT={precursor.adduct}\n")
            for mz, intensity in spectrum.ions:
                handle.write(f"{mz:.6f} {intensity:.6f}\n")
            handle.write("END IONS\n\n")
    summary.submitted = len(feature_map)
    return feature_map, summary


# ---------------------------------------------------------------------------
# REST service
# ---------------------------------------------------------------------------


class SiriusService:
    """A SIRIUS REST service running as a local background process."""

    def __init__(self, executable: Path, log_path: Path):
        """Create a service handle.

        Args:
            executable: Path of the SIRIUS executable.
            log_path: File the service output is written to.
        """
        self.executable = executable
        self.log_path = log_path
        self.port = 0
        self._process: Optional[subprocess.Popen] = None
        self._log_handle = None

    @property
    def base_url(self) -> str:
        """str: Root URL of the running service."""
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> "SiriusService":
        return self

    def __exit__(self, *_exc) -> None:
        self.stop()

    def start(
        self, timeout: float = 300.0, cancel: Optional[threading.Event] = None
    ) -> None:
        """Start the service and wait until it accepts requests.

        Args:
            timeout: Maximum number of seconds to wait.
            cancel: Event that aborts the start when set.

        Raises:
            SiriusError: If the process exits or does not become ready in time.
            SiriusCancelled: If cancelled while waiting.
        """
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]

        self._log_handle = open(self.log_path, "wb")
        command = [
            str(self.executable),
            "--noCite",
            "service",
            "-p",
            str(self.port),
            "-s",
            "--headless",
            "--inMemoryIndex",
        ]
        flags = subprocess.CREATE_NO_WINDOW if sys.platform.startswith("win") else 0
        self._process = subprocess.Popen(
            command,
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            creationflags=flags,
        )

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if cancel is not None and cancel.is_set():
                self.stop()
                raise SiriusCancelled()
            if self._process.poll() is not None:
                code = self._process.returncode
                if self._log_handle is not None:
                    self._log_handle.flush()
                if "ALREADY RUNNING" in self.log_tail(("ALREADY RUNNING",), 1):
                    raise SiriusError(
                        "SIRIUS is already running (for example the SIRIUS application "
                        "used for the login). Please close SIRIUS and try again."
                    )
                raise SiriusError(
                    f"SIRIUS exited with code {code} while "
                    f"starting. See {self.log_path}"
                )
            try:
                if (
                    self.request("GET", "/actuator/health", timeout=3).get("status")
                    == "UP"
                ):
                    return
            except (SiriusError, OSError):
                pass
            time.sleep(1.0)
        self.stop()
        raise SiriusError(
            f"SIRIUS did not start within {timeout:.0f} s. See {self.log_path}"
        )

    def stop(self) -> None:
        """Shut the service down (gracefully if possible)."""
        process, self._process = self._process, None
        if process is not None and process.poll() is None:
            try:
                self._http("POST", "/actuator/shutdown", timeout=5)
            except Exception:
                pass
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None

    def _http(
        self,
        method: str,
        path: str,
        query: Optional[Dict[str, Any]] = None,
        body: Any = None,
        timeout: float = 600.0,
    ) -> Any:
        url = self.base_url + path
        if query:
            url += "?" + urllib.parse.urlencode(query, doseq=True)
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            method=method,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read()
        if not payload:
            return None
        try:
            return json.loads(payload)
        except json.JSONDecodeError:
            return payload.decode("utf-8", errors="replace")

    def request(
        self,
        method: str,
        path: str,
        query: Optional[Dict[str, Any]] = None,
        body: Any = None,
        timeout: float = 600.0,
    ) -> Any:
        """Send a request to the REST API and return the decoded JSON response.

        Args:
            method: HTTP method.
            path: API path starting with ``/``.
            query: Query parameters (lists are repeated).
            body: JSON-serialisable request body.
            timeout: Socket timeout in seconds.

        Returns:
            Any: Decoded response, None for an empty response.

        Raises:
            SiriusError: If the service answers with an error status.
        """
        try:
            return self._http(method, path, query, body, timeout)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise SiriusError(f"{method} {path} failed ({exc.code}): {detail}") from exc

    def is_logged_in(self) -> bool:
        """Return True if SIRIUS has a valid login for its web services."""
        return self.request("GET", "/api/account/isLoggedIn") in (True, "true")

    def login(self, username: str, password: str) -> None:
        """Log in to the SIRIUS web services (token is stored by SIRIUS).

        Args:
            username: SIRIUS account e-mail.
            password: SIRIUS account password; never stored by MSMSExplorer.

        Raises:
            SiriusError: If the login fails.
        """
        self.request(
            "POST",
            "/api/account/login",
            query={"acceptTerms": "true"},
            body={"username": username, "password": password},
        )

    def log_tail(
        self, patterns: Sequence[str] = ("SEVERE", "ERROR"), count: int = 3
    ) -> str:
        """Return the last service log lines containing one of ``patterns``."""
        try:
            lines = self.log_path.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
        except OSError:
            return ""
        hits = [line[:300] for line in lines if any(p in line for p in patterns)]
        return "\n".join(hits[-count:])


# ---------------------------------------------------------------------------
# Computation
# ---------------------------------------------------------------------------


def build_job_submission(
    default_config: Dict[str, Any], settings: SiriusSettings, feature_ids: List[str]
) -> Dict[str, Any]:
    """Create the job submission from SIRIUS' default configuration and the user settings.

    Args:
        default_config: Response of ``/api/default-job-config``.
        settings: User settings.
        feature_ids: SIRIUS aligned feature ids to compute.

    Returns:
        Dict[str, Any]: Job submission for ``/api/projects/{id}/jobs``.
    """
    job = dict(default_config)
    job["alignedFeatureIds"] = feature_ids
    job["recompute"] = False
    job["fallbackAdducts"] = list(settings.fallback_adducts)
    job["enforcedAdducts"] = []

    # Library search is not required here
    job["spectraSearchParams"] = {
        **(job.get("spectraSearchParams") or {}),
        "enabled": False,
    }
    job["zodiacParams"] = {**(job.get("zodiacParams") or {}), "enabled": False}
    job["msNovelistParams"] = {**(job.get("msNovelistParams") or {}), "enabled": False}

    formula = dict(job.get("formulaIdParams") or {})
    formula.update(
        {
            "enabled": True,
            "profile": settings.profile,
            "numberOfCandidates": max(settings.num_candidates, TOP_K),
            "numberOfCandidatesPerIonization": 1,
            "massAccuracyMS2ppm": settings.ms2_ppm,
            "isotopeMs2Settings": "IGNORE",
            "filterByIsotopePattern": True,
            "enforceElGordoFormula": True,
            "performDenovoBelowMz": 400.0,
            "applyFormulaConstraintsToDBAndBottomUpSearch": False,
            "enforcedFormulaConstraints": settings.enforced_elements,
            "detectableElements": list(settings.detectable_elements),
            "ilpTimeout": {
                "numberOfSecondsPerDecomposition": 0,
                "numberOfSecondsPerInstance": 0,
            },
            "useHeuristic": {
                "useHeuristicAboveMz": 300,
                "useOnlyHeuristicAboveMz": 650,
            },
        }
    )
    job["formulaIdParams"] = formula

    need_fingerprint = settings.run_canopus or settings.run_structures
    job["fingerprintPredictionParams"] = {
        **(job.get("fingerprintPredictionParams") or {}),
        "enabled": need_fingerprint,
    }
    job["canopusParams"] = {
        **(job.get("canopusParams") or {}),
        "enabled": settings.run_canopus,
    }
    structure = dict(job.get("structureDbSearchParams") or {})
    structure.update(
        {
            "enabled": settings.run_structures,
            "structureSearchDBs": list(settings.structure_dbs),
            "expansiveSearchConfidenceMode": "APPROXIMATE",
        }
    )
    job["structureDbSearchParams"] = structure
    return job


def _compound_class(entry: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not entry:
        return None
    return {"name": entry.get("name"), "probability": entry.get("probability")}


def _formula_entry(candidate: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "rank": candidate.get("rank"),
        "formula": candidate.get("molecularFormula"),
        "adduct": candidate.get("adduct"),
        "sirius_score": candidate.get("siriusScore"),
        "sirius_score_normalized": candidate.get("siriusScoreNormalized"),
        "isotope_score": candidate.get("isotopeScore"),
        "tree_score": candidate.get("treeScore"),
        "explained_peaks": candidate.get("numOfExplainedPeaks"),
        "explainable_peaks": candidate.get("numOfExplainablePeaks"),
        "explained_intensity": candidate.get("totalExplainedIntensity"),
        "median_mass_deviation": candidate.get("medianMassDeviation"),
    }


def _canopus_entry(candidate: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    classes = candidate.get("compoundClasses")
    if not classes:
        return None
    return {
        "formula": candidate.get("molecularFormula"),
        "adduct": candidate.get("adduct"),
        "formula_rank": candidate.get("rank"),
        "npc_pathway": _compound_class(classes.get("npcPathway")),
        "npc_superclass": _compound_class(classes.get("npcSuperclass")),
        "npc_class": _compound_class(classes.get("npcClass")),
        "classyfire": [
            {
                "level": c.get("level"),
                "name": c.get("name"),
                "probability": c.get("probability"),
            }
            for c in classes.get("classyFireLineage") or []
        ],
    }


def _structure_entry(structure: Dict[str, Any], rank: int) -> Dict[str, Any]:
    return {
        "rank": rank,
        "name": structure.get("structureName"),
        "smiles": structure.get("smiles"),
        "inchikey": structure.get("inchiKey"),
        "formula": structure.get("molecularFormula"),
        "adduct": structure.get("adduct"),
        "csi_score": structure.get("csiScore"),
        "tanimoto_similarity": structure.get("tanimotoSimilarity"),
        "mces_dist_to_top_hit": structure.get("mcesDistToTopHit"),
        "xlogp": structure.get("xlogP"),
    }


def _dump(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def match_fragments(
    annotated_peaks: Sequence[Dict[str, Any]], ions: Sequence[Sequence[float]]
) -> List[FragmentHit]:
    """Assign SIRIUS fragment formulas to the ions of the original spectrum.

    SIRIUS reports merged peaks, so each annotated peak is matched to the nearest ion
    within 0.005 Da or 20 ppm (whichever is larger); every ion keeps its closest peak.

    Args:
        annotated_peaks: ``peaks`` of the SIRIUS annotated spectrum.
        ions: Ions of the spectrum as ``(mz, intensity)`` rows.

    Returns:
        List[FragmentHit]: One hit per annotated ion.
    """
    if len(ions) == 0:
        return []
    mz_values = [float(row[0]) for row in ions]
    best: Dict[int, Tuple[float, FragmentHit]] = {}
    for peak in annotated_peaks:
        annotation = peak.get("peakAnnotation")
        if not annotation or not annotation.get("molecularFormula"):
            continue
        peak_mz = float(peak["mz"])
        index = min(range(len(mz_values)), key=lambda i: abs(mz_values[i] - peak_mz))
        distance = abs(mz_values[index] - peak_mz)
        if distance > max(0.005, 20e-6 * peak_mz):
            continue
        exact = annotation.get("exactMass")
        if not exact:
            continue
        adduct = annotation.get("adduct")
        parent = annotation.get("parentPeak") or {}
        hit = FragmentHit(
            ion_index=index,
            formula=annotation["molecularFormula"],
            ppm_error=(mz_values[index] - exact) / exact * 1e6,
            theoretical_mass=float(exact),
            charge=-1 if adduct and adduct.strip().endswith("-") else 1,
            adduct=adduct,
            loss=parent.get("lossFormula"),
        )
        if index not in best or distance < best[index][0]:
            best[index] = (distance, hit)
    return [hit for _, hit in sorted(best.values(), key=lambda item: item[1].ion_index)]


def _fetch_feature(
    service: SiriusService,
    feature_id: str,
    spectrum: Spectrum,
    settings: SiriusSettings,
) -> Optional[SpectrumResult]:
    """Fetch and convert all SIRIUS results of one feature."""
    base = f"/api/projects/{PROJECT_ID}/aligned-features/{feature_id}"
    opt_fields = ["statistics"]
    if settings.run_canopus:
        opt_fields.append("compoundClasses")
    candidates = service.request(
        "GET", f"{base}/formulas", query={"optFields": opt_fields}
    )
    if not candidates:
        return None
    candidates = sorted(candidates, key=lambda c: c.get("rank") or 1e9)[:TOP_K]
    top = candidates[0]

    result = SpectrumResult()
    metadata = result.metadata
    metadata[FIELD_FORMULA] = top.get("molecularFormula") or ""
    metadata[FIELD_ADDUCT] = top.get("adduct") or ""
    formulas = [_formula_entry(c) for c in candidates]
    metadata[FIELD_FORMULA_TOP1] = _dump(formulas[0])
    metadata[FIELD_FORMULA_TOP15] = _dump(formulas)

    if settings.run_canopus:
        canopus = [e for e in map(_canopus_entry, candidates) if e]
        if canopus:
            metadata[FIELD_CANOPUS_TOP1] = _dump(canopus[0])
            metadata[FIELD_CANOPUS_TOP15] = _dump(canopus)

    if settings.run_structures:
        structures = service.request("GET", f"{base}/db-structures") or []
        structures = sorted(structures, key=lambda s: s.get("rank") or 1e9)[:TOP_K]
        entries = [_structure_entry(s, i + 1) for i, s in enumerate(structures)]
        if entries:
            metadata[FIELD_STRUCTURE_TOP1] = _dump(entries[0])
            metadata[FIELD_STRUCTURE_TOP15] = _dump(entries)

    if settings.annotate_fragments:
        annotated = service.request(
            "GET",
            f"{base}/formulas/{top['formulaId']}/annotated-spectrum",
            query={"spectrumIndex": -1},
        )
        if annotated:
            result.fragments = match_fragments(
                annotated.get("peaks") or [], spectrum.ions
            )
    return result


def run_annotation(
    service: SiriusService,
    spectra: Sequence[Spectrum],
    settings: SiriusSettings,
    work_dir: Path,
    progress: ProgressCallback,
    cancel: threading.Event,
) -> Tuple[Dict[int, SpectrumResult], Dict[str, Spectrum], AnnotationSummary]:
    """Run SIRIUS on ``spectra`` and fetch the results.

    Args:
        service: Running SIRIUS service (logged in).
        spectra: Spectra to annotate.
        settings: Run settings.
        work_dir: Folder for the temporary MGF file and SIRIUS project.
        progress: Progress callback (fraction 0-1, message).
        cancel: Event that aborts the run when set.

    Returns:
        Tuple of results keyed by ``id(spectrum)``, the FEATURE_ID to spectrum mapping and
        the run summary.

    Raises:
        SiriusError: If SIRIUS reports an error.
        SiriusCancelled: If the run was cancelled.
    """

    def check_cancel() -> None:
        if cancel.is_set():
            raise SiriusCancelled()

    progress(0.0, "Exporting spectra...")
    mgf_path = work_dir / "input.mgf"
    feature_map, summary = write_mgf(spectra, mgf_path, settings.default_polarity)
    if not feature_map:
        return {}, feature_map, summary

    service.request(
        "POST",
        f"/api/projects/{PROJECT_ID}",
        query={"pathToProject": str(work_dir / f"{PROJECT_ID}.sirius")},
    )
    try:
        progress(0.05, "Importing spectra into SIRIUS...")
        imported = service.request(
            "POST",
            f"/api/projects/{PROJECT_ID}/import/preprocessed-local-data-files",
            body=[str(mgf_path)],
        )
        aligned_ids = (imported or {}).get("affectedAlignedFeatureIds") or []
        features = (
            service.request("GET", f"/api/projects/{PROJECT_ID}/aligned-features") or []
        )
        sirius_ids = {
            str(f.get("externalFeatureId")): f["alignedFeatureId"]
            for f in features
            if f.get("alignedFeatureId") in set(aligned_ids)
        }
        if not sirius_ids:
            raise SiriusError("SIRIUS did not import any spectrum.")
        check_cancel()

        default_config = service.request(
            "GET", "/api/default-job-config", query={"includeConfigMap": "false"}
        )
        job = service.request(
            "POST",
            f"/api/projects/{PROJECT_ID}/jobs",
            query={"optFields": ["progress"]},
            body=build_job_submission(
                default_config, settings, list(sirius_ids.values())
            ),
        )
        while True:
            if cancel.is_set():
                service.request(
                    "DELETE",
                    f"/api/projects/{PROJECT_ID}/jobs/{job['id']}",
                    query={"cancelIfRunning": "true", "awaitDeletion": "false"},
                )
                raise SiriusCancelled()
            state = service.request(
                "GET",
                f"/api/projects/{PROJECT_ID}/jobs/{job['id']}",
                query={"optFields": ["progress"]},
            )["progress"]
            if state.get("state") in ("DONE", "FAILED", "CANCELED"):
                if state.get("state") != "DONE":
                    raise SiriusError(
                        f"SIRIUS job {state.get('state').lower()}: "
                        f"{state.get('errorMessage') or service.log_tail()}"
                    )
                break
            maximum = state.get("maxProgress") or 0
            fraction = (state.get("currentProgress") or 0) / maximum if maximum else 0.0
            progress(
                0.1 + 0.7 * min(max(fraction, 0.0), 1.0),
                f"SIRIUS computing... {state.get('message') or ''}".strip(),
            )
            time.sleep(2.0)

        results: Dict[int, SpectrumResult] = {}
        items = list(sirius_ids.items())
        done = 0
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {
                pool.submit(
                    _fetch_feature, service, sirius_id, feature_map[key], settings
                ): key
                for key, sirius_id in items
                if key in feature_map
            }
            for future, key in futures.items():
                check_cancel()
                result = future.result()
                done += 1
                progress(
                    0.8 + 0.2 * done / len(futures),
                    f"Fetching results {done}/{len(futures)}",
                )
                if result is not None:
                    results[id(feature_map[key])] = result
        if not results:
            summary.log_hint = service.log_tail()
        return results, feature_map, summary
    finally:
        try:
            service.request(
                "DELETE", f"/api/projects/{PROJECT_ID}", query={"compact": "false"}
            )
        except SiriusError:
            pass


def apply_results(
    spectra: Sequence[Spectrum],
    results: Dict[int, SpectrumResult],
    settings: SiriusSettings,
    summary: AnnotationSummary,
) -> AnnotationSummary:
    """Write SIRIUS results into the metadata and fragment annotations of the spectra.

    Args:
        spectra: Spectra that were submitted.
        results: Results keyed by ``id(spectrum)``.
        settings: Run settings.
        summary: Summary to update.

    Returns:
        AnnotationSummary: The updated summary.
    """
    for spectrum in spectra:
        result = results.get(id(spectrum))
        if result is None:
            continue
        for key in SIRIUS_FIELDS:
            spectrum.metadata.pop(key, None)
        for key, value in result.metadata.items():
            spectrum.update_metadata(key, value)
        summary.annotated += 1

        if settings.annotate_fragments and result.fragments:
            spectrum.clear_fragment_annotations()
            for hit in result.fragments:
                spectrum.add_fragment_annotation(
                    ion_index=hit.ion_index,
                    formula=hit.formula,
                    ppm_error=hit.ppm_error,
                    additional_info={
                        "theoretical_mass": hit.theoretical_mass,
                        "charge": hit.charge,
                        "adduct": hit.adduct,
                        "loss": hit.loss,
                        "source": "SIRIUS",
                    },
                )
            summary.fragment_annotations += len(result.fragments)
    return summary
