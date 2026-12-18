"""Dialogs and the thread-driven workflow for the SIRIUS annotation."""

from __future__ import annotations

import shutil
import tempfile
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any, Callable, Optional, Sequence, Tuple

from . import sirius
from .gui_components import ProgressDialog
from .mgf_parser import Spectrum
from .sirius import (
    AnnotationSummary,
    SiriusCancelled,
    SiriusError,
    SiriusService,
    SiriusSettings,
)

SCOPE_SELECTED = "selected"
SCOPE_ALL = "all"


class SiriusDialog:
    """Dialog to choose the spectra, the SIRIUS tools and the key SIRIUS settings."""

    def __init__(self, parent: tk.Misc, n_selected: int, n_all: int):
        """Create the dialog.

        Args:
            parent: Parent window.
            n_selected: Number of currently selected spectra.
            n_all: Number of all loaded spectra.
        """
        self.parent = parent
        self.n_selected = n_selected
        self.n_all = n_all
        self.result: Optional[Tuple[SiriusSettings, str]] = None
        defaults = SiriusSettings()

        self.dialog = tk.Toplevel(parent)
        self.dialog.title("SIRIUS annotation")
        self.dialog.transient(parent)
        self.dialog.resizable(False, False)

        self.scope_var = tk.StringVar(value=SCOPE_SELECTED if n_selected else SCOPE_ALL)
        self.fragments_var = tk.BooleanVar(value=defaults.annotate_fragments)
        self.canopus_var = tk.BooleanVar(value=defaults.run_canopus)
        self.structures_var = tk.BooleanVar(value=defaults.run_structures)
        self.profile_var = tk.StringVar(value=defaults.profile)
        self.ppm_var = tk.StringVar(value=str(defaults.ms2_ppm))
        self.enforced_var = tk.StringVar(value=defaults.enforced_elements)
        self.detectable_var = tk.StringVar(value=",".join(defaults.detectable_elements))
        self.adducts_var = tk.StringVar(value=",".join(defaults.fallback_adducts))
        self.polarity_var = tk.StringVar(value="positive")
        self.dbs_var = tk.StringVar(value=",".join(defaults.structure_dbs))
        self.candidates_var = tk.StringVar(value=str(defaults.num_candidates))

        self._build()

    def _build(self) -> None:
        frame = ttk.Frame(self.dialog, padding=12)
        frame.pack(fill="both", expand=True)

        scope = ttk.LabelFrame(frame, text="Spectra", padding=8)
        scope.pack(fill="x")
        ttk.Radiobutton(
            scope,
            text=f"Selected spectra ({self.n_selected})",
            variable=self.scope_var,
            value=SCOPE_SELECTED,
            state="normal" if self.n_selected else "disabled",
        ).pack(anchor="w")
        ttk.Radiobutton(
            scope,
            text=f"All loaded spectra ({self.n_all})",
            variable=self.scope_var,
            value=SCOPE_ALL,
        ).pack(anchor="w")

        tools = ttk.LabelFrame(frame, text="Annotation", padding=8)
        tools.pack(fill="x", pady=(8, 0))
        ttk.Label(tools, text="Sum formulas of precursor and MS/MS (always)").pack(
            anchor="w"
        )
        ttk.Checkbutton(
            tools,
            text="Fragment annotation with sum formulas (replaces existing annotations)",
            variable=self.fragments_var,
        ).pack(anchor="w")
        ttk.Checkbutton(
            tools,
            text="Compound classes (CANOPUS)",
            variable=self.canopus_var,
        ).pack(anchor="w")
        ttk.Checkbutton(
            tools,
            text="Structure identification (CSI:FingerID)",
            variable=self.structures_var,
        ).pack(anchor="w")

        settings = ttk.LabelFrame(frame, text="Settings", padding=8)
        settings.pack(fill="x", pady=(8, 0))
        settings.columnconfigure(1, weight=1)
        rows = [
            (
                "Instrument profile",
                ttk.Combobox(
                    settings,
                    textvariable=self.profile_var,
                    values=["ORBITRAP", "QTOF"],
                    state="readonly",
                    width=12,
                ),
            ),
            (
                "MS/MS mass deviation (ppm)",
                ttk.Entry(settings, textvariable=self.ppm_var, width=12),
            ),
            (
                "Formula candidates",
                ttk.Entry(settings, textvariable=self.candidates_var, width=12),
            ),
            (
                "Enforced elements",
                ttk.Entry(settings, textvariable=self.enforced_var, width=12),
            ),
            (
                "Detectable elements",
                ttk.Entry(settings, textvariable=self.detectable_var, width=40),
            ),
            (
                "Fallback adducts",
                ttk.Entry(settings, textvariable=self.adducts_var, width=40),
            ),
            (
                "Ion mode if not in metadata",
                ttk.Combobox(
                    settings,
                    textvariable=self.polarity_var,
                    values=["positive", "negative"],
                    state="readonly",
                    width=12,
                ),
            ),
            (
                "Structure databases",
                ttk.Entry(settings, textvariable=self.dbs_var, width=40),
            ),
        ]
        for row, (label, widget) in enumerate(rows):
            ttk.Label(settings, text=label).grid(
                row=row, column=0, sticky="w", padx=(0, 8), pady=2
            )
            widget.grid(row=row, column=1, sticky="w", pady=2)

        ttk.Label(
            frame,
            text=(
                "The precursor m/z (PEPMASS, PRECURSOR_MZ), ion mode (CHARGE, IONMODE) and "
                "adduct (ADDUCT, PRECURSOR_TYPE) are read from the metadata."
            ),
            wraplength=480,
            foreground="gray40",
        ).pack(anchor="w", pady=(8, 0))

        buttons = ttk.Frame(frame)
        buttons.pack(fill="x", pady=(12, 0))
        ttk.Button(buttons, text="Cancel", command=self.dialog.destroy).pack(
            side="right"
        )
        ttk.Button(buttons, text="Run SIRIUS", command=self._on_ok).pack(
            side="right", padx=(0, 8)
        )

    @staticmethod
    def _split(text: str) -> list:
        return [part.strip() for part in text.split(",") if part.strip()]

    def _on_ok(self) -> None:
        try:
            ppm = float(self.ppm_var.get())
            candidates = int(self.candidates_var.get())
            if ppm <= 0 or candidates <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror(
                "Invalid settings",
                "The mass deviation and the number of candidates must be positive numbers.",
                parent=self.dialog,
            )
            return
        if self.structures_var.get() and not self._split(self.dbs_var.get()):
            messagebox.showerror(
                "Invalid settings",
                "Please specify at least one structure database.",
                parent=self.dialog,
            )
            return

        self.result = (
            SiriusSettings(
                profile=self.profile_var.get(),
                ms2_ppm=ppm,
                enforced_elements=self.enforced_var.get().strip() or "HCNOP",
                detectable_elements=self._split(self.detectable_var.get()),
                fallback_adducts=self._split(self.adducts_var.get()),
                default_polarity="+" if self.polarity_var.get() == "positive" else "-",
                structure_dbs=self._split(self.dbs_var.get()),
                num_candidates=candidates,
                annotate_fragments=self.fragments_var.get(),
                run_canopus=self.canopus_var.get(),
                run_structures=self.structures_var.get(),
            ),
            self.scope_var.get(),
        )
        self.dialog.destroy()

    def show(self) -> Optional[Tuple[SiriusSettings, str]]:
        """Show the dialog modally.

        Returns:
            Optional[Tuple[SiriusSettings, str]]: The settings and the scope
            (``selected`` or ``all``), or None if cancelled.
        """
        self.dialog.update_idletasks()
        x = (
            self.parent.winfo_rootx()
            + (self.parent.winfo_width() - self.dialog.winfo_width()) // 2
        )
        y = (
            self.parent.winfo_rooty()
            + (self.parent.winfo_height() - self.dialog.winfo_height()) // 3
        )
        self.dialog.geometry(f"+{max(x, 0)}+{max(y, 0)}")
        self.dialog.grab_set()
        self.dialog.wait_window()
        return self.result


class SiriusLoginDialog:
    """Dialog asking for the SIRIUS account credentials."""

    def __init__(self, parent: tk.Misc, message: str = ""):
        """Create the dialog.

        Args:
            parent: Parent window.
            message: Optional message (for example the reason of a failed login).
        """
        self.parent = parent
        self.result: Optional[Tuple[str, str]] = None
        self.dialog = tk.Toplevel(parent)
        self.dialog.title("SIRIUS login")
        self.dialog.transient(parent)
        self.dialog.resizable(False, False)

        self.user_var = tk.StringVar()
        self.password_var = tk.StringVar()
        self.terms_var = tk.BooleanVar(value=False)

        frame = ttk.Frame(self.dialog, padding=12)
        frame.pack(fill="both", expand=True)
        ttk.Label(
            frame,
            text=(
                message
                or "CANOPUS and CSI:FingerID are SIRIUS web services that require a "
                "SIRIUS account. The login is stored by SIRIUS, not by MSMSExplorer."
            ),
            wraplength=360,
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
        ttk.Label(frame, text="E-mail").grid(row=1, column=0, sticky="w")
        ttk.Entry(frame, textvariable=self.user_var, width=32).grid(
            row=1, column=1, pady=2
        )
        ttk.Label(frame, text="Password").grid(row=2, column=0, sticky="w")
        ttk.Entry(frame, textvariable=self.password_var, show="*", width=32).grid(
            row=2, column=1, pady=2
        )
        ttk.Checkbutton(
            frame,
            text="I accept the terms of use of the SIRIUS web services",
            variable=self.terms_var,
        ).grid(row=3, column=0, columnspan=2, sticky="w", pady=(8, 0))
        buttons = ttk.Frame(frame)
        buttons.grid(row=4, column=0, columnspan=2, sticky="e", pady=(12, 0))
        ttk.Button(buttons, text="Cancel", command=self.dialog.destroy).pack(
            side="right"
        )
        ttk.Button(buttons, text="Log in", command=self._on_ok).pack(
            side="right", padx=(0, 8)
        )

    def _on_ok(self) -> None:
        if not self.user_var.get().strip() or not self.password_var.get():
            messagebox.showerror(
                "SIRIUS login", "Please enter e-mail and password.", parent=self.dialog
            )
            return
        if not self.terms_var.get():
            messagebox.showerror(
                "SIRIUS login",
                "The terms of use must be accepted to log in.",
                parent=self.dialog,
            )
            return
        self.result = (self.user_var.get().strip(), self.password_var.get())
        self.dialog.destroy()

    def show(self) -> Optional[Tuple[str, str]]:
        """Show the dialog modally.

        Returns:
            Optional[Tuple[str, str]]: E-mail and password, or None if cancelled.
        """
        self.dialog.grab_set()
        self.dialog.wait_window()
        return self.result


class SiriusNoticeDialog:
    """Information shown before the SIRIUS computation, with a link to start SIRIUS for the login."""

    def __init__(self, parent: tk.Misc, settings: SiriusSettings, executable: Path):
        """Create the dialog.

        Args:
            parent: Parent window.
            settings: The settings of the run.
            executable: Path of the SIRIUS executable (used by the link).
        """
        self.parent = parent
        self.executable = executable
        self.accepted = False

        self.dialog = tk.Toplevel(parent)
        self.dialog.title("SIRIUS annotation")
        self.dialog.transient(parent)
        self.dialog.resizable(False, False)

        frame = ttk.Frame(self.dialog, padding=14)
        frame.pack(fill="both", expand=True)
        wrap = 520

        ttk.Label(
            frame,
            text="Information forwarded to SIRIUS",
            font=("TkDefaultFont", 10, "bold"),
        ).pack(anchor="w")
        sent = (
            "Per spectrum only the precursor m/z, the ion mode, the adduct (only if "
            "reported in the metadata) and the list of m/z and intensity values are "
            "sent. Reported SMILES, sum formulas, compound names and all other "
            "metadata are NOT forwarded."
        )
        if settings.run_canopus or settings.run_structures:
            sent += (
                " Compound classes (CANOPUS) and structures (CSI:FingerID) are "
                "predicted by SIRIUS web services, which receive data derived from "
                "the spectra."
            )
        ttk.Label(frame, text=sent, wraplength=wrap, justify="left").pack(
            anchor="w", pady=(2, 10)
        )

        ttk.Label(
            frame, text="Annotation of the spectra", font=("TkDefaultFont", 10, "bold")
        ).pack(anchor="w")
        written = (
            "The sum formula candidates (top 1 and top 15) and, if selected, "
            "structures and compound classes are written to the new metadata "
            "fields SIRIUS_*."
        )
        if settings.annotate_fragments:
            written += (
                "\n\nFragment annotations: only fragments that SIRIUS explains for "
                "the rank 1 formula are annotated (one formula per ion, matched to "
                "the closest ion within 0.005 Da or 20 ppm, whichever is larger). "
                "Existing fragment annotations of spectra that receive SIRIUS "
                "fragments are replaced."
            )
        ttk.Label(frame, text=written, wraplength=wrap, justify="left").pack(
            anchor="w", pady=(2, 10)
        )

        ttk.Label(frame, text="Login", font=("TkDefaultFont", 10, "bold")).pack(
            anchor="w"
        )
        ttk.Label(
            frame,
            text=(
                "Compound classes and structures require a SIRIUS account. You have "
                "to log in within the SIRIUS application before continuing. Click the "
                "link below to start SIRIUS and log in there. Then close SIRIUS "
                "(the login is kept) and click Continue; the annotation cannot run "
                "while the SIRIUS application is open."
            ),
            wraplength=wrap,
            justify="left",
        ).pack(anchor="w", pady=(2, 4))
        link = tk.Label(
            frame,
            text="Start SIRIUS to log in",
            foreground="#0b57d0",
            cursor="hand2",
            font=("TkDefaultFont", 9, "underline"),
        )
        link.pack(anchor="w")
        link.bind("<Button-1>", lambda _event: self._start_sirius())

        buttons = ttk.Frame(frame)
        buttons.pack(fill="x", pady=(14, 0))
        ttk.Button(buttons, text="Cancel", command=self.dialog.destroy).pack(
            side="right"
        )
        ttk.Button(buttons, text="Continue", command=self._on_continue).pack(
            side="right", padx=(0, 8)
        )

    def _start_sirius(self) -> None:
        try:
            sirius.start_gui(self.executable)
        except SiriusError as exc:
            messagebox.showerror("SIRIUS", str(exc), parent=self.dialog)

    def _on_continue(self) -> None:
        self.accepted = True
        self.dialog.destroy()

    def show(self) -> bool:
        """Show the dialog modally.

        Returns:
            bool: True if the user chose to continue.
        """
        self.dialog.update_idletasks()
        x = (
            self.parent.winfo_rootx()
            + (self.parent.winfo_width() - self.dialog.winfo_width()) // 2
        )
        y = (
            self.parent.winfo_rooty()
            + (self.parent.winfo_height() - self.dialog.winfo_height()) // 3
        )
        self.dialog.geometry(f"+{max(x, 0)}+{max(y, 0)}")
        self.dialog.grab_set()
        self.dialog.wait_window()
        return self.accepted


def run_with_progress(
    root: tk.Misc,
    title: str,
    message: str,
    func: Callable[[Callable[[float, str], None], threading.Event], Any],
) -> Any:
    """Run ``func`` in a worker thread while showing a cancellable progress dialog.

    Args:
        root: Parent window.
        title: Dialog title.
        message: Dialog message.
        func: Callable receiving a progress callback (fraction 0-1, message) and a
            cancel event; it must raise SiriusCancelled when the event is set.

    Returns:
        Any: The return value of ``func``.

    Raises:
        Exception: Any exception raised by ``func``.
    """
    cancel = threading.Event()
    state = {"fraction": 0.0, "message": "Starting..."}
    outcome: dict = {}

    def report(fraction: float, text: str) -> None:
        state["fraction"] = fraction
        state["message"] = text

    def target() -> None:
        try:
            outcome["value"] = func(report, cancel)
        except BaseException as exc:
            outcome["error"] = exc

    dialog = ProgressDialog(root, title=title, message=message)
    dialog.show(max_value=100)
    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    try:
        while thread.is_alive():
            if dialog.is_cancelled() and not cancel.is_set():
                cancel.set()
                report(state["fraction"], "Cancelling...")
            dialog.update_progress(state["fraction"] * 100, state["message"])
            time.sleep(0.1)
        thread.join()
    finally:
        dialog.close()
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("value")


def run_sirius_workflow(
    root: tk.Misc, spectra: Sequence[Spectrum], settings: SiriusSettings
) -> Optional[AnnotationSummary]:
    """Set up SIRIUS, annotate ``spectra`` and write the results into them.

    Args:
        root: Parent window.
        spectra: Spectra to annotate.
        settings: SIRIUS settings.

    Returns:
        Optional[AnnotationSummary]: The outcome, or None if the user cancelled or an
        error was shown.
    """
    executable = sirius.find_executable()
    try:
        if executable is None:
            if not messagebox.askyesno(
                "SIRIUS not installed",
                f"SIRIUS {sirius.SIRIUS_VERSION} (about 500 MB) will be downloaded to\n"
                f"{sirius.get_install_dir()}\n\nContinue?",
                parent=root,
            ):
                return None
            executable = run_with_progress(
                root,
                "Installing SIRIUS",
                "Downloading SIRIUS...",
                lambda progress, cancel: sirius.ensure_sirius(progress, cancel),
            )
    except SiriusCancelled:
        return None
    except SiriusError as exc:
        messagebox.showerror("SIRIUS installation failed", str(exc), parent=root)
        return None

    if not SiriusNoticeDialog(root, settings, executable).show():
        return None

    log_copy = Path(sirius.get_install_dir()).parent / "last_run.log"
    with tempfile.TemporaryDirectory(
        prefix="msmsexplorer_sirius_", ignore_cleanup_errors=True
    ) as tmp:
        work_dir = Path(tmp)
        service = SiriusService(executable, work_dir / "sirius_service.log")
        try:

            def start(progress, cancel):
                progress(0.0, "Starting SIRIUS...")
                service.start(cancel=cancel)
                progress(0.5, "Checking SIRIUS login...")
                return service.is_logged_in()

            logged_in = run_with_progress(
                root, "SIRIUS", "Starting SIRIUS (this may take a moment)...", start
            )
            message = ""
            while not logged_in:
                credentials = SiriusLoginDialog(root, message).show()
                if credentials is None:
                    return None
                try:
                    service.login(*credentials)
                    logged_in = service.is_logged_in()
                    message = "" if logged_in else "Login failed. Please try again."
                except SiriusError as exc:
                    message = f"Login failed: {exc}"

            results, _, summary = run_with_progress(
                root,
                "SIRIUS annotation",
                f"Annotating {len(spectra)} spectra with SIRIUS...",
                lambda progress, cancel: sirius.run_annotation(
                    service, spectra, settings, work_dir, progress, cancel
                ),
            )
            return sirius.apply_results(spectra, results, settings, summary)
        except SiriusCancelled:
            return None
        except SiriusError as exc:
            messagebox.showerror(
                "SIRIUS error", f"{exc}\n\nLog: {log_copy}", parent=root
            )
            return None
        finally:
            service.stop()
            try:
                shutil.copyfile(service.log_path, log_copy)
            except OSError:
                pass
