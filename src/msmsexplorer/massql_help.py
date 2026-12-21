"""Non-modal window showing the MassQL query reference."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Optional

from .massql import DOCUMENTATION

_OPEN_WINDOWS: dict[str, tk.Toplevel] = {}


def show_massql_help(parent: tk.Misc) -> tk.Toplevel:
    """Open the MassQL help window, or bring the open one to the front.

    The window does not block its parent. It is a child of the parent's top-level
    window, so it stays usable above modal dialogs and closes together with them.

    Args:
        parent (tk.Misc): Any widget; its top-level window becomes the owner.

    Returns:
        tk.Toplevel: The help window.
    """
    owner = parent.winfo_toplevel()
    key = str(owner)
    existing: Optional[tk.Toplevel] = _OPEN_WINDOWS.get(key)
    if existing is not None and existing.winfo_exists():
        existing.deiconify()
        existing.lift()
        existing.focus_set()
        return existing

    window = tk.Toplevel(owner)
    window.title("MassQL query help")
    window.geometry(f"700x600+{owner.winfo_rootx() + 80}+{owner.winfo_rooty() + 80}")
    window.minsize(400, 300)
    window.bind("<Escape>", lambda _event: window.destroy())
    window.bind("<Destroy>", lambda event: _forget(key, event, window))
    _OPEN_WINDOWS[key] = window

    frame = ttk.Frame(window, padding=8)
    frame.pack(fill="both", expand=True)
    frame.columnconfigure(0, weight=1)
    frame.rowconfigure(0, weight=1)

    text = tk.Text(frame, wrap="none", font="TkFixedFont", padx=6, pady=6)
    y_scroll = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
    x_scroll = ttk.Scrollbar(frame, orient="horizontal", command=text.xview)
    text.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)
    text.grid(row=0, column=0, sticky="nsew")
    y_scroll.grid(row=0, column=1, sticky="ns")
    x_scroll.grid(row=1, column=0, sticky="ew")

    text.insert("1.0", DOCUMENTATION)
    text.tag_configure("heading", font=("TkFixedFont", 9, "bold"))
    for number, line in enumerate(DOCUMENTATION.splitlines(), 1):
        if line and line == line.upper() and not line.startswith(" "):
            text.tag_add("heading", f"{number}.0", f"{number}.end")
    text.configure(state="disabled")

    ttk.Button(frame, text="Close", command=window.destroy).grid(
        row=2, column=0, columnspan=2, sticky="e", pady=(8, 0)
    )
    return window


def _forget(key: str, event: tk.Event, window: tk.Toplevel) -> None:
    """Drop the window from the registry once the window itself is destroyed."""
    if event.widget is window and _OPEN_WINDOWS.get(key) is window:
        del _OPEN_WINDOWS[key]
