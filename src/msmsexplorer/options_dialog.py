"""Options dialog for configuring MGF Explorer behaviour."""

from __future__ import annotations

import copy
import math
import tkinter as tk
import tkinter.font as tkfont
from tkinter import colorchooser, messagebox, ttk
from typing import Any, Dict, List, Optional

from .common_tags import COMMON_TAG_LABELS, DEFAULT_COMMON_TAGS
from .config import DEFAULT_MASSQL_TOLERANCE, MASSQL_ANNOTATION_COLORS
from .massql import MassQLError
from .massql_annotations import parse_annotation_query
from .massql_help import show_massql_help


class OptionsDialog:
    """Dialog for editing persistent application options."""

    def __init__(
        self,
        parent: tk.Misc,
        initial_config: Dict[str, Any],
        available_keys: Optional[List[str]] = None,
    ):
        self.parent = parent
        self.initial_config = copy.deepcopy(initial_config)
        self.result: Optional[Dict[str, Any]] = None

        self._groups: List[Dict[str, Any]] = []
        self._active_group_index: Optional[int] = None
        self._annotations: List[Dict[str, Any]] = []
        self._active_annotation_index: Optional[int] = None
        self._loading_annotation = False  # True while the editor is filled from data
        self._available_keys: List[str] = list(available_keys or [])
        self._key_entry: Optional[ttk.Entry] = None
        self._key_dropdown: Optional[tk.Toplevel] = None
        self._key_dropdown_list: Optional[tk.Listbox] = None
        # Entries offering metadata key suggestions: name -> (entry, variable, a
        # function returning the keys to exclude, or None if no suggestions apply)
        self._suggest_targets: Dict[str, Any] = {}
        self._suggest_active = "group"
        self._common_keys: Dict[str, List[str]] = {}
        self._active_common_tag: Optional[str] = None

        self.dialog = tk.Toplevel(parent)
        self.dialog.title("Options")
        self.dialog.transient(parent)
        self.dialog.grab_set()
        self.dialog.resizable(True, True)
        self.dialog.minsize(780, 580)
        self.dialog.protocol("WM_DELETE_WINDOW", self._on_cancel)

        # Centre dialog relative to parent
        self.dialog.geometry(
            "+%d+%d"
            % (
                parent.winfo_rootx() + 60,
                parent.winfo_rooty() + 60,
            )
        )

        self._build_ui()
        self._load_initial_state()
        self.dialog.wait_window()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        main_frame = ttk.Frame(self.dialog, padding=12)
        main_frame.pack(fill="both", expand=True)

        notebook = ttk.Notebook(main_frame)
        notebook.pack(fill="both", expand=True)
        metadata_tab = ttk.Frame(notebook, padding=8)
        notebook.add(metadata_tab, text="Metadata")
        common_tab = ttk.Frame(notebook, padding=8)
        notebook.add(common_tab, text="Common")
        annotations_tab = ttk.Frame(notebook, padding=8)
        notebook.add(annotations_tab, text="MassQL annotations")

        # Default grouping tags ------------------------------------------------
        tags_frame = ttk.LabelFrame(
            metadata_tab, text="Default Grouping Tags", padding=8
        )
        tags_frame.pack(fill="x", expand=False, pady=(0, 10))

        ttk.Label(
            tags_frame,
            text="Comma-separated list applied to the grouping field when the app starts.",
        ).pack(anchor="w", pady=(0, 4))

        self.default_tags_var = tk.StringVar()
        tags_entry = ttk.Entry(tags_frame, textvariable=self.default_tags_var)
        tags_entry.pack(fill="x")

        # Metadata groups ------------------------------------------------------
        groups_frame = ttk.LabelFrame(metadata_tab, text="Metadata Groups", padding=8)
        groups_frame.pack(fill="both", expand=True)

        container = ttk.Frame(groups_frame)
        container.pack(fill="both", expand=True)

        # Left side: list of groups
        left_frame = ttk.Frame(container)
        left_frame.pack(side="left", fill="y", padx=(0, 8))

        self.group_listbox = tk.Listbox(left_frame, height=10, exportselection=False)
        self.group_listbox.pack(fill="y", expand=True)
        self.group_listbox.bind("<<ListboxSelect>>", self._on_group_selection)

        group_buttons = ttk.Frame(left_frame)
        group_buttons.pack(fill="x", pady=(6, 0))

        ttk.Button(group_buttons, text="Add", command=self._add_group).grid(
            row=0, column=0, padx=2
        )
        ttk.Button(group_buttons, text="Remove", command=self._remove_group).grid(
            row=0, column=1, padx=2
        )
        ttk.Button(group_buttons, text="Up", command=lambda: self._move_group(-1)).grid(
            row=0, column=2, padx=2
        )
        ttk.Button(
            group_buttons, text="Down", command=lambda: self._move_group(1)
        ).grid(row=0, column=3, padx=2)

        # Right side: group detail editor
        detail_frame = ttk.Frame(container)
        detail_frame.pack(side="left", fill="both", expand=True)

        name_frame = ttk.Frame(detail_frame)
        name_frame.pack(fill="x")

        ttk.Label(name_frame, text="Group Name:").pack(anchor="w")
        self.group_name_var = tk.StringVar()
        self.group_name_var.trace_add("write", self._on_group_name_change)
        self.group_name_entry = ttk.Entry(name_frame, textvariable=self.group_name_var)
        self.group_name_entry.pack(fill="x", pady=(0, 8))

        keys_frame = ttk.Frame(detail_frame)
        keys_frame.pack(fill="both", expand=True)

        ttk.Label(keys_frame, text="Keys in this group (order preserved):").pack(
            anchor="w"
        )

        self.keys_listbox = tk.Listbox(keys_frame, height=10, exportselection=False)
        self.keys_listbox.pack(fill="both", expand=True)

        key_controls = ttk.Frame(keys_frame)
        key_controls.pack(fill="x", pady=(6, 0))

        self.new_key_var = tk.StringVar()
        self._key_entry = ttk.Entry(
            key_controls, textvariable=self.new_key_var, width=20
        )
        self._key_entry.grid(row=0, column=0, padx=2)
        self._key_entry.bind("<KeyRelease>", self._on_key_entry_release)
        self._key_entry.bind("<Down>", lambda _event: self._focus_key_dropdown())
        self._key_entry.bind("<Escape>", lambda _event: self._hide_key_dropdown())
        self._suggest_targets["group"] = (
            self._key_entry,
            self.new_key_var,
            lambda: (
                None
                if self._active_group_index is None
                else set(self._groups[self._active_group_index]["keys"])
            ),
        )
        ttk.Button(key_controls, text="Add", command=self._add_key).grid(
            row=0, column=1, padx=2
        )
        ttk.Button(key_controls, text="Remove", command=self._remove_key).grid(
            row=0, column=2, padx=2
        )
        ttk.Button(key_controls, text="Up", command=lambda: self._move_key(-1)).grid(
            row=0, column=3, padx=2
        )
        ttk.Button(key_controls, text="Down", command=lambda: self._move_key(1)).grid(
            row=0, column=4, padx=2
        )

        self._build_common_tab(common_tab)
        self._build_annotations_tab(annotations_tab)

        # Buttons --------------------------------------------------------------
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill="x", pady=(12, 0))

        ttk.Button(button_frame, text="Cancel", command=self._on_cancel).pack(
            side="right", padx=(5, 0)
        )
        ttk.Button(button_frame, text="Save", command=self._on_save).pack(side="right")

        self._update_detail_state(False)

    # ------------------------------------------------------------------
    # Data initialisation and helpers
    # ------------------------------------------------------------------
    def _load_initial_state(self) -> None:
        tags = ", ".join(self.initial_config.get("default_grouping_tags", []))
        self.default_tags_var.set(tags)

        groups = self.initial_config.get("metadata_groups", [])
        if isinstance(groups, list):
            self._groups = [
                {
                    "name": str(group.get("name", "")).strip(),
                    "keys": list(group.get("keys", [])),
                }
                for group in groups
                if isinstance(group, dict)
            ]
        else:
            self._groups = []

        self._refresh_group_listbox()
        if self._groups:
            self.group_listbox.selection_set(0)
            self._on_group_selection()

        stored = self.initial_config.get("common_tags", {})
        self._common_keys = {
            tag: list(stored.get(tag, DEFAULT_COMMON_TAGS[tag]))
            for tag in COMMON_TAG_LABELS
        }
        self.common_tag_listbox.selection_set(0)
        self._on_common_tag_selection()

        tolerance = self.initial_config.get(
            "massql_annotation_tolerance", DEFAULT_MASSQL_TOLERANCE
        )
        self.annotation_tolerance_var.set(str(tolerance.get("value", 0.01)))
        self.annotation_tolerance_unit_var.set(tolerance.get("unit", "Da"))
        self._annotations = [
            dict(entry)
            for entry in self.initial_config.get("massql_annotations", [])
            if isinstance(entry, dict)
        ]
        self._refresh_annotation_listbox()
        if self._annotations:
            self.annotation_listbox.selection_set(0)
            self._on_annotation_selection()

    def _refresh_group_listbox(self) -> None:
        self.group_listbox.delete(0, tk.END)
        for group in self._groups:
            display_name = group["name"] or "(unnamed group)"
            self.group_listbox.insert(tk.END, display_name)

    def _update_detail_state(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        widgets = [
            self.group_name_entry,
            self.keys_listbox,
        ]
        for widget in widgets:
            widget.configure(state=state)

    # ------------------------------------------------------------------
    # Group operations
    # ------------------------------------------------------------------
    def _on_group_selection(self, event: Optional[tk.Event] = None) -> None:
        if not self.group_listbox.curselection():
            self._active_group_index = None
            self._update_detail_state(False)
            self.group_name_var.set("")
            self.keys_listbox.delete(0, tk.END)
            return

        self._active_group_index = int(self.group_listbox.curselection()[0])
        self._update_detail_state(True)

        active_group = self._groups[self._active_group_index]
        self.group_name_var.set(active_group["name"])

        self.keys_listbox.delete(0, tk.END)
        for key in active_group["keys"]:
            self.keys_listbox.insert(tk.END, key)

    def _add_group(self) -> None:
        new_index = len(self._groups) + 1
        proposed_name = f"Group {new_index}"

        self._groups.append({"name": proposed_name, "keys": []})
        self._refresh_group_listbox()
        last_index = len(self._groups) - 1
        self.group_listbox.selection_clear(0, tk.END)
        self.group_listbox.selection_set(last_index)
        self.group_listbox.see(last_index)
        self._on_group_selection()

    def _remove_group(self) -> None:
        if self._active_group_index is None:
            return
        del self._groups[self._active_group_index]
        self._refresh_group_listbox()
        if self._groups:
            new_index = min(self._active_group_index, len(self._groups) - 1)
            self.group_listbox.selection_set(new_index)
            self._on_group_selection()
        else:
            self.group_listbox.selection_clear(0, tk.END)
            self._on_group_selection()

    def _move_group(self, delta: int) -> None:
        if self._active_group_index is None:
            return
        new_index = self._active_group_index + delta
        if new_index < 0 or new_index >= len(self._groups):
            return
        self._groups[self._active_group_index], self._groups[new_index] = (
            self._groups[new_index],
            self._groups[self._active_group_index],
        )
        self._refresh_group_listbox()
        self.group_listbox.selection_set(new_index)
        self.group_listbox.see(new_index)
        self._active_group_index = new_index
        self._on_group_selection()

    def _on_group_name_change(self, *_: Any) -> None:
        if self._active_group_index is None:
            return
        name = self.group_name_var.get().strip()
        self._groups[self._active_group_index]["name"] = name
        self._refresh_group_listbox()
        self.group_listbox.selection_set(self._active_group_index)

    # ------------------------------------------------------------------
    # Key suggestion dropdown
    # ------------------------------------------------------------------
    def _on_key_entry_release(self, event: tk.Event, target: str = "group") -> None:
        """Update the key suggestions after the user types in a key entry."""
        if event.keysym in ("Escape", "Down", "Return"):
            return
        self._suggest_active = target
        self._refresh_key_suggestions()

    def _refresh_key_suggestions(self) -> None:
        """Show metadata keys containing the typed text (case-insensitive)."""
        _, variable, existing_keys = self._suggest_targets[self._suggest_active]
        search_text = variable.get().strip().lower()
        existing = existing_keys()
        if existing is None or not search_text:
            self._hide_key_dropdown()
            return

        matches = [
            key
            for key in self._available_keys
            if key not in existing and search_text in key.lower()
        ]
        if not matches:
            self._hide_key_dropdown()
            return
        self._show_key_dropdown(matches)

    def _show_key_dropdown(self, matches: List[str]) -> None:
        """Show the matching keys in a small popup directly below the key entry."""
        entry = self._suggest_targets[self._suggest_active][0]
        if self._key_dropdown is None or not self._key_dropdown.winfo_exists():
            dropdown = tk.Toplevel(self.dialog)
            dropdown.withdraw()
            dropdown.overrideredirect(True)
            dropdown.transient(self.dialog)
            listbox = tk.Listbox(
                dropdown, exportselection=False, borderwidth=1, relief="solid"
            )
            listbox.pack(fill="both", expand=True)
            listbox.bind("<ButtonRelease-1>", self._choose_key_suggestion)
            listbox.bind("<Return>", self._choose_key_suggestion)
            listbox.bind("<Escape>", lambda _event: self._return_focus_to_key_entry())
            self._key_dropdown = dropdown
            self._key_dropdown_list = listbox

        listbox = self._key_dropdown_list
        listbox.delete(0, tk.END)
        for key in matches:
            listbox.insert(tk.END, key)
        listbox.configure(height=min(len(matches), 8))

        dropdown = self._key_dropdown
        dropdown.update_idletasks()
        # Widen to the longest suggestion, but never narrower than the entry.
        font = tkfont.Font(font=listbox.cget("font"))
        longest = max((font.measure(key) for key in matches), default=0)
        width = max(entry.winfo_width(), longest + 2 * listbox.cget("borderwidth") + 12)
        x = entry.winfo_rootx()
        y = entry.winfo_rooty() + entry.winfo_height()
        dropdown.geometry(f"{width}x{dropdown.winfo_reqheight()}+{x}+{y}")
        dropdown.deiconify()
        dropdown.lift()

    def _hide_key_dropdown(self) -> None:
        """Hide the key suggestion popup, if it is open."""
        if self._key_dropdown is not None and self._key_dropdown.winfo_exists():
            self._key_dropdown.withdraw()

    def _focus_key_dropdown(self) -> None:
        """Move keyboard focus from the key entry into the open suggestion popup."""
        if self._key_dropdown is None or not self._key_dropdown.winfo_viewable():
            return
        self._key_dropdown_list.focus_set()
        self._key_dropdown_list.selection_clear(0, tk.END)
        self._key_dropdown_list.selection_set(0)
        self._key_dropdown_list.activate(0)

    def _return_focus_to_key_entry(self) -> None:
        """Close the suggestion popup and return focus to the key entry."""
        self._hide_key_dropdown()
        self._suggest_targets[self._suggest_active][0].focus_set()

    def _choose_key_suggestion(self, event: Optional[tk.Event] = None) -> str:
        """Copy the chosen key into the key entry and close the popup."""
        selection = self._key_dropdown_list.curselection()
        if selection:
            self._suggest_targets[self._suggest_active][1].set(
                self._key_dropdown_list.get(selection[0])
            )
            self._return_focus_to_key_entry()
        return "break"

    # ------------------------------------------------------------------
    # Key operations
    # ------------------------------------------------------------------
    def _add_key(self) -> None:
        if self._active_group_index is None:
            messagebox.showwarning(
                "No Group Selected", "Select a group before adding keys."
            )
            return

        key = self.new_key_var.get().strip()
        if not key:
            return

        active_group = self._groups[self._active_group_index]
        if key in active_group["keys"]:
            messagebox.showinfo("Duplicate Key", f"'{key}' is already in this group.")
            return

        active_group["keys"].append(key)
        self.keys_listbox.insert(tk.END, key)
        self.keys_listbox.selection_clear(0, tk.END)
        self.keys_listbox.selection_set(tk.END)
        self.new_key_var.set("")
        self._hide_key_dropdown()

    def _remove_key(self) -> None:
        if self._active_group_index is None:
            return
        selection = self.keys_listbox.curselection()
        if not selection:
            return
        index = int(selection[0])
        del self._groups[self._active_group_index]["keys"][index]
        self.keys_listbox.delete(index)

    def _move_key(self, delta: int) -> None:
        if self._active_group_index is None:
            return
        selection = self.keys_listbox.curselection()
        if not selection:
            return
        index = int(selection[0])
        new_index = index + delta
        keys = self._groups[self._active_group_index]["keys"]
        if new_index < 0 or new_index >= len(keys):
            return
        keys[index], keys[new_index] = keys[new_index], keys[index]
        self._on_group_selection()
        self.keys_listbox.selection_set(new_index)
        self.keys_listbox.see(new_index)

    # ------------------------------------------------------------------
    # Common tags tab
    # ------------------------------------------------------------------
    def _build_common_tab(self, tab: ttk.Frame) -> None:
        """Build the lists of common tags and the metadata keys assigned to them."""
        frame = ttk.LabelFrame(tab, text="Common Tags", padding=8)
        frame.pack(fill="both", expand=True)

        ttk.Label(
            frame,
            text=(
                "Choose which metadata fields hold the precursor m/z, formula, ion mode, "
                "adduct and name. The first field found in a spectrum is used."
            ),
            foreground="gray",
            wraplength=700,
            justify="left",
        ).pack(fill="x", pady=(0, 8))

        container = ttk.Frame(frame)
        container.pack(fill="both", expand=True)

        left = ttk.Frame(container)
        left.pack(side="left", fill="y", padx=(0, 8))
        self.common_tag_listbox = tk.Listbox(
            left, width=24, height=10, exportselection=False
        )
        for label in COMMON_TAG_LABELS.values():
            self.common_tag_listbox.insert(tk.END, label)
        self.common_tag_listbox.pack(fill="y", expand=True)
        self.common_tag_listbox.bind("<<ListboxSelect>>", self._on_common_tag_selection)

        right = ttk.Frame(container)
        right.pack(side="left", fill="both", expand=True)
        self.common_keys_label = ttk.Label(right, text="Metadata fields:")
        self.common_keys_label.pack(anchor="w")
        self.common_keys_listbox = tk.Listbox(right, height=10, exportselection=False)
        self.common_keys_listbox.pack(fill="both", expand=True)

        controls = ttk.Frame(right)
        controls.pack(fill="x", pady=(6, 0))
        self.common_new_key_var = tk.StringVar()
        entry = ttk.Entry(controls, textvariable=self.common_new_key_var, width=24)
        entry.grid(row=0, column=0, padx=2)
        entry.bind(
            "<KeyRelease>", lambda event: self._on_key_entry_release(event, "common")
        )
        entry.bind("<Down>", lambda _event: self._focus_key_dropdown())
        entry.bind("<Escape>", lambda _event: self._hide_key_dropdown())
        self._suggest_targets["common"] = (
            entry,
            self.common_new_key_var,
            lambda: (
                None
                if self._active_common_tag is None
                else set(self._common_keys[self._active_common_tag])
            ),
        )
        ttk.Button(controls, text="Add", command=self._add_common_key).grid(
            row=0, column=1, padx=2
        )
        ttk.Button(controls, text="Remove", command=self._remove_common_key).grid(
            row=0, column=2, padx=2
        )
        ttk.Button(controls, text="Up", command=lambda: self._move_common_key(-1)).grid(
            row=0, column=3, padx=2
        )
        ttk.Button(
            controls, text="Down", command=lambda: self._move_common_key(1)
        ).grid(row=0, column=4, padx=2)
        ttk.Button(
            controls, text="Reset to defaults", command=self._reset_common_keys
        ).grid(row=0, column=5, padx=(12, 2))

    def _on_common_tag_selection(self, event: Optional[tk.Event] = None) -> None:
        selection = self.common_tag_listbox.curselection()
        if not selection:
            return
        self._hide_key_dropdown()
        tag = list(COMMON_TAG_LABELS)[int(selection[0])]
        self._active_common_tag = tag
        self.common_keys_label.configure(
            text=f"Metadata fields for {COMMON_TAG_LABELS[tag]} (first found is used):"
        )
        self.common_keys_listbox.delete(0, tk.END)
        for key in self._common_keys[tag]:
            self.common_keys_listbox.insert(tk.END, key)

    def _add_common_key(self) -> None:
        tag = self._active_common_tag
        key = self.common_new_key_var.get().strip()
        if tag is None or not key:
            return
        if key in self._common_keys[tag]:
            messagebox.showinfo("Duplicate Key", f"'{key}' is already in this list.")
            return
        self._common_keys[tag].append(key)
        self.common_keys_listbox.insert(tk.END, key)
        self.common_keys_listbox.selection_clear(0, tk.END)
        self.common_keys_listbox.selection_set(tk.END)
        self.common_new_key_var.set("")
        self._hide_key_dropdown()

    def _remove_common_key(self) -> None:
        tag = self._active_common_tag
        selection = self.common_keys_listbox.curselection()
        if tag is None or not selection:
            return
        index = int(selection[0])
        del self._common_keys[tag][index]
        self.common_keys_listbox.delete(index)
        if self._common_keys[tag]:
            self.common_keys_listbox.selection_set(
                min(index, len(self._common_keys[tag]) - 1)
            )

    def _move_common_key(self, delta: int) -> None:
        tag = self._active_common_tag
        selection = self.common_keys_listbox.curselection()
        if tag is None or not selection:
            return
        index = int(selection[0])
        new_index = index + delta
        keys = self._common_keys[tag]
        if new_index < 0 or new_index >= len(keys):
            return
        keys[index], keys[new_index] = keys[new_index], keys[index]
        self._on_common_tag_selection()
        self.common_keys_listbox.selection_set(new_index)
        self.common_keys_listbox.see(new_index)

    def _reset_common_keys(self) -> None:
        tag = self._active_common_tag
        if tag is None:
            return
        self._common_keys[tag] = list(DEFAULT_COMMON_TAGS[tag])
        self._on_common_tag_selection()

    # ------------------------------------------------------------------
    # MassQL annotations tab
    # ------------------------------------------------------------------
    def _build_annotations_tab(self, tab: ttk.Frame) -> None:
        """Build the list of annotation queries and the editor for the selected one."""
        tolerance_frame = ttk.Frame(tab)
        tolerance_frame.pack(fill="x", pady=(0, 4))
        ttk.Label(tolerance_frame, text="Default tolerance:").pack(side="left")
        self.annotation_tolerance_var = tk.StringVar()
        ttk.Entry(
            tolerance_frame, textvariable=self.annotation_tolerance_var, width=8
        ).pack(side="left", padx=(4, 2))
        self.annotation_tolerance_unit_var = tk.StringVar(value="Da")
        ttk.Combobox(
            tolerance_frame,
            textvariable=self.annotation_tolerance_unit_var,
            values=("Da", "ppm"),
            state="readonly",
            width=5,
        ).pack(side="left")
        ttk.Label(
            tolerance_frame,
            text="(for queries without TOLERANCEMZ / TOLERANCEPPM)",
            foreground="gray",
        ).pack(side="left", padx=(8, 0))
        ttk.Button(
            tolerance_frame,
            text="MassQL help",
            command=lambda: show_massql_help(self.dialog),
        ).pack(side="right")

        ttk.Label(
            tab,
            text=(
                "Queries with a single MS2PROD, MS2NL or MS2DELTA condition are drawn "
                "in the MS/MS spectrum, e.g. MS2NL=formula(H2O) or MS2PROD=91.0542. "
                "Seed queries are drawn too: MS2PROD conditions of the form X, X+c "
                "or X-c connected by AND, e.g. MS2PROD=X AND MS2PROD=X-formula(H2O) "
                "AND MS2PROD=X-14.2343 (arrows lead from the seed X to each product)."
            ),
            foreground="gray",
            wraplength=700,
            justify="left",
        ).pack(fill="x", pady=(0, 8))

        container = ttk.Frame(tab)
        container.pack(fill="both", expand=True)

        left_frame = ttk.Frame(container)
        left_frame.pack(side="left", fill="y", padx=(0, 8))
        self.annotation_listbox = tk.Listbox(
            left_frame, width=30, exportselection=False
        )
        self.annotation_listbox.pack(fill="both", expand=True)
        self.annotation_listbox.bind("<<ListboxSelect>>", self._on_annotation_selection)

        buttons = ttk.Frame(left_frame)
        buttons.pack(fill="x", pady=(6, 0))
        ttk.Button(buttons, text="Add", command=self._add_annotation).grid(
            row=0, column=0, padx=2
        )
        ttk.Button(buttons, text="Remove", command=self._remove_annotation).grid(
            row=0, column=1, padx=2
        )
        ttk.Button(buttons, text="Up", command=lambda: self._move_annotation(-1)).grid(
            row=0, column=2, padx=2
        )
        ttk.Button(buttons, text="Down", command=lambda: self._move_annotation(1)).grid(
            row=0, column=3, padx=2
        )

        detail_frame = ttk.Frame(container)
        detail_frame.pack(side="left", fill="both", expand=True)

        ttk.Label(detail_frame, text="Name:").pack(anchor="w")
        self.annotation_name_var = tk.StringVar()
        self.annotation_name_var.trace_add("write", self._on_annotation_name_change)
        self.annotation_name_entry = ttk.Entry(
            detail_frame, textvariable=self.annotation_name_var
        )
        self.annotation_name_entry.pack(fill="x", pady=(0, 8))

        color_frame = ttk.Frame(detail_frame)
        color_frame.pack(fill="x", pady=(0, 8))
        ttk.Label(color_frame, text="Color:").pack(side="left")
        self.annotation_color_swatch = tk.Label(
            color_frame, width=4, relief="solid", borderwidth=1
        )
        self.annotation_color_swatch.pack(side="left", padx=6)
        self.annotation_color_button = ttk.Button(
            color_frame, text="Choose...", command=self._choose_annotation_color
        )
        self.annotation_color_button.pack(side="left")
        self.annotation_enabled_var = tk.BooleanVar(value=True)
        self.annotation_enabled_var.trace_add(
            "write", self._on_annotation_enabled_change
        )
        self.annotation_enabled_check = ttk.Checkbutton(
            color_frame, text="Enabled", variable=self.annotation_enabled_var
        )
        self.annotation_enabled_check.pack(side="left", padx=(16, 0))
        self.annotation_tree_var = tk.BooleanVar(value=False)
        self.annotation_tree_var.trace_add("write", self._on_annotation_tree_change)
        self.annotation_tree_check = ttk.Checkbutton(
            color_frame,
            text="Show presence in spectra tree",
            variable=self.annotation_tree_var,
        )
        self.annotation_tree_check.pack(side="left", padx=(16, 0))

        ttk.Label(detail_frame, text="MassQL query:").pack(anchor="w")
        text_frame = ttk.Frame(detail_frame)
        text_frame.pack(fill="both", expand=True)
        self.annotation_query_text = tk.Text(
            text_frame, wrap="word", height=10, undo=True
        )
        scrollbar = ttk.Scrollbar(
            text_frame, orient="vertical", command=self.annotation_query_text.yview
        )
        self.annotation_query_text.configure(yscrollcommand=scrollbar.set)
        self.annotation_query_text.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        for sequence in ("<KeyRelease>", "<<Paste>>", "<<Cut>>"):
            self.annotation_query_text.bind(
                sequence, lambda _e: self.dialog.after_idle(self._on_annotation_query)
            )

        self.annotation_status = ttk.Label(
            detail_frame, text="", wraplength=520, justify="left"
        )
        self.annotation_status.pack(fill="x", pady=(6, 0))

        self._update_annotation_detail_state(False)

    @staticmethod
    def _annotation_problem(query: str) -> Optional[str]:
        """Return why a query cannot be visualized, or None if it can."""
        if not query.strip():
            return "Enter a MassQL query."
        try:
            parse_annotation_query(query)
        except MassQLError as error:
            return str(error)
        return None

    def _refresh_annotation_listbox(self) -> None:
        """Rebuild the list; entries are drawn in their color and marked if unusable."""
        self.annotation_listbox.delete(0, tk.END)
        for index, entry in enumerate(self._annotations):
            check = "\u2611" if entry.get("enabled", True) else "\u2610"
            warning = " \u26a0" if self._annotation_problem(entry["query"]) else ""
            name = entry["name"] or "(unnamed)"
            self.annotation_listbox.insert(tk.END, f"{check} {name}{warning}")
            self.annotation_listbox.itemconfigure(index, foreground=entry["color"])
        if self._active_annotation_index is not None:
            self.annotation_listbox.selection_set(self._active_annotation_index)

    def _update_annotation_detail_state(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        self.annotation_name_entry.configure(state=state)
        self.annotation_color_button.configure(state=state)
        self.annotation_enabled_check.configure(state=state)
        self.annotation_tree_check.configure(state=state)
        self.annotation_query_text.configure(state=state)

    def _show_annotation_status(self, query: str) -> None:
        problem = self._annotation_problem(query)
        if problem is None:
            self.annotation_status.configure(
                text="The query can be visualized.", foreground="#1a7f37"
            )
        else:
            color = "gray" if not query.strip() else "#b42318"
            self.annotation_status.configure(text=problem, foreground=color)

    def _on_annotation_selection(self, event: Optional[tk.Event] = None) -> None:
        selection = self.annotation_listbox.curselection()
        self._loading_annotation = True
        try:
            self.annotation_query_text.configure(state="normal")
            self.annotation_query_text.delete("1.0", tk.END)
            if not selection:
                self._active_annotation_index = None
                self.annotation_name_var.set("")
                self.annotation_color_swatch.configure(bg=self.dialog.cget("bg"))
                self.annotation_status.configure(text="")
                self._update_annotation_detail_state(False)
                return

            self._active_annotation_index = int(selection[0])
            entry = self._annotations[self._active_annotation_index]
            self.annotation_name_var.set(entry["name"])
            self.annotation_enabled_var.set(entry.get("enabled", True))
            self.annotation_tree_var.set(entry.get("show_in_tree", False))
            self.annotation_color_swatch.configure(bg=entry["color"])
            self.annotation_query_text.insert("1.0", entry["query"])
            self._update_annotation_detail_state(True)
            self._show_annotation_status(entry["query"])
        finally:
            self._loading_annotation = False

    def _on_annotation_name_change(self, *_: Any) -> None:
        if self._loading_annotation or self._active_annotation_index is None:
            return
        self._annotations[self._active_annotation_index]["name"] = (
            self.annotation_name_var.get().strip()
        )
        self._refresh_annotation_listbox()

    def _on_annotation_enabled_change(self, *_: Any) -> None:
        if self._loading_annotation or self._active_annotation_index is None:
            return
        self._annotations[self._active_annotation_index]["enabled"] = bool(
            self.annotation_enabled_var.get()
        )
        self._refresh_annotation_listbox()

    def _on_annotation_tree_change(self, *_: Any) -> None:
        if self._loading_annotation or self._active_annotation_index is None:
            return
        self._annotations[self._active_annotation_index]["show_in_tree"] = bool(
            self.annotation_tree_var.get()
        )

    def _on_annotation_query(self) -> None:
        if self._active_annotation_index is None:
            return
        query = self.annotation_query_text.get("1.0", "end-1c")
        self._annotations[self._active_annotation_index]["query"] = query
        self._show_annotation_status(query)
        self._refresh_annotation_listbox()

    def _choose_annotation_color(self) -> None:
        if self._active_annotation_index is None:
            return
        entry = self._annotations[self._active_annotation_index]
        chosen = colorchooser.askcolor(
            color=entry["color"], parent=self.dialog, title="Annotation color"
        )[1]
        if not chosen:
            return
        entry["color"] = chosen.lower()
        self.annotation_color_swatch.configure(bg=entry["color"])
        self._refresh_annotation_listbox()

    def _select_annotation(self, index: Optional[int]) -> None:
        """Select an annotation (or none) and update the editor."""
        self.annotation_listbox.selection_clear(0, tk.END)
        if index is not None:
            self.annotation_listbox.selection_set(index)
            self.annotation_listbox.see(index)
        self._on_annotation_selection()

    def _add_annotation(self) -> None:
        count = len(self._annotations)
        self._annotations.append(
            {
                "name": f"Annotation {count + 1}",
                "query": "",
                "color": MASSQL_ANNOTATION_COLORS[
                    count % len(MASSQL_ANNOTATION_COLORS)
                ],
                "enabled": True,
                "show_in_tree": False,
            }
        )
        self._active_annotation_index = count
        self._refresh_annotation_listbox()
        self._select_annotation(count)
        self.annotation_query_text.focus_set()

    def _remove_annotation(self) -> None:
        index = self._active_annotation_index
        if index is None:
            return
        del self._annotations[index]
        self._active_annotation_index = None
        self._refresh_annotation_listbox()
        self._select_annotation(
            min(index, len(self._annotations) - 1) if self._annotations else None
        )

    def _move_annotation(self, delta: int) -> None:
        index = self._active_annotation_index
        if index is None:
            return
        new_index = index + delta
        if new_index < 0 or new_index >= len(self._annotations):
            return
        annotations = self._annotations
        annotations[index], annotations[new_index] = (
            annotations[new_index],
            annotations[index],
        )
        self._active_annotation_index = new_index
        self._refresh_annotation_listbox()
        self.annotation_listbox.see(new_index)

    def _collect_annotations(self) -> Optional[List[Dict[str, Any]]]:
        """Return the cleaned annotations, or None after showing an error."""
        cleaned = []
        for entry in self._annotations:
            name = entry["name"].strip()
            if not name:
                messagebox.showerror(
                    "Invalid MassQL annotation", "Each annotation must have a name."
                )
                return None
            cleaned.append(
                {
                    "name": name,
                    "query": entry["query"].strip(),
                    "color": entry["color"],
                    "enabled": bool(entry.get("enabled", True)),
                    "show_in_tree": bool(entry.get("show_in_tree", False)),
                }
            )
        return cleaned

    def _collect_tolerance(self) -> Optional[Dict[str, Any]]:
        """Return the default annotation tolerance, or None after showing an error."""
        text = self.annotation_tolerance_var.get().strip().replace(",", ".")
        try:
            value = float(text)
            if not math.isfinite(value) or value < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror(
                "Invalid tolerance",
                "The MassQL annotation tolerance must be a non-negative number.",
            )
            return None
        return {"value": value, "unit": self.annotation_tolerance_unit_var.get()}

    # ------------------------------------------------------------------
    # Dialog result handling
    # ------------------------------------------------------------------
    def _collect_result(self) -> Optional[Dict[str, Any]]:
        cleaned_groups: List[Dict[str, Any]] = []
        group_names = set()
        for group in self._groups:
            name = group.get("name", "").strip()
            keys = [
                str(key).strip() for key in group.get("keys", []) if str(key).strip()
            ]

            if not name:
                messagebox.showerror("Invalid Group", "Each group must have a name.")
                return None

            if name in group_names:
                messagebox.showerror(
                    "Duplicate Group",
                    f"There are multiple groups named '{name}'. Please use unique names.",
                )
                return None

            group_names.add(name)
            cleaned_groups.append({"name": name, "keys": keys})

        tags = [
            part.strip()
            for part in self.default_tags_var.get().split(",")
            if part.strip()
        ]

        annotations = self._collect_annotations()
        if annotations is None:
            return None
        annotation_tolerance = self._collect_tolerance()
        if annotation_tolerance is None:
            return None

        result = copy.deepcopy(self.initial_config)
        result["default_grouping_tags"] = tags
        result["metadata_groups"] = cleaned_groups
        result["massql_annotations"] = annotations
        result["massql_annotation_tolerance"] = annotation_tolerance
        result["common_tags"] = {
            tag: list(keys) for tag, keys in self._common_keys.items()
        }
        return result

    def _on_save(self) -> None:
        collected = self._collect_result()
        if collected is None:
            return
        self.result = collected
        self.dialog.destroy()

    def _on_cancel(self) -> None:
        self.dialog.destroy()
