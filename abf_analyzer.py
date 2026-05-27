#!/usr/bin/env python3
"""
abf_analyzer.py  –  ABF Electrophysiology Analyzer
====================================================
Double-click this file (or run with Python) to open the GUI.

Requirements:  pip install pyabf numpy scipy matplotlib
tkinter ships with Python; no extra install needed.
"""

from __future__ import annotations

import csv
import math
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk
from typing import Dict, List, Optional

import numpy as np
from scipy.ndimage import gaussian_filter1d

# ── matplotlib (TkAgg backend must be set before importing pyplot) ──────────
try:
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import (
        FigureCanvasTkAgg,
        NavigationToolbar2Tk,
    )
    from matplotlib.widgets import SpanSelector
    MATPLOTLIB_OK = True
except ImportError:
    MATPLOTLIB_OK = False

# ── pyabf ───────────────────────────────────────────────────────────────────
try:
    import pyabf
except ImportError:
    _root = tk.Tk()
    _root.withdraw()
    messagebox.showerror(
        "Missing package",
        "pyabf is not installed.\n\n"
        "Open a terminal and run:\n\n"
        "  pip install pyabf numpy scipy matplotlib",
    )
    sys.exit(1)


# ============================================================
# Signal processing
# ============================================================

def gaussian_sigma_from_cutoff(cutoff_hz: float, sampling_rate_hz: float) -> float:
    """Convert a -3 dB Gaussian cutoff frequency (Hz) to sigma in samples."""
    sigma_seconds = math.sqrt(math.log(2) / 2) / (math.pi * cutoff_hz)
    return sigma_seconds * sampling_rate_hz


def apply_gaussian_smooth(signal: np.ndarray, sigma_samples: float) -> np.ndarray:
    return gaussian_filter1d(signal.astype(float), sigma=sigma_samples)


# ============================================================
# Slope measurement
# ============================================================

def measure_slope(
    time_s: np.ndarray, signal: np.ndarray, t_start: float, t_end: float
) -> Dict:
    mask = (time_s >= t_start) & (time_s <= t_end)
    t_win, s_win = time_s[mask], signal[mask]

    if t_win.size < 2:
        return {"slope": float("nan"), "intercept": float("nan"),
                "r_squared": float("nan"), "n_points": int(t_win.size)}

    coeffs = np.polyfit(t_win, s_win, 1)
    slope, intercept = float(coeffs[0]), float(coeffs[1])
    fitted = np.polyval(coeffs, t_win)
    ss_res = float(np.sum((s_win - fitted) ** 2))
    ss_tot = float(np.sum((s_win - np.mean(s_win)) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    return {"slope": slope, "intercept": intercept,
            "r_squared": r_squared, "n_points": int(t_win.size)}


# ============================================================
# Core analysis
# ============================================================

def analyze_abf(
    abf_path: Path,
    t_start: float,
    t_end: float,
    channel: int = 0,
    cutoff_hz: float = 425.0,
    smooth: bool = True,
    log=None,
) -> List[Dict]:
    def emit(msg: str):
        if log:
            log(msg)

    abf = pyabf.ABF(abf_path)

    if channel >= abf.channelCount:
        raise ValueError(
            f"Channel {channel} does not exist "
            f"(file has {abf.channelCount} channel(s), 0-indexed)."
        )

    sr = abf.dataRate
    y_units = abf.adcUnits[channel]
    sigma = gaussian_sigma_from_cutoff(cutoff_hz, sr) if smooth else 0.0

    emit(f"File        : {abf_path.name}")
    emit(f"Sweeps      : {abf.sweepCount}")
    emit(f"Sample rate : {sr:,} Hz")
    emit(f"Channel     : {channel}  [{y_units}]")
    emit(
        f"Smoothing   : "
        + (f"{cutoff_hz:.0f} Hz Gaussian  (σ = {sigma:.2f} samples)" if smooth else "disabled")
    )
    emit(f"Slope window: {t_start:.4f} – {t_end:.4f} s")
    emit("-" * 60)

    results: List[Dict] = []
    for i in range(abf.sweepCount):
        abf.setSweep(i, channel=channel)
        time_s = abf.sweepX
        signal = abf.sweepY.copy()
        if smooth:
            signal = apply_gaussian_smooth(signal, sigma)

        stats = measure_slope(time_s, signal, t_start, t_end)
        results.append({
            "sweep": i + 1,
            "slope": stats["slope"],
            "intercept": stats["intercept"],
            "r_squared": stats["r_squared"],
            "n_points": stats["n_points"],
            "slope_units": f"{y_units}/s",
            "channel": channel,
            "t_start_s": t_start,
            "t_end_s": t_end,
        })

        sign = "+" if stats["slope"] >= 0 else ""
        emit(
            f"  Sweep {i+1:>3d} │ "
            f"slope = {sign}{stats['slope']:>12.4f} {y_units}/s │ "
            f"R² = {stats['r_squared']:.4f}"
        )

    emit("")
    return results


# ============================================================
# CSV export
# ============================================================

def save_csv(results: List[Dict], out_path: Path) -> None:
    if not results:
        return
    with out_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)


# ============================================================
# GUI
# ============================================================

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ABF Analyzer")
        self.resizable(True, True)
        self.minsize(760, 620)

        self._results: Optional[List[Dict]] = None
        self._abf_path: Optional[Path] = None
        self._abf: Optional[pyabf.ABF] = None

        # Viewer zoom persistence
        self._viewer_saved_xlim: Optional[tuple] = None
        self._viewer_saved_ylim: Optional[tuple] = None

        # Range-selection tool
        self._span_selector = None

        self._build_ui()

    # ──────────────────────────────────────────────────────────
    # Top-level layout
    # ──────────────────────────────────────────────────────────

    def _build_ui(self):
        # File selector (always visible)
        file_frame = ttk.LabelFrame(self, text="ABF File")
        file_frame.pack(fill="x", padx=12, pady=(12, 4))

        self._file_var = tk.StringVar(value="No file selected")
        ttk.Label(file_frame, textvariable=self._file_var, foreground="#555").pack(
            side="left", fill="x", expand=True, padx=8, pady=4
        )
        ttk.Button(file_frame, text="Browse…", command=self._browse_file).pack(
            side="right", padx=8, pady=4
        )

        # Notebook
        self._nb = ttk.Notebook(self)
        self._nb.pack(fill="both", expand=True, padx=12, pady=(4, 12))

        tab_analysis = ttk.Frame(self._nb)
        self._nb.add(tab_analysis, text="  Analysis  ")
        self._build_analysis_tab(tab_analysis)

        tab_viewer = ttk.Frame(self._nb)
        self._nb.add(tab_viewer, text="  Sweep Viewer  ")
        self._build_viewer_tab(tab_viewer)

    # ──────────────────────────────────────────────────────────
    # Analysis tab
    # ──────────────────────────────────────────────────────────

    def _build_analysis_tab(self, parent: ttk.Frame):
        # Parameters
        pf = ttk.LabelFrame(parent, text="Parameters")
        pf.pack(fill="x", padx=8, pady=(8, 4))
        pf.columnconfigure(1, weight=1)
        pf.columnconfigure(3, weight=1)

        # Slope window row
        ttk.Label(pf, text="Slope window:").grid(
            row=0, column=0, sticky="e", padx=(8, 2), pady=4)
        win_sub = ttk.Frame(pf)
        win_sub.grid(row=0, column=1, columnspan=3, sticky="ew", padx=(2, 8), pady=4)

        self._t_start = ttk.Entry(win_sub, width=8)
        self._t_start.insert(0, "23")
        self._t_start.pack(side="left")
        ttk.Label(win_sub, text=" to ").pack(side="left")
        self._t_end = ttk.Entry(win_sub, width=8)
        self._t_end.insert(0, "24")
        self._t_end.pack(side="left")
        self._units_var = tk.StringVar(value="ms")
        ttk.Radiobutton(win_sub, text="seconds", variable=self._units_var,
                        value="s").pack(side="left", padx=(10, 2))
        ttk.Radiobutton(win_sub, text="ms", variable=self._units_var,
                        value="ms").pack(side="left")

        # Channel + cutoff row
        ttk.Label(pf, text="Channel:").grid(
            row=1, column=0, sticky="e", padx=(8, 2), pady=4)
        self._channel = ttk.Spinbox(pf, from_=0, to=15, width=5)
        self._channel.set(0)
        self._channel.grid(row=1, column=1, sticky="w", padx=(2, 8), pady=4)

        ttk.Label(pf, text="Gaussian cutoff (Hz):").grid(
            row=1, column=2, sticky="e", padx=(8, 2), pady=4)
        self._cutoff = ttk.Entry(pf, width=8)
        self._cutoff.insert(0, "425")
        self._cutoff.grid(row=1, column=3, sticky="w", padx=(2, 8), pady=4)

        # Smooth toggle
        self._smooth_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(pf, text="Apply Gaussian smoothing",
                        variable=self._smooth_var).grid(
            row=2, column=0, columnspan=4, sticky="w", padx=8, pady=4)

        # Buttons
        bf = ttk.Frame(parent)
        bf.pack(fill="x", padx=8, pady=6)
        ttk.Button(bf, text="▶  Run Analysis", command=self._run).pack(
            side="left", padx=(0, 6))
        ttk.Button(bf, text="💾  Save CSV…", command=self._save_csv).pack(
            side="left", padx=(0, 6))
        ttk.Button(bf, text="🗑  Clear", command=self._clear_log).pack(side="right")

        # Results log
        lf = ttk.LabelFrame(parent, text="Results")
        lf.pack(fill="both", expand=True, padx=8, pady=(4, 8))
        self._log = scrolledtext.ScrolledText(
            lf, font=("Courier", 10), state="disabled",
            wrap="none", background="#1e1e1e", foreground="#d4d4d4",
        )
        self._log.pack(fill="both", expand=True, padx=4, pady=4)
        self._emit("Welcome to ABF Analyzer.\n"
                   "Select an .abf file, set your slope window, then click Run.")

    # ──────────────────────────────────────────────────────────
    # Sweep Viewer tab
    # ──────────────────────────────────────────────────────────

    def _build_viewer_tab(self, parent: ttk.Frame):
        if not MATPLOTLIB_OK:
            ttk.Label(
                parent,
                text="matplotlib is not installed.\n\nRun:  pip install matplotlib",
                font=("TkDefaultFont", 12),
                foreground="gray",
                justify="center",
            ).pack(expand=True)
            return

        # ── Controls bar ────────────────────────────────────────
        ctrl = ttk.Frame(parent)
        ctrl.pack(fill="x", padx=8, pady=(8, 2))

        # Sweep navigation
        ttk.Label(ctrl, text="Sweep:").pack(side="left")
        ttk.Button(ctrl, text="◀", width=2, command=self._viewer_prev).pack(
            side="left", padx=(2, 0))
        self._sweep_var = tk.IntVar(value=1)
        self._sweep_spin = ttk.Spinbox(
            ctrl, from_=1, to=1, width=4,
            textvariable=self._sweep_var, command=self._viewer_update,
        )
        self._sweep_spin.pack(side="left", padx=2)
        self._sweep_total_lbl = ttk.Label(ctrl, text="/ —")
        self._sweep_total_lbl.pack(side="left")
        ttk.Button(ctrl, text="▶", width=2, command=self._viewer_next).pack(
            side="left", padx=(0, 12))

        # Display toggles
        self._vw_raw_var    = tk.BooleanVar(value=True)
        self._vw_smooth_var = tk.BooleanVar(value=True)
        self._vw_window_var = tk.BooleanVar(value=True)
        self._vw_slope_var  = tk.BooleanVar(value=True)
        self._vw_all_var    = tk.BooleanVar(value=False)

        for text, var, cmd in (
            ("Raw",          self._vw_raw_var,    self._viewer_update),
            ("Smoothed",     self._vw_smooth_var, self._viewer_update),
            ("Slope window", self._vw_window_var, self._viewer_update),
            ("Fitted slope", self._vw_slope_var,  self._viewer_update),
            ("All sweeps",   self._vw_all_var,    self._viewer_toggle_all),
        ):
            ttk.Checkbutton(ctrl, text=text, variable=var,
                            command=cmd).pack(side="left", padx=4)

        ttk.Button(ctrl, text="⌂ Reset zoom", command=self._viewer_reset_zoom).pack(
            side="right", padx=(4, 0))
        ttk.Button(ctrl, text="🔄 Refresh", command=self._viewer_update).pack(
            side="right", padx=4)

        # Range selector toggle (on its own row so label has room)
        sel_row = ttk.Frame(parent)
        sel_row.pack(fill="x", padx=8, pady=(0, 2))

        self._select_mode_var = tk.BooleanVar(value=False)
        self._select_btn = ttk.Checkbutton(
            sel_row,
            text="📐  Select slope range  (click & drag on plot)",
            variable=self._select_mode_var,
            command=self._viewer_toggle_select_mode,
            style="Select.TCheckbutton",
        )
        self._select_btn.pack(side="left")
        self._select_hint = ttk.Label(
            sel_row, text="", foreground="#1a7abf", font=("TkDefaultFont", 9, "italic")
        )
        self._select_hint.pack(side="left", padx=(12, 0))

        # ── Matplotlib canvas ────────────────────────────────────
        canvas_frame = ttk.Frame(parent)
        canvas_frame.pack(fill="both", expand=True, padx=8, pady=(2, 4))

        self._fig = Figure(figsize=(9, 4.5), dpi=100)
        self._ax  = self._fig.add_subplot(111)

        self._canvas = FigureCanvasTkAgg(self._fig, master=canvas_frame)
        self._canvas.get_tk_widget().pack(fill="both", expand=True)

        toolbar_frame = ttk.Frame(canvas_frame)
        toolbar_frame.pack(fill="x")
        NavigationToolbar2Tk(self._canvas, toolbar_frame)

        # Placeholder
        self._ax.text(0.5, 0.5, "Select an ABF file to begin",
                      ha="center", va="center", transform=self._ax.transAxes,
                      fontsize=14, color="gray")
        self._ax.set_axis_off()
        self._canvas.draw()

    # ──────────────────────────────────────────────────────────
    # Viewer logic
    # ──────────────────────────────────────────────────────────

    def _viewer_prev(self):
        v = self._sweep_var.get()
        if v > 1:
            self._sweep_var.set(v - 1)
            self._viewer_update()

    def _viewer_next(self):
        if self._abf is None:
            return
        v = self._sweep_var.get()
        if v < self._abf.sweepCount:
            self._sweep_var.set(v + 1)
            self._viewer_update()

    def _viewer_load_file(self):
        """Reset viewer controls after a new file is loaded."""
        if not MATPLOTLIB_OK or self._abf is None:
            return
        n = self._abf.sweepCount
        self._sweep_spin.config(to=n)
        self._sweep_var.set(1)
        self._sweep_total_lbl.config(text=f"/ {n}")
        # Always auto-scale when a new file is opened
        self._viewer_saved_xlim = None
        self._viewer_saved_ylim = None
        self._viewer_update()

    def _viewer_toggle_all(self):
        """Toggle 'all sweeps' mode and reset zoom (scale changes significantly)."""
        self._viewer_saved_xlim = None
        self._viewer_saved_ylim = None
        self._viewer_update()

    def _viewer_reset_zoom(self):
        """Clear saved zoom and redraw at full auto-scale."""
        self._viewer_saved_xlim = None
        self._viewer_saved_ylim = None
        self._viewer_update()

    def _viewer_toggle_select_mode(self):
        """Enable or disable the interactive range-selection tool."""
        if self._select_mode_var.get():
            self._select_hint.config(text="Drag on the plot to set the slope window")
            self._rebuild_span_selector()
        else:
            self._select_hint.config(text="")
            if self._span_selector is not None:
                self._span_selector.set_active(False)
                self._span_selector = None

    def _rebuild_span_selector(self):
        """Create (or recreate) the SpanSelector on the current axes."""
        if self._span_selector is not None:
            try:
                self._span_selector.set_active(False)
            except Exception:
                pass
            self._span_selector = None

        # Support both old (rectprops) and new (props) matplotlib API
        kwargs = dict(
            onselect=self._on_span_select,
            direction="horizontal",
            useblit=True,
        )
        try:
            self._span_selector = SpanSelector(
                self._ax, **kwargs,
                props=dict(facecolor="steelblue", alpha=0.35, linewidth=1.5,
                           edgecolor="steelblue"),
            )
        except TypeError:
            self._span_selector = SpanSelector(
                self._ax, **kwargs,
                rectprops=dict(facecolor="steelblue", alpha=0.35),
            )

    def _on_span_select(self, xmin: float, xmax: float):
        """Callback fired when the user finishes dragging a range on the plot."""
        if xmax - xmin < 0.001:   # ignore accidental single clicks
            return

        # Plot x-axis is always in ms; convert to whatever unit is selected
        if self._units_var.get() == "ms":
            val_start, val_end = xmin, xmax
            fmt = ".3f"
        else:
            val_start, val_end = xmin / 1000.0, xmax / 1000.0
            fmt = ".5f"

        self._t_start.delete(0, "end")
        self._t_start.insert(0, f"{val_start:{fmt}}")
        self._t_end.delete(0, "end")
        self._t_end.insert(0, f"{val_end:{fmt}}")

        # Update the slope-window shading without discarding zoom
        self._viewer_update()
        # Recreate selector (cla() in _viewer_update clears axes artists)
        if self._select_mode_var.get():
            self._rebuild_span_selector()

    def _viewer_update(self, *_):
        """Redraw the embedded sweep plot."""
        if not MATPLOTLIB_OK or self._abf is None:
            return

        # Parse shared params — silently fall back on bad values
        try:
            t_start, t_end, channel, cutoff = self._parse_params()
            window_ok = True
        except ValueError:
            t_start = t_end = 0.0
            channel, cutoff = 0, 425.0
            window_ok = False

        smooth = self._smooth_var.get()
        sr     = self._abf.dataRate
        sigma  = gaussian_sigma_from_cutoff(cutoff, sr) if smooth else 0.0

        try:
            y_units = self._abf.adcUnits[channel]
        except (IndexError, AttributeError):
            y_units = "?"

        # Save current zoom before clearing (only if the axes already have data)
        if self._ax.has_data():
            self._viewer_saved_xlim = self._ax.get_xlim()
            self._viewer_saved_ylim = self._ax.get_ylim()

        self._ax.cla()

        show_all     = self._vw_all_var.get()
        sweep_count  = self._abf.sweepCount
        sweep_indices = range(sweep_count) if show_all else [self._sweep_var.get() - 1]

        # Build colour palette
        if show_all and sweep_count > 1:
            palette = plt.cm.viridis(np.linspace(0.1, 0.9, sweep_count))
        else:
            palette = {i: "#2b7bba" for i in range(sweep_count)}

        for idx in sweep_indices:
            color = palette[idx] if show_all else "#2b7bba"
            sweep_label = f"Sweep {idx + 1}" if (show_all and sweep_count <= 12) else None

            self._abf.setSweep(idx, channel=channel)
            time_ms = self._abf.sweepX * 1000          # display in ms
            raw     = self._abf.sweepY.copy()
            display = apply_gaussian_smooth(raw, sigma) if smooth else raw

            # Raw trace (faint, only when smoothing is on)
            if self._vw_raw_var.get() and smooth:
                self._ax.plot(time_ms, raw, color="lightgray",
                              lw=0.5, alpha=0.6, zorder=1)

            # Main trace (smoothed or raw)
            if self._vw_smooth_var.get():
                self._ax.plot(time_ms, display, color=color, lw=1.3,
                              zorder=2, label=sweep_label)

            # Fitted slope (single-sweep mode only, requires analysis to have run)
            if (
                not show_all
                and self._vw_slope_var.get()
                and window_ok
                and self._results
                and idx < len(self._results)
            ):
                r = self._results[idx]
                if not math.isnan(r["slope"]):
                    t_fit = np.array([t_start, t_end])
                    y_fit = r["slope"] * t_fit + r["intercept"]
                    self._ax.plot(
                        t_fit * 1000, y_fit,
                        color="crimson", lw=2.2, zorder=4,
                        label=f"slope = {r['slope']:.3f} {y_units}/s  (R²={r['r_squared']:.3f})",
                    )

        # Slope window shading
        if self._vw_window_var.get() and window_ok:
            self._ax.axvspan(t_start * 1000, t_end * 1000,
                             color="gold", alpha=0.25, zorder=0,
                             label=f"window  {t_start*1000:.1f}–{t_end*1000:.1f} ms")

        # Labels & legend
        if show_all:
            title = f"All {sweep_count} sweeps  –  {self._abf_path.name}"
        else:
            title = (
                f"Sweep {self._sweep_var.get()} / {sweep_count}"
                f"  –  {self._abf_path.name}"
            )
        self._ax.set_title(title, fontsize=10)
        self._ax.set_xlabel("Time (ms)")
        self._ax.set_ylabel(y_units)

        handles, labels = self._ax.get_legend_handles_labels()
        if labels:
            self._ax.legend(fontsize=8, loc="upper right")

        self._fig.tight_layout(pad=1.5)

        # Restore zoom if one was saved (sweep navigation, toggle overlays, etc.)
        if self._viewer_saved_xlim is not None:
            self._ax.set_xlim(self._viewer_saved_xlim)
            self._ax.set_ylim(self._viewer_saved_ylim)

        self._canvas.draw()

    # ──────────────────────────────────────────────────────────
    # Shared helpers
    # ──────────────────────────────────────────────────────────

    def _emit(self, text: str):
        self._log.config(state="normal")
        self._log.insert("end", text + "\n")
        self._log.see("end")
        self._log.config(state="disabled")

    def _clear_log(self):
        self._log.config(state="normal")
        self._log.delete("1.0", "end")
        self._log.config(state="disabled")

    def _browse_file(self):
        path = filedialog.askopenfilename(
            title="Select ABF file",
            filetypes=[("ABF files", "*.abf"), ("All files", "*.*")],
        )
        if not path:
            return
        self._abf_path = Path(path)
        self._file_var.set(str(self._abf_path))
        try:
            self._abf = pyabf.ABF(self._abf_path)
        except Exception as exc:
            messagebox.showerror("Failed to load ABF", str(exc))
            self._abf = None
            return
        self._viewer_load_file()

    def _parse_params(self):
        try:
            t_start = float(self._t_start.get())
            t_end   = float(self._t_end.get())
        except ValueError:
            raise ValueError("Slope window start/end must be numbers.")

        if self._units_var.get() == "ms":
            t_start /= 1000.0
            t_end   /= 1000.0

        if t_start >= t_end:
            raise ValueError("Slope window start must be less than end.")

        try:
            channel = int(self._channel.get())
        except ValueError:
            raise ValueError("Channel must be an integer.")

        try:
            cutoff = float(self._cutoff.get())
            if cutoff <= 0:
                raise ValueError()
        except ValueError:
            raise ValueError("Gaussian cutoff must be a positive number.")

        return t_start, t_end, channel, cutoff

    def _run(self):
        if not self._abf_path:
            messagebox.showwarning("No file", "Please select an .abf file first.")
            return
        try:
            t_start, t_end, channel, cutoff = self._parse_params()
        except ValueError as exc:
            messagebox.showerror("Invalid input", str(exc))
            return

        self._clear_log()
        try:
            self._results = analyze_abf(
                abf_path=self._abf_path,
                t_start=t_start,
                t_end=t_end,
                channel=channel,
                cutoff_hz=cutoff,
                smooth=self._smooth_var.get(),
                log=self._emit,
            )
            self._emit(f"✓ Done — {len(self._results)} sweep(s) analyzed.")
            # Refresh viewer so fitted slope lines appear
            self._viewer_update()
        except Exception as exc:
            messagebox.showerror("Analysis error", str(exc))

    def _save_csv(self):
        if not self._results:
            messagebox.showinfo("No results", "Run an analysis first.")
            return
        out = filedialog.asksaveasfilename(
            title="Save results as CSV",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if out:
            save_csv(self._results, Path(out))
            self._emit(f"Results saved → {out}")
            messagebox.showinfo("Saved", f"Results saved to:\n{out}")


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    app = App()
    app.mainloop()
