#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════╗
║          ECG Moni — Advanced Python Analysis Client                 ║
║          CuraQueens Team                                            ║
╚══════════════════════════════════════════════════════════════════════╝

Standalone Python client for the ECG Moni ESP32 project.
Connects via WebSocket, performs advanced ECG signal processing,
and generates PDF reports and CSV exports.

The ESP32 project works INDEPENDENTLY of this script.
This script is an optional enhancement for desktop-level analysis.

DEPENDENCIES (install once):
    pip install websocket-client numpy scipy matplotlib fpdf2 rich

USAGE:
    python ecg_analysis.py                     # Live monitor mode
    python ecg_analysis.py --host 192.168.4.1  # Custom ESP32 IP
    python ecg_analysis.py --demo              # Demo with simulated ECG
    python ecg_analysis.py --report            # Generate PDF report from last session
    python ecg_analysis.py --plot-file data.csv  # Analyse saved CSV
"""

import argparse
import csv
import json
import math
import os
import sys
import threading
import time
from collections import deque
from datetime import datetime

# ── Dependency Check ───────────────────────────────────────────────────
MISSING = []
try:
    import numpy as np
except ImportError:
    MISSING.append("numpy")

try:
    from scipy import signal as sp_signal
    from scipy.stats import linregress
except ImportError:
    MISSING.append("scipy")

try:
    import matplotlib
    matplotlib.use("TkAgg")          # fallback: "Qt5Agg" or "Agg"
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import FancyBboxPatch
except ImportError:
    MISSING.append("matplotlib")

try:
    import websocket
except ImportError:
    MISSING.append("websocket-client")

try:
    from fpdf import FPDF
    HAS_FPDF = True
except ImportError:
    HAS_FPDF = False
    # PDF generation will be skipped but rest of script works

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.live import Live
    from rich.text import Text
    HAS_RICH = True
    console = Console()
except ImportError:
    HAS_RICH = False
    class _FallbackConsole:
        def print(self, *a, **kw): print(*[str(x) for x in a])
        def rule(self, *a, **kw): print("─" * 60)
    console = _FallbackConsole()

if MISSING:
    print(f"\n[ERROR] Missing packages: {', '.join(MISSING)}")
    print(f"Install: pip install {' '.join(MISSING)}\n")
    sys.exit(1)

# ═══════════════════════════════════════════════════════════════════════
#  CONSTANTS & CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════
SAMPLE_RATE   = 250          # Hz — must match ESP32 firmware
ADC_MAX       = 4095
ADC_MID       = 2048
WS_PORT       = 81
RING_SECONDS  = 30           # seconds of data to keep in RAM
RING_SIZE     = SAMPLE_RATE * RING_SECONDS  # 7500 samples

# Pan-Tompkins QRS detector parameters
PAN_TOMP_LOW_HZ   = 5.0
PAN_TOMP_HIGH_HZ  = 15.0
PAN_TOMP_WIN_MS   = 150
PAN_TOMP_REFR_MS  = 200

# ═══════════════════════════════════════════════════════════════════════
#  GLOBAL STATE
# ═══════════════════════════════════════════════════════════════════════
ecg_buffer    = deque(maxlen=RING_SIZE)
rr_buffer     = deque(maxlen=200)   # R-R intervals in ms
bpm_buffer    = deque(maxlen=100)
raw_log       = []                  # full session log for export
lead_off      = False
connected     = False
session_start = datetime.now()
lock          = threading.Lock()

# ═══════════════════════════════════════════════════════════════════════
#  ECG SIGNAL PROCESSING
# ═══════════════════════════════════════════════════════════════════════

def bandpass_filter(data: np.ndarray, fs: float, lo: float, hi: float) -> np.ndarray:
    """4th-order Butterworth bandpass filter."""
    nyq = fs / 2.0
    b, a = sp_signal.butter(4, [lo / nyq, hi / nyq], btype='band')
    return sp_signal.filtfilt(b, a, data)


def notch_filter(data: np.ndarray, fs: float, freq: float = 50.0) -> np.ndarray:
    """Notch filter to remove power-line interference (50 Hz / 60 Hz)."""
    b, a = sp_signal.iirnotch(freq / (fs / 2), Q=30)
    return sp_signal.filtfilt(b, a, data)


def pan_tompkins_qrs(ecg: np.ndarray, fs: float = 250.0):
    """
    Simplified Pan-Tompkins QRS detector.
    Returns array of R-peak sample indices.
    """
    if len(ecg) < int(fs * 0.8):
        return np.array([], dtype=int)

    # 1. Bandpass filter
    filtered = bandpass_filter(ecg, fs, PAN_TOMP_LOW_HZ, PAN_TOMP_HIGH_HZ)

    # 2. Derivative
    diff = np.diff(filtered)

    # 3. Square
    squared = diff ** 2

    # 4. Moving window integration (150 ms window)
    win = int(PAN_TOMP_WIN_MS * fs / 1000)
    integrated = np.convolve(squared, np.ones(win) / win, mode='same')

    # 5. Thresholding (adaptive)
    threshold = 0.5 * np.mean(integrated) + 0.2 * np.max(integrated)
    refractory = int(PAN_TOMP_REFR_MS * fs / 1000)

    peaks = []
    i = 0
    while i < len(integrated):
        if integrated[i] > threshold:
            # Find local maximum in refractory window
            end = min(i + refractory, len(integrated))
            local_max = i + np.argmax(integrated[i:end])
            # Map back to filtered signal for exact R-peak
            search_start = max(0, local_max - win // 2)
            search_end   = min(len(filtered), local_max + win // 2)
            r_peak = search_start + np.argmax(np.abs(filtered[search_start:search_end]))
            peaks.append(r_peak)
            i = local_max + refractory
        else:
            i += 1

    return np.array(peaks, dtype=int)


def compute_rr_intervals(peaks: np.ndarray, fs: float = 250.0) -> np.ndarray:
    """Convert sample indices to R-R intervals in milliseconds."""
    if len(peaks) < 2:
        return np.array([])
    return np.diff(peaks) / fs * 1000.0


def compute_hrv_metrics(rr_ms: np.ndarray) -> dict:
    """
    Compute standard HRV metrics from R-R intervals.
    SDNN, RMSSD, pNN50, mean HR, HR range.
    """
    if len(rr_ms) < 3:
        return {}

    hr_vals = 60000.0 / rr_ms
    sdnn    = float(np.std(rr_ms, ddof=1))
    rmssd   = float(np.sqrt(np.mean(np.diff(rr_ms) ** 2)))
    nn50    = np.sum(np.abs(np.diff(rr_ms)) > 50)
    pnn50   = float(nn50 / (len(rr_ms) - 1) * 100)
    mean_hr = float(np.mean(hr_vals))
    hr_min  = float(np.min(hr_vals))
    hr_max  = float(np.max(hr_vals))

    return {
        "sdnn_ms":  round(sdnn, 2),
        "rmssd_ms": round(rmssd, 2),
        "pnn50_pct": round(pnn50, 2),
        "mean_hr":  round(mean_hr, 1),
        "hr_min":   round(hr_min, 1),
        "hr_max":   round(hr_max, 1),
        "n_beats":  len(rr_ms) + 1,
    }


def classify_rhythm(rr_ms: np.ndarray, mean_hr: float) -> dict:
    """
    Rule-based rhythm classifier.
    Returns a dict with rhythm name, severity, and description.
    """
    if len(rr_ms) < 4:
        return {"name": "Insufficient data", "severity": "info",
                "desc": "Collect more beats for rhythm classification."}

    cv = float(np.std(rr_ms) / np.mean(rr_ms)) * 100  # coefficient of variation

    # Heart rate classification
    if mean_hr < 40:
        hr_class = ("Severe Bradycardia", "critical",
                    f"HR {mean_hr:.0f} BPM is critically low. Immediate evaluation required.")
    elif mean_hr < 60:
        hr_class = ("Bradycardia", "warning",
                    f"HR {mean_hr:.0f} BPM is below normal. May be physiologic in athletes.")
    elif mean_hr > 150:
        hr_class = ("Severe Tachycardia", "critical",
                    f"HR {mean_hr:.0f} BPM is critically elevated. Possible arrhythmia.")
    elif mean_hr > 100:
        hr_class = ("Tachycardia", "warning",
                    f"HR {mean_hr:.0f} BPM exceeds normal. Check for stress, fever, or arrhythmia.")
    else:
        hr_class = ("Normal Sinus Rate", "normal",
                    f"HR {mean_hr:.0f} BPM is within normal sinus range (60–100 BPM).")

    # Rhythm regularity
    if cv > 20:
        rhythm_class = ("Irregular Rhythm", "critical",
                        f"High R-R variability (CV={cv:.1f}%). Possible arrhythmia. Correlate clinically.")
    elif cv > 10:
        rhythm_class = ("Mildly Irregular", "warning",
                        f"Moderate variability (CV={cv:.1f}%). May be respiratory sinus arrhythmia.")
    else:
        rhythm_class = ("Regular Rhythm", "normal",
                        f"R-R intervals are consistent (CV={cv:.1f}%). Sinus rhythm pattern.")

    return {
        "hr_class":    hr_class[0],
        "hr_severity": hr_class[1],
        "hr_desc":     hr_class[2],
        "rhythm":      rhythm_class[0],
        "rhythm_sev":  rhythm_class[1],
        "rhythm_desc": rhythm_class[2],
        "cv_pct":      round(cv, 2),
    }


def baseline_wander_index(ecg: np.ndarray, fs: float = 250.0) -> float:
    """Estimate baseline wander as ratio of low-freq to total power."""
    f, psd = sp_signal.welch(ecg, fs=fs, nperseg=min(len(ecg), 512))
    baseline_power = np.sum(psd[f < 0.5])
    total_power    = np.sum(psd)
    return float(baseline_power / total_power) if total_power > 0 else 0.0


def snr_estimate(ecg: np.ndarray, fs: float = 250.0) -> float:
    """Rough SNR estimate using signal vs. out-of-band noise power."""
    f, psd = sp_signal.welch(ecg, fs=fs, nperseg=min(len(ecg), 512))
    sig  = np.sum(psd[(f >= 0.5) & (f <= 40)])
    noise = np.sum(psd[f > 70]) + 1e-10
    snr_db = 10 * math.log10(sig / noise) if sig > 0 else 0
    return round(snr_db, 1)


# ═══════════════════════════════════════════════════════════════════════
#  DEMO ECG GENERATOR (Pacemaker-like waveform)
# ═══════════════════════════════════════════════════════════════════════

def generate_demo_ecg(n_samples: int, fs: float = 250.0, hr: float = 72.0) -> np.ndarray:
    """Generate a synthetic ECG waveform for demo / testing."""
    t   = np.arange(n_samples) / fs
    rr  = 60.0 / hr
    out = np.zeros(n_samples)

    def gaussian(t, mu, sigma, amp):
        return amp * np.exp(-((t - mu) ** 2) / (2 * sigma ** 2))

    beat_t = np.arange(0, rr, 1.0 / fs)
    # P wave
    p_wave = gaussian(beat_t, 0.15, 0.025, 0.15)
    # QRS complex
    q_wave = gaussian(beat_t, 0.30, 0.010, -0.10)
    r_wave = gaussian(beat_t, 0.32, 0.010, 1.00)
    s_wave = gaussian(beat_t, 0.34, 0.010, -0.15)
    # T wave
    t_wave = gaussian(beat_t, 0.50, 0.040, 0.25)
    beat   = p_wave + q_wave + r_wave + s_wave + t_wave

    # Tile beats
    n_beats = int(np.ceil(n_samples / len(beat_t)))
    tiled   = np.tile(beat, n_beats)[:n_samples]

    # Scale to ADC range with realistic offset
    scaled = (tiled / 1.2 * 800) + ADC_MID
    # Add realistic noise
    noise  = np.random.normal(0, 15, n_samples)
    # Add 50Hz powerline noise (small)
    pl     = 8 * np.sin(2 * np.pi * 50 * t)
    # Baseline wander
    bw     = 40 * np.sin(2 * np.pi * 0.2 * t)
    return np.clip(scaled + noise + pl + bw, 0, ADC_MAX)


# ═══════════════════════════════════════════════════════════════════════
#  WEBSOCKET CLIENT
# ═══════════════════════════════════════════════════════════════════════

class ECGWebSocketClient:
    def __init__(self, host: str):
        self.host = host
        self.url  = f"ws://{host}:{WS_PORT}/"
        self.ws   = None
        self._running = False

    def on_message(self, ws, message):
        global lead_off
        try:
            data = json.loads(message)
            if "samples" in data:
                with lock:
                    for s in data["samples"]:
                        ecg_buffer.append(float(s))
                        raw_log.append({"ts": data.get("ts", 0), "val": s})
            if "leadOff" in data:
                lead_off = data["leadOff"]
        except Exception as e:
            pass  # ignore malformed packets

    def on_open(self, ws):
        global connected
        connected = True
        console.print(f"[bold green]✓ Connected to ESP32 at {self.host}[/bold green]"
                      if HAS_RICH else f"Connected to {self.host}")

    def on_close(self, ws, code, msg):
        global connected
        connected = False
        console.print("[yellow]⚠ Disconnected. Reconnecting in 3s...[/yellow]"
                      if HAS_RICH else "Disconnected. Reconnecting...")
        time.sleep(3)
        self.start()

    def on_error(self, ws, error):
        console.print(f"[red]WS Error: {error}[/red]" if HAS_RICH else f"WS Error: {error}")

    def start(self):
        self._running = True
        self.ws = websocket.WebSocketApp(
            self.url,
            on_open    = self.on_open,
            on_message = self.on_message,
            on_close   = self.on_close,
            on_error   = self.on_error,
        )
        t = threading.Thread(target=self.ws.run_forever, daemon=True)
        t.start()

    def stop(self):
        self._running = False
        if self.ws:
            self.ws.close()


# ═══════════════════════════════════════════════════════════════════════
#  CSV EXPORT
# ═══════════════════════════════════════════════════════════════════════

def export_csv(filename: str = None) -> str:
    if filename is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"ecg_session_{ts}.csv"
    with lock:
        data_snap = list(raw_log)
    with open(filename, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["ts", "val"])
        writer.writeheader()
        writer.writerows(data_snap)
    console.print(f"[green]✓ CSV saved: {filename}[/green]" if HAS_RICH else f"CSV saved: {filename}")
    return filename


# ═══════════════════════════════════════════════════════════════════════
#  PDF REPORT GENERATOR
# ═══════════════════════════════════════════════════════════════════════

def generate_pdf_report(ecg_data: np.ndarray, metrics: dict, rhythm: dict,
                        peaks: np.ndarray, filename: str = None) -> str:
    if not HAS_FPDF:
        console.print("[yellow]fpdf2 not installed — skipping PDF.[/yellow]" if HAS_RICH
                      else "fpdf2 not installed — skipping PDF.")
        return ""

    if filename is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"ecg_report_{ts}.pdf"

    # Generate ECG plot image for PDF
    plot_path = filename.replace(".pdf", "_plot.png")
    _save_ecg_plot(ecg_data, peaks, plot_path)

    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # Header
    pdf.set_fill_color(10, 20, 40)
    pdf.rect(0, 0, 210, 30, style='F')
    pdf.set_text_color(0, 220, 130)
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_xy(10, 8)
    pdf.cell(0, 10, "ECG MONI — Clinical Report", align="L")
    pdf.set_text_color(80, 120, 160)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_xy(10, 20)
    pdf.cell(0, 6, f"CuraQueens Team  |  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  Session: {session_start.strftime('%Y-%m-%d %H:%M')}", align="L")

    pdf.set_text_color(0, 0, 0)
    pdf.ln(15)

    # Patient/session section
    pdf.set_fill_color(240, 245, 255)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "SESSION INFORMATION", ln=True, fill=True)
    pdf.set_font("Helvetica", "", 9)
    duration_s = (datetime.now() - session_start).total_seconds()
    info_rows = [
        ("Session Start", session_start.strftime("%Y-%m-%d %H:%M:%S")),
        ("Duration",      f"{duration_s:.0f} seconds ({duration_s/60:.1f} min)"),
        ("Sample Rate",   f"{SAMPLE_RATE} Hz"),
        ("ADC Resolution","12-bit (0–4095)"),
        ("Device",        "ESP32 + AD8232 ECG Front-End"),
        ("Firmware",      "ECG Moni v1.0 — CuraQueens"),
    ]
    for k, v in info_rows:
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(55, 6, k + ":", border=0)
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(0, 6, v, ln=True)
    pdf.ln(4)

    # ECG Plot image
    if os.path.exists(plot_path):
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_fill_color(240, 245, 255)
        pdf.cell(0, 7, "ECG TRACE (10-second sample)", ln=True, fill=True)
        pdf.image(plot_path, x=10, w=190)
        pdf.ln(4)

    # HRV Metrics table
    pdf.set_fill_color(240, 245, 255)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "HRV METRICS", ln=True, fill=True)
    if metrics:
        metric_rows = [
            ("Mean Heart Rate",  f"{metrics.get('mean_hr','--')} BPM",    "Normal: 60–100 BPM"),
            ("HR Range",         f"{metrics.get('hr_min','--')} – {metrics.get('hr_max','--')} BPM", ""),
            ("Total Beats",      str(metrics.get('n_beats','--')),          ""),
            ("SDNN",             f"{metrics.get('sdnn_ms','--')} ms",       "Normal: >50 ms"),
            ("RMSSD",            f"{metrics.get('rmssd_ms','--')} ms",      "Normal: 20–65 ms"),
            ("pNN50",            f"{metrics.get('pnn50_pct','--')} %",      "Normal: >3%"),
        ]
        col_widths = [65, 60, 65]
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_fill_color(220, 230, 255)
        for header, cw in zip(["Metric", "Value", "Reference"], col_widths):
            pdf.cell(cw, 6, header, border=1, fill=True)
        pdf.ln()
        pdf.set_font("Helvetica", "", 9)
        for row in metric_rows:
            for i, (cell, cw) in enumerate(zip(row, col_widths)):
                pdf.cell(cw, 5, cell, border=1)
            pdf.ln()
    else:
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(0, 6, "Insufficient data for HRV analysis.", ln=True)
    pdf.ln(4)

    # Clinical interpretation
    pdf.set_fill_color(240, 245, 255)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "CLINICAL INTERPRETATION", ln=True, fill=True)
    if rhythm:
        interp_rows = [
            ("Heart Rate Class", rhythm.get("hr_class","--"), rhythm.get("hr_desc","--")),
            ("Rhythm",          rhythm.get("rhythm","--"),    rhythm.get("rhythm_desc","--")),
        ]
        for label, finding, explanation in interp_rows:
            pdf.set_font("Helvetica", "B", 9)
            pdf.cell(55, 5, label + ":", border=0)
            pdf.set_font("Helvetica", "B", 9)
            pdf.set_text_color(30, 100, 60)
            pdf.cell(50, 5, finding, border=0)
            pdf.set_text_color(0, 0, 0)
            pdf.set_font("Helvetica", "", 8)
            pdf.multi_cell(0, 5, explanation)
    pdf.ln(4)

    # Disclaimer
    pdf.set_fill_color(255, 240, 230)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(140, 60, 0)
    pdf.multi_cell(0, 5,
        "DISCLAIMER: This report is generated by ECG Moni for RESEARCH AND EDUCATIONAL PURPOSES ONLY. "
        "It is NOT intended for clinical diagnosis or medical decision-making. "
        "All findings must be confirmed by a qualified healthcare professional.",
        border=1, fill=True)

    pdf.set_text_color(0, 0, 0)
    pdf.output(filename)

    # Clean up temp image
    if os.path.exists(plot_path):
        os.remove(plot_path)

    console.print(f"[green]✓ PDF report: {filename}[/green]" if HAS_RICH else f"PDF report: {filename}")
    return filename


def _save_ecg_plot(ecg: np.ndarray, peaks: np.ndarray, path: str):
    """Save a high-quality ECG plot image for embedding in PDF."""
    n_show = min(len(ecg), SAMPLE_RATE * 10)
    t = np.arange(n_show) / SAMPLE_RATE

    fig, ax = plt.subplots(figsize=(12, 3), facecolor="#06101c")
    ax.set_facecolor("#06101c")

    # Grid
    ax.set_axisbelow(True)
    for major_t in np.arange(0, t[-1], 0.2):
        ax.axvline(major_t, color="#1a4030", linewidth=0.8)
    for major_t in np.arange(0, t[-1], 0.04):
        ax.axvline(major_t, color="#0a2020", linewidth=0.3)

    ecg_norm = ecg[:n_show]
    mn, mx = ecg_norm.min(), ecg_norm.max()
    scaled = (ecg_norm - mn) / max(mx - mn, 1)
    ax.plot(t, scaled, color="#00ff9d", linewidth=0.8, alpha=0.9)

    # Mark R-peaks
    valid_peaks = peaks[peaks < n_show]
    if len(valid_peaks) > 0:
        peak_scaled = (ecg[valid_peaks] - mn) / max(mx - mn, 1)
        ax.scatter(valid_peaks / SAMPLE_RATE, peak_scaled, color="#ff4c6a",
                   s=15, zorder=5, marker='^', label="R-peaks")

    ax.set_xlim(0, t[-1])
    ax.set_xlabel("Time (s)", color="#4a8090", fontsize=7)
    ax.tick_params(colors="#4a8090", labelsize=7)
    ax.spines[:].set_color("#1a3040")
    ax.set_title("ECG Trace — 10s Window", color="#6090b0", fontsize=9, pad=4)

    plt.tight_layout(pad=0.3)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════
#  LIVE MATPLOTLIB DASHBOARD
# ═══════════════════════════════════════════════════════════════════════

class LiveDashboard:
    def __init__(self, demo_mode: bool = False):
        self.demo_mode  = demo_mode
        self._demo_phase = 0
        self._demo_hr    = 72.0
        self._setup_figure()
        self._last_analysis = 0

    def _setup_figure(self):
        plt.rcParams.update({
            "figure.facecolor": "#060c18",
            "axes.facecolor":   "#08101e",
            "axes.edgecolor":   "#1a3048",
            "axes.labelcolor":  "#6090a0",
            "text.color":       "#c0d0e0",
            "xtick.color":      "#4a7090",
            "ytick.color":      "#4a7090",
            "grid.color":       "#0d2030",
            "grid.linewidth":   0.5,
            "font.family":      "monospace",
        })

        self.fig = plt.figure(figsize=(14, 8), facecolor="#060c18")
        self.fig.canvas.manager.set_window_title("ECG Moni — CuraQueens")
        gs = gridspec.GridSpec(3, 3, figure=self.fig,
                               hspace=0.45, wspace=0.35,
                               left=0.06, right=0.97, top=0.92, bottom=0.07)

        # Main ECG trace
        self.ax_ecg = self.fig.add_subplot(gs[0, :])
        self.ax_ecg.set_title("REAL-TIME ECG TRACE — LEAD I", fontsize=9,
                               color="#00c870", pad=4, loc="left")
        self.ax_ecg.set_xlim(0, 10)
        self.ax_ecg.set_ylabel("Amplitude (ADC)", fontsize=8)
        self.ax_ecg.grid(True, which='both')
        self.line_ecg, = self.ax_ecg.plot([], [], color="#00ff9d",
                                           linewidth=0.9, alpha=0.9)
        self.scat_peaks = self.ax_ecg.scatter([], [], color="#ff4c6a",
                                               s=30, zorder=5, marker='^')

        # R-R interval tachogram
        self.ax_rr = self.fig.add_subplot(gs[1, :2])
        self.ax_rr.set_title("R-R INTERVAL TACHOGRAM", fontsize=9,
                              color="#00c8ff", pad=4, loc="left")
        self.ax_rr.set_ylabel("R-R (ms)", fontsize=8)
        self.ax_rr.set_xlabel("Beat #", fontsize=8)
        self.ax_rr.grid(True)
        self.line_rr, = self.ax_rr.plot([], [], color="#00c8ff",
                                         linewidth=1.2, marker='o',
                                         markersize=3, alpha=0.8)
        self.line_rr_mean = self.ax_rr.axhline(y=800, color="#ffcc00",
                                                linewidth=0.8, linestyle='--',
                                                alpha=0.6, label="Mean RR")

        # Poincaré plot (SD1 / SD2)
        self.ax_pc = self.fig.add_subplot(gs[1, 2])
        self.ax_pc.set_title("POINCARÉ", fontsize=9, color="#c080ff", pad=4, loc="left")
        self.ax_pc.set_xlabel("RR_n (ms)", fontsize=7)
        self.ax_pc.set_ylabel("RR_n+1 (ms)", fontsize=7)
        self.ax_pc.grid(True)
        self.scat_pc = self.ax_pc.scatter([], [], color="#c080ff",
                                           s=10, alpha=0.6, edgecolors='none')
        self.ax_pc.plot([0, 2000], [0, 2000], color="#1a3048",
                        linewidth=0.8, linestyle='--')

        # BPM trend
        self.ax_bpm = self.fig.add_subplot(gs[2, :2])
        self.ax_bpm.set_title("HEART RATE TREND", fontsize=9,
                               color="#ff4c6a", pad=4, loc="left")
        self.ax_bpm.set_ylabel("BPM", fontsize=8)
        self.ax_bpm.set_xlabel("Time (beats)", fontsize=8)
        self.ax_bpm.grid(True)
        self.ax_bpm.axhspan(60, 100, color="#002010", alpha=0.4, label="Normal")
        self.line_bpm, = self.ax_bpm.plot([], [], color="#ff4c6a",
                                           linewidth=1.5, alpha=0.9)

        # Metrics text panel
        self.ax_info = self.fig.add_subplot(gs[2, 2])
        self.ax_info.axis('off')
        self.ax_info.set_facecolor("#0a1424")
        self.info_text = self.ax_info.text(0.05, 0.95, "Awaiting data...",
            transform=self.ax_info.transAxes,
            verticalalignment='top', fontsize=8,
            color="#c0d0e0", family="monospace",
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#0a1424',
                      edgecolor='#1a3040', linewidth=1))

        # Header
        self.fig.text(0.01, 0.97, "⚕ ECG MONI", fontsize=14,
                      color="#00ff9d", fontweight='bold', family='monospace')
        self.fig.text(0.10, 0.97, "CuraQueens Team", fontsize=9,
                      color="#2a8060", family='monospace')
        self.status_text = self.fig.text(0.80, 0.97, "● CONNECTING",
                                          fontsize=9, color="#ffaa00",
                                          family='monospace')
        self.fig.text(0.01, 0.007,
                      "FOR RESEARCH/EDUCATIONAL USE ONLY — NOT FOR CLINICAL DIAGNOSIS",
                      fontsize=7, color="#2a4060", family='monospace')

    def _inject_demo(self):
        """Feed synthetic ECG into buffer for demo mode."""
        chunk = generate_demo_ecg(10, SAMPLE_RATE, hr=self._demo_hr)
        # Slowly vary HR for realism
        self._demo_hr += np.random.uniform(-0.5, 0.5)
        self._demo_hr = np.clip(self._demo_hr, 60, 90)
        with lock:
            for v in chunk:
                ecg_buffer.append(float(v))

    def update(self, frame):
        if self.demo_mode:
            self._inject_demo()

        with lock:
            data = np.array(ecg_buffer, dtype=np.float32)

        if len(data) < SAMPLE_RATE:
            return

        # Status
        if connected or self.demo_mode:
            self.status_text.set_text("● LIVE" if not lead_off else "● LEAD OFF")
            self.status_text.set_color("#00ff9d" if not lead_off else "#ff4c6a")
        else:
            self.status_text.set_text("● DISCONNECTED")
            self.status_text.set_color("#ffaa00")

        # Preprocess: remove DC offset + notch
        data_centered = data - np.mean(data)
        try:
            data_notched = notch_filter(data_centered, SAMPLE_RATE)
        except Exception:
            data_notched = data_centered

        # Show last 10 seconds on ECG plot
        show_n = min(len(data_notched), SAMPLE_RATE * 10)
        t_ecg  = np.arange(show_n) / SAMPLE_RATE
        ecg_show = data_notched[-show_n:]

        # Normalize for display
        ecg_mn, ecg_mx = ecg_show.min(), ecg_show.max()
        ecg_norm = (ecg_show - ecg_mn) / max(ecg_mx - ecg_mn, 1)

        self.line_ecg.set_data(t_ecg, ecg_norm)
        self.ax_ecg.set_xlim(0, t_ecg[-1])
        self.ax_ecg.set_ylim(-0.05, 1.1)

        # QRS Detection
        try:
            peaks = pan_tompkins_qrs(data_notched, SAMPLE_RATE)
        except Exception:
            peaks = np.array([], dtype=int)

        # Mark peaks on ECG
        show_offset = len(data_notched) - show_n
        vis_peaks = peaks[peaks >= show_offset] - show_offset
        if len(vis_peaks) > 0:
            px = vis_peaks / SAMPLE_RATE
            py = ecg_norm[vis_peaks]
            self.scat_peaks.set_offsets(np.c_[px, py])
        else:
            self.scat_peaks.set_offsets(np.empty((0, 2)))

        # R-R intervals
        rr_ms = compute_rr_intervals(peaks, SAMPLE_RATE)
        if len(rr_ms) >= 2:
            # Keep plausible values (300–2000ms → 30–200 BPM)
            rr_ms = rr_ms[(rr_ms > 300) & (rr_ms < 2000)]

        if len(rr_ms) >= 2:
            beats = np.arange(len(rr_ms))
            self.line_rr.set_data(beats, rr_ms)
            self.ax_rr.set_xlim(0, max(len(rr_ms) - 1, 1))
            self.ax_rr.set_ylim(max(rr_ms.min() - 50, 200),
                                  min(rr_ms.max() + 50, 2200))
            self.line_rr_mean.set_ydata([np.mean(rr_ms)] * 2)

            # Poincaré
            if len(rr_ms) >= 4:
                self.scat_pc.set_offsets(np.c_[rr_ms[:-1], rr_ms[1:]])
                lim = (max(rr_ms.min()-100, 200), min(rr_ms.max()+100, 2200))
                self.ax_pc.set_xlim(*lim)
                self.ax_pc.set_ylim(*lim)

            # BPM trend
            bpms = 60000.0 / rr_ms
            self.line_bpm.set_data(np.arange(len(bpms)), bpms)
            self.ax_bpm.set_xlim(0, max(len(bpms) - 1, 1))
            self.ax_bpm.set_ylim(max(bpms.min() - 20, 20),
                                   min(bpms.max() + 20, 220))

            # Metrics panel
            metrics = compute_hrv_metrics(rr_ms)
            rhythm  = classify_rhythm(rr_ms, metrics.get('mean_hr', 0))
            snr_db  = snr_estimate(data_notched)
            bwi     = baseline_wander_index(data_notched)

            info = (
                f"HR:     {metrics.get('mean_hr','--'):>5} BPM\n"
                f"Range:  {metrics.get('hr_min','--'):>3}–{metrics.get('hr_max','--'):>3} BPM\n"
                f"Beats:  {metrics.get('n_beats','--'):>5}\n"
                f"\n"
                f"SDNN:   {metrics.get('sdnn_ms','--'):>5} ms\n"
                f"RMSSD:  {metrics.get('rmssd_ms','--'):>5} ms\n"
                f"pNN50:  {metrics.get('pnn50_pct','--'):>4} %\n"
                f"\n"
                f"SNR:    {snr_db:>5} dB\n"
                f"BW Idx: {bwi:.3f}\n"
                f"\n"
                f"Rhythm:\n {rhythm.get('rhythm','--')}\n"
                f"HR Class:\n {rhythm.get('hr_class','--')}"
            )
            self.info_text.set_text(info)

        return (self.line_ecg, self.line_rr, self.scat_peaks,
                self.line_bpm, self.info_text)

    def run(self):
        self.anim = FuncAnimation(
            self.fig, self.update,
            interval=100, blit=False, cache_frame_data=False
        )
        plt.show()


# ═══════════════════════════════════════════════════════════════════════
#  ANALYSE FROM CSV FILE
# ═══════════════════════════════════════════════════════════════════════

def analyse_csv(path: str):
    console.print(f"Reading {path}..." if not HAS_RICH else
                  f"[cyan]Reading {path}...[/cyan]")
    vals = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            vals.append(float(row["val"]))

    ecg = np.array(vals, dtype=np.float64)
    console.print(f"Loaded {len(ecg)} samples ({len(ecg)/SAMPLE_RATE:.1f} s)")

    # Process
    centered = ecg - np.mean(ecg)
    notched  = notch_filter(centered, SAMPLE_RATE)
    peaks    = pan_tompkins_qrs(notched, SAMPLE_RATE)
    rr_ms    = compute_rr_intervals(peaks, SAMPLE_RATE)
    rr_ms    = rr_ms[(rr_ms > 300) & (rr_ms < 2000)]
    metrics  = compute_hrv_metrics(rr_ms)
    rhythm   = classify_rhythm(rr_ms, metrics.get("mean_hr", 0))

    console.print("\n══ HRV METRICS ══")
    for k, v in metrics.items():
        console.print(f"  {k:15s}: {v}")
    console.print("\n══ RHYTHM ══")
    for k, v in rhythm.items():
        console.print(f"  {k:15s}: {v}")

    # Generate report
    with lock:
        raw_log.extend([{"ts": i * (1000.0/SAMPLE_RATE), "val": v}
                         for i, v in enumerate(vals)])

    report_path = generate_pdf_report(ecg, metrics, rhythm, peaks)
    return report_path


# ═══════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="ECG Moni — CuraQueens Python Analysis Client",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument("--host",       default="192.168.4.1",
                        help="ESP32 IP address (default: 192.168.4.1)")
    parser.add_argument("--demo",       action="store_true",
                        help="Run with simulated ECG (no ESP32 needed)")
    parser.add_argument("--plot-file",  metavar="CSV",
                        help="Analyse a saved CSV file")
    parser.add_argument("--export-csv", action="store_true",
                        help="Export session data to CSV on exit")
    parser.add_argument("--report",     action="store_true",
                        help="Generate PDF report from last session")
    args = parser.parse_args()

    # ── Print banner ──────────────────────────────────────────────
    banner = """
╔══════════════════════════════════════════════════╗
║   ♥  ECG MONI — CuraQueens Python Client  ♥     ║
║   Real-Time ECG Analysis & Reporting            ║
╚══════════════════════════════════════════════════╝"""
    console.print(banner if not HAS_RICH else
                  f"[bold green]{banner}[/bold green]")

    # ── Analyse from file mode ───────────────────────────────────
    if args.plot_file:
        report = analyse_csv(args.plot_file)
        return

    # ── WebSocket connection (unless demo) ───────────────────────
    client = None
    if not args.demo:
        console.print(f"Connecting to ESP32 at {args.host}:{WS_PORT}..."
                      if not HAS_RICH else
                      f"[yellow]Connecting to ESP32 at {args.host}:{WS_PORT}...[/yellow]")
        client = ECGWebSocketClient(args.host)
        client.start()
        time.sleep(1.5)  # brief wait for connection
    else:
        console.print("[cyan]Demo mode — using synthetic ECG waveform[/cyan]"
                      if HAS_RICH else "Demo mode — synthetic ECG")

    # ── Launch live dashboard ────────────────────────────────────
    dashboard = LiveDashboard(demo_mode=args.demo)
    try:
        dashboard.run()
    except KeyboardInterrupt:
        pass
    finally:
        if client:
            client.stop()

        with lock:
            data = np.array(ecg_buffer, dtype=np.float64)

        if len(data) >= SAMPLE_RATE * 2:
            centered = data - np.mean(data)
            notched  = notch_filter(centered, SAMPLE_RATE)
            peaks    = pan_tompkins_qrs(notched, SAMPLE_RATE)
            rr_ms    = compute_rr_intervals(peaks, SAMPLE_RATE)
            rr_ms    = rr_ms[(rr_ms > 300) & (rr_ms < 2000)]
            metrics  = compute_hrv_metrics(rr_ms)
            rhythm   = classify_rhythm(rr_ms, metrics.get("mean_hr", 0))

            if args.export_csv or args.report:
                export_csv()
            if args.report:
                generate_pdf_report(data, metrics, rhythm, peaks)

        console.print("[bold]Session ended. Goodbye.[/bold]" if HAS_RICH
                      else "Session ended.")


if __name__ == "__main__":
    main()
