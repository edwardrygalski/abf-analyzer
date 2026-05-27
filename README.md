# ABF Analyzer

A Python desktop application for analyzing Axon Binary Format (`.abf`) electrophysiology recordings.

## Features

- **Gaussian smoothing** — applies a configurable low-pass Gaussian filter (default 425 Hz cutoff) to each sweep
- **Slope measurement** — fits a linear regression to a user-defined time window and reports slope, intercept, and R² for every sweep
- **Sweep Viewer** — embedded interactive plot with sweep navigation, raw/smoothed overlay, and slope-window highlighting
- **Interactive range selection** — click and drag directly on the plot to set the slope measurement window
- **CSV export** — save per-sweep slope results to a spreadsheet-ready file
- **Zoom persistence** — zoom stays locked when stepping through sweeps

## Requirements

- Python 3.9+
- [pyabf](https://github.com/swharden/pyABF)
- numpy
- scipy
- matplotlib

Install all dependencies with:

```bash
pip install pyabf numpy scipy matplotlib
```

## Usage

Double-click `abf_analyzer.py`, or run from a terminal:

```bash
python abf_analyzer.py
```

### Workflow

1. Click **Browse…** and select an `.abf` file — sweeps appear in the **Sweep Viewer** tab immediately
2. Use **◀ / ▶** to step through sweeps; check **All sweeps** to overlay them all
3. Check **📐 Select slope range** and drag on the plot to set the measurement window, or type values in the **Analysis** tab
4. Switch to the **Analysis** tab and click **▶ Run Analysis**
5. Click **💾 Save CSV…** to export slope results

### Parameters

| Parameter | Default | Description |
|---|---|---|
| Slope window | 23 – 24 ms | Time range used for linear regression |
| Channel | 0 | Zero-indexed ADC channel |
| Gaussian cutoff | 425 Hz | -3 dB cutoff frequency for smoothing |

## License

MIT
