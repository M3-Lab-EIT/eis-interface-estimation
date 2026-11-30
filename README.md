# EIS Interface Estimation

Estimate equivalent pore-thickness changes in Li|LLZO|Li cells from galvanostatic electrochemical impedance spectroscopy (GEIS), charge history and sparse dilatometry-derived references. Regressions are trained on Li200 and evaluated sequentially on Li100.

## Setup

Use Python 3.11–3.13; check with `python3 --version`. If needed, replace `python3` below with the path to a supported interpreter. All required data are included. On macOS or Linux, run the following from the project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

### Command line

```bash
python reproduce.py
```

### Jupyter Notebook

In the same environment, install JupyterLab and open the notebook:

```bash
python -m pip install jupyterlab ipykernel
python -m jupyterlab reproduce.ipynb
```

Select **Run → Run All Cells**. The notebook runs the complete analysis and displays the mean errors. If you already use Jupyter, open [reproduce.ipynb](reproduce.ipynb) with a Python 3.11–3.13 kernel containing the dependencies in `requirements.txt`.

Both entry points run the same analysis and write to `outputs/`. Regression settings are selected by chronological validation on Li200 and remain fixed during Li100 evaluation. The regressions predict thickness change per unit charge. On Li100, changes from the first prediction adjust a common initial rate from early Li200 references. Thickness is accumulated over charge and corrected by scheduled Li100 references without refitting. All methods use the same observation schedules and scoring times; predictions are recorded before corrections. Successful reproduction reports `Verification passed`.

## Results

Generated files are written to `outputs/`:

| File | Content |
|---|---|
| `trajectory.csv` | EIS-only estimates and physical references on the 30 min scoring grid, using schedule 0 with 16 observations |
| `comparison.csv` | MAE and RMSE for four methods across ten schedules with 16 observations each |
| `observation_counts.csv` | MAE and RMSE for the same four methods at eight observation counts (2–32), with ten schedules per count |
| `observation_schedules.csv` | Requested and actual physical-observation times |
| `parameters.json` | Selected parameters and training details |
| `summary.json` | Mean errors, relative improvements and verification results |

Expected mean absolute error (MAE), averaged across ten schedules with 16 observations each:

| Method | MAE (µm) |
|---|---:|
| History-only regression | 0.422770 |
| Linear extrapolation | 0.250658 |
| EIS-only regression | 0.192307 |
| EIS-history fusion | 0.168975 |

The observation count includes the initial reference. Each schedule uses different observation times on the same Li100 trajectory. Missing physical references remain blank in `trajectory.csv`; estimates continue through these gaps.

## Files and data

`reproduce.py` runs the analysis, and `reproduce.ipynb` provides the notebook entry. `model.py` implements preprocessing, regression and physical updates. `reference.json` contains input checksums and expected metrics used for verification. Data formats, processing and attribution are documented in [data/README.md](data/README.md).

Schall et al. originally reported the two Li|LLZO|Li experiments in [*Small* (2025)](https://doi.org/10.1002/smll.202505053). The corresponding data are available in [Schall’s public dataset (2026)](https://doi.org/10.22029/jlupub-21088).
