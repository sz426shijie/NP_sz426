# Project: TPA of CdSe Quantum Dots in NPoM — ACS Photonics paper analysis

Data-analysis codebase for a paper on two-photon absorption (TPA) of CdSe quantum
dots in nanoparticle-on-mirror (NPoM) plasmonic cavities. Raw data lives in HDF5
files which are **excluded from git** (`.gitignore: *.h5`, files are 100 MB–1 GB);
they exist on the author's Windows machine under `C:\NP_python\lab1\`.

All project files (scripts, CSVs, figures) live under **`cdse/zns_100nm/`** in
this repo — that folder maps to `C:\NP_python\lab1\` on the author's machine.
File references below are relative to `cdse/zns_100nm/`.

## Main working file

`DFpeakPLpeak1_auto_saved.py` — 12,773-line Spyder cell-based working script
(34 `#%%` cells, 85 functions). This is the primary file the author edits.
Known quirks (auto-save accretion): `analyze_dual_wavelength_custom`,
`plot_custom_fit`, `get_power_direction_info` are each defined twice (later wins);
`angle_10.0_0` appears twice in the 532 angle list. Don't "fix" these without asking.

Cleaner standalone loader: `lab1_analysis_with_peak_fitting.py` (912 lines).

## Analysis pipeline

1. **Load h5** (`load_and_process_data`, DFpeakPLpeak1 line ~65): reads
   `scan2_z532-820z/Particle_N/`, applies power corrections
   `POWER_CORRECTION_532 = 0.035381750465549346`, `POWER_CORRECTION_820 = 0.097`.
2. **DF processing**: `(data - bg) / (ref - bg) × 100`, wavelength mask 490–900 nm,
   Butterworth low-pass noise reduction (`butterLowpassFiltFilt`, cutoff=1500, fs=60000).
3. **PL processing**: integration-time-matched background subtraction
   (`AndorData/bg_laser_off_{5s,10,15s}`); masks: 532 nm PL → 500–750 nm,
   820 nm PL → 600–675 nm.
4. **DF peak detection**: automatic (`improved_peak_detection_with_baseline`) plus
   interactive hand-picking (`df_peak_picker.py`) → `df_peaks_handfit.json`
   (94 particles, `{"Particle_N": {"before": [nm...], "after": [nm...]}}`).
5. **Filter/bin NPoMs** by DF peak count/position/intensity → `df_sorted/` folders.
6. **Power dependence** (TPA fig 3): log-log power-law fits; slope ≈ 2 at 820 nm
   (two-photon) vs ≈ 1 at 532 nm (one-photon).
7. **Manual multi-peak PL fitting** (Gaussian/Lorentzian/Voigt/asymmetric-Lorentzian,
   lmfit): `batch_manual_fit` → exports the 195 `Particle_<N>-<532|820>-P<k>.csv`
   files in repo root. Columns: `wavelength, spectrum, total_fit, residual, P1, P2, P3[, ...]`.
8. **Downstream analysis from CSVs** (runs WITHOUT the h5 files):
   `dominance_analysis.py` (beta = dominant peak area / total), `power_dependence.py`,
   `df_area_analysis.py`, `plot_csv_areas.py`, peak ratio/heatmap/energy-shift plots.

## HDF5 layout (reconstructed from code — files not in repo)

```
file.h5
├── scan2_z532-820z/
│   └── Particle_N/
│       ├── z_scan_0, z_scan_1        # DF before/after; attrs: wavelengths, reference, background
│       ├── Power_Series532/angle_X.X[_0]   # attrs: measured_power, integration_time, wavelengths
│       └── Power_Series820/angle_X.X[_0]
└── AndorData/bg_laser_off_{5s,10,15s}
```

Kinetic variant (`*_kinetic` folders): top-level groups are `NPoM_i` instead of
`scan2_z532-820z/Particle_N`.

Main dataset: `cdse-100NpoM/new.h5` (199 MB). Others: `cdse-100NpoM/2024-11-08.h5`,
`CdSeQD-100NPoM_kinetic/new.h5`, `new/2024-11-13_NEW_TRACKING.h5`,
`new_kinhetic/2024-09-09_PROVA.h5` (981 MB), `820-532-CdSeZnS-QDNPoM/data.h5`.

## Figure style conventions (paper-grade)

- Font: Arial, base 10–12 pt; ticks `direction='in'`; no grid; `axes.linewidth` 1.2.
- Save both PNG (dpi=300) and PDF, `bbox_inches='tight'`.
- Colors: 532 nm = green (`#2ca02c`/`#1fb45c`); 820 nm = red/orange
  (`#8c1a1a`/`#db732b`); fit total = red `#e41a1c`; individual peaks =
  `#377eb8`, `#4daf4a`, `#984ea3`, `#ff7f00`.
- ACS Photonics widths: single column 3.33 in, double column 7 in.

## Environment notes

- Hardcoded `C:\NP_python\lab1\...` paths in scripts → replace with repo root here.
- Cloud container: install `numpy scipy matplotlib h5py pandas lmfit` (not preinstalled).
- Large h5 files must be obtained from the author (cloud-drive link) when raw-data
  analysis is needed; everything CSV/JSON-based runs as-is.
