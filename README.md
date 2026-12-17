# Exploring Data Landscapes with Black Hole and Gravitational Clustering

A self-contained **4-to-8-week first-year undergraduate physics mini-project** designed for a mentored team of 2–3 students working in Google Colab. Students use a pre-packaged, scikit-learn-style `.fit_predict(X)` clustering instrument (`UnifiedBlackHoleClusterer`) to explore how potential-energy landscapes, viscous downhill drift, gravitational collapse, and valley-following black hole sinks separate real and synthetic datasets—focusing on physical intuition, parameter phase diagrams, and scientific validation rather than low-level numerical plumbing.

## Repository Layout

- `src/bh_clustering/` — Zero-setup student Python package (depends strictly on `numpy`, `scipy`, `scikit-learn`, `pandas`, `matplotlib`):
  - `solvers.py`: `UnifiedBlackHoleClusterer` supporting `"geodesic"` (default), `"viscous"`, `"newtonian"`, and `"hatamlou_bha"` engines, plus `compute_kde_potential` and `run_opytimizer_bh`.
  - `baselines.py`: Quantitative comparison runner (`KMeans`, `DBSCAN`, `MeanShift`, and `UnifiedBlackHoleClusterer` engines) returning ARI, NMI, cluster count, and runtime.
  - `plotting.py`: Five academic Matplotlib plotting helpers (`plot_potential_and_trajectories_2d`, `plot_voronoi_vs_geodesic_comparison`, `plot_phase_diagram_heatmap`, `plot_pleiades_kinematics_and_hr`, `plot_hematopoiesis_3d_and_markers`).
- `scripts/` — Deterministic dataset generators and instructor refresh pipelines (`--mode offline` and `--mode live`).
- `data/` — Pre-cleaned 2D and 3D CSV tables ready for `pandas.read_csv`.
- `notebooks/FirstYear_BlackHole_Clustering_Lab.ipynb` — Structured 4-phase student Google Colab notebook with `DEFAULT_ENGINE = "geodesic"` at the top.
- `docs/FirstYear_MiniProject_Handout.md` — Print- and Pandoc-PDF-ready curriculum guide for both 4-week and 8-week schedules.
- `tests/` — Automated quantitative verification suite (`pytest`).

## Quickstart

### 1. Regenerate All 7 Offline Benchmark Datasets
```bash
python3 scripts/generate_synthetic_datasets.py
python3 scripts/instructor_prepare_gaia_pleiades.py --mode offline
python3 scripts/instructor_prepare_hematopoiesis.py --mode offline
```

*(Optional instructor refresh with live internet access and `astroquery`/`scanpy` installed:)*
```bash
python3 scripts/instructor_prepare_gaia_pleiades.py --mode live
python3 scripts/instructor_prepare_hematopoiesis.py --mode live
```

### 2. Run Verification Tests
```bash
PYTHONPATH=src pytest -v
```

### 3. Student Usage in Google Colab
Upload `bh_clustering_lab/` (or mount it from Google Drive), open `notebooks/FirstYear_BlackHole_Clustering_Lab.ipynb`, and adjust `DEFAULT_ENGINE` at the top of the notebook (`"geodesic"`, `"viscous"`, `"newtonian"`, or `"hatamlou_bha"`).
