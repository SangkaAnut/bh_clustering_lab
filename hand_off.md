# hand_off.md — Autonomous Build Specification: 1st-Year Physics Black Hole Clustering Mini-Project

## 1. Goal
Build a modular, reproducible Python repository and student-ready Google Colab lab package for a 4-to-8-week first-year undergraduate physics mini-project (designed for a single mentored group of 2-3 students) titled *"Exploring Data Landscapes with Black Hole and Gravitational Clustering"*.

Because final selection of the primary student clustering model is deferred or configured by the instructor, implement a scikit-learn-compatible `UnifiedBlackHoleClusterer` supporting three physical trajectory/sink engines (`"newtonian"`, `"viscous"`, `"geodesic"`) plus Hatamlou's 2013 centroid metaheuristic baseline (`"hatamlou_bha"`), paired with pre-cleaned 2D/3D CSV dataset generators (synthetic landscapes, Gaia DR3 Pleiades kinematics, and Scanpy `paul15` mouse hematopoiesis lineages), Matplotlib visualization helpers, a structured Google Colab starter notebook (`DEFAULT_ENGINE = "geodesic"`), a PDF-ready Markdown handout, and an automated `pytest` suite.

## 2. Scope, Repository Layout, and Module Specifications
- **`pyproject.toml`** — PEP 621 package configuration (`name = "bh-clustering-lab"`, `Python >= 3.10`), core dependencies (`numpy`, `scipy`, `scikit-learn`, `pandas`, `matplotlib`), and optional dependency groups `instructor = ["astroquery", "astropy", "scanpy", "opytimizer"]` and `dev = ["pytest", "nbformat"]`.
- **`src/bh_clustering/__init__.py`** — Public exports for `UnifiedBlackHoleClusterer`, `run_opytimizer_bh`, `compute_kde_potential`, `run_baselines`, `evaluate_clustering`, and plotting functions.
- **`src/bh_clustering/solvers.py`** — Implements `UnifiedBlackHoleClusterer(BaseEstimator, ClusterMixin)` exposing `.fit(X, y=None)` and `.fit_predict(X, y=None)`, setting fitted attributes `labels_`, `sinks_`, `trajectories_` (shape `(n_steps, n_samples, n_features)` for trajectory models, or `None`), and `potential_`:
  - `engine="newtonian"`: Softened pairwise inverse-square force within optional `r_cutoff`, exponential cooling `G(t) = G0 * exp(-alpha_decay * step / n_steps)`, inertia scaling `m_i^(-0.5)` on acceleration, linear velocity drag `-k_damp * v_i`, and momentum-conserving inelastic collisions within capture radius `r_cap` tracked via disjoint-set union-find. When `assign_orphans=True`, assign surviving fragments smaller than `min_cluster_mass` (default 5) to the nearest heavy cluster core.
  - `engine="viscous"`: Overdamped smooth Gaussian potential-well drift (`U_eff(x) = -ln rho(x)` with smoothing width `sigma`), iterating vectorized Gaussian kernel updates `x_new = (W @ X) / sum(W, axis=1)` for `n_steps` or until max step `< tol`, then merging converged positions within `r_cap` via `scipy.cluster.hierarchy.fclusterdata`. Support `single_core_capture=True` labeling points converging within `r_cap` of the single highest-density sink as `1` and remaining background points as `0`.
  - `engine="geodesic"`: Density-deformed geodesic Black Hole clustering (2D/3D CosmicCell Lite). Computes normalized Gaussian KDE `rho_norm` (width `sigma`), builds a symmetrized `k_neighbors` k-NN distance graph (`knn.maximum(knn.T)`), weights edges by `w_ij = d_ij * (0.5 * (rho_norm[i] + rho_norm[j]) + 1e-6) ** (-gamma)`, computes all-pairs shortest distances `D_geo` via `scipy.sparse.csgraph.shortest_path` (applying a finite Euclidean penalty across disconnected components if any arise), computes geodesic prominence `S_i = rho_norm[i] * delta_norm[i]`, selects top `n_sinks` (or automatic sinks exceeding `prominence_min` separated by at least Euclidean event horizon `r_eh`), assigns `labels_ = argmin(D_geo[:, sinks], axis=1)`, and integrates smooth ambient-space downhill geodesic trajectories terminating upon crossing `r_eh`.
  - `engine="hatamlou_bha"`: Self-contained NumPy implementation of Hatamlou (2013) optimizing `n_clusters` centroids across `n_stars` candidate solutions for `n_iter` iterations with dimensionless horizon `R = inv_cost_bh / sum(inv_cost)` and nearest-Euclidean-centroid assignment, plus an optional `run_opytimizer_bh(X, n_clusters)` adapter.
- **`src/bh_clustering/baselines.py`** — Runs `KMeans`, `DBSCAN`, `sklearn.cluster.MeanShift`, and `UnifiedBlackHoleClusterer`, returning a `pandas.DataFrame` reporting `ARI`, `NMI`, `n_clusters_found`, and `runtime_ms`.
- **`src/bh_clustering/plotting.py`** — Academic Matplotlib figure builders (white background, muted scientific palette): `plot_potential_and_trajectories_2d`, `plot_voronoi_vs_geodesic_comparison`, `plot_phase_diagram_heatmap`, `plot_pleiades_kinematics_and_hr`, `plot_hematopoiesis_3d_and_markers`.
- **`scripts/generate_synthetic_datasets.py`** — Deterministically generates (`seed=42`) `synthetic_moons.csv`, `synthetic_anisotropic.csv`, `synthetic_y_bifurcation.csv`, `synthetic_asymmetric_lineage.csv`, and `synthetic_noise_bridges.csv`.
- **`scripts/instructor_prepare_gaia_pleiades.py`** — `--mode live` and `--mode offline` writing `data/gaia_pleiades_kinematics.csv`.
- **`scripts/instructor_prepare_hematopoiesis.py`** — `--mode live` and `--mode offline` writing `data/hematopoiesis_paul15_3d.csv`.
- **`notebooks/FirstYear_BlackHole_Clustering_Lab.ipynb`** — Valid `nbformat` v4 Colab notebook with `DEFAULT_ENGINE = "geodesic"` organized into Phases 1–4.
- **`docs/FirstYear_MiniProject_Handout.md`** — Print- and Pandoc-PDF-ready student and instructor project guide covering flexible 4-to-8-week schedules.
- **`.agents/skills/rebuild-datasets-and-verify/SKILL.md`** — Workspace skill to regenerate datasets and verify tests.
- **`tests/`** — Automated `pytest` suite (`test_solvers.py`, `test_datasets.py`, `test_notebook_and_plots.py`).

## 3. Explicit Constraints & Negative Guardrails
- **Accessible First-Year Physics Register:** Explain student-facing concepts strictly through potential-energy bowls, viscous downhill drift, valley shortcuts, linear drag, inelastic merging, and capture radius. Do not introduce Christoffel symbols, Riemannian connections, or persistent homology in `notebooks/` or `docs/`.
- **Minimal Student Dependencies:** `import bh_clustering` must succeed with zero errors when solely `numpy`, `scipy`, `scikit-learn`, `pandas`, and `matplotlib` are installed.
- **Headless Plotting in Tests:** Force `matplotlib.use("Agg")` inside `tests/` so figure assertions never block terminal execution.

## 4. Verification & Quantitative Acceptance Criteria
1. Generate all 7 CSV datasets in `data/` with zero NaN values in feature columns and `int64` `source_id` preserved in `gaia_pleiades_kinematics.csv`.
2. Pass full quantitative `pytest -v` suite:
   - Curved moons (`synthetic_moons.csv`): `geodesic` (`n_sinks=2`) ARI `>= 0.90`; `KMeans(n_clusters=2)` and `hatamlou_bha(n_clusters=2)` ARI `< 0.35`.
   - Asymmetric lineage (`synthetic_asymmetric_lineage.csv`): auto `geodesic` finds 3 sinks, ARI `>= 0.70`, beats `KMeans(n_clusters=3)` by `>= +0.20` ARI.
   - Noise bridge (`synthetic_noise_bridges.csv`, `f_bridge == 0.35`): `DBSCAN(eps=0.32, min_samples=6)` collapses (`ARI == 0.0`), while auto `geodesic` preserves 2 sinks with ARI `>= 0.95`.
   - Analytical saddle merger (`Delta_L = 2.0`, `s0 = 0.25`, `sigma_crit = 0.9682`): 2 local potential minima at `sigma = 0.85` and 1 merged minimum at `sigma = 1.10`.
   - Pleiades kinematic sink capture (`gaia_pleiades_kinematics.csv`): `viscous` (`single_core_capture=True`) outperforms `KMeans(n_clusters=2)` by `>= +0.25` ARI.
3. Validate `notebooks/FirstYear_BlackHole_Clustering_Lab.ipynb` with `nbformat.validate`.
