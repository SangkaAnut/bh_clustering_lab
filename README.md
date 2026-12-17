# Exploring Data Landscapes with Black Hole and Gravitational Clustering

🌐 **Language:** **English** | [🇹🇭 ภาษาไทย (README.th.md)](README.th.md)

## 1. Scientific Motivation

Centroid-based algorithms such as k-means (and the Euclidean-centroid "black hole" metaheuristic of Hatamlou) partition space with straight-line Voronoi boundaries. When data lie on curved, anisotropic or branching manifolds (smooth curves, ribbons or surfaces inside data space), those linear cuts slice through real structure.

This project recasts a point cloud as a **potential-energy landscape** and as a **dynamical physical system**. Dense regions become wells and empty gaps become barriers. Density-warped geodesics, overdamped viscous drift and gravitational collapse then follow the dense ridges and isolate structure at several scales.

The lab investigates four questions:

1. **Geometry vs. centroids.** When do density-warped geodesics and potential-well streamlines outperform Euclidean Voronoi partitions?
2. **Phase transitions and analytical theory.** How do the smoothing scale $`\sigma`$ and the event-horizon capture radius $`r_{\mathrm{eh}}`$ govern transitions between shattered, resolved and merged regimes? Does the empirical merger boundary match the analytical saddle-point prediction $`\sigma_{\mathrm{crit}}`$?
3. **Cross-domain physical validation.** Can one formalism recover both a co-moving open star cluster in Milky Way kinematics (**Gaia DR3 Pleiades**) and branching cell-fate trajectories in 3D diffusion space (**mouse hematopoiesis, `paul15`**), checked against withheld physical and biological observables?
4. **Physical failure modes.** What breaks each solver: fixed-radius percolation across sparse noise bridges (DBSCAN), or long-range unscreened gravitational collapse (the "Big Crunch" in Newtonian gravity)?

## 2. Physical Framework

### Boltzmann effective potential

For a point cloud $`X=\{\mathbf{x}_1,\dots,\mathbf{x}_N\}`$, a Gaussian kernel density and its normalized form define a dimensionless potential:

$$
\rho(\mathbf{x}) = \sum_{j=1}^N \exp\left(-\frac{\lVert\mathbf{x}-\mathbf{x}_j\rVert_2^2}{2\sigma^2}\right), \qquad \tilde\rho(\mathbf{x}) = \frac{\rho(\mathbf{x})}{\max_{\mathbf{x}'\in X}\rho(\mathbf{x}')}, \qquad U_{\mathrm{eff}}(\mathbf{x}) = -\ln\big(\tilde\rho(\mathbf{x}) + 10^{-12}\big)
$$

### Four engines (`UnifiedBlackHoleClusterer(engine=...)`)

| Engine | Physics | Role |
| :--- | :--- | :--- |
| `geodesic` (default) | Density-warped metric $`ds = \tilde\rho(\mathbf{x})^{-\gamma}\,d\ell_{\mathrm{Euclid}}`$ (default $`\gamma=1.75`$) on a $`k`$-NN graph. Shortest paths follow dense valleys to prominent density peaks, the "black hole sinks", each bounded by an event-horizon capture radius $`r_{\mathrm{eh}}`$. | Main instrument |
| `viscous` | Overdamped, zero-inertia drift at terminal velocity along $`-\nabla U_{\mathrm{eff}}`$, with inelastic capture inside $`r_{\mathrm{cap}}`$. | Gradient-flow clustering |
| `newtonian` | Plummer-softened $`1/r^2`$ attraction with cooling $`G(t)=G_0e^{-\alpha t/T}`$, drag $`-k_{\mathrm{damp}}\mathbf{v}_i`$, heuristic effective inertia $`\mathbf{a}_i=\mathbf{F}_i/m_i^{1/2}`$ (to stop heavy cores running away), momentum-conserving merging inside $`r_{\mathrm{cap}}`$, and an optional screening cutoff $`r_{\mathrm{cutoff}}`$. | N-body collapse and screening |
| `hatamlou_bha` | 2013 optimization heuristic searching for $`k`$ Euclidean centroids. | Control: "black hole" naming without non-Euclidean geometry still gives straight-line cuts |

### Analytical saddle-merger prediction

Take two symmetric Gaussian clusters of intrinsic spread $`s_0`$ separated by $`\Delta L`$. After smoothing with width $`\sigma`$, the effective variance is $`\sigma_{\mathrm{eff}}^2=\sigma^2+s_0^2`$. The central barrier between the two wells vanishes when the curvature at the midpoint changes sign, at

$$
\sigma_{\mathrm{crit}} = \sqrt{\left(\frac{\Delta L}{2}\right)^2 - s_0^2}.
$$

For $`\Delta L=2.0`$ and $`s_0=0.25`$, theory gives $`\sigma_{\mathrm{crit}}\approx 0.9682`$. The Phase 2 experiment tests this boundary directly.

## 3. Scientific Systems and Validation

All tables are in `data/` and load with `pandas.read_csv`. Labels and physical observables are withheld from the clustering and used only for validation.

| Dataset | Dim., size | Clustered on | Withheld for validation | Scientific question |
| :--- | :--- | :--- | :--- | :--- |
| `synthetic_moons.csv` | 2D, 300 | `x1`, `x2` | `true_label` | Curved crescents vs. Voronoi cuts |
| `synthetic_anisotropic.csv` | 2D, 380 | `x1`, `x2` | `true_label` | Tight core, tilted valley and diffuse well; $`(\sigma, r_{\mathrm{eh}})`$ phase diagram and Newtonian screening |
| `synthetic_y_bifurcation.csv` | 2D, 360 | `x1`, `x2` | `true_label` | Connected three-branch junction; capture-radius chaining |
| `synthetic_asymmetric_lineage.csv` | 2D, 380 | `x1`, `x2` | `true_label` | C-arc plus bifurcating trunk under automatic sink detection |
| `synthetic_noise_bridges.csv` | 2D, 1,106 | `x1`, `x2` | `true_label` | Bridge percolation ($`f_{\mathrm{bridge}}\ge0.18`$) breaking DBSCAN vs. geodesic sink prominence |
| `gaia_pleiades_kinematics.csv` | 3D, 1,500 stars | `pmra_scaled`, `pmdec_scaled`, `plx_scaled` | `is_pleiades_hr24`, `bp_rp`, `abs_mag_g` | Co-moving open-cluster recovery; Hertzsprung–Russell main-sequence check |
| `hematopoiesis_paul15_3d.csv` | 3D, 2,730 cells | `dc1`, `dc2`, `dc3` | `lineage_coarse`, `Gata1`, `Mpo`, `Irf8` | Branching blood-cell fates; lineage-marker check |

**Caveats**

- Read Gaia `source_id` as `int64` or string, never `float64`: 19-digit IDs lose precision.
- Agreement with the Hunt & Reffert (2024) membership list measures consistency between two kinematic density selections. It does not prove every star is gravitationally bound.
- The HR diagram plots $`G_{\mathrm{BP}}-G_{\mathrm{RP}}`$ against $`M_G=G+5\log_{10}(\varpi/100)`$ (parallax $`\varpi`$ in mas). It reuses the parallax, so it is a physical consistency check and not an independent observation.

## 4. Failure Modes and Evaluation

- **Voronoi slicing** (`KMeans`, `HatamlouBHA`): straight bisectors cut curved or branching structures.
- **Percolation** (`DBSCAN`): above a threshold fraction of bridge points, a fixed neighborhood radius chains separate clusters together. Geodesic sinks stay distinct because their prominence is set by density, not by a fixed radius.
- **Big Crunch** (`newtonian`, `r_cutoff=None`): unscreened long-range attraction, together with merging across connected junctions, collapses everything into one sink. A screening cutoff (`r_cutoff=1.2` in the lab) preserves separated wells, though capture-radius chaining can still merge connected branches.

Clusterings are scored against withheld labels with the Adjusted Rand Index (ARI) and Normalized Mutual Information (NMI). They are also checked against physical and biological observables (HR main sequence, lineage markers).

## 5. Quickstart

**Google Colab (no Google Drive needed).** Open `notebooks/FirstYear_BlackHole_Clustering_Lab.ipynb`. Its first code cell clones `https://github.com/SangkaAnut/bh_clustering_lab.git` into `/content/bh_clustering_lab`. Set `DEFAULT_ENGINE` (`"geodesic"`, `"viscous"`, `"newtonian"` or `"hatamlou_bha"`) at the top of the setup cell.

**Repository layout**

- `src/bh_clustering/`: `solvers.py` (`UnifiedBlackHoleClusterer`, `compute_kde_potential`), `baselines.py` (KMeans, DBSCAN, MeanShift comparison with ARI, NMI and runtime), `plotting.py` (potential, trajectory, phase-diagram, Gaia and hematopoiesis figures). Depends only on `numpy`, `scipy`, `scikit-learn`, `pandas` and `matplotlib`.
- `data/`: the seven datasets above.
- `scripts/`: deterministic dataset generators and instructor refresh pipelines.
- `notebooks/`: the four-phase lab notebook.
- `docs/`: curriculum handout (4- and 8-week schedules, rubric).
- `tests/`: quantitative verification suite.

**Regenerate datasets and run tests**

```bash
python3 scripts/generate_synthetic_datasets.py
python3 scripts/instructor_prepare_gaia_pleiades.py --mode offline
python3 scripts/instructor_prepare_hematopoiesis.py --mode offline
PYTHONPATH=src pytest -v
```

The `--mode live` option refreshes the Gaia and `paul15` tables, and needs internet access plus `astroquery` and `scanpy`.
