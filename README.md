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

## 5. Terminology and Jargon Guide

<details>
<summary><b>Terminology &amp; Jargon Reference (click to expand)</b></summary>

### Physics & Potential-Landscape Concepts

| Term | Meaning |
| :--- | :--- |
| **Data / Feature Space (and Ambient Space)** | Coordinate grid where each axis is one measured variable (e.g., `(x1, x2)`, star motions, or cell coordinates) and each dot is one data point; **ambient space** is the full surrounding coordinate box containing a curved shape. |
| **Manifold** | A smooth curved line, ribbon, or surface sitting inside higher-dimensional data space—like a bent wire or curved sheet of paper in 3D, or Earth's surface (which looks flat up close even though it curves overall). |
| **Parameter Space** | A map whose axes are the algorithm's tunable knobs—such as $`(\sigma, r_{\mathrm{eh}})`$—where every point is one combination of knob settings (**not** a data point), used to draw phase diagrams. |
| **Effective Potential ($`U_{\mathrm{eff}}`$)** | Energy landscape $`U_{\mathrm{eff}}(\mathbf{x}) = -\ln(\tilde{\rho}(\mathbf{x}) + 10^{-12})`$. Taking $`-\ln`$ flips high-density peaks ($`\tilde{\rho} \approx 1`$) into deep bowls ($`U_{\mathrm{eff}} \approx 0`$) and turns Gaussian bells into simple parabola-like wells, while empty gaps become tall hills. |
| **Kernel Density Estimation (KDE) & $`\sigma`$** | Replacing each point with a Gaussian bump of smoothing width $`\sigma`$ to estimate local density $`\rho(\mathbf{x})`$. |
| **Geodesic (Density-Warped Metric)** | Shortest path using travel cost $`ds = \tilde{\rho}(\mathbf{x})^{-\gamma}\,d\ell_{\mathrm{Euclid}}`$: dense data valleys act like fast **paved highways** (low cost), while empty gaps act like **deep mud** (huge cost), forcing routes to stay inside curved clusters. |
| **Black Hole Sink & Event Horizon ($`r_{\mathrm{eh}}`$)** | Prominent local density peak acting as a cluster attractor, with $`r_{\mathrm{eh}}`$ setting the minimum separation between distinct sinks. |
| **Viscous Drift & Capture Radius ($`r_{\mathrm{cap}}`$)** | Slow honey-like downhill sliding along $`-\nabla U_{\mathrm{eff}}`$ (no momentum overshoot); particles coming within $`r_{\mathrm{cap}}`$ stick together like clay balls. |
| **Streamlines** | Smooth trajectories drawn to help visualize how data points flow down potential valleys toward black-hole sinks. |
| **Newtonian Screening ($`r_{\mathrm{cutoff}}`$) & Big Crunch** | Hard interaction cutoff $`r_{\mathrm{cutoff}}`$ limiting gravity reach; without screening (`r_cutoff=None`), long-range attraction collapses all clusters into one sink. |
| **Heuristic Effective Inertia ($`\mathbf{a}_i = \mathbf{F}_i / m_i^{1/2}`$)** | Modified acceleration rule in `engine="newtonian"` (instead of standard $`\mathbf{F}_i/m_i`$) so heavy merged clumps pull gently instead of swallowing everything too fast. |

### Phase Diagrams, Statistics & Failure Modes

| Term | Meaning |
| :--- | :--- |
| **Phase Diagram & Regimes (Shattered / Optimal / Merged)** | 2D map in **parameter space** over $`(\sigma, r_{\mathrm{eh}})`$ showing where clusters shatter into tiny noise pockets, resolve cleanly, or merge into one well. |
| **Critical Smoothing Scale ($`\sigma_{\mathrm{crit}}`$)** | Analytical threshold $`\sigma_{\mathrm{crit}} = \sqrt{(\Delta L/2)^2 - s_0^2}`$ where the midpoint flips from a separating hill (concave down) to a single bowl (concave up), merging two wells. |
| **Statistical Moments (Mean, Variance, Skewness, Kurtosis)** | Measures of a cloud's center (1st), spread $`\sigma^2`$ (2nd), tilt/lopsidedness (3rd), and tail heaviness / extreme outliers (4th). |
| **Anisotropic & Bifurcation** | **Anisotropic**: stretched or tilted differently along different axes; **Bifurcation**: a trunk splitting into distinct branches. |
| **Percolation & Noise Bridge ($`f_{\mathrm{bridge}}`$)** | Sparse noisy points connecting separated clusters; above a critical bridge fraction $`f_{\mathrm{bridge}}`$, fixed-radius methods link separate groups into one. |

### Clustering Algorithms & Evaluation Metrics

| Term | Meaning |
| :--- | :--- |
| **Baseline & Phantom Calibration** | Testing standard algorithms on known synthetic datasets ("phantoms") to detect bias and failure modes before using real data. |
| **Centroid & Voronoi Cut (`KMeans`, `HatamlouBHA`)** | Assigning each point to the nearest Euclidean center, producing straight perpendicular-bisector cuts that slice curved shapes. |
| **`DBSCAN` & `MeanShift`** | `DBSCAN`: connects points within radius `eps` having at least `min_samples` neighbors; `MeanShift`: honey-like downhill drift to local density peaks. |
| **`single_core_capture`** | Option in `engine="viscous"` that extracts only the **single densest** converged core as label `1` and leaves diffuse background points as `0` (used for the Pleiades). |
| **$`k`$-NN Graph** | Network connecting each data point to its $`k`$ closest neighbors so shortest paths can follow curved data manifolds. |
| **ARI (Adjusted Rand Index)** | Pairwise clustering accuracy adjusted for chance (`1.0` = perfect match, `~0.0` = random), invariant to swapping cluster ID numbers. |
| **NMI (Normalized Mutual Information)** | Measures how reliably knowing a point's predicted cluster lets you predict its true group (`1.0` = exact match, `0.0` = random/independent), invariant to label swaps. |
| **Withheld Validation** | Independent labels, HR-diagram properties, or marker genes excluded during clustering and checked only afterward. |

### Real-Data Domains: Astrophysics & Single-Cell Biology

| Term | Meaning |
| :--- | :--- |
| **Proper Motion (`pmra`, `pmdec`) & Parallax ($`\varpi`$, `mas`)** | Apparent angular motion across the sky (`mas/yr`) and distance indicator $`\varpi`$ in milliarcseconds (`mas`) measured by ESA's Gaia satellite. |
| **Hertzsprung–Russell (HR) Diagram & Main Sequence** | Color ($`G_{\mathrm{BP}}-G_{\mathrm{RP}}`$) vs. absolute magnitude ($`M_G = G + 5\log_{10}(\varpi/100)`$) diagram (brighter stars have smaller/negative $`M_G`$ at the top), where same-age sibling stars form a tight diagonal band. |
| **Hematopoiesis (`paul15`) & Diffusion Components (`dc1`–`dc3`)** | Process of bone-marrow stem cells differentiating into blood lineages, mapped in 3D diffusion-map coordinates `(dc1, dc2, dc3)`. |
| **Lineage Marker Genes (`Gata1`, `Mpo`, `Irf8`)** | Genes selectively switched ON in Erythroid (`Gata1`), Myeloid/Neutrophil (`Mpo`), or Monocyte/DC (`Irf8`) fates, withheld to verify biological clusters. |
| **Gene Log-Expression & Cell Acronyms (`MPP`, `GMP`, `DC`)** | **Log-expression**: log-scaled score of how strongly a cell turns a gene ON; `MPP` = Multipotent Progenitor (early stem cell), `GMP` = Granulocyte–Monocyte Progenitor, `DC` = Dendritic immune cell. |

</details>

## 6. Quickstart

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
