# Exploring Data Landscapes with Black Hole and Gravitational Clustering

**Audience:** A mentored team of 2–3 first-year physics undergraduates  
**Environment:** Google Colab (zero local setup; uses `numpy`, `scipy`, `scikit-learn`, `pandas`, and `matplotlib`)  
**Format:** Flexible **4-week** (compressed 1-month) or **8-week** (half-semester) mini-project with one 30-minute weekly check-in

---

## 1. Why This Project? (Learn the Usefulness, Not the Plumbing)

In your first semester of mechanics, you study inverse-square gravity, potential-energy bowls, linear drag, and inelastic collisions. Those exact physical ideas turn out to be surprisingly powerful tools for **clustering data**—grouping stars moving together in the Milky Way or finding branching cell fates in biology.

Standard introductory clustering methods such as **k-means** split points using straight-line perpendicular bisectors around cluster centers. When data form curved crescents, unequal star clouds, or branching lineages, straight-line cuts slice right through real structures. Instead of asking you to write differential-equation solvers from scratch, this mini-project gives you a pre-packaged Python laboratory instrument (`UnifiedBlackHoleClusterer`) with a two-line `.fit_predict(X)` interface. Your job is to **use** it like an experimental apparatus: map curved 2D shapes, sweep physical parameters until clusters shatter or merge, separate an open star cluster from Milky Way background stars, and cluster 3D blood-cell lineages.

---

## 2. Physics Intuition Without Advanced Math

Given a point cloud $\{\mathbf{x}_1, \dots, \mathbf{x}_N\}$, dense regions act like deep **potential-energy wells** while empty gaps act like high-energy hills. Smoothing the cloud with a Gaussian width $\sigma$ yields a normalized local density $\tilde{\rho}(\mathbf{x}) = \rho(\mathbf{x}) / \max_{\mathbf{x}'}\rho(\mathbf{x}')$ and an effective potential:

$$U_{\mathrm{eff}}(\mathbf{x}) = -\ln \tilde{\rho}(\mathbf{x}), \qquad \rho(\mathbf{x}) = \sum_{j=1}^N \exp\!\left(-\frac{\|\mathbf{x} - \mathbf{x}_j\|_2^2}{2\sigma^2}\right)$$

Four pluggable engines live inside `UnifiedBlackHoleClusterer(engine=...)`:

1. **Geodesic Black Hole (`engine="geodesic"`, default):** Weights neighbor-graph steps by inverse density, $ds = \tilde{\rho}(\mathbf{x})^{-\gamma}\,d\ell_{\mathrm{Euclid}}$, so paths travel along dense ridges ("valley shortcuts") rather than jumping across empty voids. Prominent density peaks act as black hole sinks, where $r_{\mathrm{eh}}$ sets the minimum Euclidean separation between distinct sinks (visual streamlines halt inside $0.35\,r_{\mathrm{eh}}$), as opposed to the sticky merge radius $r_{\mathrm{cap}}$ used by the `"viscous"` and `"newtonian"` engines.
2. **Gaussian Viscous Well (`engine="viscous"`):** Particles have negligible inertia and drift slowly downhill at terminal velocity along $-\nabla U_{\mathrm{eff}}(\mathbf{x})$ until merging within capture radius $r_{\mathrm{cap}}$.
3. **Newtonian Gravity (`engine="newtonian"`):** Points attract each other via softened $1/r^2$ gravity with cooling $G(t) = G_0 e^{-\alpha t/T}$, linear velocity drag $-k_{\mathrm{damp}}\mathbf{v}_i$, optional screening cutoff $r_{\mathrm{cutoff}}$, and inelastic merging inside $r_{\mathrm{cap}}$.
4. **Hatamlou Black Hole Optimizer (`engine="hatamlou_bha"`):** A 2013 optimization heuristic that searches for $k$ Euclidean centroids using a "black hole" analogy—useful as a control showing that Euclidean centroid cuts still slice curved shapes just like k-means.

### Analytical Saddle-Merger Prediction (Phase 2 Check)

If two symmetric Gaussian clusters of intrinsic spread $s_0$ sit at separation $\Delta L$ along an axis, smoothing them with width $\sigma$ produces effective variance $\sigma_{\mathrm{eff}}^2 = \sigma^2 + s_0^2$. Evaluating the curvature at the midpoint $x = 0$ predicts that the central barrier vanishes—merging two potential wells into one—at:

$$\sigma_{\mathrm{crit}} = \sqrt{\left(\frac{\Delta L}{2}\right)^2 - s_0^2}$$

For $\Delta L = 2.0$ and $s_0 = 0.25$, theory predicts $\sigma_{\mathrm{crit}} \approx 0.9682$. You will test this boundary directly in Phase 2.

---

## 3. Pre-Cleaned Datasets

All tables live in `data/` as clean CSV files ready for `pd.read_csv(...)`:

| Dataset CSV | Dimension & Size | Clustering Columns | Withheld Validation Columns | What You Investigate |
| :--- | :--- | :--- | :--- | :--- |
| `synthetic_moons.csv` | 2D, 300 pts | `x1`, `x2` | `true_label` | Curved crescents vs. straight-line k-means / Hatamlou BHA cuts |
| `synthetic_anisotropic.csv` | 2D, 380 pts | `x1`, `x2` | `true_label` | Tight core + tilted valley + diffuse outer well |
| `synthetic_y_bifurcation.csv` | 2D, 360 pts | `x1`, `x2` | `true_label` | Three connected branches converging into terminal sinks |
| `synthetic_asymmetric_lineage.csv` | 2D, 380 pts | `x1`, `x2` | `true_label` | Sweeping C-arc + bifurcating trunk under automatic sink detection |
| `synthetic_noise_bridges.csv` | 2D, 1,106 pts | `x1`, `x2` | `true_label`, `f_bridge` (bridge-fraction grouping column) | Fixed-radius DBSCAN collapse (`f_bridge >= 0.18`) vs. geodesic sink prominence |
| `gaia_pleiades_kinematics.csv` | 3D, 1,500 stars | `pmra_scaled`, `pmdec_scaled`, `plx_scaled` | `source_id` (`int64`), `is_pleiades_hr24`, `bp_rp`, `abs_mag_g` | Co-moving open star cluster recovery + withheld HR main-sequence check |
| `hematopoiesis_paul15_3d.csv` (mouse bone-marrow myeloid/blood progenitors) | 3D, 2,730 cells | `dc1`, `dc2`, `dc3` | `lineage_coarse`, `Gata1`, `Mpo`, `Irf8` | Branching blood-cell fates + withheld lineage marker check |

> **Important Scientific Caveats (Phase 3):**  
> 1. Read Gaia `source_id` values strictly as `int64` or strings—never cast 19-digit IDs to `float64`.  
> 2. Agreement with the Hunt & Reffert (2024) membership label measures consistency between two kinematic density selections, not proof of gravitational binding for every star.  
> 3. Plotting $G_{\mathrm{BP}} - G_{\mathrm{RP}}$ against $M_G = G + 5\log_{10}(\varpi/100)$ reuses parallax $\varpi$, making the Hertzsprung–Russell diagram a physical consistency check rather than an independent observing dataset.

---

## 4. Flexible 4-to-8-Week Schedule & Team Roles

In **Phase 1**, all 2–3 team members work together on the shared Colab notebook to learn `.fit_predict(X)`, trajectory plots, and Adjusted Rand Index (ARI) / Normalized Mutual Information (NMI) scoring. Across **Phases 2–4**, split into complementary roles and bring **one new figure per student** to each 30-minute weekly check-in:

- **3-Student Team:**
  - **Student A (Baselines & Scoring Lead):** Benchmarks `KMeans`, `DBSCAN`, `MeanShift`, and `HatamlouBHA` across all tables and curates the ARI/NMI comparison tables.
  - **Student B (Phase-Diagram & Stress-Test Lead):** Sweeps $(\sigma, r_{\mathrm{eh}})$ and noise levels, maps Shattered, Resolved (Optimal), and Merged regimes, and verifies $\sigma_{\mathrm{crit}}$.
  - **Student C (Real-Data & Trajectory Lead):** Runs the calibrated solvers on Gaia Pleiades (checking the withheld HR diagram) and 3D `paul15` mouse bone-marrow myeloid/blood progenitor hematopoiesis (checking withheld `Gata1`, `Mpo`, `Irf8` markers).
- **2-Student Team:**
  - **Student 1:** Baselines (`KMeans`, `DBSCAN`, `MeanShift`, `HatamlouBHA`), $(\sigma, r_{\mathrm{eh}})$ phase diagrams, and $\sigma_{\mathrm{crit}}$ verification.
  - **Student 2:** Gaia Pleiades and 3D hematopoiesis benchmarks, withheld physical checks, and trajectory visualizations. Both co-author Phase 4.

---

## 5. Assessment Milestones & Rubric

| Milestone | 8-Week Target | 4-Week Target | Required Deliverable | Weight |
| :--- | :--- | :--- | :--- | :--- |
| **1. Toy Shapes & Trajectories** | Week 2 | Week 1 | Executed Colab cells comparing curved streamlines on `synthetic_moons.csv` and `synthetic_y_bifurcation.csv` against k-means and Hatamlou BHA | **20%** |
| **2. Parameter Phase Diagram** | Week 4 | Week 2 | 2D $(\sigma, r_{\mathrm{eh}})$ heatmap labeling Shattered, Resolved (Optimal), and Merged regimes + empirical check of $\sigma_{\mathrm{crit}}$ | **25%** |
| **3. Stars-to-Stem-Cells** | Week 6 | Week 3 | Gaia Pleiades recovery + withheld HR diagram, paired with 3D `paul15` clustering + withheld marker expression bars | **30%** |
| **4. Failure-Mode Autopsy** | Week 8 | Week 4 | Noise-bridge sweep (`synthetic_noise_bridges.csv`) + unscreened vs. screened Newtonian Big Crunch demo + 2-page brief or 10-min talk | **25%** |
