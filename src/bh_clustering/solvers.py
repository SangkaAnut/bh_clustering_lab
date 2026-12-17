"""Unified physics-inspired clustering solvers for first-year lab exploration."""

from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import fclusterdata
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.neighbors import kneighbors_graph
from sklearn.utils.validation import check_array


def compute_kde_potential(
    X: np.ndarray,
    eval_points: np.ndarray | None = None,
    sigma: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Gaussian kernel density and Boltzmann effective potential U_eff = -ln(rho_norm).

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Reference point cloud generating the potential landscape.
    eval_points : ndarray of shape (m_points, n_features), optional
        Locations where the density and potential are evaluated. Defaults to ``X``.
    sigma : float, default=0.35
        Gaussian smoothing width.

    Returns
    -------
    rho : ndarray of shape (m_points,)
        Unnormalized Gaussian kernel density values.
    rho_norm : ndarray of shape (m_points,)
        Density normalized by the maximum density observed on ``X``.
    U_eff : ndarray of shape (m_points,)
        Dimensionless potential energy ``-ln(rho_norm + 1e-12)``.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}.")

    pts = X_arr if eval_points is None else np.asarray(eval_points, dtype=np.float64)

    # Always normalize relative to the peak density of the data cloud X_arr
    # so grid evaluations share the exact same zero-potential reference.
    d2_data = cdist(X_arr, X_arr, metric="sqeuclidean")
    rho_data = np.exp(-d2_data / (2.0 * sigma * sigma)).sum(axis=1)
    rho_max = float(np.max(rho_data)) if rho_data.size > 0 else 1.0
    rho_max = max(rho_max, 1e-12)

    if eval_points is None:
        rho = rho_data
    else:
        d2_pts = cdist(pts, X_arr, metric="sqeuclidean")
        rho = np.exp(-d2_pts / (2.0 * sigma * sigma)).sum(axis=1)

    rho_norm = np.clip(rho / rho_max, 0.0, None)
    U_eff = -np.log(rho_norm + 1e-12)
    return rho, rho_norm, U_eff


class _UnionFind:
    """Disjoint-set union-find for inelastic particle capture."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> int:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra
        return ra


def _auto_bandwidth(X: np.ndarray) -> float:
    """Estimate a data-driven smoothing scale from median 6th-nearest-neighbor distance."""
    n = X.shape[0]
    if n <= 2:
        return 0.5
    k = min(6, n - 1)
    dists = np.sort(cdist(X, X, metric="euclidean"), axis=1)[:, k]
    med = float(np.median(dists))
    if med <= 1e-8:
        scale = float(np.mean(np.std(X, axis=0)))
        return max(scale * 0.25, 1e-3)
    return max(med * 1.55, 1e-3)


def _relabel_contiguous(labels: np.ndarray) -> np.ndarray:
    """Map arbitrary integer labels to contiguous 0..k-1 labels ordered by first appearance."""
    unique_vals, inverse = np.unique(labels, return_inverse=True)
    # Order labels deterministically by cluster size descending for clean plotting
    counts = np.bincount(inverse)
    order = np.argsort(-counts, kind="stable")
    remap = np.empty(len(unique_vals), dtype=np.int64)
    remap[order] = np.arange(len(unique_vals), dtype=np.int64)
    return remap[inverse]


class UnifiedBlackHoleClusterer(BaseEstimator, ClusterMixin):
    """Unified scikit-learn-compatible clustering instrument across four black hole engines.

    Parameters
    ----------
    engine : {"geodesic", "viscous", "newtonian", "hatamlou_bha"}, default="geodesic"
        Physical or metaheuristic engine used to cluster points.
    sigma : float or None, default=None
        Gaussian potential smoothing width for ``"geodesic"`` and ``"viscous"`` engines.
        When ``None``, automatically calibrated from local neighbor spacing.
    gamma : float, default=1.75
        Density-warping exponent ``ds = rho_norm**(-gamma) * d_euclid`` in ``"geodesic"``.
    r_eh : float or None, default=None
        Minimum Euclidean separation between distinct sinks in ``"geodesic"``
        (visual streamlines halt inside 0.35 * r_eh).
    n_sinks : int or None, default=None
        Fixed number of sinks to select in ``"geodesic"``. If ``None``, selected
        automatically by geodesic prominence thresholding.
    k_neighbors : int, default=12
        Number of nearest neighbors for the symmetric manifold graph in ``"geodesic"``.
    prominence_min : float or None, default=None
        Minimum normalized prominence ``S_i = rho_norm[i] * delta_norm[i]`` for automatic
        sink detection in ``"geodesic"``.
    n_steps : int, default=45
        Number of integration / drift steps for trajectory engines.
    step_size : float, default=0.10
        Maximum step length per iteration for ``"geodesic"`` downhill integration.
    r_cap : float or None, default=None
        Capture / merging radius for ``"viscous"`` and ``"newtonian"``.
    tol : float, default=1e-4
        Convergence tolerance on maximum displacement for ``"viscous"``.
    single_core_capture : bool, default=False
        If True in ``"viscous"``, labels points captured by the single densest sink as ``1``
        and remaining field points as ``0`` (useful for open star cluster isolation).
    G0 : float, default=0.04
        Initial gravitational coupling constant for ``"newtonian"``.
    alpha_decay : float, default=2.0
        Exponential gravitational cooling rate in
        ``G(t) = G0 * exp(-alpha_decay * (step - 1) / n_steps)``, where
        ``step = 1, ..., n_steps`` and ``n_steps`` plays the role of the total
        cooling time ``T``.
    eps_soft : float, default=0.12
        Plummer softening length preventing ``1/r^2`` force singularities.
    k_damp : float, default=0.45
        Linear velocity drag coefficient in ``"newtonian"``.
    r_cutoff : float or None, default=None
        Optional finite interaction screening cutoff in ``"newtonian"``.
    min_cluster_mass : int, default=5
        Minimum mass of a surviving Newtonian core when ``assign_orphans=True``.
    assign_orphans : bool, default=True
        Reassign small Newtonian fragments below ``min_cluster_mass`` to the nearest core.
    dt : float, default=0.08
        Time step for Newtonian Velocity-Verlet / symplectic Euler integration.
    n_clusters : int, default=3
        Number of Euclidean centroids for ``"hatamlou_bha"``.
    n_stars : int, default=25
        Population size of candidate solutions in ``"hatamlou_bha"``.
    n_iter : int, default=60
        Optimization iterations in ``"hatamlou_bha"``.
    random_state : int, default=42
        Random seed for reproducible initialization.
    """

    def __init__(
        self,
        engine: str = "geodesic",
        sigma: float | None = None,
        gamma: float = 1.75,
        r_eh: float | None = None,
        n_sinks: int | None = None,
        k_neighbors: int = 12,
        prominence_min: float | None = None,
        n_steps: int = 45,
        step_size: float = 0.10,
        r_cap: float | None = None,
        tol: float = 1e-4,
        single_core_capture: bool = False,
        G0: float = 0.04,
        alpha_decay: float = 2.0,
        eps_soft: float = 0.12,
        k_damp: float = 0.45,
        r_cutoff: float | None = None,
        min_cluster_mass: int = 5,
        assign_orphans: bool = True,
        dt: float = 0.08,
        n_clusters: int = 3,
        n_stars: int = 25,
        n_iter: int = 60,
        random_state: int = 42,
    ) -> None:
        self.engine = engine
        self.sigma = sigma
        self.gamma = gamma
        self.r_eh = r_eh
        self.n_sinks = n_sinks
        self.k_neighbors = k_neighbors
        self.prominence_min = prominence_min
        self.n_steps = n_steps
        self.step_size = step_size
        self.r_cap = r_cap
        self.tol = tol
        self.single_core_capture = single_core_capture
        self.G0 = G0
        self.alpha_decay = alpha_decay
        self.eps_soft = eps_soft
        self.k_damp = k_damp
        self.r_cutoff = r_cutoff
        self.min_cluster_mass = min_cluster_mass
        self.assign_orphans = assign_orphans
        self.dt = dt
        self.n_clusters = n_clusters
        self.n_stars = n_stars
        self.n_iter = n_iter
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "UnifiedBlackHoleClusterer":
        """Fit the selected clustering engine on ``X``."""
        X_arr = check_array(X, dtype=np.float64, ensure_min_samples=2)
        dispatch = {
            "geodesic": self._fit_geodesic,
            "viscous": self._fit_viscous,
            "newtonian": self._fit_newtonian,
            "hatamlou_bha": self._fit_hatamlou_bha,
        }
        if self.engine not in dispatch:
            raise ValueError(
                f"Unknown engine {self.engine!r}. Choose from {tuple(dispatch.keys())}."
            )
        dispatch[self.engine](X_arr)
        return self

    def fit_predict(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        """Fit the model on ``X`` and return integer cluster labels."""
        self.fit(X, y)
        return self.labels_

    def _fit_geodesic(self, X: np.ndarray) -> None:
        n_samples, _ = X.shape
        sigma = _auto_bandwidth(X) if self.sigma is None else float(self.sigma)
        _, rho_norm, U_eff = compute_kde_potential(X, sigma=sigma)
        self.potential_ = U_eff

        k = min(max(2, int(self.k_neighbors)), n_samples - 1)
        knn = kneighbors_graph(X, n_neighbors=k, mode="distance", include_self=False)
        knn_sym = knn.maximum(knn.T).tocoo()

        # Conformal density-warped edge lengths with 1e-6 floor against division by zero
        rho_mid = 0.5 * (rho_norm[knn_sym.row] + rho_norm[knn_sym.col])
        warped_data = knn_sym.data * np.power(rho_mid + 1e-6, -float(self.gamma))
        graph = csr_matrix((warped_data, (knn_sym.row, knn_sym.col)), shape=(n_samples, n_samples))

        D_geo = shortest_path(graph, directed=False, unweighted=False)

        # Bridge any disconnected k-NN components with a finite Euclidean penalty
        if np.isinf(D_geo).any():
            n_comp, _ = connected_components(graph, directed=False)
            if n_comp > 1:
                finite_vals = D_geo[np.isfinite(D_geo)]
                max_finite = float(np.max(finite_vals)) if finite_vals.size > 0 else 1.0
                euclid = cdist(X, X, metric="euclidean")
                euclid_scale = max(float(np.mean(euclid)), 1e-6)
                penalty = max_finite * (1.0 + euclid / euclid_scale)
                D_geo = np.where(np.isfinite(D_geo), D_geo, penalty)

        # Geodesic density-peak prominence S_i = rho_norm[i] * delta_norm[i]
        order_desc = np.argsort(-rho_norm, kind="stable")
        delta_geo = np.zeros(n_samples, dtype=np.float64)
        for rank, idx in enumerate(order_desc):
            if rank > 0:
                higher = order_desc[:rank]
                delta_geo[idx] = float(np.min(D_geo[idx, higher]))
        if n_samples > 1:
            delta_geo[order_desc[0]] = float(np.max(delta_geo[order_desc[1:]]))

        delta_max = max(float(np.max(delta_geo)), 1e-12)
        delta_norm = delta_geo / delta_max
        prominence = rho_norm * delta_norm

        if self.r_eh is None:
            data_span = float(np.linalg.norm(np.ptp(X, axis=0)))
            r_eh = max(0.10 * data_span, 1.5 * sigma)
        else:
            r_eh = float(self.r_eh)

        # Select sinks ordered by prominence while enforcing event-horizon separation
        prom_order = np.argsort(-prominence, kind="stable")
        selected: list[int] = []

        if self.n_sinks is not None:
            target_k = max(1, min(int(self.n_sinks), n_samples))
            for idx in prom_order:
                if all(np.linalg.norm(X[idx] - X[s]) >= r_eh for s in selected):
                    selected.append(int(idx))
                if len(selected) >= target_k:
                    break
            # If r_eh prevented reaching n_sinks, fill remaining by prominence
            if len(selected) < target_k:
                for idx in prom_order:
                    if int(idx) not in selected:
                        selected.append(int(idx))
                    if len(selected) >= target_k:
                        break
        else:
            prom_thresh = 0.20 if self.prominence_min is None else float(self.prominence_min)
            for idx in prom_order:
                if prominence[idx] < prom_thresh and len(selected) >= 1:
                    continue
                if all(np.linalg.norm(X[idx] - X[s]) >= r_eh for s in selected):
                    selected.append(int(idx))
            if not selected:
                selected = [int(order_desc[0])]

        sink_indices = np.array(selected, dtype=np.int64)
        self.sink_indices_ = sink_indices
        self.sinks_ = X[sink_indices].copy()
        self.prominence_ = prominence
        self.effective_sigma_ = sigma
        self.effective_r_eh_ = r_eh

        dist_to_sinks = D_geo[:, sink_indices]
        raw_labels = np.argmin(dist_to_sinks, axis=1)
        self.labels_ = raw_labels.astype(np.int64)

        # Integrate smooth downhill / valley-guided trajectories to each point's sink horizon
        n_steps = max(1, int(self.n_steps))
        traj = np.zeros((n_steps + 1, n_samples, X.shape[1]), dtype=np.float64)
        pos = X.copy()
        traj[0] = pos

        inv_2s2 = 1.0 / (2.0 * sigma * sigma)
        sink_targets = X[sink_indices[raw_labels]]
        capture_r = max(0.35 * r_eh, 0.08)

        for step in range(1, n_steps + 1):
            dist_sink_vec = sink_targets - pos
            dist_to_sink = np.linalg.norm(dist_sink_vec, axis=1)
            active = dist_to_sink > capture_r
            if not np.any(active):
                traj[step:] = pos[None, :, :]
                break

            # Local Gaussian potential-well drift (valley guidance) blended with geodesic target direction
            d2 = cdist(pos[active], X, metric="sqeuclidean")
            W = np.exp(-d2 * inv_2s2)
            # Bias weights toward points belonging to the same basin and closer to its sink
            same_basin = raw_labels[active, None] == raw_labels[None, :]
            W_basin = np.where(same_basin, W, 0.05 * W)
            W_sum = np.maximum(W_basin.sum(axis=1, keepdims=True), 1e-12)
            mean_shift_dir = (W_basin @ X) / W_sum - pos[active]

            sink_dir = dist_sink_vec[active] / np.maximum(dist_to_sink[active, None], 1e-12)
            ms_norm = np.linalg.norm(mean_shift_dir, axis=1, keepdims=True)
            ms_unit = np.where(ms_norm > 1e-12, mean_shift_dir / np.maximum(ms_norm, 1e-12), sink_dir)

            # Early steps follow dense ridge strongly; later steps home into sink horizon
            blend = min(0.75, 0.25 + 0.50 * (step / n_steps))
            direction = (1.0 - blend) * ms_unit + blend * sink_dir
            dir_norm = np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-12)
            step_vec = (direction / dir_norm) * np.minimum(self.step_size, dist_to_sink[active, None])

            pos[active] = pos[active] + step_vec
            traj[step] = pos

        self.trajectories_ = traj

    def _fit_viscous(self, X: np.ndarray) -> None:
        n_samples, n_features = X.shape
        sigma = _auto_bandwidth(X) if self.sigma is None else float(self.sigma)
        _, _, U_eff = compute_kde_potential(X, sigma=sigma)
        self.potential_ = U_eff
        self.effective_sigma_ = sigma

        inv_2s2 = 1.0 / (2.0 * sigma * sigma)
        n_steps = max(1, int(self.n_steps))
        pos = X.copy()
        traj = [pos.copy()]

        for _ in range(n_steps):
            d2 = cdist(pos, X, metric="sqeuclidean")
            W = np.exp(-d2 * inv_2s2)
            denom = np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
            pos_next = (W @ X) / denom
            max_move = float(np.max(np.linalg.norm(pos_next - pos, axis=1)))
            pos = pos_next
            traj.append(pos.copy())
            if max_move < self.tol:
                break

        self.trajectories_ = np.stack(traj, axis=0)

        r_cap = max(0.35 * sigma, 0.05) if self.r_cap is None else float(self.r_cap)
        self.effective_r_cap_ = r_cap

        if self.single_core_capture:
            # Find converged endpoints' densest sink core via KDE on original X evaluated at converged points
            rho_conv, _, _ = compute_kde_potential(X, eval_points=pos, sigma=sigma)
            core_idx = int(np.argmax(rho_conv))
            core_pos = pos[core_idx]
            dist_to_core = np.linalg.norm(pos - core_pos[None, :], axis=1)
            # Capture points that drift into the primary potential sink
            captured = dist_to_core <= max(r_cap, 0.5 * sigma)
            self.labels_ = captured.astype(np.int64)
            self.sinks_ = core_pos[None, :].copy()
            return

        if n_samples == 1:
            self.labels_ = np.zeros(1, dtype=np.int64)
            self.sinks_ = pos.copy()
            return

        raw_labels = fclusterdata(pos, t=r_cap, criterion="distance") - 1
        labels = _relabel_contiguous(raw_labels)
        unique_lbls = np.unique(labels)
        sinks = np.vstack([pos[labels == lbl].mean(axis=0) for lbl in unique_lbls])
        self.labels_ = labels
        self.sinks_ = sinks

    def _fit_newtonian(self, X: np.ndarray) -> None:
        n_samples, n_features = X.shape
        sigma_pot = _auto_bandwidth(X) if self.sigma is None else float(self.sigma)
        _, _, U_eff = compute_kde_potential(X, sigma=sigma_pot)
        self.potential_ = U_eff

        pos = X.copy()
        vel = np.zeros_like(pos)
        masses = np.ones(n_samples, dtype=np.float64)
        uf = _UnionFind(n_samples)

        data_span = float(np.linalg.norm(np.ptp(X, axis=0)))
        r_cap = max(0.05 * data_span, 0.12) if self.r_cap is None else float(self.r_cap)
        self.effective_r_cap_ = r_cap

        n_steps = max(1, int(self.n_steps))
        traj = np.zeros((n_steps + 1, n_samples, n_features), dtype=np.float64)
        traj[0] = pos.copy()

        eps2 = float(self.eps_soft) ** 2
        dt = float(self.dt)

        for step in range(1, n_steps + 1):
            # Active cluster representatives
            roots = np.array([uf.find(i) for i in range(n_samples)], dtype=np.int64)
            unique_roots = np.unique(roots)

            if len(unique_roots) > 1:
                G_t = float(self.G0) * np.exp(-float(self.alpha_decay) * (step - 1) / n_steps)
                r_pos = pos[unique_roots]
                r_vel = vel[unique_roots]
                r_mass = masses[unique_roots]

                # Pairwise displacement diff[a, b] = x_b - x_a
                diff = r_pos[None, :, :] - r_pos[:, None, :]
                dist2 = np.sum(diff * diff, axis=2)
                dist = np.sqrt(dist2)

                inv_r3 = 1.0 / np.power(dist2 + eps2, 1.5)
                np.fill_diagonal(inv_r3, 0.0)
                if self.r_cutoff is not None:
                    inv_r3 = np.where(dist <= float(self.r_cutoff), inv_r3, 0.0)

                mass_prod = r_mass[:, None] * r_mass[None, :]
                force = G_t * np.sum((mass_prod * inv_r3)[:, :, None] * diff, axis=1)
                force -= float(self.k_damp) * r_vel

                # Heuristic m^(-0.5) scaling (between a = F and a = F/m); boosts both pull and -k_damp*v/m^0.5 drag on merged clumps
                accel = force / np.power(r_mass[:, None], 0.5)
                r_vel_new = r_vel + dt * accel
                r_pos_new = r_pos + dt * r_vel_new

                # Inelastic merging within capture radius r_cap
                d_new = cdist(r_pos_new, r_pos_new, metric="euclidean")
                np.fill_diagonal(d_new, np.inf)
                merge_i, merge_j = np.where(np.triu(d_new < r_cap, k=1))

                pos[unique_roots] = r_pos_new
                vel[unique_roots] = r_vel_new

                for a_idx, b_idx in zip(merge_i, merge_j):
                    ra = uf.find(int(unique_roots[a_idx]))
                    rb = uf.find(int(unique_roots[b_idx]))
                    if ra == rb:
                        continue
                    ma, mb = masses[ra], masses[rb]
                    m_tot = ma + mb
                    new_pos = (ma * pos[ra] + mb * pos[rb]) / m_tot
                    new_vel = (ma * vel[ra] + mb * vel[rb]) / m_tot
                    root = uf.union(ra, rb)
                    masses[root] = m_tot
                    pos[root] = new_pos
                    vel[root] = new_vel

            # Sync all member positions to their merged core representative for clean trajectory plots
            roots_after = np.array([uf.find(i) for i in range(n_samples)], dtype=np.int64)
            pos = pos[roots_after]
            vel = vel[roots_after]
            traj[step] = pos.copy()

        final_roots = np.array([uf.find(i) for i in range(n_samples)], dtype=np.int64)
        unique_final, inv = np.unique(final_roots, return_inverse=True)
        counts = np.bincount(inv)

        if self.assign_orphans and np.any(counts >= self.min_cluster_mass):
            heavy_mask = counts >= int(self.min_cluster_mass)
            heavy_indices = np.where(heavy_mask)[0]
            heavy_centers = pos[unique_final[heavy_indices]]
            for c_idx in np.where(~heavy_mask)[0]:
                center_c = pos[unique_final[c_idx]]
                nearest_heavy = heavy_indices[int(np.argmin(np.linalg.norm(heavy_centers - center_c, axis=1)))]
                inv[inv == c_idx] = nearest_heavy

        labels = _relabel_contiguous(inv)
        unique_lbls = np.unique(labels)
        sinks = np.vstack([pos[labels == lbl].mean(axis=0) for lbl in unique_lbls])

        self.labels_ = labels
        self.sinks_ = sinks
        self.trajectories_ = traj

    def _fit_hatamlou_bha(self, X: np.ndarray) -> None:
        rng = np.random.default_rng(self.random_state)
        n_samples, n_features = X.shape
        k = max(1, min(int(self.n_clusters), n_samples))
        n_stars = max(2, int(self.n_stars))
        n_iter = max(1, int(self.n_iter))

        sigma_pot = _auto_bandwidth(X) if self.sigma is None else float(self.sigma)
        _, _, U_eff = compute_kde_potential(X, sigma=sigma_pot)
        self.potential_ = U_eff

        mins = X.min(axis=0)
        maxs = X.max(axis=0)

        # Initialize candidate stars: each star is a (k, n_features) centroid matrix
        stars = np.empty((n_stars, k, n_features), dtype=np.float64)
        for s in range(n_stars):
            idx = rng.choice(n_samples, size=k, replace=False)
            stars[s] = X[idx] + rng.normal(0.0, 0.05, size=(k, n_features))

        def _sse(centroids: np.ndarray) -> float:
            d2 = cdist(X, centroids, metric="sqeuclidean")
            return float(np.sum(np.min(d2, axis=1)))

        costs = np.array([_sse(stars[s]) for s in range(n_stars)], dtype=np.float64)
        bh_idx = int(np.argmin(costs))
        bh_star = stars[bh_idx].copy()
        bh_cost = float(costs[bh_idx])

        for _ in range(n_iter):
            for s in range(n_stars):
                if s == bh_idx:
                    continue
                step_rand = rng.uniform(0.0, 1.0, size=(k, n_features))
                stars[s] = stars[s] + step_rand * (bh_star - stars[s])
                costs[s] = _sse(stars[s])

            new_bh_idx = int(np.argmin(costs))
            if costs[new_bh_idx] < bh_cost:
                bh_idx = new_bh_idx
                bh_star = stars[bh_idx].copy()
                bh_cost = float(costs[bh_idx])

            # Hatamlou (2013) dimensionless event horizon R = (1/f_BH) / sum(1/f_j)
            inv_costs = 1.0 / np.maximum(costs, 1e-12)
            R = inv_costs[bh_idx] / np.sum(inv_costs)

            for s in range(n_stars):
                if s == bh_idx:
                    continue
                dist_to_bh = float(np.linalg.norm(stars[s] - bh_star))
                if dist_to_bh < R:
                    stars[s] = rng.uniform(mins, maxs, size=(k, n_features))
                    costs[s] = _sse(stars[s])

        d2_final = cdist(X, bh_star, metric="sqeuclidean")
        self.labels_ = _relabel_contiguous(np.argmin(d2_final, axis=1))
        self.sinks_ = bh_star.copy()
        self.trajectories_ = None


def run_opytimizer_bh(
    X: np.ndarray,
    n_clusters: int = 3,
    n_agents: int = 20,
    n_iterations: int = 50,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Run Hatamlou Black Hole optimization via ``opytimizer`` if installed, else NumPy fallback.

    Returns
    -------
    labels : ndarray of shape (n_samples,)
    centroids : ndarray of shape (n_clusters, n_features)
    backend : str
        ``"opytimizer"`` or ``"numpy_fallback"``.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    n_features = X_arr.shape[1]
    try:
        from opytimizer import Opytimizer
        from opytimizer.core import Function
        from opytimizer.optimizers.science import BH
        from opytimizer.spaces import SearchSpace

        mins = np.tile(X_arr.min(axis=0), n_clusters)
        maxs = np.tile(X_arr.max(axis=0), n_clusters)

        def _objective(vec: np.ndarray) -> float:
            centroids = vec.reshape(n_clusters, n_features)
            return float(np.sum(np.min(cdist(X_arr, centroids, metric="sqeuclidean"), axis=1)))

        space = SearchSpace(
            n_agents=n_agents,
            n_variables=n_clusters * n_features,
            lower_bound=mins,
            upper_bound=maxs,
        )
        optimizer = BH()
        function = Function(_objective)
        opt = Opytimizer(space, optimizer, function)
        opt.start(n_iterations=n_iterations)
        best_vec = np.asarray(space.best_agent.position, dtype=np.float64).ravel()
        centroids = best_vec.reshape(n_clusters, n_features)
        labels = _relabel_contiguous(np.argmin(cdist(X_arr, centroids, metric="sqeuclidean"), axis=1))
        return labels, centroids, "opytimizer"
    except Exception:
        model = UnifiedBlackHoleClusterer(
            engine="hatamlou_bha",
            n_clusters=n_clusters,
            n_stars=n_agents,
            n_iter=n_iterations,
            random_state=random_state,
        )
        labels = model.fit_predict(X_arr)
        return labels, model.sinks_, "numpy_fallback"
