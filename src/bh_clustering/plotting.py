"""Academic Matplotlib visualization helpers for first-year lab exploration."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from .solvers import UnifiedBlackHoleClusterer, compute_kde_potential

_PALETTE = [
    "#1f77b4",
    "#d95f02",
    "#2ca02c",
    "#7570b3",
    "#e7298a",
    "#66a61e",
    "#a6761d",
    "#666666",
]


def _color_for_labels(labels: np.ndarray) -> list[str]:
    return [_PALETTE[int(lbl) % len(_PALETTE)] if lbl >= 0 else "#999999" for lbl in labels]


def plot_potential_and_trajectories_2d(
    X: np.ndarray,
    model: UnifiedBlackHoleClusterer,
    title: str = "Effective Potential Landscape and Particle Trajectories",
    max_trajectories: int = 80,
) -> Figure:
    """Plot 2D potential contours U_eff(x), particle trajectories, and black hole capture circles."""
    X_arr = np.asarray(X, dtype=np.float64)
    fig, ax = plt.subplots(figsize=(7.2, 5.6), facecolor="white")
    ax.set_facecolor("white")

    pad_x = 0.12 * max(float(np.ptp(X_arr[:, 0])), 1e-3)
    pad_y = 0.12 * max(float(np.ptp(X_arr[:, 1])), 1e-3)
    gx = np.linspace(X_arr[:, 0].min() - pad_x, X_arr[:, 0].max() + pad_x, 90)
    gy = np.linspace(X_arr[:, 1].min() - pad_y, X_arr[:, 1].max() + pad_y, 90)
    XX, YY = np.meshgrid(gx, gy)
    grid_pts = np.column_stack([XX.ravel(), YY.ravel()])

    sigma = getattr(model, "effective_sigma_", None) or model.sigma or 0.30
    _, _, U_grid = compute_kde_potential(X_arr, eval_points=grid_pts, sigma=float(sigma))
    ZZ = np.clip(U_grid.reshape(XX.shape), 0.0, 8.0)

    cf = ax.contourf(XX, YY, ZZ, levels=18, cmap="Greys", alpha=0.35)
    ax.contour(XX, YY, ZZ, levels=10, colors="#888888", linewidths=0.5, alpha=0.55)
    cbar = fig.colorbar(cf, ax=ax, pad=0.02)
    cbar.set_label(r"Effective potential $U_{\mathrm{eff}}(\mathbf{x}) = -\ln \tilde{\rho}(\mathbf{x})$")

    colors = _color_for_labels(model.labels_)
    ax.scatter(X_arr[:, 0], X_arr[:, 1], c=colors, s=26, alpha=0.85, edgecolors="white", linewidths=0.3)

    if getattr(model, "trajectories_", None) is not None:
        traj = model.trajectories_
        n_pts = traj.shape[1]
        step = max(1, n_pts // max_trajectories)
        for idx in range(0, n_pts, step):
            ax.plot(traj[:, idx, 0], traj[:, idx, 1], color="#333333", alpha=0.25, linewidth=0.9)

    r_circle = getattr(model, "effective_r_eh_", None) or getattr(model, "effective_r_cap_", None) or 0.25
    if getattr(model, "sinks_", None) is not None:
        for s_idx, sink in enumerate(model.sinks_):
            ax.scatter(
                sink[0],
                sink[1],
                marker="*",
                s=220,
                color="black",
                edgecolors="white",
                linewidths=0.8,
                zorder=6,
                label="Black hole sink" if s_idx == 0 else None,
            )
            circ = Circle(
                (sink[0], sink[1]),
                radius=float(r_circle),
                fill=False,
                linestyle="--",
                linewidth=1.3,
                edgecolor="black",
                alpha=0.85,
                zorder=5,
            )
            ax.add_patch(circ)

    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_title(title)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)
    fig.tight_layout()
    return fig


def plot_voronoi_vs_geodesic_comparison(
    X: np.ndarray,
    labels_linear: np.ndarray,
    model_physics: UnifiedBlackHoleClusterer,
    linear_title: str = "Straight-Line Centroid Cut (KMeans / Hatamlou BHA)",
    physics_title: str = "Geodesic Black Hole Capture",
) -> Figure:
    """Compare straight-line Voronoi cuts side-by-side against curved valley capture."""
    X_arr = np.asarray(X, dtype=np.float64)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), facecolor="white")

    axes[0].scatter(
        X_arr[:, 0],
        X_arr[:, 1],
        c=_color_for_labels(labels_linear),
        s=24,
        alpha=0.85,
        edgecolors="white",
        linewidths=0.3,
    )
    axes[0].set_title(linear_title)
    axes[0].set_xlabel("$x_1$")
    axes[0].set_ylabel("$x_2$")

    axes[1].scatter(
        X_arr[:, 0],
        X_arr[:, 1],
        c=_color_for_labels(model_physics.labels_),
        s=24,
        alpha=0.85,
        edgecolors="white",
        linewidths=0.3,
    )
    if getattr(model_physics, "trajectories_", None) is not None:
        traj = model_physics.trajectories_
        step = max(1, traj.shape[1] // 60)
        for idx in range(0, traj.shape[1], step):
            axes[1].plot(traj[:, idx, 0], traj[:, idx, 1], color="#222222", alpha=0.22, linewidth=0.8)
    if getattr(model_physics, "sinks_", None) is not None:
        axes[1].scatter(
            model_physics.sinks_[:, 0],
            model_physics.sinks_[:, 1],
            marker="*",
            s=200,
            color="black",
            edgecolors="white",
            linewidths=0.8,
            zorder=6,
        )
    axes[1].set_title(physics_title)
    axes[1].set_xlabel("$x_1$")
    axes[1].set_ylabel("$x_2$")

    fig.tight_layout()
    return fig


def plot_phase_diagram_heatmap(
    x_values: np.ndarray,
    y_values: np.ndarray,
    ari_grid: np.ndarray,
    n_clusters_grid: np.ndarray,
    x_label: str = r"Smoothing width $\sigma$",
    y_label: str = r"Event horizon $r_{\mathrm{eh}}$",
    sigma_crit: float | None = None,
    title: str = "Parameter Phase Diagram: ARI and Cluster Regimes",
) -> Figure:
    """Plot side-by-side 2D phase diagrams of ARI score and discovered cluster count."""
    xv = np.asarray(x_values, dtype=np.float64)
    yv = np.asarray(y_values, dtype=np.float64)
    ari = np.asarray(ari_grid, dtype=np.float64)
    nc = np.asarray(n_clusters_grid, dtype=np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), facecolor="white")
    extent = [xv.min(), xv.max(), yv.min(), yv.max()]

    im0 = axes[0].imshow(ari, origin="lower", aspect="auto", extent=extent, cmap="viridis", vmin=0.0, vmax=1.0)
    axes[0].set_xlabel(x_label)
    axes[0].set_ylabel(y_label)
    axes[0].set_title("Adjusted Rand Index (ARI)")
    fig.colorbar(im0, ax=axes[0], pad=0.02)

    im1 = axes[1].imshow(nc, origin="lower", aspect="auto", extent=extent, cmap="cividis")
    axes[1].set_xlabel(x_label)
    axes[1].set_ylabel(y_label)
    axes[1].set_title("Number of Discovered Sinks")
    fig.colorbar(im1, ax=axes[1], pad=0.02)

    if sigma_crit is not None:
        for ax in axes:
            ax.axvline(float(sigma_crit), color="#d62728", linestyle="--", linewidth=1.6, label=rf"$\sigma_{{\mathrm{{crit}}}}={sigma_crit:.3f}$")
            ax.legend(loc="upper right", frameon=True)

    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    return fig


def plot_pleiades_kinematics_and_hr(
    df: pd.DataFrame,
    pred_labels: np.ndarray,
    cluster_label: int = 1,
    title: str = "Gaia DR3 Pleiades Kinematic Capture and Withheld HR Diagram",
) -> Figure:
    """Pair (pmra, pmdec) proper-motion sink capture with withheld color-magnitude check."""
    labels = np.asarray(pred_labels)
    is_member = labels == int(cluster_label)

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2), facecolor="white")

    axes[0].scatter(
        df.loc[~is_member, "pmra"],
        df.loc[~is_member, "pmdec"],
        s=10,
        color="#bbbbbb",
        alpha=0.55,
        label="Field stars",
    )
    axes[0].scatter(
        df.loc[is_member, "pmra"],
        df.loc[is_member, "pmdec"],
        s=18,
        color="#1f77b4",
        alpha=0.85,
        label="Captured cluster core",
    )
    axes[0].set_xlabel(r"$\mu_{\alpha*}$ (mas/yr)")
    axes[0].set_ylabel(r"$\mu_{\delta}$ (mas/yr)")
    axes[0].set_title("Proper-Motion Space")
    axes[0].legend(loc="best", frameon=True)

    axes[1].scatter(
        df.loc[~is_member, "bp_rp"],
        df.loc[~is_member, "abs_mag_g"],
        s=10,
        color="#bbbbbb",
        alpha=0.45,
        label="Field stars",
    )
    axes[1].scatter(
        df.loc[is_member, "bp_rp"],
        df.loc[is_member, "abs_mag_g"],
        s=18,
        color="#d95f02",
        alpha=0.88,
        label="Captured candidates",
    )
    axes[1].invert_yaxis()
    axes[1].set_xlabel(r"Gaia color $G_{\mathrm{BP}} - G_{\mathrm{RP}}$ (mag)")
    axes[1].set_ylabel(r"Absolute magnitude $M_G$ (mag)")
    axes[1].set_title("Withheld HR Diagram Consistency Check")
    axes[1].legend(loc="best", frameon=True)

    fig.suptitle(title, y=1.01)
    fig.tight_layout()
    return fig


def plot_hematopoiesis_3d_and_markers(
    df: pd.DataFrame,
    pred_labels: np.ndarray,
    title: str = "Mouse Hematopoiesis (Paul15): Diffusion Lineages and Withheld Markers",
) -> Figure:
    """Plot 3D diffusion coordinates (dc1, dc2, dc3), 2D ForceAtlas2 layout, and marker genes."""
    labels = np.asarray(pred_labels)
    colors = _color_for_labels(labels)

    fig = plt.figure(figsize=(14.5, 4.8), facecolor="white")

    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    ax1.scatter(df["dc1"], df["dc2"], df["dc3"], c=colors, s=12, alpha=0.8)
    ax1.set_xlabel("DC 1")
    ax1.set_ylabel("DC 2")
    ax1.set_zlabel("DC 3")
    ax1.set_title("3D Diffusion Space")

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.scatter(df["fa1"], df["fa2"], c=colors, s=12, alpha=0.8)
    ax2.set_xlabel("FA 1")
    ax2.set_ylabel("FA 2")
    ax2.set_title("2D ForceAtlas2 View")

    ax3 = fig.add_subplot(1, 3, 3)
    markers = [m for m in ("Gata1", "Mpo", "Irf8") if m in df.columns]
    unique_lbls = sorted(np.unique(labels).tolist())
    x_pos = np.arange(len(unique_lbls))
    width = 0.25
    for m_idx, marker in enumerate(markers):
        means = [float(df.loc[labels == lbl, marker].mean()) for lbl in unique_lbls]
        ax3.bar(
            x_pos + (m_idx - 1) * width,
            means,
            width=width,
            label=marker,
            color=_PALETTE[m_idx],
            alpha=0.9,
        )
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([f"C{lbl}" for lbl in unique_lbls])
    ax3.set_ylabel("Mean log-expression")
    ax3.set_title("Withheld Lineage Markers")
    if markers:
        ax3.legend(loc="best", frameon=True)

    fig.suptitle(title, y=1.01)
    fig.tight_layout()
    return fig
