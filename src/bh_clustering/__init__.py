"""bh_clustering: First-year physics mini-project clustering instruments."""

from .baselines import evaluate_clustering, run_baselines
from .plotting import (
    plot_hematopoiesis_3d_and_markers,
    plot_phase_diagram_heatmap,
    plot_pleiades_kinematics_and_hr,
    plot_potential_and_trajectories_2d,
    plot_voronoi_vs_geodesic_comparison,
)
from .solvers import (
    UnifiedBlackHoleClusterer,
    compute_kde_potential,
    run_opytimizer_bh,
)

__all__ = [
    "UnifiedBlackHoleClusterer",
    "compute_kde_potential",
    "run_opytimizer_bh",
    "evaluate_clustering",
    "run_baselines",
    "plot_potential_and_trajectories_2d",
    "plot_voronoi_vs_geodesic_comparison",
    "plot_phase_diagram_heatmap",
    "plot_pleiades_kinematics_and_hr",
    "plot_hematopoiesis_3d_and_markers",
]
