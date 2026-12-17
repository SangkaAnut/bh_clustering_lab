"""Deterministically generate the 5 synthetic 2D CSV datasets for Phase 1, 2, and 4."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_moons

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def build_moons(seed: int = 42) -> pd.DataFrame:
    X, y = make_moons(n_samples=300, noise=0.08, random_state=seed)
    return pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "true_label": y.astype(int)})


def build_anisotropic(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # Tight core (120), tilted elongated valley (140), diffuse outer well (120) -> 380 pts
    c0 = rng.normal(loc=[-2.0, 1.3], scale=[0.22, 0.22], size=(120, 2))
    t = rng.uniform(-1.6, 1.6, size=140)
    c1 = np.column_stack([0.6 + t, -0.5 + 0.7 * t]) + rng.normal(0.0, 0.16, size=(140, 2))
    c2 = rng.normal(loc=[2.2, -1.6], scale=[0.55, 0.40], size=(120, 2))
    X = np.vstack([c0, c1, c2])
    y = np.concatenate([np.zeros(120, int), np.ones(140, int), np.full(120, 2, int)])
    return pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "true_label": y})


def build_y_bifurcation(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 1)
    # Three connected arms meeting near (0, 0), with denser terminal attractor tips (360 pts)
    n_arm = 120
    # Lower stem (class 0)
    r0 = np.power(rng.uniform(0.0, 1.0, size=n_arm), 0.65) * 2.2
    a0 = np.column_stack([rng.normal(0.0, 0.13, size=n_arm), -r0])
    # Upper-left branch (class 1)
    r1 = np.power(rng.uniform(0.0, 1.0, size=n_arm), 0.65) * 2.2
    a1 = np.column_stack([-0.75 * r1, 0.72 * r1]) + rng.normal(0.0, 0.13, size=(n_arm, 2))
    # Upper-right branch (class 2)
    r2 = np.power(rng.uniform(0.0, 1.0, size=n_arm), 0.65) * 2.2
    a2 = np.column_stack([0.75 * r2, 0.72 * r2]) + rng.normal(0.0, 0.13, size=(n_arm, 2))

    # Add concentrated attractor cores at the three branch ends
    a0[-35:] = rng.normal([0.0, -2.1], 0.14, size=(35, 2))
    a1[-35:] = rng.normal([-1.65, 1.58], 0.14, size=(35, 2))
    a2[-35:] = rng.normal([1.65, 1.58], 0.14, size=(35, 2))

    X = np.vstack([a0, a1, a2])
    y = np.concatenate([np.zeros(n_arm, int), np.ones(n_arm, int), np.full(n_arm, 2, int)])
    return pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "true_label": y})


def build_asymmetric_lineage(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 2)
    # Class 0: Wide sweeping C-arc wrapping over and past the myeloid trunk (155 points)
    theta = np.linspace(-0.28 * np.pi, 1.02 * np.pi, 115)
    arc_x = 1.45 + 2.35 * np.cos(theta)
    arc_y = 2.70 * np.sin(theta)
    arc_body = np.column_stack([arc_x, arc_y]) + rng.normal(0.0, 0.08, size=(115, 2))
    arc_core = rng.normal([1.45, 2.70], 0.13, size=(40, 2))
    c_arc = np.vstack([arc_body, arc_core])

    # Class 1 & Class 2: Connected bifurcating myeloid trunk nestled inside (112 + 113 = 225 points)
    t1 = np.power(rng.uniform(0.0, 1.0, size=68), 0.75)
    b1_arm = np.column_stack([-0.65 + 1.85 * t1, 0.08 + 0.85 * t1]) + rng.normal(
        0.0, 0.08, size=(68, 2)
    )
    b1_tip = rng.normal([1.20, 0.93], 0.14, size=(44, 2))
    b1 = np.vstack([b1_arm, b1_tip])

    t2 = np.power(rng.uniform(0.0, 1.0, size=68), 0.75)
    b2_arm = np.column_stack([-0.65 + 2.15 * t2, -0.18 - 1.55 * t2]) + rng.normal(
        0.0, 0.08, size=(68, 2)
    )
    b2_tip = rng.normal([1.50, -1.73], 0.13, size=(45, 2))
    b2 = np.vstack([b2_arm, b2_tip])

    X = np.vstack([c_arc, b1, b2])
    y = np.concatenate([np.zeros(155, int), np.ones(112, int), np.full(113, 2, int)])
    return pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "true_label": y})


def _bounded_gaussian_2d(rng: np.random.Generator, center: list[float], scale: float, n: int, max_r: float) -> np.ndarray:
    pts = []
    while sum(len(p) for p in pts) < n:
        batch = rng.normal(loc=center, scale=scale, size=(n, 2))
        radii = np.linalg.norm(batch - np.asarray(center), axis=1)
        pts.append(batch[radii <= max_r])
    return np.vstack(pts)[:n]


def build_noise_bridges(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 3)
    frames = []
    n_per_basin = 120
    for f_bridge in (0.00, 0.08, 0.18, 0.35):
        left = _bounded_gaussian_2d(rng, [-1.35, 0.0], 0.22, n_per_basin, max_r=0.52)
        right = _bounded_gaussian_2d(rng, [1.35, 0.0], 0.22, n_per_basin, max_r=0.52)
        X_list = [left, right]
        y_list = [np.zeros(n_per_basin, int), np.ones(n_per_basin, int)]

        n_bridge = int(round(2 * n_per_basin * f_bridge))
        if n_bridge > 0:
            # Uniformly spaced bridge points across the neck so both sides are balanced
            bx = rng.uniform(-1.05, 1.05, size=n_bridge)
            by = rng.uniform(-0.18, 0.18, size=n_bridge)
            # Exclude a tiny dead-center band |x| < 0.05 only? No, keep uniform; balance left/right counts
            half = n_bridge // 2
            bx = np.concatenate([
                rng.uniform(-1.05, -0.04, size=half),
                rng.uniform(0.04, 1.05, size=n_bridge - half),
            ])
            bridge = np.column_stack([bx, by])
            by_lbl = (bx >= 0.0).astype(int)
            X_list.append(bridge)
            y_list.append(by_lbl)

        X_all = np.vstack(X_list)
        y_all = np.concatenate(y_list)
        frames.append(
            pd.DataFrame(
                {
                    "x1": X_all[:, 0],
                    "x2": X_all[:, 1],
                    "f_bridge": np.full(len(y_all), f_bridge, dtype=float),
                    "true_label": y_all,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "synthetic_moons.csv": build_moons(42),
        "synthetic_anisotropic.csv": build_anisotropic(42),
        "synthetic_y_bifurcation.csv": build_y_bifurcation(42),
        "synthetic_asymmetric_lineage.csv": build_asymmetric_lineage(42),
        "synthetic_noise_bridges.csv": build_noise_bridges(42),
    }
    for fname, df in outputs.items():
        out_path = DATA_DIR / fname
        df.to_csv(out_path, index=False)
        print(f"Wrote {out_path} ({len(df)} rows)")


if __name__ == "__main__":
    main()
