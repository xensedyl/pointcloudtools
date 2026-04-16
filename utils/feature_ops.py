"""点云表面特征计算。

提供功能：
- 表面曲率估计：基于局部邻域 PCA（协方差矩阵特征值分解），
  计算每个点的曲率值并生成 Jet 色图着色点云
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import open3d as o3d

from .io_utils import clone_point_cloud


@dataclass(slots=True)
class CurvatureResult:
    curvature: np.ndarray
    colored_cloud: o3d.geometry.PointCloud
    valid_ratio: float


def _jet_colormap(normalized: np.ndarray) -> np.ndarray:
    r = np.clip(1.5 - np.abs(4.0 * normalized - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * normalized - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * normalized - 1.0), 0.0, 1.0)
    return np.column_stack((r, g, b))


def run_surface_curvature(
    point_cloud: o3d.geometry.PointCloud,
    radius: float,
    min_neighbors: int = 6,
) -> CurvatureResult:
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")

    if radius <= 0:
        raise ValueError("radius must be > 0")
    if min_neighbors < 3:
        raise ValueError("min_neighbors must be >= 3")

    points = np.asarray(point_cloud.points)
    num_points = points.shape[0]
    kdtree = o3d.geometry.KDTreeFlann(point_cloud)
    curvature = np.zeros(num_points, dtype=np.float64)
    valid_mask = np.zeros(num_points, dtype=bool)

    for i in range(num_points):
        _, idx, _ = kdtree.search_radius_vector_3d(point_cloud.points[i], radius)
        if len(idx) < min_neighbors:
            continue

        neighbors = points[idx, :]
        centered = neighbors - neighbors.mean(axis=0, keepdims=True)
        covariance = centered.T @ centered

        eigvals = np.linalg.svd(covariance, compute_uv=False)
        eigvals = np.sort(eigvals)[::-1]
        eig_sum = float(np.sum(eigvals))
        if eig_sum <= 0:
            continue

        curvature[i] = float(eigvals[2] / eig_sum)
        valid_mask[i] = True

    if not np.any(valid_mask):
        raise ValueError("No valid curvature points. Increase radius or reduce min_neighbors.")

    valid_curvature = curvature[valid_mask]
    cmin = float(valid_curvature.min())
    cmax = float(valid_curvature.max())

    if cmax > cmin:
        normalized = (curvature - cmin) / (cmax - cmin)
    else:
        normalized = np.zeros_like(curvature)

    normalized = np.clip(normalized, 0.0, 1.0)
    colors = np.tile(np.array([0.6, 0.6, 0.6]), (num_points, 1))
    colors[valid_mask] = _jet_colormap(normalized[valid_mask])

    colored_cloud = clone_point_cloud(point_cloud)
    colored_cloud.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))

    return CurvatureResult(
        curvature=curvature,
        colored_cloud=colored_cloud,
        valid_ratio=float(np.mean(valid_mask)),
    )
