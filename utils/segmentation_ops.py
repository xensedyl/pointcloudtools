"""点云聚类与分割操作。

提供功能：
- DBSCAN 密度聚类：基于邻域密度自动划分簇，支持噪声点标记
- 曲率阈值分割：按单一阈值筛选高/低曲率区域
- 曲率区间分割：按上下界范围提取指定曲率区间的点
"""
from __future__ import annotations

import colorsys
from dataclasses import dataclass
from typing import Literal

import numpy as np
import open3d as o3d

from .io_utils import clone_point_cloud


@dataclass(slots=True)
class CurvatureSegmentationResult:
    selected_indices: np.ndarray
    selected_cloud: o3d.geometry.PointCloud
    rejected_cloud: o3d.geometry.PointCloud
    colored_cloud: o3d.geometry.PointCloud
    selected_ratio: float
    threshold: float


@dataclass(slots=True)
class CurvatureRangeSegmentationResult:
    selected_indices: np.ndarray
    selected_cloud: o3d.geometry.PointCloud
    rejected_cloud: o3d.geometry.PointCloud
    colored_cloud: o3d.geometry.PointCloud
    selected_ratio_total: float
    selected_ratio_valid: float
    lower_threshold: float
    upper_threshold: float


# ---------------------------------------------------------------------------
# DBSCAN clustering
# ---------------------------------------------------------------------------

def run_dbscan_clustering(
    point_cloud: o3d.geometry.PointCloud,
    eps: float,
    min_points: int,
) -> tuple[o3d.geometry.PointCloud, np.ndarray, int]:
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")
    if eps <= 0:
        raise ValueError("eps must be > 0")
    if min_points < 1:
        raise ValueError("min_points must be >= 1")

    labels = np.asarray(
        point_cloud.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False),
        dtype=np.int32,
    )
    max_label = int(labels.max()) if labels.size else -1
    num_clusters = max_label + 1

    colored = clone_point_cloud(point_cloud)
    cluster_colors = np.zeros((labels.shape[0], 3), dtype=np.float64)

    if num_clusters > 0:
        palette = np.asarray(
            [colorsys.hsv_to_rgb(i / max(1, num_clusters), 0.85, 0.95) for i in range(num_clusters)]
        )
        cluster_mask = labels >= 0
        cluster_colors[cluster_mask] = palette[labels[cluster_mask]]

    noise_mask = labels < 0
    cluster_colors[noise_mask] = np.array([0.5, 0.5, 0.5])

    colored.colors = o3d.utility.Vector3dVector(cluster_colors)
    return colored, labels, num_clusters


# ---------------------------------------------------------------------------
# Curvature-based segmentation
# ---------------------------------------------------------------------------

def segment_by_curvature(
    point_cloud: o3d.geometry.PointCloud,
    curvature: np.ndarray,
    threshold: float,
    mode: Literal["high", "low"] = "high",
) -> CurvatureSegmentationResult:
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")
    if mode not in {"high", "low"}:
        raise ValueError("mode must be 'high' or 'low'")

    num_points = len(point_cloud.points)
    if curvature.shape[0] != num_points:
        raise ValueError("curvature length must match point cloud size")
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")

    valid_mask = curvature > 0
    if not np.any(valid_mask):
        raise ValueError("No valid curvature values. Please compute curvature first.")

    if mode == "high":
        selected_mask = valid_mask & (curvature >= threshold)
    else:
        selected_mask = valid_mask & (curvature <= threshold)

    selected_indices = np.flatnonzero(selected_mask).astype(np.int32)
    if selected_indices.size == 0:
        raise ValueError("Curvature segmentation result is empty. Please relax threshold.")

    selected_cloud = point_cloud.select_by_index(selected_indices.tolist())
    rejected_cloud = point_cloud.select_by_index(selected_indices.tolist(), invert=True)

    colors = np.tile(np.array([0.7, 0.7, 0.7]), (num_points, 1))
    colors[selected_indices] = np.array([0.95, 0.2, 0.2])
    colored_cloud = clone_point_cloud(point_cloud)
    colored_cloud.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))

    return CurvatureSegmentationResult(
        selected_indices=selected_indices,
        selected_cloud=selected_cloud,
        rejected_cloud=rejected_cloud,
        colored_cloud=colored_cloud,
        selected_ratio=float(selected_indices.size / max(1, num_points)),
        threshold=float(threshold),
    )


def segment_by_curvature_range(
    point_cloud: o3d.geometry.PointCloud,
    curvature: np.ndarray,
    lower_threshold: float,
    upper_threshold: float,
) -> CurvatureRangeSegmentationResult:
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")

    num_points = len(point_cloud.points)
    if curvature.shape[0] != num_points:
        raise ValueError("curvature length must match point cloud size")
    if not np.isfinite(lower_threshold) or not np.isfinite(upper_threshold):
        raise ValueError("thresholds must be finite")
    if lower_threshold > upper_threshold:
        raise ValueError("lower_threshold must be <= upper_threshold")

    valid_mask = curvature > 0
    valid_count = int(np.count_nonzero(valid_mask))
    if valid_count == 0:
        raise ValueError("No valid curvature values. Please compute curvature first.")

    selected_mask = (
        valid_mask
        & (curvature >= lower_threshold)
        & (curvature <= upper_threshold)
    )
    selected_indices = np.flatnonzero(selected_mask).astype(np.int32)
    if selected_indices.size == 0:
        raise ValueError("No points in the selected curvature range.")

    selected_cloud = point_cloud.select_by_index(selected_indices.tolist())
    rejected_cloud = point_cloud.select_by_index(selected_indices.tolist(), invert=True)

    colors = np.tile(np.array([0.7, 0.7, 0.7]), (num_points, 1))
    colors[selected_indices] = np.array([0.95, 0.2, 0.2])
    colored_cloud = clone_point_cloud(point_cloud)
    colored_cloud.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))

    return CurvatureRangeSegmentationResult(
        selected_indices=selected_indices,
        selected_cloud=selected_cloud,
        rejected_cloud=rejected_cloud,
        colored_cloud=colored_cloud,
        selected_ratio_total=float(selected_indices.size / max(1, num_points)),
        selected_ratio_valid=float(selected_indices.size / valid_count),
        lower_threshold=float(lower_threshold),
        upper_threshold=float(upper_threshold),
    )
