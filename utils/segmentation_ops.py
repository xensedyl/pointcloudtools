"""点云聚类与分割操作。

提供功能：
- DBSCAN 密度聚类：基于邻域密度自动划分簇，支持噪声点标记
- KMeans 聚类：基于欧式距离的 K 类划分，返回质心与 inertia
- 欧式聚类：基于半径邻域连通扩展的簇划分
- 快速欧式聚类：基于 hybrid 邻域（半径+最大邻点）连通扩展
- 曲率阈值分割：按单一阈值筛选高/低曲率区域
- 曲率区间分割：按上下界范围提取指定曲率区间的点
"""
from __future__ import annotations

import colorsys
from collections import deque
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


@dataclass(slots=True)
class KMeansResult:
    colored_cloud: o3d.geometry.PointCloud
    labels: np.ndarray
    num_clusters: int
    centroids: np.ndarray
    inertia: float
    n_iterations: int


@dataclass(slots=True)
class EuclideanClusterResult:
    colored_cloud: o3d.geometry.PointCloud
    labels: np.ndarray
    num_clusters: int
    clusters: list[np.ndarray]
    cluster_sizes: np.ndarray


def _colorize_cluster_labels(
    point_cloud: o3d.geometry.PointCloud,
    labels: np.ndarray,
) -> tuple[o3d.geometry.PointCloud, int]:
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
    if np.any(noise_mask):
        cluster_colors[noise_mask] = np.array([0.5, 0.5, 0.5])

    colored.colors = o3d.utility.Vector3dVector(cluster_colors)
    return colored, num_clusters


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
    colored, num_clusters = _colorize_cluster_labels(point_cloud, labels)
    return colored, labels, num_clusters


# ---------------------------------------------------------------------------
# KMeans clustering
# ---------------------------------------------------------------------------

def run_kmeans_clustering(
    point_cloud: o3d.geometry.PointCloud,
    k: int,
    max_iterations: int = 300,
    tolerance: float = 1e-5,
    random_seed: int = 42,
) -> KMeansResult:
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")
    if k < 1:
        raise ValueError("k must be >= 1")
    if max_iterations < 1:
        raise ValueError("max_iterations must be >= 1")
    if tolerance <= 0:
        raise ValueError("tolerance must be > 0")

    points = np.asarray(point_cloud.points, dtype=np.float64)
    n_samples = points.shape[0]
    if k > n_samples:
        raise ValueError("k must be <= number of points")

    rng = np.random.default_rng(random_seed)
    init_indices = rng.choice(n_samples, size=k, replace=False)
    centroids = points[init_indices].copy()

    labels = np.zeros(n_samples, dtype=np.int32)
    n_iterations = 0

    for iteration in range(1, max_iterations + 1):
        diff = points[:, None, :] - centroids[None, :, :]
        dist_sq = np.einsum("nkd,nkd->nk", diff, diff)
        labels = np.argmin(dist_sq, axis=1).astype(np.int32)

        new_centroids = centroids.copy()
        for cluster_id in range(k):
            mask = labels == cluster_id
            if np.any(mask):
                new_centroids[cluster_id] = points[mask].mean(axis=0)
            else:
                farthest_idx = int(np.argmax(np.min(dist_sq, axis=1)))
                new_centroids[cluster_id] = points[farthest_idx]

        shift = np.linalg.norm(new_centroids - centroids, axis=1)
        centroids = new_centroids
        n_iterations = iteration
        if float(np.max(shift)) <= tolerance:
            break

    final_diff = points[:, None, :] - centroids[None, :, :]
    final_dist_sq = np.einsum("nkd,nkd->nk", final_diff, final_diff)
    labels = np.argmin(final_dist_sq, axis=1).astype(np.int32)
    inertia = float(np.sum(np.min(final_dist_sq, axis=1)))

    colored_cloud, num_clusters = _colorize_cluster_labels(point_cloud, labels)
    return KMeansResult(
        colored_cloud=colored_cloud,
        labels=labels,
        num_clusters=num_clusters,
        centroids=centroids,
        inertia=inertia,
        n_iterations=n_iterations,
    )


# ---------------------------------------------------------------------------
# Euclidean clustering
# ---------------------------------------------------------------------------

def run_euclidean_clustering(
    point_cloud: o3d.geometry.PointCloud,
    tolerance: float,
    min_cluster_size: int = 100,
    max_cluster_size: int = 1000000,
) -> EuclideanClusterResult:
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")
    if tolerance <= 0:
        raise ValueError("tolerance must be > 0")
    if min_cluster_size < 1:
        raise ValueError("min_cluster_size must be >= 1")
    if max_cluster_size < min_cluster_size:
        raise ValueError("max_cluster_size must be >= min_cluster_size")

    num_points = len(point_cloud.points)
    processed = np.zeros(num_points, dtype=bool)
    labels = np.full(num_points, fill_value=-1, dtype=np.int32)
    clusters: list[np.ndarray] = []
    next_cluster_label = 0

    kdtree = o3d.geometry.KDTreeFlann(point_cloud)

    for start_idx in range(num_points):
        if processed[start_idx]:
            continue

        processed[start_idx] = True
        queue: deque[int] = deque([start_idx])
        component_indices: list[int] = []

        while queue:
            current_idx = queue.popleft()
            component_indices.append(current_idx)

            k, nn_indices, _ = kdtree.search_radius_vector_3d(
                point_cloud.points[current_idx],
                tolerance,
            )
            if k <= 1:
                continue

            for neighbor_idx in nn_indices:
                if processed[neighbor_idx]:
                    continue
                processed[neighbor_idx] = True
                queue.append(neighbor_idx)

        component_size = len(component_indices)
        if min_cluster_size <= component_size <= max_cluster_size:
            cluster_indices = np.asarray(component_indices, dtype=np.int32)
            labels[cluster_indices] = next_cluster_label
            clusters.append(cluster_indices)
            next_cluster_label += 1

    colored_cloud, num_clusters = _colorize_cluster_labels(point_cloud, labels)
    cluster_sizes = np.asarray([indices.size for indices in clusters], dtype=np.int32)

    return EuclideanClusterResult(
        colored_cloud=colored_cloud,
        labels=labels,
        num_clusters=num_clusters,
        clusters=clusters,
        cluster_sizes=cluster_sizes,
    )


# ---------------------------------------------------------------------------
# Fast Euclidean clustering
# ---------------------------------------------------------------------------

def run_fast_euclidean_clustering(
    point_cloud: o3d.geometry.PointCloud,
    tolerance: float,
    max_n: int = 50,
    min_cluster_size: int = 100,
    max_cluster_size: int = 1000000,
) -> EuclideanClusterResult:
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")
    if tolerance <= 0:
        raise ValueError("tolerance must be > 0")
    if max_n < 1:
        raise ValueError("max_n must be >= 1")
    if min_cluster_size < 1:
        raise ValueError("min_cluster_size must be >= 1")
    if max_cluster_size < min_cluster_size:
        raise ValueError("max_cluster_size must be >= min_cluster_size")

    num_points = len(point_cloud.points)
    processed = np.zeros(num_points, dtype=bool)
    labels = np.full(num_points, fill_value=-1, dtype=np.int32)
    clusters: list[np.ndarray] = []
    next_cluster_label = 0

    kdtree = o3d.geometry.KDTreeFlann(point_cloud)

    for start_idx in range(num_points):
        if processed[start_idx]:
            continue

        processed[start_idx] = True
        queue: deque[int] = deque([start_idx])
        component_indices: list[int] = []

        while queue:
            current_idx = queue.popleft()
            component_indices.append(current_idx)

            k, nn_indices, _ = kdtree.search_hybrid_vector_3d(
                point_cloud.points[current_idx],
                tolerance,
                max_n,
            )
            if k <= 1:
                continue

            for neighbor_idx in nn_indices:
                if processed[neighbor_idx]:
                    continue
                processed[neighbor_idx] = True
                queue.append(neighbor_idx)

        component_size = len(component_indices)
        if min_cluster_size <= component_size <= max_cluster_size:
            cluster_indices = np.asarray(component_indices, dtype=np.int32)
            labels[cluster_indices] = next_cluster_label
            clusters.append(cluster_indices)
            next_cluster_label += 1

    colored_cloud, num_clusters = _colorize_cluster_labels(point_cloud, labels)
    cluster_sizes = np.asarray([indices.size for indices in clusters], dtype=np.int32)

    return EuclideanClusterResult(
        colored_cloud=colored_cloud,
        labels=labels,
        num_clusters=num_clusters,
        clusters=clusters,
        cluster_sizes=cluster_sizes,
    )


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
