"""点云滤波、裁剪与下采样操作。

提供功能：
- 离群点移除：统计滤波（Statistical）、半径滤波（Radius）
- 直通滤波：按单轴范围裁剪（PassThrough）
- 轴对齐包围盒裁剪（Axis-Aligned Crop）
- 下采样：体素下采样（Voxel）、均匀下采样（Uniform）、随机下采样（Random）
"""
from __future__ import annotations

from typing import Literal

import numpy as np
import open3d as o3d

from ._pct_backend import HAS_CPP_BACKEND, pct_core


def _ensure_non_empty(point_cloud: o3d.geometry.PointCloud) -> None:
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")


# ---------------------------------------------------------------------------
# Outlier removal
# ---------------------------------------------------------------------------

def apply_statistical_filter(
    point_cloud: o3d.geometry.PointCloud,
    nb_neighbors: int,
    std_ratio: float,
) -> o3d.geometry.PointCloud:
    _ensure_non_empty(point_cloud)
    if nb_neighbors < 1:
        raise ValueError("nb_neighbors must be >= 1")
    if std_ratio <= 0:
        raise ValueError("std_ratio must be > 0")

    if HAS_CPP_BACKEND:
        return pct_core.apply_statistical_filter(point_cloud, int(nb_neighbors), float(std_ratio))

    filtered, _ = point_cloud.remove_statistical_outlier(
        nb_neighbors=nb_neighbors,
        std_ratio=std_ratio,
    )
    return filtered


def apply_radius_filter(
    point_cloud: o3d.geometry.PointCloud,
    nb_points: int,
    radius: float,
) -> o3d.geometry.PointCloud:
    _ensure_non_empty(point_cloud)
    if nb_points < 1:
        raise ValueError("nb_points must be >= 1")
    if radius <= 0:
        raise ValueError("radius must be > 0")

    if HAS_CPP_BACKEND:
        return pct_core.apply_radius_filter(point_cloud, int(nb_points), float(radius))

    filtered, _ = point_cloud.remove_radius_outlier(nb_points=nb_points, radius=radius)
    return filtered


def apply_mean_filter(
    point_cloud: o3d.geometry.PointCloud,
    radius: float,
) -> o3d.geometry.PointCloud:
    _ensure_non_empty(point_cloud)
    if radius <= 0:
        raise ValueError("radius must be > 0")

    points = np.asarray(point_cloud.points, dtype=np.float64)
    if points.shape[0] < 3:
        raise ValueError("Point cloud must contain at least 3 points")

    kdtree = o3d.geometry.KDTreeFlann(point_cloud)
    filtered_points = points.copy()

    for i in range(points.shape[0]):
        k, idx, _ = kdtree.search_radius_vector_3d(point_cloud.points[i], radius)
        if k < 3:
            continue

        neighbors = points[np.asarray(idx, dtype=np.int32)]
        filtered_points[i] = np.mean(neighbors, axis=0)

    filtered_cloud = o3d.geometry.PointCloud(point_cloud)
    filtered_cloud.points = o3d.utility.Vector3dVector(filtered_points)
    if filtered_cloud.is_empty():
        raise ValueError("Mean filtering produced an empty cloud.")

    return filtered_cloud


def apply_median_filter(
    point_cloud: o3d.geometry.PointCloud,
    radius: float,
) -> o3d.geometry.PointCloud:
    _ensure_non_empty(point_cloud)
    if radius <= 0:
        raise ValueError("radius must be > 0")

    points = np.asarray(point_cloud.points, dtype=np.float64)
    if points.shape[0] < 3:
        raise ValueError("Point cloud must contain at least 3 points")

    kdtree = o3d.geometry.KDTreeFlann(point_cloud)
    filtered_points = points.copy()

    for i in range(points.shape[0]):
        k, idx, _ = kdtree.search_radius_vector_3d(point_cloud.points[i], radius)
        if k < 3:
            continue

        neighbors = points[np.asarray(idx, dtype=np.int32)]
        filtered_points[i] = np.median(neighbors, axis=0)

    filtered_cloud = o3d.geometry.PointCloud(point_cloud)
    filtered_cloud.points = o3d.utility.Vector3dVector(filtered_points)
    if filtered_cloud.is_empty():
        raise ValueError("Median filtering produced an empty cloud.")

    return filtered_cloud


def _guided_filter_once(
    point_cloud: o3d.geometry.PointCloud,
    radius: float,
    epsilon: float,
) -> o3d.geometry.PointCloud:
    points = np.asarray(point_cloud.points, dtype=np.float64)
    if points.shape[0] < 3:
        raise ValueError("Point cloud must contain at least 3 points")

    kdtree = o3d.geometry.KDTreeFlann(point_cloud)
    filtered_points = points.copy()

    for i in range(points.shape[0]):
        k, idx, _ = kdtree.search_radius_vector_3d(point_cloud.points[i], radius)
        if k < 3:
            continue

        neighbors = points[np.asarray(idx, dtype=np.int32)]
        mean = np.mean(neighbors, axis=0)
        cov = np.cov(neighbors.T)
        regularized = cov + float(epsilon) * np.eye(3, dtype=np.float64)
        inv_term = np.linalg.inv(regularized)

        affine_a = cov @ inv_term
        affine_b = mean - affine_a @ mean
        filtered_points[i] = affine_a @ points[i] + affine_b

    filtered_cloud = o3d.geometry.PointCloud(point_cloud)
    filtered_cloud.points = o3d.utility.Vector3dVector(filtered_points)
    return filtered_cloud


def apply_guided_filter(
    point_cloud: o3d.geometry.PointCloud,
    radius: float,
    epsilon: float,
    iterations: int = 1,
) -> o3d.geometry.PointCloud:
    _ensure_non_empty(point_cloud)
    if radius <= 0:
        raise ValueError("radius must be > 0")
    if epsilon <= 0:
        raise ValueError("epsilon must be > 0")
    if iterations < 1:
        raise ValueError("iterations must be >= 1")

    filtered_cloud = o3d.geometry.PointCloud(point_cloud)
    for _ in range(int(iterations)):
        filtered_cloud = _guided_filter_once(
            filtered_cloud,
            radius=float(radius),
            epsilon=float(epsilon),
        )

    if filtered_cloud.is_empty():
        raise ValueError("Guided filtering produced an empty cloud.")

    return filtered_cloud


def apply_pass_through_filter(
    point_cloud: o3d.geometry.PointCloud,
    axis: Literal["x", "y", "z"],
    min_value: float,
    max_value: float,
) -> o3d.geometry.PointCloud:
    _ensure_non_empty(point_cloud)
    if min_value >= max_value:
        raise ValueError("min_value must be smaller than max_value")

    if HAS_CPP_BACKEND:
        return pct_core.apply_pass_through_filter(
            point_cloud, str(axis), float(min_value), float(max_value)
        )

    axis_map = {"x": 0, "y": 1, "z": 2}
    axis_index = axis_map[axis]

    points = np.asarray(point_cloud.points)
    mask = (points[:, axis_index] >= min_value) & (points[:, axis_index] <= max_value)
    selected_indices = np.flatnonzero(mask)

    if selected_indices.size == 0:
        raise ValueError("直通滤波结果为空，请放宽筛选范围。")

    return point_cloud.select_by_index(selected_indices.tolist())


# ---------------------------------------------------------------------------
# Cropping
# ---------------------------------------------------------------------------

def apply_axis_aligned_crop(
    point_cloud: o3d.geometry.PointCloud,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    z_min: float,
    z_max: float,
) -> o3d.geometry.PointCloud:
    _ensure_non_empty(point_cloud)

    if x_min >= x_max:
        raise ValueError("x_min must be smaller than x_max")
    if y_min >= y_max:
        raise ValueError("y_min must be smaller than y_max")
    if z_min >= z_max:
        raise ValueError("z_min must be smaller than z_max")

    if HAS_CPP_BACKEND:
        return pct_core.apply_axis_aligned_crop(
            point_cloud,
            float(x_min), float(x_max),
            float(y_min), float(y_max),
            float(z_min), float(z_max),
        )

    points = np.asarray(point_cloud.points)
    mask = (
        (points[:, 0] >= x_min)
        & (points[:, 0] <= x_max)
        & (points[:, 1] >= y_min)
        & (points[:, 1] <= y_max)
        & (points[:, 2] >= z_min)
        & (points[:, 2] <= z_max)
    )
    selected_indices = np.flatnonzero(mask)

    if selected_indices.size == 0:
        raise ValueError("Cropping result is empty. Please relax the bounds.")

    return point_cloud.select_by_index(selected_indices.tolist())


# ---------------------------------------------------------------------------
# Downsampling
# ---------------------------------------------------------------------------

def apply_voxel_downsample(
    point_cloud: o3d.geometry.PointCloud,
    voxel_size: float,
) -> o3d.geometry.PointCloud:
    _ensure_non_empty(point_cloud)
    if voxel_size <= 0:
        raise ValueError("voxel_size must be > 0")

    if HAS_CPP_BACKEND:
        downsampled = pct_core.apply_voxel_downsample(point_cloud, float(voxel_size))
    else:
        downsampled = point_cloud.voxel_down_sample(voxel_size=voxel_size)
    if downsampled.is_empty():
        raise ValueError("Voxel downsampling produced an empty cloud. Reduce voxel size.")

    return downsampled


def apply_uniform_downsample(
    point_cloud: o3d.geometry.PointCloud,
    every_k_points: int,
) -> o3d.geometry.PointCloud:
    _ensure_non_empty(point_cloud)
    if every_k_points < 1:
        raise ValueError("every_k_points must be >= 1")

    if HAS_CPP_BACKEND:
        downsampled = pct_core.apply_uniform_downsample(point_cloud, int(every_k_points))
    else:
        downsampled = point_cloud.uniform_down_sample(every_k_points=every_k_points)
    if downsampled.is_empty():
        raise ValueError("Uniform downsampling produced an empty cloud. Reduce k.")

    return downsampled


def apply_random_downsample(
    point_cloud: o3d.geometry.PointCloud,
    sampling_ratio: float,
) -> o3d.geometry.PointCloud:
    _ensure_non_empty(point_cloud)
    if not (0 < sampling_ratio <= 1):
        raise ValueError("sampling_ratio must be in (0, 1]")

    if HAS_CPP_BACKEND:
        downsampled = pct_core.apply_random_downsample(point_cloud, float(sampling_ratio))
    else:
        downsampled = point_cloud.random_down_sample(sampling_ratio=sampling_ratio)
    if downsampled.is_empty():
        raise ValueError("Random downsampling produced an empty cloud. Increase ratio.")

    return downsampled


def _farthest_point_sample_indices(
    points: np.ndarray,
    sample_count: int,
    random_seed: int = 0,
) -> np.ndarray:
    num_points = points.shape[0]
    if sample_count >= num_points:
        return np.arange(num_points, dtype=np.int32)

    xyz = np.asarray(points[:, :3], dtype=np.float64)
    centroids = np.empty(sample_count, dtype=np.int32)
    distance = np.full(num_points, np.inf, dtype=np.float64)
    rng = np.random.default_rng(random_seed)
    farthest = int(rng.integers(num_points))

    for i in range(sample_count):
        centroids[i] = farthest
        centroid = xyz[farthest]
        dist = np.sum((xyz - centroid) ** 2, axis=1)
        distance = np.minimum(distance, dist)
        farthest = int(np.argmax(distance))

    return centroids


def apply_farthest_point_downsample(
    point_cloud: o3d.geometry.PointCloud,
    sample_count: int,
    random_seed: int = 0,
) -> o3d.geometry.PointCloud:
    _ensure_non_empty(point_cloud)
    if sample_count < 1:
        raise ValueError("sample_count must be >= 1")

    num_points = len(point_cloud.points)
    if sample_count >= num_points:
        return point_cloud.select_by_index(list(range(num_points)))

    points = np.asarray(point_cloud.points, dtype=np.float64)
    selected_indices = _farthest_point_sample_indices(
        points=points,
        sample_count=int(sample_count),
        random_seed=int(random_seed),
    )
    downsampled = point_cloud.select_by_index(selected_indices.tolist())
    if downsampled.is_empty():
        raise ValueError("Farthest point sampling produced an empty cloud.")

    return downsampled


def _vector_angles_deg(reference: np.ndarray, neighbors: np.ndarray) -> np.ndarray:
    reference_norm = float(np.linalg.norm(reference))
    neighbor_norms = np.linalg.norm(neighbors, axis=1)
    denom = reference_norm * neighbor_norms

    cos_angles = np.ones(neighbors.shape[0], dtype=np.float64)
    valid_mask = denom > 0
    if np.any(valid_mask):
        cos_angles[valid_mask] = (
            np.sum(reference * neighbors[valid_mask], axis=1) / denom[valid_mask]
        )

    cos_angles = np.clip(cos_angles, -1.0, 1.0)
    return np.degrees(np.arccos(cos_angles))


def _calculate_normal_angles(
    point_cloud: o3d.geometry.PointCloud,
    normals: np.ndarray,
    knn_num: int,
) -> np.ndarray:
    points = np.asarray(point_cloud.points, dtype=np.float64)
    tree = o3d.geometry.KDTreeFlann(point_cloud)
    normal_angles = np.zeros(points.shape[0], dtype=np.float64)

    for i in range(points.shape[0]):
        _, idx, _ = tree.search_knn_vector_3d(points[i], knn_num + 1)
        if len(idx) <= 1:
            continue
        current_normal = normals[i]
        knn_normals = normals[np.asarray(idx[1:], dtype=np.int32)]
        normal_angles[i] = float(np.mean(_vector_angles_deg(current_normal, knn_normals)))

    return normal_angles


def apply_curvature_aware_downsample(
    point_cloud: o3d.geometry.PointCloud,
    knn_num: int,
    angle_threshold_deg: float,
    high_curvature_every_k: int,
    low_curvature_every_k: int,
) -> o3d.geometry.PointCloud:
    _ensure_non_empty(point_cloud)
    if knn_num < 3:
        raise ValueError("knn_num must be >= 3")
    if angle_threshold_deg < 0:
        raise ValueError("angle_threshold_deg must be >= 0")
    if high_curvature_every_k < 1:
        raise ValueError("high_curvature_every_k must be >= 1")
    if low_curvature_every_k < 1:
        raise ValueError("low_curvature_every_k must be >= 1")
    if high_curvature_every_k > low_curvature_every_k:
        raise ValueError(
            "high_curvature_every_k must be <= low_curvature_every_k so high-curvature areas keep more points"
        )

    num_points = len(point_cloud.points)
    if num_points <= 1:
        raise ValueError("Point cloud must contain at least 2 points")

    effective_knn = min(int(knn_num), num_points - 1)
    if effective_knn < 1:
        raise ValueError("Point cloud must contain more points than knn_num")

    working_cloud = o3d.geometry.PointCloud(point_cloud)
    working_cloud.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamKNN(knn=effective_knn)
    )
    normals = np.asarray(working_cloud.normals, dtype=np.float64)
    normal_angles = _calculate_normal_angles(
        point_cloud=working_cloud,
        normals=normals,
        knn_num=effective_knn,
    )

    high_indices = np.flatnonzero(normal_angles >= float(angle_threshold_deg)).astype(np.int32)
    low_indices = np.flatnonzero(normal_angles < float(angle_threshold_deg)).astype(np.int32)

    selected_parts: list[np.ndarray] = []
    if high_indices.size > 0:
        selected_parts.append(high_indices[:: int(high_curvature_every_k)])
    if low_indices.size > 0:
        selected_parts.append(low_indices[:: int(low_curvature_every_k)])

    if not selected_parts:
        raise ValueError("Curvature-aware downsampling produced an empty cloud.")

    selected_indices = np.unique(np.concatenate(selected_parts))
    downsampled = point_cloud.select_by_index(selected_indices.tolist())
    if downsampled.is_empty():
        raise ValueError("Curvature-aware downsampling produced an empty cloud.")

    return downsampled
