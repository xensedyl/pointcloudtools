"""点云几何体拟合操作。

提供功能：
- 平面拟合：基于 RANSAC 的平面分割，输出平面方程 (ax+by+cz+d=0) 及内点/外点
- 多平面分割：基于 RANSAC 反复提取多个平面，输出每个平面及剩余点云
- 球体拟合：基于 RANSAC 的球面检测，输出球心、半径及内点/外点
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import open3d as o3d


@dataclass(slots=True)
class PlaneFitResult:
    plane_model: np.ndarray
    inlier_indices: np.ndarray
    inlier_ratio: float
    inlier_cloud: o3d.geometry.PointCloud
    outlier_cloud: o3d.geometry.PointCloud


@dataclass(slots=True)
class SphereFitResult:
    center: np.ndarray
    radius: float
    inlier_indices: np.ndarray
    inlier_ratio: float
    inlier_cloud: o3d.geometry.PointCloud
    outlier_cloud: o3d.geometry.PointCloud


@dataclass(slots=True)
class MultiPlaneSegmentationResult:
    plane_models: list[np.ndarray]
    plane_clouds: list[o3d.geometry.PointCloud]
    merged_plane_cloud: o3d.geometry.PointCloud
    remaining_cloud: o3d.geometry.PointCloud
    plane_sizes: np.ndarray
    extracted_point_count: int
    remaining_point_count: int


# ---------------------------------------------------------------------------
# Plane fitting (RANSAC)
# ---------------------------------------------------------------------------

def run_plane_segmentation(
    point_cloud: o3d.geometry.PointCloud,
    distance_threshold: float,
    ransac_n: int,
    num_iterations: int,
) -> PlaneFitResult:
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")

    if distance_threshold <= 0:
        raise ValueError("distance_threshold must be > 0")
    if ransac_n < 3:
        raise ValueError("ransac_n must be >= 3")
    if num_iterations < 1:
        raise ValueError("num_iterations must be >= 1")

    plane_model, inliers = point_cloud.segment_plane(
        distance_threshold=distance_threshold,
        ransac_n=ransac_n,
        num_iterations=num_iterations,
    )

    if len(inliers) == 0:
        raise ValueError("No plane detected. Try increasing distance_threshold.")

    inlier_indices = np.asarray(inliers, dtype=np.int32)
    inlier_cloud = point_cloud.select_by_index(inliers)
    outlier_cloud = point_cloud.select_by_index(inliers, invert=True)
    inlier_ratio = float(inlier_indices.size / max(1, len(point_cloud.points)))

    return PlaneFitResult(
        plane_model=np.asarray(plane_model, dtype=float),
        inlier_indices=inlier_indices,
        inlier_ratio=inlier_ratio,
        inlier_cloud=inlier_cloud,
        outlier_cloud=outlier_cloud,
    )


def _merge_point_clouds(
    clouds: list[o3d.geometry.PointCloud],
) -> o3d.geometry.PointCloud:
    merged = o3d.geometry.PointCloud()
    if not clouds:
        return merged

    points_list: list[np.ndarray] = []
    colors_list: list[np.ndarray] = []
    normals_list: list[np.ndarray] = []
    has_colors = all(cloud.has_colors() for cloud in clouds)
    has_normals = all(cloud.has_normals() for cloud in clouds)

    for cloud in clouds:
        points = np.asarray(cloud.points, dtype=np.float64)
        if points.size == 0:
            continue
        points_list.append(points)
        if has_colors:
            colors_list.append(np.asarray(cloud.colors, dtype=np.float64))
        if has_normals:
            normals_list.append(np.asarray(cloud.normals, dtype=np.float64))

    if not points_list:
        return merged

    merged.points = o3d.utility.Vector3dVector(np.vstack(points_list))
    if has_colors and colors_list:
        merged.colors = o3d.utility.Vector3dVector(np.vstack(colors_list))
    if has_normals and normals_list:
        merged.normals = o3d.utility.Vector3dVector(np.vstack(normals_list))
    return merged


def run_multi_plane_segmentation(
    point_cloud: o3d.geometry.PointCloud,
    distance_threshold: float,
    ransac_n: int,
    num_iterations: int,
    min_plane_points: int,
    max_planes: int,
    random_seed: int = 42,
) -> MultiPlaneSegmentationResult:
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")
    if distance_threshold <= 0:
        raise ValueError("distance_threshold must be > 0")
    if ransac_n < 3:
        raise ValueError("ransac_n must be >= 3")
    if num_iterations < 1:
        raise ValueError("num_iterations must be >= 1")
    if min_plane_points < ransac_n:
        raise ValueError("min_plane_points must be >= ransac_n")
    if max_planes < 1:
        raise ValueError("max_planes must be >= 1")

    remaining_cloud = o3d.geometry.PointCloud(point_cloud)
    plane_models: list[np.ndarray] = []
    plane_clouds: list[o3d.geometry.PointCloud] = []
    plane_sizes: list[int] = []
    rng = np.random.default_rng(random_seed)

    while len(remaining_cloud.points) >= min_plane_points and len(plane_models) < max_planes:
        plane_model, inliers = remaining_cloud.segment_plane(
            distance_threshold=distance_threshold,
            ransac_n=ransac_n,
            num_iterations=num_iterations,
        )

        if len(inliers) < min_plane_points:
            break

        plane_cloud = remaining_cloud.select_by_index(inliers)
        color = rng.uniform(0.0, 1.0, size=3)
        plane_cloud.paint_uniform_color(color.tolist())

        plane_models.append(np.asarray(plane_model, dtype=float))
        plane_clouds.append(plane_cloud)
        plane_sizes.append(int(len(inliers)))
        remaining_cloud = remaining_cloud.select_by_index(inliers, invert=True)

    if not plane_clouds:
        raise ValueError("No planes detected. Try increasing distance_threshold or lowering min_plane_points.")

    merged_plane_cloud = _merge_point_clouds(plane_clouds)

    return MultiPlaneSegmentationResult(
        plane_models=plane_models,
        plane_clouds=plane_clouds,
        merged_plane_cloud=merged_plane_cloud,
        remaining_cloud=remaining_cloud,
        plane_sizes=np.asarray(plane_sizes, dtype=np.int32),
        extracted_point_count=int(sum(plane_sizes)),
        remaining_point_count=int(len(remaining_cloud.points)),
    )


# ---------------------------------------------------------------------------
# Sphere fitting (RANSAC)
# ---------------------------------------------------------------------------

def _fit_sphere_from_points(points: np.ndarray) -> tuple[np.ndarray, float] | None:
    matrix = np.column_stack((2.0 * points, np.ones(points.shape[0])))
    rhs = np.sum(points**2, axis=1)

    try:
        params, _, rank, _ = np.linalg.lstsq(matrix, rhs, rcond=None)
    except np.linalg.LinAlgError:
        return None

    if rank < 4:
        return None

    center = params[:3]
    radius_sq = float(np.dot(center, center) + params[3])
    if radius_sq <= 0:
        return None

    radius = float(np.sqrt(radius_sq))
    if not np.isfinite(radius):
        return None

    return center, radius


def run_sphere_segmentation(
    point_cloud: o3d.geometry.PointCloud,
    distance_threshold: float,
    num_iterations: int,
    min_inliers: int,
) -> SphereFitResult:
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")

    if distance_threshold <= 0:
        raise ValueError("distance_threshold must be > 0")
    if num_iterations < 1:
        raise ValueError("num_iterations must be >= 1")
    if min_inliers < 4:
        raise ValueError("min_inliers must be >= 4")

    points = np.asarray(point_cloud.points)
    num_points = points.shape[0]
    if num_points < 4:
        raise ValueError("At least 4 points are required for sphere fitting.")

    rng = np.random.default_rng(42)

    best_center: np.ndarray | None = None
    best_radius: float = 0.0
    best_inliers = np.array([], dtype=np.int32)

    for _ in range(num_iterations):
        sample_indices = rng.choice(num_points, size=4, replace=False)
        candidate = _fit_sphere_from_points(points[sample_indices])
        if candidate is None:
            continue

        center, radius = candidate
        residual = np.abs(np.linalg.norm(points - center, axis=1) - radius)
        inliers = np.flatnonzero(residual <= distance_threshold).astype(np.int32)

        if inliers.size > best_inliers.size:
            best_center = center
            best_radius = radius
            best_inliers = inliers

    if best_center is None or best_inliers.size < min_inliers:
        raise ValueError("No sphere detected. Try increasing distance_threshold or iterations.")

    refined_candidate = _fit_sphere_from_points(points[best_inliers])
    if refined_candidate is not None:
        refined_center, refined_radius = refined_candidate
        refined_residual = np.abs(np.linalg.norm(points - refined_center, axis=1) - refined_radius)
        refined_inliers = np.flatnonzero(refined_residual <= distance_threshold).astype(np.int32)

        if refined_inliers.size >= best_inliers.size:
            best_center = refined_center
            best_radius = refined_radius
            best_inliers = refined_inliers

    if best_inliers.size < min_inliers:
        raise ValueError("Detected sphere has too few inliers. Lower min_inliers or tune threshold.")

    inlier_cloud = point_cloud.select_by_index(best_inliers.tolist())
    outlier_cloud = point_cloud.select_by_index(best_inliers.tolist(), invert=True)
    inlier_ratio = float(best_inliers.size / max(1, num_points))

    return SphereFitResult(
        center=np.asarray(best_center, dtype=float),
        radius=float(best_radius),
        inlier_indices=best_inliers,
        inlier_ratio=inlier_ratio,
        inlier_cloud=inlier_cloud,
        outlier_cloud=outlier_cloud,
    )
