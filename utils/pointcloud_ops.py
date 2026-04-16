from __future__ import annotations

import colorsys
from dataclasses import dataclass
from typing import Literal

import numpy as np
import open3d as o3d

from .io_utils import clone_point_cloud


@dataclass(slots=True)
class RegistrationResult:
    transformation: np.ndarray
    fitness: float
    inlier_rmse: float
    transformed_source: o3d.geometry.PointCloud


@dataclass(slots=True)
class CoarseRegistrationResult:
    transformation: np.ndarray
    fitness: float
    inlier_rmse: float
    transformed_source: o3d.geometry.PointCloud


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
class CurvatureResult:
    curvature: np.ndarray
    colored_cloud: o3d.geometry.PointCloud
    valid_ratio: float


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


def _ensure_non_empty(point_cloud: o3d.geometry.PointCloud) -> None:
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")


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

    filtered, _ = point_cloud.remove_radius_outlier(nb_points=nb_points, radius=radius)
    return filtered


def apply_pass_through_filter(
    point_cloud: o3d.geometry.PointCloud,
    axis: Literal["x", "y", "z"],
    min_value: float,
    max_value: float,
) -> o3d.geometry.PointCloud:
    _ensure_non_empty(point_cloud)
    if min_value >= max_value:
        raise ValueError("min_value must be smaller than max_value")

    axis_map = {"x": 0, "y": 1, "z": 2}
    axis_index = axis_map[axis]

    points = np.asarray(point_cloud.points)
    mask = (points[:, axis_index] >= min_value) & (points[:, axis_index] <= max_value)
    selected_indices = np.flatnonzero(mask)

    if selected_indices.size == 0:
        raise ValueError("PassThrough result is empty. Please relax the range.")

    return point_cloud.select_by_index(selected_indices.tolist())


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


def apply_voxel_downsample(
    point_cloud: o3d.geometry.PointCloud,
    voxel_size: float,
) -> o3d.geometry.PointCloud:
    _ensure_non_empty(point_cloud)
    if voxel_size <= 0:
        raise ValueError("voxel_size must be > 0")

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

    downsampled = point_cloud.random_down_sample(sampling_ratio=sampling_ratio)
    if downsampled.is_empty():
        raise ValueError("Random downsampling produced an empty cloud. Increase ratio.")

    return downsampled


def run_dbscan_clustering(
    point_cloud: o3d.geometry.PointCloud,
    eps: float,
    min_points: int,
) -> tuple[o3d.geometry.PointCloud, np.ndarray, int]:
    _ensure_non_empty(point_cloud)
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


def _estimate_normals_if_missing(
    point_cloud: o3d.geometry.PointCloud,
    radius: float,
    max_nn: int = 30,
) -> None:
    if point_cloud.has_normals():
        return

    point_cloud.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn)
    )


def _preprocess_for_global_registration(
    point_cloud: o3d.geometry.PointCloud,
    voxel_size: float,
) -> tuple[o3d.geometry.PointCloud, o3d.pipelines.registration.Feature]:
    downsampled = point_cloud.voxel_down_sample(voxel_size)
    if downsampled.is_empty():
        raise ValueError("Coarse registration preprocessing produced an empty cloud.")

    normal_radius = voxel_size * 2.0
    feature_radius = voxel_size * 5.0

    downsampled.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=normal_radius, max_nn=30)
    )

    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        downsampled,
        o3d.geometry.KDTreeSearchParamHybrid(radius=feature_radius, max_nn=100),
    )
    return downsampled, fpfh


def run_global_registration(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    voxel_size: float,
    distance_factor: float = 1.5,
    ransac_n: int = 4,
    max_iteration: int = 100000,
    confidence: float = 0.999,
) -> CoarseRegistrationResult:
    _ensure_non_empty(source)
    _ensure_non_empty(target)

    if voxel_size <= 0:
        raise ValueError("voxel_size must be > 0")
    if distance_factor <= 0:
        raise ValueError("distance_factor must be > 0")
    if ransac_n < 3:
        raise ValueError("ransac_n must be >= 3")
    if max_iteration < 1:
        raise ValueError("max_iteration must be >= 1")
    if not (0 < confidence <= 1):
        raise ValueError("confidence must be in (0, 1]")

    source_down, source_fpfh = _preprocess_for_global_registration(source, voxel_size)
    target_down, target_fpfh = _preprocess_for_global_registration(target, voxel_size)

    distance_threshold = voxel_size * distance_factor

    result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        source_down,
        target_down,
        source_fpfh,
        target_fpfh,
        True,
        distance_threshold,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n,
        [
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance_threshold),
        ],
        o3d.pipelines.registration.RANSACConvergenceCriteria(max_iteration, confidence),
    )

    transformed_source = clone_point_cloud(source)
    transformed_source.transform(result.transformation)

    return CoarseRegistrationResult(
        transformation=np.asarray(result.transformation),
        fitness=float(result.fitness),
        inlier_rmse=float(result.inlier_rmse),
        transformed_source=transformed_source,
    )


def run_icp_registration(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    max_correspondence_distance: float,
    method: Literal["point_to_point", "point_to_plane"],
    max_iteration: int,
    initial_transform: np.ndarray | None = None,
) -> RegistrationResult:
    _ensure_non_empty(source)
    _ensure_non_empty(target)

    if max_correspondence_distance <= 0:
        raise ValueError("max_correspondence_distance must be > 0")
    if max_iteration < 1:
        raise ValueError("max_iteration must be >= 1")
    if method not in {"point_to_point", "point_to_plane"}:
        raise ValueError("method must be 'point_to_point' or 'point_to_plane'")

    source_copy = clone_point_cloud(source)
    target_copy = clone_point_cloud(target)

    if method == "point_to_plane":
        normal_radius = max_correspondence_distance * 2.0
        _estimate_normals_if_missing(source_copy, radius=normal_radius)
        _estimate_normals_if_missing(target_copy, radius=normal_radius)
        estimation = o3d.pipelines.registration.TransformationEstimationPointToPlane()
    else:
        estimation = o3d.pipelines.registration.TransformationEstimationPointToPoint()

    init_transform = np.eye(4) if initial_transform is None else initial_transform
    convergence = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max_iteration)

    result = o3d.pipelines.registration.registration_icp(
        source_copy,
        target_copy,
        max_correspondence_distance,
        init_transform,
        estimation,
        convergence,
    )

    transformed_source = clone_point_cloud(source)
    transformed_source.transform(result.transformation)

    return RegistrationResult(
        transformation=np.asarray(result.transformation),
        fitness=float(result.fitness),
        inlier_rmse=float(result.inlier_rmse),
        transformed_source=transformed_source,
    )


def run_plane_segmentation(
    point_cloud: o3d.geometry.PointCloud,
    distance_threshold: float,
    ransac_n: int,
    num_iterations: int,
) -> PlaneFitResult:
    _ensure_non_empty(point_cloud)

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
    _ensure_non_empty(point_cloud)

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
    _ensure_non_empty(point_cloud)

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


def segment_by_curvature(
    point_cloud: o3d.geometry.PointCloud,
    curvature: np.ndarray,
    threshold: float,
    mode: Literal["high", "low"] = "high",
) -> CurvatureSegmentationResult:
    _ensure_non_empty(point_cloud)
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
    _ensure_non_empty(point_cloud)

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
