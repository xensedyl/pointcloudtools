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
