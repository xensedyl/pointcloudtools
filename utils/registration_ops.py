"""点云配准操作。

提供功能：
- 粗配准：基于 FPFH 特征的 RANSAC / FGR 全局配准、PCA 主轴粗配准
- 精配准：ICP / GICP / 对应点集 SVD 配准
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Literal

import numpy as np
import open3d as o3d

from .io_utils import clone_point_cloud


@dataclass(slots=True)
class RegistrationResult:
    transformation: np.ndarray
    fitness: float
    inlier_rmse: float
    rmse: float
    transformed_source: o3d.geometry.PointCloud


@dataclass(slots=True)
class CoarseRegistrationResult:
    transformation: np.ndarray
    fitness: float
    inlier_rmse: float
    rmse: float
    transformed_source: o3d.geometry.PointCloud


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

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


def _build_icp_loss(
    loss: str,
    scale: float,
) -> o3d.pipelines.registration.RobustKernel:
    if scale <= 0:
        raise ValueError("loss_scale must be > 0")

    if loss == "l2":
        return o3d.pipelines.registration.L2Loss()
    if loss == "l1":
        return o3d.pipelines.registration.L1Loss()
    if loss == "huber":
        return o3d.pipelines.registration.HuberLoss(scale)
    if loss == "cauchy":
        return o3d.pipelines.registration.CauchyLoss(scale)
    if loss == "gm":
        return o3d.pipelines.registration.GMLoss(scale)
    if loss == "tukey":
        return o3d.pipelines.registration.TukeyLoss(scale)
    raise ValueError("loss must be one of: l2, l1, huber, cauchy, gm, tukey")


def _pca_basis(point_cloud: o3d.geometry.PointCloud) -> tuple[np.ndarray, np.ndarray]:
    center, covariance = point_cloud.compute_mean_and_covariance()
    basis, _, _ = np.linalg.svd(covariance)
    return np.asarray(basis, dtype=float), np.asarray(center, dtype=float)


def _evaluate_registration_result(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    transformation: np.ndarray,
    max_correspondence_distance: float,
) -> tuple[float, float]:
    evaluation = o3d.pipelines.registration.evaluate_registration(
        source,
        target,
        max_correspondence_distance,
        transformation,
    )
    return float(evaluation.fitness), float(evaluation.inlier_rmse)


def _point_cloud_distance_rmse(
    transformed_source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
) -> float:
    distances = np.asarray(transformed_source.compute_point_cloud_distance(target), dtype=float)
    if distances.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean(distances * distances)))


def _build_registration_result_from_transform(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    transformation: np.ndarray,
    max_correspondence_distance: float,
) -> RegistrationResult:
    transformed_source = clone_point_cloud(source)
    transformed_source.transform(transformation)
    fitness, inlier_rmse = _evaluate_registration_result(
        source,
        target,
        transformation,
        max_correspondence_distance,
    )
    return RegistrationResult(
        transformation=np.asarray(transformation, dtype=float),
        fitness=fitness,
        inlier_rmse=inlier_rmse,
        rmse=_point_cloud_distance_rmse(transformed_source, target),
        transformed_source=transformed_source,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_global_registration(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    voxel_size: float,
    distance_factor: float = 1.5,
    ransac_n: int = 4,
    max_iteration: int = 100000,
    confidence: float = 0.999,
) -> CoarseRegistrationResult:
    if source.is_empty():
        raise ValueError("Source point cloud is empty.")
    if target.is_empty():
        raise ValueError("Target point cloud is empty.")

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
    rmse = _point_cloud_distance_rmse(transformed_source, target)

    return CoarseRegistrationResult(
        transformation=np.asarray(result.transformation),
        fitness=float(result.fitness),
        inlier_rmse=float(result.inlier_rmse),
        rmse=rmse,
        transformed_source=transformed_source,
    )


def run_fast_global_registration(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    voxel_size: float,
    distance_factor: float = 0.5,
) -> CoarseRegistrationResult:
    if source.is_empty():
        raise ValueError("Source point cloud is empty.")
    if target.is_empty():
        raise ValueError("Target point cloud is empty.")
    if voxel_size <= 0:
        raise ValueError("voxel_size must be > 0")
    if distance_factor <= 0:
        raise ValueError("distance_factor must be > 0")

    source_down, source_fpfh = _preprocess_for_global_registration(source, voxel_size)
    target_down, target_fpfh = _preprocess_for_global_registration(target, voxel_size)
    distance_threshold = voxel_size * distance_factor

    result = o3d.pipelines.registration.registration_fgr_based_on_feature_matching(
        source_down,
        target_down,
        source_fpfh,
        target_fpfh,
        o3d.pipelines.registration.FastGlobalRegistrationOption(
            maximum_correspondence_distance=distance_threshold
        ),
    )

    transformed_source = clone_point_cloud(source)
    transformed_source.transform(result.transformation)
    rmse = _point_cloud_distance_rmse(transformed_source, target)

    return CoarseRegistrationResult(
        transformation=np.asarray(result.transformation),
        fitness=float(result.fitness),
        inlier_rmse=float(result.inlier_rmse),
        rmse=rmse,
        transformed_source=transformed_source,
    )


def run_pca_coarse_registration(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    max_correspondence_distance: float,
) -> CoarseRegistrationResult:
    if source.is_empty():
        raise ValueError("Source point cloud is empty.")
    if target.is_empty():
        raise ValueError("Target point cloud is empty.")
    if max_correspondence_distance <= 0:
        raise ValueError("max_correspondence_distance must be > 0")

    source_basis, source_center = _pca_basis(source)
    target_basis, target_center = _pca_basis(target)

    best_transformation: np.ndarray | None = None
    best_mean_distance = np.inf

    for signs in product((-1.0, 1.0), repeat=3):
        sign_matrix = np.diag(np.asarray(signs, dtype=float))
        signed_source_basis = source_basis @ sign_matrix
        rotation = target_basis @ signed_source_basis.T
        if np.linalg.det(rotation) <= 0:
            continue

        translation = target_center - rotation @ source_center
        transformation = np.eye(4)
        transformation[:3, :3] = rotation
        transformation[:3, 3] = translation

        transformed_source = clone_point_cloud(source)
        transformed_source.transform(transformation)
        distances = np.asarray(transformed_source.compute_point_cloud_distance(target), dtype=float)
        mean_distance = float(np.mean(distances)) if distances.size else np.inf
        if mean_distance < best_mean_distance:
            best_mean_distance = mean_distance
            best_transformation = transformation

    if best_transformation is None:
        raise ValueError("PCA coarse registration failed to build a valid rotation.")

    transformed_source = clone_point_cloud(source)
    transformed_source.transform(best_transformation)
    rmse = _point_cloud_distance_rmse(transformed_source, target)
    fitness, inlier_rmse = _evaluate_registration_result(
        source,
        target,
        best_transformation,
        max_correspondence_distance,
    )

    return CoarseRegistrationResult(
        transformation=np.asarray(best_transformation),
        fitness=fitness,
        inlier_rmse=inlier_rmse,
        rmse=rmse,
        transformed_source=transformed_source,
    )


def run_icp_registration(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    max_correspondence_distance: float,
    method: Literal["point_to_point", "point_to_plane", "robust_point_to_plane", "generalized_icp"],
    max_iteration: int,
    initial_transform: np.ndarray | None = None,
    loss: str = "l2",
    loss_scale: float = 1.0,
) -> RegistrationResult:
    if source.is_empty():
        raise ValueError("Source point cloud is empty.")
    if target.is_empty():
        raise ValueError("Target point cloud is empty.")

    if max_correspondence_distance <= 0:
        raise ValueError("max_correspondence_distance must be > 0")
    if max_iteration < 1:
        raise ValueError("max_iteration must be >= 1")
    if method not in {"point_to_point", "point_to_plane", "robust_point_to_plane", "generalized_icp"}:
        raise ValueError(
            "method must be 'point_to_point', 'point_to_plane', 'robust_point_to_plane', or 'generalized_icp'"
        )

    source_copy = clone_point_cloud(source)
    target_copy = clone_point_cloud(target)

    if method in {"point_to_plane", "robust_point_to_plane"}:
        normal_radius = max_correspondence_distance * 2.0
        _estimate_normals_if_missing(source_copy, radius=normal_radius)
        _estimate_normals_if_missing(target_copy, radius=normal_radius)
        if method == "robust_point_to_plane":
            robust_kernel = _build_icp_loss(str(loss), float(loss_scale))
            estimation = o3d.pipelines.registration.TransformationEstimationPointToPlane(robust_kernel)
        else:
            estimation = o3d.pipelines.registration.TransformationEstimationPointToPlane()
    else:
        estimation = o3d.pipelines.registration.TransformationEstimationPointToPoint()

    init_transform = np.eye(4) if initial_transform is None else initial_transform
    convergence = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max_iteration)

    if method == "generalized_icp":
        result = o3d.pipelines.registration.registration_generalized_icp(
            source_copy,
            target_copy,
            max_correspondence_distance,
            init_transform,
            o3d.pipelines.registration.TransformationEstimationForGeneralizedICP(),
            convergence,
        )
    else:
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
    rmse = _point_cloud_distance_rmse(transformed_source, target)

    return RegistrationResult(
        transformation=np.asarray(result.transformation),
        fitness=float(result.fitness),
        inlier_rmse=float(result.inlier_rmse),
        rmse=rmse,
        transformed_source=transformed_source,
    )


def run_robust_icp_registration(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    max_correspondence_distance: float,
    max_iteration: int,
    initial_transform: np.ndarray | None = None,
    loss: str = "l2",
    loss_scale: float = 1.0,
) -> RegistrationResult:
    return run_icp_registration(
        source=source,
        target=target,
        max_correspondence_distance=max_correspondence_distance,
        method="robust_point_to_plane",
        max_iteration=max_iteration,
        initial_transform=initial_transform,
        loss=loss,
        loss_scale=loss_scale,
    )


def run_cauchy_point_to_plane_icp_registration(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    max_correspondence_distance: float,
    max_iteration: int,
    sigma: float = 0.5,
    initial_transform: np.ndarray | None = None,
) -> RegistrationResult:
    return run_icp_registration(
        source=source,
        target=target,
        max_correspondence_distance=max_correspondence_distance,
        method="robust_point_to_plane",
        max_iteration=max_iteration,
        initial_transform=initial_transform,
        loss="cauchy",
        loss_scale=float(sigma),
    )


def run_l1_point_to_plane_icp_registration(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    max_correspondence_distance: float,
    max_iteration: int,
    initial_transform: np.ndarray | None = None,
) -> RegistrationResult:
    return run_icp_registration(
        source=source,
        target=target,
        max_correspondence_distance=max_correspondence_distance,
        method="robust_point_to_plane",
        max_iteration=max_iteration,
        initial_transform=initial_transform,
        loss="l1",
        loss_scale=1.0,
    )


def run_gm_point_to_plane_icp_registration(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    max_correspondence_distance: float,
    max_iteration: int,
    sigma: float = 0.5,
    initial_transform: np.ndarray | None = None,
) -> RegistrationResult:
    return run_icp_registration(
        source=source,
        target=target,
        max_correspondence_distance=max_correspondence_distance,
        method="robust_point_to_plane",
        max_iteration=max_iteration,
        initial_transform=initial_transform,
        loss="gm",
        loss_scale=float(sigma),
    )


def run_huber_point_to_plane_icp_registration(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    max_correspondence_distance: float,
    max_iteration: int,
    sigma: float = 0.5,
    initial_transform: np.ndarray | None = None,
) -> RegistrationResult:
    return run_icp_registration(
        source=source,
        target=target,
        max_correspondence_distance=max_correspondence_distance,
        method="robust_point_to_plane",
        max_iteration=max_iteration,
        initial_transform=initial_transform,
        loss="huber",
        loss_scale=float(sigma),
    )


def run_gicp_registration(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    max_correspondence_distance: float,
    max_iteration: int,
    initial_transform: np.ndarray | None = None,
) -> RegistrationResult:
    return run_icp_registration(
        source=source,
        target=target,
        max_correspondence_distance=max_correspondence_distance,
        method="generalized_icp",
        max_iteration=max_iteration,
        initial_transform=initial_transform,
    )


def run_corresponding_points_svd_registration(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    max_correspondence_distance: float,
) -> RegistrationResult:
    if source.is_empty():
        raise ValueError("Source point cloud is empty.")
    if target.is_empty():
        raise ValueError("Target point cloud is empty.")
    if max_correspondence_distance <= 0:
        raise ValueError("max_correspondence_distance must be > 0")

    source_points = np.asarray(source.points, dtype=float)
    target_points = np.asarray(target.points, dtype=float)
    if source_points.shape != target_points.shape:
        raise ValueError("Source and target must have the same number of corresponding points.")
    if source_points.shape[0] < 3:
        raise ValueError("At least 3 corresponding points are required.")

    source_center = np.mean(source_points, axis=0)
    target_center = np.mean(target_points, axis=0)
    source_centered = source_points - source_center
    target_centered = target_points - target_center
    covariance = target_centered.T @ source_centered / float(source_points.shape[0])
    u, _, vh = np.linalg.svd(covariance)
    rotation = u @ vh
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1.0
        rotation = u @ vh

    translation = target_center - rotation @ source_center
    transformation = np.eye(4)
    transformation[:3, :3] = rotation
    transformation[:3, 3] = translation

    return _build_registration_result_from_transform(
        source=source,
        target=target,
        transformation=transformation,
        max_correspondence_distance=max_correspondence_distance,
    )
