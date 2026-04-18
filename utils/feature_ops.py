"""点云表面特征计算。

提供功能：
- 法线估计：基于局部邻域 PCA（协方差矩阵特征值分解），提取最小特征值
  对应特征向量作为点法线，并支持多种法线定向方式
- 表面曲率估计：复用同一组 PCA 特征值，计算每个点的曲率值并生成
  Jet 色图着色点云
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import open3d as o3d

from .io_utils import clone_point_cloud

NormalOrientationMethod = Literal[
    "point_cloud_center",
    "align_direction",
    "camera_location",
    "consistent_tangent_plane",
]


@dataclass(slots=True)
class NormalEstimationResult:
    normals: np.ndarray
    normal_cloud: o3d.geometry.PointCloud
    valid_ratio: float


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


def _validate_feature_params(
    radius: float,
    min_neighbors: int,
    max_neighbors: int | None,
) -> None:
    if radius <= 0:
        raise ValueError("radius must be > 0")
    if min_neighbors < 3:
        raise ValueError("min_neighbors must be >= 3")
    if max_neighbors is not None and max_neighbors < min_neighbors:
        raise ValueError("max_neighbors must be >= min_neighbors")


def _search_neighbor_indices(
    kdtree: o3d.geometry.KDTreeFlann,
    query_point: np.ndarray,
    radius: float,
    max_neighbors: int | None,
) -> list[int]:
    if max_neighbors is None:
        _, idx, _ = kdtree.search_radius_vector_3d(query_point, radius)
    else:
        _, idx, _ = kdtree.search_hybrid_vector_3d(query_point, radius, max_neighbors)
    return idx


def _orient_normal(
    normal: np.ndarray,
    point: np.ndarray,
    cloud_center: np.ndarray,
) -> np.ndarray:
    direction = point - cloud_center
    if np.linalg.norm(direction) > 1e-12 and float(np.dot(normal, direction)) < 0.0:
        return -normal
    return normal


def _coerce_vector3(
    value: np.ndarray | list[float] | tuple[float, float, float] | None,
    *,
    name: str,
    default: tuple[float, float, float],
    allow_zero: bool,
) -> np.ndarray:
    raw = default if value is None else value
    vector = np.asarray(raw, dtype=np.float64)
    if vector.shape != (3,):
        raise ValueError(f"{name} must be a 3D vector")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain only finite values")
    if not allow_zero and float(np.linalg.norm(vector)) <= 0.0:
        raise ValueError(f"{name} must not be the zero vector")
    return vector


def _compute_local_pca_features(
    point_cloud: o3d.geometry.PointCloud,
    radius: float,
    min_neighbors: int = 6,
    max_neighbors: int | None = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")

    _validate_feature_params(
        radius=radius,
        min_neighbors=min_neighbors,
        max_neighbors=max_neighbors,
    )

    points = np.asarray(point_cloud.points)
    num_points = points.shape[0]
    kdtree = o3d.geometry.KDTreeFlann(point_cloud)
    cloud_center = np.asarray(point_cloud.get_center(), dtype=np.float64)

    normals = np.zeros((num_points, 3), dtype=np.float64)
    curvature = np.zeros(num_points, dtype=np.float64)
    valid_mask = np.zeros(num_points, dtype=bool)

    for i in range(num_points):
        idx = _search_neighbor_indices(
            kdtree=kdtree,
            query_point=points[i],
            radius=radius,
            max_neighbors=max_neighbors,
        )
        if len(idx) < min_neighbors:
            continue

        neighbors = points[idx, :]
        centered = neighbors - neighbors.mean(axis=0, keepdims=True)
        covariance = (centered.T @ centered) / max(len(idx) - 1, 1)

        eigvals, eigvecs = np.linalg.eigh(covariance)
        eigvals = np.clip(eigvals, 0.0, None)
        eig_sum = float(np.sum(eigvals))
        if eig_sum <= 0:
            continue

        normal = eigvecs[:, 0]
        normal_norm = float(np.linalg.norm(normal))
        if normal_norm <= 0:
            continue

        normal = normal / normal_norm
        normal = _orient_normal(normal=normal, point=points[i], cloud_center=cloud_center)

        normals[i] = normal
        curvature[i] = float(eigvals[0] / eig_sum)
        valid_mask[i] = True

    if not np.any(valid_mask):
        raise ValueError("No valid feature points. Increase radius or reduce min_neighbors.")

    return normals, curvature, valid_mask, float(np.mean(valid_mask))


def _orient_normals(
    point_cloud: o3d.geometry.PointCloud,
    normals: np.ndarray,
    valid_mask: np.ndarray,
    *,
    orientation_method: NormalOrientationMethod,
    orientation_reference: np.ndarray | list[float] | tuple[float, float, float] | None,
        camera_location: np.ndarray | list[float] | tuple[float, float, float] | None,
        consistent_k: int,
) -> np.ndarray:
    if orientation_method == "point_cloud_center":
        return normals

    valid_indices = np.flatnonzero(valid_mask).astype(np.int32)
    if valid_indices.size == 0:
        raise ValueError("No valid normals available for orientation.")

    oriented_normals = normals.copy()
    valid_cloud = point_cloud.select_by_index(valid_indices.tolist())
    valid_cloud.normals = o3d.utility.Vector3dVector(normals[valid_mask].astype(np.float64))

    if orientation_method == "align_direction":
        direction = _coerce_vector3(
            orientation_reference,
            name="orientation_reference",
            default=(0.0, 0.0, 1.0),
            allow_zero=False,
        )
        valid_cloud.orient_normals_to_align_with_direction(direction)
    elif orientation_method == "camera_location":
        camera = _coerce_vector3(
            camera_location,
            name="camera_location",
            default=(0.0, 0.0, 0.0),
            allow_zero=True,
        )
        valid_cloud.orient_normals_towards_camera_location(camera)
    elif orientation_method == "consistent_tangent_plane":
        if consistent_k < 1:
            raise ValueError("consistent_k must be >= 1")
        if consistent_k >= valid_indices.size:
            raise ValueError("consistent_k must be smaller than the number of valid normal points")
        try:
            valid_cloud.orient_normals_consistent_tangent_plane(int(consistent_k))
        except RuntimeError as exc:
            # Open3D may fail on exactly coplanar/cospherical inputs due to QHull
            # degeneracy. Retry on a lightly jittered copy while keeping the
            # original normals and points untouched in the returned cloud.
            retry_cloud = clone_point_cloud(valid_cloud)
            retry_points = np.asarray(retry_cloud.points, dtype=np.float64).copy()
            extent = np.ptp(retry_points, axis=0)
            jitter_scale = max(float(np.linalg.norm(extent)) * 1e-8, 1e-9)
            rng = np.random.default_rng(0)
            retry_points += rng.normal(scale=jitter_scale, size=retry_points.shape)
            retry_cloud.points = o3d.utility.Vector3dVector(retry_points)
            retry_cloud.normals = o3d.utility.Vector3dVector(
                np.asarray(valid_cloud.normals, dtype=np.float64)
            )
            try:
                retry_cloud.orient_normals_consistent_tangent_plane(int(consistent_k))
            except RuntimeError as retry_exc:
                raise ValueError(
                    "consistent tangent plane orientation failed on this point cloud"
                ) from retry_exc
            valid_cloud.normals = retry_cloud.normals
    else:
        raise ValueError(f"Unsupported orientation method: {orientation_method}")

    oriented_normals[valid_mask] = np.asarray(valid_cloud.normals, dtype=np.float64)
    return oriented_normals


def run_normal_estimation(
    point_cloud: o3d.geometry.PointCloud,
    radius: float,
    min_neighbors: int = 6,
    max_neighbors: int | None = 30,
    orientation_method: NormalOrientationMethod = "point_cloud_center",
    orientation_reference: np.ndarray | list[float] | tuple[float, float, float] | None = None,
    camera_location: np.ndarray | list[float] | tuple[float, float, float] | None = None,
    consistent_k: int = 10,
) -> NormalEstimationResult:
    normals, _, valid_mask, valid_ratio = _compute_local_pca_features(
        point_cloud=point_cloud,
        radius=radius,
        min_neighbors=min_neighbors,
        max_neighbors=max_neighbors,
    )
    normals = _orient_normals(
        point_cloud=point_cloud,
        normals=normals,
        valid_mask=valid_mask,
        orientation_method=orientation_method,
        orientation_reference=orientation_reference,
        camera_location=camera_location,
        consistent_k=consistent_k,
    )

    normal_cloud = clone_point_cloud(point_cloud)
    normal_cloud.normals = o3d.utility.Vector3dVector(normals.astype(np.float64))

    return NormalEstimationResult(
        normals=normals,
        normal_cloud=normal_cloud,
        valid_ratio=valid_ratio,
    )


def run_surface_curvature(
    point_cloud: o3d.geometry.PointCloud,
    radius: float,
    min_neighbors: int = 6,
    max_neighbors: int | None = 30,
) -> CurvatureResult:
    normals, curvature, valid_mask, valid_ratio = _compute_local_pca_features(
        point_cloud=point_cloud,
        radius=radius,
        min_neighbors=min_neighbors,
        max_neighbors=max_neighbors,
    )

    valid_curvature = curvature[valid_mask]
    cmin = float(valid_curvature.min())
    cmax = float(valid_curvature.max())

    if cmax > cmin:
        normalized = (curvature - cmin) / (cmax - cmin)
    else:
        normalized = np.zeros_like(curvature)

    normalized = np.clip(normalized, 0.0, 1.0)
    colors = np.tile(np.array([0.6, 0.6, 0.6]), (curvature.shape[0], 1))
    colors[valid_mask] = _jet_colormap(normalized[valid_mask])

    curvature_cloud = clone_point_cloud(point_cloud)
    curvature_cloud.normals = o3d.utility.Vector3dVector(normals.astype(np.float64))
    curvature_cloud.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))

    return CurvatureResult(
        curvature=curvature,
        colored_cloud=curvature_cloud,
        valid_ratio=valid_ratio,
    )
