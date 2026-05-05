"""点云表面特征计算。

提供功能：
- 法线估计：基于局部邻域 PCA（协方差矩阵特征值分解），提取最小特征值
  对应特征向量作为点法线，并支持多种法线定向方式
- 表面曲率估计：复用同一组 PCA 特征值，计算每个点的曲率值并生成
  Jet 色图着色点云
"""
from __future__ import annotations

import time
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


@dataclass(slots=True)
class ConvexHullResult:
    hull_mesh: o3d.geometry.TriangleMesh
    hull_line_set: o3d.geometry.LineSet
    hull_vertex_cloud: o3d.geometry.PointCloud
    hull_removed_cloud: o3d.geometry.PointCloud
    hull_interior_cloud: o3d.geometry.PointCloud
    hull_highlight_cloud: o3d.geometry.PointCloud
    hull_vertex_indices: np.ndarray
    hull_interior_indices: np.ndarray
    hull_vertex_ratio: float
    hull_interior_ratio: float
    surface_area: float
    volume: float


@dataclass(slots=True)
class BoundingBoxResult:
    aabb: o3d.geometry.AxisAlignedBoundingBox
    obb: o3d.geometry.OrientedBoundingBox
    aabb_line_set: o3d.geometry.LineSet
    obb_line_set: o3d.geometry.LineSet
    aabb_center: np.ndarray
    aabb_vertices: np.ndarray
    aabb_extent: np.ndarray
    aabb_half_extent: np.ndarray
    aabb_min_bound: np.ndarray
    aabb_max_bound: np.ndarray
    aabb_max_extent: float
    obb_center: np.ndarray
    obb_vertices: np.ndarray
    obb_extent: np.ndarray
    obb_min_bound: np.ndarray
    obb_max_bound: np.ndarray
    obb_rotation: np.ndarray


@dataclass(slots=True)
class ISSKeypointResult:
    keypoint_cloud: o3d.geometry.PointCloud
    highlighted_cloud: o3d.geometry.PointCloud
    keypoint_indices: np.ndarray
    keypoint_ratio: float
    computation_ms: float
    salient_radius: float
    non_max_radius: float
    gamma_21: float
    gamma_32: float


@dataclass(slots=True)
class NormalAngleKeypointResult:
    keypoint_cloud: o3d.geometry.PointCloud
    highlighted_cloud: o3d.geometry.PointCloud
    keypoint_indices: np.ndarray
    mean_angles_deg: np.ndarray
    keypoint_ratio: float
    knn_num: int
    angle_threshold_deg: float


@dataclass(slots=True)
class FPFHFeatureResult:
    feature: o3d.pipelines.registration.Feature
    data: np.ndarray
    normal_cloud: o3d.geometry.PointCloud
    dimension: int
    num_points: int
    normal_radius: float
    normal_max_nn: int
    feature_radius: float
    feature_max_nn: int


_BOX_EDGE_INDICES = np.asarray(
    [
        [0, 1],
        [0, 2],
        [0, 3],
        [1, 6],
        [1, 7],
        [2, 5],
        [2, 7],
        [3, 5],
        [3, 6],
        [4, 5],
        [4, 6],
        [4, 7],
    ],
    dtype=np.int32,
)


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


def _angle_between_vectors_deg(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0.0:
        return 0.0
    cos_a = float(np.inner(a, b) / denom)
    cos_a = float(np.clip(cos_a, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_a)))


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


def run_fpfh_feature(
    point_cloud: o3d.geometry.PointCloud,
    *,
    normal_radius: float = 0.01,
    normal_max_nn: int = 30,
    feature_radius: float = 0.02,
    feature_max_nn: int = 100,
) -> FPFHFeatureResult:
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")
    if normal_radius <= 0:
        raise ValueError("normal_radius must be > 0")
    if feature_radius <= 0:
        raise ValueError("feature_radius must be > 0")
    if normal_max_nn < 3:
        raise ValueError("normal_max_nn must be >= 3")
    if feature_max_nn < 3:
        raise ValueError("feature_max_nn must be >= 3")

    normal_cloud = clone_point_cloud(point_cloud)
    normal_cloud.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=float(normal_radius),
            max_nn=int(normal_max_nn),
        )
    )
    feature = o3d.pipelines.registration.compute_fpfh_feature(
        normal_cloud,
        o3d.geometry.KDTreeSearchParamHybrid(
            radius=float(feature_radius),
            max_nn=int(feature_max_nn),
        ),
    )
    data = np.asarray(feature.data, dtype=np.float64)

    return FPFHFeatureResult(
        feature=feature,
        data=data,
        normal_cloud=normal_cloud,
        dimension=int(data.shape[0]),
        num_points=int(data.shape[1]) if data.ndim == 2 else 0,
        normal_radius=float(normal_radius),
        normal_max_nn=int(normal_max_nn),
        feature_radius=float(feature_radius),
        feature_max_nn=int(feature_max_nn),
    )


def _build_box_line_set(
    vertices: np.ndarray,
    color: tuple[float, float, float],
) -> o3d.geometry.LineSet:
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(np.asarray(vertices, dtype=np.float64))
    line_set.lines = o3d.utility.Vector2iVector(_BOX_EDGE_INDICES.copy())
    line_set.colors = o3d.utility.Vector3dVector(
        np.tile(np.asarray(color, dtype=np.float64), (_BOX_EDGE_INDICES.shape[0], 1))
    )
    return line_set


def run_bounding_boxes(
    point_cloud: o3d.geometry.PointCloud,
) -> BoundingBoxResult:
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")

    aabb = point_cloud.get_axis_aligned_bounding_box()
    obb = point_cloud.get_oriented_bounding_box(robust=True)
    aabb.color = (1.0, 0.0, 0.0)
    obb.color = (0.0, 1.0, 0.0)

    aabb_vertices = np.asarray(aabb.get_box_points(), dtype=np.float64)
    obb_vertices = np.asarray(obb.get_box_points(), dtype=np.float64)

    return BoundingBoxResult(
        aabb=aabb,
        obb=obb,
        aabb_line_set=_build_box_line_set(aabb_vertices, (1.0, 0.0, 0.0)),
        obb_line_set=_build_box_line_set(obb_vertices, (0.0, 1.0, 0.0)),
        aabb_center=np.asarray(aabb.get_center(), dtype=np.float64),
        aabb_vertices=aabb_vertices,
        aabb_extent=np.asarray(aabb.get_extent(), dtype=np.float64),
        aabb_half_extent=np.asarray(aabb.get_half_extent(), dtype=np.float64),
        aabb_min_bound=np.asarray(aabb.get_min_bound(), dtype=np.float64),
        aabb_max_bound=np.asarray(aabb.get_max_bound(), dtype=np.float64),
        aabb_max_extent=float(aabb.get_max_extent()),
        obb_center=np.asarray(obb.get_center(), dtype=np.float64),
        obb_vertices=obb_vertices,
        obb_extent=np.asarray(obb.extent, dtype=np.float64),
        obb_min_bound=np.asarray(obb.get_min_bound(), dtype=np.float64),
        obb_max_bound=np.asarray(obb.get_max_bound(), dtype=np.float64),
        obb_rotation=np.asarray(obb.R, dtype=np.float64),
    )


def run_iss_keypoints(
    point_cloud: o3d.geometry.PointCloud,
    *,
    salient_radius: float,
    non_max_radius: float,
    gamma_21: float = 0.8,
    gamma_32: float = 0.5,
) -> ISSKeypointResult:
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")
    if salient_radius <= 0:
        raise ValueError("salient_radius must be > 0")
    if non_max_radius <= 0:
        raise ValueError("non_max_radius must be > 0")
    if not (0.0 < gamma_21 < 1.0):
        raise ValueError("gamma_21 must be between 0 and 1")
    if not (0.0 < gamma_32 < 1.0):
        raise ValueError("gamma_32 must be between 0 and 1")

    tic = time.perf_counter()
    keypoint_cloud = o3d.geometry.keypoint.compute_iss_keypoints(
        point_cloud,
        salient_radius=float(salient_radius),
        non_max_radius=float(non_max_radius),
        gamma_21=float(gamma_21),
        gamma_32=float(gamma_32),
    )
    computation_ms = 1000.0 * (time.perf_counter() - tic)

    keypoint_points = np.asarray(keypoint_cloud.points, dtype=np.float64)
    if keypoint_points.shape[0] == 0:
        raise ValueError("ISS keypoint extraction returned 0 keypoints. Adjust the parameters.")

    keypoint_cloud = clone_point_cloud(keypoint_cloud)
    keypoint_cloud.paint_uniform_color((1.0, 0.0, 0.0))

    kdtree = o3d.geometry.KDTreeFlann(point_cloud)
    matched_indices: list[int] = []
    for point in keypoint_points:
        _, idx, _ = kdtree.search_knn_vector_3d(point, 1)
        if idx:
            matched_indices.append(int(idx[0]))
    keypoint_indices = np.unique(np.asarray(matched_indices, dtype=np.int32))

    num_points = len(point_cloud.points)
    colors = np.tile(np.array([0.0, 1.0, 0.0]), (num_points, 1))
    if keypoint_indices.size > 0:
        colors[keypoint_indices] = np.array([1.0, 0.0, 0.0])
    highlighted_cloud = clone_point_cloud(point_cloud)
    highlighted_cloud.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))

    return ISSKeypointResult(
        keypoint_cloud=keypoint_cloud,
        highlighted_cloud=highlighted_cloud,
        keypoint_indices=keypoint_indices,
        keypoint_ratio=float(keypoint_points.shape[0] / max(1, num_points)),
        computation_ms=float(computation_ms),
        salient_radius=float(salient_radius),
        non_max_radius=float(non_max_radius),
        gamma_21=float(gamma_21),
        gamma_32=float(gamma_32),
    )


def run_normal_angle_keypoints(
    point_cloud: o3d.geometry.PointCloud,
    *,
    knn_num: int = 10,
    angle_threshold_deg: float = 16.0,
) -> NormalAngleKeypointResult:
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")
    if knn_num < 3:
        raise ValueError("knn_num must be >= 3.")
    if angle_threshold_deg < 0.0:
        raise ValueError("angle_threshold_deg must be >= 0.")

    num_points = len(point_cloud.points)
    if num_points <= knn_num:
        raise ValueError("Point count must be larger than knn_num.")

    working_cloud = clone_point_cloud(point_cloud)
    working_cloud.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamKNN(knn=int(knn_num))
    )

    points = np.asarray(working_cloud.points, dtype=np.float64)
    normals = np.asarray(working_cloud.normals, dtype=np.float64)
    tree = o3d.geometry.KDTreeFlann(working_cloud)
    mean_angles_deg = np.zeros(num_points, dtype=np.float64)

    for i in range(num_points):
        _, idx, _ = tree.search_knn_vector_3d(points[i], int(knn_num) + 1)
        current_normal = normals[i]
        angle_values: list[float] = []
        for neighbor_idx in idx[1:]:
            angle_values.append(
                _angle_between_vectors_deg(current_normal, normals[int(neighbor_idx)])
            )
        if angle_values:
            mean_angles_deg[i] = float(np.mean(np.asarray(angle_values, dtype=np.float64)))

    keypoint_indices = np.flatnonzero(mean_angles_deg >= float(angle_threshold_deg)).astype(np.int32)
    if keypoint_indices.size == 0:
        raise ValueError("No keypoints found. Reduce the angle threshold or increase knn_num.")

    keypoint_cloud = point_cloud.select_by_index(keypoint_indices.tolist())
    keypoint_cloud.paint_uniform_color((1.0, 0.0, 0.0))

    colors = np.tile(np.array([0.0, 1.0, 0.0]), (num_points, 1))
    colors[keypoint_indices] = np.array([1.0, 0.0, 0.0])
    highlighted_cloud = clone_point_cloud(point_cloud)
    highlighted_cloud.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))

    return NormalAngleKeypointResult(
        keypoint_cloud=keypoint_cloud,
        highlighted_cloud=highlighted_cloud,
        keypoint_indices=keypoint_indices,
        mean_angles_deg=mean_angles_deg,
        keypoint_ratio=float(keypoint_indices.size / max(1, num_points)),
        knn_num=int(knn_num),
        angle_threshold_deg=float(angle_threshold_deg),
    )


def run_convex_hull(
    point_cloud: o3d.geometry.PointCloud,
) -> ConvexHullResult:
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")

    try:
        hull_mesh, hull_vertex_indices = point_cloud.compute_convex_hull()
    except RuntimeError as exc:
        raise ValueError("Convex hull computation failed for this point cloud.") from exc

    indices = np.asarray(hull_vertex_indices, dtype=np.int32)
    if indices.size == 0:
        raise ValueError("Convex hull contains no vertices.")

    hull_vertex_cloud = point_cloud.select_by_index(indices.tolist())
    hull_removed_cloud = point_cloud.select_by_index(indices.tolist(), invert=True)
    hull_line_set = o3d.geometry.LineSet.create_from_triangle_mesh(hull_mesh)
    hull_line_set.paint_uniform_color((1.0, 0.0, 0.0))
    surface_area = float(hull_mesh.get_surface_area())
    try:
        volume = float(hull_mesh.get_volume())
    except RuntimeError:
        vertices = np.asarray(hull_mesh.vertices, dtype=np.float64)
        triangles = np.asarray(hull_mesh.triangles, dtype=np.int32)
        if triangles.size == 0 or vertices.size == 0:
            volume = 0.0
        else:
            tri_points = vertices[triangles]
            hull_center = vertices.mean(axis=0)
            centered_triangles = tri_points - hull_center
            signed_volumes = (
                np.einsum(
                    "ij,ij->i",
                    centered_triangles[:, 0],
                    np.cross(centered_triangles[:, 1], centered_triangles[:, 2]),
                )
                / 6.0
            )
            volume = float(abs(signed_volumes.sum()))

    points = np.asarray(point_cloud.points, dtype=np.float64)
    interior_indices = np.empty((0,), dtype=np.int32)
    hull_interior_cloud = o3d.geometry.PointCloud()
    if points.shape[0] > 0:
        scene = o3d.t.geometry.RaycastingScene()
        hull_tmesh = o3d.t.geometry.TriangleMesh.from_legacy(hull_mesh)
        scene.add_triangles(hull_tmesh)
        query_points = o3d.core.Tensor(points.astype(np.float32))
        occupancy = scene.compute_occupancy(query_points, nsamples=3).numpy().astype(np.int32)
        boundary_mask = np.zeros(points.shape[0], dtype=bool)
        boundary_mask[indices] = True
        interior_mask = (occupancy == 1) & (~boundary_mask)
        interior_indices = np.flatnonzero(interior_mask).astype(np.int32)
        if interior_indices.size > 0:
            hull_interior_cloud = point_cloud.select_by_index(interior_indices.tolist())

    num_points = len(point_cloud.points)
    colors = np.tile(np.array([0.7, 0.7, 0.7]), (num_points, 1))
    colors[indices] = np.array([1.0, 0.0, 0.0])
    hull_highlight_cloud = clone_point_cloud(point_cloud)
    hull_highlight_cloud.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))

    return ConvexHullResult(
        hull_mesh=hull_mesh,
        hull_line_set=hull_line_set,
        hull_vertex_cloud=hull_vertex_cloud,
        hull_removed_cloud=hull_removed_cloud,
        hull_interior_cloud=hull_interior_cloud,
        hull_highlight_cloud=hull_highlight_cloud,
        hull_vertex_indices=indices,
        hull_interior_indices=interior_indices,
        hull_vertex_ratio=float(indices.size / max(1, len(point_cloud.points))),
        hull_interior_ratio=float(interior_indices.size / max(1, len(point_cloud.points))),
        surface_area=surface_area,
        volume=volume,
    )
