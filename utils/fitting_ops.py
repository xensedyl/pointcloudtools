"""点云几何体拟合操作。

提供功能：
- 平面拟合：基于 RANSAC 的平面分割，输出平面方程 (ax+by+cz+d=0) 及内点/外点
- 平面拟合：基于 PCA 最小二乘的平面估计，输出平面方程及阈值内点/外点
- 平面拟合：基于 SVD 最小二乘的平面估计，输出平面方程及阈值内点/外点
- 多平面分割：基于 RANSAC/PCA/SVD 反复提取多个平面，输出每个平面及剩余点云
- 空间直线拟合：基于 RANSAC 的 3D 直线检测，输出方向、过线点及内点/外点
- 空间直线拟合：基于 SVD 或 z 参数方程的最小二乘估计，输出方向、过线点及内点/外点
- 二次曲面拟合：基于最小二乘拟合 z=ax^2+bxy+cy^2+dx+ey+f，输出系数及内点/外点
- 球体拟合：基于 RANSAC 的球面检测，输出球心、半径及内点/外点
- 球体拟合：基于最小二乘的球面估计，输出球心、半径及内点/外点
- 球体拟合：基于非线性最小二乘的球面精化，输出球心、半径及内点/外点
"""
from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
import open3d as o3d
from scipy import optimize as scipy_optimize

try:
    import pyransac3d as pyrsc
except ImportError:  # pragma: no cover - optional dependency
    pyrsc = None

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
    rmse: float | None = None


@dataclass(slots=True)
class LineFitResult:
    direction: np.ndarray
    point_on_line: np.ndarray
    inlier_indices: np.ndarray
    inlier_ratio: float
    inlier_cloud: o3d.geometry.PointCloud
    outlier_cloud: o3d.geometry.PointCloud


@dataclass(slots=True)
class Circle3DFitResult:
    center: np.ndarray
    radius: float
    normal: np.ndarray
    basis_u: np.ndarray
    basis_v: np.ndarray
    inlier_indices: np.ndarray
    inlier_ratio: float
    inlier_cloud: o3d.geometry.PointCloud
    outlier_cloud: o3d.geometry.PointCloud
    rmse: float
    residuals: np.ndarray


@dataclass(slots=True)
class QuadricSurfaceFitResult:
    coefficients: np.ndarray
    dependent_axis: str
    independent_axes: tuple[str, str]
    inlier_indices: np.ndarray
    inlier_ratio: float
    inlier_cloud: o3d.geometry.PointCloud
    outlier_cloud: o3d.geometry.PointCloud
    rmse: float
    residuals: np.ndarray


@dataclass(slots=True)
class MultiPlaneSegmentationResult:
    plane_models: list[np.ndarray]
    plane_clouds: list[o3d.geometry.PointCloud]
    plane_indices: list[np.ndarray]
    merged_plane_cloud: o3d.geometry.PointCloud
    remaining_cloud: o3d.geometry.PointCloud
    plane_sizes: np.ndarray
    extracted_point_count: int
    remaining_point_count: int


@dataclass(slots=True)
class MultiLineSegmentationResult:
    directions: list[np.ndarray]
    points_on_lines: list[np.ndarray]
    line_clouds: list[o3d.geometry.PointCloud]
    line_indices: list[np.ndarray]
    merged_line_cloud: o3d.geometry.PointCloud
    remaining_cloud: o3d.geometry.PointCloud
    line_sizes: np.ndarray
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
    method: str = "open3d",
    random_seed: int = 42,
) -> PlaneFitResult:
    supported_methods = {"open3d", "pyransac3d"}
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")

    if distance_threshold <= 0:
        raise ValueError("distance_threshold must be > 0")
    if method not in supported_methods:
        raise ValueError("method must be one of: open3d, pyransac3d")
    if method == "open3d" and ransac_n < 3:
        raise ValueError("ransac_n must be >= 3")
    if num_iterations < 1:
        raise ValueError("num_iterations must be >= 1")

    if method == "pyransac3d":
        points = np.asarray(point_cloud.points, dtype=np.float64)
        plane_model, inliers = _fit_plane_pyransac3d(
            points,
            distance_threshold=distance_threshold,
            num_iterations=num_iterations,
            random_seed=random_seed,
        )
    else:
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


def run_plane_least_squares_pca(
    point_cloud: o3d.geometry.PointCloud,
    distance_threshold: float,
) -> PlaneFitResult:
    """Fit plane via PCA least-squares and split inliers by distance threshold."""
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")
    if distance_threshold <= 0:
        raise ValueError("distance_threshold must be > 0")

    points = np.asarray(point_cloud.points, dtype=np.float64)
    if points.shape[0] < 3:
        raise ValueError("At least 3 points are required for PCA plane fitting.")

    center, covariance = point_cloud.compute_mean_and_covariance()
    covariance = np.asarray(covariance, dtype=np.float64)
    if covariance.shape != (3, 3):
        raise ValueError("Invalid covariance matrix for PCA plane fitting.")

    try:
        u, _, _ = np.linalg.svd(covariance)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"PCA plane fitting failed: {exc}") from exc

    normal = np.asarray(u[:, 2], dtype=np.float64)
    normal_norm = float(np.linalg.norm(normal))
    if normal_norm <= 1e-12:
        raise ValueError("Degenerate normal in PCA plane fitting.")
    normal = normal / normal_norm

    center = np.asarray(center, dtype=np.float64)
    d = -float(np.dot(normal, center))
    plane_model = np.asarray([normal[0], normal[1], normal[2], d], dtype=np.float64)

    distances = np.abs(points @ normal + d)
    inlier_indices = np.flatnonzero(distances <= distance_threshold).astype(np.int32)
    if inlier_indices.size == 0:
        raise ValueError(
            "No points found near PCA-fitted plane. Try increasing distance_threshold."
        )

    inlier_cloud = point_cloud.select_by_index(inlier_indices.tolist())
    outlier_cloud = point_cloud.select_by_index(inlier_indices.tolist(), invert=True)
    inlier_ratio = float(inlier_indices.size / max(1, points.shape[0]))

    return PlaneFitResult(
        plane_model=plane_model,
        inlier_indices=inlier_indices,
        inlier_ratio=inlier_ratio,
        inlier_cloud=inlier_cloud,
        outlier_cloud=outlier_cloud,
    )


def run_plane_least_squares_svd(
    point_cloud: o3d.geometry.PointCloud,
    distance_threshold: float,
) -> PlaneFitResult:
    """Fit plane via centered-point SVD least-squares and split by distance threshold."""
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")
    if distance_threshold <= 0:
        raise ValueError("distance_threshold must be > 0")

    points = np.asarray(point_cloud.points, dtype=np.float64)
    if points.shape[0] < 3:
        raise ValueError("At least 3 points are required for SVD plane fitting.")

    center = np.asarray(point_cloud.get_center(), dtype=np.float64)
    centered = points - center

    try:
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"SVD plane fitting failed: {exc}") from exc

    normal = np.asarray(vh[-1], dtype=np.float64)
    normal_norm = float(np.linalg.norm(normal))
    if normal_norm <= 1e-12:
        raise ValueError("Degenerate normal in SVD plane fitting.")
    normal = normal / normal_norm

    d = -float(np.dot(normal, center))
    plane_model = np.asarray([normal[0], normal[1], normal[2], d], dtype=np.float64)

    distances = np.abs(points @ normal + d)
    inlier_indices = np.flatnonzero(distances <= distance_threshold).astype(np.int32)
    if inlier_indices.size == 0:
        raise ValueError(
            "No points found near SVD-fitted plane. Try increasing distance_threshold."
        )

    inlier_cloud = point_cloud.select_by_index(inlier_indices.tolist())
    outlier_cloud = point_cloud.select_by_index(inlier_indices.tolist(), invert=True)
    inlier_ratio = float(inlier_indices.size / max(1, points.shape[0]))

    return PlaneFitResult(
        plane_model=plane_model,
        inlier_indices=inlier_indices,
        inlier_ratio=inlier_ratio,
        inlier_cloud=inlier_cloud,
        outlier_cloud=outlier_cloud,
    )


_AXIS_TO_INDEX = {"x": 0, "y": 1, "z": 2}


def _quadric_axes(dependent_axis: str) -> tuple[int, int, int, tuple[str, str]]:
    axis = str(dependent_axis).lower()
    if axis not in _AXIS_TO_INDEX:
        raise ValueError("dependent_axis must be one of: x, y, z")

    if axis == "x":
        return 0, 1, 2, ("y", "z")
    if axis == "y":
        return 1, 0, 2, ("x", "z")
    return 2, 0, 1, ("x", "y")


def _evaluate_quadric_surface(
    points: np.ndarray,
    coefficients: np.ndarray,
    dependent_axis: str = "z",
) -> np.ndarray:
    a, b, c, d, e, f = np.asarray(coefficients, dtype=np.float64)
    _, axis_u, axis_v, _ = _quadric_axes(dependent_axis)
    u = points[:, axis_u]
    v = points[:, axis_v]
    return a * u**2 + b * u * v + c * v**2 + d * u + e * v + f


def run_quadric_surface_fitting(
    point_cloud: o3d.geometry.PointCloud,
    distance_threshold: float,
    dependent_axis: str = "z",
) -> QuadricSurfaceFitResult:
    """Fit one axis as a quadratic function of the other two axes."""
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")
    if distance_threshold <= 0:
        raise ValueError("distance_threshold must be > 0")
    axis_dep, axis_u, axis_v, independent_axes = _quadric_axes(dependent_axis)

    points = np.asarray(point_cloud.points, dtype=np.float64)
    if points.shape[0] < 6:
        raise ValueError("At least 6 points are required for quadric surface fitting.")

    u = points[:, axis_u]
    v = points[:, axis_v]
    target = points[:, axis_dep]
    design = np.column_stack([u**2, u * v, v**2, u, v, np.ones(points.shape[0])])

    try:
        coefficients, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"Quadric surface fitting failed: {exc}") from exc

    if rank < 6:
        raise ValueError("Degenerate point distribution for quadric surface fitting.")

    fitted_values = _evaluate_quadric_surface(points, coefficients, dependent_axis=dependent_axis)
    residuals = target - fitted_values
    abs_residuals = np.abs(residuals)
    inlier_indices = np.flatnonzero(abs_residuals <= distance_threshold).astype(np.int32)
    if inlier_indices.size == 0:
        raise ValueError(
            "No points found near fitted quadric surface. Try increasing distance_threshold."
        )

    inlier_cloud = point_cloud.select_by_index(inlier_indices.tolist())
    outlier_cloud = point_cloud.select_by_index(inlier_indices.tolist(), invert=True)
    inlier_ratio = float(inlier_indices.size / max(1, points.shape[0]))
    rmse = float(np.sqrt(np.mean(residuals**2)))

    return QuadricSurfaceFitResult(
        coefficients=np.asarray(coefficients, dtype=np.float64),
        dependent_axis=str(dependent_axis).lower(),
        independent_axes=independent_axes,
        inlier_indices=inlier_indices,
        inlier_ratio=inlier_ratio,
        inlier_cloud=inlier_cloud,
        outlier_cloud=outlier_cloud,
        rmse=rmse,
        residuals=np.asarray(residuals, dtype=np.float64),
    )


def _fit_line_from_two_points(points: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    direction = points[1] - points[0]
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-12:
        return None
    return direction / norm, points[0]


def _point_to_line_distances(
    points: np.ndarray,
    point_on_line: np.ndarray,
    direction: np.ndarray,
) -> np.ndarray:
    offsets = points - point_on_line
    return np.linalg.norm(np.cross(offsets, direction), axis=1)


def _build_line_result(
    point_cloud: o3d.geometry.PointCloud,
    direction: np.ndarray,
    point_on_line: np.ndarray,
    distance_threshold: float,
    min_inliers: int,
) -> LineFitResult:
    points = np.asarray(point_cloud.points, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)
    direction_norm = float(np.linalg.norm(direction))
    if direction_norm <= 1e-12:
        raise ValueError("Degenerate line direction.")
    direction = direction / direction_norm
    point_on_line = np.asarray(point_on_line, dtype=np.float64)

    distances = _point_to_line_distances(points, point_on_line, direction)
    inlier_indices = np.flatnonzero(distances <= distance_threshold).astype(np.int32)
    if inlier_indices.size < min_inliers:
        raise ValueError("Detected line has too few inliers. Lower min_inliers or tune threshold.")

    inlier_cloud = point_cloud.select_by_index(inlier_indices.tolist())
    outlier_cloud = point_cloud.select_by_index(inlier_indices.tolist(), invert=True)
    inlier_ratio = float(inlier_indices.size / max(1, points.shape[0]))

    return LineFitResult(
        direction=direction,
        point_on_line=point_on_line,
        inlier_indices=inlier_indices,
        inlier_ratio=inlier_ratio,
        inlier_cloud=inlier_cloud,
        outlier_cloud=outlier_cloud,
    )


def _refine_line_from_inliers(points: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    if points.shape[0] < 2:
        return None
    centroid = np.mean(points, axis=0)
    centered = points - centroid
    try:
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    direction = vh[0]
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-12:
        return None
    direction = direction / norm
    return direction, centroid


def run_line_least_squares_svd(
    point_cloud: o3d.geometry.PointCloud,
    distance_threshold: float,
    min_inliers: int = 2,
) -> LineFitResult:
    """Fit a 3D line using centered-point SVD and split inliers by distance."""
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")
    if distance_threshold <= 0:
        raise ValueError("distance_threshold must be > 0")
    if min_inliers < 2:
        raise ValueError("min_inliers must be >= 2")

    points = np.asarray(point_cloud.points, dtype=np.float64)
    if points.shape[0] < 2:
        raise ValueError("At least 2 points are required for line fitting.")

    center = np.asarray(point_cloud.get_center(), dtype=np.float64)
    centered = points - center
    try:
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"SVD line fitting failed: {exc}") from exc

    direction = np.asarray(vh[0], dtype=np.float64)
    return _build_line_result(
        point_cloud=point_cloud,
        direction=direction,
        point_on_line=center,
        distance_threshold=distance_threshold,
        min_inliers=min_inliers,
    )


def run_line_least_squares_z_parameter(
    point_cloud: o3d.geometry.PointCloud,
    distance_threshold: float,
    min_inliers: int = 2,
) -> LineFitResult:
    """Fit x=a*z+b and y=c*z+d, then convert to a 3D line."""
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")
    if distance_threshold <= 0:
        raise ValueError("distance_threshold must be > 0")
    if min_inliers < 2:
        raise ValueError("min_inliers must be >= 2")

    points = np.asarray(point_cloud.points, dtype=np.float64)
    if points.shape[0] < 2:
        raise ValueError("At least 2 points are required for line fitting.")
    if float(np.ptp(points[:, 2])) <= 1e-12:
        raise ValueError("z-parameter least-squares line fitting requires non-constant z values.")

    design = np.column_stack([points[:, 2], np.ones(points.shape[0])])
    try:
        x_params, _, _, _ = np.linalg.lstsq(design, points[:, 0], rcond=None)
        y_params, _, _, _ = np.linalg.lstsq(design, points[:, 1], rcond=None)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"z-parameter line fitting failed: {exc}") from exc

    a, b = x_params
    c, d = y_params
    direction = np.asarray([a, c, 1.0], dtype=np.float64)
    z0 = float(np.mean(points[:, 2]))
    point_on_line = np.asarray([a * z0 + b, c * z0 + d, z0], dtype=np.float64)

    return _build_line_result(
        point_cloud=point_cloud,
        direction=direction,
        point_on_line=point_on_line,
        distance_threshold=distance_threshold,
        min_inliers=min_inliers,
    )


def run_line_segmentation(
    point_cloud: o3d.geometry.PointCloud,
    distance_threshold: float,
    num_iterations: int,
    min_inliers: int,
    random_seed: int = 42,
) -> LineFitResult:
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")
    if distance_threshold <= 0:
        raise ValueError("distance_threshold must be > 0")
    if num_iterations < 1:
        raise ValueError("num_iterations must be >= 1")
    if min_inliers < 2:
        raise ValueError("min_inliers must be >= 2")

    points = np.asarray(point_cloud.points, dtype=np.float64)
    num_points = points.shape[0]
    if num_points < 2:
        raise ValueError("At least 2 points are required for line fitting.")

    rng = np.random.default_rng(random_seed)
    best_direction: np.ndarray | None = None
    best_point: np.ndarray | None = None
    best_inliers = np.array([], dtype=np.int32)

    for _ in range(num_iterations):
        sample_indices = rng.choice(num_points, size=2, replace=False)
        candidate = _fit_line_from_two_points(points[sample_indices])
        if candidate is None:
            continue

        direction, point_on_line = candidate
        distances = _point_to_line_distances(points, point_on_line, direction)
        inliers = np.flatnonzero(distances <= distance_threshold).astype(np.int32)

        if inliers.size > best_inliers.size:
            best_direction = direction
            best_point = point_on_line
            best_inliers = inliers

    if best_direction is None or best_point is None or best_inliers.size < min_inliers:
        raise ValueError("No line detected. Try increasing distance_threshold or iterations.")

    refined_candidate = _refine_line_from_inliers(points[best_inliers])
    if refined_candidate is not None:
        refined_direction, refined_point = refined_candidate
        distances = _point_to_line_distances(points, refined_point, refined_direction)
        refined_inliers = np.flatnonzero(distances <= distance_threshold).astype(np.int32)
        if refined_inliers.size >= best_inliers.size:
            best_direction = refined_direction
            best_point = refined_point
            best_inliers = refined_inliers

    if best_inliers.size < min_inliers:
        raise ValueError("Detected line has too few inliers. Lower min_inliers or tune threshold.")

    return _build_line_result(
        point_cloud=point_cloud,
        direction=np.asarray(best_direction, dtype=float),
        point_on_line=np.asarray(best_point, dtype=float),
        distance_threshold=distance_threshold,
        min_inliers=min_inliers,
    )


def _fit_line_pyransac3d(
    points: np.ndarray,
    distance_threshold: float,
    num_iterations: int,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if pyrsc is not None and hasattr(pyrsc, "Line"):
        try:
            import random

            random_state = random.getstate()
            random.seed(int(random_seed))
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="invalid value encountered in divide",
                    category=RuntimeWarning,
                )
                line = pyrsc.Line()
                direction, point_on_line, inliers = line.fit(
                    points,
                    thresh=distance_threshold,
                    maxIteration=num_iterations,
                )
        except Exception:
            pass
        finally:
            if "random_state" in locals():
                random.setstate(random_state)
        if "direction" in locals() and "point_on_line" in locals() and "inliers" in locals():
            direction_array = np.asarray(direction, dtype=np.float64)
            point_array = np.asarray(point_on_line, dtype=np.float64)
            inlier_array = np.asarray(inliers, dtype=np.int32)
            if (
                direction_array.shape == (3,)
                and point_array.shape == (3,)
                and np.all(np.isfinite(direction_array))
                and np.all(np.isfinite(point_array))
            ):
                norm = float(np.linalg.norm(direction_array))
                if norm > 1e-12:
                    return direction_array / norm, point_array, inlier_array

    return _fit_line_numpy_ransac(
        points,
        distance_threshold=distance_threshold,
        num_iterations=num_iterations,
        random_seed=random_seed,
    )


def _fit_line_numpy_ransac(
    points: np.ndarray,
    distance_threshold: float,
    num_iterations: int,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    num_points = points.shape[0]
    rng = np.random.default_rng(random_seed)
    best_direction: np.ndarray | None = None
    best_point: np.ndarray | None = None
    best_inliers = np.array([], dtype=np.int32)

    for _ in range(num_iterations):
        sample_indices = rng.choice(num_points, size=2, replace=False)
        candidate = _fit_line_from_two_points(points[sample_indices])
        if candidate is None:
            continue
        direction, point_on_line = candidate
        distances = _point_to_line_distances(points, point_on_line, direction)
        inliers = np.flatnonzero(distances <= distance_threshold).astype(np.int32)
        if inliers.size > best_inliers.size:
            best_direction = direction
            best_point = point_on_line
            best_inliers = inliers

    if best_direction is None or best_point is None:
        return np.zeros(3, dtype=float), np.zeros(3, dtype=float), np.array([], dtype=np.int32)
    return best_direction, best_point, best_inliers


def _fit_line_svd_consensus(
    points: np.ndarray,
    distance_threshold: float,
    candidate_count: int,
    candidate_neighbors: int,
    random_seed: int,
    refinement_iterations: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    num_points = points.shape[0]
    if num_points < 2:
        return np.zeros(3, dtype=float), np.zeros(3, dtype=float), np.array([], dtype=np.int32)

    seed_count = min(num_points, max(1, int(candidate_count)))
    neighbor_count = min(num_points, max(2, int(candidate_neighbors)))
    rng = np.random.default_rng(random_seed)
    seed_indices = rng.choice(num_points, size=seed_count, replace=False)

    search_cloud = o3d.geometry.PointCloud()
    search_cloud.points = o3d.utility.Vector3dVector(points)
    kdtree = o3d.geometry.KDTreeFlann(search_cloud)

    best_direction: np.ndarray | None = None
    best_point: np.ndarray | None = None
    best_inliers = np.array([], dtype=np.int32)

    for seed_index in seed_indices.tolist():
        _, neighbor_indices, _ = kdtree.search_knn_vector_3d(
            points[int(seed_index)],
            neighbor_count,
        )
        neighbor_indices_array = np.asarray(neighbor_indices, dtype=np.int32)
        candidate = _refine_line_from_inliers(points[neighbor_indices_array])
        if candidate is None:
            continue

        direction, point_on_line = candidate
        distances = _point_to_line_distances(points, point_on_line, direction)
        inliers = np.flatnonzero(distances <= distance_threshold).astype(np.int32)

        for _ in range(refinement_iterations):
            if inliers.size < 2:
                break
            refined_candidate = _refine_line_from_inliers(points[inliers])
            if refined_candidate is None:
                break
            refined_direction, refined_point = refined_candidate
            refined_distances = _point_to_line_distances(points, refined_point, refined_direction)
            refined_inliers = np.flatnonzero(refined_distances <= distance_threshold).astype(np.int32)
            if refined_inliers.size < inliers.size:
                break
            direction = refined_direction
            point_on_line = refined_point
            inliers = refined_inliers

        if inliers.size > best_inliers.size:
            best_direction = direction
            best_point = point_on_line
            best_inliers = inliers

    if best_direction is None or best_point is None:
        return np.zeros(3, dtype=float), np.zeros(3, dtype=float), np.array([], dtype=np.int32)
    return best_direction, best_point, best_inliers


def run_multi_line_segmentation(
    point_cloud: o3d.geometry.PointCloud,
    distance_threshold: float,
    num_iterations: int,
    min_line_points: int,
    max_lines: int,
    random_seed: int = 42,
    method: str = "pyransac3d",
    svd_candidate_neighbors: int = 10,
) -> MultiLineSegmentationResult:
    supported_methods = {"pyransac3d", "numpy", "svd_lsq"}

    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")
    if distance_threshold <= 0:
        raise ValueError("distance_threshold must be > 0")
    if num_iterations < 1:
        raise ValueError("num_iterations must be >= 1")
    if min_line_points < 2:
        raise ValueError("min_line_points must be >= 2")
    if max_lines < 1:
        raise ValueError("max_lines must be >= 1")
    if method not in supported_methods:
        raise ValueError("method must be one of: pyransac3d, numpy, svd_lsq")
    if method == "svd_lsq" and svd_candidate_neighbors < 2:
        raise ValueError("svd_candidate_neighbors must be >= 2")

    remaining_cloud = o3d.geometry.PointCloud(point_cloud)
    remaining_original_indices = np.arange(len(point_cloud.points), dtype=np.int32)
    directions: list[np.ndarray] = []
    points_on_lines: list[np.ndarray] = []
    line_clouds: list[o3d.geometry.PointCloud] = []
    line_indices: list[np.ndarray] = []
    line_sizes: list[int] = []
    rng = np.random.default_rng(random_seed)

    while len(remaining_cloud.points) >= min_line_points and len(line_clouds) < max_lines:
        points = np.asarray(remaining_cloud.points, dtype=np.float64)
        if points.shape[0] < 2:
            break

        if method == "pyransac3d":
            direction, point_on_line, inlier_indices = _fit_line_pyransac3d(
                points,
                distance_threshold=distance_threshold,
                num_iterations=num_iterations,
                random_seed=random_seed + len(line_clouds),
            )
        elif method == "numpy":
            direction, point_on_line, inlier_indices = _fit_line_numpy_ransac(
                points,
                distance_threshold=distance_threshold,
                num_iterations=num_iterations,
                random_seed=random_seed + len(line_clouds),
            )
        else:
            direction, point_on_line, inlier_indices = _fit_line_svd_consensus(
                points,
                distance_threshold=distance_threshold,
                candidate_count=num_iterations,
                candidate_neighbors=svd_candidate_neighbors,
                random_seed=random_seed + len(line_clouds),
            )

        if inlier_indices.size >= min_line_points:
            refined_candidate = _refine_line_from_inliers(points[inlier_indices])
            if refined_candidate is not None:
                refined_direction, refined_point = refined_candidate
                distances = _point_to_line_distances(points, refined_point, refined_direction)
                refined_inliers = np.flatnonzero(distances <= distance_threshold).astype(np.int32)
                if refined_inliers.size >= inlier_indices.size:
                    direction = refined_direction
                    point_on_line = refined_point
                    inlier_indices = refined_inliers

        if inlier_indices.size < min_line_points:
            break

        original_inlier_indices = remaining_original_indices[inlier_indices]
        line_cloud = remaining_cloud.select_by_index(inlier_indices.tolist())
        color = rng.uniform(0.0, 1.0, size=3)
        line_cloud.paint_uniform_color(color.tolist())

        directions.append(np.asarray(direction, dtype=float))
        points_on_lines.append(np.asarray(point_on_line, dtype=float))
        line_clouds.append(line_cloud)
        line_indices.append(original_inlier_indices.astype(np.int32, copy=True))
        line_sizes.append(int(inlier_indices.size))
        remaining_cloud = remaining_cloud.select_by_index(inlier_indices.tolist(), invert=True)
        keep_mask = np.ones(remaining_original_indices.shape[0], dtype=bool)
        keep_mask[inlier_indices] = False
        remaining_original_indices = remaining_original_indices[keep_mask]

    if not line_clouds:
        raise ValueError("No lines detected. Try increasing distance_threshold or lowering min_line_points.")

    merged_line_cloud = _merge_point_clouds(line_clouds)

    return MultiLineSegmentationResult(
        directions=directions,
        points_on_lines=points_on_lines,
        line_clouds=line_clouds,
        line_indices=line_indices,
        merged_line_cloud=merged_line_cloud,
        remaining_cloud=remaining_cloud,
        line_sizes=np.asarray(line_sizes, dtype=np.int32),
        extracted_point_count=int(sum(line_sizes)),
        remaining_point_count=int(len(remaining_cloud.points)),
    )


# ---------------------------------------------------------------------------
# 3D circle fitting
# ---------------------------------------------------------------------------

def _fit_circle_plane(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    if points.shape[0] < 3:
        return None
    origin = np.mean(points, axis=0)
    centered = points - origin
    try:
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    if vh.shape[0] < 3:
        return None

    basis_u = np.asarray(vh[0], dtype=np.float64)
    basis_v = np.asarray(vh[1], dtype=np.float64)
    normal = np.asarray(vh[2], dtype=np.float64)
    if min(np.linalg.norm(basis_u), np.linalg.norm(basis_v), np.linalg.norm(normal)) <= 1e-12:
        return None
    basis_u = basis_u / np.linalg.norm(basis_u)
    normal = normal / np.linalg.norm(normal)
    basis_v = np.cross(normal, basis_u)
    basis_v_norm = float(np.linalg.norm(basis_v))
    if basis_v_norm <= 1e-12:
        return None
    basis_v = basis_v / basis_v_norm
    return origin, basis_u, basis_v, normal


def _project_to_circle_plane(
    points: np.ndarray,
    origin: np.ndarray,
    basis_u: np.ndarray,
    basis_v: np.ndarray,
) -> np.ndarray:
    offsets = points - origin
    return np.column_stack([offsets @ basis_u, offsets @ basis_v])


def _fit_circle2d_algebraic(xy: np.ndarray, method: str) -> tuple[np.ndarray, float] | None:
    xy = np.asarray(xy, dtype=np.float64)
    x = xy[:, 0]
    y = xy[:, 1]
    if method == "indirect_adjustment":
        design = np.column_stack([2.0 * x, 2.0 * y, np.ones(xy.shape[0])])
        rhs = x**2 + y**2
    else:
        design = np.column_stack([x, y, np.ones(xy.shape[0])])
        rhs = -(x**2 + y**2)

    try:
        params, _, rank, _ = np.linalg.lstsq(design, rhs, rcond=None)
    except np.linalg.LinAlgError:
        return None

    if rank < 3:
        return None

    if method == "indirect_adjustment":
        center = np.asarray([params[0], params[1]], dtype=np.float64)
        radius_sq = float(params[0] ** 2 + params[1] ** 2 + params[2])
    else:
        center = np.asarray([-0.5 * params[0], -0.5 * params[1]], dtype=np.float64)
        radius_sq = float(center[0] ** 2 + center[1] ** 2 - params[2])

    if radius_sq <= 0 or not np.all(np.isfinite(center)):
        return None

    radius = float(np.sqrt(radius_sq))
    if not np.isfinite(radius):
        return None

    return center, radius


def _build_circle3d_result(
    point_cloud: o3d.geometry.PointCloud,
    plane_origin: np.ndarray,
    basis_u: np.ndarray,
    basis_v: np.ndarray,
    normal: np.ndarray,
    center_2d: np.ndarray,
    radius: float,
    distance_threshold: float,
    min_inliers: int,
) -> Circle3DFitResult:
    points = np.asarray(point_cloud.points, dtype=np.float64)
    center_2d = np.asarray(center_2d, dtype=np.float64)
    center = np.asarray(plane_origin + center_2d[0] * basis_u + center_2d[1] * basis_v, dtype=np.float64)
    radius = float(radius)
    if center.shape != (3,) or not np.all(np.isfinite(center)):
        raise ValueError("Invalid circle center.")
    if radius <= 0 or not np.isfinite(radius):
        raise ValueError("Invalid circle radius.")

    offsets = points - center
    radial_distance = np.linalg.norm(np.column_stack([offsets @ basis_u, offsets @ basis_v]), axis=1)
    plane_distance = np.abs(offsets @ normal)
    residuals = np.sqrt((radial_distance - radius) ** 2 + plane_distance**2)
    inlier_indices = np.flatnonzero(residuals <= distance_threshold).astype(np.int32)
    if inlier_indices.size < min_inliers:
        raise ValueError("Detected circle has too few inliers. Lower min_inliers or tune threshold.")

    inlier_cloud = point_cloud.select_by_index(inlier_indices.tolist())
    outlier_cloud = point_cloud.select_by_index(inlier_indices.tolist(), invert=True)
    inlier_ratio = float(inlier_indices.size / max(1, points.shape[0]))
    rmse = float(np.sqrt(np.mean(residuals**2)))

    return Circle3DFitResult(
        center=center,
        radius=radius,
        normal=np.asarray(normal, dtype=np.float64),
        basis_u=np.asarray(basis_u, dtype=np.float64),
        basis_v=np.asarray(basis_v, dtype=np.float64),
        inlier_indices=inlier_indices,
        inlier_ratio=inlier_ratio,
        inlier_cloud=inlier_cloud,
        outlier_cloud=outlier_cloud,
        rmse=rmse,
        residuals=np.asarray(residuals, dtype=np.float64),
    )


def _circle_basis_from_normal(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    normal = np.asarray(normal, dtype=np.float64)
    normal_norm = float(np.linalg.norm(normal))
    if normal_norm <= 1e-12:
        return None
    normal = normal / normal_norm

    reference = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(reference, normal))) > 0.9:
        reference = np.asarray([0.0, 1.0, 0.0], dtype=np.float64)
    basis_u = reference - float(np.dot(reference, normal)) * normal
    basis_u_norm = float(np.linalg.norm(basis_u))
    if basis_u_norm <= 1e-12:
        return None
    basis_u = basis_u / basis_u_norm
    basis_v = np.cross(normal, basis_u)
    basis_v_norm = float(np.linalg.norm(basis_v))
    if basis_v_norm <= 1e-12:
        return None
    basis_v = basis_v / basis_v_norm
    return basis_u, basis_v


def _build_circle3d_result_from_model(
    point_cloud: o3d.geometry.PointCloud,
    center: np.ndarray,
    normal: np.ndarray,
    radius: float,
    distance_threshold: float,
    min_inliers: int,
) -> Circle3DFitResult:
    center = np.asarray(center, dtype=np.float64)
    normal = np.asarray(normal, dtype=np.float64)
    basis = _circle_basis_from_normal(normal)
    if basis is None:
        raise ValueError("Invalid circle normal.")
    basis_u, basis_v = basis
    radius = float(radius)
    normal_norm = float(np.linalg.norm(normal))
    if center.shape != (3,) or not np.all(np.isfinite(center)):
        raise ValueError("Invalid circle center.")
    if radius <= 0 or not np.isfinite(radius):
        raise ValueError("Invalid circle radius.")
    if normal_norm <= 1e-12:
        raise ValueError("Invalid circle normal.")
    normal = normal / normal_norm

    points = np.asarray(point_cloud.points, dtype=np.float64)
    offsets = points - center
    radial_distance = np.linalg.norm(np.column_stack([offsets @ basis_u, offsets @ basis_v]), axis=1)
    plane_distance = np.abs(offsets @ normal)
    residuals = np.sqrt((radial_distance - radius) ** 2 + plane_distance**2)
    inlier_indices = np.flatnonzero(residuals <= distance_threshold).astype(np.int32)
    if inlier_indices.size < min_inliers:
        raise ValueError("Detected circle has too few inliers. Lower min_inliers or tune threshold.")

    inlier_cloud = point_cloud.select_by_index(inlier_indices.tolist())
    outlier_cloud = point_cloud.select_by_index(inlier_indices.tolist(), invert=True)
    inlier_ratio = float(inlier_indices.size / max(1, points.shape[0]))
    rmse = float(np.sqrt(np.mean(residuals**2)))

    return Circle3DFitResult(
        center=center,
        radius=radius,
        normal=normal,
        basis_u=basis_u,
        basis_v=basis_v,
        inlier_indices=inlier_indices,
        inlier_ratio=inlier_ratio,
        inlier_cloud=inlier_cloud,
        outlier_cloud=outlier_cloud,
        rmse=rmse,
        residuals=np.asarray(residuals, dtype=np.float64),
    )


def _prepare_circle3d_inputs(
    point_cloud: o3d.geometry.PointCloud,
    distance_threshold: float,
    min_inliers: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")
    if distance_threshold <= 0:
        raise ValueError("distance_threshold must be > 0")
    if min_inliers < 3:
        raise ValueError("min_inliers must be >= 3")

    points = np.asarray(point_cloud.points, dtype=np.float64)
    if points.shape[0] < 3:
        raise ValueError("At least 3 points are required for 3D circle fitting.")

    plane = _fit_circle_plane(points)
    if plane is None:
        raise ValueError("3D circle plane fitting failed. Check whether points are degenerate.")
    plane_origin, basis_u, basis_v, normal = plane
    xy = _project_to_circle_plane(points, plane_origin, basis_u, basis_v)
    return points, xy, plane_origin, basis_u, basis_v, normal


def run_circle3d_least_squares(
    point_cloud: o3d.geometry.PointCloud,
    distance_threshold: float,
    min_inliers: int = 3,
) -> Circle3DFitResult:
    """Fit a circle on its best-fit 3D plane using algebraic least squares."""
    _, xy, plane_origin, basis_u, basis_v, normal = _prepare_circle3d_inputs(
        point_cloud,
        distance_threshold=distance_threshold,
        min_inliers=min_inliers,
    )

    candidate = _fit_circle2d_algebraic(xy, method="algebraic")
    if candidate is None:
        raise ValueError("3D circle least-squares fitting failed. Check whether points are degenerate.")

    center_2d, radius = candidate
    return _build_circle3d_result(
        point_cloud=point_cloud,
        plane_origin=plane_origin,
        basis_u=basis_u,
        basis_v=basis_v,
        normal=normal,
        center_2d=center_2d,
        radius=radius,
        distance_threshold=distance_threshold,
        min_inliers=min_inliers,
    )


def _fit_circle3d_from_three_points(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
    if points.shape != (3, 3):
        return None
    p1, p2, p3 = points
    vec_a = p2 - p1
    vec_b = p3 - p1
    normal = np.cross(vec_a, vec_b)
    normal_norm = float(np.linalg.norm(normal))
    if normal_norm <= 1e-12:
        return None
    normal = normal / normal_norm

    u_axis = vec_a
    u_norm = float(np.linalg.norm(u_axis))
    if u_norm <= 1e-12:
        return None
    u_axis = u_axis / u_norm
    v_axis = np.cross(normal, u_axis)
    v_norm = float(np.linalg.norm(v_axis))
    if v_norm <= 1e-12:
        return None
    v_axis = v_axis / v_norm

    local = np.column_stack([(points - p1) @ u_axis, (points - p1) @ v_axis])
    candidate = _fit_circle2d_algebraic(local, method="algebraic")
    if candidate is None:
        return None
    center_2d, radius = candidate
    center = p1 + center_2d[0] * u_axis + center_2d[1] * v_axis
    return center, normal, radius


def _fit_circle3d_pyransac(
    points: np.ndarray,
    distance_threshold: float,
    num_iterations: int,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray] | None:
    if pyrsc is None or not hasattr(pyrsc, "Circle"):
        return None
    try:
        import random

        random_state = random.getstate()
        numpy_random_state = np.random.get_state()
        random.seed(int(random_seed))
        np.random.seed(int(random_seed))
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="invalid value encountered in divide",
                category=RuntimeWarning,
            )
            circle = pyrsc.Circle()
            center, normal, radius, inliers = circle.fit(
                points,
                thresh=distance_threshold,
                maxIteration=num_iterations,
            )
    except Exception:
        return None
    finally:
        if "random_state" in locals():
            random.setstate(random_state)
        if "numpy_random_state" in locals():
            np.random.set_state(numpy_random_state)

    center_array = np.asarray(center, dtype=np.float64)
    normal_array = np.asarray(normal, dtype=np.float64)
    radius_float = float(radius)
    inlier_array = np.asarray(inliers, dtype=np.int32)
    if center_array.shape != (3,) or normal_array.shape != (3,):
        return None
    if not np.all(np.isfinite(center_array)) or not np.all(np.isfinite(normal_array)):
        return None
    if radius_float <= 0 or not np.isfinite(radius_float):
        return None
    return center_array, normal_array, radius_float, inlier_array


def _refine_circle3d_from_inliers(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
    plane = _fit_circle_plane(points)
    if plane is None:
        return None
    plane_origin, basis_u, basis_v, normal = plane
    xy = _project_to_circle_plane(points, plane_origin, basis_u, basis_v)
    candidate = _fit_circle2d_algebraic(xy, method="algebraic")
    if candidate is None:
        return None
    center_2d, radius = candidate
    center = np.asarray(plane_origin + center_2d[0] * basis_u + center_2d[1] * basis_v, dtype=np.float64)
    return center, normal, radius


def run_circle3d_ransac(
    point_cloud: o3d.geometry.PointCloud,
    distance_threshold: float,
    num_iterations: int,
    min_inliers: int = 3,
    random_seed: int = 42,
) -> Circle3DFitResult:
    """Fit a 3D circle using RANSAC, preferring pyransac3d when available."""
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")
    if distance_threshold <= 0:
        raise ValueError("distance_threshold must be > 0")
    if num_iterations < 1:
        raise ValueError("num_iterations must be >= 1")
    if min_inliers < 3:
        raise ValueError("min_inliers must be >= 3")

    points = np.asarray(point_cloud.points, dtype=np.float64)
    num_points = points.shape[0]
    if num_points < 3:
        raise ValueError("At least 3 points are required for RANSAC circle fitting.")

    pyransac_result = _fit_circle3d_pyransac(
        points,
        distance_threshold=distance_threshold,
        num_iterations=num_iterations,
        random_seed=random_seed,
    )
    if pyransac_result is not None and pyransac_result[3].size >= min_inliers:
        center, normal, radius, pyransac_inliers = pyransac_result
        refined = _refine_circle3d_from_inliers(points[pyransac_inliers])
        if refined is not None:
            center, normal, radius = refined
        return _build_circle3d_result_from_model(
            point_cloud=point_cloud,
            center=center,
            normal=normal,
            radius=radius,
            distance_threshold=distance_threshold,
            min_inliers=min_inliers,
        )

    rng = np.random.default_rng(random_seed)
    best_center: np.ndarray | None = None
    best_normal: np.ndarray | None = None
    best_radius = 0.0
    best_inlier_count = 0
    best_inliers = np.array([], dtype=np.int32)

    for _ in range(num_iterations):
        sample_indices = rng.choice(num_points, size=3, replace=False)
        candidate = _fit_circle3d_from_three_points(points[sample_indices])
        if candidate is None:
            continue
        center, normal, radius = candidate
        basis = _circle_basis_from_normal(normal)
        if basis is None:
            continue
        basis_u, basis_v = basis
        offsets = points - center
        radial_distance = np.linalg.norm(np.column_stack([offsets @ basis_u, offsets @ basis_v]), axis=1)
        plane_distance = np.abs(offsets @ normal)
        residuals = np.sqrt((radial_distance - radius) ** 2 + plane_distance**2)
        inlier_count = int(np.count_nonzero(residuals <= distance_threshold))
        if inlier_count > best_inlier_count:
            best_center = center
            best_normal = normal
            best_radius = radius
            best_inlier_count = inlier_count
            best_inliers = np.flatnonzero(residuals <= distance_threshold).astype(np.int32)

    if best_center is None or best_normal is None or best_inlier_count < min_inliers:
        raise ValueError("No circle detected. Try increasing distance_threshold or iterations.")

    refined = _refine_circle3d_from_inliers(points[best_inliers])
    if refined is not None:
        best_center, best_normal, best_radius = refined

    return _build_circle3d_result_from_model(
        point_cloud=point_cloud,
        center=best_center,
        normal=best_normal,
        radius=best_radius,
        distance_threshold=distance_threshold,
        min_inliers=min_inliers,
    )


def run_circle3d_indirect_adjustment(
    point_cloud: o3d.geometry.PointCloud,
    distance_threshold: float,
    min_inliers: int = 3,
) -> Circle3DFitResult:
    """Fit a circle on its best-fit 3D plane using indirect-adjustment normal equations."""
    _, xy, plane_origin, basis_u, basis_v, normal = _prepare_circle3d_inputs(
        point_cloud,
        distance_threshold=distance_threshold,
        min_inliers=min_inliers,
    )

    candidate = _fit_circle2d_algebraic(xy, method="indirect_adjustment")
    if candidate is None:
        raise ValueError("3D circle indirect-adjustment fitting failed. Check whether points are degenerate.")

    center_2d, radius = candidate
    return _build_circle3d_result(
        point_cloud=point_cloud,
        plane_origin=plane_origin,
        basis_u=basis_u,
        basis_v=basis_v,
        normal=normal,
        center_2d=center_2d,
        radius=radius,
        distance_threshold=distance_threshold,
        min_inliers=min_inliers,
    )


def run_circle3d_nonlinear_least_squares(
    point_cloud: o3d.geometry.PointCloud,
    distance_threshold: float,
    min_inliers: int = 3,
) -> Circle3DFitResult:
    """Fit a 3D circle by nonlinear least squares on the best-fit local plane."""
    _, xy, plane_origin, basis_u, basis_v, normal = _prepare_circle3d_inputs(
        point_cloud,
        distance_threshold=distance_threshold,
        min_inliers=min_inliers,
    )

    candidate = _fit_circle2d_algebraic(xy, method="algebraic")
    if candidate is None:
        center0 = np.mean(xy, axis=0)
        radius0 = float(np.mean(np.linalg.norm(xy - center0, axis=1)))
    else:
        center0, radius0 = candidate

    if radius0 <= 0 or not np.isfinite(radius0):
        raise ValueError("Invalid initial radius for nonlinear 3D circle fitting.")

    def residual(params: np.ndarray) -> np.ndarray:
        center = np.asarray(params[:2], dtype=np.float64)
        radius = float(params[2])
        return np.sum((xy - center) ** 2, axis=1) - radius**2

    initial = np.asarray([center0[0], center0[1], abs(radius0)], dtype=np.float64)
    try:
        optimized = scipy_optimize.least_squares(
            residual,
            initial,
            max_nfev=2000,
        )
    except Exception as exc:
        raise ValueError(f"Nonlinear least-squares 3D circle fitting failed: {exc}") from exc

    if not optimized.success or optimized.x.shape[0] != 3:
        raise ValueError("Nonlinear least-squares 3D circle fitting did not converge.")

    params = np.asarray(optimized.x, dtype=np.float64)
    center_2d = np.asarray(params[:2], dtype=np.float64)
    radius = abs(float(params[2]))
    return _build_circle3d_result(
        point_cloud=point_cloud,
        plane_origin=plane_origin,
        basis_u=basis_u,
        basis_v=basis_v,
        normal=normal,
        center_2d=center_2d,
        radius=radius,
        distance_threshold=distance_threshold,
        min_inliers=min_inliers,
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


def _fit_plane_from_three_points(points: np.ndarray) -> np.ndarray | None:
    vec_a = points[1] - points[0]
    vec_b = points[2] - points[0]
    normal = np.cross(vec_a, vec_b)
    norm = float(np.linalg.norm(normal))
    if norm <= 1e-12:
        return None

    normal = normal / norm
    d = -float(np.dot(normal, points[0]))
    return np.asarray([normal[0], normal[1], normal[2], d], dtype=float)


def _fit_plane_numpy_ransac(
    points: np.ndarray,
    distance_threshold: float,
    num_iterations: int,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    num_points = points.shape[0]
    if num_points < 3:
        return np.zeros(4, dtype=float), np.array([], dtype=np.int32)

    rng = np.random.default_rng(random_seed)
    best_plane = np.zeros(4, dtype=float)
    best_inliers = np.array([], dtype=np.int32)

    for _ in range(num_iterations):
        sample_indices = rng.choice(num_points, size=3, replace=False)
        plane_model = _fit_plane_from_three_points(points[sample_indices])
        if plane_model is None:
            continue

        distances = np.abs(points @ plane_model[:3] + plane_model[3])
        inliers = np.flatnonzero(distances <= distance_threshold).astype(np.int32)
        if inliers.size > best_inliers.size:
            best_plane = plane_model
            best_inliers = inliers

    return best_plane, best_inliers


def _fit_plane_pyransac3d(
    points: np.ndarray,
    distance_threshold: float,
    num_iterations: int,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if pyrsc is not None:
        try:
            import random

            random_state = random.getstate()
            random.seed(int(random_seed))
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="invalid value encountered in divide",
                    category=RuntimeWarning,
                )
                plane = pyrsc.Plane()
                best_eq, inliers = plane.fit(
                    points,
                    thresh=distance_threshold,
                    maxIteration=num_iterations,
                )
        finally:
            if "random_state" in locals():
                random.setstate(random_state)

        best_eq_array = np.asarray(best_eq, dtype=float)
        inlier_array = np.asarray(inliers, dtype=np.int32)
        if best_eq_array.shape != (4,) or not np.all(np.isfinite(best_eq_array)):
            return _fit_plane_numpy_ransac(
                points,
                distance_threshold=distance_threshold,
                num_iterations=num_iterations,
                random_seed=random_seed,
            )
        return best_eq_array, inlier_array

    return _fit_plane_numpy_ransac(
        points,
        distance_threshold=distance_threshold,
        num_iterations=num_iterations,
        random_seed=random_seed,
    )


def _fit_plane_lsq_from_points(points: np.ndarray, method: str) -> np.ndarray | None:
    if points.shape[0] < 3:
        return None

    center = np.mean(points, axis=0)
    centered = points - center

    try:
        if method == "pca_lsq":
            covariance = centered.T @ centered / max(1, points.shape[0])
            u, _, _ = np.linalg.svd(covariance)
            normal = np.asarray(u[:, -1], dtype=np.float64)
        else:
            _, _, vh = np.linalg.svd(centered, full_matrices=False)
            normal = np.asarray(vh[-1], dtype=np.float64)
    except np.linalg.LinAlgError:
        return None

    normal_norm = float(np.linalg.norm(normal))
    if normal_norm <= 1e-12:
        return None

    normal = normal / normal_norm
    d = -float(np.dot(normal, center))
    return np.asarray([normal[0], normal[1], normal[2], d], dtype=np.float64)


def _plane_inlier_indices(
    points: np.ndarray,
    plane_model: np.ndarray,
    distance_threshold: float,
) -> np.ndarray:
    normal = np.asarray(plane_model[:3], dtype=np.float64)
    normal_norm = float(np.linalg.norm(normal))
    if normal_norm <= 1e-12:
        return np.array([], dtype=np.int32)

    distances = np.abs(points @ normal + float(plane_model[3])) / normal_norm
    return np.flatnonzero(distances <= distance_threshold).astype(np.int32)


def _fit_plane_lsq_consensus(
    points: np.ndarray,
    distance_threshold: float,
    method: str,
    candidate_count: int,
    candidate_neighbors: int,
    random_seed: int,
    refinement_iterations: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    num_points = points.shape[0]
    if num_points < 3:
        return np.zeros(4, dtype=float), np.array([], dtype=np.int32)

    seed_count = min(num_points, max(1, int(candidate_count)))
    neighbor_count = min(num_points, max(3, int(candidate_neighbors)))
    rng = np.random.default_rng(random_seed)
    seed_indices = rng.choice(num_points, size=seed_count, replace=False)

    search_cloud = o3d.geometry.PointCloud()
    search_cloud.points = o3d.utility.Vector3dVector(points)
    kdtree = o3d.geometry.KDTreeFlann(search_cloud)

    best_plane = np.zeros(4, dtype=float)
    best_inliers = np.array([], dtype=np.int32)

    for seed_index in seed_indices.tolist():
        _, neighbor_indices, _ = kdtree.search_knn_vector_3d(
            points[int(seed_index)],
            neighbor_count,
        )
        neighbor_indices_array = np.asarray(neighbor_indices, dtype=np.int32)
        plane_model = _fit_plane_lsq_from_points(points[neighbor_indices_array], method)
        if plane_model is None:
            continue

        inlier_indices = _plane_inlier_indices(points, plane_model, distance_threshold)
        for _ in range(refinement_iterations):
            if inlier_indices.size < 3:
                break
            refined_model = _fit_plane_lsq_from_points(points[inlier_indices], method)
            if refined_model is None:
                break
            refined_inliers = _plane_inlier_indices(points, refined_model, distance_threshold)
            if refined_inliers.size < inlier_indices.size:
                break
            plane_model = refined_model
            inlier_indices = refined_inliers

        if inlier_indices.size > best_inliers.size:
            best_plane = plane_model
            best_inliers = inlier_indices

    return best_plane, best_inliers


def run_multi_plane_segmentation(
    point_cloud: o3d.geometry.PointCloud,
    distance_threshold: float,
    ransac_n: int,
    num_iterations: int,
    min_plane_points: int,
    max_planes: int,
    random_seed: int = 42,
    method: str = "open3d",
    lsq_candidate_neighbors: int = 30,
) -> MultiPlaneSegmentationResult:
    supported_methods = {"open3d", "pyransac3d", "pca_lsq", "svd_lsq"}
    ransac_methods = {"open3d", "pyransac3d"}

    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")
    if distance_threshold <= 0:
        raise ValueError("distance_threshold must be > 0")
    if method not in supported_methods:
        raise ValueError("method must be one of: open3d, pyransac3d, pca_lsq, svd_lsq")
    if method in ransac_methods:
        if ransac_n < 3:
            raise ValueError("ransac_n must be >= 3")
        if num_iterations < 1:
            raise ValueError("num_iterations must be >= 1")
        if min_plane_points < ransac_n:
            raise ValueError("min_plane_points must be >= ransac_n")
    else:
        if num_iterations < 1:
            raise ValueError("candidate_count must be >= 1")
        if lsq_candidate_neighbors < 3:
            raise ValueError("lsq_candidate_neighbors must be >= 3")
    if min_plane_points < 3:
        raise ValueError("min_plane_points must be >= 3")
    if max_planes < 1:
        raise ValueError("max_planes must be >= 1")

    remaining_cloud = o3d.geometry.PointCloud(point_cloud)
    remaining_original_indices = np.arange(len(point_cloud.points), dtype=np.int32)
    plane_models: list[np.ndarray] = []
    plane_clouds: list[o3d.geometry.PointCloud] = []
    plane_indices: list[np.ndarray] = []
    plane_sizes: list[int] = []
    rng = np.random.default_rng(random_seed)

    while len(remaining_cloud.points) >= min_plane_points and len(plane_models) < max_planes:
        if method == "open3d":
            plane_model, inliers = remaining_cloud.segment_plane(
                distance_threshold=distance_threshold,
                ransac_n=ransac_n,
                num_iterations=num_iterations,
            )
            inlier_indices = np.asarray(inliers, dtype=np.int32)
        elif method == "pyransac3d":
            points = np.asarray(remaining_cloud.points, dtype=np.float64)
            plane_model, inlier_indices = _fit_plane_pyransac3d(
                points,
                distance_threshold=distance_threshold,
                num_iterations=num_iterations,
                random_seed=random_seed + len(plane_models),
            )
        else:
            points = np.asarray(remaining_cloud.points, dtype=np.float64)
            plane_model, inlier_indices = _fit_plane_lsq_consensus(
                points,
                distance_threshold=distance_threshold,
                method=method,
                candidate_count=num_iterations,
                candidate_neighbors=lsq_candidate_neighbors,
                random_seed=random_seed + len(plane_models),
            )

        if inlier_indices.size < min_plane_points:
            break

        original_inlier_indices = remaining_original_indices[inlier_indices]
        plane_cloud = remaining_cloud.select_by_index(inlier_indices.tolist())
        color = rng.uniform(0.0, 1.0, size=3)
        plane_cloud.paint_uniform_color(color.tolist())

        plane_models.append(np.asarray(plane_model, dtype=float))
        plane_clouds.append(plane_cloud)
        plane_indices.append(original_inlier_indices.astype(np.int32, copy=True))
        plane_sizes.append(int(inlier_indices.size))
        remaining_cloud = remaining_cloud.select_by_index(inlier_indices.tolist(), invert=True)
        keep_mask = np.ones(remaining_original_indices.shape[0], dtype=bool)
        keep_mask[inlier_indices] = False
        remaining_original_indices = remaining_original_indices[keep_mask]

    if not plane_clouds:
        raise ValueError("No planes detected. Try increasing distance_threshold or lowering min_plane_points.")

    merged_plane_cloud = _merge_point_clouds(plane_clouds)

    return MultiPlaneSegmentationResult(
        plane_models=plane_models,
        plane_clouds=plane_clouds,
        plane_indices=plane_indices,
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


def _build_sphere_result(
    point_cloud: o3d.geometry.PointCloud,
    center: np.ndarray,
    radius: float,
    distance_threshold: float,
    min_inliers: int,
) -> SphereFitResult:
    points = np.asarray(point_cloud.points, dtype=np.float64)
    center = np.asarray(center, dtype=np.float64)
    radius = float(radius)
    if center.shape != (3,) or not np.all(np.isfinite(center)):
        raise ValueError("Invalid sphere center.")
    if radius <= 0 or not np.isfinite(radius):
        raise ValueError("Invalid sphere radius.")

    residuals = np.abs(np.linalg.norm(points - center, axis=1) - radius)
    inlier_indices = np.flatnonzero(residuals <= distance_threshold).astype(np.int32)
    if inlier_indices.size < min_inliers:
        raise ValueError("Detected sphere has too few inliers. Lower min_inliers or tune threshold.")

    inlier_cloud = point_cloud.select_by_index(inlier_indices.tolist())
    outlier_cloud = point_cloud.select_by_index(inlier_indices.tolist(), invert=True)
    inlier_ratio = float(inlier_indices.size / max(1, points.shape[0]))
    rmse = float(np.sqrt(np.mean(residuals**2)))

    return SphereFitResult(
        center=center,
        radius=radius,
        inlier_indices=inlier_indices,
        inlier_ratio=inlier_ratio,
        inlier_cloud=inlier_cloud,
        outlier_cloud=outlier_cloud,
        rmse=rmse,
    )


def run_sphere_least_squares(
    point_cloud: o3d.geometry.PointCloud,
    distance_threshold: float,
    min_inliers: int,
) -> SphereFitResult:
    """Fit a sphere to all points by linear least squares."""
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")
    if distance_threshold <= 0:
        raise ValueError("distance_threshold must be > 0")
    if min_inliers < 4:
        raise ValueError("min_inliers must be >= 4")

    points = np.asarray(point_cloud.points, dtype=np.float64)
    if points.shape[0] < 4:
        raise ValueError("At least 4 points are required for sphere fitting.")

    candidate = _fit_sphere_from_points(points)
    if candidate is None:
        raise ValueError("Least-squares sphere fitting failed. Check whether points are degenerate.")

    center, radius = candidate
    return _build_sphere_result(
        point_cloud=point_cloud,
        center=center,
        radius=radius,
        distance_threshold=distance_threshold,
        min_inliers=min_inliers,
    )


def run_sphere_nonlinear_least_squares(
    point_cloud: o3d.geometry.PointCloud,
    distance_threshold: float,
    min_inliers: int,
) -> SphereFitResult:
    """Fit a sphere by nonlinear least squares, initialized from linear LSQ."""
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")
    if distance_threshold <= 0:
        raise ValueError("distance_threshold must be > 0")
    if min_inliers < 4:
        raise ValueError("min_inliers must be >= 4")

    points = np.asarray(point_cloud.points, dtype=np.float64)
    if points.shape[0] < 4:
        raise ValueError("At least 4 points are required for sphere fitting.")

    candidate = _fit_sphere_from_points(points)
    if candidate is None:
        center0 = np.asarray(point_cloud.get_center(), dtype=np.float64)
        radius0 = float(np.mean(np.linalg.norm(points - center0, axis=1)))
    else:
        center0, radius0 = candidate

    if radius0 <= 0 or not np.isfinite(radius0):
        raise ValueError("Invalid initial radius for nonlinear sphere fitting.")

    def residual(params: np.ndarray) -> np.ndarray:
        center = np.asarray(params[:3], dtype=np.float64)
        radius = float(params[3])
        return np.sum((points - center) ** 2, axis=1) - radius**2

    initial = np.asarray([center0[0], center0[1], center0[2], abs(radius0)], dtype=np.float64)
    try:
        optimized = scipy_optimize.least_squares(
            residual,
            initial,
            max_nfev=2000,
        )
    except Exception as exc:
        raise ValueError(f"Nonlinear least-squares sphere fitting failed: {exc}") from exc

    if not optimized.success or optimized.x.shape[0] != 4:
        raise ValueError("Nonlinear least-squares sphere fitting did not converge.")
    params = np.asarray(optimized.x, dtype=np.float64)

    center = np.asarray(params[:3], dtype=np.float64)
    radius = abs(float(params[3]))
    return _build_sphere_result(
        point_cloud=point_cloud,
        center=center,
        radius=radius,
        distance_threshold=distance_threshold,
        min_inliers=min_inliers,
    )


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

    return _build_sphere_result(
        point_cloud=point_cloud,
        center=np.asarray(best_center, dtype=float),
        radius=float(best_radius),
        distance_threshold=distance_threshold,
        min_inliers=min_inliers,
    )
