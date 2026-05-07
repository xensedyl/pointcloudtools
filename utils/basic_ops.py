"""Basic point cloud operations."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import open3d as o3d

from ._pct_backend import HAS_CPP_BACKEND, pct_core
from .io_utils import clone_point_cloud

CentroidMethod = Literal["open3d", "numpy_mean"]
ElevationAxis = Literal["x", "y", "z"]


@dataclass(slots=True)
class PointCloudCentroidResult:
    center: np.ndarray
    method: CentroidMethod
    point_count: int


@dataclass(slots=True)
class PointCloudDemeanResult:
    demeaned_cloud: o3d.geometry.PointCloud
    center: np.ndarray
    method: CentroidMethod
    point_count: int


@dataclass(slots=True)
class PointCloudBoundsResult:
    min_bound: np.ndarray
    max_bound: np.ndarray
    extent: np.ndarray
    point_count: int


@dataclass(slots=True)
class PointCloudStatisticsResult:
    mean: np.ndarray
    variance: np.ndarray
    standard_deviation: np.ndarray
    point_count: int
    ddof: int


@dataclass(slots=True)
class PointCloudCovarianceResult:
    center: np.ndarray
    covariance: np.ndarray
    point_count: int


@dataclass(slots=True)
class PointCloudElevationHeatmapResult:
    colored_cloud: o3d.geometry.PointCloud
    axis: ElevationAxis
    min_value: float
    max_value: float
    point_count: int


def _validate_points(point_cloud: o3d.geometry.PointCloud) -> np.ndarray:
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")

    points = np.asarray(point_cloud.points, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] == 0 or points.shape[1] != 3:
        raise ValueError("Point cloud has no valid 3D points.")
    return points


def _compute_center(
    point_cloud: o3d.geometry.PointCloud,
    points: np.ndarray,
    *,
    method: CentroidMethod,
) -> np.ndarray:
    if method == "open3d":
        center = np.asarray(point_cloud.get_center(), dtype=np.float64)
    elif method == "numpy_mean":
        center = np.mean(points, axis=0).astype(np.float64)
    else:
        raise ValueError(f"Unsupported centroid method: {method}")

    if center.shape != (3,) or not np.all(np.isfinite(center)):
        raise ValueError("Computed centroid is invalid.")
    return center


def _hot_colormap(normalized: np.ndarray) -> np.ndarray:
    normalized = np.clip(normalized, 0.0, 1.0)
    r = np.clip(3.0 * normalized, 0.0, 1.0)
    g = np.clip(3.0 * normalized - 1.0, 0.0, 1.0)
    b = np.clip(3.0 * normalized - 2.0, 0.0, 1.0)
    return np.column_stack((r, g, b)).astype(np.float64)


def run_point_cloud_centroid(
    point_cloud: o3d.geometry.PointCloud,
    *,
    method: CentroidMethod = "open3d",
) -> PointCloudCentroidResult:
    if HAS_CPP_BACKEND:
        if point_cloud.is_empty():
            raise ValueError("Point cloud is empty.")
        cpp_result = pct_core.run_point_cloud_centroid(point_cloud, str(method))
        return PointCloudCentroidResult(
            center=np.asarray(cpp_result.center, dtype=np.float64).reshape(3),
            method=method,
            point_count=int(cpp_result.point_count),
        )

    points = _validate_points(point_cloud)
    center = _compute_center(point_cloud, points, method=method)

    return PointCloudCentroidResult(
        center=center,
        method=method,
        point_count=int(points.shape[0]),
    )


def run_point_cloud_demean(
    point_cloud: o3d.geometry.PointCloud,
    *,
    method: CentroidMethod = "open3d",
) -> PointCloudDemeanResult:
    points = _validate_points(point_cloud)
    center = _compute_center(point_cloud, points, method=method)

    demeaned_cloud = clone_point_cloud(point_cloud)
    demeaned_cloud.points = o3d.utility.Vector3dVector((points - center).astype(np.float64))

    return PointCloudDemeanResult(
        demeaned_cloud=demeaned_cloud,
        center=center,
        method=method,
        point_count=int(points.shape[0]),
    )


def run_point_cloud_bounds(point_cloud: o3d.geometry.PointCloud) -> PointCloudBoundsResult:
    if HAS_CPP_BACKEND:
        if point_cloud.is_empty():
            raise ValueError("Point cloud is empty.")
        cpp_result = pct_core.run_point_cloud_bounds(point_cloud)
        return PointCloudBoundsResult(
            min_bound=np.asarray(cpp_result.min_bound, dtype=np.float64).reshape(3),
            max_bound=np.asarray(cpp_result.max_bound, dtype=np.float64).reshape(3),
            extent=np.asarray(cpp_result.extent, dtype=np.float64).reshape(3),
            point_count=int(cpp_result.point_count),
        )

    points = _validate_points(point_cloud)
    min_bound = np.asarray(point_cloud.get_min_bound(), dtype=np.float64)
    max_bound = np.asarray(point_cloud.get_max_bound(), dtype=np.float64)
    extent = (max_bound - min_bound).astype(np.float64)

    if min_bound.shape != (3,) or max_bound.shape != (3,) or not np.all(np.isfinite(extent)):
        raise ValueError("Computed bounds are invalid.")

    return PointCloudBoundsResult(
        min_bound=min_bound,
        max_bound=max_bound,
        extent=extent,
        point_count=int(points.shape[0]),
    )


def run_point_cloud_statistics(
    point_cloud: o3d.geometry.PointCloud,
    *,
    ddof: int = 1,
) -> PointCloudStatisticsResult:
    if HAS_CPP_BACKEND:
        if point_cloud.is_empty():
            raise ValueError("Point cloud is empty.")
        if ddof < 0:
            raise ValueError("ddof must be >= 0")
        cpp_result = pct_core.run_point_cloud_statistics(point_cloud, int(ddof))
        return PointCloudStatisticsResult(
            mean=np.asarray(cpp_result.mean, dtype=np.float64).reshape(3),
            variance=np.asarray(cpp_result.variance, dtype=np.float64).reshape(3),
            standard_deviation=np.asarray(cpp_result.standard_deviation, dtype=np.float64).reshape(3),
            point_count=int(cpp_result.point_count),
            ddof=int(cpp_result.ddof),
        )

    points = _validate_points(point_cloud)
    point_count = int(points.shape[0])
    if ddof < 0:
        raise ValueError("ddof must be >= 0")
    if point_count <= ddof:
        raise ValueError("Point cloud must contain more points than ddof.")

    mean = np.mean(points, axis=0).astype(np.float64)
    variance = np.var(points, axis=0, ddof=ddof).astype(np.float64)
    standard_deviation = np.std(points, axis=0, ddof=ddof).astype(np.float64)

    if (
        mean.shape != (3,)
        or variance.shape != (3,)
        or standard_deviation.shape != (3,)
        or not np.all(np.isfinite(mean))
        or not np.all(np.isfinite(variance))
        or not np.all(np.isfinite(standard_deviation))
    ):
        raise ValueError("Computed statistics are invalid.")

    return PointCloudStatisticsResult(
        mean=mean,
        variance=variance,
        standard_deviation=standard_deviation,
        point_count=point_count,
        ddof=int(ddof),
    )


def run_point_cloud_covariance(point_cloud: o3d.geometry.PointCloud) -> PointCloudCovarianceResult:
    if HAS_CPP_BACKEND:
        if point_cloud.is_empty():
            raise ValueError("Point cloud is empty.")
        cpp_result = pct_core.run_point_cloud_covariance(point_cloud)
        return PointCloudCovarianceResult(
            center=np.asarray(cpp_result.center, dtype=np.float64).reshape(3),
            covariance=np.asarray(cpp_result.covariance, dtype=np.float64).reshape(3, 3),
            point_count=int(cpp_result.point_count),
        )

    points = _validate_points(point_cloud)
    center, covariance = point_cloud.compute_mean_and_covariance()
    center = np.asarray(center, dtype=np.float64)
    covariance = np.asarray(covariance, dtype=np.float64)

    if (
        center.shape != (3,)
        or covariance.shape != (3, 3)
        or not np.all(np.isfinite(center))
        or not np.all(np.isfinite(covariance))
    ):
        raise ValueError("Computed covariance is invalid.")

    return PointCloudCovarianceResult(
        center=center,
        covariance=covariance,
        point_count=int(points.shape[0]),
    )


def run_point_cloud_elevation_heatmap(
    point_cloud: o3d.geometry.PointCloud,
    *,
    axis: ElevationAxis = "z",
) -> PointCloudElevationHeatmapResult:
    points = _validate_points(point_cloud)
    axis_index = {"x": 0, "y": 1, "z": 2}.get(axis)
    if axis_index is None:
        raise ValueError(f"Unsupported elevation axis: {axis}")

    values = points[:, axis_index].astype(np.float64)
    min_value = float(np.min(values))
    max_value = float(np.max(values))
    value_span = max_value - min_value

    if value_span <= 1e-12:
        normalized = np.full(values.shape, 0.5, dtype=np.float64)
    else:
        normalized = (values - min_value) / value_span

    colored_cloud = clone_point_cloud(point_cloud)
    colored_cloud.colors = o3d.utility.Vector3dVector(_hot_colormap(normalized))

    return PointCloudElevationHeatmapResult(
        colored_cloud=colored_cloud,
        axis=axis,
        min_value=min_value,
        max_value=max_value,
        point_count=int(points.shape[0]),
    )
