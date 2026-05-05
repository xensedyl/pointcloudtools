"""Basic point cloud operations."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import open3d as o3d

CentroidMethod = Literal["open3d", "numpy_mean"]


@dataclass(slots=True)
class PointCloudCentroidResult:
    center: np.ndarray
    method: CentroidMethod
    point_count: int


def run_point_cloud_centroid(
    point_cloud: o3d.geometry.PointCloud,
    *,
    method: CentroidMethod = "open3d",
) -> PointCloudCentroidResult:
    if point_cloud.is_empty():
        raise ValueError("Point cloud is empty.")

    points = np.asarray(point_cloud.points, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] == 0 or points.shape[1] != 3:
        raise ValueError("Point cloud has no valid 3D points.")

    if method == "open3d":
        center = np.asarray(point_cloud.get_center(), dtype=np.float64)
    elif method == "numpy_mean":
        center = np.mean(points, axis=0).astype(np.float64)
    else:
        raise ValueError(f"Unsupported centroid method: {method}")

    if center.shape != (3,) or not np.all(np.isfinite(center)):
        raise ValueError("Computed centroid is invalid.")

    return PointCloudCentroidResult(
        center=center,
        method=method,
        point_count=int(points.shape[0]),
    )
