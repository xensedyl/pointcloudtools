from __future__ import annotations

import numpy as np
import open3d as o3d

from utils.pointcloud_ops import (
    apply_pass_through_filter,
    apply_voxel_downsample,
    run_dbscan_clustering,
)


def _build_point_cloud(points: np.ndarray) -> o3d.geometry.PointCloud:
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    return cloud


def test_pass_through_filter_keeps_range() -> None:
    points = np.array(
        [
            [0.0, 0.0, -1.0],
            [0.0, 0.0, -0.2],
            [0.0, 0.0, 0.1],
            [0.0, 0.0, 1.2],
        ],
        dtype=float,
    )
    cloud = _build_point_cloud(points)

    filtered = apply_pass_through_filter(cloud, axis="z", min_value=-0.25, max_value=0.2)
    filtered_points = np.asarray(filtered.points)

    assert filtered_points.shape[0] == 2
    assert np.all(filtered_points[:, 2] >= -0.25)
    assert np.all(filtered_points[:, 2] <= 0.2)


def test_voxel_downsample_not_increasing_points() -> None:
    rng = np.random.default_rng(42)
    points = rng.normal(size=(1000, 3))
    cloud = _build_point_cloud(points)

    downsampled = apply_voxel_downsample(cloud, voxel_size=0.2)

    assert len(downsampled.points) <= len(cloud.points)


def test_dbscan_output_dimensions_match_input() -> None:
    rng = np.random.default_rng(0)
    cluster_a = rng.normal(loc=[0.0, 0.0, 0.0], scale=0.02, size=(200, 3))
    cluster_b = rng.normal(loc=[1.0, 1.0, 1.0], scale=0.02, size=(200, 3))
    points = np.vstack([cluster_a, cluster_b])
    cloud = _build_point_cloud(points)

    colored, labels, num_clusters = run_dbscan_clustering(cloud, eps=0.08, min_points=20)

    assert len(labels) == len(cloud.points)
    assert len(colored.points) == len(cloud.points)
    assert num_clusters >= 1
