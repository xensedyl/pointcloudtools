from __future__ import annotations

import numpy as np
import open3d as o3d

from utils.filter_ops import apply_pass_through_filter, apply_voxel_downsample
from utils.feature_ops import run_surface_curvature
from utils.segmentation_ops import run_dbscan_clustering, segment_by_curvature_range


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


def test_surface_curvature_output_size_and_range() -> None:
    rng = np.random.default_rng(123)
    points = rng.uniform(low=-0.5, high=0.5, size=(800, 3))
    cloud = _build_point_cloud(points)

    result = run_surface_curvature(cloud, radius=0.2, min_neighbors=6)

    assert result.curvature.shape[0] == len(cloud.points)
    assert len(result.colored_cloud.points) == len(cloud.points)
    assert np.all(result.curvature >= 0.0)
    assert 0.0 <= result.valid_ratio <= 1.0


def test_segment_by_curvature_range_returns_subset() -> None:
    rng = np.random.default_rng(7)
    points = rng.uniform(low=-1.0, high=1.0, size=(1200, 3))
    cloud = _build_point_cloud(points)
    curvature_result = run_surface_curvature(cloud, radius=0.35, min_neighbors=6)
    valid = curvature_result.curvature[curvature_result.curvature > 0]

    q_low = float(np.quantile(valid, 0.2))
    q_high = float(np.quantile(valid, 0.8))
    seg = segment_by_curvature_range(
        cloud,
        curvature_result.curvature,
        lower_threshold=q_low,
        upper_threshold=q_high,
    )

    assert len(seg.selected_cloud.points) > 0
    assert len(seg.selected_cloud.points) < len(cloud.points)
    assert 0.0 < seg.selected_ratio_total < 1.0
    assert 0.0 < seg.selected_ratio_valid <= 1.0
