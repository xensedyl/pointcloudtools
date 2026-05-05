from __future__ import annotations

from io import BytesIO
from zipfile import ZipFile

import numpy as np
import open3d as o3d

from utils.basic_ops import (
    run_point_cloud_bounds,
    run_point_cloud_centroid,
    run_point_cloud_covariance,
    run_point_cloud_demean,
    run_point_cloud_elevation_heatmap,
    run_point_cloud_statistics,
)
from utils.filter_ops import (
    apply_curvature_aware_downsample,
    apply_farthest_point_downsample,
    apply_guided_filter,
    apply_mean_filter,
    apply_median_filter,
    apply_pass_through_filter,
    apply_voxel_downsample,
)
from utils.feature_ops import (
    run_bounding_boxes,
    run_convex_hull,
    run_fpfh_feature,
    run_iss_keypoints,
    run_normal_angle_keypoints,
    run_normal_estimation,
    run_surface_curvature,
)
from utils.io_utils import load_point_cloud_from_upload, point_cloud_to_bytes
from utils.io_utils import point_clouds_to_zip_bytes
from utils.viz_utils import build_registration_correspondence_figure
from src.ui.workflow_export import build_workflow_script
from src.ui.tabs_export import _sanitize_export_filename, _sanitize_export_stem
from utils.registration_ops import (
    run_cauchy_point_to_plane_icp_registration,
    run_corresponding_points_svd_registration,
    run_fast_global_registration,
    run_gicp_registration,
    run_gm_point_to_plane_icp_registration,
    run_huber_point_to_plane_icp_registration,
    run_icp_registration,
    run_l1_point_to_plane_icp_registration,
    run_pca_coarse_registration,
    run_robust_icp_registration,
)
from utils.fitting_ops import (
    run_circle3d_indirect_adjustment,
    run_circle3d_least_squares,
    run_circle3d_nonlinear_least_squares,
    run_circle3d_ransac,
    run_line_least_squares_svd,
    run_line_least_squares_z_parameter,
    run_line_segmentation,
    run_multi_line_segmentation,
    run_multi_plane_segmentation,
    run_plane_segmentation,
    run_quadric_surface_fitting,
    run_sphere_least_squares,
    run_sphere_nonlinear_least_squares,
    run_sphere_segmentation,
)
from utils.segmentation_ops import (
    run_dbscan_clustering,
    run_euclidean_clustering,
    run_fast_euclidean_clustering,
    run_kmeans_clustering,
    run_region_growing_segmentation,
    segment_by_curvature_range,
)


def _build_point_cloud(points: np.ndarray) -> o3d.geometry.PointCloud:
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    return cloud


def _build_planar_cloud(grid_size: int = 7, z_value: float = 0.0) -> o3d.geometry.PointCloud:
    axis = np.linspace(-0.3, 0.3, grid_size)
    xx, yy = np.meshgrid(axis, axis)
    zz = np.full_like(xx, fill_value=z_value, dtype=float)
    points = np.column_stack([xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)])
    return _build_point_cloud(points.astype(float))


def _build_space_circle_points(
    center: np.ndarray,
    radius: float,
    basis_u: np.ndarray,
    basis_v: np.ndarray,
    count: int = 180,
) -> np.ndarray:
    theta = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    return (
        center.reshape(1, 3)
        + radius * np.cos(theta).reshape(-1, 1) * basis_u.reshape(1, 3)
        + radius * np.sin(theta).reshape(-1, 1) * basis_v.reshape(1, 3)
    )


def _sample_ascii_pcd_bytes() -> bytes:
    return b"""# .PCD v0.7 - Point Cloud Data file format
VERSION 0.7
FIELDS x y z
SIZE 4 4 4
TYPE F F F
COUNT 1 1 1
WIDTH 3
HEIGHT 1
VIEWPOINT 0 0 0 1 0 0 0
POINTS 3
DATA ascii
0 0 0
1 0 0
0 1 0
"""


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


def test_curvature_aware_downsample_not_increasing_points() -> None:
    planes = []
    axis = np.linspace(-1.0, 1.0, 15)
    yy, zz = np.meshgrid(axis, axis)
    xx_a = np.full_like(yy, -1.0, dtype=float)
    xx_b = np.full_like(yy, 1.0, dtype=float)
    planes.append(np.column_stack([xx_a.reshape(-1), yy.reshape(-1), zz.reshape(-1)]))
    planes.append(np.column_stack([xx_b.reshape(-1), yy.reshape(-1), zz.reshape(-1)]))
    xx, yy = np.meshgrid(axis, axis)
    zz_a = np.full_like(xx, -1.0, dtype=float)
    zz_b = np.full_like(xx, 1.0, dtype=float)
    planes.append(np.column_stack([xx.reshape(-1), yy.reshape(-1), zz_a.reshape(-1)]))
    planes.append(np.column_stack([xx.reshape(-1), yy.reshape(-1), zz_b.reshape(-1)]))
    cloud = _build_point_cloud(np.vstack(planes))

    downsampled = apply_curvature_aware_downsample(
        cloud,
        knn_num=10,
        angle_threshold_deg=30.0,
        high_curvature_every_k=2,
        low_curvature_every_k=4,
    )

    assert 0 < len(downsampled.points) <= len(cloud.points)


def test_farthest_point_downsample_returns_requested_count() -> None:
    rng = np.random.default_rng(7)
    points = rng.normal(size=(200, 3))
    cloud = _build_point_cloud(points)

    downsampled = apply_farthest_point_downsample(cloud, sample_count=25, random_seed=0)

    assert len(downsampled.points) == 25
    assert len(downsampled.points) <= len(cloud.points)


def test_guided_filter_preserves_point_count() -> None:
    rng = np.random.default_rng(1234)
    points = rng.normal(size=(150, 3))
    cloud = _build_point_cloud(points)

    filtered = apply_guided_filter(cloud, radius=0.8, epsilon=0.1, iterations=2)

    assert len(filtered.points) == len(cloud.points)
    assert not filtered.is_empty()


def test_mean_filter_preserves_point_count() -> None:
    rng = np.random.default_rng(2024)
    points = rng.normal(size=(150, 3))
    cloud = _build_point_cloud(points)

    filtered = apply_mean_filter(cloud, radius=0.8)

    assert len(filtered.points) == len(cloud.points)
    assert not filtered.is_empty()


def test_median_filter_preserves_point_count() -> None:
    rng = np.random.default_rng(2025)
    points = rng.normal(size=(150, 3))
    cloud = _build_point_cloud(points)

    filtered = apply_median_filter(cloud, radius=0.8)

    assert len(filtered.points) == len(cloud.points)
    assert not filtered.is_empty()


def test_load_point_cloud_from_upload_supports_pcd() -> None:
    cloud = load_point_cloud_from_upload(_sample_ascii_pcd_bytes(), "test.pcd")

    assert len(cloud.points) == 3


def test_export_filename_sanitizer_handles_user_input() -> None:
    assert _sanitize_export_stem("my cloud.ply", fallback="fallback") == "my_cloud"
    assert _sanitize_export_filename("bad/name?.pcd", fallback_stem="fallback", extension="ply") == "name.ply"
    assert _sanitize_export_filename("  ", fallback_stem="fallback", extension=".py") == "fallback.py"
    assert _sanitize_export_filename("飞机 点云", fallback_stem="fallback", extension="pcd") == "飞机_点云.pcd"


def test_point_cloud_to_bytes_supports_pcd_export() -> None:
    cloud = _build_point_cloud(
        np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=float,
        )
    )

    exported = point_cloud_to_bytes(cloud, "pcd")

    assert len(exported) > 0


def test_point_clouds_to_zip_bytes_exports_multiple_files() -> None:
    cloud_a = _build_point_cloud(
        np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
            ],
            dtype=float,
        )
    )
    cloud_b = _build_point_cloud(
        np.array(
            [
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 1.0],
            ],
            dtype=float,
        )
    )

    exported = point_clouds_to_zip_bytes(
        [
            ("cluster_a", cloud_a),
            ("cluster_b", cloud_b),
        ],
        file_extension="pcd",
    )

    assert len(exported) > 0
    with ZipFile(BytesIO(exported), mode="r") as zf:
        names = sorted(zf.namelist())
    assert names == ["cluster_a.pcd", "cluster_b.pcd"]

    exported_ply = point_clouds_to_zip_bytes(
        [
            ("cluster_a", cloud_a),
            ("cluster_b", cloud_b),
        ],
        file_extension="ply",
    )

    assert len(exported_ply) > 0
    with ZipFile(BytesIO(exported_ply), mode="r") as zf:
        ply_names = sorted(zf.namelist())
    assert ply_names == ["cluster_a.ply", "cluster_b.ply"]


def test_fast_global_registration_rejects_invalid_parameters() -> None:
    cloud = _build_planar_cloud(grid_size=3, z_value=0.0)

    try:
        run_fast_global_registration(
            source=cloud,
            target=cloud,
            voxel_size=0.0,
            distance_factor=0.5,
        )
    except ValueError as exc:
        assert "voxel_size" in str(exc)
    else:
        raise AssertionError("Expected ValueError for invalid voxel_size.")


def test_pca_coarse_registration_aligns_translated_cloud() -> None:
    source = _build_point_cloud(
        np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [0.0, 0.0, 3.0],
                [1.0, 2.0, 3.0],
            ],
            dtype=float,
        )
    )
    target = _build_point_cloud(np.asarray(source.points) + np.array([0.4, -0.2, 0.7]))

    result = run_pca_coarse_registration(
        source=source,
        target=target,
        max_correspondence_distance=0.05,
    )

    np.testing.assert_allclose(result.transformation[:3, :3], np.eye(3), atol=1e-6)
    np.testing.assert_allclose(result.transformation[:3, 3], [0.4, -0.2, 0.7], atol=1e-6)
    assert result.fitness == 1.0
    assert result.inlier_rmse < 1e-6
    assert result.rmse < 1e-6


def test_robust_icp_rejects_invalid_loss_scale() -> None:
    cloud = _build_planar_cloud(grid_size=3, z_value=0.0)

    try:
        run_robust_icp_registration(
            source=cloud,
            target=cloud,
            max_correspondence_distance=0.1,
            max_iteration=1,
            loss="huber",
            loss_scale=0.0,
        )
    except ValueError as exc:
        assert "loss_scale" in str(exc)
    else:
        raise AssertionError("Expected ValueError for invalid robust loss scale.")


def test_cauchy_point_to_plane_icp_rejects_invalid_sigma() -> None:
    cloud = _build_planar_cloud(grid_size=3, z_value=0.0)

    try:
        run_cauchy_point_to_plane_icp_registration(
            source=cloud,
            target=cloud,
            max_correspondence_distance=0.1,
            max_iteration=1,
            sigma=0.0,
        )
    except ValueError as exc:
        assert "loss_scale" in str(exc)
    else:
        raise AssertionError("Expected ValueError for invalid Cauchy sigma.")


def test_l1_point_to_plane_icp_rejects_invalid_distance() -> None:
    cloud = _build_planar_cloud(grid_size=3, z_value=0.0)

    try:
        run_l1_point_to_plane_icp_registration(
            source=cloud,
            target=cloud,
            max_correspondence_distance=0.0,
            max_iteration=1,
        )
    except ValueError as exc:
        assert "max_correspondence_distance" in str(exc)
    else:
        raise AssertionError("Expected ValueError for invalid L1 ICP distance threshold.")


def test_gm_point_to_plane_icp_rejects_invalid_sigma() -> None:
    cloud = _build_planar_cloud(grid_size=3, z_value=0.0)

    try:
        run_gm_point_to_plane_icp_registration(
            source=cloud,
            target=cloud,
            max_correspondence_distance=0.1,
            max_iteration=1,
            sigma=0.0,
        )
    except ValueError as exc:
        assert "loss_scale" in str(exc)
    else:
        raise AssertionError("Expected ValueError for invalid GM sigma.")


def test_huber_point_to_plane_icp_rejects_invalid_sigma() -> None:
    cloud = _build_planar_cloud(grid_size=3, z_value=0.0)

    try:
        run_huber_point_to_plane_icp_registration(
            source=cloud,
            target=cloud,
            max_correspondence_distance=0.1,
            max_iteration=1,
            sigma=0.0,
        )
    except ValueError as exc:
        assert "loss_scale" in str(exc)
    else:
        raise AssertionError("Expected ValueError for invalid Huber sigma.")


def test_gicp_rejects_invalid_parameters() -> None:
    cloud = _build_planar_cloud(grid_size=3, z_value=0.0)

    try:
        run_gicp_registration(
            source=cloud,
            target=cloud,
            max_correspondence_distance=0.0,
            max_iteration=1,
        )
    except ValueError as exc:
        assert "max_correspondence_distance" in str(exc)
    else:
        raise AssertionError("Expected ValueError for invalid GICP distance threshold.")


def test_corresponding_points_svd_registration_recovers_transform() -> None:
    source_points = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 3.0],
            [1.0, 2.0, 3.0],
        ],
        dtype=float,
    )
    angle = np.deg2rad(30.0)
    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    translation = np.array([0.5, -0.25, 0.75], dtype=float)
    target_points = (rotation @ source_points.T).T + translation

    result = run_corresponding_points_svd_registration(
        source=_build_point_cloud(source_points),
        target=_build_point_cloud(target_points),
        max_correspondence_distance=0.01,
    )

    np.testing.assert_allclose(result.transformation[:3, :3], rotation, atol=1e-6)
    np.testing.assert_allclose(result.transformation[:3, 3], translation, atol=1e-6)
    assert result.fitness == 1.0
    assert result.inlier_rmse < 1e-6
    assert result.rmse < 1e-6


def test_corresponding_points_svd_registration_rejects_mismatched_counts() -> None:
    source = _build_point_cloud(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=float))
    target = _build_point_cloud(np.array([[0.0, 0.0, 0.0]], dtype=float))

    try:
        run_corresponding_points_svd_registration(
            source=source,
            target=target,
            max_correspondence_distance=0.1,
        )
    except ValueError as exc:
        assert "same number" in str(exc)
    else:
        raise AssertionError("Expected ValueError for mismatched corresponding point counts.")


def test_registration_correspondence_figure_contains_line_trace() -> None:
    source = _build_point_cloud(
        np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=float,
        )
    )
    target = _build_point_cloud(np.asarray(source.points) + np.array([0.1, 0.0, 0.0]))

    fig = build_registration_correspondence_figure(
        source,
        target,
        "Correspondences",
        max_correspondences=2,
    )

    line_traces = [trace for trace in fig.data if getattr(trace, "mode", None) == "lines"]
    assert len(line_traces) == 1
    assert line_traces[0].name == "Correspondences"


def test_build_workflow_script_supports_selected_region_growing_regions() -> None:
    script = build_workflow_script(
        [
            {
                "category": "source",
                "op": "run_region_growing_segmentation_select_regions",
                "title": "区域生长分割（更新为所选区域）",
                "params": {
                    "min_cluster_size": 50,
                    "max_cluster_size": 1000,
                    "neighbour_number": 20,
                    "theta_threshold_deg": 20.0,
                    "curvature_threshold": 0.1,
                    "selected_regions": [1, 3],
                },
            }
        ]
    )

    assert "from utils import (" in script
    assert "    run_region_growing_segmentation," in script
    assert "import utils as pcutils" not in script
    assert "pcutils." not in script
    assert "    run_dbscan_clustering," not in script
    assert "run_region_growing_segmentation(" in script
    assert "_selected_regions = np.asarray([1, 3], dtype=np.int32) - 1" in script
    assert "_selected_indices = np.flatnonzero(_selected_mask).astype(np.int32)" in script


def test_build_workflow_script_supports_circle3d_fit() -> None:
    script = build_workflow_script(
        [
            {
                "category": "source",
                "op": "run_circle3d_nonlinear_least_squares",
                "title": "空间圆拟合（更新为圆内点）",
                "params": {
                    "distance_threshold": 0.01,
                    "min_inliers": 30,
                    "select": "inlier",
                },
            }
        ]
    )

    assert "from utils import (" in script
    assert "    run_circle3d_nonlinear_least_squares," in script
    assert "run_circle3d_nonlinear_least_squares(" in script
    assert "current = _circle3d_result.inlier_cloud" in script
    assert "    run_sphere_least_squares," not in script
    assert "pcutils." not in script


def test_build_workflow_script_supports_fpfh_feature() -> None:
    script = build_workflow_script(
        [
            {
                "category": "source",
                "op": "run_fpfh_feature",
                "title": "FPFH 特征计算",
                "params": {
                    "normal_radius": 0.01,
                    "normal_max_nn": 30,
                    "feature_radius": 0.02,
                    "feature_max_nn": 100,
                },
            }
        ]
    )

    assert "from utils import (" in script
    assert "    run_fpfh_feature," in script
    assert "run_fpfh_feature(" in script
    assert "normal_radius=0.01" in script
    assert "feature_radius=0.02" in script
    assert "current = _fpfh_result" not in script
    assert "pcutils." not in script


def test_build_workflow_script_supports_point_cloud_centroid() -> None:
    script = build_workflow_script(
        [
            {
                "category": "source",
                "op": "run_point_cloud_centroid",
                "title": "计算点云质心",
                "params": {
                    "method": "numpy_mean",
                },
            }
        ]
    )

    assert "from utils import (" in script
    assert "    run_point_cloud_centroid," in script
    assert "run_point_cloud_centroid(" in script
    assert 'method="numpy_mean"' in script
    assert "current = _centroid_result" not in script
    assert "pcutils." not in script


def test_build_workflow_script_supports_point_cloud_demean() -> None:
    script = build_workflow_script(
        [
            {
                "category": "source",
                "op": "run_point_cloud_demean",
                "title": "点云去质心",
                "params": {
                    "method": "open3d",
                },
            }
        ]
    )

    assert "from utils import (" in script
    assert "    run_point_cloud_demean," in script
    assert "run_point_cloud_demean(" in script
    assert 'method="open3d"' in script
    assert "current = _demean_result.demeaned_cloud" in script
    assert "pcutils." not in script


def test_build_workflow_script_supports_point_cloud_bounds() -> None:
    script = build_workflow_script(
        [
            {
                "category": "source",
                "op": "run_point_cloud_bounds",
                "title": "计算点云坐标最值",
                "params": {},
            }
        ]
    )

    assert "from utils import (" in script
    assert "    run_point_cloud_bounds," in script
    assert "run_point_cloud_bounds(current)" in script
    assert "current = _bounds_result" not in script
    assert "pcutils." not in script


def test_build_workflow_script_supports_point_cloud_statistics() -> None:
    script = build_workflow_script(
        [
            {
                "category": "source",
                "op": "run_point_cloud_statistics",
                "title": "计算点云统计量",
                "params": {
                    "ddof": 1,
                },
            }
        ]
    )

    assert "from utils import (" in script
    assert "    run_point_cloud_statistics," in script
    assert "run_point_cloud_statistics(" in script
    assert "ddof=1" in script
    assert "current = _statistics_result" not in script
    assert "pcutils." not in script


def test_build_workflow_script_supports_point_cloud_covariance() -> None:
    script = build_workflow_script(
        [
            {
                "category": "source",
                "op": "run_point_cloud_covariance",
                "title": "计算归一化协方差矩阵",
                "params": {},
            }
        ]
    )

    assert "from utils import (" in script
    assert "    run_point_cloud_covariance," in script
    assert "run_point_cloud_covariance(current)" in script
    assert "current = _covariance_result" not in script
    assert "pcutils." not in script


def test_build_workflow_script_supports_point_cloud_elevation_heatmap() -> None:
    script = build_workflow_script(
        [
            {
                "category": "source",
                "op": "run_point_cloud_elevation_heatmap",
                "title": "高程热力图渲染",
                "params": {
                    "axis": "y",
                },
            }
        ]
    )

    assert "from utils import (" in script
    assert "    run_point_cloud_elevation_heatmap," in script
    assert "run_point_cloud_elevation_heatmap(" in script
    assert 'axis="y"' in script
    assert "current = _heatmap_result.colored_cloud" in script
    assert "pcutils." not in script


def test_build_workflow_script_supports_pyransac3d_plane_fit() -> None:
    script = build_workflow_script(
        [
            {
                "category": "source",
                "op": "run_plane_segmentation",
                "title": "平面拟合（PyRANSAC3D，更新为平面内点）",
                "params": {
                    "method": "pyransac3d",
                    "distance_threshold": 0.01,
                    "ransac_n": 3,
                    "num_iterations": 100,
                    "random_seed": 5,
                    "select": "inlier",
                },
            }
        ]
    )

    assert "from utils import (" in script
    assert "    run_plane_segmentation," in script
    assert "run_plane_segmentation(" in script
    assert 'method="pyransac3d"' in script
    assert "random_seed=5" in script
    assert "current = _plane_result.inlier_cloud" in script
    assert "    run_multi_plane_segmentation," not in script
    assert "pcutils." not in script


def test_build_workflow_script_supports_circle3d_ransac() -> None:
    script = build_workflow_script(
        [
            {
                "category": "source",
                "op": "run_circle3d_ransac",
                "title": "空间圆 RANSAC 拟合（更新为圆内点）",
                "params": {
                    "distance_threshold": 0.02,
                    "num_iterations": 300,
                    "min_inliers": 40,
                    "random_seed": 7,
                    "select": "inlier",
                },
            }
        ]
    )

    assert "from utils import (" in script
    assert "    run_circle3d_ransac," in script
    assert "run_circle3d_ransac(" in script
    assert "num_iterations=300" in script
    assert "random_seed=7" in script
    assert "current = _circle3d_result.inlier_cloud" in script
    assert "    run_circle3d_nonlinear_least_squares," not in script
    assert "pcutils." not in script


def test_build_workflow_script_supports_multi_line_segmentation() -> None:
    script = build_workflow_script(
        [
            {
                "category": "source",
                "op": "run_multi_line_segmentation_select_lines",
                "title": "多直线分割（更新为所选直线）",
                "params": {
                    "method": "svd_lsq",
                    "distance_threshold": 0.02,
                    "num_iterations": 300,
                    "min_line_points": 20,
                    "max_lines": 4,
                    "random_seed": 9,
                    "svd_candidate_neighbors": 12,
                    "selected_lines": [1, 2],
                },
            }
        ]
    )

    assert "from utils import (" in script
    assert "    run_multi_line_segmentation," in script
    assert "run_multi_line_segmentation(" in script
    assert 'method="svd_lsq"' in script
    assert "svd_candidate_neighbors=12" in script
    assert "_selected_lines = np.asarray([1, 2], dtype=np.int32) - 1" in script
    assert "_valid_line_indices" in script
    assert "current = current.select_by_index(_selected_indices.tolist())" in script
    assert "    run_multi_plane_segmentation," not in script
    assert "pcutils." not in script


def test_build_workflow_script_supports_fast_global_registration() -> None:
    script = build_workflow_script(
        [
            {
                "category": "registration",
                "op": "run_fast_global_registration",
                "title": "快速全局配准",
                "params": {
                    "voxel_size": 0.05,
                    "distance_factor": 0.5,
                    "apply_to_current": True,
                },
            }
        ]
    )

    assert "from utils import (" in script
    assert "    run_fast_global_registration," in script
    assert "run_fast_global_registration(" in script
    assert "voxel_size=0.05" in script
    assert "distance_factor=0.5" in script
    assert "current = _coarse_result.transformed_source" in script
    assert "    run_global_registration," not in script
    assert "pcutils." not in script


def test_build_workflow_script_supports_pca_coarse_registration() -> None:
    script = build_workflow_script(
        [
            {
                "category": "registration",
                "op": "run_pca_coarse_registration",
                "title": "PCA 主轴粗配准",
                "params": {
                    "max_correspondence_distance": 0.2,
                    "apply_to_current": True,
                },
            }
        ]
    )

    assert "from utils import (" in script
    assert "    run_pca_coarse_registration," in script
    assert "run_pca_coarse_registration(" in script
    assert "max_correspondence_distance=0.2" in script
    assert "current = _coarse_result.transformed_source" in script
    assert "    run_global_registration," not in script
    assert "pcutils." not in script


def test_build_workflow_script_supports_applied_icp_registration() -> None:
    script = build_workflow_script(
        [
            {
                "category": "registration",
                "op": "run_robust_icp_registration",
                "title": "ICP 精配准（应用到当前点云）",
                "params": {
                    "max_correspondence_distance": 0.1,
                    "max_iteration": 30,
                    "initial_transform": "centroid",
                    "loss": "huber",
                    "loss_scale": 0.25,
                    "apply_to_current": True,
                },
            }
        ]
    )

    assert "from utils import (" in script
    assert "    run_robust_icp_registration," in script
    assert "run_robust_icp_registration(" in script
    assert "run_icp_registration(" not in script
    assert 'loss="huber"' in script
    assert "loss_scale=0.25" in script
    assert "current = registration_result.transformed_source" in script
    assert "_initial_transform[:3, 3] = _target_center - _source_center" in script
    assert "pcutils." not in script


def test_build_workflow_script_supports_cauchy_point_to_plane_icp_registration() -> None:
    script = build_workflow_script(
        [
            {
                "category": "registration",
                "op": "run_cauchy_point_to_plane_icp_registration",
                "title": "Cauchy 加权点到面 ICP（应用到当前点云）",
                "params": {
                    "max_correspondence_distance": 0.5,
                    "max_iteration": 30,
                    "sigma": 0.5,
                    "initial_transform": "identity",
                    "apply_to_current": True,
                },
            }
        ]
    )

    assert "from utils import (" in script
    assert "    run_cauchy_point_to_plane_icp_registration," in script
    assert "run_cauchy_point_to_plane_icp_registration(" in script
    assert "sigma=0.5" in script
    assert "run_icp_registration(" not in script
    assert "current = registration_result.transformed_source" in script
    assert "pcutils." not in script


def test_build_workflow_script_supports_l1_point_to_plane_icp_registration() -> None:
    script = build_workflow_script(
        [
            {
                "category": "registration",
                "op": "run_l1_point_to_plane_icp_registration",
                "title": "L1Loss 加权点到面 ICP（应用到当前点云）",
                "params": {
                    "max_correspondence_distance": 1.0,
                    "max_iteration": 30,
                    "initial_transform": "identity",
                    "apply_to_current": True,
                },
            }
        ]
    )

    assert "from utils import (" in script
    assert "    run_l1_point_to_plane_icp_registration," in script
    assert "run_l1_point_to_plane_icp_registration(" in script
    assert "run_icp_registration(" not in script
    assert "current = registration_result.transformed_source" in script
    assert "pcutils." not in script


def test_build_workflow_script_supports_gm_point_to_plane_icp_registration() -> None:
    script = build_workflow_script(
        [
            {
                "category": "registration",
                "op": "run_gm_point_to_plane_icp_registration",
                "title": "German-McClure 加权点到面 ICP（应用到当前点云）",
                "params": {
                    "max_correspondence_distance": 0.5,
                    "max_iteration": 30,
                    "sigma": 0.5,
                    "initial_transform": "identity",
                    "apply_to_current": True,
                },
            }
        ]
    )

    assert "from utils import (" in script
    assert "    run_gm_point_to_plane_icp_registration," in script
    assert "run_gm_point_to_plane_icp_registration(" in script
    assert "sigma=0.5" in script
    assert "run_icp_registration(" not in script
    assert "current = registration_result.transformed_source" in script
    assert "pcutils." not in script


def test_build_workflow_script_supports_huber_point_to_plane_icp_registration() -> None:
    script = build_workflow_script(
        [
            {
                "category": "registration",
                "op": "run_huber_point_to_plane_icp_registration",
                "title": "Huber 加权点到面 ICP（应用到当前点云）",
                "params": {
                    "max_correspondence_distance": 0.5,
                    "max_iteration": 30,
                    "sigma": 0.5,
                    "initial_transform": "identity",
                    "apply_to_current": True,
                },
            }
        ]
    )

    assert "from utils import (" in script
    assert "    run_huber_point_to_plane_icp_registration," in script
    assert "run_huber_point_to_plane_icp_registration(" in script
    assert "sigma=0.5" in script
    assert "run_icp_registration(" not in script
    assert "current = registration_result.transformed_source" in script
    assert "pcutils." not in script


def test_build_workflow_script_supports_gicp_registration() -> None:
    script = build_workflow_script(
        [
            {
                "category": "registration",
                "op": "run_gicp_registration",
                "title": "GICP 配准（应用到当前点云）",
                "params": {
                    "max_correspondence_distance": 0.2,
                    "max_iteration": 35,
                    "initial_transform": "identity",
                    "apply_to_current": True,
                },
            }
        ]
    )

    assert "from utils import (" in script
    assert "    run_gicp_registration," in script
    assert "run_gicp_registration(" in script
    assert "run_icp_registration(" not in script
    assert "max_iteration=35" in script
    assert "current = registration_result.transformed_source" in script
    assert "pcutils." not in script


def test_build_workflow_script_supports_corresponding_points_svd_registration() -> None:
    script = build_workflow_script(
        [
            {
                "category": "registration",
                "op": "run_corresponding_points_svd_registration",
                "title": "对应点集 SVD 配准（应用到当前点云）",
                "params": {
                    "max_correspondence_distance": 0.1,
                    "apply_to_current": True,
                },
            }
        ]
    )

    assert "from utils import (" in script
    assert "    run_corresponding_points_svd_registration," in script
    assert "run_corresponding_points_svd_registration(" in script
    assert "max_correspondence_distance=0.1" in script
    assert "current = registration_result.transformed_source" in script
    assert "run_icp_registration(" not in script
    assert "pcutils." not in script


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


def test_kmeans_output_dimensions_match_input() -> None:
    rng = np.random.default_rng(11)
    cluster_a = rng.normal(loc=[0.0, 0.0, 0.0], scale=0.03, size=(150, 3))
    cluster_b = rng.normal(loc=[1.0, 1.0, 1.0], scale=0.03, size=(150, 3))
    cluster_c = rng.normal(loc=[-1.0, 0.8, -0.8], scale=0.03, size=(150, 3))
    points = np.vstack([cluster_a, cluster_b, cluster_c])
    cloud = _build_point_cloud(points)

    result = run_kmeans_clustering(cloud, k=3, max_iterations=300, tolerance=1e-6, random_seed=42)

    assert len(result.labels) == len(cloud.points)
    assert len(result.colored_cloud.points) == len(cloud.points)
    assert result.num_clusters == 3
    assert result.centroids.shape == (3, 3)
    assert result.inertia >= 0.0


def test_euclidean_clustering_output_dimensions_match_input() -> None:
    rng = np.random.default_rng(27)
    cluster_a = rng.normal(loc=[0.0, 0.0, 0.0], scale=0.02, size=(160, 3))
    cluster_b = rng.normal(loc=[0.7, 0.7, 0.7], scale=0.02, size=(160, 3))
    points = np.vstack([cluster_a, cluster_b])
    cloud = _build_point_cloud(points)

    result = run_euclidean_clustering(
        cloud,
        tolerance=0.08,
        min_cluster_size=30,
        max_cluster_size=1000,
    )

    assert len(result.labels) == len(cloud.points)
    assert len(result.colored_cloud.points) == len(cloud.points)
    assert result.num_clusters >= 1
    assert result.cluster_sizes.shape[0] == result.num_clusters
    assert np.all(result.cluster_sizes >= 30)


def test_fast_euclidean_clustering_output_dimensions_match_input() -> None:
    rng = np.random.default_rng(91)
    cluster_a = rng.normal(loc=[0.0, 0.0, 0.0], scale=0.02, size=(140, 3))
    cluster_b = rng.normal(loc=[0.8, 0.8, 0.8], scale=0.02, size=(140, 3))
    points = np.vstack([cluster_a, cluster_b])
    cloud = _build_point_cloud(points)

    result = run_fast_euclidean_clustering(
        cloud,
        tolerance=0.08,
        max_n=80,
        min_cluster_size=20,
        max_cluster_size=1000,
    )

    assert len(result.labels) == len(cloud.points)
    assert len(result.colored_cloud.points) == len(cloud.points)
    assert result.num_clusters >= 1
    assert result.cluster_sizes.shape[0] == result.num_clusters
    assert np.all(result.cluster_sizes >= 20)


def test_surface_curvature_output_size_and_range() -> None:
    rng = np.random.default_rng(123)
    points = rng.uniform(low=-0.5, high=0.5, size=(800, 3))
    cloud = _build_point_cloud(points)

    result = run_surface_curvature(cloud, radius=0.2, min_neighbors=6, max_neighbors=30)

    assert result.curvature.shape[0] == len(cloud.points)
    assert len(result.colored_cloud.points) == len(cloud.points)
    assert np.all(result.curvature >= 0.0)
    assert 0.0 <= result.valid_ratio <= 1.0


def test_normal_estimation_output_size_and_unit_vectors() -> None:
    rng = np.random.default_rng(321)
    points = rng.uniform(low=-0.5, high=0.5, size=(800, 3))
    cloud = _build_point_cloud(points)

    result = run_normal_estimation(cloud, radius=0.2, min_neighbors=6, max_neighbors=30)

    assert result.normals.shape == (len(cloud.points), 3)
    assert len(result.normal_cloud.points) == len(cloud.points)
    assert result.normal_cloud.has_normals()
    assert 0.0 <= result.valid_ratio <= 1.0

    valid_normals = result.normals[np.linalg.norm(result.normals, axis=1) > 0]
    assert valid_normals.shape[0] > 0
    assert np.allclose(np.linalg.norm(valid_normals, axis=1), 1.0, atol=1e-6)


def test_fpfh_feature_returns_33_dimensional_descriptors() -> None:
    rng = np.random.default_rng(2026)
    points = rng.uniform(low=-0.5, high=0.5, size=(120, 3))
    cloud = _build_point_cloud(points)

    result = run_fpfh_feature(
        cloud,
        normal_radius=0.35,
        normal_max_nn=30,
        feature_radius=0.45,
        feature_max_nn=60,
    )

    assert result.dimension == 33
    assert result.num_points == len(cloud.points)
    assert result.data.shape == (33, len(cloud.points))
    assert result.normal_cloud.has_normals()


def test_run_point_cloud_centroid_supports_two_methods() -> None:
    cloud = _build_point_cloud(
        np.array(
            [
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 4.0, 0.0],
                [0.0, 0.0, 6.0],
            ],
            dtype=float,
        )
    )

    result_open3d = run_point_cloud_centroid(cloud, method="open3d")
    result_numpy = run_point_cloud_centroid(cloud, method="numpy_mean")

    expected = np.array([0.5, 1.0, 1.5], dtype=float)
    assert np.allclose(result_open3d.center, expected)
    assert np.allclose(result_numpy.center, expected)
    assert result_open3d.method == "open3d"
    assert result_numpy.method == "numpy_mean"
    assert result_open3d.point_count == 4


def test_run_point_cloud_demean_supports_two_methods() -> None:
    cloud = _build_point_cloud(
        np.array(
            [
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 4.0, 0.0],
                [0.0, 0.0, 6.0],
            ],
            dtype=float,
        )
    )

    result_open3d = run_point_cloud_demean(cloud, method="open3d")
    result_numpy = run_point_cloud_demean(cloud, method="numpy_mean")

    demeaned_open3d = np.asarray(result_open3d.demeaned_cloud.points)
    demeaned_numpy = np.asarray(result_numpy.demeaned_cloud.points)

    assert np.allclose(np.mean(demeaned_open3d, axis=0), [0.0, 0.0, 0.0], atol=1e-8)
    assert np.allclose(np.mean(demeaned_numpy, axis=0), [0.0, 0.0, 0.0], atol=1e-8)
    assert np.allclose(demeaned_open3d, demeaned_numpy)
    assert result_open3d.method == "open3d"
    assert result_numpy.method == "numpy_mean"
    assert result_open3d.point_count == 4


def test_run_point_cloud_bounds_returns_min_max_and_extent() -> None:
    cloud = _build_point_cloud(
        np.array(
            [
                [0.0, 1.0, -2.0],
                [2.0, 4.0, 3.0],
                [-1.0, 2.5, 1.0],
            ],
            dtype=float,
        )
    )

    result = run_point_cloud_bounds(cloud)

    assert np.allclose(result.min_bound, [-1.0, 1.0, -2.0])
    assert np.allclose(result.max_bound, [2.0, 4.0, 3.0])
    assert np.allclose(result.extent, [3.0, 3.0, 5.0])
    assert result.point_count == 3


def test_run_point_cloud_statistics_returns_sample_statistics() -> None:
    cloud = _build_point_cloud(
        np.array(
            [
                [0.0, 0.0, 0.0],
                [2.0, 2.0, 2.0],
                [4.0, 4.0, 4.0],
            ],
            dtype=float,
        )
    )

    result = run_point_cloud_statistics(cloud, ddof=1)

    assert np.allclose(result.mean, [2.0, 2.0, 2.0])
    assert np.allclose(result.variance, [4.0, 4.0, 4.0])
    assert np.allclose(result.standard_deviation, [2.0, 2.0, 2.0])
    assert result.point_count == 3
    assert result.ddof == 1


def test_run_point_cloud_covariance_returns_center_and_matrix() -> None:
    cloud = _build_point_cloud(
        np.array(
            [
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 4.0, 0.0],
                [0.0, 0.0, 6.0],
            ],
            dtype=float,
        )
    )

    result = run_point_cloud_covariance(cloud)

    expected_center = np.array([0.5, 1.0, 1.5], dtype=float)
    expected_covariance = np.cov(np.asarray(cloud.points).T, bias=True)
    assert np.allclose(result.center, expected_center)
    assert result.covariance.shape == (3, 3)
    assert np.allclose(result.covariance, expected_covariance)
    assert result.point_count == 4


def test_run_point_cloud_elevation_heatmap_adds_colors() -> None:
    cloud = _build_point_cloud(
        np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 2.0, 3.0],
                [2.0, 4.0, 6.0],
            ],
            dtype=float,
        )
    )

    result = run_point_cloud_elevation_heatmap(cloud, axis="z")

    colors = np.asarray(result.colored_cloud.colors)
    assert result.axis == "z"
    assert np.isclose(result.min_value, 0.0)
    assert np.isclose(result.max_value, 6.0)
    assert result.point_count == 3
    assert colors.shape == (3, 3)
    assert np.all(colors >= 0.0)
    assert np.all(colors <= 1.0)


def test_normal_estimation_aligns_with_reference_direction() -> None:
    cloud = _build_planar_cloud(grid_size=9, z_value=0.0)

    result = run_normal_estimation(
        cloud,
        radius=0.2,
        min_neighbors=6,
        max_neighbors=30,
        orientation_method="align_direction",
        orientation_reference=[0.0, 0.0, 1.0],
    )

    valid_normals = result.normals[np.linalg.norm(result.normals, axis=1) > 0]
    assert valid_normals.shape[0] > 0
    assert np.all(valid_normals[:, 2] >= -1e-8)


def test_normal_estimation_orients_towards_camera() -> None:
    cloud = _build_planar_cloud(grid_size=9, z_value=1.0)

    result = run_normal_estimation(
        cloud,
        radius=0.2,
        min_neighbors=6,
        max_neighbors=30,
        orientation_method="camera_location",
        camera_location=[0.0, 0.0, 0.0],
    )

    points = np.asarray(cloud.points)
    valid_mask = np.linalg.norm(result.normals, axis=1) > 0
    valid_normals = result.normals[valid_mask]
    view_dirs = -points[valid_mask]
    assert valid_normals.shape[0] > 0
    assert np.all(np.einsum("ij,ij->i", valid_normals, view_dirs) >= -1e-8)


def test_normal_estimation_consistent_tangent_plane_keeps_consistent_sign() -> None:
    cloud = _build_planar_cloud(grid_size=9, z_value=0.0)

    result = run_normal_estimation(
        cloud,
        radius=0.2,
        min_neighbors=6,
        max_neighbors=30,
        orientation_method="consistent_tangent_plane",
        consistent_k=10,
    )

    valid_normals = result.normals[np.linalg.norm(result.normals, axis=1) > 0]
    assert valid_normals.shape[0] > 0
    reference = valid_normals[0]
    assert np.all(valid_normals @ reference >= -1e-8)


def test_convex_hull_returns_vertex_subset_and_lines() -> None:
    cube_points = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.5, 0.5, 0.5],
        ],
        dtype=float,
    )
    cloud = _build_point_cloud(cube_points)

    result = run_convex_hull(cloud)

    assert len(result.hull_vertex_cloud.points) == 8
    assert len(result.hull_removed_cloud.points) == 1
    assert len(result.hull_interior_cloud.points) == 1
    assert result.hull_vertex_indices.shape[0] == 8
    assert result.hull_interior_indices.shape[0] == 1
    assert result.hull_line_set.has_lines()
    assert result.hull_highlight_cloud.has_colors()
    assert 0.0 < result.hull_vertex_ratio < 1.0
    assert 0.0 < result.hull_interior_ratio < 1.0
    assert np.isclose(result.surface_area, 6.0)
    assert np.isclose(result.volume, 1.0)


def test_convex_hull_volume_fallback_works_for_non_watertight_mesh() -> None:
    planes = []
    plane_specs = [
        ("x", -1.0),
        ("x", 1.0),
        ("y", -0.5),
        ("y", 0.5),
        ("z", -0.25),
        ("z", 0.25),
    ]
    a = np.linspace(-1.0, 1.0, 15)
    b = np.linspace(-0.5, 0.5, 11)
    c = np.linspace(-0.25, 0.25, 9)
    for axis_name, axis_value in plane_specs:
        if axis_name == "x":
            yy, zz = np.meshgrid(b, c)
            xx = np.full_like(yy, axis_value, dtype=float)
            planes.append(np.column_stack([xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)]))
        elif axis_name == "y":
            xx, zz = np.meshgrid(a, c)
            yy = np.full_like(xx, axis_value, dtype=float)
            planes.append(np.column_stack([xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)]))
        else:
            xx, yy = np.meshgrid(a, b)
            zz = np.full_like(xx, axis_value, dtype=float)
            planes.append(np.column_stack([xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)]))

    cloud = _build_point_cloud(np.vstack(planes))

    result = run_convex_hull(cloud)

    assert np.isclose(result.surface_area, 7.0, atol=1e-6)
    assert np.isclose(result.volume, 1.0, atol=1e-6)


def test_bounding_boxes_return_expected_geometry() -> None:
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 4.0, 0.0],
            [2.0, 4.0, 0.0],
            [0.0, 0.0, 6.0],
            [2.0, 0.0, 6.0],
            [0.0, 4.0, 6.0],
            [2.0, 4.0, 6.0],
        ],
        dtype=float,
    )
    cloud = _build_point_cloud(points)

    result = run_bounding_boxes(cloud)

    assert np.allclose(result.aabb_center, [1.0, 2.0, 3.0])
    assert np.allclose(result.aabb_extent, [2.0, 4.0, 6.0])
    assert np.allclose(result.aabb_half_extent, [1.0, 2.0, 3.0])
    assert np.allclose(result.aabb_min_bound, [0.0, 0.0, 0.0])
    assert np.allclose(result.aabb_max_bound, [2.0, 4.0, 6.0])
    assert np.isclose(result.aabb_max_extent, 6.0)
    assert result.aabb_vertices.shape == (8, 3)
    assert result.obb_vertices.shape == (8, 3)
    assert result.aabb_line_set.has_lines()
    assert result.obb_line_set.has_lines()
    assert np.allclose(np.sort(result.obb_extent), [2.0, 4.0, 6.0], atol=1e-6)


def test_iss_keypoints_returns_non_empty_subset() -> None:
    face_a = []
    face_b = []
    axis = np.linspace(-1.0, 1.0, 25)
    yy, zz = np.meshgrid(axis, axis)
    xx_a = np.full_like(yy, -1.0, dtype=float)
    xx_b = np.full_like(yy, 1.0, dtype=float)
    face_a.append(np.column_stack([xx_a.reshape(-1), yy.reshape(-1), zz.reshape(-1)]))
    face_b.append(np.column_stack([xx_b.reshape(-1), yy.reshape(-1), zz.reshape(-1)]))
    xx, yy = np.meshgrid(axis, axis)
    zz_a = np.full_like(xx, -1.0, dtype=float)
    zz_b = np.full_like(xx, 1.0, dtype=float)
    points = np.vstack(
        [
            face_a[0],
            face_b[0],
            np.column_stack([xx.reshape(-1), yy.reshape(-1), zz_a.reshape(-1)]),
            np.column_stack([xx.reshape(-1), yy.reshape(-1), zz_b.reshape(-1)]),
        ]
    )
    cloud = _build_point_cloud(points)

    result = run_iss_keypoints(
        cloud,
        salient_radius=0.35,
        non_max_radius=0.35,
        gamma_21=0.8,
        gamma_32=0.5,
    )

    assert len(result.keypoint_cloud.points) > 0
    assert result.keypoint_indices.shape[0] > 0
    assert 0.0 < result.keypoint_ratio <= 1.0
    assert result.computation_ms >= 0.0
    assert result.highlighted_cloud.has_colors()


def test_normal_angle_keypoints_returns_non_empty_subset() -> None:
    planes = []
    axis = np.linspace(-1.0, 1.0, 15)
    yy, zz = np.meshgrid(axis, axis)
    xx_a = np.full_like(yy, -1.0, dtype=float)
    xx_b = np.full_like(yy, 1.0, dtype=float)
    planes.append(np.column_stack([xx_a.reshape(-1), yy.reshape(-1), zz.reshape(-1)]))
    planes.append(np.column_stack([xx_b.reshape(-1), yy.reshape(-1), zz.reshape(-1)]))
    xx, yy = np.meshgrid(axis, axis)
    zz_a = np.full_like(xx, -1.0, dtype=float)
    zz_b = np.full_like(xx, 1.0, dtype=float)
    planes.append(np.column_stack([xx.reshape(-1), yy.reshape(-1), zz_a.reshape(-1)]))
    planes.append(np.column_stack([xx.reshape(-1), yy.reshape(-1), zz_b.reshape(-1)]))
    cloud = _build_point_cloud(np.vstack(planes))

    result = run_normal_angle_keypoints(
        cloud,
        knn_num=10,
        angle_threshold_deg=30.0,
    )

    assert len(result.keypoint_cloud.points) > 0
    assert result.keypoint_indices.shape[0] > 0
    assert result.mean_angles_deg.shape[0] == len(cloud.points)
    assert 0.0 < result.keypoint_ratio <= 1.0
    assert result.highlighted_cloud.has_colors()


def test_segment_by_curvature_range_returns_subset() -> None:
    rng = np.random.default_rng(7)
    points = rng.uniform(low=-1.0, high=1.0, size=(1200, 3))
    cloud = _build_point_cloud(points)
    curvature_result = run_surface_curvature(
        cloud,
        radius=0.35,
        min_neighbors=6,
        max_neighbors=30,
    )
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


def test_plane_segmentation_returns_inlier_subset() -> None:
    cloud = _build_planar_cloud(grid_size=12, z_value=0.0)

    result = run_plane_segmentation(
        cloud,
        distance_threshold=1e-6,
        ransac_n=3,
        num_iterations=100,
    )

    assert result.inlier_indices.shape[0] == len(cloud.points)
    assert len(result.inlier_cloud.points) == len(cloud.points)
    assert len(result.outlier_cloud.points) == 0
    assert np.isclose(abs(result.plane_model[2]), 1.0, atol=1e-6)


def test_plane_segmentation_pyransac3d_returns_inlier_subset() -> None:
    cloud = _build_planar_cloud(grid_size=12, z_value=0.0)

    result = run_plane_segmentation(
        cloud,
        method="pyransac3d",
        distance_threshold=1e-6,
        ransac_n=3,
        num_iterations=100,
        random_seed=0,
    )

    assert result.inlier_indices.shape[0] == len(cloud.points)
    assert len(result.inlier_cloud.points) == len(cloud.points)
    assert len(result.outlier_cloud.points) == 0
    assert np.isclose(abs(result.plane_model[2]), 1.0, atol=1e-6)


def test_multi_plane_segmentation_extracts_two_planes() -> None:
    axis = np.linspace(-0.5, 0.5, 20)
    xx, yy = np.meshgrid(axis, axis)
    plane_a = np.column_stack([xx.reshape(-1), yy.reshape(-1), np.zeros(xx.size)])
    plane_b = np.column_stack([xx.reshape(-1), yy.reshape(-1), np.full(xx.size, 1.0)])
    noise = np.array([[2.0, 2.0, 2.0], [2.1, 2.0, 2.0], [2.0, 2.1, 2.0]], dtype=float)
    cloud = _build_point_cloud(np.vstack([plane_a, plane_b, noise]))

    result = run_multi_plane_segmentation(
        cloud,
        distance_threshold=1e-6,
        ransac_n=3,
        num_iterations=200,
        min_plane_points=100,
        max_planes=4,
        random_seed=0,
    )

    assert len(result.plane_clouds) == 2
    assert result.plane_sizes.shape == (2,)
    assert np.all(result.plane_sizes == 400)
    assert len(result.merged_plane_cloud.points) == 800
    assert result.remaining_point_count == 3
    assert len(result.remaining_cloud.points) == 3


def test_multi_plane_segmentation_pyransac3d_method_extracts_two_planes() -> None:
    axis = np.linspace(-0.5, 0.5, 20)
    xx, yy = np.meshgrid(axis, axis)
    plane_a = np.column_stack([xx.reshape(-1), yy.reshape(-1), np.zeros(xx.size)])
    plane_b = np.column_stack([xx.reshape(-1), yy.reshape(-1), np.full(xx.size, 1.0)])
    noise = np.array([[2.0, 2.0, 2.0], [2.1, 2.0, 2.0], [2.0, 2.1, 2.0]], dtype=float)
    cloud = _build_point_cloud(np.vstack([plane_a, plane_b, noise]))

    result = run_multi_plane_segmentation(
        cloud,
        method="pyransac3d",
        distance_threshold=1e-6,
        ransac_n=3,
        num_iterations=300,
        min_plane_points=100,
        max_planes=4,
        random_seed=0,
    )

    assert len(result.plane_clouds) == 2
    assert result.plane_sizes.shape == (2,)
    assert np.all(result.plane_sizes == 400)
    assert len(result.merged_plane_cloud.points) == 800
    assert result.remaining_point_count == 3


def test_multi_plane_segmentation_lsq_methods_extract_multiple_planes() -> None:
    axis = np.linspace(-0.5, 0.5, 20)
    xx, yy = np.meshgrid(axis, axis)
    plane_a = np.column_stack([xx.reshape(-1), yy.reshape(-1), np.zeros(xx.size)])
    plane_b = np.column_stack([xx.reshape(-1), yy.reshape(-1), np.full(xx.size, 1.0)])
    noise = np.array([[2.0, 2.0, 2.0], [2.1, 2.0, 2.0], [2.0, 2.1, 2.0]], dtype=float)
    cloud = _build_point_cloud(np.vstack([plane_a, plane_b, noise]))

    for method in ("pca_lsq", "svd_lsq"):
        result = run_multi_plane_segmentation(
            cloud,
            method=method,
            distance_threshold=1e-6,
            ransac_n=3,
            num_iterations=20,
            min_plane_points=100,
            max_planes=4,
            random_seed=0,
            lsq_candidate_neighbors=30,
        )

        assert len(result.plane_clouds) == 2
        assert result.plane_sizes.shape == (2,)
        assert np.all(result.plane_sizes == 400)
        assert len(result.merged_plane_cloud.points) == 800
        assert result.remaining_point_count == 3


def test_line_segmentation_returns_line_inlier_subset() -> None:
    t = np.linspace(-1.0, 1.0, 120)
    direction = np.asarray([1.0, 2.0, -0.5], dtype=float)
    direction = direction / np.linalg.norm(direction)
    point0 = np.asarray([0.3, -0.1, 0.6], dtype=float)
    line_points = point0 + np.outer(t, direction)
    noise = np.array(
        [
            [2.0, 2.0, 2.0],
            [2.2, 2.0, 1.7],
            [-1.8, 1.6, 2.1],
            [1.7, -1.5, 1.9],
        ],
        dtype=float,
    )
    cloud = _build_point_cloud(np.vstack([line_points, noise]))

    result = run_line_segmentation(
        cloud,
        distance_threshold=1e-6,
        num_iterations=1000,
        min_inliers=80,
        random_seed=0,
    )

    assert len(result.inlier_cloud.points) == 120
    assert len(result.outlier_cloud.points) == 4
    assert result.inlier_indices.shape[0] == 120
    assert np.isclose(abs(np.dot(result.direction, direction)), 1.0, atol=1e-6)


def test_multi_line_segmentation_extracts_multiple_lines() -> None:
    t = np.linspace(-1.0, 1.0, 80)
    direction_a = np.asarray([1.0, 0.2, 0.0], dtype=float)
    direction_a = direction_a / np.linalg.norm(direction_a)
    direction_b = np.asarray([0.0, 1.0, 0.3], dtype=float)
    direction_b = direction_b / np.linalg.norm(direction_b)
    point_a = np.asarray([-0.4, 0.0, 0.2], dtype=float)
    point_b = np.asarray([0.8, -0.2, 0.5], dtype=float)
    line_a = point_a + np.outer(t, direction_a)
    line_b = point_b + np.outer(t, direction_b)
    noise = np.asarray(
        [
            [3.0, 3.0, 3.0],
            [-2.5, 2.0, 1.5],
            [2.2, -2.0, -1.5],
        ],
        dtype=float,
    )
    cloud = _build_point_cloud(np.vstack([line_a, line_b, noise]))

    result = run_multi_line_segmentation(
        cloud,
        method="numpy",
        distance_threshold=1e-6,
        num_iterations=500,
        min_line_points=60,
        max_lines=4,
        random_seed=0,
    )

    assert len(result.line_clouds) == 2
    assert result.line_sizes.shape == (2,)
    assert np.all(result.line_sizes == 80)
    assert len(result.merged_line_cloud.points) == 160
    assert result.remaining_point_count == 3
    assert len(result.remaining_cloud.points) == 3
    assert result.extracted_point_count == 160


def test_multi_line_segmentation_svd_method_extracts_multiple_lines() -> None:
    t = np.linspace(-1.0, 1.0, 80)
    direction_a = np.asarray([1.0, 0.1, 0.0], dtype=float)
    direction_a = direction_a / np.linalg.norm(direction_a)
    direction_b = np.asarray([0.0, 1.0, 0.2], dtype=float)
    direction_b = direction_b / np.linalg.norm(direction_b)
    point_a = np.asarray([-0.5, -0.4, 0.0], dtype=float)
    point_b = np.asarray([0.8, 0.3, 0.5], dtype=float)
    line_a = point_a + np.outer(t, direction_a)
    line_b = point_b + np.outer(t, direction_b)
    noise = np.asarray(
        [
            [3.0, 3.0, 3.0],
            [-2.5, 2.0, 1.5],
            [2.2, -2.0, -1.5],
        ],
        dtype=float,
    )
    cloud = _build_point_cloud(np.vstack([line_a, line_b, noise]))

    result = run_multi_line_segmentation(
        cloud,
        method="svd_lsq",
        distance_threshold=1e-6,
        num_iterations=80,
        min_line_points=60,
        max_lines=4,
        random_seed=0,
        svd_candidate_neighbors=8,
    )

    assert len(result.line_clouds) == 2
    assert result.line_sizes.shape == (2,)
    assert np.all(result.line_sizes == 80)
    assert len(result.merged_line_cloud.points) == 160
    assert result.remaining_point_count == 3


def test_line_least_squares_svd_returns_line_inlier_subset() -> None:
    t = np.linspace(-1.0, 1.0, 120)
    direction = np.asarray([0.5, -0.25, 1.0], dtype=float)
    direction = direction / np.linalg.norm(direction)
    point0 = np.asarray([0.3, -0.1, 0.6], dtype=float)
    line_points = point0 + np.outer(t, direction)
    cloud = _build_point_cloud(line_points)

    result = run_line_least_squares_svd(
        cloud,
        distance_threshold=1e-6,
        min_inliers=100,
    )

    assert len(result.inlier_cloud.points) == 120
    assert len(result.outlier_cloud.points) == 0
    assert result.inlier_indices.shape[0] == 120
    assert np.isclose(abs(np.dot(result.direction, direction)), 1.0, atol=1e-6)


def test_line_least_squares_z_parameter_returns_line_inlier_subset() -> None:
    z = np.linspace(-1.0, 1.0, 120)
    x = 0.5 * z + 0.3
    y = -0.25 * z - 0.1
    points = np.column_stack([x, y, z])
    expected_direction = np.asarray([0.5, -0.25, 1.0], dtype=float)
    expected_direction = expected_direction / np.linalg.norm(expected_direction)
    cloud = _build_point_cloud(points)

    result = run_line_least_squares_z_parameter(
        cloud,
        distance_threshold=1e-6,
        min_inliers=100,
    )

    assert len(result.inlier_cloud.points) == 120
    assert len(result.outlier_cloud.points) == 0
    assert result.inlier_indices.shape[0] == 120
    assert np.isclose(abs(np.dot(result.direction, expected_direction)), 1.0, atol=1e-6)


def test_circle3d_least_squares_recovers_center_radius_and_normal() -> None:
    expected_center = np.asarray([0.4, -0.25, 0.7], dtype=float)
    expected_radius = 1.2
    basis_u = np.asarray([1.0, 1.0, 0.0], dtype=float)
    basis_u = basis_u / np.linalg.norm(basis_u)
    expected_normal = np.asarray([0.2, -0.3, 1.0], dtype=float)
    expected_normal = expected_normal / np.linalg.norm(expected_normal)
    basis_v = np.cross(expected_normal, basis_u)
    basis_v = basis_v / np.linalg.norm(basis_v)
    basis_u = np.cross(basis_v, expected_normal)
    basis_u = basis_u / np.linalg.norm(basis_u)
    points = _build_space_circle_points(expected_center, expected_radius, basis_u, basis_v)
    cloud = _build_point_cloud(points)

    result = run_circle3d_least_squares(
        cloud,
        distance_threshold=1e-8,
        min_inliers=100,
    )

    assert len(result.inlier_cloud.points) == len(cloud.points)
    assert len(result.outlier_cloud.points) == 0
    assert np.allclose(result.center, expected_center, atol=1e-10)
    assert np.isclose(result.radius, expected_radius, atol=1e-10)
    assert np.isclose(abs(np.dot(result.normal, expected_normal)), 1.0, atol=1e-10)
    assert result.rmse < 1e-10


def test_circle3d_indirect_adjustment_recovers_center_and_radius() -> None:
    expected_center = np.asarray([-0.3, 0.55, -0.2], dtype=float)
    expected_radius = 0.8
    basis_u = np.asarray([0.5, 0.0, 0.8660254], dtype=float)
    basis_u = basis_u / np.linalg.norm(basis_u)
    expected_normal = np.asarray([0.0, 1.0, 0.0], dtype=float)
    basis_v = np.cross(expected_normal, basis_u)
    basis_v = basis_v / np.linalg.norm(basis_v)
    points = _build_space_circle_points(expected_center, expected_radius, basis_u, basis_v)
    cloud = _build_point_cloud(points)

    result = run_circle3d_indirect_adjustment(
        cloud,
        distance_threshold=1e-8,
        min_inliers=100,
    )

    assert len(result.inlier_cloud.points) == len(cloud.points)
    assert len(result.outlier_cloud.points) == 0
    assert np.allclose(result.center, expected_center, atol=1e-10)
    assert np.isclose(result.radius, expected_radius, atol=1e-10)
    assert np.isclose(abs(np.dot(result.normal, expected_normal)), 1.0, atol=1e-10)
    assert result.rmse < 1e-10


def test_circle3d_nonlinear_least_squares_recovers_center_and_radius() -> None:
    expected_center = np.asarray([0.1, 0.2, 0.3], dtype=float)
    expected_radius = 1.6
    expected_normal = np.asarray([1.0, 2.0, 3.0], dtype=float)
    expected_normal = expected_normal / np.linalg.norm(expected_normal)
    basis_u = np.asarray([1.0, 0.0, 0.0], dtype=float)
    basis_u = basis_u - np.dot(basis_u, expected_normal) * expected_normal
    basis_u = basis_u / np.linalg.norm(basis_u)
    basis_v = np.cross(expected_normal, basis_u)
    basis_v = basis_v / np.linalg.norm(basis_v)
    points = _build_space_circle_points(expected_center, expected_radius, basis_u, basis_v)
    cloud = _build_point_cloud(points)

    result = run_circle3d_nonlinear_least_squares(
        cloud,
        distance_threshold=1e-8,
        min_inliers=100,
    )

    assert len(result.inlier_cloud.points) == len(cloud.points)
    assert len(result.outlier_cloud.points) == 0
    assert np.allclose(result.center, expected_center, atol=1e-10)
    assert np.isclose(result.radius, expected_radius, atol=1e-10)
    assert np.isclose(abs(np.dot(result.normal, expected_normal)), 1.0, atol=1e-10)
    assert result.rmse < 1e-10


def test_circle3d_ransac_recovers_circle_with_outliers() -> None:
    expected_center = np.asarray([0.35, -0.4, 0.2], dtype=float)
    expected_radius = 1.1
    expected_normal = np.asarray([0.4, -0.2, 1.0], dtype=float)
    expected_normal = expected_normal / np.linalg.norm(expected_normal)
    basis_u = np.asarray([1.0, 0.0, 0.0], dtype=float)
    basis_u = basis_u - np.dot(basis_u, expected_normal) * expected_normal
    basis_u = basis_u / np.linalg.norm(basis_u)
    basis_v = np.cross(expected_normal, basis_u)
    basis_v = basis_v / np.linalg.norm(basis_v)
    circle_points = _build_space_circle_points(
        expected_center,
        expected_radius,
        basis_u,
        basis_v,
        count=160,
    )
    outliers = np.asarray(
        [
            [3.0, 3.0, 3.0],
            [-2.5, 2.0, 1.5],
            [2.2, -2.0, -1.5],
            [-2.0, -2.5, 2.0],
        ],
        dtype=float,
    )
    cloud = _build_point_cloud(np.vstack([circle_points, outliers]))

    result = run_circle3d_ransac(
        cloud,
        distance_threshold=1e-6,
        num_iterations=500,
        min_inliers=140,
        random_seed=3,
    )

    assert len(result.inlier_cloud.points) == 160
    assert len(result.outlier_cloud.points) == 4
    assert result.inlier_indices.shape[0] == 160
    assert np.allclose(result.center, expected_center, atol=1e-8)
    assert np.isclose(result.radius, expected_radius, atol=1e-8)
    assert np.isclose(abs(np.dot(result.normal, expected_normal)), 1.0, atol=1e-8)


def test_region_growing_segmentation_returns_multiple_regions() -> None:
    axis = np.linspace(-0.5, 0.5, 15)
    xx, yy = np.meshgrid(axis, axis)
    plane_a = np.column_stack([xx.reshape(-1), yy.reshape(-1), np.zeros(xx.size)])
    yy2, zz2 = np.meshgrid(axis, axis)
    plane_b = np.column_stack([np.full(yy2.size, 1.0), yy2.reshape(-1), zz2.reshape(-1)])
    cloud = _build_point_cloud(np.vstack([plane_a, plane_b]))

    result = run_region_growing_segmentation(
        cloud,
        min_cluster_size=50,
        max_cluster_size=1000,
        neighbour_number=20,
        theta_threshold_deg=20.0,
        curvature_threshold=0.1,
    )

    assert result.num_clusters >= 2
    assert result.cluster_sizes.shape[0] == result.num_clusters
    assert np.all(result.cluster_sizes >= 50)
    assert len(result.colored_cloud.points) == len(cloud.points)
    assert np.count_nonzero(result.labels >= 0) > 0


def test_sphere_segmentation_returns_inlier_subset() -> None:
    phi = np.linspace(0.2, np.pi - 0.2, 12)
    theta = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    pp, tt = np.meshgrid(phi, theta)
    x = np.sin(pp) * np.cos(tt)
    y = np.sin(pp) * np.sin(tt)
    z = np.cos(pp)
    sphere_points = np.column_stack([x.reshape(-1), y.reshape(-1), z.reshape(-1)])
    cloud = _build_point_cloud(sphere_points.astype(float))

    result = run_sphere_segmentation(
        cloud,
        distance_threshold=1e-4,
        num_iterations=2000,
        min_inliers=100,
    )

    assert len(result.inlier_cloud.points) == len(cloud.points)
    assert len(result.outlier_cloud.points) == 0
    assert np.allclose(result.center, [0.0, 0.0, 0.0], atol=1e-2)
    assert np.isclose(result.radius, 1.0, atol=1e-2)


def test_sphere_least_squares_returns_sphere_inlier_subset() -> None:
    phi = np.linspace(0.2, np.pi - 0.2, 12)
    theta = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    pp, tt = np.meshgrid(phi, theta)
    expected_center = np.asarray([0.4, -0.2, 0.7], dtype=float)
    expected_radius = 1.5
    x = expected_center[0] + expected_radius * np.sin(pp) * np.cos(tt)
    y = expected_center[1] + expected_radius * np.sin(pp) * np.sin(tt)
    z = expected_center[2] + expected_radius * np.cos(pp)
    sphere_points = np.column_stack([x.reshape(-1), y.reshape(-1), z.reshape(-1)])
    cloud = _build_point_cloud(sphere_points.astype(float))

    result = run_sphere_least_squares(
        cloud,
        distance_threshold=1e-8,
        min_inliers=100,
    )

    assert len(result.inlier_cloud.points) == len(cloud.points)
    assert len(result.outlier_cloud.points) == 0
    assert np.allclose(result.center, expected_center, atol=1e-10)
    assert np.isclose(result.radius, expected_radius, atol=1e-10)
    assert result.rmse is not None
    assert result.rmse < 1e-10


def test_sphere_nonlinear_least_squares_returns_sphere_inlier_subset() -> None:
    phi = np.linspace(0.2, np.pi - 0.2, 12)
    theta = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    pp, tt = np.meshgrid(phi, theta)
    expected_center = np.asarray([0.4, -0.2, 0.7], dtype=float)
    expected_radius = 1.5
    x = expected_center[0] + expected_radius * np.sin(pp) * np.cos(tt)
    y = expected_center[1] + expected_radius * np.sin(pp) * np.sin(tt)
    z = expected_center[2] + expected_radius * np.cos(pp)
    sphere_points = np.column_stack([x.reshape(-1), y.reshape(-1), z.reshape(-1)])
    cloud = _build_point_cloud(sphere_points.astype(float))

    result = run_sphere_nonlinear_least_squares(
        cloud,
        distance_threshold=1e-8,
        min_inliers=100,
    )

    assert len(result.inlier_cloud.points) == len(cloud.points)
    assert len(result.outlier_cloud.points) == 0
    assert np.allclose(result.center, expected_center, atol=1e-10)
    assert np.isclose(result.radius, expected_radius, atol=1e-10)
    assert result.rmse is not None
    assert result.rmse < 1e-10


def test_quadric_surface_fitting_recovers_coefficients() -> None:
    axis = np.linspace(-1.0, 1.0, 15)
    xx, yy = np.meshgrid(axis, axis)
    expected = np.asarray([0.5, -0.2, 0.3, 0.1, -0.4, 1.2], dtype=float)
    zz = (
        expected[0] * xx**2
        + expected[1] * xx * yy
        + expected[2] * yy**2
        + expected[3] * xx
        + expected[4] * yy
        + expected[5]
    )
    cloud = _build_point_cloud(
        np.column_stack([xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)])
    )

    result = run_quadric_surface_fitting(
        cloud,
        distance_threshold=1e-8,
        dependent_axis="z",
    )

    assert len(result.inlier_cloud.points) == len(cloud.points)
    assert len(result.outlier_cloud.points) == 0
    assert result.inlier_indices.shape[0] == len(cloud.points)
    assert np.allclose(result.coefficients, expected, atol=1e-10)
    assert result.dependent_axis == "z"
    assert result.independent_axes == ("x", "y")
    assert result.rmse < 1e-10


def test_quadric_surface_fitting_supports_x_and_y_dependent_axes() -> None:
    axis = np.linspace(-1.0, 1.0, 15)
    uu, vv = np.meshgrid(axis, axis)
    expected = np.asarray([0.4, 0.15, -0.2, 0.3, -0.1, 0.7], dtype=float)
    fitted = (
        expected[0] * uu**2
        + expected[1] * uu * vv
        + expected[2] * vv**2
        + expected[3] * uu
        + expected[4] * vv
        + expected[5]
    )

    x_cloud = _build_point_cloud(
        np.column_stack([fitted.reshape(-1), uu.reshape(-1), vv.reshape(-1)])
    )
    x_result = run_quadric_surface_fitting(
        x_cloud,
        distance_threshold=1e-8,
        dependent_axis="x",
    )

    assert np.allclose(x_result.coefficients, expected, atol=1e-10)
    assert x_result.dependent_axis == "x"
    assert x_result.independent_axes == ("y", "z")
    assert x_result.inlier_indices.shape[0] == len(x_cloud.points)

    y_cloud = _build_point_cloud(
        np.column_stack([uu.reshape(-1), fitted.reshape(-1), vv.reshape(-1)])
    )
    y_result = run_quadric_surface_fitting(
        y_cloud,
        distance_threshold=1e-8,
        dependent_axis="y",
    )

    assert np.allclose(y_result.coefficients, expected, atol=1e-10)
    assert y_result.dependent_axis == "y"
    assert y_result.independent_axes == ("x", "z")
    assert y_result.inlier_indices.shape[0] == len(y_cloud.points)
