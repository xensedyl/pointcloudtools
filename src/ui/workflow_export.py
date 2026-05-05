"""Generate reproducible workflow Python script from UI operation history."""
from __future__ import annotations

import json
from typing import Any


def _literal(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _format_utils_imports(import_names: set[str]) -> str:
    if not import_names:
        return ""

    lines = ["from utils import ("]
    lines.extend(f"    {name}," for name in sorted(import_names))
    lines.append(")")
    return "\n".join(lines) + "\n"


def _script_prelude(import_names: set[str]) -> str:
    utils_imports = _format_utils_imports(import_names)
    return """\
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

# 允许从任意目录（例如 examples/）直接运行本脚本：把项目根目录加入 sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

""" + utils_imports + """


def _select_non_noise(point_cloud: o3d.geometry.PointCloud, labels: np.ndarray) -> o3d.geometry.PointCloud:
    selected_indices = np.flatnonzero(labels >= 0).astype(np.int32)
    if selected_indices.size == 0:
        raise ValueError("No non-noise cluster points selected.")
    return point_cloud.select_by_index(selected_indices.tolist())


def run_pipeline(
    source_path: str,
    output_path: str,
    target_path: str | None = None,
    registration_output_path: str | None = None,
) -> None:
    source = o3d.io.read_point_cloud(source_path)
    if source.is_empty():
        raise ValueError(f"Source point cloud is empty: {source_path}")

    current = source
    registration_result = None

"""


def _script_main() -> str:
    return """
    # Export processed current point cloud
    out_parent = Path(output_path).parent
    if str(out_parent) not in {"", "."}:
        out_parent.mkdir(parents=True, exist_ok=True)
    ok = o3d.io.write_point_cloud(output_path, current)
    if not ok:
        raise RuntimeError(f"Failed to write processed cloud to: {output_path}")

    # Optional export for registration result
    if registration_output_path and registration_result is not None:
        reg_parent = Path(registration_output_path).parent
        if str(reg_parent) not in {"", "."}:
            reg_parent.mkdir(parents=True, exist_ok=True)
        ok_reg = o3d.io.write_point_cloud(registration_output_path, registration_result.transformed_source)
        if not ok_reg:
            raise RuntimeError(
                f"Failed to write registration cloud to: {registration_output_path}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay point cloud workflow exported from Streamlit UI.")
    parser.add_argument("--source", required=True, help="Input source point cloud path.")
    parser.add_argument("--output", required=True, help="Output path for processed source cloud.")
    parser.add_argument("--target", default=None, help="Input target point cloud path for registration.")
    parser.add_argument(
        "--registration-output",
        default=None,
        help="Output path for registered source cloud (when registration steps exist).",
    )
    args = parser.parse_args()

    run_pipeline(
        source_path=args.source,
        output_path=args.output,
        target_path=args.target,
        registration_output_path=args.registration_output,
    )


if __name__ == "__main__":
    main()
"""


def _required_source_imports(step: dict[str, Any]) -> set[str]:
    op = step.get("op")
    params = step.get("params", {})

    direct_ops = {
        "apply_statistical_filter",
        "apply_guided_filter",
        "apply_mean_filter",
        "apply_median_filter",
        "apply_radius_filter",
        "apply_pass_through_filter",
        "apply_voxel_downsample",
        "apply_uniform_downsample",
        "apply_random_downsample",
        "apply_farthest_point_downsample",
        "apply_curvature_aware_downsample",
        "apply_axis_aligned_crop",
        "run_plane_least_squares_pca",
        "run_plane_least_squares_svd",
        "run_multi_plane_segmentation",
        "run_multi_line_segmentation",
        "run_circle3d_indirect_adjustment",
        "run_circle3d_least_squares",
        "run_circle3d_nonlinear_least_squares",
        "run_circle3d_ransac",
        "run_line_segmentation",
        "run_line_least_squares_svd",
        "run_line_least_squares_z_parameter",
        "run_sphere_segmentation",
        "run_sphere_least_squares",
        "run_sphere_nonlinear_least_squares",
        "run_quadric_surface_fitting",
        "run_point_cloud_centroid",
        "run_point_cloud_demean",
        "run_point_cloud_bounds",
        "run_point_cloud_statistics",
        "run_point_cloud_covariance",
        "run_point_cloud_elevation_heatmap",
        "run_normal_estimation",
        "run_bounding_boxes",
        "run_fpfh_feature",
        "run_iss_keypoints",
        "run_normal_angle_keypoints",
    }
    if op in direct_ops:
        return {op}

    if op == "run_plane_segmentation":
        if params.get("method") == "pca_lsq":
            return {"run_plane_least_squares_pca"}
        if params.get("method") == "svd_lsq":
            return {"run_plane_least_squares_svd"}
        return {"run_plane_segmentation"}
    if op in {
        "run_region_growing_segmentation_select_non_noise",
        "run_region_growing_segmentation_select_regions",
    }:
        return {"run_region_growing_segmentation"}
    if op in {
        "run_convex_hull_vertices",
        "remove_convex_hull_vertices",
        "keep_convex_hull_interior_points",
    }:
        return {"run_convex_hull"}
    if op == "segment_by_curvature_range":
        return {"run_surface_curvature", "segment_by_curvature_range"}
    if op in {
        "run_dbscan_clustering_select_non_noise",
        "run_dbscan_clustering_select_clusters",
    }:
        return {"run_dbscan_clustering"}
    if op in {
        "run_kmeans_clustering_select_all",
        "run_kmeans_clustering_select_clusters",
    }:
        return {"run_kmeans_clustering"}
    if op in {
        "run_euclidean_clustering_select_non_noise",
        "run_euclidean_clustering_select_clusters",
    }:
        return {"run_euclidean_clustering"}
    if op in {
        "run_fast_euclidean_clustering_select_non_noise",
        "run_fast_euclidean_clustering_select_clusters",
    }:
        return {"run_fast_euclidean_clustering"}
    if op == "run_multi_plane_segmentation_select_planes":
        return {"run_multi_plane_segmentation"}
    if op == "run_multi_line_segmentation_select_lines":
        return {"run_multi_line_segmentation"}
    return set()


def _required_registration_imports(step: dict[str, Any]) -> set[str]:
    op = step.get("op")
    if op in {
        "run_global_registration",
        "run_fast_global_registration",
        "run_pca_coarse_registration",
        "run_icp_registration",
        "run_robust_icp_registration",
        "run_l1_point_to_plane_icp_registration",
        "run_huber_point_to_plane_icp_registration",
        "run_gm_point_to_plane_icp_registration",
        "run_cauchy_point_to_plane_icp_registration",
        "run_gicp_registration",
        "run_corresponding_points_svd_registration",
    }:
        return {op}
    return set()


def _required_utils_imports(workflow_steps: list[dict[str, Any]]) -> set[str]:
    import_names: set[str] = set()
    for step in workflow_steps:
        if step.get("category") == "registration":
            import_names.update(_required_registration_imports(step))
        else:
            import_names.update(_required_source_imports(step))
    return import_names


def _emit_source_step(step: dict[str, Any]) -> list[str]:
    op = step.get("op")
    params = step.get("params", {})
    lines: list[str] = []

    if op == "apply_statistical_filter":
        lines.append(
            "    current = apply_statistical_filter("
            f"current, nb_neighbors={_literal(params.get('nb_neighbors'))}, "
            f"std_ratio={_literal(params.get('std_ratio'))})"
        )
    elif op == "apply_guided_filter":
        lines.append(
            "    current = apply_guided_filter("
            "current, "
            f"radius={_literal(params.get('radius'))}, "
            f"epsilon={_literal(params.get('epsilon'))}, "
            f"iterations={_literal(params.get('iterations', 1))})"
        )
    elif op == "apply_mean_filter":
        lines.append(
            "    current = apply_mean_filter("
            "current, "
            f"radius={_literal(params.get('radius'))})"
        )
    elif op == "apply_median_filter":
        lines.append(
            "    current = apply_median_filter("
            "current, "
            f"radius={_literal(params.get('radius'))})"
        )
    elif op == "apply_radius_filter":
        lines.append(
            "    current = apply_radius_filter("
            f"current, nb_points={_literal(params.get('nb_points'))}, "
            f"radius={_literal(params.get('radius'))})"
        )
    elif op == "apply_pass_through_filter":
        lines.append(
            "    current = apply_pass_through_filter("
            f"current, axis={_literal(params.get('axis'))}, "
            f"min_value={_literal(params.get('min_value'))}, "
            f"max_value={_literal(params.get('max_value'))})"
        )
    elif op == "apply_voxel_downsample":
        lines.append(
            "    current = apply_voxel_downsample("
            f"current, voxel_size={_literal(params.get('voxel_size'))})"
        )
    elif op == "apply_uniform_downsample":
        lines.append(
            "    current = apply_uniform_downsample("
            f"current, every_k_points={_literal(params.get('every_k_points'))})"
        )
    elif op == "apply_random_downsample":
        lines.append(
            "    current = apply_random_downsample("
            f"current, sampling_ratio={_literal(params.get('sampling_ratio'))})"
        )
    elif op == "apply_farthest_point_downsample":
        lines.append(
            "    current = apply_farthest_point_downsample("
            "current, "
            f"sample_count={_literal(params.get('sample_count'))}, "
            f"random_seed={_literal(params.get('random_seed', 0))})"
        )
    elif op == "apply_curvature_aware_downsample":
        lines.append(
            "    current = apply_curvature_aware_downsample("
            "current, "
            f"knn_num={_literal(params.get('knn_num'))}, "
            f"angle_threshold_deg={_literal(params.get('angle_threshold_deg'))}, "
            f"high_curvature_every_k={_literal(params.get('high_curvature_every_k'))}, "
            f"low_curvature_every_k={_literal(params.get('low_curvature_every_k'))})"
        )
    elif op == "apply_axis_aligned_crop":
        lines.append(
            "    current = apply_axis_aligned_crop("
            "current, "
            f"x_min={_literal(params.get('x_min'))}, x_max={_literal(params.get('x_max'))}, "
            f"y_min={_literal(params.get('y_min'))}, y_max={_literal(params.get('y_max'))}, "
            f"z_min={_literal(params.get('z_min'))}, z_max={_literal(params.get('z_max'))})"
        )
    elif op == "run_plane_segmentation":
        if params.get("method") == "pca_lsq":
            lines.append(
                "    _plane_result = run_plane_least_squares_pca("
                "current, "
                f"distance_threshold={_literal(params.get('distance_threshold'))})"
            )
        elif params.get("method") == "svd_lsq":
            lines.append(
                "    _plane_result = run_plane_least_squares_svd("
                "current, "
                f"distance_threshold={_literal(params.get('distance_threshold'))})"
            )
        else:
            lines.append(
                "    _plane_result = run_plane_segmentation("
                "current, "
                f"distance_threshold={_literal(params.get('distance_threshold'))}, "
                f"ransac_n={_literal(params.get('ransac_n'))}, "
                f"num_iterations={_literal(params.get('num_iterations'))}, "
                f"method={_literal('pyransac3d' if params.get('method') == 'pyransac3d' else 'open3d')}, "
                f"random_seed={_literal(params.get('random_seed', 42))})"
            )
        lines.append("    current = _plane_result.inlier_cloud")
    elif op == "run_plane_least_squares_pca":
        lines.append(
            "    _plane_result = run_plane_least_squares_pca("
            "current, "
            f"distance_threshold={_literal(params.get('distance_threshold'))})"
        )
        lines.append("    current = _plane_result.inlier_cloud")
    elif op == "run_plane_least_squares_svd":
        lines.append(
            "    _plane_result = run_plane_least_squares_svd("
            "current, "
            f"distance_threshold={_literal(params.get('distance_threshold'))})"
        )
        lines.append("    current = _plane_result.inlier_cloud")
    elif op == "run_multi_plane_segmentation":
        lines.append(
            "    _multi_plane_result = run_multi_plane_segmentation("
            "current, "
            f"method={_literal(params.get('method', 'open3d'))}, "
            f"distance_threshold={_literal(params.get('distance_threshold'))}, "
            f"ransac_n={_literal(params.get('ransac_n'))}, "
            f"num_iterations={_literal(params.get('num_iterations'))}, "
            f"min_plane_points={_literal(params.get('min_plane_points'))}, "
            f"max_planes={_literal(params.get('max_planes'))}, "
            f"random_seed={_literal(params.get('random_seed', 42))}, "
            f"lsq_candidate_neighbors={_literal(params.get('lsq_candidate_neighbors', 30))})"
        )
        if params.get("select") == "remaining":
            lines.append("    current = _multi_plane_result.remaining_cloud")
        else:
            lines.append("    _plane_idx_list = [np.asarray(idx, dtype=np.int32) for idx in _multi_plane_result.plane_indices]")
            lines.append("    _selected_indices = np.unique(np.concatenate(_plane_idx_list)).astype(np.int32) if _plane_idx_list else np.empty((0,), dtype=np.int32)")
            lines.append("    if _selected_indices.size == 0:")
            lines.append("        raise ValueError('No plane points found.')")
            lines.append("    current = current.select_by_index(_selected_indices.tolist())")
    elif op == "run_multi_line_segmentation":
        lines.append(
            "    _multi_line_result = run_multi_line_segmentation("
            "current, "
            f"method={_literal(params.get('method', 'pyransac3d'))}, "
            f"distance_threshold={_literal(params.get('distance_threshold'))}, "
            f"num_iterations={_literal(params.get('num_iterations'))}, "
            f"min_line_points={_literal(params.get('min_line_points'))}, "
            f"max_lines={_literal(params.get('max_lines'))}, "
            f"random_seed={_literal(params.get('random_seed', 42))}, "
            f"svd_candidate_neighbors={_literal(params.get('svd_candidate_neighbors', 10))})"
        )
        if params.get("select") == "remaining":
            lines.append("    current = _multi_line_result.remaining_cloud")
        else:
            lines.append("    _line_idx_list = [np.asarray(idx, dtype=np.int32) for idx in _multi_line_result.line_indices]")
            lines.append("    _selected_indices = np.unique(np.concatenate(_line_idx_list)).astype(np.int32) if _line_idx_list else np.empty((0,), dtype=np.int32)")
            lines.append("    if _selected_indices.size == 0:")
            lines.append("        raise ValueError('No line points found.')")
            lines.append("    current = current.select_by_index(_selected_indices.tolist())")
    elif op == "run_line_segmentation":
        lines.append(
            "    _line_result = run_line_segmentation("
            "current, "
            f"distance_threshold={_literal(params.get('distance_threshold'))}, "
            f"num_iterations={_literal(params.get('num_iterations'))}, "
            f"min_inliers={_literal(params.get('min_inliers'))}, "
            f"random_seed={_literal(params.get('random_seed', 42))})"
        )
        lines.append("    current = _line_result.inlier_cloud")
    elif op == "run_line_least_squares_svd":
        lines.append(
            "    _line_result = run_line_least_squares_svd("
            "current, "
            f"distance_threshold={_literal(params.get('distance_threshold'))}, "
            f"min_inliers={_literal(params.get('min_inliers'))})"
        )
        lines.append("    current = _line_result.inlier_cloud")
    elif op == "run_line_least_squares_z_parameter":
        lines.append(
            "    _line_result = run_line_least_squares_z_parameter("
            "current, "
            f"distance_threshold={_literal(params.get('distance_threshold'))}, "
            f"min_inliers={_literal(params.get('min_inliers'))})"
        )
        lines.append("    current = _line_result.inlier_cloud")
    elif op == "run_circle3d_least_squares":
        lines.append(
            "    _circle3d_result = run_circle3d_least_squares("
            "current, "
            f"distance_threshold={_literal(params.get('distance_threshold'))}, "
            f"min_inliers={_literal(params.get('min_inliers'))})"
        )
        lines.append("    current = _circle3d_result.inlier_cloud")
    elif op == "run_circle3d_ransac":
        lines.append(
            "    _circle3d_result = run_circle3d_ransac("
            "current, "
            f"distance_threshold={_literal(params.get('distance_threshold'))}, "
            f"num_iterations={_literal(params.get('num_iterations'))}, "
            f"min_inliers={_literal(params.get('min_inliers'))}, "
            f"random_seed={_literal(params.get('random_seed', 42))})"
        )
        lines.append("    current = _circle3d_result.inlier_cloud")
    elif op == "run_circle3d_indirect_adjustment":
        lines.append(
            "    _circle3d_result = run_circle3d_indirect_adjustment("
            "current, "
            f"distance_threshold={_literal(params.get('distance_threshold'))}, "
            f"min_inliers={_literal(params.get('min_inliers'))})"
        )
        lines.append("    current = _circle3d_result.inlier_cloud")
    elif op == "run_circle3d_nonlinear_least_squares":
        lines.append(
            "    _circle3d_result = run_circle3d_nonlinear_least_squares("
            "current, "
            f"distance_threshold={_literal(params.get('distance_threshold'))}, "
            f"min_inliers={_literal(params.get('min_inliers'))})"
        )
        lines.append("    current = _circle3d_result.inlier_cloud")
    elif op == "run_region_growing_segmentation_select_non_noise":
        lines.append(
            "    _region_result = run_region_growing_segmentation("
            "current, "
            f"min_cluster_size={_literal(params.get('min_cluster_size'))}, "
            f"max_cluster_size={_literal(params.get('max_cluster_size'))}, "
            f"neighbour_number={_literal(params.get('neighbour_number'))}, "
            f"theta_threshold_deg={_literal(params.get('theta_threshold_deg'))}, "
            f"curvature_threshold={_literal(params.get('curvature_threshold'))})"
        )
        lines.append("    current = _select_non_noise(current, _region_result.labels)")
    elif op == "run_region_growing_segmentation_select_regions":
        lines.append(
            "    _region_result = run_region_growing_segmentation("
            "current, "
            f"min_cluster_size={_literal(params.get('min_cluster_size'))}, "
            f"max_cluster_size={_literal(params.get('max_cluster_size'))}, "
            f"neighbour_number={_literal(params.get('neighbour_number'))}, "
            f"theta_threshold_deg={_literal(params.get('theta_threshold_deg'))}, "
            f"curvature_threshold={_literal(params.get('curvature_threshold'))})"
        )
        lines.append(
            f"    _selected_regions = np.asarray({_literal(params.get('selected_regions', []))}, dtype=np.int32) - 1"
        )
        lines.append("    _selected_mask = np.isin(_region_result.labels, _selected_regions)")
        lines.append("    _selected_indices = np.flatnonzero(_selected_mask).astype(np.int32)")
        lines.append("    if _selected_indices.size == 0:")
        lines.append("        raise ValueError('No selected region points found.')")
        lines.append("    current = current.select_by_index(_selected_indices.tolist())")
    elif op == "run_sphere_segmentation":
        lines.append(
            "    _sphere_result = run_sphere_segmentation("
            "current, "
            f"distance_threshold={_literal(params.get('distance_threshold'))}, "
            f"num_iterations={_literal(params.get('num_iterations'))}, "
            f"min_inliers={_literal(params.get('min_inliers'))})"
        )
        lines.append("    current = _sphere_result.inlier_cloud")
    elif op == "run_sphere_least_squares":
        lines.append(
            "    _sphere_result = run_sphere_least_squares("
            "current, "
            f"distance_threshold={_literal(params.get('distance_threshold'))}, "
            f"min_inliers={_literal(params.get('min_inliers'))})"
        )
        lines.append("    current = _sphere_result.inlier_cloud")
    elif op == "run_sphere_nonlinear_least_squares":
        lines.append(
            "    _sphere_result = run_sphere_nonlinear_least_squares("
            "current, "
            f"distance_threshold={_literal(params.get('distance_threshold'))}, "
            f"min_inliers={_literal(params.get('min_inliers'))})"
        )
        lines.append("    current = _sphere_result.inlier_cloud")
    elif op == "run_quadric_surface_fitting":
        lines.append(
            "    _quadric_result = run_quadric_surface_fitting("
            "current, "
            f"distance_threshold={_literal(params.get('distance_threshold'))}, "
            f"dependent_axis={_literal(params.get('dependent_axis', 'z'))})"
        )
        lines.append("    current = _quadric_result.inlier_cloud")
    elif op == "run_point_cloud_centroid":
        lines.append(
            "    _centroid_result = run_point_cloud_centroid("
            "current, "
            f"method={_literal(params.get('method', 'open3d'))})"
        )
    elif op == "run_point_cloud_demean":
        lines.append(
            "    _demean_result = run_point_cloud_demean("
            "current, "
            f"method={_literal(params.get('method', 'open3d'))})"
        )
        lines.append("    current = _demean_result.demeaned_cloud")
    elif op == "run_point_cloud_bounds":
        lines.append("    _bounds_result = run_point_cloud_bounds(current)")
    elif op == "run_point_cloud_statistics":
        lines.append(
            "    _statistics_result = run_point_cloud_statistics("
            "current, "
            f"ddof={_literal(params.get('ddof', 1))})"
        )
    elif op == "run_point_cloud_covariance":
        lines.append("    _covariance_result = run_point_cloud_covariance(current)")
    elif op == "run_point_cloud_elevation_heatmap":
        lines.append(
            "    _heatmap_result = run_point_cloud_elevation_heatmap("
            "current, "
            f"axis={_literal(params.get('axis', 'z'))})"
        )
        lines.append("    current = _heatmap_result.colored_cloud")
    elif op == "run_normal_estimation":
        normal_lines = [
            "    _normal_result = run_normal_estimation(",
            "        current,",
            f"        radius={_literal(params.get('radius'))},",
            f"        min_neighbors={_literal(params.get('min_neighbors'))},",
            f"        max_neighbors={_literal(params.get('max_neighbors'))},",
            f"        orientation_method={_literal(params.get('orientation_method', 'point_cloud_center'))},",
        ]
        orientation_method = params.get("orientation_method", "point_cloud_center")
        if orientation_method == "align_direction":
            normal_lines.append(
                f"        orientation_reference={_literal(params.get('orientation_reference', [0.0, 0.0, 1.0]))},"
            )
        elif orientation_method == "camera_location":
            normal_lines.append(
                f"        camera_location={_literal(params.get('camera_location', [0.0, 0.0, 0.0]))},"
            )
        elif orientation_method == "consistent_tangent_plane":
            normal_lines.append(
                f"        consistent_k={_literal(params.get('consistent_k', 10))},"
            )
        normal_lines.append("    )")
        lines.extend(normal_lines)
        lines.append("    current = _normal_result.normal_cloud")
    elif op == "run_convex_hull_vertices":
        lines.append("    _convex_hull_result = run_convex_hull(current)")
        lines.append("    current = _convex_hull_result.hull_vertex_cloud")
    elif op == "remove_convex_hull_vertices":
        lines.append("    _convex_hull_result = run_convex_hull(current)")
        lines.append("    current = _convex_hull_result.hull_removed_cloud")
    elif op == "keep_convex_hull_interior_points":
        lines.append("    _convex_hull_result = run_convex_hull(current)")
        lines.append("    current = _convex_hull_result.hull_interior_cloud")
    elif op == "run_bounding_boxes":
        lines.append("    _bounding_box_result = run_bounding_boxes(current)")
    elif op == "run_fpfh_feature":
        lines.append(
            "    _fpfh_result = run_fpfh_feature("
            "current, "
            f"normal_radius={_literal(params.get('normal_radius'))}, "
            f"normal_max_nn={_literal(params.get('normal_max_nn'))}, "
            f"feature_radius={_literal(params.get('feature_radius'))}, "
            f"feature_max_nn={_literal(params.get('feature_max_nn'))})"
        )
    elif op == "run_iss_keypoints":
        lines.append(
            "    _iss_result = run_iss_keypoints("
            "current, "
            f"salient_radius={_literal(params.get('salient_radius'))}, "
            f"non_max_radius={_literal(params.get('non_max_radius'))}, "
            f"gamma_21={_literal(params.get('gamma_21', 0.8))}, "
            f"gamma_32={_literal(params.get('gamma_32', 0.5))})"
        )
        lines.append("    _selected_indices = np.asarray(_iss_result.keypoint_indices, dtype=np.int32)")
        lines.append("    if _selected_indices.size == 0:")
        lines.append("        raise ValueError('No ISS keypoints found.')")
        lines.append("    current = current.select_by_index(_selected_indices.tolist())")
    elif op == "run_normal_angle_keypoints":
        lines.append(
            "    _normal_angle_result = run_normal_angle_keypoints("
            "current, "
            f"knn_num={_literal(params.get('knn_num', 10))}, "
            f"angle_threshold_deg={_literal(params.get('angle_threshold_deg', 16.0))})"
        )
        lines.append("    _selected_indices = np.asarray(_normal_angle_result.keypoint_indices, dtype=np.int32)")
        lines.append("    if _selected_indices.size == 0:")
        lines.append("        raise ValueError('No normal-angle keypoints found.')")
        lines.append("    current = current.select_by_index(_selected_indices.tolist())")
    elif op == "segment_by_curvature_range":
        lines.append(
            "    _curvature_result = run_surface_curvature("
            "current, "
            f"radius={_literal(params.get('curvature_radius'))}, "
            f"min_neighbors={_literal(params.get('curvature_min_neighbors'))}, "
            f"max_neighbors={_literal(params.get('curvature_max_neighbors', 30))})"
        )
        lines.append(
            "    _curv_segment = segment_by_curvature_range("
            "point_cloud=current, "
            "curvature=_curvature_result.curvature, "
            f"lower_threshold={_literal(params.get('lower_threshold'))}, "
            f"upper_threshold={_literal(params.get('upper_threshold'))})"
        )
        lines.append("    current = _curv_segment.selected_cloud")
    elif op == "run_dbscan_clustering_select_non_noise":
        lines.append(
            "    _dbscan_colored, _dbscan_labels, _ = run_dbscan_clustering("
            "current, "
            f"eps={_literal(params.get('eps'))}, "
            f"min_points={_literal(params.get('min_points'))})"
        )
        lines.append("    current = _select_non_noise(current, _dbscan_labels)")
    elif op == "run_dbscan_clustering_select_clusters":
        lines.append(
            "    _dbscan_colored, _dbscan_labels, _ = run_dbscan_clustering("
            "current, "
            f"eps={_literal(params.get('eps'))}, "
            f"min_points={_literal(params.get('min_points'))})"
        )
        lines.append(
            f"    _selected_clusters = np.asarray({_literal(params.get('selected_clusters', []))}, dtype=np.int32) - 1"
        )
        lines.append("    _selected_mask = np.isin(_dbscan_labels, _selected_clusters)")
        lines.append("    _selected_indices = np.flatnonzero(_selected_mask).astype(np.int32)")
        lines.append("    if _selected_indices.size == 0:")
        lines.append("        raise ValueError('No selected cluster points found.')")
        lines.append("    current = current.select_by_index(_selected_indices.tolist())")
    elif op == "run_kmeans_clustering_select_all":
        lines.append(
            "    _kmeans_result = run_kmeans_clustering("
            "current, "
            f"k={_literal(params.get('k'))}, "
            f"max_iterations={_literal(params.get('max_iterations'))}, "
            f"tolerance={_literal(params.get('tolerance'))}, "
            f"random_seed={_literal(params.get('random_seed'))})"
        )
        lines.append("    current = _select_non_noise(current, _kmeans_result.labels)")
    elif op == "run_kmeans_clustering_select_clusters":
        lines.append(
            "    _kmeans_result = run_kmeans_clustering("
            "current, "
            f"k={_literal(params.get('k'))}, "
            f"max_iterations={_literal(params.get('max_iterations'))}, "
            f"tolerance={_literal(params.get('tolerance'))}, "
            f"random_seed={_literal(params.get('random_seed'))})"
        )
        lines.append(
            f"    _selected_clusters = np.asarray({_literal(params.get('selected_clusters', []))}, dtype=np.int32) - 1"
        )
        lines.append("    _selected_mask = np.isin(_kmeans_result.labels, _selected_clusters)")
        lines.append("    _selected_indices = np.flatnonzero(_selected_mask).astype(np.int32)")
        lines.append("    if _selected_indices.size == 0:")
        lines.append("        raise ValueError('No selected cluster points found.')")
        lines.append("    current = current.select_by_index(_selected_indices.tolist())")
    elif op == "run_euclidean_clustering_select_non_noise":
        lines.append(
            "    _euclid_result = run_euclidean_clustering("
            "current, "
            f"tolerance={_literal(params.get('tolerance'))}, "
            f"min_cluster_size={_literal(params.get('min_cluster_size'))}, "
            f"max_cluster_size={_literal(params.get('max_cluster_size'))})"
        )
        lines.append("    current = _select_non_noise(current, _euclid_result.labels)")
    elif op == "run_euclidean_clustering_select_clusters":
        lines.append(
            "    _euclid_result = run_euclidean_clustering("
            "current, "
            f"tolerance={_literal(params.get('tolerance'))}, "
            f"min_cluster_size={_literal(params.get('min_cluster_size'))}, "
            f"max_cluster_size={_literal(params.get('max_cluster_size'))})"
        )
        lines.append(
            f"    _selected_clusters = np.asarray({_literal(params.get('selected_clusters', []))}, dtype=np.int32) - 1"
        )
        lines.append("    _selected_mask = np.isin(_euclid_result.labels, _selected_clusters)")
        lines.append("    _selected_indices = np.flatnonzero(_selected_mask).astype(np.int32)")
        lines.append("    if _selected_indices.size == 0:")
        lines.append("        raise ValueError('No selected cluster points found.')")
        lines.append("    current = current.select_by_index(_selected_indices.tolist())")
    elif op == "run_fast_euclidean_clustering_select_non_noise":
        lines.append(
            "    _fast_euclid_result = run_fast_euclidean_clustering("
            "current, "
            f"tolerance={_literal(params.get('tolerance'))}, "
            f"max_n={_literal(params.get('max_n'))}, "
            f"min_cluster_size={_literal(params.get('min_cluster_size'))}, "
            f"max_cluster_size={_literal(params.get('max_cluster_size'))})"
        )
        lines.append("    current = _select_non_noise(current, _fast_euclid_result.labels)")
    elif op == "run_fast_euclidean_clustering_select_clusters":
        lines.append(
            "    _fast_euclid_result = run_fast_euclidean_clustering("
            "current, "
            f"tolerance={_literal(params.get('tolerance'))}, "
            f"max_n={_literal(params.get('max_n'))}, "
            f"min_cluster_size={_literal(params.get('min_cluster_size'))}, "
            f"max_cluster_size={_literal(params.get('max_cluster_size'))})"
        )
        lines.append(
            f"    _selected_clusters = np.asarray({_literal(params.get('selected_clusters', []))}, dtype=np.int32) - 1"
        )
        lines.append("    _selected_mask = np.isin(_fast_euclid_result.labels, _selected_clusters)")
        lines.append("    _selected_indices = np.flatnonzero(_selected_mask).astype(np.int32)")
        lines.append("    if _selected_indices.size == 0:")
        lines.append("        raise ValueError('No selected cluster points found.')")
        lines.append("    current = current.select_by_index(_selected_indices.tolist())")
    elif op == "run_multi_plane_segmentation_select_planes":
        lines.append(
            "    _multi_plane_result = run_multi_plane_segmentation("
            "current, "
            f"method={_literal(params.get('method', 'open3d'))}, "
            f"distance_threshold={_literal(params.get('distance_threshold'))}, "
            f"ransac_n={_literal(params.get('ransac_n'))}, "
            f"num_iterations={_literal(params.get('num_iterations'))}, "
            f"min_plane_points={_literal(params.get('min_plane_points'))}, "
            f"max_planes={_literal(params.get('max_planes'))}, "
            f"random_seed={_literal(params.get('random_seed', 42))}, "
            f"lsq_candidate_neighbors={_literal(params.get('lsq_candidate_neighbors', 30))})"
        )
        lines.append(
            f"    _selected_planes = np.asarray({_literal(params.get('selected_planes', []))}, dtype=np.int32) - 1"
        )
        lines.append(
            "    _valid_plane_indices = [int(pid) for pid in _selected_planes.tolist() if 0 <= int(pid) < len(_multi_plane_result.plane_clouds)]"
        )
        lines.append("    if not _valid_plane_indices:")
        lines.append("        raise ValueError('No selected planes found.')")
        lines.append("    _selected_idx_arrays = [np.asarray(_multi_plane_result.plane_indices[idx], dtype=np.int32) for idx in _valid_plane_indices]")
        lines.append("    _selected_indices = np.unique(np.concatenate(_selected_idx_arrays)).astype(np.int32) if _selected_idx_arrays else np.empty((0,), dtype=np.int32)")
        lines.append("    if _selected_indices.size == 0:")
        lines.append("        raise ValueError('No selected plane points found.')")
        lines.append("    current = current.select_by_index(_selected_indices.tolist())")
    elif op == "run_multi_line_segmentation_select_lines":
        lines.append(
            "    _multi_line_result = run_multi_line_segmentation("
            "current, "
            f"method={_literal(params.get('method', 'pyransac3d'))}, "
            f"distance_threshold={_literal(params.get('distance_threshold'))}, "
            f"num_iterations={_literal(params.get('num_iterations'))}, "
            f"min_line_points={_literal(params.get('min_line_points'))}, "
            f"max_lines={_literal(params.get('max_lines'))}, "
            f"random_seed={_literal(params.get('random_seed', 42))}, "
            f"svd_candidate_neighbors={_literal(params.get('svd_candidate_neighbors', 10))})"
        )
        lines.append(
            f"    _selected_lines = np.asarray({_literal(params.get('selected_lines', []))}, dtype=np.int32) - 1"
        )
        lines.append(
            "    _valid_line_indices = [int(lid) for lid in _selected_lines.tolist() if 0 <= int(lid) < len(_multi_line_result.line_clouds)]"
        )
        lines.append("    if not _valid_line_indices:")
        lines.append("        raise ValueError('No selected lines found.')")
        lines.append("    _selected_idx_arrays = [np.asarray(_multi_line_result.line_indices[idx], dtype=np.int32) for idx in _valid_line_indices]")
        lines.append("    _selected_indices = np.unique(np.concatenate(_selected_idx_arrays)).astype(np.int32) if _selected_idx_arrays else np.empty((0,), dtype=np.int32)")
        lines.append("    if _selected_indices.size == 0:")
        lines.append("        raise ValueError('No selected line points found.')")
        lines.append("    current = current.select_by_index(_selected_indices.tolist())")
    return lines


def _emit_registration_step(step: dict[str, Any]) -> list[str]:
    op = step.get("op")
    params = step.get("params", {})
    lines: list[str] = []

    if op == "run_global_registration":
        lines.extend(
            [
                "    if target_path is None:",
                "        raise ValueError('Registration requires --target path.')",
                "    _target = o3d.io.read_point_cloud(target_path)",
                "    if _target.is_empty():",
                "        raise ValueError(f'Target point cloud is empty: {target_path}')",
                "    _coarse_result = run_global_registration(",
                "        source=current,",
                "        target=_target,",
                f"        voxel_size={_literal(params.get('voxel_size'))},",
                f"        distance_factor={_literal(params.get('distance_factor'))},",
                f"        ransac_n={_literal(params.get('ransac_n'))},",
                f"        max_iteration={_literal(params.get('max_iteration'))},",
                f"        confidence={_literal(params.get('confidence'))},",
                "    )",
            ]
        )
        if params.get("apply_to_current"):
            lines.append("    current = _coarse_result.transformed_source")
    elif op == "run_fast_global_registration":
        lines.extend(
            [
                "    if target_path is None:",
                "        raise ValueError('Registration requires --target path.')",
                "    _target = o3d.io.read_point_cloud(target_path)",
                "    if _target.is_empty():",
                "        raise ValueError(f'Target point cloud is empty: {target_path}')",
                "    _coarse_result = run_fast_global_registration(",
                "        source=current,",
                "        target=_target,",
                f"        voxel_size={_literal(params.get('voxel_size'))},",
                f"        distance_factor={_literal(params.get('distance_factor'))},",
                "    )",
            ]
        )
        if params.get("apply_to_current"):
            lines.append("    current = _coarse_result.transformed_source")
    elif op == "run_pca_coarse_registration":
        lines.extend(
            [
                "    if target_path is None:",
                "        raise ValueError('Registration requires --target path.')",
                "    _target = o3d.io.read_point_cloud(target_path)",
                "    if _target.is_empty():",
                "        raise ValueError(f'Target point cloud is empty: {target_path}')",
                "    _coarse_result = run_pca_coarse_registration(",
                "        source=current,",
                "        target=_target,",
                f"        max_correspondence_distance={_literal(params.get('max_correspondence_distance'))},",
                "    )",
            ]
        )
        if params.get("apply_to_current"):
            lines.append("    current = _coarse_result.transformed_source")
    elif op in {
        "run_icp_registration",
        "run_robust_icp_registration",
        "run_l1_point_to_plane_icp_registration",
        "run_huber_point_to_plane_icp_registration",
        "run_gm_point_to_plane_icp_registration",
        "run_cauchy_point_to_plane_icp_registration",
        "run_gicp_registration",
        "run_corresponding_points_svd_registration",
    }:
        initial_mode = params.get("initial_transform")
        lines.extend(
            [
                "    if target_path is None:",
                "        raise ValueError('Registration requires --target path.')",
                "    _target = o3d.io.read_point_cloud(target_path)",
                "    if _target.is_empty():",
                "        raise ValueError(f'Target point cloud is empty: {target_path}')",
            ]
        )
        if initial_mode == "coarse":
            lines.append("    _initial_transform = _coarse_result.transformation")
        elif initial_mode == "centroid":
            lines.extend(
                [
                    "    _source_center = np.asarray(current.get_center(), dtype=float)",
                    "    _target_center = np.asarray(_target.get_center(), dtype=float)",
                    "    _initial_transform = np.eye(4)",
                    "    _initial_transform[:3, 3] = _target_center - _source_center",
                ]
            )
        else:
            lines.append("    _initial_transform = np.eye(4)")
        if op == "run_corresponding_points_svd_registration":
            lines.extend(
                [
                    "    registration_result = run_corresponding_points_svd_registration(",
                    "        source=current,",
                    "        target=_target,",
                    f"        max_correspondence_distance={_literal(params.get('max_correspondence_distance'))},",
                    "    )",
                ]
            )
        elif op == "run_l1_point_to_plane_icp_registration":
            lines.extend(
                [
                    "    registration_result = run_l1_point_to_plane_icp_registration(",
                    "        source=current,",
                    "        target=_target,",
                    f"        max_correspondence_distance={_literal(params.get('max_correspondence_distance'))},",
                    f"        max_iteration={_literal(params.get('max_iteration'))},",
                    "        initial_transform=_initial_transform,",
                    "    )",
                ]
            )
        elif op == "run_huber_point_to_plane_icp_registration":
            lines.extend(
                [
                    "    registration_result = run_huber_point_to_plane_icp_registration(",
                    "        source=current,",
                    "        target=_target,",
                    f"        max_correspondence_distance={_literal(params.get('max_correspondence_distance'))},",
                    f"        max_iteration={_literal(params.get('max_iteration'))},",
                    f"        sigma={_literal(params.get('sigma', 0.5))},",
                    "        initial_transform=_initial_transform,",
                    "    )",
                ]
            )
        elif op == "run_gm_point_to_plane_icp_registration":
            lines.extend(
                [
                    "    registration_result = run_gm_point_to_plane_icp_registration(",
                    "        source=current,",
                    "        target=_target,",
                    f"        max_correspondence_distance={_literal(params.get('max_correspondence_distance'))},",
                    f"        max_iteration={_literal(params.get('max_iteration'))},",
                    f"        sigma={_literal(params.get('sigma', 0.5))},",
                    "        initial_transform=_initial_transform,",
                    "    )",
                ]
            )
        elif op == "run_cauchy_point_to_plane_icp_registration":
            lines.extend(
                [
                    "    registration_result = run_cauchy_point_to_plane_icp_registration(",
                    "        source=current,",
                    "        target=_target,",
                    f"        max_correspondence_distance={_literal(params.get('max_correspondence_distance'))},",
                    f"        max_iteration={_literal(params.get('max_iteration'))},",
                    f"        sigma={_literal(params.get('sigma', 0.5))},",
                    "        initial_transform=_initial_transform,",
                    "    )",
                ]
            )
        elif op == "run_gicp_registration":
            lines.extend(
                [
                    "    registration_result = run_gicp_registration(",
                    "        source=current,",
                    "        target=_target,",
                    f"        max_correspondence_distance={_literal(params.get('max_correspondence_distance'))},",
                    f"        max_iteration={_literal(params.get('max_iteration'))},",
                    "        initial_transform=_initial_transform,",
                    "    )",
                ]
            )
        elif op == "run_robust_icp_registration":
            lines.extend(
                [
                    "    registration_result = run_robust_icp_registration(",
                    "        source=current,",
                    "        target=_target,",
                    f"        max_correspondence_distance={_literal(params.get('max_correspondence_distance'))},",
                    f"        max_iteration={_literal(params.get('max_iteration'))},",
                    "        initial_transform=_initial_transform,",
                    f"        loss={_literal(params.get('loss', 'l2'))},",
                    f"        loss_scale={_literal(params.get('loss_scale', 1.0))},",
                    "    )",
                ]
            )
        else:
            lines.extend(
                [
                    "    registration_result = run_icp_registration(",
                    "        source=current,",
                    "        target=_target,",
                    f"        max_correspondence_distance={_literal(params.get('max_correspondence_distance'))},",
                    f"        method={_literal(params.get('method'))},",
                    f"        max_iteration={_literal(params.get('max_iteration'))},",
                    "        initial_transform=_initial_transform,",
                    "    )",
                ]
            )
        if params.get("apply_to_current"):
            lines.append("    current = registration_result.transformed_source")
    return lines


def build_workflow_script(workflow_steps: list[dict[str, Any]]) -> str:
    lines: list[str] = [_script_prelude(_required_utils_imports(workflow_steps)).rstrip()]

    for idx, step in enumerate(workflow_steps, start=1):
        title = step.get("title") or step.get("op") or "step"
        lines.append(f"    # Step {idx}: {title}")
        category = step.get("category")
        if category == "registration":
            emitted = _emit_registration_step(step)
        else:
            emitted = _emit_source_step(step)
        if not emitted:
            lines.append("    # (Skipped: unsupported operation in this exporter)")
        else:
            lines.extend(emitted)
        lines.append("")

    lines.append(_script_main().rstrip())
    lines.append("")
    return "\n".join(lines)
