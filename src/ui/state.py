"""Session state and data loading helpers."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import open3d as o3d
import streamlit as st

from utils import (
    clone_point_cloud,
    clone_triangle_mesh,
    load_point_cloud_from_upload,
    load_triangle_mesh_from_upload,
)


def point_count(point_cloud: o3d.geometry.PointCloud | None) -> int:
    if point_cloud is None:
        return 0
    return int(np.asarray(point_cloud.points).shape[0])


def init_state() -> None:
    defaults = {
        "source_name": None,
        "target_name": None,
        "source_original": None,
        "source_current": None,
        "source_mesh_original": None,
        "point_cloud_centroid": None,
        "point_cloud_centroid_method": None,
        "point_cloud_centroid_point_count": None,
        "point_cloud_demean_preview": None,
        "point_cloud_demean_center": None,
        "point_cloud_demean_method": None,
        "point_cloud_demean_point_count": None,
        "point_cloud_bounds_min": None,
        "point_cloud_bounds_max": None,
        "point_cloud_bounds_extent": None,
        "point_cloud_bounds_point_count": None,
        "point_cloud_statistics_mean": None,
        "point_cloud_statistics_variance": None,
        "point_cloud_statistics_standard_deviation": None,
        "point_cloud_statistics_point_count": None,
        "point_cloud_statistics_ddof": None,
        "point_cloud_covariance_center": None,
        "point_cloud_covariance_matrix": None,
        "point_cloud_covariance_point_count": None,
        "point_cloud_heatmap_preview": None,
        "point_cloud_heatmap_axis": None,
        "point_cloud_heatmap_min": None,
        "point_cloud_heatmap_max": None,
        "point_cloud_heatmap_point_count": None,
        "source_clustered": None,
        "source_cluster_labels": None,
        "cluster_last_method": None,
        "cluster_last_params": None,
        "cluster_last_apply_op": None,
        "cluster_last_apply_title": None,
        "cluster_last_apply_selected_op": None,
        "cluster_last_apply_selected_title": None,
        "source_cropped": None,
        "process_preview_cloud": None,
        "process_preview_op": None,
        "process_preview_title": None,
        "process_preview_params": None,
        "downsample_preview_cloud": None,
        "downsample_preview_op": None,
        "downsample_preview_title": None,
        "downsample_preview_params": None,
        "current_export_bytes": None,
        "current_export_format": None,
        "current_export_cloud_id": None,
        "registered_export_bytes": None,
        "registered_export_format": None,
        "registered_export_cloud_id": None,
        "plane_inlier_cloud": None,
        "plane_outlier_cloud": None,
        "plane_model": None,
        "plane_show_bounding_boxes": False,
        "line_inlier_cloud": None,
        "line_outlier_cloud": None,
        "line_direction": None,
        "line_point": None,
        "multi_line_result_cloud": None,
        "multi_line_remaining_cloud": None,
        "multi_line_line_clouds": None,
        "multi_line_line_indices": None,
        "multi_line_directions": None,
        "multi_line_points": None,
        "multi_line_line_sizes": None,
        "circle3d_inlier_cloud": None,
        "circle3d_outlier_cloud": None,
        "circle3d_center": None,
        "circle3d_radius": None,
        "circle3d_normal": None,
        "circle3d_basis_u": None,
        "circle3d_basis_v": None,
        "circle3d_rmse": None,
        "multi_plane_result_cloud": None,
        "multi_plane_remaining_cloud": None,
        "multi_plane_plane_clouds": None,
        "multi_plane_plane_indices": None,
        "multi_plane_plane_models": None,
        "multi_plane_plane_sizes": None,
        "region_growing_result_cloud": None,
        "region_growing_labels": None,
        "region_growing_cluster_sizes": None,
        "sphere_inlier_cloud": None,
        "sphere_outlier_cloud": None,
        "sphere_center": None,
        "sphere_radius": None,
        "quadric_inlier_cloud": None,
        "quadric_outlier_cloud": None,
        "quadric_coefficients": None,
        "quadric_result_dependent_axis": None,
        "quadric_rmse": None,
        "normal_vectors": None,
        "normal_cloud": None,
        "normal_valid_ratio": None,
        "curvature_values": None,
        "curvature_colored_cloud": None,
        "curvature_valid_ratio": None,
        "curvature_segmented_cloud": None,
        "curvature_selected_cloud": None,
        "curvature_selected_ratio": None,
        "fpfh_feature_data": None,
        "fpfh_normal_cloud": None,
        "fpfh_dimension": None,
        "fpfh_num_points": None,
        "fpfh_last_normal_radius": None,
        "fpfh_last_normal_max_nn": None,
        "fpfh_last_feature_radius": None,
        "fpfh_last_feature_max_nn": None,
        "iss_keypoint_cloud": None,
        "iss_highlighted_cloud": None,
        "iss_keypoint_indices": None,
        "iss_keypoint_ratio": None,
        "iss_computation_ms": None,
        "iss_last_salient_radius": None,
        "iss_last_non_max_radius": None,
        "iss_last_gamma_21": None,
        "iss_last_gamma_32": None,
        "normal_angle_keypoint_cloud": None,
        "normal_angle_highlighted_cloud": None,
        "normal_angle_keypoint_indices": None,
        "normal_angle_mean_angles_deg": None,
        "normal_angle_keypoint_ratio": None,
        "normal_angle_last_knn_num": None,
        "normal_angle_last_threshold_deg": None,
        "bounding_box_result": None,
        "convex_hull_line_set": None,
        "convex_hull_vertex_cloud": None,
        "convex_hull_removed_cloud": None,
        "convex_hull_interior_cloud": None,
        "convex_hull_highlight_cloud": None,
        "convex_hull_vertex_indices": None,
        "convex_hull_interior_indices": None,
        "convex_hull_vertex_ratio": None,
        "convex_hull_interior_ratio": None,
        "convex_hull_surface_area": None,
        "convex_hull_volume": None,
        "target_cloud": None,
        "target_mesh": None,
        "coarse_registration_result": None,
        "coarse_registration_op": None,
        "coarse_registration_title": None,
        "coarse_registration_params": None,
        "registration_result": None,
        "registration_op": None,
        "registration_title": None,
        "icp_registration_params": None,
        "registered_source": None,
        "cluster_count": 0,
        "workflow_steps": [],
        "normal_last_radius": None,
        "normal_last_min_neighbors": None,
        "normal_last_max_neighbors": None,
        "normal_last_orientation_method": None,
        "normal_last_orientation_reference": None,
        "normal_last_camera_location": None,
        "normal_last_consistent_k": None,
        "curvature_last_radius": None,
        "curvature_last_min_neighbors": None,
        "curvature_last_max_neighbors": None,
        "render_use_sampling": False,
        "render_max_points": 20000,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _normalize_workflow_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _normalize_workflow_value(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_workflow_value(val) for val in value]
    return value


def record_workflow_step(
    *,
    category: str,
    op: str,
    params: dict[str, Any],
    title: str | None = None,
) -> None:
    steps = st.session_state.get("workflow_steps")
    if not isinstance(steps, list):
        steps = []
        st.session_state.workflow_steps = steps

    step: dict[str, Any] = {
        "category": category,
        "op": op,
        "params": _normalize_workflow_value(params),
    }
    if title:
        step["title"] = title
    steps.append(step)


def clear_workflow_steps() -> None:
    st.session_state.workflow_steps = []


def clear_registration_workflow_steps() -> None:
    steps = st.session_state.get("workflow_steps")
    if not isinstance(steps, list):
        st.session_state.workflow_steps = []
        return
    st.session_state.workflow_steps = [
        step for step in steps if step.get("category") != "registration"
    ]


def clear_analysis_state() -> None:
    st.session_state.source_clustered = None
    st.session_state.point_cloud_centroid = None
    st.session_state.point_cloud_centroid_method = None
    st.session_state.point_cloud_centroid_point_count = None
    st.session_state.point_cloud_demean_preview = None
    st.session_state.point_cloud_demean_center = None
    st.session_state.point_cloud_demean_method = None
    st.session_state.point_cloud_demean_point_count = None
    st.session_state.point_cloud_bounds_min = None
    st.session_state.point_cloud_bounds_max = None
    st.session_state.point_cloud_bounds_extent = None
    st.session_state.point_cloud_bounds_point_count = None
    st.session_state.point_cloud_statistics_mean = None
    st.session_state.point_cloud_statistics_variance = None
    st.session_state.point_cloud_statistics_standard_deviation = None
    st.session_state.point_cloud_statistics_point_count = None
    st.session_state.point_cloud_statistics_ddof = None
    st.session_state.point_cloud_covariance_center = None
    st.session_state.point_cloud_covariance_matrix = None
    st.session_state.point_cloud_covariance_point_count = None
    st.session_state.point_cloud_heatmap_preview = None
    st.session_state.point_cloud_heatmap_axis = None
    st.session_state.point_cloud_heatmap_min = None
    st.session_state.point_cloud_heatmap_max = None
    st.session_state.point_cloud_heatmap_point_count = None
    st.session_state.source_cluster_labels = None
    st.session_state.cluster_last_method = None
    st.session_state.cluster_last_params = None
    st.session_state.cluster_last_apply_op = None
    st.session_state.cluster_last_apply_title = None
    st.session_state.cluster_last_apply_selected_op = None
    st.session_state.cluster_last_apply_selected_title = None
    st.session_state.source_cropped = None
    st.session_state.process_preview_cloud = None
    st.session_state.process_preview_op = None
    st.session_state.process_preview_title = None
    st.session_state.process_preview_params = None
    st.session_state.downsample_preview_cloud = None
    st.session_state.downsample_preview_op = None
    st.session_state.downsample_preview_title = None
    st.session_state.downsample_preview_params = None
    st.session_state.current_export_bytes = None
    st.session_state.current_export_format = None
    st.session_state.current_export_cloud_id = None
    st.session_state.registered_export_bytes = None
    st.session_state.registered_export_format = None
    st.session_state.registered_export_cloud_id = None
    st.session_state.plane_inlier_cloud = None
    st.session_state.plane_outlier_cloud = None
    st.session_state.plane_model = None
    st.session_state.plane_show_bounding_boxes = False
    st.session_state.line_inlier_cloud = None
    st.session_state.line_outlier_cloud = None
    st.session_state.line_direction = None
    st.session_state.line_point = None
    st.session_state.multi_line_result_cloud = None
    st.session_state.multi_line_remaining_cloud = None
    st.session_state.multi_line_line_clouds = None
    st.session_state.multi_line_line_indices = None
    st.session_state.multi_line_directions = None
    st.session_state.multi_line_points = None
    st.session_state.multi_line_line_sizes = None
    st.session_state.circle3d_inlier_cloud = None
    st.session_state.circle3d_outlier_cloud = None
    st.session_state.circle3d_center = None
    st.session_state.circle3d_radius = None
    st.session_state.circle3d_normal = None
    st.session_state.circle3d_basis_u = None
    st.session_state.circle3d_basis_v = None
    st.session_state.circle3d_rmse = None
    st.session_state.multi_plane_result_cloud = None
    st.session_state.multi_plane_remaining_cloud = None
    st.session_state.multi_plane_plane_clouds = None
    st.session_state.multi_plane_plane_indices = None
    st.session_state.multi_plane_plane_models = None
    st.session_state.multi_plane_plane_sizes = None
    st.session_state.region_growing_result_cloud = None
    st.session_state.region_growing_labels = None
    st.session_state.region_growing_cluster_sizes = None
    st.session_state.sphere_inlier_cloud = None
    st.session_state.sphere_outlier_cloud = None
    st.session_state.sphere_center = None
    st.session_state.sphere_radius = None
    st.session_state.quadric_inlier_cloud = None
    st.session_state.quadric_outlier_cloud = None
    st.session_state.quadric_coefficients = None
    st.session_state.quadric_result_dependent_axis = None
    st.session_state.quadric_rmse = None
    st.session_state.normal_vectors = None
    st.session_state.normal_cloud = None
    st.session_state.normal_valid_ratio = None
    st.session_state.curvature_values = None
    st.session_state.curvature_colored_cloud = None
    st.session_state.curvature_valid_ratio = None
    st.session_state.curvature_segmented_cloud = None
    st.session_state.curvature_selected_cloud = None
    st.session_state.curvature_selected_ratio = None
    st.session_state.fpfh_feature_data = None
    st.session_state.fpfh_normal_cloud = None
    st.session_state.fpfh_dimension = None
    st.session_state.fpfh_num_points = None
    st.session_state.fpfh_last_normal_radius = None
    st.session_state.fpfh_last_normal_max_nn = None
    st.session_state.fpfh_last_feature_radius = None
    st.session_state.fpfh_last_feature_max_nn = None
    st.session_state.iss_keypoint_cloud = None
    st.session_state.iss_highlighted_cloud = None
    st.session_state.iss_keypoint_indices = None
    st.session_state.iss_keypoint_ratio = None
    st.session_state.iss_computation_ms = None
    st.session_state.iss_last_salient_radius = None
    st.session_state.iss_last_non_max_radius = None
    st.session_state.iss_last_gamma_21 = None
    st.session_state.iss_last_gamma_32 = None
    st.session_state.normal_angle_keypoint_cloud = None
    st.session_state.normal_angle_highlighted_cloud = None
    st.session_state.normal_angle_keypoint_indices = None
    st.session_state.normal_angle_mean_angles_deg = None
    st.session_state.normal_angle_keypoint_ratio = None
    st.session_state.normal_angle_last_knn_num = None
    st.session_state.normal_angle_last_threshold_deg = None
    st.session_state.bounding_box_result = None
    st.session_state.convex_hull_line_set = None
    st.session_state.convex_hull_vertex_cloud = None
    st.session_state.convex_hull_removed_cloud = None
    st.session_state.convex_hull_interior_cloud = None
    st.session_state.convex_hull_highlight_cloud = None
    st.session_state.convex_hull_vertex_indices = None
    st.session_state.convex_hull_interior_indices = None
    st.session_state.convex_hull_vertex_ratio = None
    st.session_state.convex_hull_interior_ratio = None
    st.session_state.convex_hull_surface_area = None
    st.session_state.convex_hull_volume = None
    st.session_state.normal_last_radius = None
    st.session_state.normal_last_min_neighbors = None
    st.session_state.normal_last_max_neighbors = None
    st.session_state.normal_last_orientation_method = None
    st.session_state.normal_last_orientation_reference = None
    st.session_state.normal_last_camera_location = None
    st.session_state.normal_last_consistent_k = None
    st.session_state.curvature_last_radius = None
    st.session_state.curvature_last_min_neighbors = None
    st.session_state.curvature_last_max_neighbors = None
    st.session_state.cluster_count = 0


def clear_registration_state() -> None:
    st.session_state.coarse_registration_result = None
    st.session_state.coarse_registration_op = None
    st.session_state.coarse_registration_title = None
    st.session_state.coarse_registration_params = None
    st.session_state.registration_result = None
    st.session_state.registration_op = None
    st.session_state.registration_title = None
    st.session_state.icp_registration_params = None
    st.session_state.registered_source = None
    clear_registration_workflow_steps()


def reset_processing_state() -> None:
    if st.session_state.source_original is not None:
        st.session_state.source_current = clone_point_cloud(st.session_state.source_original)
    clear_analysis_state()
    clear_registration_state()
    clear_workflow_steps()


def load_source(uploaded_file: Any | None) -> None:
    if uploaded_file is None:
        st.sidebar.warning("请先选择源点云文件。")
        return

    try:
        point_cloud = load_point_cloud_from_upload(uploaded_file.getvalue(), uploaded_file.name)
    except ValueError as exc:
        st.sidebar.error(str(exc))
        return

    st.session_state.source_name = uploaded_file.name
    # Keep one original instance and one working copy to reduce load-time copying.
    st.session_state.source_original = point_cloud
    st.session_state.source_current = clone_point_cloud(point_cloud)
    source_mesh = load_triangle_mesh_from_upload(uploaded_file.getvalue(), uploaded_file.name)
    st.session_state.source_mesh_original = (
        clone_triangle_mesh(source_mesh) if source_mesh is not None else None
    )
    clear_analysis_state()
    clear_registration_state()
    clear_workflow_steps()
    st.sidebar.success(f"已加载源点云: {uploaded_file.name}")


def load_target(uploaded_file: Any | None) -> None:
    if uploaded_file is None:
        st.sidebar.warning("请先选择目标点云文件。")
        return

    try:
        point_cloud = load_point_cloud_from_upload(uploaded_file.getvalue(), uploaded_file.name)
    except ValueError as exc:
        st.sidebar.error(str(exc))
        return

    st.session_state.target_name = uploaded_file.name
    st.session_state.target_cloud = point_cloud
    target_mesh = load_triangle_mesh_from_upload(uploaded_file.getvalue(), uploaded_file.name)
    st.session_state.target_mesh = clone_triangle_mesh(target_mesh) if target_mesh is not None else None
    clear_registration_state()
    st.sidebar.success(f"已加载目标点云: {uploaded_file.name}")


def apply_operation(
    operation_name: str,
    operation: Callable[[o3d.geometry.PointCloud], o3d.geometry.PointCloud],
    workflow_step: dict[str, Any] | None = None,
) -> tuple[o3d.geometry.PointCloud, o3d.geometry.PointCloud] | None:
    source_current = st.session_state.source_current
    if source_current is None:
        st.warning("请先加载源点云。")
        return None

    before_cloud = clone_point_cloud(source_current)
    before_count = point_count(before_cloud)

    try:
        processed_cloud = operation(clone_point_cloud(source_current))
    except ValueError as exc:
        st.error(f"{operation_name}失败: {exc}")
        return None

    st.session_state.source_current = processed_cloud
    clear_analysis_state()
    clear_registration_state()
    if workflow_step is not None:
        op = workflow_step.get("op")
        params = workflow_step.get("params", {})
        if isinstance(op, str) and isinstance(params, dict):
            record_workflow_step(
                category=str(workflow_step.get("category", "source")),
                op=op,
                params=params,
                title=workflow_step.get("title"),
            )

    after_count = point_count(processed_cloud)
    st.success(f"{operation_name}完成: {before_count:,} -> {after_count:,} 点")
    return before_cloud, processed_cloud
