"""Point-cloud feature tab (normals, curvature, segmentation)."""
from __future__ import annotations

import numpy as np
import open3d as o3d
import plotly.graph_objects as go
import streamlit as st

from utils import (
    build_bounding_box_figure,
    build_convex_hull_figure,
    build_mesh_keypoints_figure,
    build_normal_figure,
    build_point_cloud_figure,
    clone_point_cloud,
    run_bounding_boxes,
    run_convex_hull,
    run_fpfh_feature,
    run_iss_keypoints,
    run_normal_angle_keypoints,
    run_normal_estimation,
    run_surface_curvature,
    segment_by_curvature_range,
)

from .config import UI_FLOAT_FORMAT
from .state import (
    clear_analysis_state,
    clear_registration_state,
    record_workflow_step,
)

_NORMAL_ORIENTATION_LABELS = {
    "point_cloud_center": "点云中心外向",
    "align_direction": "自定义方向",
    "camera_location": "相机位置",
    "consistent_tangent_plane": "一致切平面 / 最小生成树",
}


def _apply_normals_to_current(
    source_current: o3d.geometry.PointCloud,
    normals: np.ndarray,
    *,
    valid_ratio: float,
    radius: float,
    min_neighbors: int,
    max_neighbors: int,
    orientation_method: str,
    orientation_reference: list[float] | None,
    camera_location: list[float] | None,
    consistent_k: int,
) -> None:
    updated_cloud = clone_point_cloud(source_current)
    updated_cloud.normals = o3d.utility.Vector3dVector(normals.astype(np.float64))

    st.session_state.source_current = updated_cloud
    clear_analysis_state()
    clear_registration_state()

    st.session_state.normal_vectors = normals.copy()
    st.session_state.normal_cloud = clone_point_cloud(updated_cloud)
    st.session_state.normal_valid_ratio = float(valid_ratio)
    st.session_state.normal_last_radius = float(radius)
    st.session_state.normal_last_min_neighbors = int(min_neighbors)
    st.session_state.normal_last_max_neighbors = int(max_neighbors)
    st.session_state.normal_last_orientation_method = str(orientation_method)
    st.session_state.normal_last_orientation_reference = orientation_reference
    st.session_state.normal_last_camera_location = camera_location
    st.session_state.normal_last_consistent_k = int(consistent_k)

    record_workflow_step(
        category="source",
        op="run_normal_estimation",
        title="法线估计",
        params={
            "radius": float(radius),
            "min_neighbors": int(min_neighbors),
            "max_neighbors": int(max_neighbors),
            "orientation_method": str(orientation_method),
            "orientation_reference": orientation_reference,
            "camera_location": camera_location,
            "consistent_k": int(consistent_k),
        },
    )
    st.success("已将法线写入当前点云。")
    st.rerun()


def _sync_max_neighbors_state(state_key: str, min_neighbors: int, default_value: int = 30) -> int:
    current_value = int(st.session_state.get(state_key, default_value))
    if current_value < min_neighbors:
        current_value = min_neighbors
        st.session_state[state_key] = current_value
    return current_value


def _vector3_inputs(prefix: str, defaults: tuple[float, float, float]) -> list[float]:
    col1, col2, col3 = st.columns(3)
    x = col1.number_input(
        "X",
        value=float(defaults[0]),
        step=0.1,
        format=UI_FLOAT_FORMAT,
        key=f"{prefix}_x",
    )
    y = col2.number_input(
        "Y",
        value=float(defaults[1]),
        step=0.1,
        format=UI_FLOAT_FORMAT,
        key=f"{prefix}_y",
    )
    z = col3.number_input(
        "Z",
        value=float(defaults[2]),
        step=0.1,
        format=UI_FLOAT_FORMAT,
        key=f"{prefix}_z",
    )
    return [float(x), float(y), float(z)]


def _render_normal_module(source_current: o3d.geometry.PointCloud) -> None:
    st.markdown("### 法线")
    st.caption("基于局部邻域 PCA 估计点云法线，并支持多种法线定向方式。")

    radius = st.number_input(
        "法线搜索半径",
        min_value=0.00000001,
        max_value=1000.0,
        value=0.003,
        step=0.0001,
        format=UI_FLOAT_FORMAT,
        key="normal_radius",
    )
    min_neighbors = st.number_input(
        "法线最小邻域点数",
        min_value=3,
        max_value=2000000,
        value=6,
        step=1,
        key="normal_min_neighbors",
    )
    current_max_neighbors = _sync_max_neighbors_state(
        state_key="normal_max_neighbors",
        min_neighbors=int(min_neighbors),
    )
    max_neighbors = st.number_input(
        "法线最大邻域点数",
        min_value=int(min_neighbors),
        max_value=2000000,
        value=current_max_neighbors,
        step=1,
        key="normal_max_neighbors",
    )
    orientation_method = st.selectbox(
        "法线定向方式",
        options=list(_NORMAL_ORIENTATION_LABELS),
        format_func=lambda method: _NORMAL_ORIENTATION_LABELS[method],
        key="normal_orientation_method",
    )

    orientation_reference: list[float] | None = None
    camera_location: list[float] | None = None
    consistent_k = 10

    if orientation_method == "align_direction":
        st.markdown("#### 自定义方向")
        orientation_reference = _vector3_inputs("normal_direction", (0.0, 0.0, 1.0))
    elif orientation_method == "camera_location":
        st.markdown("#### 相机位置")
        camera_location = _vector3_inputs("normal_camera", (0.0, 0.0, 0.0))
    elif orientation_method == "consistent_tangent_plane":
        consistent_k = int(
            st.number_input(
                "MST / 一致切平面邻域数 k",
                min_value=1,
                max_value=2000000,
                value=10,
                step=1,
                key="normal_consistent_k",
            )
        )

    if st.button("计算法线", use_container_width=True):
        try:
            result = run_normal_estimation(
                source_current,
                radius=float(radius),
                min_neighbors=int(min_neighbors),
                max_neighbors=int(max_neighbors),
                orientation_method=str(orientation_method),
                orientation_reference=orientation_reference,
                camera_location=camera_location,
                consistent_k=int(consistent_k),
            )
        except ValueError as exc:
            st.error(f"法线计算失败: {exc}")
        else:
            st.session_state.normal_vectors = result.normals
            st.session_state.normal_cloud = result.normal_cloud
            st.session_state.normal_valid_ratio = result.valid_ratio
            st.session_state.normal_last_radius = float(radius)
            st.session_state.normal_last_min_neighbors = int(min_neighbors)
            st.session_state.normal_last_max_neighbors = int(max_neighbors)
            st.session_state.normal_last_orientation_method = str(orientation_method)
            st.session_state.normal_last_orientation_reference = orientation_reference
            st.session_state.normal_last_camera_location = camera_location
            st.session_state.normal_last_consistent_k = int(consistent_k)
            st.success(f"法线计算完成: valid_ratio={result.valid_ratio * 100:.2f}%")

    normal_cloud = st.session_state.normal_cloud
    normal_vectors = st.session_state.normal_vectors
    normal_valid_ratio = st.session_state.normal_valid_ratio

    if normal_cloud is None or normal_vectors is None:
        return

    st.plotly_chart(
        build_normal_figure(normal_cloud, "法线估计结果"),
        use_container_width=True,
    )

    valid_normal_mask = np.linalg.norm(normal_vectors, axis=1) > 0
    valid_normals = normal_vectors[valid_normal_mask]

    c1, c2, c3 = st.columns(3)
    c1.metric("有效法线比例", f"{(normal_valid_ratio or 0.0) * 100:.2f}%")
    c2.metric("有效法线点数", f"{valid_normals.shape[0]:,}")
    c3.metric("总点数", f"{normal_vectors.shape[0]:,}")
    effective_orientation_method = st.session_state.get("normal_last_orientation_method")
    if effective_orientation_method:
        st.caption(f"当前定向方式: {_NORMAL_ORIENTATION_LABELS.get(effective_orientation_method, effective_orientation_method)}")

    st.dataframe(
        valid_normals[:10, :],
        use_container_width=True,
        hide_index=True,
    )

    if st.button("应用法线到当前点云", use_container_width=True):
        effective_radius = st.session_state.get("normal_last_radius")
        effective_min_neighbors = st.session_state.get("normal_last_min_neighbors")
        effective_max_neighbors = st.session_state.get("normal_last_max_neighbors")
        effective_orientation_method = st.session_state.get("normal_last_orientation_method")
        effective_orientation_reference = st.session_state.get("normal_last_orientation_reference")
        effective_camera_location = st.session_state.get("normal_last_camera_location")
        effective_consistent_k = st.session_state.get("normal_last_consistent_k")
        if effective_radius is None:
            effective_radius = float(radius)
        if effective_min_neighbors is None:
            effective_min_neighbors = int(min_neighbors)
        if effective_max_neighbors is None:
            effective_max_neighbors = int(max_neighbors)
        if effective_orientation_method is None:
            effective_orientation_method = str(orientation_method)
        if effective_consistent_k is None:
            effective_consistent_k = int(consistent_k)
        _apply_normals_to_current(
            source_current=source_current,
            normals=normal_vectors,
            valid_ratio=float(normal_valid_ratio or 0.0),
            radius=float(effective_radius),
            min_neighbors=int(effective_min_neighbors),
            max_neighbors=int(effective_max_neighbors),
            orientation_method=str(effective_orientation_method),
            orientation_reference=effective_orientation_reference,
            camera_location=effective_camera_location,
            consistent_k=int(effective_consistent_k),
        )


def _render_curvature_module(source_current: o3d.geometry.PointCloud) -> None:
    st.markdown("### 曲率")
    st.caption("基于局部邻域 PCA 特征值计算表面曲率。")

    radius = st.number_input(
        "曲率搜索半径",
        min_value=0.00000001,
        max_value=1000.0,
        value=0.003,
        step=0.0001,
        format=UI_FLOAT_FORMAT,
        key="curvature_radius",
    )
    min_neighbors = st.number_input(
        "曲率最小邻域点数",
        min_value=3,
        max_value=2000000,
        value=6,
        step=1,
        key="curvature_min_neighbors",
    )
    current_max_neighbors = _sync_max_neighbors_state(
        state_key="curvature_max_neighbors",
        min_neighbors=int(min_neighbors),
    )
    max_neighbors = st.number_input(
        "曲率最大邻域点数",
        min_value=int(min_neighbors),
        max_value=2000000,
        value=current_max_neighbors,
        step=1,
        key="curvature_max_neighbors",
    )

    if st.button("计算曲率", use_container_width=True):
        try:
            result = run_surface_curvature(
                source_current,
                radius=float(radius),
                min_neighbors=int(min_neighbors),
                max_neighbors=int(max_neighbors),
            )
        except ValueError as exc:
            st.error(f"曲率计算失败: {exc}")
        else:
            st.session_state.curvature_values = result.curvature
            st.session_state.curvature_colored_cloud = result.colored_cloud
            st.session_state.curvature_valid_ratio = result.valid_ratio
            st.session_state.curvature_last_radius = float(radius)
            st.session_state.curvature_last_min_neighbors = int(min_neighbors)
            st.session_state.curvature_last_max_neighbors = int(max_neighbors)

            valid_curvature = result.curvature[result.curvature > 0]
            if valid_curvature.size == 0:
                st.warning("曲率计算完成，但有效曲率点为 0。建议增大搜索半径。")
            else:
                st.success(
                    f"曲率计算完成: valid_ratio={result.valid_ratio * 100:.2f}%, "
                    f"min={valid_curvature.min():.6e}, "
                    f"max={valid_curvature.max():.6e}, "
                    f"mean={valid_curvature.mean():.6e}"
                )

    curvature_cloud = st.session_state.curvature_colored_cloud
    curvature_values = st.session_state.curvature_values
    valid_ratio = st.session_state.curvature_valid_ratio

    if curvature_cloud is None or curvature_values is None:
        return

    st.plotly_chart(
        build_point_cloud_figure(curvature_cloud, "曲率热力图（Jet）"),
        use_container_width=True,
    )

    valid_curvature = curvature_values[curvature_values > 0]
    if valid_curvature.size == 0:
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("有效点比例", f"{(valid_ratio or 0.0) * 100:.2f}%")
    c2.metric("最小曲率", f"{valid_curvature.min():.3e}")
    c3.metric("最大曲率", f"{valid_curvature.max():.3e}")
    c4.metric("平均曲率", f"{valid_curvature.mean():.3e}")

    hist, bin_edges = np.histogram(valid_curvature, bins=60)
    st.bar_chart(
        data={
            "curvature_center": 0.5 * (bin_edges[:-1] + bin_edges[1:]),
            "count": hist,
        },
        x="curvature_center",
        y="count",
    )

    st.markdown("#### 根据曲率分割")
    curv_min = float(valid_curvature.min())
    curv_max = float(valid_curvature.max())
    range_step = max((curv_max - curv_min) / 500.0, 1e-10)

    range_min, range_max = st.slider(
        "曲率分割范围",
        min_value=curv_min,
        max_value=curv_max,
        value=(curv_min, curv_max),
        step=float(range_step),
        format=UI_FLOAT_FORMAT,
        key="curvature_range_slider",
    )

    apply_to_current = st.checkbox(
        "分割后将选中结果更新为当前点云",
        value=False,
        key="curvature_apply_to_current",
    )

    if st.button("执行曲率分割", use_container_width=True):
        try:
            seg_result = segment_by_curvature_range(
                point_cloud=source_current,
                curvature=curvature_values,
                lower_threshold=float(range_min),
                upper_threshold=float(range_max),
            )
        except ValueError as exc:
            st.error(f"曲率分割失败: {exc}")
        else:
            st.session_state.curvature_segmented_cloud = seg_result.colored_cloud
            st.session_state.curvature_selected_cloud = seg_result.selected_cloud
            st.session_state.curvature_selected_ratio = seg_result.selected_ratio_valid

            st.success(
                f"曲率分割完成: 曲率百分比(在有效曲率点中)="
                f"{seg_result.selected_ratio_valid * 100:.2f}% "
                f"| 总点占比={seg_result.selected_ratio_total * 100:.2f}% "
                f"| 范围=[{seg_result.lower_threshold:.8e}, {seg_result.upper_threshold:.8e}]"
            )

            if apply_to_current:
                effective_radius = st.session_state.get("curvature_last_radius")
                effective_min_neighbors = st.session_state.get("curvature_last_min_neighbors")
                effective_max_neighbors = st.session_state.get("curvature_last_max_neighbors")
                if effective_radius is None:
                    effective_radius = float(radius)
                if effective_min_neighbors is None:
                    effective_min_neighbors = int(min_neighbors)
                if effective_max_neighbors is None:
                    effective_max_neighbors = int(max_neighbors)
                st.session_state.source_current = clone_point_cloud(seg_result.selected_cloud)
                clear_analysis_state()
                clear_registration_state()
                record_workflow_step(
                    category="source",
                    op="segment_by_curvature_range",
                    title="曲率范围分割",
                    params={
                        "curvature_radius": float(effective_radius),
                        "curvature_min_neighbors": int(effective_min_neighbors),
                        "curvature_max_neighbors": int(effective_max_neighbors),
                        "lower_threshold": float(range_min),
                        "upper_threshold": float(range_max),
                    },
                )
                st.success("已将曲率分割选中结果应用到当前点云。")
                st.rerun()

    segmented_cloud = st.session_state.curvature_segmented_cloud
    if segmented_cloud is not None:
        st.plotly_chart(
            build_point_cloud_figure(
                segmented_cloud,
                "曲率分割结果（红色=选中，灰色=未选中）",
            ),
            use_container_width=True,
        )
        selected_ratio = st.session_state.curvature_selected_ratio or 0.0
        st.caption(f"当前分割选中比例: {selected_ratio * 100:.2f}%")


def _render_convex_hull_module(source_current: o3d.geometry.PointCloud) -> None:
    st.markdown("### 凸包")
    st.caption("先计算并查看凸包结果，再选择如何更新当前点云。")

    if st.button("计算凸包", use_container_width=True):
        try:
            result = run_convex_hull(source_current)
        except ValueError as exc:
            st.error(f"凸包计算失败: {exc}")
        else:
            st.session_state.convex_hull_line_set = result.hull_line_set
            st.session_state.convex_hull_vertex_cloud = result.hull_vertex_cloud
            st.session_state.convex_hull_removed_cloud = result.hull_removed_cloud
            st.session_state.convex_hull_interior_cloud = result.hull_interior_cloud
            st.session_state.convex_hull_highlight_cloud = result.hull_highlight_cloud
            st.session_state.convex_hull_vertex_indices = result.hull_vertex_indices
            st.session_state.convex_hull_interior_indices = result.hull_interior_indices
            st.session_state.convex_hull_vertex_ratio = result.hull_vertex_ratio
            st.session_state.convex_hull_interior_ratio = result.hull_interior_ratio
            st.session_state.convex_hull_surface_area = result.surface_area
            st.session_state.convex_hull_volume = result.volume
            st.success(
                f"凸包计算完成: 顶点数={len(result.hull_vertex_indices):,} "
                f"| 顶点占比={result.hull_vertex_ratio * 100:.2f}% "
                f"| 内部点数={len(result.hull_interior_indices):,} "
                f"| 表面积={result.surface_area:.9f} "
                f"| 体积={result.volume:.9f}"
            )

    hull_line_set = st.session_state.convex_hull_line_set
    hull_vertex_cloud = st.session_state.convex_hull_vertex_cloud
    hull_removed_cloud = st.session_state.convex_hull_removed_cloud
    hull_interior_cloud = st.session_state.convex_hull_interior_cloud
    hull_highlight_cloud = st.session_state.convex_hull_highlight_cloud
    hull_vertex_indices = st.session_state.convex_hull_vertex_indices
    hull_interior_indices = st.session_state.convex_hull_interior_indices
    hull_vertex_ratio = st.session_state.convex_hull_vertex_ratio
    hull_interior_ratio = st.session_state.convex_hull_interior_ratio
    hull_surface_area = st.session_state.convex_hull_surface_area
    hull_volume = st.session_state.convex_hull_volume

    if (
        hull_line_set is None
        or hull_vertex_cloud is None
        or hull_removed_cloud is None
        or hull_interior_cloud is None
        or hull_highlight_cloud is None
        or hull_vertex_indices is None
        or hull_interior_indices is None
    ):
        return

    st.plotly_chart(
        build_convex_hull_figure(source_current, hull_line_set, "凸包线框"),
        use_container_width=True,
    )
    st.plotly_chart(
        build_point_cloud_figure(hull_highlight_cloud, "原始点云 + 红色凸包顶点"),
        use_container_width=True,
    )

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("凸包顶点数", f"{len(hull_vertex_indices):,}")
    c2.metric("凸包顶点占比", f"{(hull_vertex_ratio or 0.0) * 100:.2f}%")
    c3.metric("去除凸包顶点后点数", f"{len(hull_removed_cloud.points):,}")
    c4.metric("内部点数", f"{len(hull_interior_indices):,}")
    c5.metric("表面积", f"{(hull_surface_area or 0.0):.9f}")
    c6.metric("体积", f"{(hull_volume or 0.0):.9f}")
    st.caption(f"内部点占比: {(hull_interior_ratio or 0.0) * 100:.2f}%")

    st.dataframe(
        np.asarray(hull_vertex_cloud.points)[:20, :],
        use_container_width=True,
        hide_index=True,
    )

    if len(hull_interior_cloud.points) > 0:
        st.plotly_chart(
            build_point_cloud_figure(hull_interior_cloud, "仅保留凸包内部点"),
            use_container_width=True,
        )

    st.markdown("#### 更新当前点云")
    apply_mode = st.radio(
        "选择应用结果",
        options=[
            "凸包顶点",
            "去除凸包顶点后的点云",
            "仅保留内部点",
        ],
        key="convex_hull_apply_mode",
        horizontal=True,
    )

    if st.button("应用所选结果到当前点云", use_container_width=True):
        if apply_mode == "凸包顶点":
            st.session_state.source_current = clone_point_cloud(hull_vertex_cloud)
            clear_analysis_state()
            clear_registration_state()
            record_workflow_step(
                category="source",
                op="run_convex_hull_vertices",
                title="凸包顶点提取",
                params={},
            )
            st.success("已将凸包顶点应用到当前点云。")
            st.rerun()
        elif apply_mode == "去除凸包顶点后的点云":
            st.session_state.source_current = clone_point_cloud(hull_removed_cloud)
            clear_analysis_state()
            clear_registration_state()
            record_workflow_step(
                category="source",
                op="remove_convex_hull_vertices",
                title="去除凸包顶点",
                params={},
            )
            st.success("已将去除凸包顶点后的点云应用到当前点云。")
            st.rerun()
        else:
            if len(hull_interior_cloud.points) == 0:
                st.warning("当前点云没有可保留的内部点。")
            else:
                st.session_state.source_current = clone_point_cloud(hull_interior_cloud)
                clear_analysis_state()
                clear_registration_state()
                record_workflow_step(
                    category="source",
                    op="keep_convex_hull_interior_points",
                    title="仅保留凸包内部点",
                    params={},
                )
                st.success("已将凸包内部点应用到当前点云。")
                st.rerun()


def _render_bounding_box_module(source_current: o3d.geometry.PointCloud) -> None:
    st.markdown("### 包围盒")
    st.caption("计算并查看点云的 AABB 包围盒和 OBB 包围盒参数。")

    if st.button("计算包围盒", use_container_width=True):
        try:
            result = run_bounding_boxes(source_current)
        except ValueError as exc:
            st.error(f"包围盒计算失败: {exc}")
        else:
            st.session_state.bounding_box_result = result
            record_workflow_step(
                category="source",
                op="run_bounding_boxes",
                title="计算包围盒",
                params={},
            )
            st.success(
                "包围盒计算完成: "
                f"AABB 最大边长={result.aabb_max_extent:.9f} "
                f"| OBB 边长=({result.obb_extent[0]:.9f}, {result.obb_extent[1]:.9f}, {result.obb_extent[2]:.9f})"
            )

    result = st.session_state.bounding_box_result
    if result is None:
        return

    st.plotly_chart(
        build_bounding_box_figure(source_current, result.aabb_line_set, "AABB 包围盒"),
        use_container_width=True,
    )
    st.plotly_chart(
        build_bounding_box_figure(source_current, result.obb_line_set, "OBB 包围盒"),
        use_container_width=True,
    )

    st.markdown("#### AABB 包围盒")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("中心 X", f"{result.aabb_center[0]:.9f}")
    c2.metric("中心 Y", f"{result.aabb_center[1]:.9f}")
    c3.metric("中心 Z", f"{result.aabb_center[2]:.9f}")
    c4.metric("最大范围", f"{result.aabb_max_extent:.9f}")
    c5, c6, c7 = st.columns(3)
    c5.metric("边长 X", f"{result.aabb_extent[0]:.9f}")
    c6.metric("边长 Y", f"{result.aabb_extent[1]:.9f}")
    c7.metric("边长 Z", f"{result.aabb_extent[2]:.9f}")
    c8, c9, c10 = st.columns(3)
    c8.metric("半边长 X", f"{result.aabb_half_extent[0]:.9f}")
    c9.metric("半边长 Y", f"{result.aabb_half_extent[1]:.9f}")
    c10.metric("半边长 Z", f"{result.aabb_half_extent[2]:.9f}")
    st.caption(
        "AABB 最小边界: "
        f"[{result.aabb_min_bound[0]:.9f}, {result.aabb_min_bound[1]:.9f}, {result.aabb_min_bound[2]:.9f}] "
        "| AABB 最大边界: "
        f"[{result.aabb_max_bound[0]:.9f}, {result.aabb_max_bound[1]:.9f}, {result.aabb_max_bound[2]:.9f}]"
    )
    st.dataframe(
        result.aabb_vertices,
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("#### OBB 包围盒")
    c11, c12, c13 = st.columns(3)
    c11.metric("中心 X", f"{result.obb_center[0]:.9f}")
    c12.metric("中心 Y", f"{result.obb_center[1]:.9f}")
    c13.metric("中心 Z", f"{result.obb_center[2]:.9f}")
    c14, c15, c16 = st.columns(3)
    c14.metric("边长 X", f"{result.obb_extent[0]:.9f}")
    c15.metric("边长 Y", f"{result.obb_extent[1]:.9f}")
    c16.metric("边长 Z", f"{result.obb_extent[2]:.9f}")
    st.caption(
        "OBB 最小边界: "
        f"[{result.obb_min_bound[0]:.9f}, {result.obb_min_bound[1]:.9f}, {result.obb_min_bound[2]:.9f}] "
        "| OBB 最大边界: "
        f"[{result.obb_max_bound[0]:.9f}, {result.obb_max_bound[1]:.9f}, {result.obb_max_bound[2]:.9f}]"
    )
    st.markdown("OBB 顶点")
    st.dataframe(
        result.obb_vertices,
        use_container_width=True,
        hide_index=True,
    )
    st.markdown("OBB 旋转矩阵")
    st.dataframe(
        result.obb_rotation,
        use_container_width=True,
        hide_index=True,
    )


def _render_fpfh_module(source_current: o3d.geometry.PointCloud) -> None:
    st.markdown("### FPFH 特征")
    st.info(
        "FPFH（Fast Point Feature Histogram，快速点特征直方图）是一种局部几何描述子。"
        "算法流程：先在法线搜索半径内估计每个点的法线，再在特征搜索半径内统计邻域几何关系，"
        "最终为每个点生成 33 维特征。FPFH 常用于粗配准、特征匹配和点云识别。\n\n"
        "参数理解：法线搜索半径用于估计局部表面方向；特征搜索半径用于决定描述子统计的邻域范围。"
        "通常特征搜索半径应大于法线搜索半径。半径过小会导致特征不稳定，半径过大会削弱局部细节。"
    )

    normal_radius = st.number_input(
        "法线搜索半径",
        min_value=0.00000001,
        max_value=1000.0,
        value=0.01,
        step=0.0001,
        format=UI_FLOAT_FORMAT,
        key="fpfh_normal_radius",
    )
    normal_max_nn = st.number_input(
        "法线最大邻域点数",
        min_value=3,
        max_value=2000000,
        value=30,
        step=1,
        key="fpfh_normal_max_nn",
    )
    feature_radius = st.number_input(
        "FPFH 特征搜索半径",
        min_value=0.00000001,
        max_value=1000.0,
        value=0.02,
        step=0.0001,
        format=UI_FLOAT_FORMAT,
        key="fpfh_feature_radius",
    )
    feature_max_nn = st.number_input(
        "FPFH 特征最大邻域点数",
        min_value=3,
        max_value=2000000,
        value=100,
        step=1,
        key="fpfh_feature_max_nn",
    )

    if feature_radius < normal_radius:
        st.warning("FPFH 特征搜索半径通常建议大于或等于法线搜索半径。")

    if st.button("计算 FPFH 特征", use_container_width=True, key="btn_run_fpfh_feature"):
        try:
            result = run_fpfh_feature(
                source_current,
                normal_radius=float(normal_radius),
                normal_max_nn=int(normal_max_nn),
                feature_radius=float(feature_radius),
                feature_max_nn=int(feature_max_nn),
            )
        except ValueError as exc:
            st.error(f"FPFH 特征计算失败: {exc}")
        else:
            st.session_state.fpfh_feature_data = result.data
            st.session_state.fpfh_normal_cloud = result.normal_cloud
            st.session_state.fpfh_dimension = result.dimension
            st.session_state.fpfh_num_points = result.num_points
            st.session_state.fpfh_last_normal_radius = result.normal_radius
            st.session_state.fpfh_last_normal_max_nn = result.normal_max_nn
            st.session_state.fpfh_last_feature_radius = result.feature_radius
            st.session_state.fpfh_last_feature_max_nn = result.feature_max_nn
            record_workflow_step(
                category="source",
                op="run_fpfh_feature",
                title="FPFH 特征计算",
                params={
                    "normal_radius": float(normal_radius),
                    "normal_max_nn": int(normal_max_nn),
                    "feature_radius": float(feature_radius),
                    "feature_max_nn": int(feature_max_nn),
                },
            )
            st.success(
                f"FPFH 特征计算完成: 维度={result.dimension}, 点数={result.num_points}"
            )

    data = st.session_state.fpfh_feature_data
    if data is None:
        return

    data = np.asarray(data, dtype=np.float64)
    st.metric("FPFH 特征维度", int(st.session_state.fpfh_dimension or data.shape[0]))
    st.metric("FPFH 点数", int(st.session_state.fpfh_num_points or data.shape[1]))
    st.caption("Open3D FPFH 特征矩阵形状为 (33, N)，每一列对应一个点的 33 维 FPFH 描述子。")

    bins = np.arange(data.shape[0])
    mean_hist = np.mean(data, axis=1)
    fig_mean = go.Figure(
        data=[
            go.Bar(
                x=bins,
                y=mean_hist,
                marker_color="#2563eb",
                hovertemplate="维度 %{x}<br>平均值 %{y:.6f}<extra></extra>",
            )
        ]
    )
    fig_mean.update_layout(
        title="FPFH 平均直方图（所有点）",
        xaxis_title="FPFH 维度索引（0-32）",
        yaxis_title="平均特征值",
        template="plotly_white",
        height=360,
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
    )
    st.plotly_chart(fig_mean, use_container_width=True)

    selected_point_index = int(
        st.number_input(
            "单点 FPFH 直方图点索引",
            min_value=0,
            max_value=max(0, data.shape[1] - 1),
            value=0,
            step=1,
            key="fpfh_hist_point_index",
        )
    )
    point_hist = data[:, selected_point_index]
    fig_point = go.Figure(
        data=[
            go.Bar(
                x=bins,
                y=point_hist,
                marker_color="#dc2626",
                hovertemplate="维度 %{x}<br>特征值 %{y:.6f}<extra></extra>",
            )
        ]
    )
    fig_point.update_layout(
        title=f"点 {selected_point_index} 的 FPFH 直方图",
        xaxis_title="FPFH 维度索引（0-32）",
        yaxis_title="特征值",
        template="plotly_white",
        height=360,
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
    )
    st.plotly_chart(fig_point, use_container_width=True)

    preview_cols = min(5, data.shape[1])
    if preview_cols > 0:
        preview = np.round(data[:, :preview_cols], 6)
        st.write(f"前 {preview_cols} 个点的 FPFH 特征预览")
        st.dataframe(
            {f"点{i}": preview[:, i] for i in range(preview_cols)},
            use_container_width=True,
        )


def _render_iss_module(source_current: o3d.geometry.PointCloud) -> None:
    st.markdown("### ISS 关键点")
    st.caption("使用 ISS 算法提取点云关键点，并高亮显示关键点位置。")
    st.info(
        "ISS 的全称是 Intrinsic Shape Signatures，是一种基于局部几何结构的三维关键点提取方法。\n\n"
        "它会在每个点的邻域内计算协方差矩阵和特征值，用特征值比例判断该点附近是否存在明显的几何变化，"
        "再通过非极大值抑制保留更稳定、重复性更好的关键点。\n\n"
        "适用场景：\n"
        "- 适合提取角点、边缘附近、局部形状变化明显的位置\n"
        "- 常用于点云配准、点云匹配、特征描述子计算前的关键点筛选\n"
        "- 如果点云较平坦、噪声较大，或者参数设置过严，提取到的关键点会较少，甚至为 0"
    )

    salient_radius = st.number_input(
        "显著半径",
        min_value=0.00000001,
        max_value=1000.0,
        value=0.2,
        step=0.0001,
        format=UI_FLOAT_FORMAT,
        key="iss_salient_radius",
    )
    st.caption("显著半径：用于计算局部几何显著性，通常应略大于点间距。")
    non_max_radius = st.number_input(
        "非极大值抑制半径",
        min_value=0.00000001,
        max_value=1000.0,
        value=0.2,
        step=0.0001,
        format=UI_FLOAT_FORMAT,
        key="iss_non_max_radius",
    )
    st.caption("非极大值抑制半径：用于抑制相邻重复关键点，越大通常保留的关键点越少。")
    gamma_21 = st.number_input(
        "gamma_21",
        min_value=0.000001,
        max_value=0.999999,
        value=0.8,
        step=0.01,
        format=UI_FLOAT_FORMAT,
        key="iss_gamma_21",
    )
    st.caption("gamma_21：约束第二特征值与第一特征值的比例，越小筛选越严格。")
    gamma_32 = st.number_input(
        "gamma_32",
        min_value=0.000001,
        max_value=0.999999,
        value=0.5,
        step=0.01,
        format=UI_FLOAT_FORMAT,
        key="iss_gamma_32",
    )
    st.caption("gamma_32：约束第三特征值与第二特征值的比例，越小筛选越严格。")

    if st.button("计算 ISS 关键点", use_container_width=True):
        try:
            result = run_iss_keypoints(
                source_current,
                salient_radius=float(salient_radius),
                non_max_radius=float(non_max_radius),
                gamma_21=float(gamma_21),
                gamma_32=float(gamma_32),
            )
        except ValueError as exc:
            st.error(f"ISS 关键点提取失败: {exc}")
        else:
            st.session_state.iss_keypoint_cloud = result.keypoint_cloud
            st.session_state.iss_highlighted_cloud = result.highlighted_cloud
            st.session_state.iss_keypoint_indices = result.keypoint_indices
            st.session_state.iss_keypoint_ratio = result.keypoint_ratio
            st.session_state.iss_computation_ms = result.computation_ms
            st.session_state.iss_last_salient_radius = result.salient_radius
            st.session_state.iss_last_non_max_radius = result.non_max_radius
            st.session_state.iss_last_gamma_21 = result.gamma_21
            st.session_state.iss_last_gamma_32 = result.gamma_32
            st.success(
                f"ISS 关键点提取完成: 关键点数={len(result.keypoint_indices):,} "
                f"| 占比={result.keypoint_ratio * 100:.2f}% "
                f"| 耗时={result.computation_ms:.0f} ms"
            )

    keypoint_cloud = st.session_state.iss_keypoint_cloud
    highlighted_cloud = st.session_state.iss_highlighted_cloud
    keypoint_indices = st.session_state.iss_keypoint_indices
    keypoint_ratio = st.session_state.iss_keypoint_ratio
    computation_ms = st.session_state.iss_computation_ms

    if keypoint_cloud is None or highlighted_cloud is None or keypoint_indices is None:
        return

    source_mesh = st.session_state.get("source_mesh_original")
    if source_mesh is not None:
        mesh_vertices = np.asarray(source_mesh.vertices, dtype=np.float64)
        current_points = np.asarray(source_current.points, dtype=np.float64)
        mesh_matches_current = (
            mesh_vertices.shape == current_points.shape
            and np.allclose(mesh_vertices, current_points, atol=1e-9)
        )
        if mesh_matches_current:
            st.plotly_chart(
                build_mesh_keypoints_figure(source_mesh, keypoint_cloud, "ISS 关键点 + Mesh"),
                use_container_width=True,
            )
        else:
            st.caption("当前点云已被处理，不再与原始 mesh 顶点一一对应，因此不显示 mesh 关键点视图。")

    st.plotly_chart(
        build_point_cloud_figure(highlighted_cloud, "ISS 关键点高亮结果"),
        use_container_width=True,
    )
    st.plotly_chart(
        build_point_cloud_figure(keypoint_cloud, "ISS 关键点点云"),
        use_container_width=True,
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("关键点数", f"{len(keypoint_indices):,}")
    c2.metric("关键点占比", f"{(keypoint_ratio or 0.0) * 100:.2f}%")
    c3.metric("计算耗时", f"{(computation_ms or 0.0):.0f} ms")

    st.dataframe(
        np.asarray(keypoint_cloud.points)[:20, :],
        use_container_width=True,
        hide_index=True,
    )

    if st.button("应用 ISS 关键点到当前点云", use_container_width=True):
        effective_salient_radius = st.session_state.get("iss_last_salient_radius")
        effective_non_max_radius = st.session_state.get("iss_last_non_max_radius")
        effective_gamma_21 = st.session_state.get("iss_last_gamma_21")
        effective_gamma_32 = st.session_state.get("iss_last_gamma_32")
        if effective_salient_radius is None:
            effective_salient_radius = float(salient_radius)
        if effective_non_max_radius is None:
            effective_non_max_radius = float(non_max_radius)
        if effective_gamma_21 is None:
            effective_gamma_21 = float(gamma_21)
        if effective_gamma_32 is None:
            effective_gamma_32 = float(gamma_32)
        if keypoint_indices.size == 0:
            st.warning("当前没有可应用的 ISS 关键点。")
            return
        selected_cloud = source_current.select_by_index(keypoint_indices.tolist())
        st.session_state.source_current = clone_point_cloud(selected_cloud)
        clear_analysis_state()
        clear_registration_state()
        record_workflow_step(
            category="source",
            op="run_iss_keypoints",
            title="ISS 关键点提取",
            params={
                "salient_radius": float(effective_salient_radius),
                "non_max_radius": float(effective_non_max_radius),
                "gamma_21": float(effective_gamma_21),
                "gamma_32": float(effective_gamma_32),
            },
        )
        st.success("已将 ISS 关键点应用到当前点云。")
        st.rerun()


def _render_normal_angle_keypoint_module(source_current: o3d.geometry.PointCloud) -> None:
    st.markdown("### 法向量夹角特征点")
    st.caption("基于点与其邻域法向量夹角均值提取特征点，角度较大的区域通常对应边缘或几何变化明显的位置。")
    st.info(
        "算法流程：先用 K 近邻估计每个点的法线，再计算当前点法线与邻域法线之间的夹角均值。"
        "当夹角均值大于阈值时，把该点判定为特征点。\n\n"
        "理解方式：如果一个点位于平坦区域，它和邻域点的法线方向通常比较接近，所以夹角均值会较小；"
        "如果一个点位于边缘、尖角、折线或局部几何突变区域，邻域法线方向变化会更明显，因此夹角均值会更大。"
        "所以这个方法本质上是在寻找法线变化剧烈的位置。"
    )

    knn_num = int(
        st.number_input(
            "K 近邻个数",
            min_value=3,
            max_value=2000000,
            value=10,
            step=1,
            key="normal_angle_knn_num",
        )
    )
    st.caption("K 近邻个数：用于法线估计和夹角统计，越大越平滑，越小越敏感。")

    angle_threshold_deg = st.number_input(
        "夹角均值阈值（度）",
        min_value=0.0,
        max_value=180.0,
        value=60.0,
        step=1.0,
        format=UI_FLOAT_FORMAT,
        key="normal_angle_threshold_deg",
    )
    st.caption("夹角均值阈值：超过该阈值的点会被判定为特征点，阈值越大提取到的点通常越少。")

    if st.button("计算法向量夹角特征点", use_container_width=True):
        try:
            result = run_normal_angle_keypoints(
                source_current,
                knn_num=int(knn_num),
                angle_threshold_deg=float(angle_threshold_deg),
            )
        except ValueError as exc:
            st.error(f"法向量夹角特征点提取失败: {exc}")
        else:
            st.session_state.normal_angle_keypoint_cloud = result.keypoint_cloud
            st.session_state.normal_angle_highlighted_cloud = result.highlighted_cloud
            st.session_state.normal_angle_keypoint_indices = result.keypoint_indices
            st.session_state.normal_angle_mean_angles_deg = result.mean_angles_deg
            st.session_state.normal_angle_keypoint_ratio = result.keypoint_ratio
            st.session_state.normal_angle_last_knn_num = result.knn_num
            st.session_state.normal_angle_last_threshold_deg = result.angle_threshold_deg
            st.success(
                f"法向量夹角特征点提取完成: 特征点数={len(result.keypoint_indices):,} "
                f"| 占比={result.keypoint_ratio * 100:.2f}%"
            )

    keypoint_cloud = st.session_state.normal_angle_keypoint_cloud
    highlighted_cloud = st.session_state.normal_angle_highlighted_cloud
    keypoint_indices = st.session_state.normal_angle_keypoint_indices
    mean_angles_deg = st.session_state.normal_angle_mean_angles_deg
    keypoint_ratio = st.session_state.normal_angle_keypoint_ratio

    if (
        keypoint_cloud is None
        or highlighted_cloud is None
        or keypoint_indices is None
        or mean_angles_deg is None
    ):
        return

    st.plotly_chart(
        build_point_cloud_figure(highlighted_cloud, "法向量夹角特征点高亮结果"),
        use_container_width=True,
    )
    st.plotly_chart(
        build_point_cloud_figure(keypoint_cloud, "法向量夹角特征点点云"),
        use_container_width=True,
    )

    selected_angles = mean_angles_deg[keypoint_indices]
    c1, c2, c3 = st.columns(3)
    c1.metric("特征点数", f"{len(keypoint_indices):,}")
    c2.metric("特征点占比", f"{(keypoint_ratio or 0.0) * 100:.2f}%")
    c3.metric("特征点平均夹角", f"{float(np.mean(selected_angles)):.3f}")

    st.dataframe(
        np.asarray(keypoint_cloud.points)[:20, :],
        use_container_width=True,
        hide_index=True,
    )

    if st.button("应用法向量夹角特征点到当前点云", use_container_width=True):
        effective_knn_num = st.session_state.get("normal_angle_last_knn_num")
        effective_threshold_deg = st.session_state.get("normal_angle_last_threshold_deg")
        if effective_knn_num is None:
            effective_knn_num = int(knn_num)
        if effective_threshold_deg is None:
            effective_threshold_deg = float(angle_threshold_deg)
        if keypoint_indices.size == 0:
            st.warning("当前没有可应用的法向量夹角特征点。")
            return
        selected_cloud = source_current.select_by_index(keypoint_indices.tolist())
        st.session_state.source_current = clone_point_cloud(selected_cloud)
        clear_analysis_state()
        clear_registration_state()
        record_workflow_step(
            category="source",
            op="run_normal_angle_keypoints",
            title="法向量夹角特征点提取",
            params={
                "knn_num": int(effective_knn_num),
                "angle_threshold_deg": float(effective_threshold_deg),
            },
        )
        st.success("已将法向量夹角特征点应用到当前点云。")
        st.rerun()


def render_feature_tab() -> None:
    st.subheader("点云特征")

    source_current = st.session_state.source_current
    if source_current is None:
        st.info("请先加载源点云。")
        return

    normal_tab, curvature_tab, hull_tab, bbox_tab, fpfh_tab, iss_tab, normal_angle_tab = st.tabs(
        ["法线", "曲率", "凸包", "包围盒", "FPFH 特征", "ISS 关键点", "法向量夹角特征点"]
    )

    with normal_tab:
        _render_normal_module(source_current)

    with curvature_tab:
        _render_curvature_module(source_current)

    with hull_tab:
        _render_convex_hull_module(source_current)

    with bbox_tab:
        _render_bounding_box_module(source_current)

    with fpfh_tab:
        _render_fpfh_module(source_current)

    with iss_tab:
        _render_iss_module(source_current)

    with normal_angle_tab:
        _render_normal_angle_keypoint_module(source_current)


def render_curvature_tab() -> None:
    render_feature_tab()
