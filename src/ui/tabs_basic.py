"""Basic point cloud operations tab."""
from __future__ import annotations

import numpy as np
import open3d as o3d
import streamlit as st

from utils import (
    build_point_cloud_centroid_figure,
    build_point_cloud_figure,
    clone_point_cloud,
    run_point_cloud_bounds,
    run_point_cloud_centroid,
    run_point_cloud_covariance,
    run_point_cloud_demean,
    run_point_cloud_elevation_heatmap,
    run_point_cloud_statistics,
)

from .state import (
    clear_analysis_state,
    clear_registration_state,
    point_count,
    record_workflow_step,
)
from .views import render_before_after

_CENTROID_METHOD_LABELS = {
    "open3d": "Open3D 内置 get_center()",
    "numpy_mean": "NumPy 均值",
}

_ELEVATION_AXIS_LABELS = {
    "x": "X 方向高程",
    "y": "Y 方向高程",
    "z": "Z 方向高程",
}


def _render_centroid_module(source_current: o3d.geometry.PointCloud) -> None:
    st.markdown("### 点云质心")
    st.caption("计算当前点云的几何质心，不修改当前点云。")
    st.info(
        "质心可以理解为所有点坐标的平均位置，也就是点云在空间中的“中心位置”。\n\n"
        "这里提供两种实现方式：Open3D 内置 `get_center()` 和 NumPy 对全部点坐标取均值。"
        "对普通点云来说，这两种方法的结果通常是一致的。"
    )

    method = st.selectbox(
        "质心计算方式",
        options=list(_CENTROID_METHOD_LABELS),
        format_func=lambda value: _CENTROID_METHOD_LABELS[value],
        key="point_cloud_centroid_method_select",
    )

    if st.button("计算点云质心", use_container_width=True):
        try:
            result = run_point_cloud_centroid(source_current, method=method)
        except ValueError as exc:
            st.error(f"点云质心计算失败: {exc}")
        else:
            st.session_state.point_cloud_centroid = result.center
            st.session_state.point_cloud_centroid_method = result.method
            st.session_state.point_cloud_centroid_point_count = result.point_count
            st.success(
                "点云质心计算完成: "
                f"({result.center[0]:.9f}, {result.center[1]:.9f}, {result.center[2]:.9f})"
            )

    center = st.session_state.point_cloud_centroid
    method_used = st.session_state.point_cloud_centroid_method
    point_count = st.session_state.point_cloud_centroid_point_count

    if center is None or method_used is None or point_count is None:
        return

    center = np.asarray(center, dtype=np.float64)
    st.plotly_chart(
        build_point_cloud_centroid_figure(
            source_current,
            center,
            "点云质心可视化",
        ),
        use_container_width=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("质心 X", f"{center[0]:.9f}")
    c2.metric("质心 Y", f"{center[1]:.9f}")
    c3.metric("质心 Z", f"{center[2]:.9f}")
    c4.metric("点数", f"{int(point_count):,}")
    st.caption(f"当前结果使用的方法: {_CENTROID_METHOD_LABELS.get(str(method_used), str(method_used))}")
    st.caption("这个基础操作不会修改当前点云；点击“应用”后，会把当前操作加入导出流程脚本。")

    if st.button("应用当前基础操作到导出流程", use_container_width=True):
        record_workflow_step(
            category="source",
            op="run_point_cloud_centroid",
            title="计算点云质心",
            params={"method": str(method_used)},
        )
        st.success("已将当前基础操作加入导出流程。")


def _render_demean_module(source_current: o3d.geometry.PointCloud) -> None:
    st.markdown("### 点云去质心")
    st.caption("将当前点云的每个点都减去质心坐标，使点云中心平移到原点附近。")
    st.info(
        "算法流程：先计算当前点云的质心，再把每个点的坐标都减去这个质心坐标，得到去质心后的点云。\n\n"
        "理解方式：去质心不会改变点云的形状、尺度和相对几何关系，只会改变它在空间中的整体位置。"
        "处理后，点云会围绕原点重新分布。这个操作常用于配准、PCA、协方差分析和去除整体平移影响。"
    )

    method = st.selectbox(
        "去质心计算方式",
        options=list(_CENTROID_METHOD_LABELS),
        format_func=lambda value: _CENTROID_METHOD_LABELS[value],
        key="point_cloud_demean_method_select",
    )

    if st.button("计算点云去质心", use_container_width=True):
        try:
            result = run_point_cloud_demean(source_current, method=method)
        except ValueError as exc:
            st.error(f"点云去质心失败: {exc}")
        else:
            st.session_state.point_cloud_demean_preview = result.demeaned_cloud
            st.session_state.point_cloud_demean_center = result.center
            st.session_state.point_cloud_demean_method = result.method
            st.session_state.point_cloud_demean_point_count = result.point_count
            st.success(
                "点云去质心计算完成: "
                f"原始点数={result.point_count:,} "
                f"| 去除的质心=({result.center[0]:.9f}, {result.center[1]:.9f}, {result.center[2]:.9f})"
            )

    preview_cloud = st.session_state.point_cloud_demean_preview
    center = st.session_state.point_cloud_demean_center
    method_used = st.session_state.point_cloud_demean_method
    point_count_used = st.session_state.point_cloud_demean_point_count

    if preview_cloud is None or center is None or method_used is None or point_count_used is None:
        return

    render_before_after(source_current, preview_cloud, key_suffix="_basic_demean")
    st.caption("先检查去质心结果，确认后再决定是否更新当前点云。")

    center = np.asarray(center, dtype=np.float64)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("去除质心 X", f"{center[0]:.9f}")
    c2.metric("去除质心 Y", f"{center[1]:.9f}")
    c3.metric("去除质心 Z", f"{center[2]:.9f}")
    c4.metric("点数", f"{int(point_count_used):,}")
    st.caption(f"当前结果使用的方法: {_CENTROID_METHOD_LABELS.get(str(method_used), str(method_used))}")

    if st.button("应用去质心结果到当前点云", use_container_width=True):
        st.session_state.source_current = clone_point_cloud(preview_cloud)
        clear_analysis_state()
        clear_registration_state()
        record_workflow_step(
            category="source",
            op="run_point_cloud_demean",
            title="点云去质心",
            params={"method": str(method_used)},
        )
        st.success(
            f"已将去质心结果应用到当前点云: {point_count(source_current):,} -> "
            f"{point_count(st.session_state.source_current):,} 点"
        )
        st.rerun()


def _render_bounds_module(source_current: o3d.geometry.PointCloud) -> None:
    st.markdown("### 点云坐标最值")
    st.caption("计算当前点云在 X、Y、Z 三个坐标轴上的最小值和最大值，不修改当前点云。")
    st.info(
        "算法流程：直接读取点云在三个坐标轴上的最小边界和最大边界。\n\n"
        "理解方式：最小值和最大值反映了点云在空间中的坐标范围，常用于快速了解数据大小、"
        "检查坐标是否异常，以及为裁剪、包围盒、归一化等操作提供参考。"
    )

    if st.button("计算点云坐标最值", use_container_width=True):
        try:
            result = run_point_cloud_bounds(source_current)
        except ValueError as exc:
            st.error(f"点云坐标最值计算失败: {exc}")
        else:
            st.session_state.point_cloud_bounds_min = result.min_bound
            st.session_state.point_cloud_bounds_max = result.max_bound
            st.session_state.point_cloud_bounds_extent = result.extent
            st.session_state.point_cloud_bounds_point_count = result.point_count
            st.success(
                "点云坐标最值计算完成: "
                f"min=({result.min_bound[0]:.9f}, {result.min_bound[1]:.9f}, {result.min_bound[2]:.9f}) "
                f"| max=({result.max_bound[0]:.9f}, {result.max_bound[1]:.9f}, {result.max_bound[2]:.9f})"
            )

    min_bound = st.session_state.point_cloud_bounds_min
    max_bound = st.session_state.point_cloud_bounds_max
    extent = st.session_state.point_cloud_bounds_extent
    point_count_used = st.session_state.point_cloud_bounds_point_count

    if min_bound is None or max_bound is None or extent is None or point_count_used is None:
        return

    st.plotly_chart(
        build_point_cloud_figure(
            source_current,
            "点云坐标最值可视化",
        ),
        use_container_width=True,
    )

    min_bound = np.asarray(min_bound, dtype=np.float64)
    max_bound = np.asarray(max_bound, dtype=np.float64)
    extent = np.asarray(extent, dtype=np.float64)

    st.markdown("#### 最小坐标")
    c1, c2, c3 = st.columns(3)
    c1.metric("最小 X", f"{min_bound[0]:.9f}")
    c2.metric("最小 Y", f"{min_bound[1]:.9f}")
    c3.metric("最小 Z", f"{min_bound[2]:.9f}")

    st.markdown("#### 最大坐标")
    c4, c5, c6 = st.columns(3)
    c4.metric("最大 X", f"{max_bound[0]:.9f}")
    c5.metric("最大 Y", f"{max_bound[1]:.9f}")
    c6.metric("最大 Z", f"{max_bound[2]:.9f}")

    st.markdown("#### 坐标范围")
    c7, c8, c9, c10 = st.columns(4)
    c7.metric("范围 X", f"{extent[0]:.9f}")
    c8.metric("范围 Y", f"{extent[1]:.9f}")
    c9.metric("范围 Z", f"{extent[2]:.9f}")
    c10.metric("点数", f"{int(point_count_used):,}")

    st.caption("这个基础操作不会修改当前点云；点击“应用”后，会把当前操作加入导出流程脚本。")
    if st.button("应用当前坐标最值操作到导出流程", use_container_width=True):
        record_workflow_step(
            category="source",
            op="run_point_cloud_bounds",
            title="计算点云坐标最值",
            params={},
        )
        st.success("已将当前基础操作加入导出流程。")


def _render_statistics_module(source_current: o3d.geometry.PointCloud) -> None:
    st.markdown("### 点云统计")
    st.caption("计算当前点云坐标的均值、方差和标准差，不修改当前点云。")
    st.info(
        "算法流程：对当前点云的 X、Y、Z 三列坐标分别计算均值、样本方差和样本标准差。\n\n"
        "这里按照你给的示例，使用 `ddof=1`，也就是按样本统计量计算。"
        "如果点数太少，比如只有 1 个点，就无法计算样本方差和样本标准差。"
    )

    if st.button("计算点云统计量", use_container_width=True):
        try:
            result = run_point_cloud_statistics(source_current, ddof=1)
        except ValueError as exc:
            st.error(f"点云统计量计算失败: {exc}")
        else:
            st.session_state.point_cloud_statistics_mean = result.mean
            st.session_state.point_cloud_statistics_variance = result.variance
            st.session_state.point_cloud_statistics_standard_deviation = result.standard_deviation
            st.session_state.point_cloud_statistics_point_count = result.point_count
            st.session_state.point_cloud_statistics_ddof = result.ddof
            st.success(
                "点云统计量计算完成: "
                f"均值=({result.mean[0]:.9f}, {result.mean[1]:.9f}, {result.mean[2]:.9f})"
            )

    mean = st.session_state.point_cloud_statistics_mean
    variance = st.session_state.point_cloud_statistics_variance
    standard_deviation = st.session_state.point_cloud_statistics_standard_deviation
    point_count_used = st.session_state.point_cloud_statistics_point_count
    ddof = st.session_state.point_cloud_statistics_ddof

    if (
        mean is None
        or variance is None
        or standard_deviation is None
        or point_count_used is None
        or ddof is None
    ):
        return

    st.plotly_chart(
        build_point_cloud_figure(
            source_current,
            "点云统计参考可视化",
        ),
        use_container_width=True,
    )

    mean = np.asarray(mean, dtype=np.float64)
    variance = np.asarray(variance, dtype=np.float64)
    standard_deviation = np.asarray(standard_deviation, dtype=np.float64)

    st.markdown("#### 均值")
    c1, c2, c3 = st.columns(3)
    c1.metric("均值 X", f"{mean[0]:.9f}")
    c2.metric("均值 Y", f"{mean[1]:.9f}")
    c3.metric("均值 Z", f"{mean[2]:.9f}")

    st.markdown("#### 方差")
    c4, c5, c6 = st.columns(3)
    c4.metric("方差 X", f"{variance[0]:.9f}")
    c5.metric("方差 Y", f"{variance[1]:.9f}")
    c6.metric("方差 Z", f"{variance[2]:.9f}")

    st.markdown("#### 标准差")
    c7, c8, c9, c10 = st.columns(4)
    c7.metric("标准差 X", f"{standard_deviation[0]:.9f}")
    c8.metric("标准差 Y", f"{standard_deviation[1]:.9f}")
    c9.metric("标准差 Z", f"{standard_deviation[2]:.9f}")
    c10.metric("点数", f"{int(point_count_used):,}")
    st.caption(f"当前结果使用样本统计量计算，ddof={int(ddof)}。")

    st.caption("这个基础操作不会修改当前点云；点击“应用”后，会把当前操作加入导出流程脚本。")
    if st.button("应用当前统计操作到导出流程", use_container_width=True):
        record_workflow_step(
            category="source",
            op="run_point_cloud_statistics",
            title="计算点云统计量",
            params={"ddof": int(ddof)},
        )
        st.success("已将当前基础操作加入导出流程。")


def _render_covariance_module(source_current: o3d.geometry.PointCloud) -> None:
    st.markdown("### 归一化协方差矩阵")
    st.caption("计算当前点云的中心点和 3x3 协方差矩阵，不修改当前点云。")
    st.info(
        "算法流程：调用 Open3D 的 `compute_mean_and_covariance()`，同时得到点云中心和归一化协方差矩阵。\n\n"
        "理解方式：协方差矩阵反映了点云在 X、Y、Z 三个方向上的离散程度，以及各坐标轴之间的相关性。"
        "它常用于 PCA 主方向分析、姿态估计、点云分布统计和形状分析。"
    )

    if st.button("计算归一化协方差矩阵", use_container_width=True):
        try:
            result = run_point_cloud_covariance(source_current)
        except ValueError as exc:
            st.error(f"归一化协方差矩阵计算失败: {exc}")
        else:
            st.session_state.point_cloud_covariance_center = result.center
            st.session_state.point_cloud_covariance_matrix = result.covariance
            st.session_state.point_cloud_covariance_point_count = result.point_count
            st.success("归一化协方差矩阵计算完成。")

    center = st.session_state.point_cloud_covariance_center
    covariance = st.session_state.point_cloud_covariance_matrix
    point_count_used = st.session_state.point_cloud_covariance_point_count

    if center is None or covariance is None or point_count_used is None:
        return

    center = np.asarray(center, dtype=np.float64)
    covariance = np.asarray(covariance, dtype=np.float64)

    st.plotly_chart(
        build_point_cloud_centroid_figure(
            source_current,
            center,
            "协方差矩阵参考可视化",
        ),
        use_container_width=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("中心 X", f"{center[0]:.9f}")
    c2.metric("中心 Y", f"{center[1]:.9f}")
    c3.metric("中心 Z", f"{center[2]:.9f}")
    c4.metric("点数", f"{int(point_count_used):,}")

    st.markdown("#### 3x3 协方差矩阵")
    st.dataframe(
        covariance,
        use_container_width=True,
    )

    st.caption("这个基础操作不会修改当前点云；点击“应用”后，会把当前操作加入导出流程脚本。")
    if st.button("应用当前协方差矩阵操作到导出流程", use_container_width=True):
        record_workflow_step(
            category="source",
            op="run_point_cloud_covariance",
            title="计算归一化协方差矩阵",
            params={},
        )
        st.success("已将当前基础操作加入导出流程。")


def _render_elevation_heatmap_module(source_current: o3d.geometry.PointCloud) -> None:
    st.markdown("### 高程热力图")
    st.caption("根据点云在指定坐标轴上的高程值进行伪彩色渲染。")
    st.info(
        "算法流程：选定一个坐标轴作为高程方向，把该方向上的坐标值归一化到 0 到 1，"
        "再用 hot 热力图颜色映射给点云赋色。\n\n"
        "理解方式：如果选择 Z 方向，就是按高度着色；如果选择 X 或 Y，"
        "则分别按 X 或 Y 坐标大小着色。这个操作常用于快速观察点云在某个方向上的空间分布。"
    )

    axis = st.selectbox(
        "高程方向",
        options=list(_ELEVATION_AXIS_LABELS),
        format_func=lambda value: _ELEVATION_AXIS_LABELS[value],
        key="point_cloud_heatmap_axis_select",
    )

    if st.button("计算高程热力图", use_container_width=True):
        try:
            result = run_point_cloud_elevation_heatmap(source_current, axis=axis)
        except ValueError as exc:
            st.error(f"高程热力图计算失败: {exc}")
        else:
            st.session_state.point_cloud_heatmap_preview = result.colored_cloud
            st.session_state.point_cloud_heatmap_axis = result.axis
            st.session_state.point_cloud_heatmap_min = result.min_value
            st.session_state.point_cloud_heatmap_max = result.max_value
            st.session_state.point_cloud_heatmap_point_count = result.point_count
            st.success(
                "高程热力图计算完成: "
                f"{_ELEVATION_AXIS_LABELS[result.axis]} "
                f"| 最小值={result.min_value:.9f} "
                f"| 最大值={result.max_value:.9f}"
            )

    preview_cloud = st.session_state.point_cloud_heatmap_preview
    axis_used = st.session_state.point_cloud_heatmap_axis
    min_value = st.session_state.point_cloud_heatmap_min
    max_value = st.session_state.point_cloud_heatmap_max
    point_count_used = st.session_state.point_cloud_heatmap_point_count

    if (
        preview_cloud is None
        or axis_used is None
        or min_value is None
        or max_value is None
        or point_count_used is None
    ):
        return

    render_before_after(source_current, preview_cloud, key_suffix="_basic_heatmap")
    st.caption("先检查热力图渲染结果，确认后再决定是否更新当前点云颜色。")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("高程方向", _ELEVATION_AXIS_LABELS[str(axis_used)])
    c2.metric("最小值", f"{float(min_value):.9f}")
    c3.metric("最大值", f"{float(max_value):.9f}")
    c4.metric("点数", f"{int(point_count_used):,}")

    if st.button("应用热力图结果到当前点云", use_container_width=True):
        st.session_state.source_current = clone_point_cloud(preview_cloud)
        clear_analysis_state()
        clear_registration_state()
        record_workflow_step(
            category="source",
            op="run_point_cloud_elevation_heatmap",
            title="高程热力图渲染",
            params={"axis": str(axis_used)},
        )
        st.success("已将热力图结果应用到当前点云。")
        st.rerun()


def render_basic_tab() -> None:
    st.subheader("基础操作")

    source_current = st.session_state.source_current
    if source_current is None:
        st.info("请先加载源点云。")
        return

    centroid_tab, demean_tab, bounds_tab, statistics_tab, covariance_tab, heatmap_tab = st.tabs(
        ["点云质心", "点云去质心", "点云坐标最值", "点云统计", "归一化协方差矩阵", "高程热力图"]
    )
    with centroid_tab:
        _render_centroid_module(source_current)
    with demean_tab:
        _render_demean_module(source_current)
    with bounds_tab:
        _render_bounds_module(source_current)
    with statistics_tab:
        _render_statistics_module(source_current)
    with covariance_tab:
        _render_covariance_module(source_current)
    with heatmap_tab:
        _render_elevation_heatmap_module(source_current)
