"""Basic point cloud operations tab."""
from __future__ import annotations

import numpy as np
import open3d as o3d
import streamlit as st

from utils import (
    build_point_cloud_centroid_figure,
    clone_point_cloud,
    run_point_cloud_centroid,
    run_point_cloud_demean,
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


def render_basic_tab() -> None:
    st.subheader("基础操作")

    source_current = st.session_state.source_current
    if source_current is None:
        st.info("请先加载源点云。")
        return

    centroid_tab, demean_tab = st.tabs(["点云质心", "点云去质心"])
    with centroid_tab:
        _render_centroid_module(source_current)
    with demean_tab:
        _render_demean_module(source_current)
