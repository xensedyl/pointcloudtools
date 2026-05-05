"""Basic point cloud operations tab."""
from __future__ import annotations

import numpy as np
import open3d as o3d
import streamlit as st

from utils import (
    build_point_cloud_centroid_figure,
    run_point_cloud_centroid,
)

from .state import record_workflow_step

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


def render_basic_tab() -> None:
    st.subheader("基础操作")

    source_current = st.session_state.source_current
    if source_current is None:
        st.info("请先加载源点云。")
        return

    centroid_tab = st.tabs(["点云质心"])[0]
    with centroid_tab:
        _render_centroid_module(source_current)
