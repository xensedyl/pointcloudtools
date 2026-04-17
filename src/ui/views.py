"""Reusable view helpers and sidebar/overview rendering."""
from __future__ import annotations

import open3d as o3d
import streamlit as st

from utils import SUPPORTED_EXTENSIONS, build_point_cloud_figure

from .config import UI_MAX_RENDER_POINTS
from .state import (
    load_source,
    load_target,
    point_count,
    reset_processing_state,
)


def render_point_cloud_chart(
    point_cloud: o3d.geometry.PointCloud,
    title: str,
    *,
    key: str | None = None,
) -> None:
    if st.session_state.get("render_use_sampling", False):
        max_points: int | None = int(st.session_state.get("render_max_points", 20000))
    else:
        max_points = UI_MAX_RENDER_POINTS
    st.plotly_chart(
        build_point_cloud_figure(
            point_cloud,
            title,
            max_points=max_points,
        ),
        use_container_width=True,
        key=key,
    )


def render_before_after(
    before_cloud: o3d.geometry.PointCloud,
    after_cloud: o3d.geometry.PointCloud,
    key_suffix: str = "",
) -> None:
    st.markdown("#### 处理结果对比")
    col_before, col_after = st.columns(2)

    with col_before:
        render_point_cloud_chart(
            before_cloud,
            "处理前",
            key=f"before{key_suffix}" if key_suffix else None,
        )

    with col_after:
        render_point_cloud_chart(
            after_cloud,
            "处理后",
            key=f"after{key_suffix}" if key_suffix else None,
        )


def render_sidebar() -> None:
    st.sidebar.header("数据输入")

    st.sidebar.subheader("显示设置")
    st.sidebar.checkbox(
        "快速显示模式（抽样渲染）",
        key="render_use_sampling",
        help="仅影响前端显示速度，不影响算法处理与导出结果。",
    )
    if st.session_state.render_use_sampling:
        st.sidebar.number_input(
            "抽样显示点数上限",
            min_value=1000,
            max_value=2_000_000,
            value=int(st.session_state.get("render_max_points", 20000)),
            step=1000,
            key="render_max_points",
            help="点数越小越流畅；仅用于显示。",
        )

    st.sidebar.divider()

    allowed_types = [ext.lstrip(".") for ext in sorted(SUPPORTED_EXTENSIONS)]

    source_file = st.sidebar.file_uploader(
        "源点云",
        type=allowed_types,
        help="用于滤波、下采样、聚类、裁剪、拟合、配准（作为 Source）",
        key="uploader_source",
    )
    if st.sidebar.button("加载源点云", use_container_width=True):
        load_source(source_file)

    target_file = st.sidebar.file_uploader(
        "目标点云（配准可选）",
        type=allowed_types,
        help="用于配准（作为 Target）",
        key="uploader_target",
    )
    if st.sidebar.button("加载目标点云", use_container_width=True):
        load_target(target_file)

    st.sidebar.divider()

    if st.sidebar.button("重置到原始源点云", use_container_width=True):
        if st.session_state.source_original is None:
            st.sidebar.warning("没有可重置的数据。")
        else:
            reset_processing_state()
            st.sidebar.success("已重置。")

    st.sidebar.divider()
    st.sidebar.subheader("当前状态")
    st.sidebar.write(f"源文件: {st.session_state.source_name or '-'}")
    st.sidebar.write(f"目标文件: {st.session_state.target_name or '-'}")
    st.sidebar.write(f"原始点数: {point_count(st.session_state.source_original):,}")
    st.sidebar.write(f"当前点数: {point_count(st.session_state.source_current):,}")
    st.sidebar.write(f"聚类数量: {st.session_state.cluster_count}")


def render_overview() -> None:
    source_original = st.session_state.source_original
    source_current = st.session_state.source_current

    if source_current is None:
        st.info("请先在左侧加载源点云文件。")
        return

    metric_col1, metric_col2, metric_col3 = st.columns(3)
    metric_col1.metric("原始点数", f"{point_count(source_original):,}")
    metric_col2.metric("当前点数", f"{point_count(source_current):,}")
    target_count = point_count(st.session_state.target_cloud)
    metric_col3.metric("目标点数", f"{target_count:,}")

    col1, col2 = st.columns(2)
    with col1:
        if source_original is not None:
            render_point_cloud_chart(source_original, "源点云（原始）")

    with col2:
        render_point_cloud_chart(source_current, "源点云（当前处理状态）")
