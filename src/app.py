from __future__ import annotations

import streamlit as st

from src.ui.state import init_state
from src.ui.tabs import (
    render_cluster_tab,
    render_crop_tab,
    render_curvature_tab,
    render_downsample_tab,
    render_export_tab,
    render_filter_tab,
    render_plane_fit_tab,
    render_registration_tab,
    render_sphere_fit_tab,
)
from src.ui.views import render_overview, render_sidebar


def main() -> None:
    st.set_page_config(page_title="PointCloudTools", layout="wide")
    st.title("PointCloudTools · 点云处理 UI")
    st.caption(
        "滤波 / 下采样 / 裁剪 / 平面拟合 / 球体拟合 / 曲率 / 聚类 / 粗配准 + ICP"
    )

    init_state()
    render_sidebar()

    (
        tab_overview,
        tab_filter,
        tab_downsample,
        tab_crop,
        tab_plane,
        tab_sphere,
        tab_curvature,
        tab_cluster,
        tab_registration,
        tab_export,
    ) = st.tabs([
        "总览",
        "滤波",
        "下采样",
        "裁剪",
        "平面拟合",
        "球体拟合",
        "曲率",
        "聚类",
        "配准",
        "导出",
    ])

    with tab_filter:
        render_filter_tab()

    with tab_downsample:
        render_downsample_tab()

    with tab_crop:
        render_crop_tab()

    with tab_plane:
        render_plane_fit_tab()

    with tab_sphere:
        render_sphere_fit_tab()

    with tab_curvature:
        render_curvature_tab()

    with tab_cluster:
        render_cluster_tab()

    with tab_registration:
        render_registration_tab()

    # 总览放到最后渲染，确保同一轮中能看到前面各 tab 对 source_current 的更新。
    with tab_overview:
        render_overview()

    with tab_export:
        render_export_tab()


if __name__ == "__main__":
    main()
