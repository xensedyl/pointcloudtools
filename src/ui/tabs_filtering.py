"""Filtering, downsampling and crop tabs."""
from __future__ import annotations

import numpy as np
import streamlit as st

from utils import (
    apply_axis_aligned_crop,
    apply_curvature_aware_downsample,
    apply_farthest_point_downsample,
    apply_pass_through_filter,
    apply_random_downsample,
    apply_radius_filter,
    apply_statistical_filter,
    apply_uniform_downsample,
    apply_voxel_downsample,
    clone_point_cloud,
)

from .config import UI_FLOAT_FORMAT
from .state import apply_operation
from .views import render_before_after


def render_filter_tab() -> None:
    st.subheader("滤波 / 降噪")
    st.caption("选择不同的滤波模块分别配置和执行。")

    statistical_tab, radius_tab, passthrough_tab = st.tabs(
        ["统计滤波", "半径滤波", "直通滤波"]
    )

    with statistical_tab:
        nb_neighbors = st.number_input(
            "邻域点数量",
            min_value=2,
            max_value=1_000_000,
            value=20,
            key="filter_stat_nb_neighbors",
        )
        std_ratio = st.number_input(
            "标准差倍数",
            min_value=0.01,
            max_value=1000.0,
            value=2.0,
            step=0.1,
            format=UI_FLOAT_FORMAT,
            key="filter_stat_std_ratio",
        )
        result_clouds = None
        if st.button("应用统计滤波", use_container_width=True, key="btn_filter_statistical"):
            result_clouds = apply_operation(
                "统计滤波",
                lambda cloud: apply_statistical_filter(
                    cloud,
                    nb_neighbors=int(nb_neighbors),
                    std_ratio=float(std_ratio),
                ),
                workflow_step={
                    "category": "source",
                    "op": "apply_statistical_filter",
                    "title": "统计滤波",
                    "params": {
                        "nb_neighbors": int(nb_neighbors),
                        "std_ratio": float(std_ratio),
                    },
                },
            )
        if result_clouds is not None:
            render_before_after(*result_clouds)

    with radius_tab:
        nb_points = st.number_input(
            "半径内最少点数",
            min_value=1,
            max_value=1_000_000,
            value=16,
            key="filter_radius_nb_points",
        )
        radius = st.number_input(
            "搜索半径",
            min_value=0.000001,
            max_value=1000.0,
            value=0.05,
            step=0.001,
            format=UI_FLOAT_FORMAT,
            key="filter_radius_value",
        )
        result_clouds = None
        if st.button("应用半径滤波", use_container_width=True, key="btn_filter_radius"):
            result_clouds = apply_operation(
                "半径滤波",
                lambda cloud: apply_radius_filter(
                    cloud,
                    nb_points=int(nb_points),
                    radius=float(radius),
                ),
                workflow_step={
                    "category": "source",
                    "op": "apply_radius_filter",
                    "title": "半径滤波",
                    "params": {
                        "nb_points": int(nb_points),
                        "radius": float(radius),
                    },
                },
            )
        if result_clouds is not None:
            render_before_after(*result_clouds)

    with passthrough_tab:
        axis = st.selectbox(
            "过滤轴",
            options=["x", "y", "z"],
            index=2,
            key="filter_passthrough_axis",
        )
        min_value = st.number_input(
            "最小值",
            min_value=-1_000_000.0,
            max_value=1_000_000.0,
            value=-1.0,
            step=0.01,
            format=UI_FLOAT_FORMAT,
            key="filter_passthrough_min",
        )
        max_value = st.number_input(
            "最大值",
            min_value=-1_000_000.0,
            max_value=1_000_000.0,
            value=1.0,
            step=0.01,
            format=UI_FLOAT_FORMAT,
            key="filter_passthrough_max",
        )
        result_clouds = None
        if st.button("应用直通滤波", use_container_width=True, key="btn_filter_passthrough"):
            result_clouds = apply_operation(
                "直通滤波",
                lambda cloud: apply_pass_through_filter(
                    cloud,
                    axis=axis,
                    min_value=float(min_value),
                    max_value=float(max_value),
                ),
                workflow_step={
                    "category": "source",
                    "op": "apply_pass_through_filter",
                    "title": "直通滤波",
                    "params": {
                        "axis": str(axis),
                        "min_value": float(min_value),
                        "max_value": float(max_value),
                    },
                },
            )
        if result_clouds is not None:
            render_before_after(*result_clouds)


def render_downsample_tab() -> None:
    st.subheader("下采样")
    st.caption("选择不同的下采样模块分别配置和执行。")

    voxel_tab, uniform_tab, random_tab, fps_tab, curvature_tab = st.tabs(
        ["体素下采样", "均匀下采样", "随机下采样", "FPS下采样", "曲率感知下采样"]
    )

    with voxel_tab:
        voxel_size = st.number_input(
            "体素尺寸",
            min_value=0.000001,
            max_value=1000.0,
            value=0.02,
            step=0.001,
            format=UI_FLOAT_FORMAT,
            key="downsample_voxel_size",
        )
        if st.button("应用体素下采样", use_container_width=True, key="btn_voxel_downsample"):
            result_clouds = apply_operation(
                "体素下采样",
                lambda cloud: apply_voxel_downsample(cloud, voxel_size=float(voxel_size)),
                workflow_step={
                    "category": "source",
                    "op": "apply_voxel_downsample",
                    "title": "体素下采样",
                    "params": {"voxel_size": float(voxel_size)},
                },
            )
            if result_clouds is not None:
                render_before_after(*result_clouds)

    with uniform_tab:
        every_k_points = st.number_input(
            "每 k 个点保留 1 个",
            min_value=1,
            max_value=1_000_000,
            value=5,
            key="downsample_uniform_every_k",
        )
        if st.button("应用均匀下采样", use_container_width=True, key="btn_uniform_downsample"):
            result_clouds = apply_operation(
                "均匀下采样",
                lambda cloud: apply_uniform_downsample(cloud, every_k_points=int(every_k_points)),
                workflow_step={
                    "category": "source",
                    "op": "apply_uniform_downsample",
                    "title": "均匀下采样",
                    "params": {"every_k_points": int(every_k_points)},
                },
            )
            if result_clouds is not None:
                render_before_after(*result_clouds)

    with random_tab:
        ratio = st.number_input(
            "保留比例",
            min_value=0.000001,
            max_value=1.0,
            value=0.5,
            step=0.01,
            key="downsample_random_ratio",
        )
        if st.button("应用随机下采样", use_container_width=True, key="btn_random_downsample"):
            result_clouds = apply_operation(
                "随机下采样",
                lambda cloud: apply_random_downsample(cloud, sampling_ratio=float(ratio)),
                workflow_step={
                    "category": "source",
                    "op": "apply_random_downsample",
                    "title": "随机下采样",
                    "params": {"sampling_ratio": float(ratio)},
                },
            )
            if result_clouds is not None:
                render_before_after(*result_clouds)

    with fps_tab:
        st.caption("FPS 通过迭代选择当前距离已选点集最远的点，使采样结果在空间中分布更均匀。")
        st.caption("注意：FPS 的计算复杂度与输入点云的点数呈平方相关，不适合用来处理大规模点云。")
        sample_count = st.number_input(
            "采样点数",
            min_value=1,
            max_value=10_000_000,
            value=500,
            step=1,
            key="downsample_fps_sample_count",
        )
        random_seed = st.number_input(
            "随机种子",
            min_value=0,
            max_value=1_000_000_000,
            value=0,
            step=1,
            key="downsample_fps_random_seed",
        )
        if st.button("应用FPS下采样", use_container_width=True, key="btn_fps_downsample"):
            result_clouds = apply_operation(
                "FPS下采样",
                lambda cloud: apply_farthest_point_downsample(
                    cloud,
                    sample_count=int(sample_count),
                    random_seed=int(random_seed),
                ),
                workflow_step={
                    "category": "source",
                    "op": "apply_farthest_point_downsample",
                    "title": "FPS下采样",
                    "params": {
                        "sample_count": int(sample_count),
                        "random_seed": int(random_seed),
                    },
                },
            )
            if result_clouds is not None:
                render_before_after(*result_clouds)

    with curvature_tab:
        st.caption(
            "原理：先根据邻域法向量夹角均值区分高曲率和低曲率区域，"
            "再对高曲率区域保留更多点。"
        )
        knn_num = st.number_input(
            "K 近邻个数",
            min_value=3,
            max_value=1_000_000,
            value=10,
            step=1,
            key="downsample_curvature_knn_num",
        )
        angle_threshold_deg = st.number_input(
            "曲率划分阈值（度）",
            min_value=0.0,
            max_value=180.0,
            value=30.0,
            step=1.0,
            format=UI_FLOAT_FORMAT,
            key="downsample_curvature_threshold_deg",
        )
        high_curvature_every_k = st.number_input(
            "高曲率区域每 k 点保留 1 点",
            min_value=1,
            max_value=1_000_000,
            value=5,
            step=1,
            key="downsample_curvature_high_k",
        )
        low_curvature_every_k = st.number_input(
            "低曲率区域每 k 点保留 1 点",
            min_value=1,
            max_value=1_000_000,
            value=10,
            step=1,
            key="downsample_curvature_low_k",
        )
        st.caption("建议：高曲率区域的 k 不应大于低曲率区域的 k，这样特征区域会保留更多点。")
        if st.button("应用曲率感知下采样", use_container_width=True, key="btn_curvature_downsample"):
            result_clouds = apply_operation(
                "曲率感知下采样",
                lambda cloud: apply_curvature_aware_downsample(
                    cloud,
                    knn_num=int(knn_num),
                    angle_threshold_deg=float(angle_threshold_deg),
                    high_curvature_every_k=int(high_curvature_every_k),
                    low_curvature_every_k=int(low_curvature_every_k),
                ),
                workflow_step={
                    "category": "source",
                    "op": "apply_curvature_aware_downsample",
                    "title": "曲率感知下采样",
                    "params": {
                        "knn_num": int(knn_num),
                        "angle_threshold_deg": float(angle_threshold_deg),
                        "high_curvature_every_k": int(high_curvature_every_k),
                        "low_curvature_every_k": int(low_curvature_every_k),
                    },
                },
            )
            if result_clouds is not None:
                render_before_after(*result_clouds)


def render_crop_tab() -> None:
    st.subheader("点云裁剪（Axis-Aligned Bounding Box）")

    source_current = st.session_state.source_current
    if source_current is None:
        st.info("请先加载源点云。")
        return

    points = np.asarray(source_current.points)
    xyz_min = points.min(axis=0)
    xyz_max = points.max(axis=0)

    st.caption("拖动每个轴的范围滑块，实时预览裁剪框。确认后点击“应用裁剪”。")

    cfg_col1, cfg_col2 = st.columns(2)
    with cfg_col1:
        slider_step = st.number_input(
            "滑条步进（step）",
            min_value=0.000001,
            max_value=1000.0,
            value=0.0001,
            step=0.000001,
            format=UI_FLOAT_FORMAT,
            key="crop_slider_step",
        )
    with cfg_col2:
        slider_precision = st.number_input(
            "显示小数位（precision）",
            min_value=0,
            max_value=16,
            value=6,
            step=1,
            key="crop_slider_precision",
        )

    slider_format = f"%.{int(slider_precision)}f"

    col_x, col_y, col_z = st.columns(3)
    with col_x:
        x_min, x_max = st.slider(
            "X 范围",
            min_value=float(xyz_min[0]),
            max_value=float(xyz_max[0]),
            value=(float(xyz_min[0]), float(xyz_max[0])),
            step=float(slider_step),
            format=slider_format,
            key="crop_x_range",
        )
    with col_y:
        y_min, y_max = st.slider(
            "Y 范围",
            min_value=float(xyz_min[1]),
            max_value=float(xyz_max[1]),
            value=(float(xyz_min[1]), float(xyz_max[1])),
            step=float(slider_step),
            format=slider_format,
            key="crop_y_range",
        )
    with col_z:
        z_min, z_max = st.slider(
            "Z 范围",
            min_value=float(xyz_min[2]),
            max_value=float(xyz_max[2]),
            value=(float(xyz_min[2]), float(xyz_max[2])),
            step=float(slider_step),
            format=slider_format,
            key="crop_z_range",
        )

    try:
        preview_cloud = apply_axis_aligned_crop(
            clone_point_cloud(source_current),
            x_min=float(x_min),
            x_max=float(x_max),
            y_min=float(y_min),
            y_max=float(y_max),
            z_min=float(z_min),
            z_max=float(z_max),
        )
    except ValueError:
        st.warning("当前滑块范围没有点，请扩大范围。")
    else:
        render_before_after(source_current, preview_cloud, key_suffix="_crop_preview")

    if st.button("应用裁剪", use_container_width=True):
        result_clouds = apply_operation(
            "点云裁剪",
            lambda cloud: apply_axis_aligned_crop(
                cloud,
                x_min=float(x_min),
                x_max=float(x_max),
                y_min=float(y_min),
                y_max=float(y_max),
                z_min=float(z_min),
                z_max=float(z_max),
            ),
            workflow_step={
                "category": "source",
                "op": "apply_axis_aligned_crop",
                "title": "点云裁剪",
                "params": {
                    "x_min": float(x_min),
                    "x_max": float(x_max),
                    "y_min": float(y_min),
                    "y_max": float(y_max),
                    "z_min": float(z_min),
                    "z_max": float(z_max),
                },
            },
        )
        if result_clouds is not None:
            st.session_state.source_cropped = clone_point_cloud(result_clouds[1])
            render_before_after(*result_clouds, key_suffix="_crop_applied")
