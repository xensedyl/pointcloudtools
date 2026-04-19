"""Filtering, downsampling and crop tabs."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import open3d as o3d
import streamlit as st

from utils import (
    apply_axis_aligned_crop,
    apply_curvature_aware_downsample,
    apply_farthest_point_downsample,
    apply_guided_filter,
    apply_mean_filter,
    apply_median_filter,
    apply_pass_through_filter,
    apply_random_downsample,
    apply_radius_filter,
    apply_statistical_filter,
    apply_uniform_downsample,
    apply_voxel_downsample,
    clone_point_cloud,
)

from .config import UI_FLOAT_FORMAT
from .state import (
    clear_analysis_state,
    clear_registration_state,
    point_count,
    record_workflow_step,
)
from .views import render_before_after


def _run_process_preview(
    *,
    operation_name: str,
    operation_title: str,
    operation: Callable[[o3d.geometry.PointCloud], o3d.geometry.PointCloud],
    workflow_op: str,
    workflow_params: dict[str, Any],
) -> None:
    source_current = st.session_state.source_current
    if source_current is None:
        st.warning("请先加载源点云。")
        return

    try:
        preview_cloud = operation(clone_point_cloud(source_current))
    except ValueError as exc:
        st.error(f"{operation_name}失败: {exc}")
        return

    st.session_state.process_preview_cloud = clone_point_cloud(preview_cloud)
    st.session_state.process_preview_op = str(workflow_op)
    st.session_state.process_preview_title = str(operation_title)
    st.session_state.process_preview_params = dict(workflow_params)

    before_count = point_count(source_current)
    after_count = point_count(preview_cloud)
    st.success(f"{operation_name}计算完成: {before_count:,} -> {after_count:,} 点")


def _render_process_preview_area(
    source_current: o3d.geometry.PointCloud | None,
    *,
    key_suffix: str,
    apply_button_label: str,
    apply_success_message: str,
    preview_caption: str,
) -> None:
    preview_cloud = st.session_state.get("process_preview_cloud")
    preview_op = st.session_state.get("process_preview_op")
    preview_title = st.session_state.get("process_preview_title")
    preview_params = st.session_state.get("process_preview_params")

    if source_current is None or preview_cloud is None:
        return

    render_before_after(source_current, preview_cloud, key_suffix=key_suffix)
    st.caption(preview_caption)

    if st.button(
        apply_button_label,
        use_container_width=True,
        key=f"btn_apply_process_preview{key_suffix}",
    ):
        effective_preview_cloud = clone_point_cloud(preview_cloud)
        effective_preview_op = preview_op if isinstance(preview_op, str) else None
        effective_preview_title = preview_title if isinstance(preview_title, str) else None
        effective_preview_params = dict(preview_params) if isinstance(preview_params, dict) else None

        st.session_state.source_current = effective_preview_cloud
        clear_analysis_state()
        clear_registration_state()

        if effective_preview_op is not None and effective_preview_params is not None:
            record_workflow_step(
                category="source",
                op=effective_preview_op,
                params=effective_preview_params,
                title=effective_preview_title,
            )
        st.success(apply_success_message)
        st.rerun()


def render_filter_tab() -> None:
    st.subheader("滤波 / 降噪")
    st.caption("先计算滤波结果并预览，再选择是否应用到当前点云。")

    statistical_tab, guided_tab, mean_tab, median_tab, radius_tab, passthrough_tab = st.tabs(
        ["统计滤波", "导向滤波", "均值滤波", "中值滤波", "半径滤波", "直通滤波"]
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
        if st.button("计算统计滤波", use_container_width=True, key="btn_filter_statistical"):
            _run_process_preview(
                operation_name="统计滤波",
                operation_title="统计滤波",
                operation=lambda cloud: apply_statistical_filter(
                    cloud,
                    nb_neighbors=int(nb_neighbors),
                    std_ratio=float(std_ratio),
                ),
                workflow_op="apply_statistical_filter",
                workflow_params={
                    "nb_neighbors": int(nb_neighbors),
                    "std_ratio": float(std_ratio),
                },
            )
        _render_process_preview_area(
            st.session_state.source_current,
            key_suffix="_filter_statistical",
            apply_button_label="应用滤波结果到当前点云",
            apply_success_message="已将滤波结果应用到当前点云。",
            preview_caption="先检查滤波结果，确认后再决定是否更新当前点云。",
        )

    with guided_tab:
        st.caption("导向滤波通过局部邻域均值和协方差构造仿射映射，平滑噪声同时尽量保留几何结构。")
        st.info(
            "算法流程：先为每个点搜索半径邻域，再计算该邻域的均值和协方差矩阵，"
            "然后构造一个局部仿射映射来更新当前点的位置。\n\n"
            "理解方式：如果一个点位于平坦且连续的表面上，它和邻域点的几何分布通常比较稳定，"
            "导向滤波会把它轻微拉回到更平滑的位置，从而减弱噪声；"
            "如果一个点位于边缘、尖角或局部结构变化明显的位置，局部协方差会反映出这种方向性，"
            "因此导向滤波会尽量沿着局部结构进行平滑，而不是像简单均值滤波那样直接把几何细节抹平。\n\n"
            "参数理解：搜索半径决定看多大的邻域，epsilon 控制平滑强度，迭代次数决定重复平滑多少轮。"
        )
        st.caption("提示：搜索半径过小时，很多点可能找不到足够邻域，导向滤波效果会变弱。")
        radius = st.number_input(
            "搜索半径",
            min_value=0.000001,
            max_value=1000.0,
            value=0.01,
            step=0.001,
            format=UI_FLOAT_FORMAT,
            key="filter_guided_radius",
        )
        st.caption("搜索半径：决定每个点参与滤波的邻域范围。半径越大，平滑范围越大；半径过小则可能邻域不足，滤波效果不明显。")
        epsilon = st.number_input(
            "正则项 epsilon",
            min_value=0.00000001,
            max_value=1000.0,
            value=0.1,
            step=0.001,
            format=UI_FLOAT_FORMAT,
            key="filter_guided_epsilon",
        )
        st.caption("正则项 epsilon：控制平滑强度。值越大，点越容易被拉向邻域均值；值过大可能导致点云塌缩到少数位置。")
        iterations = st.number_input(
            "迭代次数",
            min_value=1,
            max_value=1000,
            value=1,
            step=1,
            key="filter_guided_iterations",
        )
        st.caption("迭代次数：表示重复执行导向滤波的轮数。次数越多降噪越明显，但也更容易破坏表面点的均匀分布。")
        st.caption("多次过滤会进一步降低噪声，但可能导致点在表面上的分布变得不均匀。")
        if st.button("计算导向滤波", use_container_width=True, key="btn_filter_guided"):
            _run_process_preview(
                operation_name="导向滤波",
                operation_title="导向滤波",
                operation=lambda cloud: apply_guided_filter(
                    cloud,
                    radius=float(radius),
                    epsilon=float(epsilon),
                    iterations=int(iterations),
                ),
                workflow_op="apply_guided_filter",
                workflow_params={
                    "radius": float(radius),
                    "epsilon": float(epsilon),
                    "iterations": int(iterations),
                },
            )
        _render_process_preview_area(
            st.session_state.source_current,
            key_suffix="_filter_guided",
            apply_button_label="应用滤波结果到当前点云",
            apply_success_message="已将滤波结果应用到当前点云。",
            preview_caption="先检查滤波结果，确认后再决定是否更新当前点云。",
        )

    with mean_tab:
        st.caption("均值滤波会把每个点移动到其半径邻域的平均位置，用于平滑局部噪声。")
        st.info(
            "算法流程：先为每个点搜索半径邻域，再计算该邻域所有点坐标的均值，"
            "最后用这个均值位置更新当前点。\n\n"
            "理解方式：如果一个点位于局部噪声较大的区域，邻域均值通常会更稳定，"
            "因此均值滤波可以把离散抖动拉回到更平滑的位置；"
            "但如果半径过大，或者连续执行多次，边缘、尖角和细节也会被一起抹平，"
            "所以它更适合做基础平滑，而不是结构保持特别强的滤波。\n\n"
            "参数理解：搜索半径决定参与平均的邻域范围，半径越大，平滑效果越强，但细节损失也越明显。"
        )
        radius = st.number_input(
            "搜索半径",
            min_value=0.000001,
            max_value=1000.0,
            value=0.01,
            step=0.001,
            format=UI_FLOAT_FORMAT,
            key="filter_mean_radius",
        )
        st.caption("搜索半径：决定每个点参与均值计算的邻域范围。半径越大，平滑越强；半径过小则滤波效果不明显。")
        if st.button("计算均值滤波", use_container_width=True, key="btn_filter_mean"):
            _run_process_preview(
                operation_name="均值滤波",
                operation_title="均值滤波",
                operation=lambda cloud: apply_mean_filter(
                    cloud,
                    radius=float(radius),
                ),
                workflow_op="apply_mean_filter",
                workflow_params={
                    "radius": float(radius),
                },
            )
        _render_process_preview_area(
            st.session_state.source_current,
            key_suffix="_filter_mean",
            apply_button_label="应用滤波结果到当前点云",
            apply_success_message="已将滤波结果应用到当前点云。",
            preview_caption="先检查滤波结果，确认后再决定是否更新当前点云。",
        )

    with median_tab:
        st.caption("中值滤波会把每个点移动到其半径邻域的中值位置，对孤立噪声点通常更稳健。")
        st.info(
            "算法流程：先为每个点搜索半径邻域，再分别计算邻域内 x、y、z 坐标的中值，"
            "最后用这个中值位置更新当前点。\n\n"
            "理解方式：如果邻域里混入了少量偏离很大的噪声点，均值很容易被这些异常值拉偏；"
            "而中值对异常值更不敏感，所以通常比均值滤波更稳健。"
            "但如果半径过大，或者点云本身细节很薄，中值滤波同样会让边缘和细节变钝。\n\n"
            "参数理解：搜索半径决定参与中值计算的邻域范围，半径越大，平滑越明显，但细节损失也越大。"
        )
        radius = st.number_input(
            "搜索半径",
            min_value=0.000001,
            max_value=1000.0,
            value=0.01,
            step=0.001,
            format=UI_FLOAT_FORMAT,
            key="filter_median_radius",
        )
        st.caption("搜索半径：决定每个点参与中值计算的邻域范围。半径过小滤波作用弱，半径过大则可能抹平局部细节。")
        if st.button("计算中值滤波", use_container_width=True, key="btn_filter_median"):
            _run_process_preview(
                operation_name="中值滤波",
                operation_title="中值滤波",
                operation=lambda cloud: apply_median_filter(
                    cloud,
                    radius=float(radius),
                ),
                workflow_op="apply_median_filter",
                workflow_params={
                    "radius": float(radius),
                },
            )
        _render_process_preview_area(
            st.session_state.source_current,
            key_suffix="_filter_median",
            apply_button_label="应用滤波结果到当前点云",
            apply_success_message="已将滤波结果应用到当前点云。",
            preview_caption="先检查滤波结果，确认后再决定是否更新当前点云。",
        )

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
        if st.button("计算半径滤波", use_container_width=True, key="btn_filter_radius"):
            _run_process_preview(
                operation_name="半径滤波",
                operation_title="半径滤波",
                operation=lambda cloud: apply_radius_filter(
                    cloud,
                    nb_points=int(nb_points),
                    radius=float(radius),
                ),
                workflow_op="apply_radius_filter",
                workflow_params={
                    "nb_points": int(nb_points),
                    "radius": float(radius),
                },
            )
        _render_process_preview_area(
            st.session_state.source_current,
            key_suffix="_filter_radius",
            apply_button_label="应用滤波结果到当前点云",
            apply_success_message="已将滤波结果应用到当前点云。",
            preview_caption="先检查滤波结果，确认后再决定是否更新当前点云。",
        )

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
        if st.button("计算直通滤波", use_container_width=True, key="btn_filter_passthrough"):
            _run_process_preview(
                operation_name="直通滤波",
                operation_title="直通滤波",
                operation=lambda cloud: apply_pass_through_filter(
                    cloud,
                    axis=axis,
                    min_value=float(min_value),
                    max_value=float(max_value),
                ),
                workflow_op="apply_pass_through_filter",
                workflow_params={
                    "axis": str(axis),
                    "min_value": float(min_value),
                    "max_value": float(max_value),
                },
            )
        _render_process_preview_area(
            st.session_state.source_current,
            key_suffix="_filter_passthrough",
            apply_button_label="应用滤波结果到当前点云",
            apply_success_message="已将滤波结果应用到当前点云。",
            preview_caption="先检查滤波结果，确认后再决定是否更新当前点云。",
        )


def render_downsample_tab() -> None:
    st.subheader("下采样")
    st.caption("先计算下采样结果并预览，再选择是否应用到当前点云。")

    source_current = st.session_state.source_current
    if source_current is None:
        st.info("请先加载源点云。")
        return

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
        if st.button("计算体素下采样", use_container_width=True, key="btn_voxel_downsample"):
            _run_process_preview(
                operation_name="体素下采样",
                operation_title="体素下采样",
                operation=lambda cloud: apply_voxel_downsample(cloud, voxel_size=float(voxel_size)),
                workflow_op="apply_voxel_downsample",
                workflow_params={"voxel_size": float(voxel_size)},
            )
        _render_process_preview_area(
            st.session_state.source_current,
            key_suffix="_downsample_voxel",
            apply_button_label="应用下采样结果到当前点云",
            apply_success_message="已将下采样结果应用到当前点云。",
            preview_caption="先检查下采样结果，确认后再决定是否更新当前点云。",
        )

    with uniform_tab:
        every_k_points = st.number_input(
            "每 k 个点保留 1 个",
            min_value=1,
            max_value=1_000_000,
            value=5,
            key="downsample_uniform_every_k",
        )
        if st.button("计算均匀下采样", use_container_width=True, key="btn_uniform_downsample"):
            _run_process_preview(
                operation_name="均匀下采样",
                operation_title="均匀下采样",
                operation=lambda cloud: apply_uniform_downsample(
                    cloud,
                    every_k_points=int(every_k_points),
                ),
                workflow_op="apply_uniform_downsample",
                workflow_params={"every_k_points": int(every_k_points)},
            )
        _render_process_preview_area(
            st.session_state.source_current,
            key_suffix="_downsample_uniform",
            apply_button_label="应用下采样结果到当前点云",
            apply_success_message="已将下采样结果应用到当前点云。",
            preview_caption="先检查下采样结果，确认后再决定是否更新当前点云。",
        )

    with random_tab:
        ratio = st.number_input(
            "保留比例",
            min_value=0.000001,
            max_value=1.0,
            value=0.5,
            step=0.01,
            key="downsample_random_ratio",
        )
        if st.button("计算随机下采样", use_container_width=True, key="btn_random_downsample"):
            _run_process_preview(
                operation_name="随机下采样",
                operation_title="随机下采样",
                operation=lambda cloud: apply_random_downsample(
                    cloud,
                    sampling_ratio=float(ratio),
                ),
                workflow_op="apply_random_downsample",
                workflow_params={"sampling_ratio": float(ratio)},
            )
        _render_process_preview_area(
            st.session_state.source_current,
            key_suffix="_downsample_random",
            apply_button_label="应用下采样结果到当前点云",
            apply_success_message="已将下采样结果应用到当前点云。",
            preview_caption="先检查下采样结果，确认后再决定是否更新当前点云。",
        )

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
        if st.button("计算FPS下采样", use_container_width=True, key="btn_fps_downsample"):
            _run_process_preview(
                operation_name="FPS下采样",
                operation_title="FPS下采样",
                operation=lambda cloud: apply_farthest_point_downsample(
                    cloud,
                    sample_count=int(sample_count),
                    random_seed=int(random_seed),
                ),
                workflow_op="apply_farthest_point_downsample",
                workflow_params={
                    "sample_count": int(sample_count),
                    "random_seed": int(random_seed),
                },
            )
        _render_process_preview_area(
            st.session_state.source_current,
            key_suffix="_downsample_fps",
            apply_button_label="应用下采样结果到当前点云",
            apply_success_message="已将下采样结果应用到当前点云。",
            preview_caption="先检查下采样结果，确认后再决定是否更新当前点云。",
        )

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
        if st.button("计算曲率感知下采样", use_container_width=True, key="btn_curvature_downsample"):
            _run_process_preview(
                operation_name="曲率感知下采样",
                operation_title="曲率感知下采样",
                operation=lambda cloud: apply_curvature_aware_downsample(
                    cloud,
                    knn_num=int(knn_num),
                    angle_threshold_deg=float(angle_threshold_deg),
                    high_curvature_every_k=int(high_curvature_every_k),
                    low_curvature_every_k=int(low_curvature_every_k),
                ),
                workflow_op="apply_curvature_aware_downsample",
                workflow_params={
                    "knn_num": int(knn_num),
                    "angle_threshold_deg": float(angle_threshold_deg),
                    "high_curvature_every_k": int(high_curvature_every_k),
                    "low_curvature_every_k": int(low_curvature_every_k),
                },
            )
        _render_process_preview_area(
            st.session_state.source_current,
            key_suffix="_downsample_curvature",
            apply_button_label="应用下采样结果到当前点云",
            apply_success_message="已将下采样结果应用到当前点云。",
            preview_caption="先检查下采样结果，确认后再决定是否更新当前点云。",
        )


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
