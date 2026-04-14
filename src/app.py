from __future__ import annotations

from typing import Any, Callable

import numpy as np
import open3d as o3d
import streamlit as st

from utils import (
    SUPPORTED_EXTENSIONS,
    apply_pass_through_filter,
    apply_random_downsample,
    apply_radius_filter,
    apply_statistical_filter,
    apply_uniform_downsample,
    apply_voxel_downsample,
    build_point_cloud_figure,
    build_registration_figure,
    clone_point_cloud,
    load_point_cloud_from_upload,
    point_cloud_to_bytes,
    run_dbscan_clustering,
    run_icp_registration,
)


def _point_count(point_cloud: o3d.geometry.PointCloud | None) -> int:
    if point_cloud is None:
        return 0
    return int(np.asarray(point_cloud.points).shape[0])


def _init_state() -> None:
    defaults = {
        "source_name": None,
        "target_name": None,
        "source_original": None,
        "source_current": None,
        "source_clustered": None,
        "source_cluster_labels": None,
        "target_cloud": None,
        "registration_result": None,
        "registered_source": None,
        "cluster_count": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _reset_processing_state() -> None:
    if st.session_state.source_original is not None:
        st.session_state.source_current = clone_point_cloud(st.session_state.source_original)
    st.session_state.source_clustered = None
    st.session_state.source_cluster_labels = None
    st.session_state.registration_result = None
    st.session_state.registered_source = None
    st.session_state.cluster_count = 0


def _load_source(uploaded_file: Any | None) -> None:
    if uploaded_file is None:
        st.sidebar.warning("请先选择源点云文件。")
        return

    try:
        point_cloud = load_point_cloud_from_upload(uploaded_file.getvalue(), uploaded_file.name)
    except ValueError as exc:
        st.sidebar.error(str(exc))
        return

    st.session_state.source_name = uploaded_file.name
    st.session_state.source_original = clone_point_cloud(point_cloud)
    st.session_state.source_current = clone_point_cloud(point_cloud)
    st.session_state.source_clustered = None
    st.session_state.source_cluster_labels = None
    st.session_state.registration_result = None
    st.session_state.registered_source = None
    st.session_state.cluster_count = 0
    st.sidebar.success(f"已加载源点云: {uploaded_file.name}")


def _load_target(uploaded_file: Any | None) -> None:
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
    st.session_state.registration_result = None
    st.session_state.registered_source = None
    st.sidebar.success(f"已加载目标点云: {uploaded_file.name}")


def _apply_operation(
    operation_name: str,
    operation: Callable[[o3d.geometry.PointCloud], o3d.geometry.PointCloud],
) -> None:
    source_current = st.session_state.source_current
    if source_current is None:
        st.warning("请先加载源点云。")
        return

    before_count = _point_count(source_current)
    try:
        source_copy = clone_point_cloud(source_current)
        st.session_state.source_current = operation(source_copy)
        st.session_state.source_clustered = None
        st.session_state.source_cluster_labels = None
        st.session_state.registration_result = None
        st.session_state.registered_source = None
        st.session_state.cluster_count = 0
    except ValueError as exc:
        st.error(f"{operation_name}失败: {exc}")
        return

    after_count = _point_count(st.session_state.source_current)
    st.success(f"{operation_name}完成: {before_count:,} -> {after_count:,} 点")


def _render_sidebar() -> None:
    st.sidebar.header("数据输入")

    allowed_types = [ext.lstrip(".") for ext in sorted(SUPPORTED_EXTENSIONS)]

    source_file = st.sidebar.file_uploader(
        "源点云",
        type=allowed_types,
        help="用于滤波、下采样、聚类、配准（作为 Source）",
        key="uploader_source",
    )
    if st.sidebar.button("加载源点云", use_container_width=True):
        _load_source(source_file)

    target_file = st.sidebar.file_uploader(
        "目标点云（配准可选）",
        type=allowed_types,
        help="用于配准（作为 Target）",
        key="uploader_target",
    )
    if st.sidebar.button("加载目标点云", use_container_width=True):
        _load_target(target_file)

    st.sidebar.divider()

    if st.sidebar.button("重置到原始源点云", use_container_width=True):
        if st.session_state.source_original is None:
            st.sidebar.warning("没有可重置的数据。")
        else:
            _reset_processing_state()
            st.sidebar.success("已重置。")

    st.sidebar.divider()
    st.sidebar.subheader("当前状态")
    st.sidebar.write(f"源文件: {st.session_state.source_name or '-'}")
    st.sidebar.write(f"目标文件: {st.session_state.target_name or '-'}")
    st.sidebar.write(f"原始点数: {_point_count(st.session_state.source_original):,}")
    st.sidebar.write(f"当前点数: {_point_count(st.session_state.source_current):,}")
    st.sidebar.write(f"聚类数量: {st.session_state.cluster_count}")


def _render_overview() -> None:
    source_original = st.session_state.source_original
    source_current = st.session_state.source_current

    if source_current is None:
        st.info("请先在左侧加载源点云文件。")
        return

    metric_col1, metric_col2, metric_col3 = st.columns(3)
    metric_col1.metric("原始点数", f"{_point_count(source_original):,}")
    metric_col2.metric("当前点数", f"{_point_count(source_current):,}")
    target_count = _point_count(st.session_state.target_cloud)
    metric_col3.metric("目标点数", f"{target_count:,}")

    col1, col2 = st.columns(2)
    with col1:
        if source_original is not None:
            st.plotly_chart(
                build_point_cloud_figure(source_original, "源点云（原始）"),
                use_container_width=True,
            )

    with col2:
        display_cloud = (
            st.session_state.source_clustered
            if st.session_state.source_clustered is not None
            else source_current
        )
        title = "当前处理结果"
        if st.session_state.source_clustered is not None:
            title = "当前处理结果（聚类着色）"

        st.plotly_chart(
            build_point_cloud_figure(display_cloud, title),
            use_container_width=True,
        )


def _render_filter_tab() -> None:
    st.subheader("滤波")
    method = st.selectbox(
        "滤波方式",
        options=["统计滤波", "半径滤波", "PassThrough"],
        key="filter_method",
    )

    if method == "统计滤波":
        nb_neighbors = st.number_input("邻域点数量", min_value=2, max_value=256, value=20)
        std_ratio = st.number_input(
            "标准差倍数",
            min_value=0.1,
            max_value=10.0,
            value=2.0,
            step=0.1,
        )
        if st.button("应用统计滤波", use_container_width=True):
            _apply_operation(
                "统计滤波",
                lambda cloud: apply_statistical_filter(
                    cloud,
                    nb_neighbors=int(nb_neighbors),
                    std_ratio=float(std_ratio),
                ),
            )

    elif method == "半径滤波":
        nb_points = st.number_input("半径内最小点数", min_value=1, max_value=512, value=16)
        radius = st.number_input(
            "搜索半径",
            min_value=0.001,
            max_value=10.0,
            value=0.05,
            step=0.001,
        )
        if st.button("应用半径滤波", use_container_width=True):
            _apply_operation(
                "半径滤波",
                lambda cloud: apply_radius_filter(
                    cloud,
                    nb_points=int(nb_points),
                    radius=float(radius),
                ),
            )

    else:
        axis = st.selectbox("过滤轴", options=["x", "y", "z"], index=2)
        min_value = st.number_input("最小值", value=-1.0, step=0.01)
        max_value = st.number_input("最大值", value=1.0, step=0.01)
        if st.button("应用PassThrough滤波", use_container_width=True):
            _apply_operation(
                "PassThrough滤波",
                lambda cloud: apply_pass_through_filter(
                    cloud,
                    axis=axis,
                    min_value=float(min_value),
                    max_value=float(max_value),
                ),
            )


def _render_downsample_tab() -> None:
    st.subheader("下采样")
    method = st.selectbox(
        "下采样方式",
        options=["体素下采样", "均匀下采样", "随机下采样"],
        key="downsample_method",
    )

    if method == "体素下采样":
        voxel_size = st.number_input(
            "体素尺寸",
            min_value=0.001,
            max_value=5.0,
            value=0.02,
            step=0.001,
        )
        if st.button("应用体素下采样", use_container_width=True):
            _apply_operation(
                "体素下采样",
                lambda cloud: apply_voxel_downsample(cloud, voxel_size=float(voxel_size)),
            )

    elif method == "均匀下采样":
        every_k_points = st.number_input(
            "每 k 个点保留 1 个",
            min_value=1,
            max_value=500,
            value=5,
        )
        if st.button("应用均匀下采样", use_container_width=True):
            _apply_operation(
                "均匀下采样",
                lambda cloud: apply_uniform_downsample(cloud, every_k_points=int(every_k_points)),
            )

    else:
        ratio = st.number_input(
            "保留比例",
            min_value=0.001,
            max_value=1.0,
            value=0.5,
            step=0.01,
        )
        if st.button("应用随机下采样", use_container_width=True):
            _apply_operation(
                "随机下采样",
                lambda cloud: apply_random_downsample(cloud, sampling_ratio=float(ratio)),
            )


def _render_cluster_tab() -> None:
    st.subheader("聚类（DBSCAN）")

    eps = st.number_input(
        "邻域半径 eps",
        min_value=0.001,
        max_value=10.0,
        value=0.05,
        step=0.001,
    )
    min_points = st.number_input("最小簇点数", min_value=1, max_value=1000, value=20)

    if st.button("运行 DBSCAN", use_container_width=True):
        source_current = st.session_state.source_current
        if source_current is None:
            st.warning("请先加载源点云。")
        else:
            try:
                clustered, labels, num_clusters = run_dbscan_clustering(
                    source_current,
                    eps=float(eps),
                    min_points=int(min_points),
                )
            except ValueError as exc:
                st.error(f"聚类失败: {exc}")
            else:
                st.session_state.source_clustered = clustered
                st.session_state.source_cluster_labels = labels
                st.session_state.cluster_count = num_clusters
                noise_ratio = float(np.mean(labels < 0)) if labels.size else 0.0
                summary = (
                    f"聚类完成: 识别 {num_clusters} 个簇, "
                    f"噪声点比例 {noise_ratio * 100:.2f}%"
                )
                st.success(
                    summary
                )

    if st.session_state.source_clustered is not None:
        st.plotly_chart(
            build_point_cloud_figure(
                st.session_state.source_clustered,
                "聚类结果（颜色=簇ID）",
            ),
            use_container_width=True,
        )


def _render_registration_tab() -> None:
    st.subheader("配准（ICP）")

    source_current = st.session_state.source_current
    target_cloud = st.session_state.target_cloud

    if source_current is None:
        st.info("请先加载源点云。")
        return

    if target_cloud is None:
        st.info("请先加载目标点云，再执行配准。")
        return

    col_before, col_after = st.columns(2)
    with col_before:
        st.plotly_chart(
            build_registration_figure(
                source_current,
                target_cloud,
                "配准前（Source vs Target）",
            ),
            use_container_width=True,
        )

    method = st.selectbox("ICP 方法", options=["point_to_point", "point_to_plane"])
    max_corr = st.number_input(
        "最大对应点距离",
        min_value=0.001,
        max_value=10.0,
        value=0.05,
        step=0.001,
    )
    max_iter = st.number_input("最大迭代次数", min_value=1, max_value=5000, value=100)

    if st.button("运行 ICP 配准", use_container_width=True):
        try:
            result = run_icp_registration(
                source=source_current,
                target=target_cloud,
                max_correspondence_distance=float(max_corr),
                method=method,
                max_iteration=int(max_iter),
            )
        except ValueError as exc:
            st.error(f"配准失败: {exc}")
            return

        st.session_state.registration_result = result
        st.session_state.registered_source = result.transformed_source
        st.success(
            f"ICP 完成: fitness={result.fitness:.4f}, inlier_rmse={result.inlier_rmse:.6f}"
        )

    registration_result = st.session_state.registration_result
    registered_source = st.session_state.registered_source

    if registration_result is not None and registered_source is not None:
        with col_after:
            st.plotly_chart(
                build_registration_figure(
                    registered_source,
                    target_cloud,
                    "配准后（Transformed Source vs Target）",
                ),
                use_container_width=True,
            )

        st.write("变换矩阵")
        matrix_text = np.array2string(
            registration_result.transformation,
            formatter={"float_kind": lambda x: f"{x: .6f}"},
        )
        st.code(matrix_text, language="text")


def _render_export_tab() -> None:
    st.subheader("导出")

    source_current = st.session_state.source_current
    registered_source = st.session_state.registered_source

    export_format = st.selectbox("导出格式", options=["ply", "pcd", "xyz"], index=0)

    if source_current is not None:
        try:
            current_bytes = point_cloud_to_bytes(source_current, export_format)
        except ValueError as exc:
            st.error(f"当前点云导出失败: {exc}")
        else:
            st.download_button(
                label="下载当前处理点云",
                data=current_bytes,
                file_name=f"processed_source.{export_format}",
                mime="application/octet-stream",
                use_container_width=True,
            )

    if registered_source is not None:
        try:
            registered_bytes = point_cloud_to_bytes(registered_source, export_format)
        except ValueError as exc:
            st.error(f"配准结果导出失败: {exc}")
        else:
            st.download_button(
                label="下载配准后的 Source 点云",
                data=registered_bytes,
                file_name=f"registered_source.{export_format}",
                mime="application/octet-stream",
                use_container_width=True,
            )


def main() -> None:
    st.set_page_config(page_title="PointCloudTools", layout="wide")
    st.title("PointCloudTools · 点云处理 UI")
    st.caption("滤波 / 下采样 / 聚类 / ICP 配准")

    _init_state()
    _render_sidebar()

    tab_overview, tab_filter, tab_downsample, tab_cluster, tab_registration, tab_export = st.tabs(
        ["总览", "滤波", "下采样", "聚类", "配准", "导出"]
    )

    with tab_overview:
        _render_overview()

    with tab_filter:
        _render_filter_tab()

    with tab_downsample:
        _render_downsample_tab()

    with tab_cluster:
        _render_cluster_tab()

    with tab_registration:
        _render_registration_tab()

    with tab_export:
        _render_export_tab()


if __name__ == "__main__":
    main()
