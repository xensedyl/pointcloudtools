from __future__ import annotations

from typing import Any, Callable

import numpy as np
import open3d as o3d
import streamlit as st

from utils import (
    SUPPORTED_EXTENSIONS,
    apply_axis_aligned_crop,
    apply_pass_through_filter,
    apply_random_downsample,
    apply_radius_filter,
    apply_statistical_filter,
    apply_uniform_downsample,
    apply_voxel_downsample,
    build_plane_fit_figure,
    build_point_cloud_figure,
    build_registration_figure,
    build_sphere_fit_figure,
    clone_point_cloud,
    load_point_cloud_from_upload,
    point_cloud_to_bytes,
    run_dbscan_clustering,
    run_euclidean_clustering,
    run_fast_euclidean_clustering,
    run_kmeans_clustering,
    run_global_registration,
    run_icp_registration,
    run_plane_segmentation,
    run_surface_curvature,
    run_sphere_segmentation,
    segment_by_curvature_range,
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
        "source_cropped": None,
        "plane_inlier_cloud": None,
        "plane_outlier_cloud": None,
        "plane_model": None,
        "sphere_inlier_cloud": None,
        "sphere_outlier_cloud": None,
        "sphere_center": None,
        "sphere_radius": None,
        "curvature_values": None,
        "curvature_colored_cloud": None,
        "curvature_valid_ratio": None,
        "curvature_segmented_cloud": None,
        "curvature_selected_cloud": None,
        "curvature_selected_ratio": None,
        "target_cloud": None,
        "coarse_registration_result": None,
        "registration_result": None,
        "registered_source": None,
        "cluster_count": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _clear_analysis_state() -> None:
    st.session_state.source_clustered = None
    st.session_state.source_cluster_labels = None
    st.session_state.source_cropped = None
    st.session_state.plane_inlier_cloud = None
    st.session_state.plane_outlier_cloud = None
    st.session_state.plane_model = None
    st.session_state.sphere_inlier_cloud = None
    st.session_state.sphere_outlier_cloud = None
    st.session_state.sphere_center = None
    st.session_state.sphere_radius = None
    st.session_state.curvature_values = None
    st.session_state.curvature_colored_cloud = None
    st.session_state.curvature_valid_ratio = None
    st.session_state.curvature_segmented_cloud = None
    st.session_state.curvature_selected_cloud = None
    st.session_state.curvature_selected_ratio = None
    st.session_state.cluster_count = 0


def _clear_registration_state() -> None:
    st.session_state.coarse_registration_result = None
    st.session_state.registration_result = None
    st.session_state.registered_source = None


def _reset_processing_state() -> None:
    if st.session_state.source_original is not None:
        st.session_state.source_current = clone_point_cloud(st.session_state.source_original)
    _clear_analysis_state()
    _clear_registration_state()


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
    _clear_analysis_state()
    _clear_registration_state()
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
    _clear_registration_state()
    st.sidebar.success(f"已加载目标点云: {uploaded_file.name}")


def _apply_operation(
    operation_name: str,
    operation: Callable[[o3d.geometry.PointCloud], o3d.geometry.PointCloud],
) -> tuple[o3d.geometry.PointCloud, o3d.geometry.PointCloud] | None:
    source_current = st.session_state.source_current
    if source_current is None:
        st.warning("请先加载源点云。")
        return None

    before_cloud = clone_point_cloud(source_current)
    before_count = _point_count(before_cloud)

    try:
        processed_cloud = operation(clone_point_cloud(source_current))
    except ValueError as exc:
        st.error(f"{operation_name}失败: {exc}")
        return None

    st.session_state.source_current = processed_cloud
    _clear_analysis_state()
    _clear_registration_state()

    after_count = _point_count(processed_cloud)
    st.success(f"{operation_name}完成: {before_count:,} -> {after_count:,} 点")
    return before_cloud, processed_cloud


def _render_before_after(
    before_cloud: o3d.geometry.PointCloud,
    after_cloud: o3d.geometry.PointCloud,
    key_suffix: str = "",
) -> None:
    st.markdown("#### 处理结果对比")
    col_before, col_after = st.columns(2)

    with col_before:
        st.plotly_chart(
            build_point_cloud_figure(before_cloud, "处理前"),
            use_container_width=True,
            key=f"before{key_suffix}" if key_suffix else None,
        )

    with col_after:
        st.plotly_chart(
            build_point_cloud_figure(after_cloud, "处理后"),
            use_container_width=True,
            key=f"after{key_suffix}" if key_suffix else None,
        )


def _render_sidebar() -> None:
    st.sidebar.header("数据输入")

    allowed_types = [ext.lstrip(".") for ext in sorted(SUPPORTED_EXTENSIONS)]

    source_file = st.sidebar.file_uploader(
        "源点云",
        type=allowed_types,
        help="用于滤波、下采样、聚类、裁剪、拟合、配准（作为 Source）",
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
        display_cloud = st.session_state.source_current
        title = "当前处理结果"

        if st.session_state.source_clustered is not None:
            display_cloud = st.session_state.source_clustered
            title = "当前处理结果（聚类着色）"
        elif st.session_state.source_cropped is not None:
            display_cloud = st.session_state.source_cropped
            title = "当前处理结果（裁剪）"

        st.plotly_chart(
            build_point_cloud_figure(display_cloud, title),
            use_container_width=True,
        )


def _render_filter_tab() -> None:
    st.subheader("滤波 / 降噪")
    method = st.selectbox(
        "滤波方式",
        options=["统计滤波", "半径滤波", "PassThrough"],
        key="filter_method",
    )

    result_clouds: tuple[o3d.geometry.PointCloud, o3d.geometry.PointCloud] | None = None

    if method == "统计滤波":
        nb_neighbors = st.number_input("邻域点数量", min_value=2, max_value=256, value=20)
        std_ratio = st.number_input("标准差倍数", min_value=0.1, max_value=10.0, value=2.0, step=0.1)
        if st.button("应用统计滤波", use_container_width=True):
            result_clouds = _apply_operation(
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
            format="%.4f",
        )
        if st.button("应用半径滤波", use_container_width=True):
            result_clouds = _apply_operation(
                "半径滤波",
                lambda cloud: apply_radius_filter(
                    cloud,
                    nb_points=int(nb_points),
                    radius=float(radius),
                ),
            )

    else:
        axis = st.selectbox("过滤轴", options=["x", "y", "z"], index=2)
        min_value = st.number_input("最小值", value=-1.0, step=0.01, format="%.4f")
        max_value = st.number_input("最大值", value=1.0, step=0.01, format="%.4f")
        if st.button("应用PassThrough滤波", use_container_width=True):
            result_clouds = _apply_operation(
                "PassThrough滤波",
                lambda cloud: apply_pass_through_filter(
                    cloud,
                    axis=axis,
                    min_value=float(min_value),
                    max_value=float(max_value),
                ),
            )

    if result_clouds is not None:
        _render_before_after(*result_clouds)


def _render_downsample_tab() -> None:
    st.subheader("下采样")
    method = st.selectbox(
        "下采样方式",
        options=["体素下采样", "均匀下采样", "随机下采样"],
        key="downsample_method",
    )

    result_clouds: tuple[o3d.geometry.PointCloud, o3d.geometry.PointCloud] | None = None

    if method == "体素下采样":
        voxel_size = st.number_input(
            "体素尺寸",
            min_value=0.001,
            max_value=5.0,
            value=0.02,
            step=0.001,
            format="%.4f",
        )
        if st.button("应用体素下采样", use_container_width=True):
            result_clouds = _apply_operation(
                "体素下采样",
                lambda cloud: apply_voxel_downsample(cloud, voxel_size=float(voxel_size)),
            )

    elif method == "均匀下采样":
        every_k_points = st.number_input("每 k 个点保留 1 个", min_value=1, max_value=500, value=5)
        if st.button("应用均匀下采样", use_container_width=True):
            result_clouds = _apply_operation(
                "均匀下采样",
                lambda cloud: apply_uniform_downsample(cloud, every_k_points=int(every_k_points)),
            )

    else:
        ratio = st.number_input("保留比例", min_value=0.001, max_value=1.0, value=0.5, step=0.01)
        if st.button("应用随机下采样", use_container_width=True):
            result_clouds = _apply_operation(
                "随机下采样",
                lambda cloud: apply_random_downsample(cloud, sampling_ratio=float(ratio)),
            )

    if result_clouds is not None:
        _render_before_after(*result_clouds)


def _render_crop_tab() -> None:
    st.subheader("点云裁剪（Axis-Aligned Bounding Box）")

    source_current = st.session_state.source_current
    if source_current is None:
        st.info("请先加载源点云。")
        return

    points = np.asarray(source_current.points)
    xyz_min = points.min(axis=0)
    xyz_max = points.max(axis=0)

    st.caption(
        "拖动每个轴的范围滑块，实时预览裁剪框。"
        "确认后点击“应用裁剪”。"
    )

    cfg_col1, cfg_col2 = st.columns(2)
    with cfg_col1:
        slider_step = st.number_input(
            "滑条步进（step）",
            min_value=0.000001,
            max_value=1.0,
            value=0.0001,
            step=0.000001,
            format="%.6f",
            key="crop_slider_step",
        )
    with cfg_col2:
        slider_precision = st.number_input(
            "显示小数位（precision）",
            min_value=0,
            max_value=10,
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
        _render_before_after(source_current, preview_cloud, key_suffix="_crop_preview")

    if st.button("应用裁剪", use_container_width=True):
        result_clouds = _apply_operation(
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
        )
        if result_clouds is not None:
            st.session_state.source_cropped = clone_point_cloud(result_clouds[1])
            _render_before_after(*result_clouds, key_suffix="_crop_applied")


def _render_plane_fit_tab() -> None:
    st.subheader("拟合平面（RANSAC）")

    source_current = st.session_state.source_current
    if source_current is None:
        st.info("请先加载源点云。")
        return

    distance_threshold = st.number_input(
        "距离阈值",
        min_value=0.0001,
        max_value=1.0,
        value=0.01,
        step=0.0005,
        format="%.6f",
        key="plane_distance_threshold",
    )
    ransac_n = st.number_input("ransac_n", min_value=3, max_value=10, value=3)
    num_iterations = st.number_input(
        "迭代次数",
        min_value=10,
        max_value=200000,
        value=1000,
        step=10,
    )

    if st.button("运行平面拟合", use_container_width=True):
        try:
            result = run_plane_segmentation(
                source_current,
                distance_threshold=float(distance_threshold),
                ransac_n=int(ransac_n),
                num_iterations=int(num_iterations),
            )
        except ValueError as exc:
            st.error(f"平面拟合失败: {exc}")
        else:
            st.session_state.plane_model = result.plane_model
            st.session_state.plane_inlier_cloud = result.inlier_cloud
            st.session_state.plane_outlier_cloud = result.outlier_cloud

            a, b, c, d = result.plane_model.tolist()
            st.success(
                f"平面拟合完成: inlier_ratio={result.inlier_ratio * 100:.2f}% "
                f"| 模型: {a:.5f}x + {b:.5f}y + {c:.5f}z + {d:.5f} = 0"
            )

    inlier_cloud = st.session_state.plane_inlier_cloud
    plane_model = st.session_state.plane_model
    if inlier_cloud is not None and plane_model is not None:
        st.plotly_chart(
            build_plane_fit_figure(
                source_cloud=source_current,
                inlier_cloud=inlier_cloud,
                plane_model=np.asarray(plane_model, dtype=float),
                title="平面拟合结果（绿色点=平面内点，半透明面=拟合平面）",
            ),
            use_container_width=True,
        )


def _render_sphere_fit_tab() -> None:
    st.subheader("拟合球体（RANSAC）")

    source_current = st.session_state.source_current
    if source_current is None:
        st.info("请先加载源点云。")
        return

    distance_threshold = st.number_input(
        "球拟合距离阈值",
        min_value=0.0001,
        max_value=1.0,
        value=0.01,
        step=0.0005,
        format="%.6f",
        key="sphere_distance_threshold",
    )
    num_iterations = st.number_input(
        "球拟合迭代次数",
        min_value=10,
        max_value=500000,
        value=5000,
        step=50,
    )
    min_inliers = st.number_input("最小内点数", min_value=4, max_value=1000000, value=200)

    if st.button("运行球体拟合", use_container_width=True):
        try:
            result = run_sphere_segmentation(
                source_current,
                distance_threshold=float(distance_threshold),
                num_iterations=int(num_iterations),
                min_inliers=int(min_inliers),
            )
        except ValueError as exc:
            st.error(f"球体拟合失败: {exc}")
        else:
            st.session_state.sphere_center = result.center
            st.session_state.sphere_radius = result.radius
            st.session_state.sphere_inlier_cloud = result.inlier_cloud
            st.session_state.sphere_outlier_cloud = result.outlier_cloud

            cx, cy, cz = result.center.tolist()
            st.success(
                f"球体拟合完成: center=({cx:.5f}, {cy:.5f}, {cz:.5f}), "
                f"radius={result.radius:.5f}, inlier_ratio={result.inlier_ratio * 100:.2f}%"
            )

    inlier_cloud = st.session_state.sphere_inlier_cloud
    center = st.session_state.sphere_center
    radius = st.session_state.sphere_radius
    if inlier_cloud is not None and center is not None and radius is not None:
        st.plotly_chart(
            build_sphere_fit_figure(
                source_cloud=source_current,
                inlier_cloud=inlier_cloud,
                center=np.asarray(center, dtype=float),
                radius=float(radius),
                title="球体拟合结果（蓝色点=球内点，半透明壳=拟合球体）",
            ),
            use_container_width=True,
        )


def _render_curvature_tab() -> None:
    st.subheader("点云曲率")

    source_current = st.session_state.source_current
    if source_current is None:
        st.info("请先加载源点云。")
        return

    radius = st.number_input(
        "曲率搜索半径",
        min_value=0.00001,
        max_value=10.0,
        value=0.003,
        step=0.0001,
        format="%.6f",
        key="curvature_radius",
    )
    min_neighbors = st.number_input(
        "最小邻域点数",
        min_value=3,
        max_value=5000,
        value=6,
        step=1,
        key="curvature_min_neighbors",
    )

    if st.button("计算曲率", use_container_width=True):
        try:
            result = run_surface_curvature(
                source_current,
                radius=float(radius),
                min_neighbors=int(min_neighbors),
            )
        except ValueError as exc:
            st.error(f"曲率计算失败: {exc}")
        else:
            st.session_state.curvature_values = result.curvature
            st.session_state.curvature_colored_cloud = result.colored_cloud
            st.session_state.curvature_valid_ratio = result.valid_ratio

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

    if curvature_cloud is not None and curvature_values is not None:
        st.plotly_chart(
            build_point_cloud_figure(curvature_cloud, "曲率热力图（Jet）"),
            use_container_width=True,
        )

        valid_curvature = curvature_values[curvature_values > 0]
        if valid_curvature.size > 0:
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
                format="%.8e",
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
                        st.session_state.source_current = clone_point_cloud(seg_result.selected_cloud)
                        _clear_analysis_state()
                        _clear_registration_state()
                        st.success("已将曲率分割选中结果应用到当前点云。")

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


def _render_cluster_tab() -> None:
    st.subheader("聚类")

    source_current = st.session_state.source_current
    if source_current is None:
        st.info("请先加载源点云。")
        return

    method_map = {
        "DBSCAN(密度聚类)": "DBSCAN",
        "KMeans(K均值聚类)": "KMeans",
        "Euclidean(欧式聚类)": "Euclidean",
        "Fast Euclidean(快速欧式聚类)": "Fast Euclidean",
    }

    method = st.selectbox(
        "聚类算法",
        options=list(method_map.keys()),
        format_func=lambda x: x,
        key="cluster_method",
    )
    method_key = method_map[method]

    if method_key == "DBSCAN":
        st.caption(
            "密度聚类用法: 适合按密度自动分簇，能识别噪声点。"
            "先从较小的 eps 开始调参，簇碎可适当增大 eps；"
            "噪声过多可减小 min_points。"
        )
        eps = st.number_input(
            "邻域半径 eps（点与点的邻近距离阈值）",
            min_value=0.001,
            max_value=10.0,
            value=0.05,
            step=0.001,
            format="%.4f",
            help="半径越大，越容易把相邻区域合并为同一簇。",
        )
        min_points = st.number_input(
            "最小核心点邻域点数 min_points",
            min_value=1,
            max_value=1000,
            value=20,
            help="成为核心点所需的最少邻域点数，越大越严格。",
        )

        if st.button("运行 DBSCAN", use_container_width=True):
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
                    f"DBSCAN 完成: 识别 {num_clusters} 个簇, "
                    f"噪声点比例 {noise_ratio * 100:.2f}%"
                )
                st.success(summary)
    elif method_key == "KMeans":
        st.caption(
            "K均值聚类用法: 适合已知大致簇数量的场景，速度快。"
            "k 过小会欠分割，k 过大可能过分割。"
        )
        k = st.number_input(
            "聚类数 k（目标簇数量）",
            min_value=1,
            max_value=1000,
            value=3,
            help="需要预先指定簇数量。",
        )
        max_iterations = st.number_input(
            "最大迭代次数",
            min_value=1,
            max_value=500000,
            value=300,
            help="达到该次数后停止迭代。",
        )
        tolerance = st.number_input(
            "收敛阈值 tolerance（质心位移阈值）",
            min_value=1e-10,
            max_value=1.0,
            value=1e-5,
            step=1e-6,
            format="%.8f",
            help="质心最大位移小于该阈值时停止。",
        )
        random_seed = st.number_input(
            "随机种子",
            min_value=0,
            max_value=1000000000,
            value=42,
            help="用于初始化中心点，固定后结果可复现。",
        )

        if st.button("运行 KMeans", use_container_width=True):
            try:
                result = run_kmeans_clustering(
                    source_current,
                    k=int(k),
                    max_iterations=int(max_iterations),
                    tolerance=float(tolerance),
                    random_seed=int(random_seed),
                )
            except ValueError as exc:
                st.error(f"KMeans 聚类失败: {exc}")
            else:
                st.session_state.source_clustered = result.colored_cloud
                st.session_state.source_cluster_labels = result.labels
                st.session_state.cluster_count = result.num_clusters
                st.success(
                    f"KMeans 完成: 簇数={result.num_clusters}, "
                    f"迭代={result.n_iterations}, inertia={result.inertia:.6e}"
                )
                st.caption(
                    "质心坐标（前 5 个）:\n"
                    + np.array2string(
                        result.centroids[:5],
                        formatter={"float_kind": lambda x: f"{x: .6f}"},
                    )
                )
    elif method_key == "Euclidean":
        st.caption(
            "欧式聚类（半径连通）用法: 通过半径邻域连通扩展形成簇。"
            "适合几何上互相分离的目标，通常比 DBSCAN 更直观。"
        )
        tolerance = st.number_input(
            "聚类半径 tolerance（近邻搜索半径）",
            min_value=0.000001,
            max_value=10.0,
            value=0.05,
            step=0.0001,
            format="%.6f",
            help="两个点在该半径内则认为连通，半径越大簇越容易合并。",
        )
        min_cluster_size = st.number_input(
            "最小簇点数 min_cluster_size",
            min_value=1,
            max_value=1000000,
            value=20,
            help="小于该点数的连通域将被视为噪声。",
        )
        max_cluster_size = st.number_input(
            "最大簇点数 max_cluster_size",
            min_value=1,
            max_value=100000000,
            value=100000,
            help="大于该点数的连通域会被忽略，可用于排除大背景。",
        )

        if st.button("运行欧式聚类", use_container_width=True):
            try:
                result = run_euclidean_clustering(
                    source_current,
                    tolerance=float(tolerance),
                    min_cluster_size=int(min_cluster_size),
                    max_cluster_size=int(max_cluster_size),
                )
            except ValueError as exc:
                st.error(f"欧式聚类失败: {exc}")
            else:
                st.session_state.source_clustered = result.colored_cloud
                st.session_state.source_cluster_labels = result.labels
                st.session_state.cluster_count = result.num_clusters

                noise_ratio = float(np.mean(result.labels < 0)) if result.labels.size else 0.0
                st.success(
                    f"欧式聚类完成: 簇数={result.num_clusters}, "
                    f"噪声点比例={noise_ratio * 100:.2f}%"
                )

                if result.cluster_sizes.size:
                    sorted_sizes = np.sort(result.cluster_sizes)[::-1]
                    st.caption(
                        f"簇大小统计: min={int(sorted_sizes.min())}, "
                        f"max={int(sorted_sizes.max())}, "
                        f"mean={float(sorted_sizes.mean()):.2f}"
                    )
                    st.caption(
                        "前 10 个簇大小（降序）: "
                        + np.array2string(sorted_sizes[:10], separator=", ")
                    )
                else:
                    st.warning("未找到满足大小约束的簇，请调整半径或簇大小阈值。")
    elif method_key == "Fast Euclidean":
        st.caption(
            "快速欧式聚类（Hybrid近邻）用法: 与欧式聚类类似，但每次近邻搜索只取最多 max_n 个点。"
            "在大点云上通常更快，可通过 max_n 平衡速度与完整性。"
        )
        tolerance = st.number_input(
            "聚类半径 tolerance（近邻搜索半径）",
            min_value=0.000001,
            max_value=10.0,
            value=0.05,
            step=0.0001,
            format="%.6f",
            key="fast_euclidean_tolerance",
            help="半径越大，簇更容易合并。",
        )
        max_n = st.number_input(
            "邻域最大点数 max_n（单次近邻搜索上限）",
            min_value=1,
            max_value=20000,
            value=50,
            key="fast_euclidean_max_n",
            help="值越大越接近标准欧式聚类，值越小速度通常更快。",
        )
        min_cluster_size = st.number_input(
            "最小簇点数 min_cluster_size",
            min_value=1,
            max_value=1000000,
            value=20,
            key="fast_euclidean_min_cluster_size",
            help="小于该点数的连通域将被视为噪声。",
        )
        max_cluster_size = st.number_input(
            "最大簇点数 max_cluster_size",
            min_value=1,
            max_value=100000000,
            value=100000,
            key="fast_euclidean_max_cluster_size",
            help="大于该点数的连通域会被忽略。",
        )

        if st.button("运行快速欧式聚类", use_container_width=True):
            try:
                result = run_fast_euclidean_clustering(
                    source_current,
                    tolerance=float(tolerance),
                    max_n=int(max_n),
                    min_cluster_size=int(min_cluster_size),
                    max_cluster_size=int(max_cluster_size),
                )
            except ValueError as exc:
                st.error(f"快速欧式聚类失败: {exc}")
            else:
                st.session_state.source_clustered = result.colored_cloud
                st.session_state.source_cluster_labels = result.labels
                st.session_state.cluster_count = result.num_clusters

                noise_ratio = float(np.mean(result.labels < 0)) if result.labels.size else 0.0
                st.success(
                    f"快速欧式聚类完成: 簇数={result.num_clusters}, "
                    f"噪声点比例={noise_ratio * 100:.2f}%"
                )

                if result.cluster_sizes.size:
                    sorted_sizes = np.sort(result.cluster_sizes)[::-1]
                    st.caption(
                        f"簇大小统计: min={int(sorted_sizes.min())}, "
                        f"max={int(sorted_sizes.max())}, "
                        f"mean={float(sorted_sizes.mean()):.2f}"
                    )
                    st.caption(
                        "前 10 个簇大小（降序）: "
                        + np.array2string(sorted_sizes[:10], separator=", ")
                    )
                else:
                    st.warning(
                        "未找到满足大小约束的簇，请调整半径、max_n 或簇大小阈值。"
                    )

    if st.session_state.source_clustered is not None:
        st.plotly_chart(
            build_point_cloud_figure(st.session_state.source_clustered, "聚类结果（颜色=簇ID）"),
            use_container_width=True,
        )


def _render_registration_tab() -> None:
    st.subheader("配准（粗配准 + ICP 精配准）")

    source_current = st.session_state.source_current
    target_cloud = st.session_state.target_cloud

    if source_current is None:
        st.info("请先加载源点云。")
        return

    if target_cloud is None:
        st.info("请先加载目标点云，再执行配准。")
        return

    st.plotly_chart(
        build_registration_figure(source_current, target_cloud, "配准前（Source vs Target）"),
        use_container_width=True,
    )

    source_points = np.asarray(source_current.points)
    target_points = np.asarray(target_cloud.points)
    source_diag = float(np.linalg.norm(source_points.max(axis=0) - source_points.min(axis=0)))
    target_diag = float(np.linalg.norm(target_points.max(axis=0) - target_points.min(axis=0)))
    scene_scale = max(source_diag, target_diag, 1e-6)
    suggested_voxel = max(0.001, scene_scale * 0.02)
    suggested_corr = max(0.001, scene_scale * 0.05)

    if "coarse_voxel_size" not in st.session_state:
        st.session_state.coarse_voxel_size = float(suggested_voxel)
    if "icp_max_corr" not in st.session_state:
        st.session_state.icp_max_corr = float(suggested_corr)

    st.caption(
        f"场景尺度估计: {scene_scale:.6f} | "
        f"建议 voxel≈{suggested_voxel:.6f}, ICP 距离≈{suggested_corr:.6f}"
    )

    st.markdown("#### 1) 粗配准（FPFH + RANSAC）")
    coarse_voxel = st.number_input(
        "粗配准体素尺寸",
        min_value=0.001,
        max_value=2.0,
        value=float(st.session_state.coarse_voxel_size),
        step=0.0001,
        format="%.6f",
        key="coarse_voxel_size",
    )
    coarse_distance_factor = st.number_input(
        "距离阈值倍率",
        min_value=0.5,
        max_value=5.0,
        value=1.5,
        step=0.001,
        format="%.6f",
    )
    coarse_ransac_n = st.number_input("RANSAC 点数", min_value=3, max_value=6, value=4)
    coarse_iterations = st.number_input(
        "RANSAC 最大迭代",
        min_value=1000,
        max_value=50000000,
        value=200000,
        step=1000,
    )
    coarse_confidence = st.number_input(
        "RANSAC 置信度",
        min_value=0.1,
        max_value=1.0,
        value=0.999,
        step=0.0001,
        format="%.6f",
    )

    if st.button("运行粗配准", use_container_width=True):
        try:
            coarse_result = run_global_registration(
                source=source_current,
                target=target_cloud,
                voxel_size=float(coarse_voxel),
                distance_factor=float(coarse_distance_factor),
                ransac_n=int(coarse_ransac_n),
                max_iteration=int(coarse_iterations),
                confidence=float(coarse_confidence),
            )
        except ValueError as exc:
            st.error(f"粗配准失败: {exc}")
        else:
            st.session_state.coarse_registration_result = coarse_result
            st.success(
                f"粗配准完成: fitness={coarse_result.fitness:.4f}, "
                f"inlier_rmse={coarse_result.inlier_rmse:.6f}"
            )

    if st.button("运行完整配准（粗配准 + ICP）", use_container_width=True):
        try:
            coarse_result = run_global_registration(
                source=source_current,
                target=target_cloud,
                voxel_size=float(coarse_voxel),
                distance_factor=float(coarse_distance_factor),
                ransac_n=int(coarse_ransac_n),
                max_iteration=int(coarse_iterations),
                confidence=float(coarse_confidence),
            )
        except ValueError as exc:
            st.error(f"完整配准失败（粗配准阶段）: {exc}")
        else:
            st.session_state.coarse_registration_result = coarse_result
            st.success(
                f"粗配准完成: fitness={coarse_result.fitness:.4f}, "
                f"inlier_rmse={coarse_result.inlier_rmse:.6f}"
            )

            icp_method = st.session_state.get("icp_method", "point_to_point")
            icp_iter = int(st.session_state.get("icp_max_iter", 100))
            icp_corr = float(st.session_state.get("icp_max_corr", suggested_corr))

            try:
                icp_result = run_icp_registration(
                    source=source_current,
                    target=target_cloud,
                    max_correspondence_distance=icp_corr,
                    method=icp_method,
                    max_iteration=icp_iter,
                    initial_transform=coarse_result.transformation,
                )
            except ValueError as exc:
                st.error(f"完整配准失败（ICP 阶段）: {exc}")
            else:
                st.session_state.registration_result = icp_result
                st.session_state.registered_source = icp_result.transformed_source
                st.success(
                    f"完整配准完成: ICP fitness={icp_result.fitness:.4f}, "
                    f"inlier_rmse={icp_result.inlier_rmse:.6f}"
                )

    coarse_result = st.session_state.coarse_registration_result
    if coarse_result is not None:
        st.plotly_chart(
            build_registration_figure(
                coarse_result.transformed_source,
                target_cloud,
                "粗配准后（Coarse Source vs Target）",
            ),
            use_container_width=True,
        )
        st.code(
            np.array2string(
                coarse_result.transformation,
                formatter={"float_kind": lambda x: f"{x: .6f}"},
            ),
            language="text",
        )

    st.markdown("#### 2) ICP 精配准")
    method = st.selectbox(
        "ICP 方法",
        options=["point_to_point", "point_to_plane"],
        key="icp_method",
    )
    max_corr = st.number_input(
        "最大对应点距离",
        min_value=0.001,
        max_value=10.0,
        value=float(st.session_state.icp_max_corr),
        step=0.0001,
        format="%.6f",
        key="icp_max_corr",
    )
    max_iter = st.number_input(
        "最大迭代次数",
        min_value=1,
        max_value=2000000,
        value=1000,
        key="icp_max_iter",
    )
    use_coarse_as_init = st.checkbox("使用粗配准结果作为 ICP 初值", value=True)
    use_centroid_init = st.checkbox("无粗配准时使用质心平移初值", value=True)

    if st.button("运行 ICP 精配准", use_container_width=True):
        initial_transform: np.ndarray | None = None
        if use_coarse_as_init and coarse_result is not None:
            initial_transform = coarse_result.transformation
        elif use_centroid_init:
            source_center = np.asarray(source_current.get_center(), dtype=float)
            target_center = np.asarray(target_cloud.get_center(), dtype=float)
            initial_transform = np.eye(4)
            initial_transform[:3, 3] = target_center - source_center
            st.info("已使用质心平移作为 ICP 初始位姿。")

        try:
            result = run_icp_registration(
                source=source_current,
                target=target_cloud,
                max_correspondence_distance=float(max_corr),
                method=method,
                max_iteration=int(max_iter),
                initial_transform=initial_transform,
            )
        except ValueError as exc:
            st.error(f"ICP 配准失败: {exc}")
            return

        st.session_state.registration_result = result
        st.session_state.registered_source = result.transformed_source
        st.success(
            f"ICP 完成: fitness={result.fitness:.4f}, inlier_rmse={result.inlier_rmse:.6f}"
        )
        if result.fitness < 1e-4:
            st.warning(
                "ICP fitness 非常低，可能对应点不足。请增大“最大对应点距离”，"
                "或先运行粗配准后再 ICP。"
            )

    registration_result = st.session_state.registration_result
    registered_source = st.session_state.registered_source

    if registration_result is not None and registered_source is not None:
        st.plotly_chart(
            build_registration_figure(
                registered_source,
                target_cloud,
                "精配准后（Transformed Source vs Target）",
            ),
            use_container_width=True,
        )

        st.write("ICP 变换矩阵")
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
    st.caption(
        "滤波 / 下采样 / 裁剪 / 平面拟合 / 球体拟合 / 曲率 / 聚类 / 粗配准 + ICP"
    )

    _init_state()
    _render_sidebar()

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

    with tab_overview:
        _render_overview()

    with tab_filter:
        _render_filter_tab()

    with tab_downsample:
        _render_downsample_tab()

    with tab_crop:
        _render_crop_tab()

    with tab_plane:
        _render_plane_fit_tab()

    with tab_sphere:
        _render_sphere_fit_tab()

    with tab_curvature:
        _render_curvature_tab()

    with tab_cluster:
        _render_cluster_tab()

    with tab_registration:
        _render_registration_tab()

    with tab_export:
        _render_export_tab()


if __name__ == "__main__":
    main()
