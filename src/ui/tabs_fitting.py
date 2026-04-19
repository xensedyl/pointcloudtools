"""Point-cloud fitting tab."""
from __future__ import annotations

import numpy as np
import streamlit as st

from utils import (
    build_line_fit_figure,
    build_plane_fit_figure,
    build_point_cloud_figure,
    build_sphere_fit_figure,
    clone_point_cloud,
    run_line_segmentation,
    run_multi_plane_segmentation,
    run_plane_segmentation,
    run_sphere_segmentation,
)

from .config import UI_FLOAT_FORMAT
from .state import (
    clear_analysis_state,
    clear_registration_state,
    record_workflow_step,
)


def _apply_cloud_to_current(
    *,
    cloud,
    op: str,
    title: str,
    params: dict[str, int | float | str],
    success_message: str,
) -> None:
    st.session_state.source_current = clone_point_cloud(cloud)
    clear_analysis_state()
    clear_registration_state()
    record_workflow_step(
        category="source",
        op=op,
        title=title,
        params=params,
    )
    st.success(success_message)
    st.rerun()


def _render_plane_fit_module() -> None:
    source_current = st.session_state.source_current
    if source_current is None:
        st.info("请先加载源点云。")
        return

    st.caption("使用 RANSAC 拟合点云中的主平面，并区分平面内点与外点。")

    distance_threshold = st.number_input(
        "距离阈值",
        min_value=0.00000001,
        max_value=1000.0,
        value=0.01,
        step=0.0005,
        format=UI_FLOAT_FORMAT,
        key="plane_distance_threshold",
    )
    ransac_n = st.number_input("ransac_n", min_value=3, max_value=64, value=3)
    num_iterations = st.number_input(
        "迭代次数",
        min_value=10,
        max_value=200000000,
        value=1000,
        step=10,
    )

    if st.button("计算平面拟合", use_container_width=True, key="btn_run_plane_fit"):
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

        st.markdown("**更新当前点云**")
        if st.button("应用平面内点到当前点云", use_container_width=True, key="btn_apply_plane_fit"):
            _apply_cloud_to_current(
                cloud=inlier_cloud,
                op="run_plane_segmentation",
                title="平面拟合（更新为平面内点）",
                params={
                    "distance_threshold": float(distance_threshold),
                    "ransac_n": int(ransac_n),
                    "num_iterations": int(num_iterations),
                    "select": "inlier",
                },
                success_message="已将平面内点应用到当前点云。",
            )


def _render_multi_plane_fit_module() -> None:
    source_current = st.session_state.source_current
    if source_current is None:
        st.info("请先加载源点云。")
        return

    st.info(
        "算法流程：对当前点云反复执行 RANSAC 平面分割，每次提取一个平面后，"
        "把该平面的内点从剩余点云中移除，再继续在剩余点云里寻找下一个平面。"
        "当新平面的点数小于最小平面点数，或达到最大平面数量时停止。\n\n"
        "理解方式：这个方法适合场景里存在多个较大、较明显的平面结构，"
        "例如地面、墙面、桌面或箱体表面。距离阈值越大，越容易把附近点一起归入同一平面；"
        "最小平面点数越大，保留下来的平面越偏向大结构；最大平面数量决定最多提取多少个平面。"
    )

    method = st.selectbox(
        "分割算法",
        options=["open3d", "pyransac3d"],
        format_func=lambda x: "Open3D 内置 RANSAC" if x == "open3d" else "PyRANSAC3D 风格 RANSAC",
        key="multi_plane_method",
    )
    st.caption(
        "分割算法：Open3D 内置 RANSAC 直接调用 `segment_plane()`；"
        "PyRANSAC3D 风格 RANSAC 会先取出点坐标，再按 `Plane.fit(points, thresh, maxIteration)` 的思路计算平面和内点索引。"
    )

    distance_threshold = st.number_input(
        "距离阈值",
        min_value=0.00000001,
        max_value=1000.0,
        value=0.01,
        step=0.0005,
        format=UI_FLOAT_FORMAT,
        key="multi_plane_distance_threshold",
    )
    st.caption("距离阈值：点到拟合平面的距离小于该值时，会被视为该平面的内点。")

    ransac_n = st.number_input(
        "ransac_n",
        min_value=3,
        max_value=64,
        value=3,
        key="multi_plane_ransac_n",
    )
    st.caption("ransac_n：每次 RANSAC 随机采样时用于估计平面的点数。")

    num_iterations = st.number_input(
        "迭代次数",
        min_value=10,
        max_value=200000000,
        value=1000,
        step=10,
        key="multi_plane_num_iterations",
    )
    st.caption("迭代次数：每个平面拟合时 RANSAC 的最大随机采样次数。")

    min_plane_points = st.number_input(
        "最小平面点数",
        min_value=3,
        max_value=200000000,
        value=500,
        step=10,
        key="multi_plane_min_plane_points",
    )
    st.caption("最小平面点数：小于该点数的平面不会被保留，用于过滤零碎小平面。")

    max_planes = st.number_input(
        "最大平面数量",
        min_value=1,
        max_value=1000,
        value=5,
        step=1,
        key="multi_plane_max_planes",
    )
    st.caption("最大平面数量：最多连续提取多少个平面，避免分割过多。")

    random_seed = st.number_input(
        "随机种子",
        min_value=0,
        max_value=2147483647,
        value=42,
        key="multi_plane_random_seed",
    )
    st.caption("随机种子：控制多平面结果的随机着色，固定后颜色分配可复现。")

    if st.button("计算多个平面分割", use_container_width=True, key="btn_run_multi_plane_fit"):
        try:
            result = run_multi_plane_segmentation(
                source_current,
                distance_threshold=float(distance_threshold),
                ransac_n=int(ransac_n),
                num_iterations=int(num_iterations),
                min_plane_points=int(min_plane_points),
                max_planes=int(max_planes),
                random_seed=int(random_seed),
                method=str(method),
            )
        except ValueError as exc:
            st.error(f"多平面分割失败: {exc}")
        else:
            st.session_state.multi_plane_result_cloud = result.merged_plane_cloud
            st.session_state.multi_plane_remaining_cloud = result.remaining_cloud
            st.session_state.multi_plane_plane_models = [
                model.tolist() for model in result.plane_models
            ]
            st.session_state.multi_plane_plane_sizes = result.plane_sizes

            st.success(
                f"多平面分割完成: 算法={method}, 提取 {len(result.plane_clouds)} 个平面, "
                f"平面点数={result.extracted_point_count}, 剩余点数={result.remaining_point_count}"
            )

    result_cloud = st.session_state.multi_plane_result_cloud
    remaining_cloud = st.session_state.multi_plane_remaining_cloud
    plane_models = st.session_state.multi_plane_plane_models
    plane_sizes = st.session_state.multi_plane_plane_sizes
    if result_cloud is not None and remaining_cloud is not None and plane_models is not None:
        st.plotly_chart(
            build_point_cloud_figure(
                result_cloud,
                "多平面分割结果（不同颜色表示不同平面）",
            ),
            use_container_width=True,
        )
        st.plotly_chart(
            build_point_cloud_figure(
                remaining_cloud,
                "剩余非平面点云",
            ),
            use_container_width=True,
        )

        if plane_sizes is not None and len(plane_sizes) > 0:
            st.caption(
                "各平面点数: " + np.array2string(np.asarray(plane_sizes), separator=", ")
            )
            preview_count = min(5, len(plane_models))
            preview_models = np.asarray(plane_models[:preview_count], dtype=float)
            st.caption(
                "前几个平面模型 [a, b, c, d]:\n"
                + np.array2string(
                    preview_models,
                    formatter={"float_kind": lambda x: f"{x: .6f}"},
                )
            )

        st.markdown("**更新当前点云**")
        apply_target = st.radio(
            "选择要应用的结果",
            ["提取出的所有平面点", "剩余非平面点"],
            key="multi_plane_apply_target",
            horizontal=True,
        )

        if st.button(
            "应用多平面分割结果到当前点云",
            use_container_width=True,
            key="btn_apply_multi_plane_fit",
        ):
            select = "planes" if apply_target == "提取出的所有平面点" else "remaining"
            target_cloud = result_cloud if select == "planes" else remaining_cloud
            target_title = (
                "RANSAC 多平面分割（更新为所有平面点）"
                if select == "planes"
                else "RANSAC 多平面分割（更新为剩余非平面点）"
            )
            target_message = (
                "已将提取出的所有平面点应用到当前点云。"
                if select == "planes"
                else "已将剩余非平面点应用到当前点云。"
            )
            _apply_cloud_to_current(
                cloud=target_cloud,
                op="run_multi_plane_segmentation",
                title=target_title,
                params={
                    "method": str(method),
                    "distance_threshold": float(distance_threshold),
                    "ransac_n": int(ransac_n),
                    "num_iterations": int(num_iterations),
                    "min_plane_points": int(min_plane_points),
                    "max_planes": int(max_planes),
                    "random_seed": int(random_seed),
                    "select": select,
                },
                success_message=target_message,
            )


def _render_line_fit_module() -> None:
    source_current = st.session_state.source_current
    if source_current is None:
        st.info("请先加载源点云。")
        return

    st.info(
        "算法流程：每次随机选取两个点定义一条候选空间直线，计算所有点到该直线的距离，"
        "距离小于阈值的点视为内点。重复多次后，选择内点数最多的结果作为最佳直线，"
        "再用这些内点做一次方向精化。\n\n"
        "理解方式：如果点云中存在细长、近似共线的结构，例如杆件、边线、轨迹或骨架，"
        "这个方法可以把这条线从背景点里提取出来。距离阈值越大，越容易把附近散点一起纳入；"
        "最小内点数越大，结果越偏向较长、较稳定的线结构。"
    )

    distance_threshold = st.number_input(
        "直线距离阈值",
        min_value=0.00000001,
        max_value=1000.0,
        value=0.01,
        step=0.0005,
        format=UI_FLOAT_FORMAT,
        key="line_distance_threshold",
    )
    st.caption("直线距离阈值：点到候选直线的距离小于该值时，会被视为直线内点。")

    num_iterations = st.number_input(
        "直线迭代次数",
        min_value=10,
        max_value=200000000,
        value=1000,
        step=10,
        key="line_num_iterations",
    )
    st.caption("直线迭代次数：RANSAC 随机采样两点并评估候选直线的最大次数。")

    min_inliers = st.number_input(
        "最小直线内点数",
        min_value=2,
        max_value=200000000,
        value=50,
        step=1,
        key="line_min_inliers",
    )
    st.caption("最小直线内点数：小于该点数时，不认为当前点云中检测到了稳定直线。")

    random_seed = st.number_input(
        "直线随机种子",
        min_value=0,
        max_value=2147483647,
        value=42,
        key="line_random_seed",
    )
    st.caption("直线随机种子：控制随机采样两点的顺序，固定后结果可复现。")

    if st.button("计算空间直线拟合", use_container_width=True, key="btn_run_line_fit"):
        try:
            result = run_line_segmentation(
                source_current,
                distance_threshold=float(distance_threshold),
                num_iterations=int(num_iterations),
                min_inliers=int(min_inliers),
                random_seed=int(random_seed),
            )
        except ValueError as exc:
            st.error(f"空间直线拟合失败: {exc}")
        else:
            st.session_state.line_direction = result.direction
            st.session_state.line_point = result.point_on_line
            st.session_state.line_inlier_cloud = result.inlier_cloud
            st.session_state.line_outlier_cloud = result.outlier_cloud

            dx, dy, dz = result.direction.tolist()
            px, py, pz = result.point_on_line.tolist()
            st.success(
                f"空间直线拟合完成: direction=({dx:.5f}, {dy:.5f}, {dz:.5f}), "
                f"point=({px:.5f}, {py:.5f}, {pz:.5f}), inlier_ratio={result.inlier_ratio * 100:.2f}%"
            )

    inlier_cloud = st.session_state.line_inlier_cloud
    direction = st.session_state.line_direction
    point_on_line = st.session_state.line_point
    if inlier_cloud is not None and direction is not None and point_on_line is not None:
        st.plotly_chart(
            build_line_fit_figure(
                source_cloud=source_current,
                inlier_cloud=inlier_cloud,
                point_on_line=np.asarray(point_on_line, dtype=float),
                direction=np.asarray(direction, dtype=float),
                title="空间直线拟合结果（红色点=直线内点，橙色线=拟合直线）",
            ),
            use_container_width=True,
        )

        st.markdown("**更新当前点云**")
        if st.button("应用直线内点到当前点云", use_container_width=True, key="btn_apply_line_fit"):
            _apply_cloud_to_current(
                cloud=inlier_cloud,
                op="run_line_segmentation",
                title="空间直线拟合（更新为直线内点）",
                params={
                    "distance_threshold": float(distance_threshold),
                    "num_iterations": int(num_iterations),
                    "min_inliers": int(min_inliers),
                    "random_seed": int(random_seed),
                    "select": "inlier",
                },
                success_message="已将直线内点应用到当前点云。",
            )


def _render_sphere_fit_module() -> None:
    source_current = st.session_state.source_current
    if source_current is None:
        st.info("请先加载源点云。")
        return

    st.caption("使用 RANSAC 拟合点云中的球体，并区分球内点与外点。")

    distance_threshold = st.number_input(
        "球拟合距离阈值",
        min_value=0.00000001,
        max_value=1000.0,
        value=0.01,
        step=0.0005,
        format=UI_FLOAT_FORMAT,
        key="sphere_distance_threshold",
    )
    num_iterations = st.number_input(
        "球拟合迭代次数",
        min_value=10,
        max_value=200000000,
        value=5000,
        step=50,
    )
    min_inliers = st.number_input("最小内点数", min_value=4, max_value=200000000, value=200)

    if st.button("计算球体拟合", use_container_width=True, key="btn_run_sphere_fit"):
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

        st.markdown("**更新当前点云**")
        if st.button("应用球内点到当前点云", use_container_width=True, key="btn_apply_sphere_fit"):
            _apply_cloud_to_current(
                cloud=inlier_cloud,
                op="run_sphere_segmentation",
                title="球体拟合（更新为球内点）",
                params={
                    "distance_threshold": float(distance_threshold),
                    "num_iterations": int(num_iterations),
                    "min_inliers": int(min_inliers),
                    "select": "inlier",
                },
                success_message="已将球内点应用到当前点云。",
            )


def render_fitting_tab() -> None:
    st.subheader("点云拟合")

    plane_tab, multi_plane_tab, line_tab, sphere_tab = st.tabs(
        ["平面拟合", "多平面分割", "空间直线拟合", "球体拟合"]
    )

    with plane_tab:
        _render_plane_fit_module()

    with multi_plane_tab:
        _render_multi_plane_fit_module()

    with line_tab:
        _render_line_fit_module()

    with sphere_tab:
        _render_sphere_fit_module()


def render_plane_fit_tab() -> None:
    render_fitting_tab()


def render_sphere_fit_tab() -> None:
    render_fitting_tab()
