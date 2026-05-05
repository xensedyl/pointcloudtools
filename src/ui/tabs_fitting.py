"""Point-cloud fitting tab."""
from __future__ import annotations

import numpy as np
import open3d as o3d
import streamlit as st

from utils import (
    build_circle3d_fit_figure,
    build_line_fit_figure,
    build_plane_bounding_boxes_figure,
    build_plane_fit_figure,
    build_point_cloud_figure,
    build_quadric_surface_fit_figure,
    build_sphere_fit_figure,
    clone_point_cloud,
    point_clouds_to_zip_bytes,
    run_circle3d_indirect_adjustment,
    run_circle3d_least_squares,
    run_circle3d_nonlinear_least_squares,
    run_circle3d_ransac,
    run_line_segmentation,
    run_line_least_squares_svd,
    run_line_least_squares_z_parameter,
    run_multi_line_segmentation,
    run_multi_plane_segmentation,
    run_plane_least_squares_pca,
    run_plane_least_squares_svd,
    run_plane_segmentation,
    run_quadric_surface_fitting,
    run_region_growing_segmentation,
    run_sphere_least_squares,
    run_sphere_nonlinear_least_squares,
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


def _build_selected_region_cloud(source_cloud, labels: np.ndarray, selected_regions: list[int]):
    if not selected_regions:
        return None, np.array([], dtype=np.int32)

    selected_labels = np.asarray(selected_regions, dtype=np.int32) - 1
    selected_mask = np.isin(np.asarray(labels, dtype=np.int32), selected_labels)
    selected_indices = np.flatnonzero(selected_mask).astype(np.int32)
    if selected_indices.size == 0:
        return None, selected_indices

    return source_cloud.select_by_index(selected_indices.tolist()), selected_indices


def _line_set_from_box(box, color: tuple[float, float, float]) -> o3d.geometry.LineSet:
    if isinstance(box, o3d.geometry.OrientedBoundingBox):
        line_set = o3d.geometry.LineSet.create_from_oriented_bounding_box(box)
    else:
        line_set = o3d.geometry.LineSet.create_from_axis_aligned_bounding_box(box)
    line_set.paint_uniform_color(color)
    return line_set


def _render_plane_fit_module() -> None:
    source_current = st.session_state.source_current
    if source_current is None:
        st.info("请先加载源点云。")
        return

    method = st.selectbox(
        "平面拟合方法",
        options=["ransac", "pyransac3d", "pca_lsq", "svd_lsq"],
        format_func=lambda x: (
            "Open3D 内置 RANSAC 平面分割"
            if x == "ransac"
            else (
                "PyRANSAC3D RANSAC 平面分割"
                if x == "pyransac3d"
                else ("PCA 最小二乘平面拟合" if x == "pca_lsq" else "SVD 最小二乘平面拟合")
            )
        ),
        key="plane_fit_method",
    )
    st.caption(
        "Open3D RANSAC 调用 `segment_plane()`；PyRANSAC3D RANSAC 调用 `Plane.fit(points, thresh, maxIteration)`；"
        "PCA/SVD 最小二乘适合单主平面且噪声较小场景。"
    )

    distance_threshold = st.number_input(
        "距离阈值",
        min_value=0.00000001,
        max_value=1000.0,
        value=0.01,
        step=0.0005,
        format=UI_FLOAT_FORMAT,
        key="plane_distance_threshold",
    )
    if method in {"ransac", "pyransac3d"}:
        if method == "ransac":
            ransac_n = st.number_input("ransac_n", min_value=3, max_value=64, value=3)
            st.caption("ransac_n：Open3D 每次随机采样用于估计平面的点数。PyRANSAC3D 平面拟合固定按三点采样，不需要该参数。")
        else:
            ransac_n = 3
        num_iterations = st.number_input(
            "迭代次数",
            min_value=1,
            max_value=200000000,
            value=1000,
            step=10,
        )
        random_seed = st.number_input(
            "随机种子",
            min_value=0,
            max_value=2147483647,
            value=42,
            key="plane_random_seed",
        )
        st.caption("随机种子：用于 PyRANSAC3D 平面拟合的随机采样复现；Open3D 内置 RANSAC 不保证完全受该参数控制。")
    else:
        ransac_n = 3
        num_iterations = 0
        random_seed = 42

    if st.button("计算平面拟合", use_container_width=True, key="btn_run_plane_fit"):
        try:
            if method in {"ransac", "pyransac3d"}:
                result = run_plane_segmentation(
                    source_current,
                    distance_threshold=float(distance_threshold),
                    ransac_n=int(ransac_n),
                    num_iterations=int(num_iterations),
                    method="pyransac3d" if method == "pyransac3d" else "open3d",
                    random_seed=int(random_seed),
                )
            elif method == "pca_lsq":
                result = run_plane_least_squares_pca(
                    source_current,
                    distance_threshold=float(distance_threshold),
                )
            else:
                result = run_plane_least_squares_svd(
                    source_current,
                    distance_threshold=float(distance_threshold),
                )
        except ValueError as exc:
            st.error(f"平面拟合失败: {exc}")
        else:
            st.session_state.plane_model = result.plane_model
            st.session_state.plane_inlier_cloud = result.inlier_cloud
            st.session_state.plane_outlier_cloud = result.outlier_cloud
            st.session_state.plane_show_bounding_boxes = False

            a, b, c, d = result.plane_model.tolist()
            method_name = (
                "Open3D RANSAC"
                if method == "ransac"
                else (
                    "PyRANSAC3D RANSAC"
                    if method == "pyransac3d"
                    else ("PCA最小二乘" if method == "pca_lsq" else "SVD最小二乘")
                )
            )
            st.success(
                f"平面拟合完成 ({method_name}): "
                f"inlier_ratio={result.inlier_ratio * 100:.2f}% "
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

        if st.button(
            "显示/隐藏平面点云 AABB/OBB 包围盒",
            use_container_width=True,
            key="btn_toggle_plane_bounding_boxes",
        ):
            st.session_state.plane_show_bounding_boxes = not bool(
                st.session_state.get("plane_show_bounding_boxes", False)
            )
            st.rerun()

        if st.session_state.get("plane_show_bounding_boxes", False):
            try:
                plane_aabb = inlier_cloud.get_axis_aligned_bounding_box()
                plane_obb = inlier_cloud.get_oriented_bounding_box(robust=True)
                plane_aabb_line_set = _line_set_from_box(plane_aabb, (0.0, 1.0, 0.0))
                plane_obb_line_set = _line_set_from_box(plane_obb, (0.0, 0.0, 1.0))
                st.plotly_chart(
                    build_plane_bounding_boxes_figure(
                        source_cloud=source_current,
                        plane_cloud=inlier_cloud,
                        aabb_line_set=plane_aabb_line_set,
                        obb_line_set=plane_obb_line_set,
                        title="平面内点包围盒（红色=平面点，绿色=AABB，蓝色=OBB）",
                    ),
                    use_container_width=True,
                )
                st.caption(
                    "AABB 中心: "
                    + np.array2string(np.asarray(plane_aabb.get_center()), precision=6, separator=", ")
                    + " | OBB 中心: "
                    + np.array2string(np.asarray(plane_obb.get_center()), precision=6, separator=", ")
                )
            except RuntimeError as exc:
                st.warning(f"平面包围盒计算失败: {exc}")

        st.markdown("**更新当前点云**")
        if st.button("应用平面内点到当前点云", use_container_width=True, key="btn_apply_plane_fit"):
            _apply_cloud_to_current(
                cloud=inlier_cloud,
                op=(
                    "run_plane_segmentation"
                    if method == "ransac"
                    else ("run_plane_least_squares_pca" if method == "pca_lsq" else "run_plane_least_squares_svd")
                ),
                title=(
                    "平面拟合（RANSAC，更新为平面内点）"
                    if method == "ransac"
                    else (
                        "平面拟合（PCA最小二乘，更新为平面内点）"
                        if method == "pca_lsq"
                        else "平面拟合（SVD最小二乘，更新为平面内点）"
                    )
                ),
                params={
                    "method": str(method),
                    "distance_threshold": float(distance_threshold),
                    "ransac_n": int(ransac_n),
                    "num_iterations": int(num_iterations),
                    "random_seed": int(random_seed),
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
        "算法流程：对当前点云反复拟合并提取平面，每次提取一个平面后，"
        "把该平面的内点从剩余点云中移除，再继续在剩余点云里寻找下一个平面。"
        "当新平面的点数小于最小平面点数，或达到最大平面数量时停止。\n\n"
        "理解方式：Open3D/PyRANSAC3D 使用 RANSAC，更适合有离群点的场景；"
        "PCA/SVD 会先用局部邻域生成候选平面，再按距离阈值统计全局内点并用最小二乘精化，"
        "更适合噪声较小、局部平面结构清晰的场景。"
        "这个功能适合场景里存在多个较大、较明显的平面结构，"
        "例如地面、墙面、桌面或箱体表面。距离阈值越大，越容易把附近点一起归入同一平面；"
        "最小平面点数越大，保留下来的平面越偏向大结构；最大平面数量决定最多提取多少个平面。"
    )

    multi_plane_method_labels = {
        "open3d": "Open3D 内置 RANSAC",
        "pyransac3d": "PyRANSAC3D 风格 RANSAC",
        "pca_lsq": "PCA 最小二乘多平面拟合",
        "svd_lsq": "SVD 最小二乘多平面拟合",
    }
    method = st.selectbox(
        "分割算法",
        options=list(multi_plane_method_labels.keys()),
        format_func=lambda x: multi_plane_method_labels.get(str(x), str(x)),
        key="multi_plane_method",
    )
    st.caption(
        "分割算法：Open3D 内置 RANSAC 直接调用 `segment_plane()`；"
        "PyRANSAC3D 风格 RANSAC 会先取出点坐标，再按 `Plane.fit(points, thresh, maxIteration)` 的思路计算平面和内点索引；"
        "PCA/SVD 会随机选取多个种子点，用种子点邻域做局部最小二乘候选平面，再按距离阈值提取内点。"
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

    if method in {"open3d", "pyransac3d"}:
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
        lsq_candidate_neighbors = 30
    else:
        ransac_n = 3
        num_iterations = st.number_input(
            "候选次数",
            min_value=1,
            max_value=200000000,
            value=200,
            step=10,
            key="multi_plane_lsq_candidate_count",
        )
        st.caption("候选次数：随机选择多少个种子点生成局部候选平面；数值越大越稳定，但计算越慢。")

        lsq_candidate_neighbors = st.number_input(
            "局部邻域点数",
            min_value=3,
            max_value=10000,
            value=30,
            step=1,
            key="multi_plane_lsq_candidate_neighbors",
        )
        st.caption("局部邻域点数：每个种子点附近用于 PCA/SVD 拟合候选平面的 K 近邻数量；平面较稀疏时可适当增大。")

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
                lsq_candidate_neighbors=int(lsq_candidate_neighbors),
            )
        except ValueError as exc:
            st.error(f"多平面分割失败: {exc}")
        else:
            st.session_state.multi_plane_result_cloud = result.merged_plane_cloud
            st.session_state.multi_plane_remaining_cloud = result.remaining_cloud
            st.session_state.multi_plane_plane_clouds = result.plane_clouds
            st.session_state.multi_plane_plane_indices = result.plane_indices
            st.session_state.multi_plane_plane_models = [
                model.tolist() for model in result.plane_models
            ]
            st.session_state.multi_plane_plane_sizes = result.plane_sizes

            st.success(
                f"多平面分割完成: 算法={multi_plane_method_labels.get(str(method), str(method))}, "
                f"提取 {len(result.plane_clouds)} 个平面, "
                f"平面点数={result.extracted_point_count}, 剩余点数={result.remaining_point_count}"
            )

    result_cloud = st.session_state.multi_plane_result_cloud
    remaining_cloud = st.session_state.multi_plane_remaining_cloud
    plane_clouds = st.session_state.multi_plane_plane_clouds
    plane_indices = st.session_state.multi_plane_plane_indices
    plane_models = st.session_state.multi_plane_plane_models
    plane_sizes = st.session_state.multi_plane_plane_sizes
    if (
        result_cloud is not None
        and remaining_cloud is not None
        and plane_clouds is not None
        and plane_indices is not None
        and plane_models is not None
    ):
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

            plane_options = [int(i) for i in range(1, len(plane_clouds) + 1)]
            current_selected_planes = st.session_state.get("multi_plane_selected_planes")
            if not isinstance(current_selected_planes, list):
                st.session_state.multi_plane_selected_planes = plane_options[:1]

            select_all_col, clear_col = st.columns(2)
            with select_all_col:
                if st.button("全选平面", use_container_width=True, key="btn_multi_plane_select_all"):
                    st.session_state.multi_plane_selected_planes = plane_options
                    st.rerun()
            with clear_col:
                if st.button("清空选择", use_container_width=True, key="btn_multi_plane_clear_selection"):
                    st.session_state.multi_plane_selected_planes = []
                    st.rerun()

            selected_planes = st.multiselect(
                "选择要显示或应用的平面",
                options=plane_options,
                key="multi_plane_selected_planes",
                help="平面编号从 1 开始，可多选。",
            )

            if selected_planes:
                selected_idx_arrays = [
                    np.asarray(plane_indices[int(pid) - 1], dtype=np.int32) for pid in selected_planes
                ]
                if selected_idx_arrays:
                    selected_indices = np.unique(np.concatenate(selected_idx_arrays)).astype(np.int32)
                else:
                    selected_indices = np.empty((0,), dtype=np.int32)
                if selected_indices.size > 0:
                    selected_preview_cloud = source_current.select_by_index(selected_indices.tolist())
                    st.plotly_chart(
                        build_point_cloud_figure(
                            selected_preview_cloud,
                            "所选平面点云预览（原始颜色）",
                        ),
                        use_container_width=True,
                    )
                    st.caption(
                        "已选平面: "
                        + ", ".join([str(pid) for pid in selected_planes])
                        + f" | 点数={int(selected_indices.size)}"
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
            if select == "planes":
                stacked_plane_indices = [np.asarray(idx, dtype=np.int32) for idx in plane_indices]
                if stacked_plane_indices:
                    selected_indices = np.unique(np.concatenate(stacked_plane_indices)).astype(np.int32)
                else:
                    selected_indices = np.empty((0,), dtype=np.int32)
                if selected_indices.size == 0:
                    st.warning("没有可应用的平面点。")
                    return
                target_cloud = source_current.select_by_index(selected_indices.tolist())
            else:
                target_cloud = remaining_cloud
            target_title = (
                "多平面分割（更新为所有平面点）"
                if select == "planes"
                else "多平面分割（更新为剩余非平面点）"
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
                    "lsq_candidate_neighbors": int(lsq_candidate_neighbors),
                    "select": select,
                },
                success_message=target_message,
            )

        if st.button(
            "应用所选平面到当前点云",
            use_container_width=True,
            key="btn_apply_selected_multi_plane_fit",
        ):
            selected_planes = st.session_state.get("multi_plane_selected_planes", [])
            if not isinstance(selected_planes, list) or len(selected_planes) == 0:
                st.warning("请先选择至少一个平面。")
            else:
                valid_plane_indices = [
                    int(plane_id) - 1
                    for plane_id in selected_planes
                    if 1 <= int(plane_id) <= len(plane_clouds)
                ]
                if not valid_plane_indices:
                    st.warning("所选平面编号无效。")
                else:
                    selected_idx_arrays = [
                        np.asarray(plane_indices[idx], dtype=np.int32) for idx in valid_plane_indices
                    ]
                    if not selected_idx_arrays:
                        st.warning("所选平面没有有效点。")
                    else:
                        selected_indices = np.unique(np.concatenate(selected_idx_arrays)).astype(np.int32)
                        if selected_indices.size == 0:
                            st.warning("所选平面没有有效点。")
                            return
                        selected_cloud = source_current.select_by_index(selected_indices.tolist())
                        _apply_cloud_to_current(
                            cloud=selected_cloud,
                            op="run_multi_plane_segmentation_select_planes",
                            title="多平面分割（更新为所选平面）",
                            params={
                                "method": str(method),
                                "distance_threshold": float(distance_threshold),
                                "ransac_n": int(ransac_n),
                                "num_iterations": int(num_iterations),
                                "min_plane_points": int(min_plane_points),
                                "max_planes": int(max_planes),
                                "random_seed": int(random_seed),
                                "lsq_candidate_neighbors": int(lsq_candidate_neighbors),
                                "selected_planes": [int(pid) for pid in selected_planes],
                            },
                            success_message="已将所选平面应用到当前点云。",
                        )


def _render_line_fit_module() -> None:
    source_current = st.session_state.source_current
    if source_current is None:
        st.info("请先加载源点云。")
        return

    st.info(
        "算法流程：RANSAC 会随机选取两点生成候选直线，并选择内点最多的结果；"
        "SVD 最小二乘会先计算点云质心，再用去质心坐标的最大主方向作为直线方向；"
        "z 参数方程最小二乘会拟合 x=a*z+b、y=c*z+d，再转换为空间直线。\n\n"
        "理解方式：RANSAC 更适合存在离群点的线结构提取；"
        "SVD 最小二乘适合整片点云本身就是一条细长结构的场景；"
        "z 参数方程方法要求直线在 z 方向有明显变化，不适合接近水平且 z 基本不变的直线。"
        "距离阈值越大，越容易把附近散点一起纳入；最小内点数越大，结果越偏向较长、较稳定的线结构。"
    )

    line_method_labels = {
        "ransac": "RANSAC 空间直线拟合",
        "svd_lsq": "SVD 最小二乘空间直线",
        "z_param_lsq": "z 参数方程最小二乘空间直线",
    }
    method = st.selectbox(
        "空间直线拟合方法",
        options=list(line_method_labels.keys()),
        format_func=lambda x: line_method_labels.get(str(x), str(x)),
        key="line_fit_method",
    )
    st.caption(
        "方法说明：SVD 最小二乘对应示例方法一；z 参数方程最小二乘对应示例方法二。"
        "最小二乘会使用全部点拟合整体直线，离群点较多时建议使用 RANSAC。"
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

    if method == "ransac":
        num_iterations = st.number_input(
            "直线迭代次数",
            min_value=10,
            max_value=200000000,
            value=1000,
            step=10,
            key="line_num_iterations",
        )
        st.caption("直线迭代次数：RANSAC 随机采样两点并评估候选直线的最大次数。")
    else:
        num_iterations = 0
        st.caption("最小二乘方法不使用随机迭代次数，会直接基于全部点估计整体直线。")

    min_inliers = st.number_input(
        "最小直线内点数",
        min_value=2,
        max_value=200000000,
        value=50,
        step=1,
        key="line_min_inliers",
    )
    st.caption("最小直线内点数：小于该点数时，不认为当前点云中检测到了稳定直线。")

    if method == "ransac":
        random_seed = st.number_input(
            "直线随机种子",
            min_value=0,
            max_value=2147483647,
            value=42,
            key="line_random_seed",
        )
        st.caption("直线随机种子：控制随机采样两点的顺序，固定后结果可复现。")
    else:
        random_seed = 42

    if st.button("计算空间直线拟合", use_container_width=True, key="btn_run_line_fit"):
        try:
            if method == "ransac":
                result = run_line_segmentation(
                    source_current,
                    distance_threshold=float(distance_threshold),
                    num_iterations=int(num_iterations),
                    min_inliers=int(min_inliers),
                    random_seed=int(random_seed),
                )
            elif method == "svd_lsq":
                result = run_line_least_squares_svd(
                    source_current,
                    distance_threshold=float(distance_threshold),
                    min_inliers=int(min_inliers),
                )
            else:
                result = run_line_least_squares_z_parameter(
                    source_current,
                    distance_threshold=float(distance_threshold),
                    min_inliers=int(min_inliers),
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
                f"空间直线拟合完成 ({line_method_labels.get(str(method), str(method))}): "
                f"direction=({dx:.5f}, {dy:.5f}, {dz:.5f}), "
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
                op=(
                    "run_line_segmentation"
                    if method == "ransac"
                    else (
                        "run_line_least_squares_svd"
                        if method == "svd_lsq"
                        else "run_line_least_squares_z_parameter"
                    )
                ),
                title="空间直线拟合（更新为直线内点）",
                params={
                    "method": str(method),
                    "distance_threshold": float(distance_threshold),
                    "num_iterations": int(num_iterations),
                    "min_inliers": int(min_inliers),
                    "random_seed": int(random_seed),
                    "select": "inlier",
                },
                success_message="已将直线内点应用到当前点云。",
            )


def _render_multi_line_fit_module() -> None:
    source_current = st.session_state.source_current
    if source_current is None:
        st.info("请先加载源点云。")
        return

    st.info(
        "算法流程：对当前点云反复执行空间直线拟合。每次找到一条直线后，"
        "把这条直线的内点从剩余点云中移除，再继续在剩余点云里寻找下一条直线。\n\n"
        "理解方式：这个功能适合点云中存在多条明显线状结构的场景，例如管线、边缘线、杆状物或线框结构。"
        "距离阈值越大，越容易把直线附近的散点归入同一条直线；最小直线点数越大，保留下来的直线越偏向长而稳定的结构；"
        "最大直线数用于限制最多提取多少条直线，避免过度分割。"
    )

    method_labels = {
        "pyransac3d": "PyRANSAC3D 风格 RANSAC",
        "numpy": "NumPy RANSAC",
        "svd_lsq": "SVD 最小二乘多直线分割",
    }
    method = st.selectbox(
        "多直线分割算法",
        options=list(method_labels.keys()),
        format_func=lambda x: method_labels.get(str(x), str(x)),
        key="multi_line_method",
    )
    st.caption(
        "PyRANSAC3D 风格 RANSAC 会按 `Line.fit(points, thresh, maxIteration)` 的思路计算直线和内点；"
        "如果环境没有 pyransac3d，会自动回退到 NumPy RANSAC。NumPy RANSAC 使用本项目内置的两点采样实现；"
        "SVD 最小二乘会用局部邻域拟合候选直线，再按距离阈值统计全局内点，适合噪声较小、线状结构清晰的点云。"
    )

    distance_threshold = st.number_input(
        "直线距离阈值",
        min_value=0.00000001,
        max_value=1000.0,
        value=0.01,
        step=0.0005,
        format=UI_FLOAT_FORMAT,
        key="multi_line_distance_threshold",
    )
    st.caption("直线距离阈值：点到候选直线的距离小于该值时，会被视为该直线的内点。")

    num_iterations_label = "候选次数" if method == "svd_lsq" else "迭代次数"
    num_iterations = st.number_input(
        num_iterations_label,
        min_value=1,
        max_value=200000000,
        value=200 if method == "svd_lsq" else 1000,
        step=10,
        key="multi_line_num_iterations",
    )
    if method == "svd_lsq":
        st.caption("候选次数：随机选择多少个种子点生成局部 SVD 候选直线，数值越大越稳定，但计算越慢。")
        svd_candidate_neighbors = st.number_input(
            "局部邻域点数",
            min_value=2,
            max_value=10000,
            value=10,
            step=1,
            key="multi_line_svd_candidate_neighbors",
        )
        st.caption("局部邻域点数：每个种子点附近用于 SVD 拟合候选直线的 K 近邻数量。线较稀疏时可适当增大。")
    else:
        st.caption("迭代次数：每条直线拟合时 RANSAC 随机采样两点生成候选直线的最大次数。")
        svd_candidate_neighbors = 10

    min_line_points = st.number_input(
        "最小直线点数",
        min_value=2,
        max_value=200000000,
        value=15,
        step=1,
        key="multi_line_min_line_points",
    )
    st.caption("最小直线点数：小于该点数的候选直线不会保留，用于过滤零散短线或噪声。")

    max_lines = st.number_input(
        "最大直线数量",
        min_value=1,
        max_value=1000,
        value=5,
        step=1,
        key="multi_line_max_lines",
    )
    st.caption("最大直线数量：最多连续提取多少条直线，避免分割过多。")

    random_seed = st.number_input(
        "随机种子",
        min_value=0,
        max_value=2147483647,
        value=42,
        key="multi_line_random_seed",
    )
    st.caption("随机种子：控制 RANSAC 采样顺序和多直线结果的随机着色，固定后结果更容易复现。")

    if st.button("计算多条直线分割", use_container_width=True, key="btn_run_multi_line_fit"):
        try:
            result = run_multi_line_segmentation(
                source_current,
                distance_threshold=float(distance_threshold),
                num_iterations=int(num_iterations),
                min_line_points=int(min_line_points),
                max_lines=int(max_lines),
                random_seed=int(random_seed),
                method=str(method),
                svd_candidate_neighbors=int(svd_candidate_neighbors),
            )
        except ValueError as exc:
            st.error(f"多直线分割失败: {exc}")
        else:
            st.session_state.multi_line_result_cloud = result.merged_line_cloud
            st.session_state.multi_line_remaining_cloud = result.remaining_cloud
            st.session_state.multi_line_line_clouds = result.line_clouds
            st.session_state.multi_line_line_indices = result.line_indices
            st.session_state.multi_line_directions = [
                direction.tolist() for direction in result.directions
            ]
            st.session_state.multi_line_points = [
                point.tolist() for point in result.points_on_lines
            ]
            st.session_state.multi_line_line_sizes = result.line_sizes

            st.success(
                f"多直线分割完成: 算法={method_labels.get(str(method), str(method))}, "
                f"提取 {len(result.line_clouds)} 条直线, "
                f"直线点数={result.extracted_point_count}, 剩余点数={result.remaining_point_count}"
            )

    result_cloud = st.session_state.multi_line_result_cloud
    remaining_cloud = st.session_state.multi_line_remaining_cloud
    line_clouds = st.session_state.multi_line_line_clouds
    line_indices = st.session_state.multi_line_line_indices
    line_directions = st.session_state.multi_line_directions
    line_points = st.session_state.multi_line_points
    line_sizes = st.session_state.multi_line_line_sizes
    if (
        result_cloud is not None
        and remaining_cloud is not None
        and line_clouds is not None
        and line_indices is not None
        and line_directions is not None
        and line_points is not None
    ):
        st.plotly_chart(
            build_point_cloud_figure(
                result_cloud,
                "多直线分割结果（不同颜色表示不同直线）",
            ),
            use_container_width=True,
        )
        st.plotly_chart(
            build_point_cloud_figure(
                remaining_cloud,
                "剩余非直线点云",
            ),
            use_container_width=True,
        )

        if line_sizes is not None and len(line_sizes) > 0:
            st.caption("各直线点数: " + np.array2string(np.asarray(line_sizes), separator=", "))
            preview_count = min(5, len(line_directions))
            preview_directions = np.asarray(line_directions[:preview_count], dtype=float)
            preview_points = np.asarray(line_points[:preview_count], dtype=float)
            st.caption(
                "前几条直线方向向量:\n"
                + np.array2string(
                    preview_directions,
                    formatter={"float_kind": lambda x: f"{x: .6f}"},
                )
            )
            st.caption(
                "前几条直线上一点:\n"
                + np.array2string(
                    preview_points,
                    formatter={"float_kind": lambda x: f"{x: .6f}"},
                )
            )

            line_options = [int(i) for i in range(1, len(line_clouds) + 1)]
            current_selected_lines = st.session_state.get("multi_line_selected_lines")
            if not isinstance(current_selected_lines, list):
                st.session_state.multi_line_selected_lines = line_options[:1]

            select_all_col, clear_col = st.columns(2)
            with select_all_col:
                if st.button("全选直线", use_container_width=True, key="btn_multi_line_select_all"):
                    st.session_state.multi_line_selected_lines = line_options
                    st.rerun()
            with clear_col:
                if st.button("清空选择", use_container_width=True, key="btn_multi_line_clear_selection"):
                    st.session_state.multi_line_selected_lines = []
                    st.rerun()

            selected_lines = st.multiselect(
                "选择要显示或应用的直线",
                options=line_options,
                key="multi_line_selected_lines",
                help="直线编号从 1 开始，可多选。",
            )

            if selected_lines:
                selected_idx_arrays = [
                    np.asarray(line_indices[int(line_id) - 1], dtype=np.int32) for line_id in selected_lines
                ]
                if selected_idx_arrays:
                    selected_indices = np.unique(np.concatenate(selected_idx_arrays)).astype(np.int32)
                else:
                    selected_indices = np.empty((0,), dtype=np.int32)
                if selected_indices.size > 0:
                    selected_preview_cloud = source_current.select_by_index(selected_indices.tolist())
                    st.plotly_chart(
                        build_point_cloud_figure(
                            selected_preview_cloud,
                            "所选直线点云预览（原始颜色）",
                        ),
                        use_container_width=True,
                    )
                    st.caption(
                        "已选直线: "
                        + ", ".join([str(line_id) for line_id in selected_lines])
                        + f" | 点数={int(selected_indices.size)}"
                    )

        st.markdown("**更新当前点云**")
        apply_target = st.radio(
            "选择要应用的结果",
            ["提取出的所有直线点", "剩余非直线点"],
            key="multi_line_apply_target",
            horizontal=True,
        )

        if st.button(
            "应用多直线分割结果到当前点云",
            use_container_width=True,
            key="btn_apply_multi_line_fit",
        ):
            select = "lines" if apply_target == "提取出的所有直线点" else "remaining"
            if select == "lines":
                stacked_line_indices = [np.asarray(idx, dtype=np.int32) for idx in line_indices]
                if stacked_line_indices:
                    selected_indices = np.unique(np.concatenate(stacked_line_indices)).astype(np.int32)
                else:
                    selected_indices = np.empty((0,), dtype=np.int32)
                if selected_indices.size == 0:
                    st.warning("没有可应用的直线点。")
                    return
                target_cloud = source_current.select_by_index(selected_indices.tolist())
            else:
                target_cloud = remaining_cloud
            target_title = (
                "多直线分割（更新为所有直线点）"
                if select == "lines"
                else "多直线分割（更新为剩余非直线点）"
            )
            target_message = (
                "已将提取出的所有直线点应用到当前点云。"
                if select == "lines"
                else "已将剩余非直线点应用到当前点云。"
            )
            _apply_cloud_to_current(
                cloud=target_cloud,
                op="run_multi_line_segmentation",
                title=target_title,
                params={
                    "method": str(method),
                    "distance_threshold": float(distance_threshold),
                    "num_iterations": int(num_iterations),
                    "min_line_points": int(min_line_points),
                    "max_lines": int(max_lines),
                    "random_seed": int(random_seed),
                    "svd_candidate_neighbors": int(svd_candidate_neighbors),
                    "select": select,
                },
                success_message=target_message,
            )

        if st.button(
            "应用所选直线到当前点云",
            use_container_width=True,
            key="btn_apply_selected_multi_line_fit",
        ):
            selected_lines = st.session_state.get("multi_line_selected_lines", [])
            if not isinstance(selected_lines, list) or len(selected_lines) == 0:
                st.warning("请先选择至少一条直线。")
            else:
                valid_line_indices = [
                    int(line_id) - 1
                    for line_id in selected_lines
                    if 1 <= int(line_id) <= len(line_clouds)
                ]
                if not valid_line_indices:
                    st.warning("所选直线编号无效。")
                else:
                    selected_idx_arrays = [
                        np.asarray(line_indices[idx], dtype=np.int32) for idx in valid_line_indices
                    ]
                    if not selected_idx_arrays:
                        st.warning("所选直线没有有效点。")
                    else:
                        selected_indices = np.unique(np.concatenate(selected_idx_arrays)).astype(np.int32)
                        if selected_indices.size == 0:
                            st.warning("所选直线没有有效点。")
                            return
                        selected_cloud = source_current.select_by_index(selected_indices.tolist())
                        _apply_cloud_to_current(
                            cloud=selected_cloud,
                            op="run_multi_line_segmentation_select_lines",
                            title="多直线分割（更新为所选直线）",
                            params={
                                "method": str(method),
                                "distance_threshold": float(distance_threshold),
                                "num_iterations": int(num_iterations),
                                "min_line_points": int(min_line_points),
                                "max_lines": int(max_lines),
                                "random_seed": int(random_seed),
                                "svd_candidate_neighbors": int(svd_candidate_neighbors),
                                "selected_lines": [int(line_id) for line_id in selected_lines],
                            },
                            success_message="已将所选直线应用到当前点云。",
                        )


def _render_circle3d_fit_module() -> None:
    source_current = st.session_state.source_current
    if source_current is None:
        st.info("请先加载源点云。")
        return

    st.info(
        "算法流程：先用 SVD/PCA 估计当前点云所在的最佳拟合平面，再把点投影到该平面的局部二维坐标系。"
        "随后在局部二维坐标里拟合圆，最后把圆心和圆周重新映射回三维空间显示。\n\n"
        "理解方式：这个功能适合拟合三维空间中任意姿态的圆、圆环、截面圆或倾斜圆轮廓。"
        "距离阈值同时考虑点到圆周的径向误差和点偏离拟合平面的误差，因此离平面太远或离圆周太远的点都不会被判定为圆内点。"
        "代数最小二乘和间接平差都是线性最小二乘，速度快；非线性最小二乘使用 SciPy 优化圆心和半径，"
        "会先用线性结果作为初值再迭代精化。"
    )

    circle_method_labels = {
        "ransac": "RANSAC 空间圆",
        "least_squares": "代数最小二乘空间圆",
        "indirect_adjustment": "间接平差空间圆",
        "nonlinear_least_squares": "非线性最小二乘空间圆",
    }
    method = st.selectbox(
        "空间圆拟合方法",
        options=list(circle_method_labels.keys()),
        format_func=lambda x: circle_method_labels.get(str(x), str(x)),
        key="circle3d_fit_method",
    )
    st.caption(
        "代数最小二乘：在局部二维坐标中构建线性方程直接求圆心和半径；"
        "间接平差：在局部二维坐标中使用间接平差形式构建法方程；"
        "非线性最小二乘：使用 SciPy 优化圆心和半径；"
        "RANSAC：随机采样三点生成候选圆，更适合有离群点的场景。"
    )

    distance_threshold = st.number_input(
        "圆周距离阈值",
        min_value=0.00000001,
        max_value=1000.0,
        value=0.01,
        step=0.0005,
        format=UI_FLOAT_FORMAT,
        key="circle3d_distance_threshold",
    )
    st.caption("圆周距离阈值：综合点到拟合圆周的径向误差和点到圆所在平面的距离。阈值越大，保留的圆附近点越多。")

    min_inliers = st.number_input(
        "最小圆内点数",
        min_value=3,
        max_value=200000000,
        value=30,
        step=1,
        key="circle3d_min_inliers",
    )
    st.caption("最小圆内点数：筛选出的圆内点少于该数量时，认为当前点云中没有稳定的空间圆结构。")

    if method == "ransac":
        num_iterations = st.number_input(
            "空间圆 RANSAC 迭代次数",
            min_value=1,
            max_value=200000000,
            value=100,
            step=10,
            key="circle3d_num_iterations",
        )
        st.caption("RANSAC 迭代次数：每次随机采样 3 个点生成候选空间圆，次数越大越稳定，但计算越慢。")
        random_seed = st.number_input(
            "空间圆随机种子",
            min_value=0,
            max_value=2147483647,
            value=42,
            key="circle3d_random_seed",
        )
    else:
        num_iterations = 0
        random_seed = 42

    if st.button("计算空间圆拟合", use_container_width=True, key="btn_run_circle3d_fit"):
        try:
            if method == "ransac":
                result = run_circle3d_ransac(
                    source_current,
                    distance_threshold=float(distance_threshold),
                    num_iterations=int(num_iterations),
                    min_inliers=int(min_inliers),
                    random_seed=int(random_seed),
                )
            elif method == "least_squares":
                result = run_circle3d_least_squares(
                    source_current,
                    distance_threshold=float(distance_threshold),
                    min_inliers=int(min_inliers),
                )
            elif method == "indirect_adjustment":
                result = run_circle3d_indirect_adjustment(
                    source_current,
                    distance_threshold=float(distance_threshold),
                    min_inliers=int(min_inliers),
                )
            else:
                result = run_circle3d_nonlinear_least_squares(
                    source_current,
                    distance_threshold=float(distance_threshold),
                    min_inliers=int(min_inliers),
                )
        except ValueError as exc:
            st.error(f"空间圆拟合失败: {exc}")
        else:
            st.session_state.circle3d_center = result.center
            st.session_state.circle3d_radius = result.radius
            st.session_state.circle3d_normal = result.normal
            st.session_state.circle3d_basis_u = result.basis_u
            st.session_state.circle3d_basis_v = result.basis_v
            st.session_state.circle3d_inlier_cloud = result.inlier_cloud
            st.session_state.circle3d_outlier_cloud = result.outlier_cloud
            st.session_state.circle3d_rmse = result.rmse

            cx, cy, cz = result.center.tolist()
            nx, ny, nz = result.normal.tolist()
            st.success(
                f"空间圆拟合完成 ({circle_method_labels.get(str(method), str(method))}): "
                f"center=({cx:.6f}, {cy:.6f}, {cz:.6f}), "
                f"radius={result.radius:.6f}, "
                f"normal=({nx:.6f}, {ny:.6f}, {nz:.6f}), "
                f"inlier_ratio={result.inlier_ratio * 100:.2f}%, "
                f"RMSE={result.rmse:.6f}"
            )

    inlier_cloud = st.session_state.circle3d_inlier_cloud
    center = st.session_state.circle3d_center
    radius = st.session_state.circle3d_radius
    basis_u = st.session_state.circle3d_basis_u
    basis_v = st.session_state.circle3d_basis_v
    if inlier_cloud is not None and center is not None and radius is not None and basis_u is not None and basis_v is not None:
        st.plotly_chart(
            build_circle3d_fit_figure(
                source_cloud=source_current,
                inlier_cloud=inlier_cloud,
                center=np.asarray(center, dtype=float),
                radius=float(radius),
                basis_u=np.asarray(basis_u, dtype=float),
                basis_v=np.asarray(basis_v, dtype=float),
                title="空间圆拟合结果（红色点=圆内点，蓝色线=拟合圆）",
            ),
            use_container_width=True,
        )
        if st.session_state.circle3d_rmse is not None:
            st.caption(f"拟合 RMSE: {float(st.session_state.circle3d_rmse):.6f}")

        st.markdown("**更新当前点云**")
        if st.button("应用圆内点到当前点云", use_container_width=True, key="btn_apply_circle3d_fit"):
            _apply_cloud_to_current(
                cloud=inlier_cloud,
                op=(
                    "run_circle3d_ransac"
                    if method == "ransac"
                    else (
                        "run_circle3d_least_squares"
                        if method == "least_squares"
                        else (
                            "run_circle3d_indirect_adjustment"
                            if method == "indirect_adjustment"
                            else "run_circle3d_nonlinear_least_squares"
                        )
                    )
                ),
                title="空间圆拟合（更新为圆内点）",
                params={
                    "method": str(method),
                    "distance_threshold": float(distance_threshold),
                    "num_iterations": int(num_iterations),
                    "min_inliers": int(min_inliers),
                    "random_seed": int(random_seed),
                    "select": "inlier",
                },
                success_message="已将圆内点应用到当前点云。",
            )


def _render_region_growing_module() -> None:
    source_current = st.session_state.source_current
    if source_current is None:
        st.info("请先加载源点云。")
        return

    st.info(
        "算法流程：先为点云估计法向量和局部曲率，再按曲率从小到大选择种子点，"
        "逐步把满足法向量夹角约束的邻域点并入当前区域。"
        "如果邻域点的曲率也足够小，它还会继续作为新的种子向外扩展。"
        "最后再按最小/最大点数筛选有效区域。\n\n"
        "理解方式：区域生长适合把法线方向连续、局部几何平滑的表面分离出来。"
        "平滑阈值越大，越容易把转折区域连成一个区域；曲率阈值越小，结果越偏向平滑表面。"
    )

    min_cluster_size = st.number_input(
        "最小区域点数",
        min_value=1,
        max_value=200000000,
        value=500,
        step=10,
        key="region_growing_min_cluster_size",
    )
    st.caption("最小区域点数：小于该点数的生长区域会被过滤掉。")

    max_cluster_size = st.number_input(
        "最大区域点数",
        min_value=1,
        max_value=200000000,
        value=100000,
        step=100,
        key="region_growing_max_cluster_size",
    )
    st.caption("最大区域点数：大于该点数的区域会被过滤，用于排除过大的背景区域。")

    neighbour_number = st.number_input(
        "邻域搜索点数",
        min_value=3,
        max_value=1000,
        value=30,
        step=1,
        key="region_growing_neighbour_number",
    )
    st.caption("邻域搜索点数：每个点用于法向量比较和曲率估计的 K 近邻数量。")

    theta_threshold_deg = st.number_input(
        "平滑阈值（度）",
        min_value=0.1,
        max_value=180.0,
        value=30.0,
        step=1.0,
        format=UI_FLOAT_FORMAT,
        key="region_growing_theta_threshold_deg",
    )
    st.caption("平滑阈值：相邻点法向量夹角小于该阈值时，才会被视为属于同一区域。")

    curvature_threshold = st.number_input(
        "曲率阈值",
        min_value=0.0,
        max_value=10.0,
        value=0.05,
        step=0.001,
        format=UI_FLOAT_FORMAT,
        key="region_growing_curvature_threshold",
    )
    st.caption("曲率阈值：曲率较小的点更容易继续作为种子向外生长。")

    if st.button("计算区域生长分割", use_container_width=True, key="btn_run_region_growing"):
        try:
            result = run_region_growing_segmentation(
                source_current,
                min_cluster_size=int(min_cluster_size),
                max_cluster_size=int(max_cluster_size),
                neighbour_number=int(neighbour_number),
                theta_threshold_deg=float(theta_threshold_deg),
                curvature_threshold=float(curvature_threshold),
            )
        except ValueError as exc:
            st.error(f"区域生长分割失败: {exc}")
        else:
            st.session_state.region_growing_result_cloud = result.colored_cloud
            st.session_state.region_growing_labels = result.labels
            st.session_state.region_growing_cluster_sizes = result.cluster_sizes
            st.success(
                f"区域生长分割完成: 区域数={result.num_clusters}, "
                f"有效区域点数={int(np.count_nonzero(result.labels >= 0))}"
            )

    result_cloud = st.session_state.region_growing_result_cloud
    labels = st.session_state.region_growing_labels
    cluster_sizes = st.session_state.region_growing_cluster_sizes
    if result_cloud is not None and labels is not None:
        st.plotly_chart(
            build_point_cloud_figure(
                result_cloud,
                "区域生长分割结果（不同颜色表示不同区域）",
            ),
            use_container_width=True,
        )

        if cluster_sizes is not None and len(cluster_sizes) > 0:
            sorted_sizes = np.sort(np.asarray(cluster_sizes, dtype=np.int32))[::-1]
            st.caption(
                "区域大小统计: "
                f"min={int(sorted_sizes.min())}, max={int(sorted_sizes.max())}, mean={float(sorted_sizes.mean()):.2f}"
            )
            st.caption(
                "前 10 个区域点数（降序）: "
                + np.array2string(sorted_sizes[:10], separator=", ")
            )
        else:
            st.warning("没有满足大小约束的区域，请调整阈值参数。")

        cluster_ids = np.unique(np.asarray(labels, dtype=np.int32))
        valid_cluster_ids = cluster_ids[cluster_ids >= 0]
        if valid_cluster_ids.size > 0:
            region_options = [int(cluster_id) + 1 for cluster_id in valid_cluster_ids.tolist()]
            current_selected_regions = st.session_state.get("region_growing_selected_regions")
            if not isinstance(current_selected_regions, list):
                st.session_state.region_growing_selected_regions = region_options[:1]

            select_all_col, clear_col = st.columns(2)
            with select_all_col:
                if st.button("全选区域", use_container_width=True, key="btn_region_growing_select_all"):
                    st.session_state.region_growing_selected_regions = region_options
            with clear_col:
                if st.button("清空选择", use_container_width=True, key="btn_region_growing_clear_selection"):
                    st.session_state.region_growing_selected_regions = []

            selected_regions = st.multiselect(
                "选择要显示或应用的区域",
                options=region_options,
                key="region_growing_selected_regions",
                help="支持多选多个区域进行单独可视化，也可以把这些区域一起更新为当前点云。",
            )

            if selected_regions:
                selected_region_cloud, selected_region_indices = _build_selected_region_cloud(
                    source_current,
                    np.asarray(labels, dtype=np.int32),
                    [int(region_id) for region_id in selected_regions],
                )
                if selected_region_cloud is not None:
                    st.plotly_chart(
                        build_point_cloud_figure(
                            selected_region_cloud,
                            "所选区域点云预览",
                        ),
                        use_container_width=True,
                    )
                    st.caption(
                        "当前选中区域: "
                        + ", ".join([f"区域 {region_id}" for region_id in selected_regions])
                    )
                    st.caption(f"所选区域总点数: {int(selected_region_indices.size)}")
            else:
                st.info("请选择至少一个区域以进行单独可视化或更新当前点云。")

            export_format = st.selectbox(
                "保存每个区域的格式",
                options=["pcd", "ply", "xyz"],
                index=0,
                key="region_growing_export_format",
            )
            export_items: list[tuple[str, object]] = []
            for cluster_id in valid_cluster_ids.tolist():
                cluster_indices = np.flatnonzero(np.asarray(labels) == cluster_id).astype(np.int32)
                cluster_cloud = source_current.select_by_index(cluster_indices.tolist())
                export_items.append((f"region_growing_cluster_{cluster_id + 1}", cluster_cloud))

            try:
                zip_bytes = point_clouds_to_zip_bytes(export_items, file_extension=export_format)
            except ValueError as exc:
                st.error(f"保存每个区域失败: {exc}")
            else:
                st.download_button(
                    label="保存每个区域 (.zip)",
                    data=zip_bytes,
                    file_name=f"region_growing_clusters_{export_format}.zip",
                    mime="application/zip",
                    use_container_width=True,
                    key="btn_download_region_growing_clusters",
                )

        st.markdown("**更新当前点云**")
        if st.button(
            "应用所选区域到当前点云",
            use_container_width=True,
            key="btn_apply_region_growing",
        ):
            selected_regions = st.session_state.get("region_growing_selected_regions", [])
            selected_cloud, selected_indices = _build_selected_region_cloud(
                source_current,
                np.asarray(labels, dtype=np.int32),
                [int(region_id) for region_id in selected_regions],
            )
            if selected_cloud is None or selected_indices.size == 0:
                st.warning("请先选择至少一个有效区域。")
            else:
                _apply_cloud_to_current(
                    cloud=selected_cloud,
                    op="run_region_growing_segmentation_select_regions",
                    title="区域生长分割（更新为所选区域）",
                    params={
                        "min_cluster_size": int(min_cluster_size),
                        "max_cluster_size": int(max_cluster_size),
                        "neighbour_number": int(neighbour_number),
                        "theta_threshold_deg": float(theta_threshold_deg),
                        "curvature_threshold": float(curvature_threshold),
                        "selected_regions": [int(region_id) for region_id in selected_regions],
                    },
                    success_message="已将所选区域应用到当前点云。",
                )


def _render_sphere_fit_module() -> None:
    source_current = st.session_state.source_current
    if source_current is None:
        st.info("请先加载源点云。")
        return

    st.info(
        "算法流程：RANSAC 会随机采样 4 个点生成候选球，并选择内点最多的球；"
        "线性最小二乘会使用全部点一次性估计球心和半径；"
        "非线性最小二乘会先用线性结果作为初值，再通过迭代优化精化球心和半径。\n\n"
        "理解方式：RANSAC 更适合包含明显离群点或背景点的场景；"
        "线性/非线性最小二乘更适合输入点云整体就是球面或球面局部，且噪声较小、离群点较少的场景。"
    )

    sphere_method_labels = {
        "ransac": "RANSAC 球体拟合",
        "least_squares": "线性最小二乘球体拟合",
        "nonlinear_least_squares": "非线性最小二乘球体拟合",
    }
    method = st.selectbox(
        "球体拟合方法",
        options=list(sphere_method_labels.keys()),
        format_func=lambda x: sphere_method_labels.get(str(x), str(x)),
        key="sphere_fit_method",
    )
    st.caption("线性最小二乘直接解球参数；非线性最小二乘对应示例中的迭代优化思路，会用全部点精化一个整体球。")

    distance_threshold = st.number_input(
        "球拟合距离阈值",
        min_value=0.00000001,
        max_value=1000.0,
        value=0.01,
        step=0.0005,
        format=UI_FLOAT_FORMAT,
        key="sphere_distance_threshold",
    )
    if method == "ransac":
        num_iterations = st.number_input(
            "球拟合迭代次数",
            min_value=10,
            max_value=200000000,
            value=5000,
            step=50,
        )
        st.caption("球拟合迭代次数：RANSAC 随机采样 4 点并评估候选球的最大次数。")
    else:
        num_iterations = 0
        st.caption("最小二乘方法不使用随机迭代次数，会直接用全部点估计球体。")
    min_inliers = st.number_input("最小内点数", min_value=4, max_value=200000000, value=200)

    if st.button("计算球体拟合", use_container_width=True, key="btn_run_sphere_fit"):
        try:
            if method == "ransac":
                result = run_sphere_segmentation(
                    source_current,
                    distance_threshold=float(distance_threshold),
                    num_iterations=int(num_iterations),
                    min_inliers=int(min_inliers),
                )
            else:
                if method == "least_squares":
                    result = run_sphere_least_squares(
                        source_current,
                        distance_threshold=float(distance_threshold),
                        min_inliers=int(min_inliers),
                    )
                else:
                    result = run_sphere_nonlinear_least_squares(
                        source_current,
                        distance_threshold=float(distance_threshold),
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
            rmse_text = f", RMSE={result.rmse:.6f}" if result.rmse is not None else ""
            st.success(
                f"球体拟合完成 ({sphere_method_labels.get(str(method), str(method))}): "
                f"center=({cx:.5f}, {cy:.5f}, {cz:.5f}), "
                f"radius={result.radius:.5f}, inlier_ratio={result.inlier_ratio * 100:.2f}%"
                f"{rmse_text}"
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
                op=(
                    "run_sphere_segmentation"
                    if method == "ransac"
                    else (
                        "run_sphere_least_squares"
                        if method == "least_squares"
                        else "run_sphere_nonlinear_least_squares"
                    )
                ),
                title="球体拟合（更新为球内点）",
                params={
                    "method": str(method),
                    "distance_threshold": float(distance_threshold),
                    "num_iterations": int(num_iterations),
                    "min_inliers": int(min_inliers),
                    "select": "inlier",
                },
                success_message="已将球内点应用到当前点云。",
            )


def _quadric_axis_labels() -> dict[str, str]:
    return {
        "z": "z = f(x, y)：适合上下起伏曲面",
        "x": "x = f(y, z)：适合沿 x 方向展开的侧向曲面",
        "y": "y = f(x, z)：适合沿 y 方向展开的侧向曲面",
    }


def _quadric_axis_terms(dependent_axis: str) -> tuple[str, str, str]:
    axis = str(dependent_axis).lower()
    if axis == "x":
        return "x", "y", "z"
    if axis == "y":
        return "y", "x", "z"
    return "z", "x", "y"


def _format_quadric_equation(coefficients: np.ndarray, dependent_axis: str = "z") -> str:
    a, b, c, d, e, f = np.asarray(coefficients, dtype=float).tolist()
    dep, u, v = _quadric_axis_terms(dependent_axis)
    return (
        f"{dep} = {a:.6f}{u}^2 "
        f"{b:+.6f}{u}{v} "
        f"{c:+.6f}{v}^2 "
        f"{d:+.6f}{u} "
        f"{e:+.6f}{v} "
        f"{f:+.6f}"
    )


def _render_quadric_surface_fit_module() -> None:
    source_current = st.session_state.source_current
    if source_current is None:
        st.info("请先加载源点云。")
        return

    st.info(
        "算法流程：把某一个坐标轴作为因变量，另外两个坐标轴作为自变量，"
        "拟合 u = a*p² + b*pq + c*q² + d*p + e*q + f。"
        "计算完成后，再用因变量方向的残差筛选曲面内点。\n\n"
        "注意：这里拟合的是单值函数曲面，不是完整隐式二次曲面。"
        "如果选择 z=f(x,y)，则同一个 x,y 只能对应一个 z；选择 x=f(y,z) 或 y=f(x,z) 同理。"
        "因此它适合局部曲面、抛物面、侧向展开曲面等，不适合完整球面、闭合曲面，"
        "也不适合同一组自变量对应多个因变量值的结构。完整球体建议使用球体拟合。"
    )

    dependent_axis = st.selectbox(
        "拟合方向",
        options=["z", "x", "y"],
        format_func=lambda x: _quadric_axis_labels().get(str(x), str(x)),
        key="quadric_dependent_axis",
    )
    st.caption(
        "拟合方向决定哪个坐标轴作为因变量："
        "z=f(x,y) 适合上下起伏曲面；x=f(y,z) 和 y=f(x,z) 可用于侧向曲面。"
    )

    distance_threshold = st.number_input(
        "曲面距离阈值",
        min_value=0.00000001,
        max_value=1000.0,
        value=0.01,
        step=0.0005,
        format=UI_FLOAT_FORMAT,
        key="quadric_distance_threshold",
    )
    st.caption(f"曲面距离阈值：使用 {dependent_axis} 方向残差，残差小于该值的点会被视为曲面内点。")

    grid_resolution = st.number_input(
        "曲面网格分辨率",
        min_value=10,
        max_value=200,
        value=50,
        step=5,
        key="quadric_grid_resolution",
    )
    st.caption("曲面网格分辨率：只影响前端曲面预览的细腻程度，不影响拟合结果；数值越大显示越细，但渲染更慢。")

    if st.button("计算二次曲面拟合", use_container_width=True, key="btn_run_quadric_fit"):
        try:
            result = run_quadric_surface_fitting(
                source_current,
                distance_threshold=float(distance_threshold),
                dependent_axis=str(dependent_axis),
            )
        except ValueError as exc:
            st.error(f"二次曲面拟合失败: {exc}")
        else:
            st.session_state.quadric_coefficients = result.coefficients
            st.session_state.quadric_result_dependent_axis = result.dependent_axis
            st.session_state.quadric_inlier_cloud = result.inlier_cloud
            st.session_state.quadric_outlier_cloud = result.outlier_cloud
            st.session_state.quadric_rmse = result.rmse

            st.success(
                "二次曲面拟合完成: "
                f"inlier_ratio={result.inlier_ratio * 100:.2f}%, "
                f"RMSE={result.rmse:.6f} | "
                f"{_format_quadric_equation(result.coefficients, result.dependent_axis)}"
            )

    inlier_cloud = st.session_state.quadric_inlier_cloud
    coefficients = st.session_state.quadric_coefficients
    stored_dependent_axis = st.session_state.get("quadric_result_dependent_axis", dependent_axis)
    if inlier_cloud is not None and coefficients is not None:
        st.plotly_chart(
            build_quadric_surface_fit_figure(
                source_cloud=source_current,
                inlier_cloud=inlier_cloud,
                coefficients=np.asarray(coefficients, dtype=float),
                title="二次曲面拟合结果（蓝色点=曲面内点，半透明面=拟合二次曲面）",
                dependent_axis=str(stored_dependent_axis),
                grid_resolution=int(grid_resolution),
            ),
            use_container_width=True,
        )
        st.caption(_format_quadric_equation(np.asarray(coefficients, dtype=float), str(stored_dependent_axis)))
        if st.session_state.quadric_rmse is not None:
            st.caption(f"拟合 RMSE: {float(st.session_state.quadric_rmse):.6f}")

        st.markdown("**更新当前点云**")
        if st.button("应用曲面内点到当前点云", use_container_width=True, key="btn_apply_quadric_fit"):
            _apply_cloud_to_current(
                cloud=inlier_cloud,
                op="run_quadric_surface_fitting",
                title="二次曲面拟合（更新为曲面内点）",
                params={
                    "dependent_axis": str(stored_dependent_axis),
                    "distance_threshold": float(distance_threshold),
                    "select": "inlier",
                },
                success_message="已将曲面内点应用到当前点云。",
            )


def render_fitting_tab() -> None:
    st.subheader("点云拟合")

    plane_tab, multi_plane_tab, line_tab, multi_line_tab, circle3d_tab, quadric_tab, region_tab, sphere_tab = st.tabs(
        ["平面拟合", "多平面分割", "空间直线拟合", "多直线分割", "空间圆拟合", "二次曲面拟合", "区域生长分割", "球体拟合"]
    )

    with plane_tab:
        _render_plane_fit_module()

    with multi_plane_tab:
        _render_multi_plane_fit_module()

    with line_tab:
        _render_line_fit_module()

    with multi_line_tab:
        _render_multi_line_fit_module()

    with circle3d_tab:
        _render_circle3d_fit_module()

    with quadric_tab:
        _render_quadric_surface_fit_module()

    with region_tab:
        _render_region_growing_module()

    with sphere_tab:
        _render_sphere_fit_module()


def render_plane_fit_tab() -> None:
    render_fitting_tab()


def render_sphere_fit_tab() -> None:
    render_fitting_tab()
