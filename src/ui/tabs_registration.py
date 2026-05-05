"""Registration tab."""
from __future__ import annotations

import numpy as np
import streamlit as st

from utils import (
    build_registration_correspondence_figure,
    build_registration_figure,
    clone_point_cloud,
    run_cauchy_point_to_plane_icp_registration,
    run_corresponding_points_svd_registration,
    run_fast_global_registration,
    run_gicp_registration,
    run_gm_point_to_plane_icp_registration,
    run_global_registration,
    run_huber_point_to_plane_icp_registration,
    run_icp_registration,
    run_l1_point_to_plane_icp_registration,
    run_pca_coarse_registration,
    run_robust_icp_registration,
)

from .config import UI_FLOAT_FORMAT
from .state import clear_analysis_state, record_workflow_step


def _registration_scale(source_current, target_cloud) -> tuple[float, float, float]:
    source_points = np.asarray(source_current.points)
    target_points = np.asarray(target_cloud.points)
    source_diag = float(np.linalg.norm(source_points.max(axis=0) - source_points.min(axis=0)))
    target_diag = float(np.linalg.norm(target_points.max(axis=0) - target_points.min(axis=0)))
    scene_scale = max(source_diag, target_diag, 1e-6)
    suggested_voxel = max(0.001, scene_scale * 0.02)
    suggested_corr = max(0.001, scene_scale * 0.05)
    return scene_scale, suggested_voxel, suggested_corr


def _apply_registered_cloud_to_current(
    *,
    cloud,
    op: str,
    title: str,
    params: dict[str, float | int | str | bool],
    success_message: str,
) -> None:
    st.session_state.source_current = clone_point_cloud(cloud)
    clear_analysis_state()
    st.session_state.coarse_registration_result = None
    st.session_state.registration_result = None
    st.session_state.registered_source = None
    record_workflow_step(
        category="registration",
        op=op,
        title=title,
        params={**params, "apply_to_current": True},
    )
    st.success(success_message)
    st.rerun()


def _render_coarse_registration_module(source_current, target_cloud, suggested_voxel: float) -> None:
    st.info(
        "粗配准用于给两片点云求一个较大的初始位姿。RANSAC 全局配准更稳但通常更慢；"
        "快速全局配准 FGR 使用 FPFH 特征做快速优化，速度通常更快，但对特征质量和参数更敏感。"
    )

    method_labels = {
        "ransac": "FPFH + RANSAC 全局配准",
        "fgr": "快速全局配准（Fast Global Registration）",
        "pca": "PCA 主轴粗配准",
    }
    method = st.selectbox(
        "粗配准方法",
        options=list(method_labels.keys()),
        format_func=lambda x: method_labels.get(str(x), str(x)),
        key="coarse_registration_method",
    )

    if method == "pca":
        st.info(
            "PCA 主轴粗配准：分别计算源点云和目标点云的质心与主方向，将源点云主轴对齐到目标点云主轴。"
            "算法会遍历主轴正负方向组合，并选择平均最近邻距离最小的变换。"
            "该方法不依赖特征描述子，速度快，但对对称物体、局部点云或形状差异较大的点云可能出现轴方向歧义。"
        )
        pca_max_corr = st.number_input(
            "PCA 结果评估距离阈值",
            min_value=0.00000001,
            max_value=1000.0,
            value=float(st.session_state.get("pca_max_corr", suggested_voxel * 2.5)),
            step=0.0001,
            format=UI_FLOAT_FORMAT,
            key="pca_max_corr",
        )
        st.caption("该阈值只用于计算 PCA 粗配准结果的 fitness 和 RMSE，不参与 PCA 主轴变换求解。")
        coarse_voxel = suggested_voxel
        distance_factor = 1.0
    else:
        coarse_voxel = st.number_input(
            "体素尺寸",
            min_value=0.00000001,
            max_value=1000.0,
            value=float(st.session_state.get("coarse_voxel_size", suggested_voxel)),
            step=0.0001,
            format=UI_FLOAT_FORMAT,
            key="coarse_voxel_size",
        )
        st.caption("体素尺寸：用于下采样、法线估计半径和 FPFH 特征半径。一般点云尺度越大，该值也应越大。")

        default_factor = 1.5 if method == "ransac" else 0.5
        distance_factor = st.number_input(
            "距离阈值倍率",
            min_value=0.01,
            max_value=1000.0,
            value=default_factor,
            step=0.001,
            format=UI_FLOAT_FORMAT,
            key=f"coarse_{method}_distance_factor",
        )
        st.caption(
            "实际最大对应距离 = 体素尺寸 × 距离阈值倍率。FGR 示例中 distance_threshold=0.5，"
            "这里等价于体素尺寸为 1 时倍率为 0.5。"
        )
        pca_max_corr = suggested_voxel * 2.5

    if method == "ransac":
        ransac_n = st.number_input("RANSAC 点数", min_value=3, max_value=64, value=4, key="coarse_ransac_n")
        max_iteration = st.number_input(
            "RANSAC 最大迭代",
            min_value=1000,
            max_value=1000000000,
            value=200000,
            step=1000,
            key="coarse_ransac_iterations",
        )
        confidence = st.number_input(
            "RANSAC 置信度",
            min_value=0.000001,
            max_value=1.0,
            value=0.999,
            step=0.0001,
            format=UI_FLOAT_FORMAT,
            key="coarse_ransac_confidence",
        )
    else:
        ransac_n = 4
        max_iteration = 0
        confidence = 0.999

    if st.button("运行粗配准", use_container_width=True, key="btn_run_coarse_registration"):
        try:
            if method == "pca":
                coarse_result = run_pca_coarse_registration(
                    source=source_current,
                    target=target_cloud,
                    max_correspondence_distance=float(pca_max_corr),
                )
                workflow_op = "run_pca_coarse_registration"
                workflow_params = {
                    "max_correspondence_distance": float(pca_max_corr),
                }
            elif method == "fgr":
                coarse_result = run_fast_global_registration(
                    source=source_current,
                    target=target_cloud,
                    voxel_size=float(coarse_voxel),
                    distance_factor=float(distance_factor),
                )
                workflow_op = "run_fast_global_registration"
                workflow_params = {
                    "voxel_size": float(coarse_voxel),
                    "distance_factor": float(distance_factor),
                }
            else:
                coarse_result = run_global_registration(
                    source=source_current,
                    target=target_cloud,
                    voxel_size=float(coarse_voxel),
                    distance_factor=float(distance_factor),
                    ransac_n=int(ransac_n),
                    max_iteration=int(max_iteration),
                    confidence=float(confidence),
                )
                workflow_op = "run_global_registration"
                workflow_params = {
                    "voxel_size": float(coarse_voxel),
                    "distance_factor": float(distance_factor),
                    "ransac_n": int(ransac_n),
                    "max_iteration": int(max_iteration),
                    "confidence": float(confidence),
                }
        except ValueError as exc:
            st.error(f"粗配准失败: {exc}")
        else:
            st.session_state.coarse_registration_result = coarse_result
            st.session_state.coarse_registration_op = workflow_op
            st.session_state.coarse_registration_title = f"粗配准（{method_labels.get(str(method), str(method))}）"
            st.session_state.coarse_registration_params = workflow_params
            st.success(
                f"粗配准完成: fitness={coarse_result.fitness:.4f}, "
                f"inlier_rmse={coarse_result.inlier_rmse:.6f}, "
                f"RMSE={coarse_result.rmse:.6f}"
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
        show_correspondences = st.checkbox(
            "显示粗配准匹配点对连线",
            value=False,
            key="show_coarse_registration_correspondences",
        )
        if show_correspondences:
            max_correspondences = int(
                st.number_input(
                    "粗配准最大连线数量",
                    min_value=1,
                    max_value=20000,
                    value=500,
                    step=50,
                    key="coarse_registration_max_correspondences",
                )
            )
            st.caption("连线为变换后 Source 与 Target 之间的最近邻匹配，仅用于可视化对应关系。")
            st.plotly_chart(
                build_registration_correspondence_figure(
                    coarse_result.transformed_source,
                    target_cloud,
                    "粗配准匹配点对连线",
                    max_correspondences=max_correspondences,
                ),
                use_container_width=True,
            )
        st.info(
            "配准精度评价：fitness 表示阈值内对应点比例，inlier_rmse 是阈值内内点的均方根误差；"
            "RMSE 是变换后 Source 到 Target 的所有最近邻距离均方根，计算方式为 sqrt(mean(distance^2))。"
        )
        metric_cols = st.columns(3)
        metric_cols[0].metric("Fitness", f"{coarse_result.fitness:.4f}")
        metric_cols[1].metric("Inlier RMSE", f"{coarse_result.inlier_rmse:.6f}")
        metric_cols[2].metric("RMSE", f"{coarse_result.rmse:.6f}")
        st.write("粗配准变换矩阵")
        st.code(
            np.array2string(
                coarse_result.transformation,
                formatter={"float_kind": lambda x: f"{x: .6f}"},
            ),
            language="text",
        )
        if st.button("应用粗配准结果到当前点云", use_container_width=True, key="btn_apply_coarse_registration"):
            _apply_registered_cloud_to_current(
                cloud=coarse_result.transformed_source,
                op=str(st.session_state.get("coarse_registration_op", "run_global_registration")),
                title=str(st.session_state.get("coarse_registration_title", "粗配准（应用到当前点云）")),
                params=dict(st.session_state.get("coarse_registration_params", {})),
                success_message="已将粗配准后的 Source 应用到当前点云。",
            )


def _render_fine_registration_module(source_current, target_cloud, suggested_corr: float) -> None:
    st.info(
        "精配准是在初始位姿附近做局部优化的配准步骤。这里不再自动使用粗配准结果作为初值；"
        "如果需要基于粗配准继续精配准，请先在粗配准模块中应用粗配准结果到当前点云，再运行精配准。"
    )

    method_labels = {
        "point_to_point": "点到点 ICP",
        "point_to_plane": "点到面 ICP",
        "robust_point_to_plane": "鲁棒损失点到面 ICP",
        "l1_point_to_plane": "L1Loss 加权点到面 ICP",
        "huber_point_to_plane": "Huber 加权点到面 ICP",
        "gm_point_to_plane": "German-McClure 加权点到面 ICP",
        "cauchy_point_to_plane": "Cauchy 加权点到面 ICP",
        "generalized_icp": "GICP 配准（Generalized ICP）",
        "corresponding_points_svd": "对应点集 SVD 配准",
    }
    method_run_labels = {
        "point_to_point": "运行点到点精配准",
        "point_to_plane": "运行点到面精配准",
        "robust_point_to_plane": "运行鲁棒损失 ICP 精配准",
        "l1_point_to_plane": "运行 L1Loss 加权点到面 ICP",
        "huber_point_to_plane": "运行 Huber 加权点到面 ICP",
        "gm_point_to_plane": "运行 German-McClure 加权点到面 ICP",
        "cauchy_point_to_plane": "运行 Cauchy 加权点到面 ICP",
        "generalized_icp": "运行 GICP 精配准",
        "corresponding_points_svd": "运行对应点集 SVD 精配准",
    }
    method_result_labels = {
        "point_to_point": "点到点 ICP",
        "point_to_plane": "点到面 ICP",
        "robust_point_to_plane": "鲁棒损失 ICP",
        "l1_point_to_plane": "L1Loss 加权点到面 ICP",
        "huber_point_to_plane": "Huber 加权点到面 ICP",
        "gm_point_to_plane": "German-McClure 加权点到面 ICP",
        "cauchy_point_to_plane": "Cauchy 加权点到面 ICP",
        "generalized_icp": "GICP",
        "corresponding_points_svd": "对应点集 SVD",
    }
    method_workflow_ops = {
        "point_to_point": "run_icp_registration",
        "point_to_plane": "run_icp_registration",
        "robust_point_to_plane": "run_robust_icp_registration",
        "l1_point_to_plane": "run_l1_point_to_plane_icp_registration",
        "huber_point_to_plane": "run_huber_point_to_plane_icp_registration",
        "gm_point_to_plane": "run_gm_point_to_plane_icp_registration",
        "cauchy_point_to_plane": "run_cauchy_point_to_plane_icp_registration",
        "generalized_icp": "run_gicp_registration",
        "corresponding_points_svd": "run_corresponding_points_svd_registration",
    }

    method = st.selectbox(
        "精配准方法",
        options=[
            "point_to_point",
            "point_to_plane",
            "robust_point_to_plane",
            "l1_point_to_plane",
            "huber_point_to_plane",
            "gm_point_to_plane",
            "cauchy_point_to_plane",
            "generalized_icp",
            "corresponding_points_svd",
        ],
        format_func=lambda x: method_labels.get(str(x), str(x)),
        key="icp_method",
    )
    max_corr = st.number_input(
        "最大对应点距离",
        min_value=0.00000001,
        max_value=1000.0,
        value=float(st.session_state.get("icp_max_corr", suggested_corr)),
        step=0.0001,
        format=UI_FLOAT_FORMAT,
        key="icp_max_corr",
    )
    if method == "corresponding_points_svd":
        max_iter = 1
        st.info(
            "对应点集 SVD 配准要求 Source 和 Target 点数完全一致，并且第 i 个 Source 点与第 i 个 Target 点互为对应点。"
            "该方法不进行最近邻搜索，也没有迭代过程；如果点顺序不对应，结果会错误。"
        )
    else:
        max_iter = st.number_input(
            "最大迭代次数",
            min_value=1,
            max_value=200000000,
            value=1000,
            key="icp_max_iter",
        )
    if method == "robust_point_to_plane":
        loss_labels = {
            "l2": "L2Loss",
            "l1": "L1Loss",
            "huber": "HuberLoss",
            "cauchy": "CauchyLoss",
            "gm": "GMLoss",
            "tukey": "TukeyLoss",
        }
        loss = st.selectbox(
            "鲁棒损失函数",
            options=list(loss_labels.keys()),
            format_func=lambda x: loss_labels.get(str(x), str(x)),
            key="icp_robust_loss",
        )
        loss_scale = st.number_input(
            "鲁棒损失尺度",
            min_value=0.00000001,
            max_value=1000000.0,
            value=1.0,
            step=0.01,
            format=UI_FLOAT_FORMAT,
            key="icp_robust_loss_scale",
        )
        st.caption(
            "鲁棒损失会降低离群对应点对优化的影响。L2Loss 等价于普通最小二乘；"
            "Huber/Cauchy/GM/Tukey 对异常对应点更稳，尺度越小，对大残差抑制越强。"
        )
    else:
        loss = "l2"
        loss_scale = 1.0
    if method == "cauchy_point_to_plane":
        cauchy_sigma = st.number_input(
            "Cauchy sigma",
            min_value=0.00000001,
            max_value=1000000.0,
            value=0.5,
            step=0.01,
            format=UI_FLOAT_FORMAT,
            key="icp_cauchy_sigma",
        )
        st.caption(
            "Cauchy sigma：鲁棒核函数尺度参数。sigma 越小，对大残差对应点的抑制越强；"
            "sigma 越大，越接近普通点到面 ICP。"
        )
    else:
        cauchy_sigma = 0.5
    if method == "huber_point_to_plane":
        huber_sigma = st.number_input(
            "Huber sigma",
            min_value=0.00000001,
            max_value=1000000.0,
            value=0.5,
            step=0.01,
            format=UI_FLOAT_FORMAT,
            key="icp_huber_sigma",
        )
        st.caption(
            "Huber sigma：HuberLoss 的尺度参数。sigma 越小，越早对大残差对应点进行抑制；"
            "sigma 越大，越接近普通点到面 ICP。"
        )
    else:
        huber_sigma = 0.5
    if method == "gm_point_to_plane":
        gm_sigma = st.number_input(
            "German-McClure sigma",
            min_value=0.00000001,
            max_value=1000000.0,
            value=0.5,
            step=0.01,
            format=UI_FLOAT_FORMAT,
            key="icp_gm_sigma",
        )
        st.caption(
            "German-McClure sigma：GMLoss 的尺度参数。sigma 越小，对大残差对应点抑制越强；"
            "sigma 越大，越接近普通点到面 ICP。"
        )
    else:
        gm_sigma = 0.5
    if method == "l1_point_to_plane":
        st.caption(
            "L1Loss 加权点到面 ICP 使用 L1 鲁棒损失降低离群对应点影响，不需要额外尺度参数。"
        )
    if method == "generalized_icp":
        st.caption(
            "GICP 会综合点到点和局部面结构信息进行配准，适合有局部几何结构的点云。"
            "它仍然依赖较合理的初始位姿和最大对应点距离。"
        )
    if method == "corresponding_points_svd":
        use_centroid_init = False
    else:
        use_centroid_init = st.checkbox("使用质心平移作为精配准初值", value=False)

    current_method_label = method_result_labels.get(str(method), str(method))
    if st.button(method_run_labels.get(str(method), "运行精配准"), use_container_width=True, key="btn_run_icp_registration"):
        initial_transform: np.ndarray | None = None
        initial_mode = "identity"
        if use_centroid_init:
            source_center = np.asarray(source_current.get_center(), dtype=float)
            target_center = np.asarray(target_cloud.get_center(), dtype=float)
            initial_transform = np.eye(4)
            initial_transform[:3, 3] = target_center - source_center
            initial_mode = "centroid"
            st.info("已使用质心平移作为精配准初始位姿。")

        try:
            if method == "corresponding_points_svd":
                result = run_corresponding_points_svd_registration(
                    source=source_current,
                    target=target_cloud,
                    max_correspondence_distance=float(max_corr),
                )
                workflow_params = {
                    "max_correspondence_distance": float(max_corr),
                }
            elif method == "cauchy_point_to_plane":
                result = run_cauchy_point_to_plane_icp_registration(
                    source=source_current,
                    target=target_cloud,
                    max_correspondence_distance=float(max_corr),
                    max_iteration=int(max_iter),
                    sigma=float(cauchy_sigma),
                    initial_transform=initial_transform,
                )
                workflow_params = {
                    "max_correspondence_distance": float(max_corr),
                    "max_iteration": int(max_iter),
                    "sigma": float(cauchy_sigma),
                    "initial_transform": initial_mode,
                }
            elif method == "l1_point_to_plane":
                result = run_l1_point_to_plane_icp_registration(
                    source=source_current,
                    target=target_cloud,
                    max_correspondence_distance=float(max_corr),
                    max_iteration=int(max_iter),
                    initial_transform=initial_transform,
                )
                workflow_params = {
                    "max_correspondence_distance": float(max_corr),
                    "max_iteration": int(max_iter),
                    "initial_transform": initial_mode,
                }
            elif method == "huber_point_to_plane":
                result = run_huber_point_to_plane_icp_registration(
                    source=source_current,
                    target=target_cloud,
                    max_correspondence_distance=float(max_corr),
                    max_iteration=int(max_iter),
                    sigma=float(huber_sigma),
                    initial_transform=initial_transform,
                )
                workflow_params = {
                    "max_correspondence_distance": float(max_corr),
                    "max_iteration": int(max_iter),
                    "sigma": float(huber_sigma),
                    "initial_transform": initial_mode,
                }
            elif method == "gm_point_to_plane":
                result = run_gm_point_to_plane_icp_registration(
                    source=source_current,
                    target=target_cloud,
                    max_correspondence_distance=float(max_corr),
                    max_iteration=int(max_iter),
                    sigma=float(gm_sigma),
                    initial_transform=initial_transform,
                )
                workflow_params = {
                    "max_correspondence_distance": float(max_corr),
                    "max_iteration": int(max_iter),
                    "sigma": float(gm_sigma),
                    "initial_transform": initial_mode,
                }
            elif method == "generalized_icp":
                result = run_gicp_registration(
                    source=source_current,
                    target=target_cloud,
                    max_correspondence_distance=float(max_corr),
                    max_iteration=int(max_iter),
                    initial_transform=initial_transform,
                )
                workflow_params = {
                    "max_correspondence_distance": float(max_corr),
                    "max_iteration": int(max_iter),
                    "initial_transform": initial_mode,
                }
            elif method == "robust_point_to_plane":
                result = run_robust_icp_registration(
                    source=source_current,
                    target=target_cloud,
                    max_correspondence_distance=float(max_corr),
                    max_iteration=int(max_iter),
                    initial_transform=initial_transform,
                    loss=str(loss),
                    loss_scale=float(loss_scale),
                )
                workflow_params = {
                    "max_correspondence_distance": float(max_corr),
                    "max_iteration": int(max_iter),
                    "initial_transform": initial_mode,
                    "loss": str(loss),
                    "loss_scale": float(loss_scale),
                }
            else:
                result = run_icp_registration(
                    source=source_current,
                    target=target_cloud,
                    max_correspondence_distance=float(max_corr),
                    method=method,
                    max_iteration=int(max_iter),
                    initial_transform=initial_transform,
                )
                workflow_params = {
                    "max_correspondence_distance": float(max_corr),
                    "method": str(method),
                    "max_iteration": int(max_iter),
                    "initial_transform": initial_mode,
                }
        except ValueError as exc:
            st.error(f"{current_method_label} 配准失败: {exc}")
            return

        st.session_state.registration_result = result
        st.session_state.registered_source = result.transformed_source
        st.session_state.registration_op = method_workflow_ops.get(str(method), "run_icp_registration")
        st.session_state.registration_title = f"{current_method_label} 精配准（应用到当前点云）"
        st.session_state.icp_registration_params = workflow_params
        st.success(
            f"{current_method_label} 完成: fitness={result.fitness:.4f}, "
            f"inlier_rmse={result.inlier_rmse:.6f}, RMSE={result.rmse:.6f}"
        )
        if result.fitness < 1e-4:
            st.warning(f"{current_method_label} fitness 非常低，可能对应点不足。请增大最大对应点距离，或先运行粗配准后再精配准。")

    registration_result = st.session_state.registration_result
    registered_source = st.session_state.registered_source
    if registration_result is not None and registered_source is not None:
        st.plotly_chart(
            build_registration_figure(
                registered_source,
                target_cloud,
                f"{st.session_state.get('registration_title', '精配准结果')}（Transformed Source vs Target）",
            ),
            use_container_width=True,
        )
        show_correspondences = st.checkbox(
            "显示精配准匹配点对连线",
            value=False,
            key="show_fine_registration_correspondences",
        )
        if show_correspondences:
            max_correspondences = int(
                st.number_input(
                    "精配准最大连线数量",
                    min_value=1,
                    max_value=20000,
                    value=500,
                    step=50,
                    key="fine_registration_max_correspondences",
                )
            )
            st.caption("连线为变换后 Source 与 Target 之间的最近邻匹配，仅用于可视化对应关系。")
            st.plotly_chart(
                build_registration_correspondence_figure(
                    registered_source,
                    target_cloud,
                    "精配准匹配点对连线",
                    max_correspondences=max_correspondences,
                ),
                use_container_width=True,
            )
        st.info(
            "配准精度评价：fitness 表示阈值内对应点比例，inlier_rmse 是阈值内内点的均方根误差；"
            "RMSE 是变换后 Source 到 Target 的所有最近邻距离均方根，计算方式为 sqrt(mean(distance^2))。"
        )
        metric_cols = st.columns(3)
        metric_cols[0].metric("Fitness", f"{registration_result.fitness:.4f}")
        metric_cols[1].metric("Inlier RMSE", f"{registration_result.inlier_rmse:.6f}")
        metric_cols[2].metric("RMSE", f"{registration_result.rmse:.6f}")
        st.write(f"{st.session_state.get('registration_title', '精配准')}变换矩阵")
        matrix_text = np.array2string(
            registration_result.transformation,
            formatter={"float_kind": lambda x: f"{x: .6f}"},
        )
        st.code(matrix_text, language="text")
        if st.button("应用精配准结果到当前点云", use_container_width=True, key="btn_apply_icp_registration"):
            _apply_registered_cloud_to_current(
                cloud=registered_source,
                op=str(st.session_state.get("registration_op", "run_icp_registration")),
                title=str(st.session_state.get("registration_title", "精配准（应用到当前点云）")),
                params=dict(st.session_state.get("icp_registration_params", {})),
                success_message="已将精配准后的 Source 应用到当前点云。",
            )


def render_registration_tab() -> None:
    st.subheader("点云配准")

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

    scene_scale, suggested_voxel, suggested_corr = _registration_scale(source_current, target_cloud)
    st.session_state.setdefault("coarse_voxel_size", float(suggested_voxel))
    st.session_state.setdefault("icp_max_corr", float(suggested_corr))
    st.caption(
        f"场景尺度估计: {scene_scale:.6f} | "
        f"建议 voxel≈{suggested_voxel:.6f}, ICP 距离≈{suggested_corr:.6f}"
    )

    coarse_tab, fine_tab = st.tabs(["粗配准", "精配准"])
    with coarse_tab:
        _render_coarse_registration_module(source_current, target_cloud, suggested_voxel)
    with fine_tab:
        _render_fine_registration_module(source_current, target_cloud, suggested_corr)
