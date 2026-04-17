"""Registration tab."""
from __future__ import annotations

import numpy as np
import streamlit as st

from utils import build_registration_figure, run_global_registration, run_icp_registration

from .config import UI_FLOAT_FORMAT
from .state import record_workflow_step


def render_registration_tab() -> None:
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
        min_value=0.00000001,
        max_value=1000.0,
        value=float(st.session_state.coarse_voxel_size),
        step=0.0001,
        format=UI_FLOAT_FORMAT,
        key="coarse_voxel_size",
    )
    coarse_distance_factor = st.number_input(
        "距离阈值倍率",
        min_value=0.01,
        max_value=1000.0,
        value=1.5,
        step=0.001,
        format=UI_FLOAT_FORMAT,
    )
    coarse_ransac_n = st.number_input("RANSAC 点数", min_value=3, max_value=64, value=4)
    coarse_iterations = st.number_input(
        "RANSAC 最大迭代",
        min_value=1000,
        max_value=1000000000,
        value=200000,
        step=1000,
    )
    coarse_confidence = st.number_input(
        "RANSAC 置信度",
        min_value=0.000001,
        max_value=1.0,
        value=0.999,
        step=0.0001,
        format=UI_FLOAT_FORMAT,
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
            record_workflow_step(
                category="registration",
                op="run_global_registration",
                title="粗配准",
                params={
                    "voxel_size": float(coarse_voxel),
                    "distance_factor": float(coarse_distance_factor),
                    "ransac_n": int(coarse_ransac_n),
                    "max_iteration": int(coarse_iterations),
                    "confidence": float(coarse_confidence),
                },
            )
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
                record_workflow_step(
                    category="registration",
                    op="run_global_registration",
                    title="粗配准",
                    params={
                        "voxel_size": float(coarse_voxel),
                        "distance_factor": float(coarse_distance_factor),
                        "ransac_n": int(coarse_ransac_n),
                        "max_iteration": int(coarse_iterations),
                        "confidence": float(coarse_confidence),
                    },
                )
                record_workflow_step(
                    category="registration",
                    op="run_icp_registration",
                    title="ICP 精配准（初值=粗配准）",
                    params={
                        "max_correspondence_distance": float(icp_corr),
                        "method": str(icp_method),
                        "max_iteration": int(icp_iter),
                        "initial_transform": "coarse",
                    },
                )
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
        min_value=0.00000001,
        max_value=1000.0,
        value=float(st.session_state.icp_max_corr),
        step=0.0001,
        format=UI_FLOAT_FORMAT,
        key="icp_max_corr",
    )
    max_iter = st.number_input(
        "最大迭代次数",
        min_value=1,
        max_value=200000000,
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
        initial_mode = "identity"
        if use_coarse_as_init and coarse_result is not None:
            initial_mode = "coarse"
        elif use_centroid_init:
            initial_mode = "centroid"
        record_workflow_step(
            category="registration",
            op="run_icp_registration",
            title="ICP 精配准",
            params={
                "max_correspondence_distance": float(max_corr),
                "method": str(method),
                "max_iteration": int(max_iter),
                "initial_transform": initial_mode,
            },
        )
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
