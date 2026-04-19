"""Point-cloud fitting tab (plane and sphere)."""
from __future__ import annotations

import numpy as np
import streamlit as st

from utils import (
    build_plane_fit_figure,
    build_sphere_fit_figure,
    clone_point_cloud,
    run_plane_segmentation,
    run_sphere_segmentation,
)

from .config import UI_FLOAT_FORMAT
from .state import (
    clear_analysis_state,
    clear_registration_state,
    record_workflow_step,
)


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
    apply_to_current = st.checkbox(
        "拟合后将平面内点更新为当前点云",
        value=False,
        key="plane_apply_to_current",
    )

    if st.button("运行平面拟合", use_container_width=True, key="btn_run_plane_fit"):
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

            if apply_to_current:
                st.session_state.source_current = clone_point_cloud(result.inlier_cloud)
                clear_analysis_state()
                clear_registration_state()
                record_workflow_step(
                    category="source",
                    op="run_plane_segmentation",
                    title="平面拟合（更新为平面内点）",
                    params={
                        "distance_threshold": float(distance_threshold),
                        "ransac_n": int(ransac_n),
                        "num_iterations": int(num_iterations),
                        "select": "inlier",
                    },
                )
                st.rerun()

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
    apply_to_current = st.checkbox(
        "拟合后将球内点更新为当前点云",
        value=False,
        key="sphere_apply_to_current",
    )

    if st.button("运行球体拟合", use_container_width=True, key="btn_run_sphere_fit"):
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

            if apply_to_current:
                st.session_state.source_current = clone_point_cloud(result.inlier_cloud)
                clear_analysis_state()
                clear_registration_state()
                record_workflow_step(
                    category="source",
                    op="run_sphere_segmentation",
                    title="球体拟合（更新为球内点）",
                    params={
                        "distance_threshold": float(distance_threshold),
                        "num_iterations": int(num_iterations),
                        "min_inliers": int(min_inliers),
                        "select": "inlier",
                    },
                )
                st.rerun()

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


def render_fitting_tab() -> None:
    st.subheader("点云拟合")

    plane_tab, sphere_tab = st.tabs(["平面拟合", "球体拟合"])

    with plane_tab:
        _render_plane_fit_module()

    with sphere_tab:
        _render_sphere_fit_module()


def render_plane_fit_tab() -> None:
    render_fitting_tab()


def render_sphere_fit_tab() -> None:
    render_fitting_tab()
