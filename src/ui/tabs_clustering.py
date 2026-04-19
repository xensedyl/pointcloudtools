"""Clustering tab."""
from __future__ import annotations

import numpy as np
import streamlit as st

from utils import (
    build_point_cloud_figure,
    clone_point_cloud,
    run_dbscan_clustering,
    run_euclidean_clustering,
    run_fast_euclidean_clustering,
    run_kmeans_clustering,
)

from .config import UI_FLOAT_FORMAT
from .state import (
    clear_analysis_state,
    clear_registration_state,
    record_workflow_step,
)


def render_cluster_tab() -> None:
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
    apply_to_current = st.checkbox(
        "聚类后将有效簇点更新为当前点云（排除噪声）",
        value=False,
        key="cluster_apply_to_current",
    )

    if method_key == "DBSCAN":
        st.caption(
            "密度聚类用法: 适合按密度自动分簇，能识别噪声点。"
            "先从较小的 eps 开始调参，簇碎可适当增大 eps；"
            "噪声过多可减小 min_points。"
        )
        eps = st.number_input(
            "邻域半径 eps（点与点的邻近距离阈值）",
            min_value=0.00000001,
            max_value=1000.0,
            value=0.05,
            step=0.001,
            format=UI_FLOAT_FORMAT,
            help="半径越大，越容易把相邻区域合并为同一簇。",
        )
        min_points = st.number_input(
            "最小核心点邻域点数 min_points",
            min_value=1,
            max_value=1000000,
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

                if apply_to_current:
                    selected_indices = np.flatnonzero(labels >= 0).astype(np.int32)
                    if selected_indices.size == 0:
                        st.warning("无有效簇点可应用（全部为噪声点）。")
                    else:
                        selected_cloud = source_current.select_by_index(selected_indices.tolist())
                        st.session_state.source_current = clone_point_cloud(selected_cloud)
                        clear_analysis_state()
                        clear_registration_state()
                        record_workflow_step(
                            category="source",
                            op="run_dbscan_clustering_select_non_noise",
                            title="DBSCAN 聚类（保留有效簇）",
                            params={
                                "eps": float(eps),
                                "min_points": int(min_points),
                            },
                        )
                        st.success("已将 DBSCAN 有效簇点应用到当前点云。")
                        st.rerun()

    elif method_key == "KMeans":
        st.caption(
            "K均值聚类用法: 适合已知大致簇数量的场景，速度快。"
            "k 过小会欠分割，k 过大可能过分割。"
        )
        k = st.number_input(
            "聚类数 k（目标簇数量）",
            min_value=1,
            max_value=1000000,
            value=3,
            help="需要预先指定簇数量。",
        )
        max_iterations = st.number_input(
            "最大迭代次数",
            min_value=1,
            max_value=200000000,
            value=300,
            help="达到该次数后停止迭代。",
        )
        tolerance = st.number_input(
            "收敛阈值 tolerance（质心位移阈值）",
            min_value=1e-12,
            max_value=1000.0,
            value=1e-5,
            step=1e-6,
            format=UI_FLOAT_FORMAT,
            help="质心最大位移小于该阈值时停止。",
        )
        random_seed = st.number_input(
            "随机种子",
            min_value=0,
            max_value=2147483647,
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

                if apply_to_current:
                    selected_indices = np.flatnonzero(result.labels >= 0).astype(np.int32)
                    if selected_indices.size == 0:
                        st.warning("无有效簇点可应用。")
                    else:
                        selected_cloud = source_current.select_by_index(selected_indices.tolist())
                        st.session_state.source_current = clone_point_cloud(selected_cloud)
                        clear_analysis_state()
                        clear_registration_state()
                        record_workflow_step(
                            category="source",
                            op="run_kmeans_clustering_select_all",
                            title="KMeans 聚类（更新为聚类结果点集）",
                            params={
                                "k": int(k),
                                "max_iterations": int(max_iterations),
                                "tolerance": float(tolerance),
                                "random_seed": int(random_seed),
                            },
                        )
                        st.success("已将 KMeans 聚类结果应用到当前点云。")
                        st.rerun()

    elif method_key == "Euclidean":
        st.caption(
            "欧式聚类（半径连通）用法: 通过半径邻域连通扩展形成簇。"
            "适合几何上互相分离的目标，通常比 DBSCAN 更直观。"
        )
        tolerance = st.number_input(
            "聚类半径 tolerance（近邻搜索半径）",
            min_value=0.00000001,
            max_value=1000.0,
            value=0.05,
            step=0.0001,
            format=UI_FLOAT_FORMAT,
            help="两个点在该半径内则认为连通，半径越大簇越容易合并。",
        )
        min_cluster_size = st.number_input(
            "最小簇点数 min_cluster_size",
            min_value=1,
            max_value=200000000,
            value=20,
            help="小于该点数的连通域将被视为噪声。",
        )
        max_cluster_size = st.number_input(
            "最大簇点数 max_cluster_size",
            min_value=1,
            max_value=1000000000,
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

                if apply_to_current:
                    selected_indices = np.flatnonzero(result.labels >= 0).astype(np.int32)
                    if selected_indices.size == 0:
                        st.warning("无有效簇点可应用。")
                    else:
                        selected_cloud = source_current.select_by_index(selected_indices.tolist())
                        st.session_state.source_current = clone_point_cloud(selected_cloud)
                        clear_analysis_state()
                        clear_registration_state()
                        record_workflow_step(
                            category="source",
                            op="run_euclidean_clustering_select_non_noise",
                            title="欧式聚类（保留有效簇）",
                            params={
                                "tolerance": float(tolerance),
                                "min_cluster_size": int(min_cluster_size),
                                "max_cluster_size": int(max_cluster_size),
                            },
                        )
                        st.success("已将欧式聚类有效簇点应用到当前点云。")
                        st.rerun()

    else:
        st.caption(
            "快速欧式聚类（Hybrid近邻）用法: 与欧式聚类类似，"
            "但每次近邻搜索只取最多 max_n 个点。"
            "在大点云上通常更快，可通过 max_n 平衡速度与完整性。"
        )
        tolerance = st.number_input(
            "聚类半径 tolerance（近邻搜索半径）",
            min_value=0.00000001,
            max_value=1000.0,
            value=0.05,
            step=0.0001,
            format=UI_FLOAT_FORMAT,
            key="fast_euclidean_tolerance",
            help="半径越大，簇更容易合并。",
        )
        max_n = st.number_input(
            "邻域最大点数 max_n（单次近邻搜索上限）",
            min_value=1,
            max_value=1000000,
            value=50,
            key="fast_euclidean_max_n",
            help="值越大越接近标准欧式聚类，值越小速度通常更快。",
        )
        min_cluster_size = st.number_input(
            "最小簇点数 min_cluster_size",
            min_value=1,
            max_value=200000000,
            value=20,
            key="fast_euclidean_min_cluster_size",
            help="小于该点数的连通域将被视为噪声。",
        )
        max_cluster_size = st.number_input(
            "最大簇点数 max_cluster_size",
            min_value=1,
            max_value=1000000000,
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

                if apply_to_current:
                    selected_indices = np.flatnonzero(result.labels >= 0).astype(np.int32)
                    if selected_indices.size == 0:
                        st.warning("无有效簇点可应用。")
                    else:
                        selected_cloud = source_current.select_by_index(selected_indices.tolist())
                        st.session_state.source_current = clone_point_cloud(selected_cloud)
                        clear_analysis_state()
                        clear_registration_state()
                        record_workflow_step(
                            category="source",
                            op="run_fast_euclidean_clustering_select_non_noise",
                            title="快速欧式聚类（保留有效簇）",
                            params={
                                "tolerance": float(tolerance),
                                "max_n": int(max_n),
                                "min_cluster_size": int(min_cluster_size),
                                "max_cluster_size": int(max_cluster_size),
                            },
                        )
                        st.success("已将快速欧式聚类有效簇点应用到当前点云。")
                        st.rerun()

    if st.session_state.source_clustered is not None:
        st.plotly_chart(
            build_point_cloud_figure(st.session_state.source_clustered, "聚类结果（颜色=簇ID）"),
            use_container_width=True,
        )
